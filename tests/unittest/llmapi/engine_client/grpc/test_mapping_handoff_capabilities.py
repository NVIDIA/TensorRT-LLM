# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for CapabilityCache, Handoff (18 HTTP fields), and RequestMapper."""

from __future__ import annotations

import ast
import asyncio
import base64
import dataclasses
import datetime
import hashlib
import importlib.util
import math
import os
import pickle
import struct
import sys
import tempfile
import types
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.llmapi.engine_client.grpc import handoff as handoff_mod
from tensorrt_llm.llmapi.engine_client.grpc import request_mapper as rm_mod
from tensorrt_llm.llmapi.engine_client.grpc.blobs import (
    BlobClient,
    TensorData,
    choose_tensor_delivery,
    encode_tensor_raw,
)
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import (
    CapabilityCache,
    check_param_domain,
    compute_local_tokenizer_fingerprint,
    validate_http_media_url,
)
from tensorrt_llm.llmapi.engine_client.grpc.control import (
    iteration_stats_proto_to_native,
    kv_event_proto_to_native,
)
from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineProtocolError, EngineStartupError
from tensorrt_llm.llmapi.engine_client.grpc.frame_decoder import FrameDecoder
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
    _pack_mm_hash,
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


def test_lora_incremental_cache_sync_and_conflict(tmp_path: Path) -> None:
    from tensorrt_llm.executor.grpc import capabilities as srv_caps

    lora_sql = tmp_path / "sql"
    lora_code = tmp_path / "code"
    lora_other = tmp_path / "other"
    lora_sql.mkdir()
    lora_code.mkdir()
    lora_other.mkdir()
    lora_code_link = tmp_path / "code_alias"
    lora_code_link.symlink_to(lora_code)

    caps = make_full_capabilities()
    cache = CapabilityCache(caps)
    a1 = pb.common_pb2.LoraAdapterInfo(
        adapter_id=7, name="sql", path=str(lora_sql), format=pb.common_pb2.LORA_FORMAT_HF
    )
    cache.sync_loras([a1])
    assert 7 in cache.loaded_loras

    a2 = pb.common_pb2.LoraAdapterInfo(
        adapter_id=8, name="code", path=str(lora_code), format=pb.common_pb2.LORA_FORMAT_HF
    )
    a_remote = pb.common_pb2.LoraAdapterInfo(
        adapter_id=9,
        name="remote",
        path="/nonexistent/engine/lora_v1",
        format=pb.common_pb2.LORA_FORMAT_HF,
    )
    cache.apply_lora_set_changed(pb.common_pb2.LoraSetChanged(added=[a2, a_remote], removed=[7]))
    assert 7 not in cache.loaded_loras
    assert 8 in cache.loaded_loras
    assert 9 in cache.loaded_loras

    # Distinct existing local directories trigger a client-side LoRA conflict.
    req_conflict = pb.request_pb2.Request(
        handle=1,
        prompt_tokens=[10],
        stop=pb.request_pb2.StopParams(end_id=2),
        lora=pb.request_pb2.LoraRef(adapter_id=8, name="code", path=str(lora_other)),
    )
    with pytest.raises(ValueError, match="LoRA conflict"):
        cache.validate_request(req_conflict)

    # Trailing slash and symlink alias to the same canonical directory are accepted.
    for alias_path in (f"{lora_code}/", str(lora_code_link), f"{lora_code_link}/"):
        req_alias = pb.request_pb2.Request(
            handle=2,
            prompt_tokens=[10],
            stop=pb.request_pb2.StopParams(end_id=2),
            lora=pb.request_pb2.LoraRef(adapter_id=8, name="code", path=alias_path),
        )
        cache.validate_request(req_alias)

    # Paths absent on the client host defer strict conflict checks to the engine's LoraRegistry.
    req_remote = pb.request_pb2.Request(
        handle=3,
        prompt_tokens=[10],
        stop=pb.request_pb2.StopParams(end_id=2),
        lora=pb.request_pb2.LoraRef(
            adapter_id=9, name="remote", path="/nonexistent/engine/lora_symlink"
        ),
    )
    cache.validate_request(req_remote)

    # Explicit empty lora.path and NUL bytes are rejected (parity with server validator).
    req_empty_path = pb.request_pb2.Request(
        handle=4,
        prompt_tokens=[10],
        stop=pb.request_pb2.StopParams(end_id=2),
        lora=pb.request_pb2.LoraRef(adapter_id=8, name="code", path=""),
    )
    assert req_empty_path.lora.HasField("path")
    with pytest.raises(ValueError, match="non-empty"):
        cache.validate_request(req_empty_path)
    assert srv_caps.validate_request(req_empty_path, caps) is not None

    req_nul_path = pb.request_pb2.Request(
        handle=5,
        prompt_tokens=[10],
        stop=pb.request_pb2.StopParams(end_id=2),
        lora=pb.request_pb2.LoraRef(adapter_id=8, name="code", path=f"{lora_code}\x00bad"),
    )
    with pytest.raises(ValueError, match="NUL"):
        cache.validate_request(req_nul_path)
    assert srv_caps.validate_request(req_nul_path, caps) is not None

    # When path_loading=False, explicit lora.path is rejected even if adapter_id is preloaded.
    caps_no_path = make_full_capabilities()
    caps_no_path.lora.path_loading = False
    caps_no_path.lora.loaded.append(a2)
    cache_no_path = CapabilityCache(caps_no_path)
    req_with_path = pb.request_pb2.Request(
        handle=6,
        prompt_tokens=[10],
        stop=pb.request_pb2.StopParams(end_id=2),
        lora=pb.request_pb2.LoraRef(adapter_id=8, name="code", path=str(lora_code)),
    )
    with pytest.raises(ValueError, match="path"):
        cache_no_path.validate_request(req_with_path)
    assert srv_caps.validate_request(req_with_path, caps_no_path) is not None

    req_id_only = pb.request_pb2.Request(
        handle=7,
        prompt_tokens=[10],
        stop=pb.request_pb2.StopParams(end_id=2),
        lora=pb.request_pb2.LoraRef(adapter_id=8, name="code"),
    )
    cache_no_path.validate_request(req_id_only)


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

    # Default HTTP JSON dict omits engine_handoff_attributes so it satisfies strict
    # openai_protocol.DisaggregatedParams validation (extra="forbid").
    http_dict_default = signed_handoff_to_http_dict(signed)
    assert "signed_handoff_b64" not in http_dict_default
    assert "engine_handoff_attributes" not in http_dict_default

    # Opt-in include_engine_attributes=True preserves SignedHandoff via engine_handoff_attributes
    # without exposing top-level signed_handoff_b64.
    http_dict = signed_handoff_to_http_dict(signed, include_engine_attributes=True)
    assert "signed_handoff_b64" not in http_dict
    assert "engine_handoff_attributes" in http_dict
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

    # 3b) Malformed IPv6, out-of-range/zero port, control chars, whitespace, and empty-host URLs
    #     are rejected cleanly by both RequestMapper and CapabilityCache.
    for bad_url in (
        "http://[invalid",
        "https://example.com:99999/img.png",
        "http://example.com:0/img.png",
        "http:///no-host.png",
        "http://example.com/a\x00b.png",
        "http://example.com/a\r\nX-Inject: 1",
        "http://example.com/\ta.png",
        " http://example.com/a.png",
        "http://example.com/a b.png",
        "http://example.com/\x01a.png",
        "http://example.com/\x7fa.png",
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
    from tensorrt_llm.executor.grpc import capabilities as srv_caps
    from tensorrt_llm.executor.grpc import session_servicer as srv_sess

    assert mapped_mm.request.mm.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    assert len(mapped_mm.request.mm.items) == 1
    item0 = mapped_mm.request.mm.items[0]
    assert len(item0.hash) == 32
    assert struct.unpack(">8i", item0.hash) == (1, -2, 3, 4, 5, 6, 7, 8)
    assert srv_sess._hash_bytes_to_int32_list(item0.hash) == [1, -2, 3, 4, 5, 6, 7, 8]
    assert item0.position == 2 and item0.length == 4
    assert item0.uuid == "img-uuid-0"
    assert list(item0.run_positions) == [2, 4]
    assert list(item0.run_lengths) == [2, 2]
    mi_paths = {mi.path: mi for mi in mapped_mm.request.mm.model_inputs}
    assert "image.pixel_values" in mi_paths
    assert "image.grid_thw" in mi_paths
    assert mapped_mm.request.mm.HasField("item_metadata")
    assert mapped_mm.request.mm.item_metadata.partitions[0].field == "pixel_values"

    # 5) P13-part: kv_retention.transfer_mode integer values (0/1/2), directory requirements,
    #    and unknown/invalid mode rejection (with server parity).
    offload_dir = "/tmp/kv_offload"
    for raw_mode, expected, req_dir in [
        (0, pb.request_pb2.KV_TRANSFER_MODE_DRAM, None),
        (1, pb.request_pb2.KV_TRANSFER_MODE_GDS, offload_dir),
        (2, pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK, offload_dir),
        ("gds", pb.request_pb2.KV_TRANSFER_MODE_GDS, offload_dir),
        ("POSIX_DEBUG_FALLBACK", pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK, offload_dir),
    ]:
        ret_obj = types.SimpleNamespace(
            decode_retention_priority=50,
            transfer_mode=raw_mode,
            directory=req_dir,
        )
        m_ret, _ = mapper_full.prepare_request(
            handle=67,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            kv_cache_retention_config=ret_obj,
        )
        assert m_ret.request.kv.retention.transfer_mode == expected
        if req_dir is not None:
            assert m_ret.request.kv.retention.directory == req_dir
            assert (
                srv_caps.validate_request(m_ret.request, caps, allowed_kv_offload_dir=offload_dir)
                is None
            )

    # GDS / POSIX_DEBUG_FALLBACK without directory (or whitespace/NUL directory) must fail.
    for disk_mode in (
        1,
        2,
        "gds",
        "POSIX_DEBUG_FALLBACK",
    ):
        for bad_dir in (None, "", "   ", "/tmp/kv\x00bad"):
            ret_missing_dir = types.SimpleNamespace(
                decode_retention_priority=50,
                transfer_mode=disk_mode,
                directory=bad_dir,
            )
            with pytest.raises(ValueError, match="directory"):
                mapper_full.prepare_request(
                    handle=670,
                    prompt_token_ids=[1, 10],
                    sampling_params=FakeSamplingParams(),
                    kv_cache_retention_config=ret_missing_dir,
                )

    # Direct CapabilityCache validation rejects unknown transfer_mode and NUL/whitespace directory.
    req_unknown_tmode = pb.request_pb2.Request(
        handle=671,
        prompt_tokens=[1, 10],
        stop=pb.request_pb2.StopParams(end_id=2),
        kv=pb.request_pb2.KvParams(
            retention=pb.request_pb2.KvRetention(decode_priority=50, transfer_mode=99)
        ),
    )
    with pytest.raises(ValueError, match="transfer_mode"):
        cache.validate_request(req_unknown_tmode)
    assert srv_caps.validate_request(req_unknown_tmode, caps) is not None

    req_gds_no_dir = pb.request_pb2.Request(
        handle=672,
        prompt_tokens=[1, 10],
        stop=pb.request_pb2.StopParams(end_id=2),
        kv=pb.request_pb2.KvParams(
            retention=pb.request_pb2.KvRetention(
                decode_priority=50,
                transfer_mode=pb.request_pb2.KV_TRANSFER_MODE_GDS,
            )
        ),
    )
    with pytest.raises(ValueError, match="directory"):
        cache.validate_request(req_gds_no_dir)
    assert (
        srv_caps.validate_request(req_gds_no_dir, caps, allowed_kv_offload_dir=offload_dir)
        is not None
    )

    for bad_dir_val in ("   ", "/tmp/bad\x00dir"):
        req_bad_dir = pb.request_pb2.Request(
            handle=673,
            prompt_tokens=[1, 10],
            stop=pb.request_pb2.StopParams(end_id=2),
            kv=pb.request_pb2.KvParams(
                retention=pb.request_pb2.KvRetention(
                    decode_priority=50,
                    transfer_mode=pb.request_pb2.KV_TRANSFER_MODE_DRAM,
                    directory=bad_dir_val,
                )
            ),
        )
        with pytest.raises(ValueError, match="directory"):
            cache.validate_request(req_bad_dir)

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

    # 2) caps.metrics.perf=False + caps.metrics.forced_perf=True:
    #    Server already emits RequestTiming automatically under forced_perf and rejects explicit
    #    output.metrics.perf=True with UNSUPPORTED, so RequestMapper omits output.metrics.perf=True
    #    while keeping time_breakdown=True and CapabilityCache rejects explicit output.metrics.perf=True.
    from tensorrt_llm.executor.grpc import capabilities as srv_caps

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
    assert mapped_explicit_perf.request.output.metrics.perf is False
    assert mapped_explicit_perf.request.output.metrics.time_breakdown is True
    assert srv_caps.validate_request(mapped_explicit_perf.request, caps_forced_perf) is None

    # Default return_perf_metrics_default=True also avoids setting output.metrics.perf=True
    # under forced_perf=True, perf=False while still requesting time_breakdown.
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
    assert mapped_default_perf.request.output.metrics.perf is False
    assert mapped_default_perf.request.output.metrics.time_breakdown is True
    assert srv_caps.validate_request(mapped_default_perf.request, caps_forced_perf) is None

    # Direct CapabilityCache validation rejects explicit output.metrics.perf=True whenever
    # caps.metrics.perf is False (even if forced_perf=True), matching server validate_request.
    req_perf = pb.request_pb2.Request(
        handle=206,
        prompt_tokens=[1, 10],
        stop=pb.request_pb2.StopParams(end_id=2),
        output=pb.request_pb2.OutputOptions(metrics=pb.request_pb2.MetricsRequest(perf=True)),
    )
    with pytest.raises(ValueError, match="output.metrics.perf"):
        cache_forced_perf.validate_request(req_perf)
    srv_err_forced = srv_caps.validate_request(req_perf, caps_forced_perf)
    assert srv_err_forced is not None
    assert srv_err_forced.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED

    caps_neither = make_full_capabilities()
    caps_neither.metrics.perf = False
    caps_neither.metrics.forced_perf = False
    with pytest.raises(ValueError, match="output.metrics.perf"):
        CapabilityCache(caps_neither).validate_request(req_perf)
    mapper_neither = RequestMapper(CapabilityCache(caps_neither), tokenizer=tok)
    with pytest.raises(ValueError, match="output.metrics.perf"):
        mapper_neither.prepare_request(
            handle=207,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(return_perf_metrics=True),
        )


# ============================================================================
# Capabilities, RequestMapper, Handoff, Control, Blobs & FrameDecoder parity tests
# ============================================================================


def test_generation_only_prompt_limits_and_expanded_prompt_tokens_parity() -> None:
    """PHASE_GENERATION_ONLY skips non-chunked max_num_tokens and checks expanded_prompt_tokens."""
    from tensorrt_llm.executor.grpc import capabilities as srv_caps

    caps = make_full_capabilities(vocab_size=32, max_seq_len=12)
    caps.model.chunked_prefill = False
    caps.model.max_num_tokens = 4
    cache = CapabilityCache(caps)

    def _make_gen_req(
        prompt: list[int],
        *,
        expanded: list[int] | None = None,
        handle: int = 301,
    ) -> ProtoMessage:
        kv = pb.disagg_pb2.KvHandoff(
            disagg_request_id=701,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
            first_gen_tokens=[10],
            opaque_state=b"kv-state",
        )
        if expanded is not None:
            kv.expanded_prompt_tokens.tokens.extend(expanded)
        return pb.request_pb2.Request(
            handle=handle,
            prompt_tokens=prompt,
            phase=pb.common_pb2.PHASE_GENERATION_ONLY,
            stop=pb.request_pb2.StopParams(end_id=2),
            disagg=pb.request_pb2.DisaggParams(
                request_id=701,
                schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                handoff=wire_codec.sign_handoff(kv),
            ),
        )

    # 1) Prompt longer than max_num_tokens (8 > 4) with chunked_prefill=False is accepted on
    #    PHASE_GENERATION_ONLY (decode receives KV cache), but rejected on AGGREGATED / CONTEXT_ONLY.
    req_gen_ok = _make_gen_req([1, 2, 3, 4, 5, 6, 7, 8], handle=301)
    cache.validate_request(req_gen_ok)
    assert srv_caps.validate_request(req_gen_ok, caps) is None

    for prefill_phase in (
        pb.common_pb2.PHASE_AGGREGATED,
        pb.common_pb2.PHASE_CONTEXT_ONLY,
    ):
        req_prefill = pb.request_pb2.Request(
            handle=302,
            prompt_tokens=[1, 2, 3, 4, 5, 6, 7, 8],
            phase=prefill_phase,
            stop=pb.request_pb2.StopParams(end_id=2),
        )
        if prefill_phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
            req_prefill.disagg.CopyFrom(
                pb.request_pb2.DisaggParams(
                    request_id=702,
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                )
            )
        with pytest.raises(ValueError, match="without chunked_prefill"):
            cache.validate_request(req_prefill)
        assert srv_caps.validate_request(req_prefill, caps) is not None

    # 2) Small unexpanded prompt_tokens with oversized expanded_prompt_tokens fails max_seq_len.
    req_exp_too_long = _make_gen_req([1, 2], expanded=[3] * 12, handle=303)
    with pytest.raises(ValueError, match="maximum context length"):
        cache.validate_request(req_exp_too_long)
    err_exp = srv_caps.validate_request(req_exp_too_long, caps)
    assert err_exp is not None
    assert err_exp.code == pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG

    # 3) Oversized raw prompt_tokens deferred to shorter authoritative expanded_prompt_tokens passes.
    req_exp_authoritative = _make_gen_req([1] * 14, expanded=[3] * 6, handle=304)
    cache.validate_request(req_exp_authoritative)
    assert srv_caps.validate_request(req_exp_authoritative, caps) is None

    # 4) Out-of-vocab token in handoff.expanded_prompt_tokens is rejected by both client & server.
    req_exp_bad_vocab = _make_gen_req([1, 2], expanded=[1, 999], handle=305)
    with pytest.raises(ValueError, match="out of vocab"):
        cache.validate_request(req_exp_bad_vocab)
    assert srv_caps.validate_request(req_exp_bad_vocab, caps) is not None

    # 5) Context parallelism (cp > 1) scales expanded_prompt_tokens length identically.
    caps_cp = make_full_capabilities(vocab_size=32, max_seq_len=12)
    caps_cp.model.chunked_prefill = False
    caps_cp.model.max_num_tokens = 4
    caps_cp.parallel.cp = 2
    cache_cp = CapabilityCache(caps_cp)

    req_cp_ok = _make_gen_req([1, 2], expanded=[3] * 20, handle=306)
    cache_cp.validate_request(req_cp_ok)
    assert srv_caps.validate_request(req_cp_ok, caps_cp) is None

    req_cp_too_long = _make_gen_req([1, 2], expanded=[3] * 24, handle=307)
    with pytest.raises(ValueError, match="maximum context length"):
        cache_cp.validate_request(req_cp_too_long)
    assert srv_caps.validate_request(req_cp_too_long, caps_cp) is not None


def test_strict_http_media_url_validation_and_valid_ports() -> None:
    """Shared strict HTTP(S) media URL validator rejects control chars, whitespace, and port 0."""
    tok = MockTokenizer()
    caps = make_full_capabilities()
    cache = CapabilityCache(caps)
    mapper = RequestMapper(cache, tokenizer=tok)

    for good_url in (
        "http://example.com/a.png",
        "https://example.com:443/path/img.png?w=100",
        "http://[::1]:8080/img.jpg",
        "https://example.com:65535/a.png",
    ):
        validate_http_media_url(good_url)
        mapped, _ = mapper.prepare_request(
            handle=310,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            multimodal_input={"mode": "media", "media": [{"modality": "image", "url": good_url}]},
        )
        assert mapped.request.mm.media[0].url == good_url

    for bad_url in (
        "",
        "http://example.com/a\r\nX-Injected: 1",
        "http://example.com/a\nb.png",
        "http://example.com/a\rb.png",
        "http://example.com/\ta.png",
        " http://example.com/a.png",
        "http://example.com/a.png ",
        "http://example.com/a b.png",
        "http://example.com/\x01a.png",
        "http://example.com/\x1fa.png",
        "http://example.com/\x7fa.png",
        "http://example.com:0/a.png",
        "https://example.com:0/a.png",
        "ftp://example.com/a.png",
        "http:///missing-host.png",
    ):
        with pytest.raises(ValueError):
            validate_http_media_url(bad_url)

    # Control characters inside data: URLs are also rejected upfront in RequestMapper.
    with pytest.raises(ValueError, match="control characters"):
        mapper.prepare_request(
            handle=311,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            multimodal_input={
                "mode": "media",
                "media": [{"modality": "image", "url": "data:image/png;base64,AAAA\r\n"}],
            },
        )


def test_mm_hash_big_endian_roundtrip_with_pr1_server_and_hexdigest() -> None:
    """Big-endian multimodal hash packing matches hexdigest_to_int32 and server decoder."""
    from tensorrt_llm.executor.grpc import session_servicer as srv_sess

    # Construct a 64-char SHA-256 hex digest with both positive and negative signed int32 chunks
    # and a distinct byte-order canary (01020304).
    hex_digest = "0102030480000001ffffffff7fffffff00000000fedcba98123456789abcdef0"
    int32_chunks: list[int] = []
    for i in range(0, 64, 8):
        val = int(hex_digest[i : i + 8], 16)
        int32_chunks.append(val - 0x100000000 if val > 0x7FFFFFFF else val)

    packed = _pack_mm_hash(int32_chunks)
    assert packed == bytes.fromhex(hex_digest)
    assert srv_sess._hash_bytes_to_int32_list(packed) == int32_chunks

    # Unsigned uint32 values > 0x7FFFFFFF also pack big-endian (>I) and round-trip cleanly.
    uint32_chunks = [int(hex_digest[i : i + 8], 16) for i in range(0, 64, 8)]
    packed_u32 = _pack_mm_hash(uint32_chunks)
    assert packed_u32 == bytes.fromhex(hex_digest)
    assert srv_sess._hash_bytes_to_int32_list(packed_u32) == int32_chunks


def test_flatten_multimodal_data_rejects_non_numeric_lists() -> None:
    """PREPROCESSED multimodal_data accepts pure numeric lists and fails fast on non-numeric lists."""
    tok = MockTokenizer()
    cache = CapabilityCache(make_full_capabilities())
    mapper = RequestMapper(cache, tokenizer=tok)

    # Pure int list and pure float list map to i64_list / f64_list without synthetic __list__ keys.
    mapped_ok, _ = mapper.prepare_request(
        handle=320,
        prompt_token_ids=[1, 10],
        sampling_params=FakeSamplingParams(),
        multimodal_input={
            "multimodal_data": {
                "image": {
                    "grid_thw": [1, 2, 2],
                    "scales": [0.5, 1.25],
                }
            }
        },
        validate=False,
    )
    mi_map = {mi.path: mi for mi in mapped_ok.request.mm.model_inputs}
    assert mi_map["image.grid_thw"].WhichOneof("value") == "i64_list"
    assert list(mi_map["image.grid_thw"].i64_list.values) == [1, 2, 2]
    assert mi_map["image.scales"].WhichOneof("value") == "f64_list"
    assert list(mi_map["image.scales"].f64_list.values) == pytest.approx([0.5, 1.25])
    assert all(".__list__." not in path for path in mi_map)

    # Non-numeric list/tuple payloads fail fast instead of emitting unsupported .__list__. paths.
    px = TensorData(pb.common_pb2.DTYPE_F32, (1, 2), struct.pack("<2f", 1.0, 2.0))
    for bad_list in (
        [px, px],
        ["a", "b"],
        [True, False],
        [{"nested": 1}],
        [1, "mixed"],
    ):
        with pytest.raises(ValueError, match="non-numeric list"):
            mapper.prepare_request(
                handle=321,
                prompt_token_ids=[1, 10],
                sampling_params=FakeSamplingParams(),
                multimodal_input={"multimodal_data": {"image": {"bad_field": bad_list}}},
                validate=False,
            )


def test_beam_width_array_and_omitted_sampling_beam_only_parity() -> None:
    """beam_width_array raises effective beam_width and omitted sampling checks beam-only domains."""
    from tensorrt_llm.executor.grpc import capabilities as srv_caps

    tok = MockTokenizer()
    caps = make_full_capabilities(max_beam_width=4)
    caps.beam.beam_width.CopyFrom(
        pb.capabilities_pb2.Uint32ParamDomain(
            kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES,
            values=[4],
        )
    )
    caps.beam.width_array = True
    cache = CapabilityCache(caps)
    mapper = RequestMapper(cache, tokenizer=tok)

    # 1) beam_width_array with use_beam_search=False enables beam search, raises beam_width to
    #    max(beam_width_array), sets num_return_beams=n when n != beam_w, and passes server check.
    mapped_bwa, _ = mapper.prepare_request(
        handle=330,
        prompt_token_ids=[1, 10],
        sampling_params=FakeSamplingParams(
            use_beam_search=False,
            beam_width_array=[2, 4],
            n=1,
            best_of=None,
        ),
    )
    sp_out = mapped_bwa.request.sampling
    assert sp_out.use_beam_search is True
    assert sp_out.num_sequences == 1
    assert sp_out.beam_width == 4
    assert sp_out.num_return_beams == 1
    assert list(sp_out.beam_width_array) == [2, 4]
    assert srv_caps.validate_request(mapped_bwa.request, caps) is None

    # When n == effective beam_width, num_return_beams is left unset (0).
    mapped_bwa_all, _ = mapper.prepare_request(
        handle=331,
        prompt_token_ids=[1, 10],
        sampling_params=FakeSamplingParams(
            use_beam_search=True,
            beam_width_array=[2, 4],
            n=4,
            best_of=4,
        ),
    )
    assert mapped_bwa_all.request.sampling.beam_width == 4
    assert mapped_bwa_all.request.sampling.num_return_beams == 0
    assert srv_caps.validate_request(mapped_bwa_all.request, caps) is None

    # 2) thinking_token_budget is rejected when beam_width_array is non-empty (even if use_beam_search=False).
    with pytest.raises(ValueError, match="thinking_token_budget"):
        mapper.prepare_request(
            handle=332,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(
                use_beam_search=False,
                beam_width_array=[2, 4],
                thinking_token_budget=16,
                _thinking_start_token_ids=[18],
                _thinking_end_token_ids=[19],
            ),
        )

    # 3) Invalid beam_width_array values are rejected cleanly.
    for bad_bwa in ([0, 2], [4, 2], [True, 2], "24"):
        with pytest.raises(ValueError, match="beam_width_array"):
            mapper.prepare_request(
                handle=333,
                prompt_token_ids=[1, 10],
                sampling_params=types.SimpleNamespace(beam_width_array=bad_bwa),
            )

    # 4) Omitted sampling submessage (implicit beam_width=1) is rejected on beam-only engine.
    req_no_sampling = pb.request_pb2.Request(
        handle=334,
        prompt_tokens=[1, 10],
        stop=pb.request_pb2.StopParams(end_id=2),
    )
    assert not req_no_sampling.HasField("sampling")
    with pytest.raises(ValueError, match="sampling.beam_width"):
        cache.validate_request(req_no_sampling)
    assert srv_caps.validate_request(req_no_sampling, caps) is not None

    # 5) Direct protobuf with beam_width=0 + beam_width_array=[2, 4] uses effective beam_width=4.
    req_direct_bwa = pb.request_pb2.Request(
        handle=335,
        prompt_tokens=[1, 10],
        stop=pb.request_pb2.StopParams(end_id=2),
        sampling=pb.request_pb2.SamplingParams(
            beam_width=0,
            beam_width_array=[2, 4],
            num_return_beams=2,
        ),
    )
    cache.validate_request(req_direct_bwa)
    assert srv_caps.validate_request(req_direct_bwa, caps) is None

    # Mutual exclusion with num_sequences > 1 applies to beam_width_array even when beam_width=0.
    req_bwa_n2 = pb.request_pb2.Request(
        handle=336,
        prompt_tokens=[1, 10],
        stop=pb.request_pb2.StopParams(end_id=2),
        sampling=pb.request_pb2.SamplingParams(
            num_sequences=2,
            beam_width=0,
            beam_width_array=[2, 4],
        ),
    )
    with pytest.raises(ValueError, match="num_sequences"):
        cache.validate_request(req_bwa_n2)
    assert srv_caps.validate_request(req_bwa_n2, caps) is not None

    # Disagg max_beam_width also checks effective beam_width from beam_width_array.
    caps_disagg_beam1 = make_full_capabilities(max_beam_width=4)
    caps_disagg_beam1.beam.width_array = True
    caps_disagg_beam1.disagg.max_beam_width = 1
    req_disagg_bwa = pb.request_pb2.Request(
        handle=337,
        prompt_tokens=[1, 10],
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        stop=pb.request_pb2.StopParams(end_id=2),
        sampling=pb.request_pb2.SamplingParams(beam_width=0, beam_width_array=[2, 4]),
        disagg=pb.request_pb2.DisaggParams(
            request_id=777,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        ),
    )
    with pytest.raises(ValueError, match="max_beam_width"):
        CapabilityCache(caps_disagg_beam1).validate_request(req_disagg_bwa)
    assert srv_caps.validate_request(req_disagg_bwa, caps_disagg_beam1) is not None


def test_attach_media_bytes_without_blob_client_or_data_capability() -> None:
    """_attach_media_bytes raises ValueError instead of falling back to disallowed/oversized inline data."""
    tok = MockTokenizer()
    media_bytes = b"\x89PNG" + b"\x00" * 32

    # 1) Oversized inline payload with BLOB allowed but blob_client=None must fail even with validate=False.
    caps = make_full_capabilities()
    caps.tensor.max_inline_bytes = 16
    mapper_no_blob_client = RequestMapper(CapabilityCache(caps), blob_client=None, tokenizer=tok)
    with pytest.raises(ValueError, match="BlobClient"):
        mapper_no_blob_client.prepare_request(
            handle=340,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            multimodal_input={
                "mode": "media",
                "media": [{"modality": "image", "data": media_bytes}],
            },
            validate=False,
        )

    # 2) DATA disallowed + BLOB allowed: raises when blob_client=None, uses blob upload when configured.
    caps_blob_only = make_full_capabilities()
    caps_blob_only.mm.ClearField("media_sources")
    caps_blob_only.mm.media_sources.append(pb.capabilities_pb2.MEDIA_SOURCE_KIND_BLOB)
    mapper_blob_only_no_client = RequestMapper(
        CapabilityCache(caps_blob_only), blob_client=None, tokenizer=tok
    )
    with pytest.raises(ValueError, match="MEDIA_SOURCE_KIND_DATA"):
        mapper_blob_only_no_client.prepare_request(
            handle=341,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            multimodal_input={"mode": "media", "media": [{"modality": "image", "data": b"tiny"}]},
            validate=False,
        )

    mapper_blob_only = RequestMapper(
        CapabilityCache(caps_blob_only), blob_client=BlobClient(None), tokenizer=tok
    )
    mapped_blob, pending = mapper_blob_only.prepare_request(
        handle=342,
        prompt_token_ids=[1, 10],
        sampling_params=FakeSamplingParams(),
        multimodal_input={"mode": "media", "media": [{"modality": "image", "data": b"tiny"}]},
    )
    assert mapped_blob.request.mm.media[0].WhichOneof("source") == "blob"
    assert len(pending) == 1

    # 3) Neither DATA nor BLOB supported (URL-only engine): raises even with validate=False.
    caps_url_only = make_full_capabilities()
    caps_url_only.mm.ClearField("media_sources")
    caps_url_only.mm.media_sources.append(pb.capabilities_pb2.MEDIA_SOURCE_KIND_URL)
    mapper_url_only = RequestMapper(
        CapabilityCache(caps_url_only), blob_client=BlobClient(None), tokenizer=tok
    )
    with pytest.raises(ValueError, match="MEDIA_SOURCE_KIND_DATA"):
        mapper_url_only.prepare_request(
            handle=343,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            multimodal_input={"mode": "media", "media": [{"modality": "image", "data": b"tiny"}]},
            validate=False,
        )


def test_signed_handoff_to_http_dict_passes_strict_openai_disaggregated_params() -> None:
    """Default signed_handoff_to_http_dict omits engine_handoff_attributes for strict HTTP validation."""
    kv = pb.disagg_pb2.KvHandoff(
        disagg_request_id=(1 << 41) + 55,
        ctx_instance_id="ctx-1",
        ctx_engine_request_id=505,
        ctx_dp_rank=1,
        ctx_endpoint="10.0.0.5:8080",
        transfer_backend="nixl",
        opaque_state=b"opaque-kv",
        engine_state=b"custom-engine-state",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[10],
        first_gen_logprobs=[
            pb.disagg_pb2.FirstTokenLogprob(
                token_id=10,
                logprob=-0.25,
                rank=1,
                topk=[
                    pb.disagg_pb2.TopLogprob(token_id=10, logprob=-0.25),
                    pb.disagg_pb2.TopLogprob(token_id=11, logprob=-1.25),
                ],
            )
        ],
        draft_tokens=[11],
        remote_tail_start=3,
        multimodal=pb.disagg_pb2.MultimodalHandoff(positions=[1], lengths=[2]),
    )
    signed = wire_codec.sign_handoff(kv, key=b"k" * 32, key_id="k1")
    prefill_usage = pb.common_pb2.PrefillUsage(prompt_tokens=8, cached_tokens=2)

    default_dict = signed_handoff_to_http_dict(signed, prefill_usage=prefill_usage)
    assert "engine_handoff_attributes" not in default_dict
    assert "signed_handoff_b64" not in default_dict

    attr_dict = signed_handoff_to_http_dict(
        signed, prefill_usage=prefill_usage, include_engine_attributes=True
    )
    assert "engine_handoff_attributes" in attr_dict
    assert "signed_handoff_b64" not in attr_dict

    # Validate against real openai_protocol.DisaggregatedParams when torch/serve deps are present;
    # otherwise verify exact field-set containment against openai_protocol.py DisaggregatedParams.
    try:
        from pydantic import ValidationError

        from tensorrt_llm.serve import openai_protocol

        validated = openai_protocol.DisaggregatedParams.model_validate(default_dict)
        assert validated.disagg_request_id == (1 << 41) + 55
        assert validated.ctx_request_id == 505
        assert validated.multimodal_positions == [1]
        assert validated.multimodal_lengths == [2]
        with pytest.raises(ValidationError):
            openai_protocol.DisaggregatedParams.model_validate(attr_dict)
    except ImportError:
        proto_path = (
            Path(__file__).resolve().parents[5] / "tensorrt_llm" / "serve" / "openai_protocol.py"
        )
        tree = ast.parse(proto_path.read_text(encoding="utf-8"))
        declared_fields: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "DisaggregatedParams":
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        declared_fields.add(stmt.target.id)
        assert declared_fields, "Failed to parse DisaggregatedParams fields from openai_protocol.py"
        assert set(default_dict).issubset(declared_fields)
        assert "engine_handoff_attributes" not in declared_fields
        assert not set(attr_dict).issubset(declared_fields)


def test_first_gen_logprobs_roundtrip_edge_cases_and_pr1_decoder_parity() -> None:
    """first_gen_log_probs avoids token-0 fallback, top-k bloat, fabricated ranks, and NaN sort bugs."""
    from tensorrt_llm.executor.grpc import request_mapper as srv_rm

    # 1) Empty first_gen_tokens with token 0 present must NOT falsely pick token 0 as sampled.
    proto_map = handoff_mod._native_first_gen_logprobs_to_proto(
        [{10: {"logprob": -0.2, "rank": 1}, 0: {"logprob": -3.0, "rank": 2}}],
        first_gen_tokens=[],
    )
    assert len(proto_map) == 1
    assert proto_map[0].token_id == 10
    assert proto_map[0].logprob == pytest.approx(-0.2)

    proto_seq = handoff_mod._native_first_gen_logprobs_to_proto(
        [[(10, -0.2, 1), (0, -3.0, 2)]],
        first_gen_tokens=[],
    )
    assert len(proto_seq) == 1
    assert proto_seq[0].token_id == 10

    # 2) Unranked sampled-only dict must not create a synthetic 1-entry topk or fabricate rank.
    proto_unranked_single = handoff_mod._native_first_gen_logprobs_to_proto(
        [{10: {"logprob": -0.5, "rank": None}}],
        first_gen_tokens=[10],
    )
    assert len(proto_unranked_single) == 1
    assert proto_unranked_single[0].token_id == 10
    assert proto_unranked_single[0].rank == 0
    assert len(proto_unranked_single[0].topk) == 0
    native_unranked_single = handoff_mod._proto_first_gen_logprobs_to_native(proto_unranked_single)
    assert native_unranked_single is not None
    assert getattr(native_unranked_single[0][10], "rank") is None

    # 3) Out-of-topk sampled token (rank=50) must be excluded from topk so top-k ranks stay intact
    #    across both client and server decoders.
    proto_out_of_topk = handoff_mod._native_first_gen_logprobs_to_proto(
        [
            {
                99: {"logprob": -5.0, "rank": 50},
                11: {"logprob": -0.8, "rank": 2},
                10: {"logprob": -0.1, "rank": 1},
            }
        ],
        first_gen_tokens=[99],
    )
    assert len(proto_out_of_topk) == 1
    entry_oot = proto_out_of_topk[0]
    assert entry_oot.token_id == 99
    assert entry_oot.rank == 50
    assert [t.token_id for t in entry_oot.topk] == [10, 11]

    native_oot = handoff_mod._proto_first_gen_logprobs_to_native(proto_out_of_topk)
    assert native_oot is not None
    assert getattr(native_oot[0][99], "rank") == 50
    assert getattr(native_oot[0][10], "rank") == 1
    assert getattr(native_oot[0][11], "rank") == 2

    srv_oot = srv_rm._decode_first_gen_logprobs(
        proto_out_of_topk, simple_format=False, want_logprob_rank=True
    )
    assert isinstance(srv_oot[0], dict)
    assert list(srv_oot[0].keys()) == [99, 10, 11]
    assert srv_oot[0][99]["rank"] == 50
    assert srv_oot[0][10]["rank"] == 1
    assert srv_oot[0][11]["rank"] == 2

    # 4) Unranked sampled token alongside ranked peers also excludes sampled token from topk.
    proto_unranked_sampled_with_peers = handoff_mod._native_first_gen_logprobs_to_proto(
        [
            {
                99: {"logprob": -5.0, "rank": None},
                10: {"logprob": -0.1, "rank": 1},
                11: {"logprob": -0.8, "rank": 2},
            }
        ],
        first_gen_tokens=[99],
    )
    assert [t.token_id for t in proto_unranked_sampled_with_peers[0].topk] == [10, 11]

    # 5) NaN logprobs sort cleanly to the tail without corrupting descending order.
    proto_nan = handoff_mod._native_first_gen_logprobs_to_proto(
        [
            {
                11: {"logprob": float("nan"), "rank": 3},
                12: {"logprob": -0.5, "rank": 2},
                10: {"logprob": -0.2, "rank": 1},
            }
        ],
        first_gen_tokens=[10],
    )
    assert [t.token_id for t in proto_nan[0].topk] == [10, 12, 11]
    assert math.isnan(proto_nan[0].topk[2].logprob)

    # 6) Inbound decode with entry.rank == 0 preserves rank=None on all candidates (no fabrication).
    unranked_proto = [
        pb.disagg_pb2.FirstTokenLogprob(
            token_id=10,
            logprob=-0.25,
            rank=0,
            topk=[
                pb.disagg_pb2.TopLogprob(token_id=10, logprob=-0.25),
                pb.disagg_pb2.TopLogprob(token_id=11, logprob=-1.25),
            ],
        )
    ]
    native_unranked = handoff_mod._proto_first_gen_logprobs_to_native(unranked_proto)
    assert native_unranked is not None
    assert getattr(native_unranked[0][10], "rank") is None
    assert getattr(native_unranked[0][11], "rank") is None


def test_multimodal_handoff_spans_mrope_handles_and_paired_enforcement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate strict MM spans, mrope_*_handle resolution, and paired mRoPE enforcement."""
    raw_ids = struct.pack("<6q", 0, 1, 2, 0, 1, 2)
    raw_deltas = struct.pack("<2q", 3, -1)

    # 1) Invalid or partial multimodal spans raise ValueError.
    for bad_pos, bad_len in (
        ([1], None),
        (None, [2]),
        ([1, 4], [2]),
        ([-1], [2]),
        ([1], [0]),
        ([1], [-2]),
        ([True], [2]),
        ([1], [True]),
    ):
        dp_bad = types.SimpleNamespace(
            request_type="generation_only",
            disagg_request_id=801,
            first_gen_tokens=[10],
            multimodal_positions=bad_pos,
            multimodal_lengths=bad_len,
        )
        with pytest.raises(ValueError):
            disaggregated_params_to_proto(dp_bad)

    # 2) Partial mRoPE (only ids or only deltas, direct or *_handle) raises ValueError outbound.
    t_ids = TensorData(pb.common_pb2.DTYPE_I64, (2, 3), raw_ids)
    t_deltas = TensorData(pb.common_pb2.DTYPE_I64, (1, 2), raw_deltas)
    for kw in (
        {"mrope_position_ids": t_ids, "mrope_position_deltas": None},
        {"mrope_position_ids": None, "mrope_position_deltas": t_deltas},
        {"mrope_position_ids_handle": t_ids, "mrope_position_deltas_handle": None},
        {"mrope_position_ids_handle": None, "mrope_position_deltas_handle": t_deltas},
    ):
        dp_partial_mrope = types.SimpleNamespace(
            request_type="generation_only",
            disagg_request_id=802,
            first_gen_tokens=[10],
            **kw,
        )
        with pytest.raises(ValueError, match="mrope_position_ids"):
            disaggregated_params_to_proto(dp_partial_mrope)

    # Inbound signed_handoff_to_disaggregated_params drops one-sided mRoPE cleanly.
    kv_one_sided = pb.disagg_pb2.KvHandoff(
        disagg_request_id=803,
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[10],
        multimodal=pb.disagg_pb2.MultimodalHandoff(
            mrope_position_ids=pb.common_pb2.InlineTensor(
                dtype=pb.common_pb2.DTYPE_I64, shape=[2, 3], data=raw_ids
            )
        ),
    )
    unpacked_one_sided = signed_handoff_to_disaggregated_params(
        wire_codec.sign_handoff(kv_one_sided)
    )
    assert unpacked_one_sided.mrope_position_ids is None
    assert unpacked_one_sided.mrope_position_deltas is None

    # 3) Native mrope_position_ids_handle / mrope_position_deltas_handle fallback with raw_bytes dicts.
    dp_raw_handles = types.SimpleNamespace(
        request_type="generation_only",
        disagg_request_id=804,
        first_gen_tokens=[10],
        multimodal_positions=[1],
        multimodal_lengths=[2],
        mrope_position_ids_handle={
            "dtype": pb.common_pb2.DTYPE_I64,
            "shape": [2, 3],
            "raw_bytes": raw_ids,
        },
        mrope_position_deltas_handle={
            "dtype": pb.common_pb2.DTYPE_I64,
            "shape": [1, 2],
            "raw_bytes": raw_deltas,
        },
    )
    phase, disagg_proto = disaggregated_params_to_proto(dp_raw_handles)
    assert phase == pb.common_pb2.PHASE_GENERATION_ONLY
    assert disagg_proto is not None
    kv_out = pb.disagg_pb2.KvHandoff()
    kv_out.ParseFromString(disagg_proto.handoff.handoff_bytes)
    assert list(kv_out.multimodal.positions) == [1]
    assert list(kv_out.multimodal.lengths) == [2]
    assert kv_out.multimodal.mrope_position_ids.data == raw_ids
    assert kv_out.multimodal.mrope_position_deltas.data == raw_deltas

    # 4) SharedTensorContainer dict handle (method_key) resolution via loaded module registry.
    class _FakeSharedTensorContainer:
        def __init__(self, payload: TensorData) -> None:
            self._payload = payload

        @classmethod
        def from_dict(cls, data: dict[str, object]) -> _FakeSharedTensorContainer:
            tag = data.get("tag")
            if tag == "ids":
                return cls(t_ids)
            if tag == "deltas":
                return cls(t_deltas)
            raise ValueError(f"unexpected handle tag: {tag!r}")

        def get_local_view(self) -> TensorData:
            return self._payload

    fake_st_mod = types.ModuleType("tensorrt_llm._torch.shared_tensor")
    setattr(fake_st_mod, "SharedTensorContainer", _FakeSharedTensorContainer)
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.shared_tensor", fake_st_mod)
    # Also shadow the concrete submodule checked first by _decode_shared_tensor_handle
    # so a real already-imported SharedTensorContainer in container environments cannot win.
    fake_st_submod = types.ModuleType("tensorrt_llm._torch.shared_tensor.shared_tensor")
    setattr(fake_st_submod, "SharedTensorContainer", _FakeSharedTensorContainer)
    monkeypatch.setitem(
        sys.modules, "tensorrt_llm._torch.shared_tensor.shared_tensor", fake_st_submod
    )

    dp_shared_handles = types.SimpleNamespace(
        request_type="generation_only",
        disagg_request_id=805,
        first_gen_tokens=[10],
        mrope_position_ids_handle={"method_key": 2, "tag": "ids"},
        mrope_position_deltas_handle={"method_key": 2, "tag": "deltas"},
    )
    _, disagg_shared = disaggregated_params_to_proto(dp_shared_handles)
    assert disagg_shared is not None
    kv_shared = pb.disagg_pb2.KvHandoff()
    kv_shared.ParseFromString(disagg_shared.handoff.handoff_bytes)
    assert kv_shared.multimodal.mrope_position_ids.data == raw_ids
    assert kv_shared.multimodal.mrope_position_deltas.data == raw_deltas

    # Unsupported mapping handle raises ValueError cleanly.
    dp_bad_handle = types.SimpleNamespace(
        request_type="generation_only",
        disagg_request_id=806,
        first_gen_tokens=[10],
        mrope_position_ids_handle={"unexpected": 1},
        mrope_position_deltas_handle={"unexpected": 2},
    )
    with pytest.raises(ValueError, match="Unsupported mapping"):
        disaggregated_params_to_proto(dp_bad_handle)


def test_disagg_request_id_precedence_and_conflict_against_signed_handoff() -> None:
    """disaggregated_params_to_proto prefers orig_kv.disagg_request_id over ctx_request_id and rejects conflicts."""
    from tensorrt_llm.executor.grpc import capabilities as srv_caps

    disagg_id_val = (1 << 41) + 777
    orig_kv = pb.disagg_pb2.KvHandoff(
        disagg_request_id=disagg_id_val,
        ctx_engine_request_id=42,
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[10],
        opaque_state=b"kv-bytes",
    )
    signed = wire_codec.sign_handoff(orig_kv, key=b"s" * 32, key_id="k1")

    # 1) When disagg_request_id is None and ctx_request_id is set, prefer orig_kv.disagg_request_id.
    gen_params = ClientDisaggregatedParams(
        request_type="generation_only",
        ctx_request_id=42,
        disagg_request_id=None,
        first_gen_tokens=[10],
        opaque_state=b"kv-bytes",
        signed_handoff_bytes=signed.SerializeToString(),
    )
    phase, dp = disaggregated_params_to_proto(gen_params)
    assert phase == pb.common_pb2.PHASE_GENERATION_ONLY
    assert dp is not None
    assert dp.request_id == disagg_id_val

    caps = make_full_capabilities()
    caps.disagg.integrity.scheme = pb.capabilities_pb2.INTEGRITY_SCHEME_HMAC_SHA256
    caps.disagg.integrity.key_ids.append("k1")
    req = pb.request_pb2.Request(
        handle=350,
        prompt_tokens=[1, 10],
        phase=phase,
        stop=pb.request_pb2.StopParams(end_id=2),
        disagg=dp,
    )
    CapabilityCache(caps).validate_request(req)
    assert srv_caps.validate_request(req, caps) is None

    # 2) Same precedence when signed handoff arrives via engine_handoff_attributes.
    http_with_attrs = signed_handoff_to_http_dict(signed, include_engine_attributes=True)
    gen_via_attrs = ClientDisaggregatedParams(
        request_type="generation_only",
        ctx_request_id=42,
        disagg_request_id=None,
        first_gen_tokens=[10],
        opaque_state=b"kv-bytes",
        engine_handoff_attributes=str(http_with_attrs["engine_handoff_attributes"]),
    )
    _, dp_attrs = disaggregated_params_to_proto(gen_via_attrs)
    assert dp_attrs is not None
    assert dp_attrs.request_id == disagg_id_val

    # 3) Explicit conflicting disagg_request_id raises ValueError.
    gen_conflict = ClientDisaggregatedParams(
        request_type="generation_only",
        ctx_request_id=42,
        disagg_request_id=9999,
        first_gen_tokens=[10],
        opaque_state=b"kv-bytes",
        signed_handoff_bytes=signed.SerializeToString(),
    )
    with pytest.raises(ValueError, match="disagg_request_id"):
        disaggregated_params_to_proto(gen_conflict)

    # 4) When orig_kv.disagg_request_id is 0, fall back to ctx_request_id.
    kv_zero_id = pb.disagg_pb2.KvHandoff(
        disagg_request_id=0,
        ctx_engine_request_id=42,
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[10],
        opaque_state=b"kv-bytes",
    )
    gen_fallback = ClientDisaggregatedParams(
        request_type="generation_only",
        ctx_request_id=42,
        disagg_request_id=None,
        first_gen_tokens=[10],
        opaque_state=b"kv-bytes",
        signed_handoff_bytes=wire_codec.sign_handoff(kv_zero_id).SerializeToString(),
    )
    _, dp_fb = disaggregated_params_to_proto(gen_fallback)
    assert dp_fb is not None
    assert dp_fb.request_id == 42


def test_c2_control_blobs_and_frame_decoder_regressions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-boundary regression tests for iteration stats, KV events, BlobClient, and FrameDecoder."""
    from tensorrt_llm.executor.grpc import blob_store as srv_blob_store
    from tensorrt_llm.executor.grpc import control_servicer as srv_ctrl

    # 1) IterationStats envelope unpacking -> MetricsCollector without double-nesting crash.
    raw_iter_stat = {
        "iter": 7,
        "timestamp": "2026-12-07T00:00:00Z",
        "numActiveRequests": 2,
        "kvCacheNumConversations": 5,
        "iterDiskPrefetchBlocks": 3,
        "iterSuspendedRequests": 1,
        "kvCacheIterationStats": {
            "0": {
                "iterReusedBlocks": 12,
                "iterMissedBlocks": 4,
                "primaryEvictableNumBlocks": 6,
                "primaryPeakUsedNumBlocks": 10,
            }
        },
        "kvCacheIterationStatsByPoolGroup": {
            "0": {
                "iterGenAllocBlocks": 2,
                "primaryEvictableNumBlocks": 6,
            }
        },
    }
    iter_proto = srv_ctrl._convert_iteration_stat(raw_iter_stat)
    native_iter = iteration_stats_proto_to_native(iter_proto)
    assert native_iter["kvCacheNumConversations"] == 5
    assert native_iter["iterDiskPrefetchBlocks"] == 3
    assert native_iter["iterSuspendedRequests"] == 1
    assert native_iter["kvCacheIterationStats"] == raw_iter_stat["kvCacheIterationStats"]
    assert (
        native_iter["kvCacheIterationStatsByPoolGroup"]
        == raw_iter_stat["kvCacheIterationStatsByPoolGroup"]
    )
    try:
        from prometheus_client import CollectorRegistry

        from tensorrt_llm.metrics.collector import MetricsCollector

        collector = MetricsCollector(
            labels={"model_name": "mock-llama", "engine_type": "pytorch"},
            registry=CollectorRegistry(),
        )
        collector.log_iteration_stats(native_iter)
    except ImportError:
        pass

    # 2) KV cache event KvMmKey round-trip for both V1 UUID-only and V2 digest+UUID shapes.
    digest_hex = "ab" * 32
    raw_kv_ev = {
        "event_id": 19,
        "window_size": 0,
        "data": {
            "type": "stored",
            "parent_hash": 100,
            "blocks": [
                {
                    "block_hash": 200,
                    "tokens": [{"token_id": 10, "token_extra_id": 0}],
                    "cache_level": 0,
                    "priority": 35,
                    "mm_keys": [
                        {"type": "mm_key", "hash": "img-uuid-v1", "start_offset": 4},
                        {
                            "type": "mm_key",
                            "hash": digest_hex,
                            "uuid": "img-uuid-v2",
                            "start_offset": 8,
                        },
                    ],
                }
            ],
        },
    }
    kv_ev_proto = srv_ctrl._convert_kv_event(raw_kv_ev, fallback_id=19)
    native_kv_ev = kv_event_proto_to_native(kv_ev_proto)
    ev_data = native_kv_ev["data"]
    assert isinstance(ev_data, dict)
    mm_keys = ev_data["blocks"][0]["mm_keys"]
    assert mm_keys[0] == {"type": "mm_key", "hash": "img-uuid-v1", "start_offset": 4}
    assert "uuid" not in mm_keys[0]
    assert mm_keys[1] == {
        "type": "mm_key",
        "hash": digest_hex,
        "uuid": "img-uuid-v2",
        "start_offset": 8,
    }

    # 3) choose_tensor_delivery and BlobClient.make_tensor_ref fail fast instead of emitting
    #    disallowed or oversized INLINE TensorRef.
    with pytest.raises(ValueError, match="Cannot deliver tensor"):
        choose_tensor_delivery(
            4096,
            supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_INLINE],
            max_inline_bytes=1024,
        )
    with pytest.raises(ValueError, match="Cannot deliver tensor"):
        choose_tensor_delivery(
            16,
            supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC],
            max_inline_bytes=1024,
        )
    with pytest.raises(ValueError, match="negative"):
        choose_tensor_delivery(-1)

    bc_check = BlobClient(None)
    big_t = TensorData(pb.common_pb2.DTYPE_F32, (4,), b"\x00" * 16)
    with pytest.raises(ValueError, match="Cannot deliver tensor"):
        asyncio.run(
            bc_check.make_tensor_ref(
                big_t,
                supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_INLINE],
                max_inline_bytes=8,
            )
        )
    with pytest.raises(ValueError, match="Cannot deliver tensor"):
        asyncio.run(
            bc_check.make_tensor_ref(
                big_t,
                supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC],
                max_inline_bytes=1024,
            )
        )

    # 4) BlobClient.read_tensor_ref bounds checks, blob slice (byte_offset>0, byte_length=0)
    #    against real PR-1 BlobStore, and allow_grow skipping stale initial loc.digest on overwrite.
    store = srv_blob_store.BlobStore(
        session_quota_bytes=1024 * 1024,
        host_quota_bytes=1024 * 1024,
    )
    initial_payload = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    loc = store.put_blob(session_id=7, data=initial_payload, compute_digest=True)
    fetch_reqs: list[tuple[int, int]] = []

    class _FetchCall:
        def __init__(self, req: ProtoMessage) -> None:
            self._req = req

        def cancel(self) -> None:
            return None

        def __aiter__(self) -> AsyncIterator[ProtoMessage]:
            return self._gen()

        async def _gen(self) -> AsyncIterator[ProtoMessage]:
            fetch_reqs.append((int(self._req.offset), int(self._req.length)))
            chunk, digest = store.read_range(
                int(self._req.blob_id),
                session_id=int(self._req.session_id),
                offset=int(self._req.offset),
                length=int(self._req.length),
            )
            yield pb.control_pb2.BlobChunk(
                offset=int(self._req.offset),
                data=chunk,
                eof=True,
                digest=digest,
            )

    class _BlobStub:
        def FetchBlob(self, req: ProtoMessage, timeout: float | None = None) -> _FetchCall:
            del timeout
            return _FetchCall(req)

    bc_live = BlobClient(None, session_id=7)
    bc_live._stub = _BlobStub()
    blob_ref = pb.common_pb2.TensorRef(dtype=pb.common_pb2.DTYPE_F32, shape=[4], blob=loc)

    async def _run_blob_and_decoder_checks() -> None:
        sliced = await bc_live.read_tensor_ref(
            blob_ref,
            byte_offset=4,
            byte_length=0,
            shape_override=[3],
            prefer_torch=False,
        )
        assert fetch_reqs[-1] == (4, 12)
        _, slice_shape, slice_raw = encode_tensor_raw(sliced)
        assert slice_shape == [3]
        assert struct.unpack("<3f", slice_raw) == pytest.approx((2.0, 3.0, 4.0))

        # OOB blob read with allow_grow=False raises EngineProtocolError before RPC.
        with pytest.raises(EngineProtocolError, match="exceeds location size"):
            await bc_live.read_tensor_ref(
                blob_ref, byte_offset=12, byte_length=8, shape_override=[2], allow_grow=False
            )

        # Negative and OOB slices on inline_bytes raise EngineProtocolError.
        inline_ref = pb.common_pb2.TensorRef(
            dtype=pb.common_pb2.DTYPE_F32, shape=[2], inline_bytes=struct.pack("<2f", 1.0, 2.0)
        )
        with pytest.raises(EngineProtocolError, match="Invalid TensorRef slice bounds"):
            await bc_live.read_tensor_ref(inline_ref, byte_offset=-4, byte_length=4)
        with pytest.raises(EngineProtocolError, match="exceeds payload size"):
            await bc_live.read_tensor_ref(inline_ref, byte_offset=4, byte_length=8)

        # Streaming append/overwrite blob with non-empty initial loc.digest: allow_grow=True skips
        # stale loc.digest and validates against fresh EOF chunk digest instead.
        grow_loc = store.create_append_blob(session_id=7, initial_data=initial_payload)
        stale_digest_loc = pb.common_pb2.BlobLocation(
            blob_id=grow_loc.blob_id,
            size=len(initial_payload),
            digest=hashlib.sha256(initial_payload).digest(),
        )
        updated_payload = struct.pack("<4f", 9.0, 8.0, 7.0, 6.0)
        store.write_at_blob(
            session_id=7,
            blob_id=grow_loc.blob_id,
            offset=0,
            chunk=updated_payload,
        )
        grow_ref = pb.common_pb2.TensorRef(
            dtype=pb.common_pb2.DTYPE_F32, shape=[4], blob=stale_digest_loc
        )
        overwritten = await bc_live.read_tensor_ref(
            grow_ref,
            byte_offset=0,
            byte_length=len(updated_payload),
            shape_override=[4],
            prefer_torch=False,
            allow_grow=True,
        )
        _, _, ov_raw = encode_tensor_raw(overwritten)
        assert struct.unpack("<4f", ov_raw) == pytest.approx((9.0, 8.0, 7.0, 6.0))

        # 5) FrameDecoder streaming SHM lifecycle: n_toks==0 init -> continuation validates &
        #    tracks unlink_on_clear, base SHM replacement unlinks prior, clear_handle unlinks,
        #    and continuation omitting both ref and token_range raises EngineProtocolError.
        unlinked_names: list[str] = []
        monkeypatch.setattr(
            wire_codec, "unlink_shm", lambda shm_loc: unlinked_names.append(str(shm_loc.name))
        )

        class _FakeShmBlobClient(BlobClient):
            async def read_tensor_ref(
                self,
                ref: ProtoMessage,
                *,
                byte_offset: int = 0,
                byte_length: int = 0,
                shape_override: list[int] | None = None,
                prefer_torch: bool = True,
                unlink_shm: bool = False,
                negotiated_deliveries: object = None,
                allow_grow: bool = False,
            ) -> object:
                del byte_offset, unlink_shm, negotiated_deliveries, allow_grow
                sh = shape_override if shape_override is not None else list(ref.shape)
                nbytes = byte_length if byte_length > 0 else 8
                return TensorData(ref.dtype, sh, b"\x00" * nbytes)

        decoder = FrameDecoder(blob_client=_FakeShmBlobClient(None))
        shm_a = pb.common_pb2.TensorRef(
            dtype=pb.common_pb2.DTYPE_F32,
            shape=[4, 2],
            shm=pb.common_pb2.ShmLocation(name="trtllm_eng_stream_a", offset=0, size=32),
        )
        shm_b = pb.common_pb2.TensorRef(
            dtype=pb.common_pb2.DTYPE_F32,
            shape=[4, 2],
            shm=pb.common_pb2.ShmLocation(name="trtllm_eng_stream_b", offset=0, size=32),
        )

        # Frame 1: initial streaming OutputTensor with n_toks==0 registers base ref (not yet validated).
        f1 = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=90,
                    tokens=[10],
                    extra=pb.output_pb2.RowExtra(
                        tensors=[
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                ref=shm_a,
                                token_range=pb.common_pb2.TokenRange(begin=0, end=0),
                            )
                        ]
                    ),
                )
            ],
            frame_seq=1,
        )
        await decoder.decode(f1, unlink_shm=True)
        assert unlinked_names == []

        # Frame 2: continuation validates shm_a via read_tensor_ref -> marks shm_validated=True.
        f2 = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=90,
                    tokens=[11],
                    extra=pb.output_pb2.RowExtra(
                        tensors=[
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                            )
                        ]
                    ),
                )
            ],
            frame_seq=2,
        )
        await decoder.decode(f2, unlink_shm=True)
        assert unlinked_names == []

        # Frame 3: continuation omitting both ref and token_range raises EngineProtocolError.
        f3_bad = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=90,
                    tokens=[12],
                    extra=pb.output_pb2.RowExtra(
                        tensors=[
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                            )
                        ]
                    ),
                )
            ],
            frame_seq=3,
        )
        with pytest.raises(EngineProtocolError, match="omitted both ref and token_range"):
            await decoder.decode(f3_bad, unlink_shm=True)

        # Frame 4: replacing base ref with shm_b unlinks prior validated shm_a immediately.
        f4_replace = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=90,
                    tokens=[13],
                    extra=pb.output_pb2.RowExtra(
                        tensors=[
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                ref=shm_b,
                                token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                            )
                        ]
                    ),
                )
            ],
            frame_seq=4,
        )
        await decoder.decode(f4_replace, unlink_shm=True)
        assert unlinked_names == ["trtllm_eng_stream_a"]

        # clear_handle unlinks validated shm_b because unlink_on_clear was armed.
        decoder.clear_handle(90)
        assert unlinked_names == ["trtllm_eng_stream_a", "trtllm_eng_stream_b"]

    asyncio.run(_run_blob_and_decoder_checks())
