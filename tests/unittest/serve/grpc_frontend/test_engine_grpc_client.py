# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the core trtllm.engine.v1 gRPC client package."""

from __future__ import annotations

import ast
import asyncio
import collections
import contextlib
import json
import struct
import threading
import time
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest
from google.protobuf.message import Message as ProtoMessage
from grpc_health.v1 import health_pb2, health_pb2_grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.llmapi.engine_client.grpc import frame_decoder as frame_decoder_mod
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import (
    CapabilityCache,
    check_param_domain,
    compare_tokenizer_fingerprint,
    compute_local_tokenizer_fingerprint,
    describe_param_domain,
)
from tensorrt_llm.llmapi.engine_client.grpc.control import (
    HEALTH_SERVICE_LIVENESS,
    HEALTH_SERVICE_READINESS,
    ControlClient,
    iteration_stats_proto_to_native,
    load_info_proto_to_iteration_stat,
)
from tensorrt_llm.llmapi.engine_client.grpc.errors import (
    EngineProtocolError,
    EngineRequestError,
    EngineStartupError,
    error_code_to_http_status,
    error_info_to_exception,
    is_client_fault_error_code,
    redact_addresses,
)
from tensorrt_llm.llmapi.engine_client.grpc.frame_decoder import (
    _MAX_CONTINUATION_ENTRIES,
    _MAX_PROMPT_LOGPROBS_TOPK_ENTRIES,
    DecodedRow,
    FrameDecoder,
    decode_prompt_logprobs_proto,
    finish_reason_to_str,
)
from tensorrt_llm.llmapi.engine_client.grpc.handoff import (
    ClientDisaggregatedParams,
    ClientScheduleStyle,
    disaggregated_params_to_proto,
    signed_handoff_to_disaggregated_params,
    signed_handoff_to_http_dict,
)
from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import (
    RequestMapper,
    apply_prompt_truncation,
    tokenize_stop_sequences,
)
from tensorrt_llm.llmapi.engine_client.grpc.session import RequestStream, SessionClient
from tensorrt_llm.scheduling_params import SchedulingParams

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


class _DummyTokenizer:
    eos_token_id = 2
    bos_token_id = 1
    pad_token_id = 0
    vocab_size = 100

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + (ord(ch) % 20) for ch in text]


def _make_caps(*, allow_logit_bias: bool = False) -> pb.capabilities_pb2.Capabilities:
    return pb.capabilities_pb2.Capabilities(
        model=pb.capabilities_pb2.ModelCapabilities(
            engine_name="test-custom-engine",
            engine_build="0.1",
            vocab_size=100,
            max_seq_len=64,
            max_num_tokens=32,
            max_batch_size=8,
            chunked_prefill=False,
            eos_token_ids=[2],
            bos_token_id=1,
            pad_token_id=0,
        ),
        sampling=pb.capabilities_pb2.SamplingCapabilities(
            max_num_sequences=4,
            temperature=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                max_value=2.0,
            ),
            top_p=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                max_value=1.0,
                min_exclusive=True,
            ),
            top_k=pb.capabilities_pb2.Uint32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                min_value=0,
                max_value=64,
            ),
            presence_penalty=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY,
                values=[0.0],
            ),
            seed=pb.capabilities_pb2.Uint64ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
            ),
            logit_bias=pb.capabilities_pb2.LogitBiasCapability(
                supported=allow_logit_bias, max_entries=8
            ),
        ),
        stop=pb.capabilities_pb2.StopCapabilities(
            min_tokens=pb.capabilities_pb2.Uint32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
            ),
            max_sequences=4,
            max_sequence_len=4,
            bad_sequences=False,
        ),
        logprobs=pb.capabilities_pb2.LogprobsCapabilities(
            max_top_k=5,
            rank=False,
            modes=[pb.request_pb2.LOGPROBS_MODE_RAW],
            prompt=pb.capabilities_pb2.PromptLogprobsCapability(supported=True, max_top_k=2),
        ),
        guided=pb.capabilities_pb2.GuidedDecodingCapabilities(
            kinds=[pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_SCHEMA]
        ),
        metrics=pb.capabilities_pb2.MetricsCapabilities(
            perf=True, time_breakdown=True, iteration_stats=True
        ),
        sched=pb.capabilities_pb2.SchedulingCapabilities(
            priority=pb.capabilities_pb2.PriorityCapability(supported=True),
            queue_age=False,
        ),
        kv=pb.capabilities_pb2.KvCapabilities(cache_salt=True),
    )


def test_package_lazy_exports_and_error_mappings() -> None:
    import tensorrt_llm.llmapi.engine_client.grpc as pkg

    assert "SessionClient" in dir(pkg)
    assert pkg.SessionClient is SessionClient

    # Layering contract: the pure protocol client package never imports serve/commands.
    pkg_dir = Path(pkg.__file__ or "").resolve().parent
    assert pkg_dir.is_dir()
    for py_path in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(
                        ("tensorrt_llm.serve", "tensorrt_llm.commands")
                    ), f"{py_path.name} must not import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith(
                    ("tensorrt_llm.serve", "tensorrt_llm.commands")
                ), f"{py_path.name} must not import from {node.module}"

    assert error_code_to_http_status(pb.common_pb2.ERROR_CODE_UNSUPPORTED) == HTTPStatus.BAD_REQUEST
    assert (
        error_code_to_http_status(pb.common_pb2.ERROR_CODE_OVERLOADED)
        == HTTPStatus.SERVICE_UNAVAILABLE
    )
    assert is_client_fault_error_code(pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG)
    assert not is_client_fault_error_code(pb.common_pb2.ERROR_CODE_ENGINE_DEAD)
    assert (
        redact_addresses("failed connecting ipv4:10.0.0.1:9000 at 10.0.0.1:9000", "10.0.0.1:9000")
        == "failed connecting <engine> at <engine>"
    )
    # Bare short hostnames must be boundary-anchored so common words are never corrupted.
    assert (
        redact_addresses("unsupported feature on port:50051 (host port)", "port:50051")
        == "unsupported feature on <engine> (host <engine>)"
    )
    assert (
        redact_addresses(
            "failed dns://10.0.0.2/my-engine.local:50051 at my-engine.local",
            "dns://10.0.0.2/my-engine.local:50051",
        )
        == "failed <engine> at <engine>"
    )
    assert (
        redact_addresses(
            "unsupported on dns://port/my-engine.local:50051 (authority port)",
            "dns://port/my-engine.local:50051",
        )
        == "unsupported on <engine> (authority <engine>)"
    )

    err = error_info_to_exception(
        pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            message="bad field at 127.0.0.1:9999",
            field="sampling.temperature",
        ),
        target="127.0.0.1:9999",
    )
    assert err.http_status == HTTPStatus.BAD_REQUEST
    assert err.field == "sampling.temperature"
    assert "127.0.0.1:9999" not in str(err)


def test_tokenizer_fingerprint_and_param_domains(tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_text('{"version":"1"}', encoding="utf-8")
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [2, 9]}), encoding="utf-8"
    )
    tok = _DummyTokenizer()

    local_fp = compute_local_tokenizer_fingerprint(tok, tmp_path)
    assert local_fp.vocab_size == 100
    assert local_fp.eos_token_ids == (2, 9)
    assert local_fp.bos_token_id == 1
    assert len(local_fp.files_sha256) == 32

    proto_fp = local_fp.to_proto()
    assert compare_tokenizer_fingerprint(local_fp, proto_fp) == []

    caps = _make_caps()
    caps.tokenizer.CopyFrom(proto_fp)
    cache = CapabilityCache(caps)
    assert cache.check_tokenizer_fingerprint(tok, tmp_path, strict=True) == []

    bad_proto = pb.capabilities_pb2.TokenizerFingerprint(
        vocab_size=99, eos_token_ids=[2], files_sha256=b"\x00" * 32
    )
    caps_bad = _make_caps()
    caps_bad.tokenizer.CopyFrom(bad_proto)
    with pytest.raises(EngineStartupError, match="vocab_size"):
        CapabilityCache(caps_bad).check_tokenizer_fingerprint(tok, tmp_path, strict=True)

    # Without local tokenizer files the proxy still compares the in-memory fields and ignores
    # only the file hashes.
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy

    proxy = object.__new__(GenerationExecutorGrpcProxy)
    proxy._check_fingerprint = True
    proxy._verify_tokenizer_files = False
    proxy._tokenizer = tok
    proxy._hf_model_dir = str(tmp_path)
    proxy._tokenizer_dir = ""
    files_only_proto = pb.capabilities_pb2.TokenizerFingerprint()
    files_only_proto.CopyFrom(proto_fp)
    files_only_proto.files_sha256 = b"\x00" * 32
    caps_files_only = _make_caps()
    caps_files_only.tokenizer.CopyFrom(files_only_proto)
    proxy._capabilities = CapabilityCache(caps_files_only)
    proxy._verify_tokenizer_fingerprint()
    proxy._capabilities = CapabilityCache(caps_bad)
    with pytest.raises(EngineStartupError, match="vocab_size"):
        proxy._verify_tokenizer_fingerprint()

    rng = pb.capabilities_pb2.FloatParamDomain(
        kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
        min_value=0.0,
        max_value=1.0,
        min_exclusive=True,
    )
    assert describe_param_domain(rng) == "(0.0, 1.0]"
    check_param_domain("top_p", 0.5, rng, is_float=True)
    with pytest.raises(ValueError, match="outside engine domain"):
        check_param_domain("top_p", 0.0, rng, is_float=True)

    no_eff = pb.capabilities_pb2.FloatParamDomain(
        kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY, values=[0.0]
    )
    check_param_domain("presence_penalty", 0.0, no_eff, is_float=True)
    with pytest.raises(ValueError, match="no-effect"):
        check_param_domain("presence_penalty", 0.5, no_eff, is_float=True)


def test_request_mapper_and_capability_validation() -> None:
    tok = _DummyTokenizer()
    cache = CapabilityCache(_make_caps(allow_logit_bias=False))
    mapper = RequestMapper(cache, tokenizer=tok, extra_eos_token_ids=[2, 5])

    assert apply_prompt_truncation([1, 2, 3, 4], SimpleNamespace(truncate_prompt_tokens=2)) == [
        3,
        4,
    ]
    stops = tokenize_stop_sequences(tok, stop_token_ids=[3], stop_strings=["ab"], extra_eos_ids=[5])
    assert [lbl for lbl, _ in stops] == [3, "ab", 5]

    sp = SimpleNamespace(
        n=1,
        best_of=1,
        temperature=0.7,
        top_p=0.9,
        top_k=16,
        presence_penalty=0.0,
        max_tokens=16,
        min_tokens=1,
        stop=["ab"],
        logprobs=2,
        prompt_logprobs=1,
        logprobs_simple_format=False,
        prompt_logprobs_simple_format=False,
        return_perf_metrics=True,
        _request_provided_fields=frozenset({"temperature", "top_p", "top_k", "presence_penalty"}),
    )
    mapped = mapper.prepare_request(
        handle=7,
        request_id="req-1",
        prompt_token_ids=[1, 2, 3],
        sampling_params=sp,
        streaming=True,
        priority=0.5,
        cache_salt="salt-1",
        trace_headers={"traceparent": "00-abc-def-01"},
        validate=True,
    )
    req = mapped.request
    assert req.handle == 7
    assert req.phase == pb.common_pb2.PHASE_AGGREGATED
    assert req.sampling.temperature == pytest.approx(0.7)
    assert req.stop.end_id == 2
    assert req.stop.max_tokens == 16
    assert req.output.logprobs == 2
    assert req.output.logprob_rank is False  # engine caps.logprobs.rank == False
    assert req.output.metrics.perf is True
    assert req.kv.cache_salt == "salt-1"
    assert req.trace.traceparent == "00-abc-def-01"

    # Unsupported logit_bias fails fast before wire submit.
    with pytest.raises(ValueError, match="sampling.logit_bias is not supported"):
        mapper.prepare_request(
            handle=8,
            prompt_token_ids=[1, 2],
            sampling_params=sp,
            logit_bias={"1": 1.0},
            validate=True,
        )

    # Out-of-range temperature fails fast.
    sp_bad_temp = SimpleNamespace(temperature=5.0, max_tokens=4)
    with pytest.raises(ValueError, match="sampling.temperature"):
        mapper.prepare_request(handle=9, prompt_token_ids=[1, 2], sampling_params=sp_bad_temp)

    # Disagg on an engine without CAP-15 fails fast; LoRA / Beam / ThinkingBudget are rejected.
    with pytest.raises(ValueError, match="disagg"):
        mapper.prepare_request(
            handle=10,
            prompt_token_ids=[1, 2],
            disaggregated_params=ClientDisaggregatedParams(
                request_type="context_only", disagg_request_id=42
            ),
        )
    with pytest.raises(ValueError, match="lora_request"):
        mapper.prepare_request(handle=11, prompt_token_ids=[1, 2], lora_request=object())
    with pytest.raises(ValueError, match="beam search"):
        mapper.prepare_request(
            handle=12,
            prompt_token_ids=[1, 2],
            sampling_params=SimpleNamespace(use_beam_search=True),
        )
    with pytest.raises(ValueError, match="thinking_token_budget"):
        mapper.prepare_request(
            handle=13,
            prompt_token_ids=[1, 2],
            sampling_params=SimpleNamespace(thinking_token_budget=16),
        )

    # logprobs_mode mapping: supported raw mode succeeds, unsupported/unknown modes fail fast.
    sp_lp_raw = SimpleNamespace(
        logprobs=1,
        logprobs_mode="raw",
        max_tokens=4,
        _request_provided_fields=frozenset({"logprobs", "logprobs_mode"}),
    )
    mapped_lp_raw = mapper.prepare_request(
        handle=14, prompt_token_ids=[1, 2], sampling_params=sp_lp_raw, validate=True
    )
    assert mapped_lp_raw.request.sampling.logprobs_mode == pb.request_pb2.LOGPROBS_MODE_RAW

    sp_lp_proc = SimpleNamespace(
        logprobs=1,
        logprobs_mode="processed",
        max_tokens=4,
        _request_provided_fields=frozenset({"logprobs", "logprobs_mode"}),
    )
    with pytest.raises(ValueError, match="sampling.logprobs_mode"):
        mapper.prepare_request(
            handle=15, prompt_token_ids=[1, 2], sampling_params=sp_lp_proc, validate=True
        )

    sp_lp_unknown = SimpleNamespace(
        logprobs=1,
        logprobs_mode="bogus_mode",
        max_tokens=4,
        _request_provided_fields=frozenset({"logprobs", "logprobs_mode"}),
    )
    with pytest.raises(ValueError, match="unrecognized"):
        mapper.prepare_request(
            handle=16, prompt_token_ids=[1, 2], sampling_params=sp_lp_unknown, validate=True
        )


def test_request_mapper_omitted_defaults_extra_eos_and_mistral_tokenizer() -> None:
    tok = _DummyTokenizer()

    # Omitted OpenAI defaults (temperature=1.0, top_p=1.0):
    # - forwarded when engine declares a supported domain accepting 1.0,
    # - left unset when capability is absent, UNSUPPORTED, or VALUES{0.0},
    # - explicitly supplied values still fail fast when unsupported/out of domain.
    sp_omitted = SimpleNamespace(
        temperature=1.0,
        top_p=1.0,
        max_tokens=4,
        _request_provided_fields=frozenset(),
    )
    caps_supported = _make_caps()
    mapper_supported = RequestMapper(CapabilityCache(caps_supported), tokenizer=tok)
    req_supported = mapper_supported.prepare_request(
        handle=100, prompt_token_ids=[1, 2], sampling_params=sp_omitted, validate=True
    ).request
    assert req_supported.sampling.HasField("temperature")
    assert req_supported.sampling.temperature == pytest.approx(1.0)
    assert req_supported.sampling.HasField("top_p")
    assert req_supported.sampling.top_p == pytest.approx(1.0)

    caps_absent = _make_caps()
    caps_absent.sampling.ClearField("temperature")
    caps_absent.sampling.ClearField("top_p")
    mapper_absent = RequestMapper(CapabilityCache(caps_absent), tokenizer=tok)
    req_absent = mapper_absent.prepare_request(
        handle=101, prompt_token_ids=[1, 2], sampling_params=sp_omitted, validate=True
    ).request
    assert not req_absent.sampling.HasField("temperature")
    assert not req_absent.sampling.HasField("top_p")

    caps_unsup = _make_caps()
    caps_unsup.sampling.temperature.CopyFrom(
        pb.capabilities_pb2.FloatParamDomain(kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED)
    )
    caps_unsup.sampling.top_p.CopyFrom(
        pb.capabilities_pb2.FloatParamDomain(kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED)
    )
    mapper_unsup = RequestMapper(CapabilityCache(caps_unsup), tokenizer=tok)
    req_unsup = mapper_unsup.prepare_request(
        handle=1, prompt_token_ids=[1, 2], sampling_params=sp_omitted, validate=True
    ).request
    assert not req_unsup.sampling.HasField("temperature")
    assert not req_unsup.sampling.HasField("top_p")

    caps_zero_only = _make_caps()
    caps_zero_only.sampling.temperature.CopyFrom(
        pb.capabilities_pb2.FloatParamDomain(
            kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES, values=[0.0]
        )
    )
    caps_zero_only.sampling.top_p.CopyFrom(
        pb.capabilities_pb2.FloatParamDomain(
            kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES, values=[0.0]
        )
    )
    mapper_zero = RequestMapper(CapabilityCache(caps_zero_only), tokenizer=tok)
    req_zero = mapper_zero.prepare_request(
        handle=2, prompt_token_ids=[1, 2], sampling_params=sp_omitted, validate=True
    ).request
    assert not req_zero.sampling.HasField("temperature")
    assert not req_zero.sampling.HasField("top_p")

    sp_explicit = SimpleNamespace(
        temperature=1.0,
        max_tokens=4,
        _request_provided_fields=frozenset({"temperature"}),
    )
    for reject_handle, reject_mapper in (
        (102, mapper_absent),
        (103, mapper_unsup),
        (3, mapper_zero),
    ):
        with pytest.raises(ValueError, match="sampling.temperature"):
            reject_mapper.prepare_request(
                handle=reject_handle,
                prompt_token_ids=[1, 2],
                sampling_params=sp_explicit,
                validate=True,
            )

    # _fill_stop injects extra_eos_token_ids even when sampling_params is None, and raises
    # ValueError (no silent truncation) when user stops + extra EOS exceed max_sequences.
    caps_stop = _make_caps()
    caps_stop.stop.max_sequences = 2
    mapper_stop = RequestMapper(
        CapabilityCache(caps_stop), tokenizer=tok, extra_eos_token_ids=[2, 5, 6]
    )
    mapped_none_sp = mapper_stop.prepare_request(
        handle=4, prompt_token_ids=[1, 2], sampling_params=None, validate=True
    )
    assert [list(s.tokens) for s in mapped_none_sp.request.stop.sequences] == [[5], [6]]
    assert mapped_none_sp.stop_sequence_entries == [(5, (5,)), (6, (6,))]

    sp_overflow = SimpleNamespace(stop_token_ids=[7], max_tokens=4)
    with pytest.raises(ValueError, match="exceeding engine max_sequences=2"):
        mapper_stop.prepare_request(
            handle=5, prompt_token_ids=[1, 2], sampling_params=sp_overflow, validate=True
        )

    # _encode_text_no_special prefers outer Mistral-style wrapper.encode(..., add_special_tokens=False)
    # and falls back to inner encode(text, bos=False, eos=False) when outer lacks encode().
    class _InnerTekken:
        def __init__(self) -> None:
            self.calls: list[tuple[str, bool, bool]] = []

        def encode(self, text: str, *, bos: bool = True, eos: bool = True) -> list[int]:
            self.calls.append((text, bos, eos))
            out = [30, 31]
            if bos:
                out = [1] + out
            if eos:
                out = out + [2]
            return out

    class _OuterMistralWrapper:
        def __init__(self, inner: _InnerTekken) -> None:
            self.tokenizer = inner
            self.outer_calls: list[tuple[str, bool]] = []

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            self.outer_calls.append((text, add_special_tokens))
            return [40, 41] if not add_special_tokens else [1, 40, 41, 2]

    inner_tekken = _InnerTekken()
    outer_wrapper = _OuterMistralWrapper(inner_tekken)
    entries_outer = tokenize_stop_sequences(outer_wrapper, stop_strings=["END"])
    assert entries_outer == [("END", (40, 41))]
    assert outer_wrapper.outer_calls == [("END", False)]
    assert inner_tekken.calls == []

    inner_only_wrapper = SimpleNamespace(tokenizer=inner_tekken)
    entries_inner = tokenize_stop_sequences(inner_only_wrapper, stop_strings=["END"])
    assert entries_inner == [("END", (30, 31))]
    assert inner_tekken.calls == [("END", False, False)]


def _make_sched_caps(
    *,
    parallel: pb.capabilities_pb2.ParallelCapabilities | None,
    dp_targeting: bool = False,
) -> pb.capabilities_pb2.Capabilities:
    caps = _make_caps()
    caps.sched.dp_targeting = dp_targeting
    caps.sched.agent_hierarchy = True
    caps.sched.subagent_affinity = True
    if parallel is not None:
        caps.parallel.CopyFrom(parallel)
    return caps


_NO_ADP = pb.capabilities_pb2.ParallelCapabilities(
    tp=1, attention_dp_size=1, attention_dp_enabled=False
)


def _map_sched(
    caps: pb.capabilities_pb2.Capabilities, sched: SchedulingParams, *, validate: bool
) -> pb.request_pb2.Request:
    mapper = RequestMapper(CapabilityCache(caps), tokenizer=_DummyTokenizer())
    return mapper.prepare_request(
        handle=1,
        prompt_token_ids=[1, 2, 3],
        sampling_params=SimpleNamespace(max_tokens=4),
        scheduling_params=sched,
        validate=validate,
    ).request


@pytest.mark.parametrize(
    "parallel",
    [
        _NO_ADP,
        pb.capabilities_pb2.ParallelCapabilities(attention_dp_size=4, attention_dp_enabled=False),
        pb.capabilities_pb2.ParallelCapabilities(attention_dp_size=1, attention_dp_enabled=True),
    ],
    ids=["adp_off_size1", "adp_off_size4", "adp_on_size1"],
)
@pytest.mark.parametrize("dp_rank", [0, None])
def test_request_mapper_omits_dp_targeting_without_attention_dp(
    parallel: pb.capabilities_pb2.ParallelCapabilities, dp_rank: int | None
) -> None:
    caps = _make_sched_caps(parallel=parallel)
    req = _map_sched(
        caps,
        SchedulingParams(attention_dp_rank=dp_rank, attention_dp_relax=False),
        validate=True,
    )
    assert not req.HasField("sched")


def test_request_mapper_dp_targeting_kept_when_it_has_effect() -> None:
    sched_rank1 = SchedulingParams(attention_dp_rank=1, attention_dp_relax=False)
    sched_rank0 = SchedulingParams(attention_dp_rank=0, attention_dp_relax=False)

    # A nonzero rank on an engine without attention DP is still sent, and rejected.
    no_adp_caps = _make_sched_caps(parallel=_NO_ADP)
    req = _map_sched(no_adp_caps, sched_rank1, validate=False)
    assert req.sched.attention_dp_rank == 1
    assert req.sched.HasField("attention_dp_relax") and not req.sched.attention_dp_relax
    with pytest.raises(ValueError, match="sched.attention_dp_rank is not supported"):
        _map_sched(no_adp_caps, sched_rank1, validate=True)

    # Engines that accept DP targeting receive rank 0 unchanged, whatever their topology.
    for parallel in (
        pb.capabilities_pb2.ParallelCapabilities(attention_dp_size=4, attention_dp_enabled=True),
        _NO_ADP,
    ):
        targeting_caps = _make_sched_caps(parallel=parallel, dp_targeting=True)
        req = _map_sched(targeting_caps, sched_rank0, validate=True)
        assert req.sched.HasField("attention_dp_rank") and req.sched.attention_dp_rank == 0
        assert req.sched.HasField("attention_dp_relax") and not req.sched.attention_dp_relax

    with pytest.raises(ValueError, match=r"attention_dp_rank must be in \[0, 4\), got 4"):
        _map_sched(
            _make_sched_caps(
                parallel=pb.capabilities_pb2.ParallelCapabilities(
                    attention_dp_size=4, attention_dp_enabled=True
                ),
                dp_targeting=True,
            ),
            SchedulingParams(attention_dp_rank=4, attention_dp_relax=False),
            validate=True,
        )


@pytest.mark.parametrize(
    "parallel",
    [
        None,
        pb.capabilities_pb2.ParallelCapabilities(attention_dp_size=4, attention_dp_enabled=True),
        pb.capabilities_pb2.ParallelCapabilities(attention_dp_enabled=True),
    ],
    ids=["topology_unreported", "adp_on_size4", "adp_on_size_unset"],
)
def test_request_mapper_sends_rank0_when_attention_dp_may_be_active(
    parallel: pb.capabilities_pb2.ParallelCapabilities | None,
) -> None:
    # Rank 0 can matter here, so it is sent and an engine without DP targeting rejects it.
    caps = _make_sched_caps(parallel=parallel)
    sched = SchedulingParams(attention_dp_rank=0, attention_dp_relax=False)
    req = _map_sched(caps, sched, validate=False)
    assert req.sched.HasField("attention_dp_rank") and req.sched.attention_dp_rank == 0
    assert req.sched.HasField("attention_dp_relax") and not req.sched.attention_dp_relax
    with pytest.raises(ValueError, match="sched.attention_dp_rank is not supported"):
        _map_sched(caps, sched, validate=True)


def test_request_mapper_keeps_other_sched_fields_when_dp_fields_omitted() -> None:
    caps = _make_sched_caps(parallel=_NO_ADP)
    req = _map_sched(
        caps,
        SchedulingParams(
            attention_dp_rank=0,
            attention_dp_relax=False,
            agent_hierarchy=[("planner", 7)],
            subagent_affinity_id="session-a",
        ),
        validate=True,
    )
    assert req.HasField("sched")
    assert not req.sched.HasField("attention_dp_rank")
    assert not req.sched.HasField("attention_dp_relax")
    assert [(n.agent_type, n.node_id) for n in req.sched.agent_hierarchy] == [("planner", 7)]
    assert req.sched.subagent_affinity_id == "session-a"


def test_frame_decoder_tokens_logprobs_and_prompt_logprobs() -> None:
    assert finish_reason_to_str(pb.common_pb2.FINISH_REASON_END_ID) == "stop"
    assert finish_reason_to_str(pb.common_pb2.FINISH_REASON_LENGTH) == "length"

    decoder = FrameDecoder()
    plp1 = pb.output_pb2.PromptLogprobs(
        start=0,
        count=1,
        ids=struct.pack("<i", 10),
        sampled=struct.pack("<f", -0.5),
        has_more=True,
    )
    plp2 = pb.output_pb2.PromptLogprobs(
        start=1,
        count=1,
        ids=struct.pack("<i", 11),
        sampled=struct.pack("<f", -0.25),
        has_more=False,
    )
    f1 = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=1,
                seq=0,
                tokens=[20, 21],
                lp_sampled=[0.0, -0.3],
                lp_rank=[0, 1],
                lp_topk=[[], [(21, -0.3)]],
                cum_logprob=-0.3,
                row_flags=(
                    wire_codec.ROW_FLAG_FIRST_ROW
                    | wire_codec.ROW_FLAG_HAS_EXTRA
                    | wire_codec.ROW_FLAG_HAS_LOGPROBS
                    | wire_codec.ROW_FLAG_OMIT_FIRST_LOGPROB
                    | wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
                ),
                extra=pb.output_pb2.RowExtra(
                    prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=plp1)
                ),
            )
        ],
        frame_seq=1,
    )
    rows1 = decoder.decode(f1)
    assert len(rows1) == 1
    assert rows1[0].tokens == [20, 21]
    assert rows1[0].omit_first_logprob is True
    assert rows1[0].lp_sampled == pytest.approx([-0.3])
    assert rows1[0].prompt_logprobs is None

    f2 = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=1,
                seq=0,
                tokens=[22],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=(
                    wire_codec.ROW_FLAG_HAS_EXTRA
                    | wire_codec.ROW_FLAG_SEQ_FINAL
                    | wire_codec.ROW_FLAG_REQUEST_DONE
                ),
                extra=pb.output_pb2.RowExtra(
                    prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=plp2)
                ),
            )
        ],
        frame_seq=2,
    )
    rows2 = decoder.decode(f2)
    assert rows2[0].all_token_ids == [20, 21, 22]
    assert rows2[0].prompt_logprobs is not None
    assert rows2[0].prompt_logprobs.ids == [10, 11]
    assert decoder.get_state(1, 0) is None

    # Beam replace_from is rejected on the non-beam aggregated decoder.
    f_beam = wire_codec.encode_frame(
        [wire_codec.FrameRow(handle=2, seq=0, tokens=[30], replace_from=0)], frame_seq=3
    )
    with pytest.raises(EngineProtocolError, match="replace_from"):
        decoder.decode(f_beam)


def test_session_and_control_client_roundtrip_batching_cancel_and_stats() -> None:
    async def _run() -> None:
        caps = _make_caps()
        received_batches: list[list[int]] = []
        cancelled: list[int] = []
        seen_progress: list[int] = []
        seen_standalone_progress: list[int] = []
        seen_health_services: list[str] = []
        cancel_seen = asyncio.Event()
        standalone_progress_seen = asyncio.Event()
        readiness_serving = True

        class _HealthSvc(health_pb2_grpc.HealthServicer):
            async def Check(
                self,
                request: health_pb2.HealthCheckRequest,
                context: grpc.aio.ServicerContext[object, object],
            ) -> health_pb2.HealthCheckResponse:
                del context
                seen_health_services.append(request.service)
                if request.service == HEALTH_SERVICE_READINESS and not readiness_serving:
                    return health_pb2.HealthCheckResponse(
                        status=health_pb2.HealthCheckResponse.NOT_SERVING
                    )
                return health_pb2.HealthCheckResponse(status=health_pb2.HealthCheckResponse.SERVING)

        class _ControlSvc(grpc_stubs.ControlServiceServicer):
            async def GetInfo(
                self,
                request: object,
                context: grpc.aio.ServicerContext[object, object],
            ) -> pb.control_pb2.GetInfoResponse:
                del request, context
                return pb.control_pb2.GetInfoResponse(capabilities=caps)

            async def Health(
                self,
                request: object,
                context: grpc.aio.ServicerContext[object, object],
            ) -> pb.control_pb2.HealthResponse:
                del request, context
                return pb.control_pb2.HealthResponse(state=pb.control_pb2.HEALTH_STATE_SERVING)

            async def GetLoad(
                self,
                request: object,
                context: grpc.aio.ServicerContext[object, object],
            ) -> pb.control_pb2.LoadInfo:
                del request, context
                return pb.control_pb2.LoadInfo(
                    running_requests=2, queued_requests=1, kv_blocks_used=10, kv_blocks_total=100
                )

            async def GetKvCapacity(
                self,
                request: object,
                context: grpc.aio.ServicerContext[object, object],
            ) -> pb.control_pb2.KvCapacityResponse:
                del request, context
                return pb.control_pb2.KvCapacityResponse(
                    max_blocks=100, tokens_per_block=32, max_tokens=3200, host_blocks=0
                )

            async def GetIterationStats(
                self,
                request: object,
                context: grpc.aio.ServicerContext[object, object],
            ) -> pb.control_pb2.GetIterationStatsResponse:
                del request, context
                return pb.control_pb2.GetIterationStatsResponse(
                    stats=[pb.stats_pb2.IterationStats(iter=7, num_active_requests=1)]
                )

        class _SessionSvc(grpc_stubs.SessionServiceServicer):
            async def Stream(
                self,
                request_iterator: grpc.aio.StreamStreamCall[object, object],
                context: grpc.aio.ServicerContext[object, object],
            ) -> None:
                first = await request_iterator.__anext__()
                assert first.WhichOneof("payload") == "open"
                await context.write(
                    pb.session_pb2.ServerMessage(
                        accepted=pb.session_pb2.SessionAccepted(
                            version=pb.common_pb2.ProtocolVersion(
                                major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                            ),
                            session_id=42,
                            capabilities=caps,
                            limits=pb.session_pb2.SessionLimits(
                                max_submit_batch=16,
                                max_submit_bytes=1 << 20,
                                max_request_bytes=1 << 20,
                                progress_interval_frames=100,
                                progress_interval_ms=50,
                                session_stall_timeout_ms=1000,
                            ),
                        )
                    )
                )
                fseq = 0
                bseq = 0
                async for msg in request_iterator:
                    which = msg.WhichOneof("payload")
                    if which == "submit_batch":
                        bseq += 1
                        handles = [int(r.handle) for r in msg.submit_batch.requests]
                        received_batches.append(handles)
                        ack = pb.common_pb2.SubmitAck(batch_seq=bseq)
                        rows = []
                        for r in msg.submit_batch.requests:
                            if list(r.prompt_tokens) == [99]:
                                ack.rejected.append(
                                    pb.common_pb2.RejectedRequest(
                                        handle=r.handle,
                                        error=pb.common_pb2.ErrorInfo(
                                            code=pb.common_pb2.ERROR_CODE_OVERLOADED,
                                            message="busy",
                                        ),
                                    )
                                )
                            else:
                                rows.append(
                                    wire_codec.FrameRow(
                                        handle=int(r.handle),
                                        seq=0,
                                        tokens=[10, 11],
                                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                                        row_flags=(
                                            wire_codec.ROW_FLAG_FIRST_ROW
                                            | wire_codec.ROW_FLAG_SEQ_FINAL
                                            | wire_codec.ROW_FLAG_REQUEST_DONE
                                        ),
                                    )
                                )
                        fseq += 1
                        frame = wire_codec.encode_frame(rows, frame_seq=fseq, acks=[ack])
                        await context.write(pb.session_pb2.ServerMessage(frame=frame))
                    elif which == "cancel_batch":
                        if msg.cancel_batch.consumed_frame_seq:
                            seen_progress.append(int(msg.cancel_batch.consumed_frame_seq))
                        for item in msg.cancel_batch.cancels:
                            cancelled.append(int(item.handle))
                        cancel_seen.set()
                    elif which == "progress":
                        seq_num = int(msg.progress.consumed_frame_seq)
                        seen_progress.append(seq_num)
                        seen_standalone_progress.append(seq_num)
                        if seq_num >= 2:
                            standalone_progress_seen.set()

        async def _collect_stream(stream: RequestStream) -> list[DecodedRow]:
            return [row async for row in stream]

        server = grpc.aio.server()
        grpc_stubs.add_SessionServiceServicer_to_server(_SessionSvc(), server)
        grpc_stubs.add_ControlServiceServicer_to_server(_ControlSvc(), server)
        health_pb2_grpc.add_HealthServicer_to_server(_HealthSvc(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()

        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        sess: SessionClient | None = None
        try:
            ctrl = ControlClient(channel, timeout=5.0)
            assert await ctrl.is_grpc_ready()
            assert await ctrl.is_grpc_live()
            assert (
                await ctrl.grpc_health_check(HEALTH_SERVICE_READINESS)
            ) == health_pb2.HealthCheckResponse.SERVING
            assert (
                await ctrl.grpc_health_check(HEALTH_SERVICE_LIVENESS)
            ) == health_pb2.HealthCheckResponse.SERVING

            readiness_serving = False
            assert (
                await ctrl.grpc_health_check(HEALTH_SERVICE_READINESS)
            ) == health_pb2.HealthCheckResponse.NOT_SERVING
            assert not await ctrl.is_grpc_ready()
            assert await ctrl.is_grpc_live()
            assert HEALTH_SERVICE_READINESS in seen_health_services
            assert HEALTH_SERVICE_LIVENESS in seen_health_services
            readiness_serving = True

            load = await ctrl.get_load()
            assert load_info_proto_to_iteration_stat(load)["numActiveRequests"] == 2
            stats_resp = await ctrl.get_iteration_stats()
            assert iteration_stats_proto_to_native(stats_resp.stats[0])["iter"] == 7
            cap_resp = await ctrl.get_kv_capacity()
            assert cap_resp.tokens_per_block == 32

            sess = SessionClient(channel, endpoint=f"127.0.0.1:{port}")
            st = await sess.open(timeout=5.0)
            assert st.session_id == 42

            # Submit two requests in the same event-loop turn -> coalesced into one SubmitBatch.
            r1 = pb.request_pb2.Request(
                prompt_tokens=[1, 2],
                phase=pb.common_pb2.PHASE_AGGREGATED,
                stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
            )
            r2 = pb.request_pb2.Request(
                prompt_tokens=[99],
                phase=pb.common_pb2.PHASE_AGGREGATED,
                stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
            )
            s1 = sess.submit(r1)
            s2 = sess.submit(r2)

            rows1 = await asyncio.wait_for(_collect_stream(s1), timeout=10.0)
            assert len(rows1) == 1
            assert rows1[0].all_token_ids == [10, 11]
            with pytest.raises(EngineRequestError) as exc_info:
                await asyncio.wait_for(s2.wait_accepted(), timeout=10.0)
            assert exc_info.value.code == pb.common_pb2.ERROR_CODE_OVERLOADED
            assert len(received_batches) == 1
            assert len(received_batches[0]) == 2

            sess.cancel(999)
            await asyncio.wait_for(cancel_seen.wait(), timeout=10.0)
            assert 999 in cancelled
            assert seen_progress and seen_progress[-1] >= 1

            # Submit one more request with no subsequent cancel -> periodic Progress timer fires
            # (progress_interval_frames=100 ensures the timer, not the frame threshold, triggers it).
            s3 = sess.submit(
                pb.request_pb2.Request(
                    prompt_tokens=[1, 2],
                    phase=pb.common_pb2.PHASE_AGGREGATED,
                    stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
                )
            )
            rows3 = await asyncio.wait_for(_collect_stream(s3), timeout=10.0)
            assert len(rows3) == 1
            await asyncio.wait_for(standalone_progress_seen.wait(), timeout=10.0)
            assert seen_standalone_progress and seen_standalone_progress[-1] >= 2
        finally:
            if sess is not None:
                await sess.close(cancel_inflight=True)
            await channel.close()
            await server.stop(grace=0.5)

    asyncio.run(_run())


def test_session_submit_ack_batch_seq_zero_does_not_crash_reader_loop() -> None:
    """Proto3 SubmitAck(batch_seq=0) must be accepted cleanly without crashing _reader_loop."""

    async def _run() -> None:
        caps = _make_caps()

        class _ZeroBatchSeqSessionSvc(grpc_stubs.SessionServiceServicer):
            async def Stream(
                self,
                request_iterator: grpc.aio.StreamStreamCall[object, object],
                context: grpc.aio.ServicerContext[object, object],
            ) -> None:
                first = await request_iterator.__anext__()
                assert first.WhichOneof("payload") == "open"
                await context.write(
                    pb.session_pb2.ServerMessage(
                        accepted=pb.session_pb2.SessionAccepted(
                            version=pb.common_pb2.ProtocolVersion(
                                major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                            ),
                            session_id=77,
                            capabilities=caps,
                            limits=pb.session_pb2.SessionLimits(
                                max_submit_batch=16,
                                max_submit_bytes=1 << 20,
                                max_request_bytes=1 << 20,
                                progress_interval_frames=100,
                                progress_interval_ms=250,
                                session_stall_timeout_ms=2000,
                            ),
                        )
                    )
                )
                fseq = 0
                async for msg in request_iterator:
                    if msg.WhichOneof("payload") == "submit_batch":
                        req = msg.submit_batch.requests[0]
                        # Explicit proto3 default batch_seq=0 ack followed by completion frame.
                        await context.write(
                            pb.session_pb2.ServerMessage(
                                submit_ack=pb.common_pb2.SubmitAck(batch_seq=0)
                            )
                        )
                        fseq += 1
                        frame = wire_codec.encode_frame(
                            [
                                wire_codec.FrameRow(
                                    handle=int(req.handle),
                                    seq=0,
                                    tokens=[10, 2],
                                    finish=pb.common_pb2.FINISH_REASON_END_ID,
                                    row_flags=(
                                        wire_codec.ROW_FLAG_FIRST_ROW
                                        | wire_codec.ROW_FLAG_SEQ_FINAL
                                        | wire_codec.ROW_FLAG_REQUEST_DONE
                                    ),
                                )
                            ],
                            frame_seq=fseq,
                        )
                        await context.write(pb.session_pb2.ServerMessage(frame=frame))

        async def _collect_stream(stream: RequestStream) -> list[DecodedRow]:
            return [row async for row in stream]

        server = grpc.aio.server()
        grpc_stubs.add_SessionServiceServicer_to_server(_ZeroBatchSeqSessionSvc(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()

        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        sess: SessionClient | None = None
        try:
            sess = SessionClient(channel, endpoint=f"127.0.0.1:{port}")
            await sess.open(timeout=5.0)
            stream = sess.submit(
                pb.request_pb2.Request(
                    prompt_tokens=[1, 2],
                    phase=pb.common_pb2.PHASE_AGGREGATED,
                    stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
                )
            )
            await asyncio.wait_for(stream.wait_accepted(), timeout=10.0)
            rows = await asyncio.wait_for(_collect_stream(stream), timeout=10.0)
            assert len(rows) == 1
            assert rows[0].all_token_ids == [10, 2]
            assert sess.connected is True

            # same-turn submit() + cancel() short-circuits locally without
            # sending CancelBatch ahead of an unsent SubmitBatch on the wire.
            same_turn_stream = sess.submit(
                pb.request_pb2.Request(
                    prompt_tokens=[3, 4],
                    phase=pb.common_pb2.PHASE_AGGREGATED,
                    stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
                )
            )
            sess.cancel(same_turn_stream.handle)
            cancelled_rows = await asyncio.wait_for(_collect_stream(same_turn_stream), timeout=10.0)
            assert len(cancelled_rows) == 1
            assert cancelled_rows[0].finish == pb.common_pb2.FINISH_REASON_CANCELLED
            assert cancelled_rows[0].is_request_done is True
            assert same_turn_stream.cancelled_by_client is True
            assert sess.connected is True

            # explicit near-UINT64_MAX handle must not prematurely exhaust
            # subsequent allocate_handle() calls.
            high_handle = (1 << 64) - 2
            high_stream = sess.submit(
                pb.request_pb2.Request(
                    handle=high_handle,
                    prompt_tokens=[5, 6],
                    phase=pb.common_pb2.PHASE_AGGREGATED,
                    stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
                )
            )
            await asyncio.wait_for(high_stream.wait_accepted(), timeout=10.0)
            await asyncio.wait_for(_collect_stream(high_stream), timeout=10.0)
            next_auto_1 = sess.allocate_handle()
            next_auto_2 = sess.allocate_handle()
            assert next_auto_1 != high_handle and next_auto_2 != high_handle
            assert next_auto_2 == next_auto_1 + 1
        finally:
            if sess is not None:
                await sess.close(cancel_inflight=True)
            await channel.close()
            await server.stop(grace=0.5)

    asyncio.run(_run())


def test_session_client_frame_sink_mode_and_error_handling() -> None:
    """SessionClient(frame_sink=...) forwards raw FrameRows, preserves acks/stats/flow-control."""

    async def _run() -> None:
        caps = _make_caps()
        received_frames: list[tuple[int, list[wire_codec.FrameRow]]] = []
        cancelled_on_server: list[tuple[int, int]] = []
        cancel_seen = asyncio.Event()

        class _SinkSessionSvc(grpc_stubs.SessionServiceServicer):
            async def Stream(
                self,
                request_iterator: grpc.aio.StreamStreamCall[object, object],
                context: grpc.aio.ServicerContext[object, object],
            ) -> None:
                first = await request_iterator.__anext__()
                assert first.WhichOneof("payload") == "open"
                await context.write(
                    pb.session_pb2.ServerMessage(
                        accepted=pb.session_pb2.SessionAccepted(
                            version=pb.common_pb2.ProtocolVersion(
                                major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                            ),
                            session_id=88,
                            capabilities=caps,
                            limits=pb.session_pb2.SessionLimits(
                                max_submit_batch=16,
                                max_submit_bytes=1 << 20,
                                max_request_bytes=1 << 20,
                                progress_interval_frames=1,
                                progress_interval_ms=50,
                                session_stall_timeout_ms=2000,
                            ),
                        )
                    )
                )
                fseq = 0
                bseq = 0
                async for msg in request_iterator:
                    which = msg.WhichOneof("payload")
                    if which == "submit_batch":
                        bseq += 1
                        ack = pb.common_pb2.SubmitAck(batch_seq=bseq)
                        rows: list[wire_codec.FrameRow] = []
                        for r in msg.submit_batch.requests:
                            h = int(r.handle)
                            if list(r.prompt_tokens) == [99]:
                                # Emit FINISH_REASON_ERROR without ROW_FLAG_REQUEST_DONE to
                                # verify sink mode pops _inflight and issues cancel().
                                rows.append(
                                    wire_codec.FrameRow(
                                        handle=h,
                                        seq=0,
                                        tokens=[],
                                        finish=pb.common_pb2.FINISH_REASON_ERROR,
                                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW
                                        | wire_codec.ROW_FLAG_HAS_EXTRA,
                                        extra=pb.output_pb2.RowExtra(
                                            error=pb.common_pb2.ErrorInfo(
                                                code=pb.common_pb2.ERROR_CODE_INTERNAL,
                                                message="boom",
                                            )
                                        ),
                                    )
                                )
                            else:
                                rows.append(
                                    wire_codec.FrameRow(
                                        handle=h,
                                        seq=0,
                                        tokens=[10, 11],
                                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                                        row_flags=(
                                            wire_codec.ROW_FLAG_FIRST_ROW
                                            | wire_codec.ROW_FLAG_SEQ_FINAL
                                            | wire_codec.ROW_FLAG_REQUEST_DONE
                                        ),
                                    )
                                )
                        # Include an unknown handle row that must be filtered out by SessionClient.
                        rows.append(
                            wire_codec.FrameRow(
                                handle=999999,
                                seq=0,
                                tokens=[42],
                                finish=pb.common_pb2.FINISH_REASON_END_ID,
                                row_flags=wire_codec.ROW_FLAG_REQUEST_DONE,
                            )
                        )
                        fseq += 1
                        frame = wire_codec.encode_frame(
                            rows,
                            frame_seq=fseq,
                            acks=[ack],
                            iteration_stats=[
                                pb.stats_pb2.IterationStats(iter=fseq, num_active_requests=1)
                            ],
                        )
                        await context.write(pb.session_pb2.ServerMessage(frame=frame))
                    elif which == "cancel_batch":
                        for item in msg.cancel_batch.cancels:
                            cancelled_on_server.append((int(item.handle), int(item.reason)))
                        cancel_seen.set()

        server = grpc.aio.server()
        grpc_stubs.add_SessionServiceServicer_to_server(_SinkSessionSvc(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()

        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        sess: SessionClient | None = None
        sink_ready = asyncio.Event()

        def _sink(fseq: int, rows: list[wire_codec.FrameRow]) -> None:
            received_frames.append((fseq, rows))
            sink_ready.set()

        try:
            sess = SessionClient(
                channel,
                endpoint=f"127.0.0.1:{port}",
                want_iteration_stats=True,
                frame_sink=_sink,
            )
            await sess.open(timeout=5.0)
            s_ok = sess.submit(
                pb.request_pb2.Request(
                    prompt_tokens=[1, 2],
                    phase=pb.common_pb2.PHASE_AGGREGATED,
                    stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
                )
            )
            s_err = sess.submit(
                pb.request_pb2.Request(
                    prompt_tokens=[99],
                    phase=pb.common_pb2.PHASE_AGGREGATED,
                    stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
                )
            )
            await asyncio.wait_for(sink_ready.wait(), timeout=10.0)
            await asyncio.wait_for(s_ok.wait_accepted(), timeout=10.0)
            await asyncio.wait_for(s_err.wait_accepted(), timeout=10.0)
            await asyncio.wait_for(cancel_seen.wait(), timeout=10.0)

            assert len(received_frames) == 1
            fseq, rows = received_frames[0]
            assert fseq == 1
            assert [int(r.handle) for r in rows] == [s_ok.handle, s_err.handle]
            assert s_ok.done is True
            assert s_err.done is True
            assert sess.inflight_count == 0
            assert sess.consumed_frame_seq == 1
            assert (s_err.handle, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED) in (
                cancelled_on_server
            )
            drained_stats = sess.drain_iteration_stats()
            assert len(drained_stats) == 1 and int(drained_stats[0].iter) == 1
        finally:
            if sess is not None:
                await sess.close(cancel_inflight=True)
            await channel.close()
            await server.stop(grace=0.5)

    asyncio.run(_run())


def test_finalize_step_responses_direct_and_parity() -> None:
    """finalize_step_responses matches proxy_decode_raw_frame across logprobs, errors, and beams."""
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.codec import _decode_frame_rows
    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        ChannelTag,
        finalize_step_responses,
        pack_raw_frame,
        proxy_decode_raw_frame,
    )

    rows = [
        wire_codec.FrameRow(
            handle=11,
            seq=0,
            tokens=[5, 6],
            finish=pb.common_pb2.FINISH_REASON_END_ID,
            row_flags=(
                wire_codec.ROW_FLAG_FIRST_ROW
                | wire_codec.ROW_FLAG_SEQ_FINAL
                | wire_codec.ROW_FLAG_REQUEST_DONE
                | wire_codec.ROW_FLAG_HAS_LOGPROBS
            ),
            lp_sampled=[-0.2, -0.4],
            lp_rank=[1, 1],
            lp_topk=[[(5, -0.2), (7, -1.5)], [(6, -0.4)]],
        ),
        wire_codec.FrameRow(
            handle=12,
            seq=0,
            tokens=[],
            finish=pb.common_pb2.FINISH_REASON_ERROR,
            row_flags=wire_codec.ROW_FLAG_REQUEST_DONE | wire_codec.ROW_FLAG_HAS_EXTRA,
            extra=pb.output_pb2.RowExtra(
                error=pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_INTERNAL,
                    message="engine failed",
                )
            ),
        ),
        wire_codec.FrameRow(
            handle=13,
            seq=0,
            tokens=[10, 11],
            finish=pb.common_pb2.FINISH_REASON_END_ID,
            row_flags=(
                wire_codec.ROW_FLAG_FIRST_ROW
                | wire_codec.ROW_FLAG_SEQ_FINAL
                | wire_codec.ROW_FLAG_REQUEST_DONE
            ),
        ),
        wire_codec.FrameRow(
            handle=13,
            seq=1,
            tokens=[12, 13],
            finish=pb.common_pb2.FINISH_REASON_END_ID,
            row_flags=(
                wire_codec.ROW_FLAG_FIRST_ROW
                | wire_codec.ROW_FLAG_SEQ_FINAL
                | wire_codec.ROW_FLAG_REQUEST_DONE
            ),
        ),
    ]
    results_map = {
        11: SimpleNamespace(
            sampling_params=SimpleNamespace(
                use_beam_search=False,
                logprobs_simple_format=True,
                return_perf_metrics=False,
            )
        ),
        13: SimpleNamespace(
            sampling_params=SimpleNamespace(
                use_beam_search=True,
                logprobs_simple_format=False,
                return_perf_metrics=False,
            )
        ),
    }

    step_rsps = _decode_frame_rows(rows, 3, unlink_shm=False)
    row_errors: list[tuple[int, Exception]] = []
    finalized = finalize_step_responses(step_rsps, results_map=results_map, row_errors=row_errors)
    assert row_errors == []

    # Parity check against proxy_decode_raw_frame on the identical ServerMessage bytes.
    hmac_key = b"test-hmac-key-for-parity-check"
    frame = wire_codec.encode_frame(rows, frame_seq=3)
    raw = pack_raw_frame(
        ChannelTag.SERVER_MESSAGE,
        0,
        pb.session_pb2.ServerMessage(frame=frame).SerializeToString(),
        hmac_key=hmac_key,
    )
    via_proxy = proxy_decode_raw_frame(
        raw,
        hmac_key=hmac_key,
        results_map=results_map,
        verify_hmac=True,
    )
    assert via_proxy is not None
    assert len(finalized) == len(via_proxy) == 3

    ok_rsp, ok_proxy = finalized[0], via_proxy[0]
    assert ok_rsp.client_id == ok_proxy.client_id == 11
    assert ok_rsp.result is not None and ok_proxy.result is not None
    assert ok_rsp.result.is_final is True and ok_proxy.result.is_final is True
    assert ok_rsp.result.output_token_ids == ok_proxy.result.output_token_ids == [[5, 6]]
    assert ok_rsp.result.log_probs == [pytest.approx([-0.2, -0.4])]
    assert ok_proxy.result.log_probs == [pytest.approx([-0.2, -0.4])]

    err_rsp, err_proxy = finalized[1], via_proxy[1]
    assert isinstance(err_rsp, ErrorResponse) and isinstance(err_proxy, ErrorResponse)
    assert err_rsp.client_id == err_proxy.client_id == 12
    assert "engine failed" in err_rsp.error_msg and "engine failed" in err_proxy.error_msg

    beam_rsp, beam_proxy = finalized[2], via_proxy[2]
    assert beam_rsp.client_id == beam_proxy.client_id == 13
    assert beam_rsp.result is not None and beam_proxy.result is not None
    assert (
        beam_rsp.result.output_token_ids
        == beam_proxy.result.output_token_ids
        == [
            [10, 11],
            [12, 13],
        ]
    )
    assert beam_rsp.result.is_final is True and beam_proxy.result.is_final is True


def test_session_client_frame_sink_unknown_finish_and_exception_isolation() -> None:
    """Sink mode treats unknown finish codes as terminal error and isolates sink exceptions."""

    async def _run() -> None:
        caps = _make_caps()
        cancelled_on_server: list[tuple[int, int]] = []
        cancel_seen = asyncio.Event()

        class _BadFinishSessionSvc(grpc_stubs.SessionServiceServicer):
            async def Stream(
                self,
                request_iterator: grpc.aio.StreamStreamCall[object, object],
                context: grpc.aio.ServicerContext[object, object],
            ) -> None:
                first = await request_iterator.__anext__()
                assert first.WhichOneof("payload") == "open"
                await context.write(
                    pb.session_pb2.ServerMessage(
                        accepted=pb.session_pb2.SessionAccepted(
                            version=pb.common_pb2.ProtocolVersion(
                                major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                            ),
                            session_id=91,
                            capabilities=caps,
                            limits=pb.session_pb2.SessionLimits(
                                max_submit_batch=16,
                                max_submit_bytes=1 << 20,
                                max_request_bytes=1 << 20,
                                progress_interval_frames=1,
                                progress_interval_ms=50,
                                session_stall_timeout_ms=2000,
                            ),
                        )
                    )
                )
                fseq = 0
                bseq = 0
                async for msg in request_iterator:
                    which = msg.WhichOneof("payload")
                    if which == "submit_batch":
                        bseq += 1
                        ack = pb.common_pb2.SubmitAck(batch_seq=bseq)
                        rows: list[wire_codec.FrameRow] = []
                        for r in msg.submit_batch.requests:
                            h = int(r.handle)
                            if list(r.prompt_tokens) == [77]:
                                # Unknown finish reason without REQUEST_DONE (wire finish is uint8).
                                rows.append(
                                    wire_codec.FrameRow(
                                        handle=h,
                                        seq=0,
                                        tokens=[],
                                        finish=250,
                                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                                    )
                                )
                            else:
                                rows.append(
                                    wire_codec.FrameRow(
                                        handle=h,
                                        seq=0,
                                        tokens=[10],
                                        finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                                    )
                                )
                        fseq += 1
                        frame = wire_codec.encode_frame(rows, frame_seq=fseq, acks=[ack])
                        await context.write(pb.session_pb2.ServerMessage(frame=frame))
                    elif which == "cancel_batch":
                        for item in msg.cancel_batch.cancels:
                            cancelled_on_server.append((int(item.handle), int(item.reason)))
                        if len(cancelled_on_server) >= 2:
                            cancel_seen.set()

        server = grpc.aio.server()
        grpc_stubs.add_SessionServiceServicer_to_server(_BadFinishSessionSvc(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()

        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        sess: SessionClient | None = None
        sink_calls = 0

        def _flaky_sink(fseq: int, rows: list[wire_codec.FrameRow]) -> None:
            nonlocal sink_calls
            del fseq
            sink_calls += 1
            if any(int(r.finish) != 250 for r in rows):
                raise RuntimeError("boom in sink")

        try:
            sess = SessionClient(
                channel,
                endpoint=f"127.0.0.1:{port}",
                frame_sink=_flaky_sink,
            )
            await sess.open(timeout=5.0)
            s_unknown = sess.submit(
                pb.request_pb2.Request(
                    prompt_tokens=[77],
                    phase=pb.common_pb2.PHASE_AGGREGATED,
                    stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
                )
            )
            await asyncio.wait_for(s_unknown.wait_accepted(), timeout=5.0)
            # Wait briefly for frame delivery.
            deadline = time.monotonic() + 5.0
            while sess.inflight_count > 0 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert sess.inflight_count == 0
            assert s_unknown.done is True

            # Second request triggers sink exception; session reader must stay alive and pop inflight.
            s_sink_exc = sess.submit(
                pb.request_pb2.Request(
                    prompt_tokens=[1, 2],
                    phase=pb.common_pb2.PHASE_AGGREGATED,
                    stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
                )
            )
            await asyncio.wait_for(cancel_seen.wait(), timeout=5.0)
            assert sess.connected is True
            assert sess.inflight_count == 0
            assert s_sink_exc.done is True
            assert sink_calls == 2
            assert (s_unknown.handle, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED) in (
                cancelled_on_server
            )
            assert (s_sink_exc.handle, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED) in (
                cancelled_on_server
            )
        finally:
            if sess is not None:
                await sess.close(cancel_inflight=True)
            await channel.close()
            await server.stop(grace=0.5)

    asyncio.run(_run())


def test_grpc_proxy_edge_cases_and_contracts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify metadata-only download, stats/KV contracts, rollback, reassembly, stops, and redaction."""
    import concurrent.futures

    from tensorrt_llm.executor import (
        GenerationExecutor,
        GenerationRequest,
        GenerationResult,
        RequestError,
    )
    from tensorrt_llm.executor.zmq_wire.codec import encode_prompt_logprobs
    from tensorrt_llm.llmapi import RequestOutput
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
    from tensorrt_llm.llmapi.llm_utils import CachedModelLoader
    from tensorrt_llm.sampling_params import SamplingParams

    # Metadata-only download uses download_hf_partial and skips speculative draft downloads.
    partial_calls: list[tuple[str, list[str], str | None]] = []
    full_calls: list[str] = []

    def _fake_partial(repo: str, allow_patterns: list[str], revision: str | None = None) -> Path:
        partial_calls.append((repo, list(allow_patterns), revision))
        out = tmp_path / "partial_hf_meta"
        out.mkdir(exist_ok=True)
        return out

    def _fake_full(repo: str, revision: str | None = None) -> Path:
        del revision
        full_calls.append(repo)
        return tmp_path

    monkeypatch.setattr("tensorrt_llm.llmapi.llm_utils.download_hf_partial", _fake_partial)
    monkeypatch.setattr("tensorrt_llm.llmapi.llm_utils.download_hf_model", _fake_full)
    fake_llm_args = SimpleNamespace(
        model="org/remote-model",
        speculative_model="org/draft-model",
        backend="pytorch",
        revision=None,
        trust_remote_code=True,
        speculative_config=SimpleNamespace(speculative_model="org/draft-model"),
        parallel_config=SimpleNamespace(is_multi_gpu=False, to_mapping=lambda: None),
        quant_config=SimpleNamespace(quant_algo=None),
        kv_cache_config=SimpleNamespace(dtype="auto"),
        checkpoint_format=None,
        model_kwargs=None,
        is_attached_frontend=True,
    )
    loader = CachedModelLoader(
        fake_llm_args,
        is_attached_frontend=True,
        metadata_only_download=True,
    )
    resolved_dir = loader()
    assert resolved_dir == tmp_path / "partial_hf_meta"
    assert len(partial_calls) == 1
    assert partial_calls[0][0] == "org/remote-model"
    assert "config.json" in partial_calls[0][1]
    assert "tokenizer*" in partial_calls[0][1]
    assert "*.model" in partial_calls[0][1]
    assert "*.tiktoken" in partial_calls[0][1]
    assert "*.py" in partial_calls[0][1]
    assert full_calls == []

    # GenerationExecutor.create forwards explicit tokenizer_dir to GenerationExecutorGrpcProxy.
    captured_proxy_kwargs: dict[str, object] = {}

    class _DummyProxy:
        def __init__(self, endpoint: str, **kwargs: object) -> None:
            captured_proxy_kwargs["endpoint"] = endpoint
            captured_proxy_kwargs.update(kwargs)

        @staticmethod
        def _resolve_hub_tokenizer_dir(
            tokenizer_spec: str, *, llm_args: object = None
        ) -> Path | None:
            del tokenizer_spec, llm_args
            return None

    tok_dir = tmp_path / "custom_tok"
    tok_dir.mkdir()
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "127.0.0.1:50051")
    monkeypatch.setattr(
        "tensorrt_llm.llmapi.engine_client.grpc_proxy.GenerationExecutorGrpcProxy",
        _DummyProxy,
    )
    GenerationExecutor.create(
        hf_model_dir=tmp_path,
        model_world_size=8,
        tokenizer=None,
        llm_args=SimpleNamespace(tokenizer=None),
        tokenizer_dir=tok_dir,
    )
    assert captured_proxy_kwargs["hf_model_dir"] == tmp_path
    assert captured_proxy_kwargs["tokenizer_dir"] == tok_dir
    assert captured_proxy_kwargs["verify_tokenizer_files"] is True

    # A separate tokenizer source that does not resolve must not be fingerprinted against the
    # model directory's tokenizer files: only the in-memory fields are checked.
    captured_proxy_kwargs.clear()
    GenerationExecutor.create(
        hf_model_dir=tmp_path,
        model_world_size=8,
        tokenizer=None,
        llm_args=SimpleNamespace(tokenizer="org/other-tokenizer", model="org/model"),
    )
    assert captured_proxy_kwargs["tokenizer_dir"] is None
    assert captured_proxy_kwargs["verify_tokenizer_files"] is False
    assert captured_proxy_kwargs["want_iteration_stats"] is False

    # enable_iter_perf_stats on the LLM args opens the session with iteration stats.
    captured_proxy_kwargs.clear()
    GenerationExecutor.create(
        hf_model_dir=tmp_path,
        model_world_size=8,
        tokenizer=None,
        llm_args=SimpleNamespace(tokenizer=None, enable_iter_perf_stats=True),
        tokenizer_dir=tok_dir,
    )
    assert captured_proxy_kwargs["want_iteration_stats"] is True

    # A malformed endpoint fails before any tokenizer download is attempted.
    def _forbid_hub(tokenizer_spec: str, *, llm_args: object = None) -> Path | None:
        raise AssertionError("tokenizer download must not run for a malformed endpoint")

    monkeypatch.setattr(_DummyProxy, "_resolve_hub_tokenizer_dir", staticmethod(_forbid_hub))
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "bad host:1")
    with pytest.raises(ValueError, match="TLLM_ENGINE_ENDPOINT"):
        GenerationExecutor.create(
            hf_model_dir=tmp_path,
            model_world_size=8,
            tokenizer=None,
            llm_args=SimpleNamespace(tokenizer="org/other-tokenizer", model="org/model"),
        )
    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)

    # Helper to construct a lightweight proxy instance without starting a real gRPC channel.
    def _make_stub_proxy() -> GenerationExecutorGrpcProxy:
        from queue import Queue

        proxy = object.__new__(GenerationExecutorGrpcProxy)
        proxy.endpoint = "10.23.45.67:50051"
        proxy._closing = False
        proxy._shutdown_lock = threading.Lock()
        proxy.doing_shutdown = False
        proxy._engine_dead = False
        proxy._engine_lost_notified = False
        proxy._fatal_error = None
        proxy._error_queue = Queue()
        proxy._healthy = True
        proxy._verified_ready = True
        proxy._reconnecting = False
        proxy._control_timeout = 2.0
        proxy._engine_lost_timeout = 5.0
        proxy._health_poll_interval = 0.2
        proxy._max_queued_responses = 16384
        proxy._llm_args = None
        proxy._tokenizer = None
        proxy._hf_model_dir = ""
        proxy._tokenizer_dir = ""
        proxy._check_fingerprint = False
        proxy._verify_tokenizer_files = True
        proxy._cap_notice_gen = 0
        proxy._session_gen = 1
        proxy._results = {}
        proxy._results_lock = threading.Lock()
        proxy._client_id_lock = threading.Lock()
        proxy._client_to_handle = {}
        proxy._handle_to_client = {}
        proxy._client_session_gen = {}
        proxy._stop_entries_by_client = {}
        proxy._frag_states = {}
        proxy._wire_decode_logged_handles = set()
        proxy._close_task = None
        proxy._ack_tasks = set()
        proxy._health_task = None
        proxy._session = None
        proxy._control = None
        proxy._channel = None
        proxy._loop = None
        proxy._thread = None
        proxy._last_iter_seen_by_rank = {}
        proxy._last_load_stat_key = None
        proxy._capabilities = CapabilityCache()
        proxy._last_client_id = 1
        proxy.postproc_config = SimpleNamespace(num_postprocess_workers=0)
        return proxy

    # get_kv_events / aget_kv_events return empty without AssertionError.
    proxy = _make_stub_proxy()
    assert proxy.get_kv_events(timeout=1.0) == []
    assert proxy.get_kv_events(timeout=None) == []

    async def _drain_kv_events() -> list[dict[str, object]]:
        return [ev async for ev in proxy.aget_kv_events(timeout=None)]

    assert asyncio.run(_drain_kv_events()) == []

    # get_stats/aget_stats accept timeout=None and enforce total timeout bound.
    recorded_rpc_timeouts: list[float] = []
    proxy._start_event_loop_thread()
    try:
        slow_release = threading.Event()

        async def _slow_fetch_stats(*, rpc_timeout: float | None = None) -> list[dict[str, object]]:
            if rpc_timeout is not None:
                recorded_rpc_timeouts.append(rpc_timeout)
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                slow_release.set()
                raise
            return [{"iter": 1}]

        monkeypatch.setattr(proxy, "_fetch_stats", _slow_fetch_stats)
        t0 = time.monotonic()
        assert proxy.get_stats(timeout=0.05) == []
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
        assert slow_release.wait(timeout=2.0)
        assert recorded_rpc_timeouts and recorded_rpc_timeouts[-1] == pytest.approx(0.05)

        async def _fast_fetch_stats(*, rpc_timeout: float | None = None) -> list[dict[str, object]]:
            if rpc_timeout is not None:
                recorded_rpc_timeouts.append(rpc_timeout)
            return [{"iter": 7}]

        monkeypatch.setattr(proxy, "_fetch_stats", _fast_fetch_stats)
        assert proxy.get_stats(timeout=None) == [{"iter": 7}]
        assert recorded_rpc_timeouts[-1] == pytest.approx(2.0)

        async def _drain_none_timeout() -> list[dict[str, object]]:
            return [e async for e in proxy.aget_stats(timeout=None)]

        assert asyncio.run(_drain_none_timeout()) == [{"iter": 7}]

        # _run_coro_sync raises RuntimeError on loop thread & reentrant shutdown completes.
        async def _check_loop_thread_guard() -> None:
            async def _noop() -> int:
                return 1

            with pytest.raises(RuntimeError, match="own event loop thread"):
                proxy._run_coro_sync(_noop())

        asyncio.run_coroutine_threadsafe(_check_loop_thread_guard(), proxy._loop).result(
            timeout=5.0
        )

        close_finished = threading.Event()
        orig_async_close = proxy._async_close

        async def _tracked_async_close() -> None:
            await asyncio.sleep(0.05)
            await orig_async_close()
            close_finished.set()

        monkeypatch.setattr(proxy, "_async_close", _tracked_async_close)
        loop_thread = proxy._thread
        assert loop_thread is not None
        proxy._loop.call_soon_threadsafe(proxy.shutdown)
        assert close_finished.wait(timeout=5.0)
        loop_thread.join(timeout=5.0)
        assert not loop_thread.is_alive()
    finally:
        proxy.shutdown()

    # submit() timeout rollback runs real _abort_handle_on_loop and cleans both handle maps.
    proxy_rollback = _make_stub_proxy()
    aborted_handles: list[tuple[int, int]] = []
    abort_done = threading.Event()
    proxy_rollback._start_event_loop_thread()
    try:

        class _FakeRollbackSession:
            def abort_inflight_handle(
                self, handle: int, *, reason: int = 0, send_cancel: bool = True
            ) -> None:
                del send_cancel
                aborted_handles.append((handle, reason))
                abort_done.set()

        proxy_rollback._session = _FakeRollbackSession()

        def _timeout_run(coro: object, *, timeout: float | None = None) -> None:
            del timeout
            close_fn = getattr(coro, "close", None)
            if callable(close_fn):
                close_fn()
            with proxy_rollback._results_lock:
                cid = next(iter(proxy_rollback._results))
                proxy_rollback._client_to_handle[cid] = 42
                proxy_rollback._handle_to_client[42] = cid
                proxy_rollback._client_session_gen[cid] = proxy_rollback._session_gen
            raise concurrent.futures.TimeoutError("submit timed out")

        monkeypatch.setattr(proxy_rollback, "_run_coro_sync", _timeout_run)
        with pytest.raises(concurrent.futures.TimeoutError):
            proxy_rollback.submit(
                GenerationRequest(
                    prompt_token_ids=[1, 2],
                    sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
                )
            )
        assert abort_done.wait(timeout=5.0)
        assert aborted_handles == [(42, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)]
        assert proxy_rollback._results == {}
        assert proxy_rollback._client_to_handle == {}
        assert proxy_rollback._handle_to_client == {}
        assert proxy_rollback._client_session_gen == {}
    finally:
        proxy_rollback.shutdown()

    # Multi-fragment PromptLogprobs reassembly across consecutive frames.
    proxy_frag = _make_stub_proxy()
    req_frag = GenerationRequest(
        prompt_token_ids=[10, 20, 30, 40],
        sampling_params=SamplingParams(
            max_tokens=4,
            end_id=2,
            pad_id=0,
            prompt_logprobs=0,
            prompt_logprobs_simple_format=True,
        ),
    )
    req_frag.set_id(1)
    res_frag = GenerationResult(req_frag, executor=proxy_frag)
    proxy_frag._results[1] = res_frag
    proxy_frag._client_to_handle[1] = 101
    proxy_frag._handle_to_client[101] = 1
    proxy_frag._client_session_gen[1] = 1

    frag1 = encode_prompt_logprobs([-0.1, -0.2], [10, 20], start=0, has_more=True)
    frag2 = encode_prompt_logprobs([-0.3, -0.4], [30, 40], start=2, has_more=False)
    row1 = wire_codec.FrameRow(
        handle=101,
        seq=0,
        tokens=[5],
        finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
        extra=pb.output_pb2.RowExtra(
            prompt_info=pb.output_pb2.PromptInfo(prompt_len=4, prompt_logprobs=frag1)
        ),
    )
    row2 = wire_codec.FrameRow(
        handle=101,
        seq=0,
        tokens=[6],
        finish=pb.common_pb2.FINISH_REASON_END_ID,
        row_flags=(
            wire_codec.ROW_FLAG_SEQ_FINAL
            | wire_codec.ROW_FLAG_REQUEST_DONE
            | wire_codec.ROW_FLAG_HAS_EXTRA
        ),
        extra=pb.output_pb2.RowExtra(
            prompt_info=pb.output_pb2.PromptInfo(prompt_len=4, prompt_logprobs=frag2)
        ),
    )
    proxy_frag._on_frame_rows(1, [row1])
    proxy_frag._on_frame_rows(2, [row2])
    out_frag = res_frag.result(timeout=5.0)
    assert out_frag.outputs[0].token_ids == [5, 6]
    assert out_frag.outputs[0].prompt_logprobs == pytest.approx([-0.1, -0.2, -0.3, -0.4])
    assert proxy_frag._frag_states == {}

    # stop_index resolution (extra EOS, user stop_token_id, and string stop mismatch).
    class _MiniTok:
        def decode(self, token_ids: list[int], **kwargs: object) -> str:
            del kwargs
            vocab = {10: "foo", 11: "bar", 12: "STOP", 13: "!", 99: "<extra_eos>"}
            return "".join(vocab.get(t, "") for t in token_ids)

        def encode(self, text: str, **kwargs: object) -> list[int]:
            del kwargs
            return [12] if text == "STOP" else [10]

    tok = _MiniTok()

    # (a) Extra EOS hit via STOP_SEQUENCE -> rewritten to END_ID (stop_reason=None, untrimmed).
    proxy_stop = _make_stub_proxy()
    sp_a = SamplingParams(max_tokens=8, end_id=2, pad_id=0, include_stop_str_in_output=False)
    req_a = GenerationRequest(prompt_token_ids=[1], sampling_params=sp_a)
    req_a.set_id(1)
    res_a = GenerationResult(req_a, executor=proxy_stop)
    proxy_stop._results[1] = res_a
    proxy_stop._client_to_handle[1] = 201
    proxy_stop._handle_to_client[201] = 1
    proxy_stop._client_session_gen[1] = 1
    proxy_stop._stop_entries_by_client[1] = ([(99, (99,))], set())
    proxy_stop._on_frame_rows(
        1,
        [
            wire_codec.FrameRow(
                handle=201,
                seq=0,
                tokens=[10, 99],
                finish=pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW
                | wire_codec.ROW_FLAG_SEQ_FINAL
                | wire_codec.ROW_FLAG_REQUEST_DONE,
                stop_index=0,
            )
        ],
    )
    out_a = res_a.result(timeout=5.0)
    assert out_a.outputs[0].finish_reason == "stop"
    assert out_a.outputs[0].stop_reason is None
    assert out_a.outputs[0].token_ids == [10, 99]

    # (b) User stop_token_id hit -> stop_reason=11 and trimmed when include_stop_str_in_output=False.
    sp_b = SamplingParams(
        max_tokens=8, end_id=2, pad_id=0, stop_token_ids=[11], include_stop_str_in_output=False
    )
    req_b = GenerationRequest(prompt_token_ids=[1], sampling_params=sp_b)
    req_b.set_id(2)
    res_b = GenerationResult(req_b, executor=proxy_stop)
    proxy_stop._results[2] = res_b
    proxy_stop._client_to_handle[2] = 202
    proxy_stop._handle_to_client[202] = 2
    proxy_stop._client_session_gen[2] = 1
    proxy_stop._stop_entries_by_client[2] = ([(11, (11,))], {11})
    proxy_stop._on_frame_rows(
        2,
        [
            wire_codec.FrameRow(
                handle=202,
                seq=0,
                tokens=[10, 11],
                finish=pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW
                | wire_codec.ROW_FLAG_SEQ_FINAL
                | wire_codec.ROW_FLAG_REQUEST_DONE,
                stop_index=0,
            )
        ],
    )
    out_b = res_b.result(timeout=5.0)
    assert out_b.outputs[0].finish_reason == "stop"
    assert out_b.outputs[0].stop_reason == 11
    assert out_b.outputs[0].token_ids == [10]

    # (c) String stop with differing tokenization -> detokenized text trimmed & stop_reason="STOP".
    sp_c = SamplingParams(
        max_tokens=8, end_id=2, pad_id=0, stop=["STOP"], include_stop_str_in_output=False
    )
    sp_c._stop_word_ids = [[999]]  # Force token-id tail mismatch against engine sequence [12].
    req_c = GenerationRequest(prompt_token_ids=[1], sampling_params=sp_c)
    req_c.set_id(3)
    res_c = GenerationResult(req_c, executor=proxy_stop)
    out_c_wrap = RequestOutput._from_generation_result(res_c, "hi", tok)
    proxy_stop._results[3] = res_c
    proxy_stop._client_to_handle[3] = 203
    proxy_stop._handle_to_client[203] = 3
    proxy_stop._client_session_gen[3] = 1
    proxy_stop._stop_entries_by_client[3] = ([("STOP", (12,))], set())
    proxy_stop._on_frame_rows(
        3,
        [
            wire_codec.FrameRow(
                handle=203,
                seq=0,
                tokens=[10, 12],
                finish=pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW
                | wire_codec.ROW_FLAG_SEQ_FINAL
                | wire_codec.ROW_FLAG_REQUEST_DONE,
                stop_index=0,
            )
        ],
    )
    out_c_wrap.result(timeout=5.0)
    assert out_c_wrap.outputs[0].finish_reason == "stop"
    assert out_c_wrap.outputs[0].stop_reason == "STOP"
    assert out_c_wrap.outputs[0].text == "foo"

    # RowExtra.error.message containing raw endpoint/IP is redacted before reaching caller.
    proxy_redact = _make_stub_proxy()
    req_redact = GenerationRequest(
        prompt_token_ids=[1],
        sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
    )
    req_redact.set_id(1)
    res_redact = GenerationResult(
        req_redact,
        background_error_handler=proxy_redact._handle_background_error,
        executor=proxy_redact,
    )
    proxy_redact._results[1] = res_redact
    proxy_redact._client_to_handle[1] = 301
    proxy_redact._handle_to_client[301] = 1
    proxy_redact._client_session_gen[1] = 1
    proxy_redact._on_frame_rows(
        1,
        [
            wire_codec.FrameRow(
                handle=301,
                seq=0,
                tokens=[],
                finish=pb.common_pb2.FINISH_REASON_ERROR,
                row_flags=wire_codec.ROW_FLAG_REQUEST_DONE | wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=pb.output_pb2.RowExtra(
                    error=pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_INTERNAL,
                        message="failed connecting to 10.23.45.67:50051 / 192.168.1.9:9000",
                    )
                ),
            )
        ],
    )
    with pytest.raises(RequestError) as exc_info:
        res_redact.result(timeout=5.0)
    err_text = str(exc_info.value)
    assert "10.23.45.67" not in err_text
    assert "192.168.1.9" not in err_text
    assert "<engine>" in err_text

    # Non-inline SHM PromptLogprobs and OutputTensor payloads are rejected before decode_shm_bytes
    # or open_cuda_ipc_ref can ever be called, even when the SHM file exists on disk.
    proxy_inline = _make_stub_proxy()
    aborted_inline: list[tuple[int, bool]] = []

    class _FakeInlineSession:
        def abort_inflight_handle(
            self, handle: int, *, reason: int = 0, send_cancel: bool = True
        ) -> None:
            del reason
            aborted_inline.append((handle, send_cancel))

    proxy_inline._session = _FakeInlineSession()

    def _forbid_shm_read(*args: object, **kwargs: object) -> bytes:
        raise AssertionError("inline-only client must never touch /dev/shm")

    monkeypatch.setattr(wire_codec, "read_shm_bytes", _forbid_shm_read)

    # Rows with out-of-band tensor refs must be rejected before decoding; AssertionError is
    # not in _on_frame_rows' except tuple, so a row that reaches the decoder fails the test.
    import tensorrt_llm.llmapi.engine_client.grpc_proxy as grpc_proxy_mod

    real_decode_frame_rows = grpc_proxy_mod._decode_frame_rows

    def _forbid_decode(*args: object, **kwargs: object) -> list[object]:
        raise AssertionError("out-of-band tensor refs must be rejected before decoding")

    monkeypatch.setattr(grpc_proxy_mod, "_decode_frame_rows", _forbid_decode)

    # (a) SHM PromptLogprobs (as protobuf RowExtra)
    req_shm_plp = GenerationRequest(
        prompt_token_ids=[1],
        sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
    )
    req_shm_plp.set_id(1)
    res_shm_plp = GenerationResult(
        req_shm_plp,
        background_error_handler=proxy_inline._handle_background_error,
        executor=proxy_inline,
    )
    proxy_inline._results[1] = res_shm_plp
    proxy_inline._client_to_handle[1] = 401
    proxy_inline._handle_to_client[401] = 1
    proxy_inline._client_session_gen[1] = 1
    proxy_inline._on_frame_rows(
        1,
        [
            wire_codec.FrameRow(
                handle=401,
                seq=0,
                tokens=[5],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW
                | wire_codec.ROW_FLAG_REQUEST_DONE
                | wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=pb.output_pb2.RowExtra(
                    prompt_info=pb.output_pb2.PromptInfo(
                        prompt_logprobs=pb.output_pb2.PromptLogprobs(
                            shm=pb.common_pb2.ShmLocation(
                                name="/trtllm_se_should_not_read", size=16
                            )
                        )
                    )
                ),
            )
        ],
    )
    with pytest.raises(RequestError):
        res_shm_plp.result(timeout=5.0)
    assert aborted_inline == [(401, False)]

    # (b) SHM OutputTensor in RowExtra.tensors / PromptInfo.tensors / FinalInfo.tensors
    #     and serialized bytes RowExtra are all rejected before decode touches /dev/shm.
    for idx_case, (cid_case, handle_case, extra_payload) in enumerate(
        [
            (
                2,
                402,
                pb.output_pb2.RowExtra(
                    tensors=[
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                            ref=pb.common_pb2.TensorRef(
                                dtype=pb.common_pb2.DTYPE_F32,
                                shape=[1, 4],
                                shm=pb.common_pb2.ShmLocation(
                                    name="/trtllm_se_tensor_should_not_read", size=16
                                ),
                            ),
                        )
                    ]
                ),
            ),
            (
                3,
                403,
                pb.output_pb2.RowExtra(
                    prompt_info=pb.output_pb2.PromptInfo(
                        tensors=[
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_CONTEXT_LOGITS,
                                ref=pb.common_pb2.TensorRef(
                                    dtype=pb.common_pb2.DTYPE_F32,
                                    shape=[1, 4],
                                    cuda_ipc=pb.common_pb2.CudaIpcLocation(mem_handle=b"\x00" * 64),
                                ),
                            )
                        ]
                    )
                ).SerializeToString(),
            ),
            (
                4,
                404,
                pb.output_pb2.RowExtra(
                    final_info=pb.output_pb2.FinalInfo(
                        tensors=[
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS,
                                ref=pb.common_pb2.TensorRef(
                                    dtype=pb.common_pb2.DTYPE_I32,
                                    shape=[1, 4],
                                    blob=pb.common_pb2.BlobLocation(blob_id=9, size=16),
                                ),
                            )
                        ]
                    )
                ),
            ),
        ],
        start=2,
    ):
        req_t = GenerationRequest(
            prompt_token_ids=[1],
            sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
        )
        req_t.set_id(cid_case)
        res_t = GenerationResult(
            req_t,
            background_error_handler=proxy_inline._handle_background_error,
            executor=proxy_inline,
        )
        proxy_inline._results[cid_case] = res_t
        proxy_inline._client_to_handle[cid_case] = handle_case
        proxy_inline._handle_to_client[handle_case] = cid_case
        proxy_inline._client_session_gen[cid_case] = 1
        proxy_inline._on_frame_rows(
            idx_case,
            [
                wire_codec.FrameRow(
                    handle=handle_case,
                    seq=0,
                    tokens=[5],
                    finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                    row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                    extra=extra_payload,
                )
            ],
        )
        with pytest.raises(RequestError):
            res_t.result(timeout=5.0)
    assert aborted_inline == [(401, False), (402, True), (403, True), (404, True)]
    monkeypatch.setattr(grpc_proxy_mod, "_decode_frame_rows", real_decode_frame_rows)


def test_grpc_proxy_inline_refs_cancel_reason_and_prompt_logprobs_span() -> None:
    import enum

    from tensorrt_llm.executor.zmq_wire.codec import ZmqFinishReason
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import (
        GenerationExecutorGrpcProxy,
        _check_prompt_logprobs_span,
        _is_cancelled_reason,
    )

    proxy = object.__new__(GenerationExecutorGrpcProxy)

    def _tensor(**location: object) -> pb.output_pb2.OutputTensor:
        return pb.output_pb2.OutputTensor(
            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
            ref=pb.common_pb2.TensorRef(dtype=pb.common_pb2.DTYPE_F32, shape=[1, 1], **location),
        )

    # Inline bytes pass the inline-only check; every out-of-band location is rejected by name.
    proxy._validate_inline_tensor_refs([_tensor(inline_bytes=b"\x00" * 4)], "RowExtra")
    for kind, location in (
        ("shm", pb.common_pb2.ShmLocation(name="/trtllm_se_x", size=4)),
        ("cuda_ipc", pb.common_pb2.CudaIpcLocation(mem_handle=b"\x00" * 64)),
        ("blob", pb.common_pb2.BlobLocation(blob_id=1, size=4)),
    ):
        with pytest.raises(EngineProtocolError, match=f"'{kind}'"):
            proxy._validate_inline_tensor_refs([_tensor(**{kind: location})], "RowExtra")

    # The compiled bindings expose FinishReason as a non-integer enum; CANCELLED must still match.
    class _BindingLikeFinishReason(enum.Enum):
        END_ID = 1
        CANCELLED = 5

    assert _is_cancelled_reason(ZmqFinishReason.CANCELLED)
    assert _is_cancelled_reason(_BindingLikeFinishReason.CANCELLED)
    assert not _is_cancelled_reason(_BindingLikeFinishReason.END_ID)
    assert not _is_cancelled_reason(ZmqFinishReason.END_ID)

    # An engine-supplied PromptLogprobs.start is bounded before the frontend pads leading entries.
    _check_prompt_logprobs_span({"start": 3, "count": 2, "entries": [None, None]})
    with pytest.raises(EngineProtocolError, match="exceeds limit"):
        _check_prompt_logprobs_span({"start": 2**32 - 1, "count": 0, "entries": []})


def test_grpc_proxy_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Regression suite for GenerationExecutorGrpcProxy lifecycle, mapping and decode edge cases."""
    import datetime
    from queue import Queue

    from tensorrt_llm.executor import GenerationExecutor, GenerationRequest, GenerationResult
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.utils import RequestError
    from tensorrt_llm.executor.zmq_wire.codec import encode_prompt_logprobs
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
    from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import RequestMapper
    from tensorrt_llm.llmapi.engine_client.grpc.session import SessionClient
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import (
        GenerationExecutorGrpcProxy,
        _arrival_time_to_ns,
    )
    from tensorrt_llm.llmapi.llm import BaseLLM
    from tensorrt_llm.llmapi.utils import download_hf_partial
    from tensorrt_llm.sampling_params import SamplingParams

    # BaseLLM class-level defaults keep object.__new__(BaseLLM) / cls.__new__ safe.
    bare_llm = object.__new__(BaseLLM)
    assert bare_llm._is_remote_engine_frontend is False
    assert bare_llm._is_attached_frontend is False
    assert bare_llm._tokenizer_dir is None

    # _arrival_time_to_ns handles steady_clock_now() timedelta as well as float/None.
    assert _arrival_time_to_ns(None) is None
    assert _arrival_time_to_ns(datetime.timedelta(seconds=1.5)) == 1_500_000_000
    assert _arrival_time_to_ns(datetime.timedelta(seconds=-2.0)) == 0
    assert _arrival_time_to_ns(2.25) == 2_250_000_000
    with pytest.raises(ValueError, match="finite"):
        _arrival_time_to_ns(float("nan"))

    # stop_token_ids + return_perf_metrics:
    # Model EOS ids appended by SamplingParams._setup must not be treated as user stop_token_ids
    # (so caps.stop.max_sequences=0 still succeeds and extra EOS rewrites to END_ID), and
    # LLM(return_perf_metrics=True) degrades when caps.metrics.perf=False.
    caps_no_stop_no_perf = CapabilityCache(
        pb.capabilities_pb2.Capabilities(
            model=pb.capabilities_pb2.ModelCapabilities(
                vocab_size=100,
                max_seq_len=128,
                max_num_tokens=128,
                eos_token_ids=[2, 99],
                pad_token_id=0,
            ),
            stop=pb.capabilities_pb2.StopCapabilities(max_sequences=0),
            metrics=pb.capabilities_pb2.MetricsCapabilities(perf=False),
        )
    )
    sp_model_eos = SamplingParams(max_tokens=4)
    sp_model_eos._setup(
        tokenizer=SimpleNamespace(eos_token_id=2, pad_token_id=0),
        config_eos_token_id=None,
        generation_config=SimpleNamespace(eos_token_id=[2, 99]),
    )
    assert sp_model_eos._model_eos_stop_token_ids == frozenset({99})
    sp_model_eos.return_perf_metrics = True
    sp_model_eos._return_perf_metrics_from_llm_args = True
    mapper_strict = RequestMapper(
        caps_no_stop_no_perf,
        extra_eos_token_ids=[2, 99],
        return_perf_metrics_default=True,
    )
    mapped_strict = mapper_strict.prepare_request(
        handle=1,
        request_id="r6",
        prompt_token_ids=[1, 2, 3],
        sampling_params=sp_model_eos,
        validate=True,
    )
    assert list(mapped_strict.request.stop.sequences) == []
    assert not mapped_strict.request.output.metrics.perf

    # Explicit per-request return_perf_metrics=True is still strictly rejected when perf=False.
    sp_explicit_perf = SamplingParams(max_tokens=4, end_id=2, pad_id=0, return_perf_metrics=True)
    with pytest.raises(ValueError, match="perf"):
        mapper_strict.prepare_request(
            handle=2,
            request_id="r6-explicit",
            prompt_token_ids=[1, 2, 3],
            sampling_params=sp_explicit_perf,
            validate=True,
        )

    # Helper stub proxy for frame/session-gen/overflow checks.
    def _make_proxy(*, max_queued_responses: int = 16384) -> GenerationExecutorGrpcProxy:
        p = object.__new__(GenerationExecutorGrpcProxy)
        p.endpoint = "127.0.0.1:50051"
        p._closing = False
        p._shutdown_lock = threading.Lock()
        p.doing_shutdown = False
        p._engine_dead = False
        p._engine_lost_notified = False
        p._fatal_error = None
        p._error_queue = Queue()
        p._healthy = True
        p._verified_ready = True
        p._reconnecting = False
        p._control_timeout = 2.0
        p._engine_lost_timeout = 5.0
        p._health_poll_interval = 0.2
        p._max_queued_responses = max_queued_responses
        p._llm_args = None
        p._tokenizer = None
        p._hf_model_dir = ""
        p._tokenizer_dir = ""
        p._check_fingerprint = False
        p._cap_notice_gen = 0
        p._session_gen = 1
        p._results = {}
        p._results_lock = threading.Lock()
        p._client_id_lock = threading.Lock()
        p._client_to_handle = {}
        p._handle_to_client = {}
        p._client_session_gen = {}
        p._stop_entries_by_client = {}
        p._frag_states = {}
        p._wire_decode_logged_handles = set()
        p._close_task = None
        p._ack_tasks = set()
        p._health_task = None
        p._session = None
        p._control = None
        p._channel = None
        p._loop = None
        p._thread = None
        p._last_iter_seen_by_rank = {}
        p._last_load_stat_key = None
        p._capabilities = CapabilityCache()
        p._last_client_id = 1
        p.postproc_config = SimpleNamespace(num_postprocess_workers=0)
        return p

    # PromptLogprobs start > 0 pads leading None entries AND logprobs=0 with
    # logprobs_simple_format=False preserves dict[int, Logprob] even when rank=False.
    proxy_r7 = _make_proxy()
    req_r7 = GenerationRequest(
        prompt_token_ids=[10, 20, 30, 40],
        sampling_params=SamplingParams(
            max_tokens=4,
            end_id=2,
            pad_id=0,
            logprobs=0,
            prompt_logprobs=0,
            logprobs_simple_format=False,
            prompt_logprobs_simple_format=False,
        ),
    )
    req_r7.set_id(1)
    res_r7 = GenerationResult(req_r7, executor=proxy_r7)
    proxy_r7._results[1] = res_r7
    proxy_r7._client_to_handle[1] = 11
    proxy_r7._handle_to_client[11] = 1
    proxy_r7._client_session_gen[1] = 1
    partial_plp = encode_prompt_logprobs([-0.5, -0.25], [30, 40], start=2, has_more=False)
    proxy_r7._on_frame_rows(
        1,
        [
            wire_codec.FrameRow(
                handle=11,
                seq=0,
                tokens=[7],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=(
                    wire_codec.ROW_FLAG_FIRST_ROW
                    | wire_codec.ROW_FLAG_SEQ_FINAL
                    | wire_codec.ROW_FLAG_REQUEST_DONE
                    | wire_codec.ROW_FLAG_HAS_LOGPROBS
                    | wire_codec.ROW_FLAG_HAS_EXTRA
                ),
                lp_sampled=[-0.75],
                extra=pb.output_pb2.RowExtra(
                    prompt_info=pb.output_pb2.PromptInfo(prompt_len=4, prompt_logprobs=partial_plp)
                ),
            )
        ],
    )
    out_r7 = res_r7.result(timeout=5.0)
    assert out_r7.outputs[0].prompt_logprobs is not None
    assert len(out_r7.outputs[0].prompt_logprobs) == 4
    assert out_r7.outputs[0].prompt_logprobs[0] is None
    assert out_r7.outputs[0].prompt_logprobs[1] is None
    assert isinstance(out_r7.outputs[0].prompt_logprobs[2], dict)
    assert isinstance(out_r7.outputs[0].prompt_logprobs[2][30], Logprob)
    assert out_r7.outputs[0].prompt_logprobs[2][30].logprob == pytest.approx(-0.5)
    assert isinstance(out_r7.outputs[0].logprobs[0], dict)
    assert isinstance(out_r7.outputs[0].logprobs[0][7], Logprob)
    assert out_r7.outputs[0].logprobs[0][7].logprob == pytest.approx(-0.75)

    # Unexpected frame_sink exception triggers on_sink_error so GenerationResult never hangs.
    from tensorrt_llm.llmapi.engine_client.grpc.session import RequestStream

    proxy_r4 = _make_proxy()
    req_r4 = GenerationRequest(
        prompt_token_ids=[1],
        sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
    )
    req_r4.set_id(1)
    res_r4 = GenerationResult(
        req_r4,
        background_error_handler=proxy_r4._handle_background_error,
        executor=proxy_r4,
    )
    proxy_r4._results[1] = res_r4
    proxy_r4._client_to_handle[1] = 21
    proxy_r4._handle_to_client[21] = 1
    proxy_r4._client_session_gen[1] = 1

    async def _run_sink_error_direct() -> None:
        ch = grpc.aio.insecure_channel("127.0.0.1:50051")
        try:

            def _boom(_frame_seq: int, _rows: list[wire_codec.FrameRow]) -> None:
                raise RuntimeError("sink boom")

            sc = SessionClient(
                ch,
                frame_sink=_boom,
                on_sink_error=proxy_r4._on_session_sink_error,
            )
            stream = RequestStream(sc, 21, pb.common_pb2.PHASE_AGGREGATED)
            sc._inflight[21] = stream
            sc._invoke_frame_sink(
                1,
                [
                    wire_codec.FrameRow(
                        handle=21,
                        seq=0,
                        tokens=[5],
                        finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                    )
                ],
            )
            assert 21 not in sc._inflight
            assert stream.done is True
        finally:
            await ch.close()

    asyncio.run(_run_sink_error_direct())
    with pytest.raises(RequestError, match="Failed to decode response payload"):
        res_r4.result(timeout=5.0)

    # Generation guard blocks stale cancel / abort from pre-reconnect session handle.
    proxy_r5 = _make_proxy()
    cancelled_r5: list[tuple[int, int]] = []
    aborted_r5: list[tuple[int, int]] = []

    class _FakeSessionR5:
        def cancel(self, handle: int, *, reason: int = 0) -> None:
            cancelled_r5.append((handle, reason))

        def abort_inflight_handle(
            self, handle: int, *, reason: int = 0, send_cancel: bool = True
        ) -> None:
            del send_cancel
            aborted_r5.append((handle, reason))

    proxy_r5._session = _FakeSessionR5()
    proxy_r5._session_gen = 2
    proxy_r5._cancel_on_loop(1, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED, 1)
    proxy_r5._abort_handle_on_loop(1, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED, 1)
    assert cancelled_r5 == []
    assert aborted_r5 == []
    proxy_r5._cancel_on_loop(1, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED, 2)
    assert cancelled_r5 == [(1, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)]

    # Slow-consumer queue overflow fails request cleanly and cancels engine handle.
    proxy_r8 = _make_proxy(max_queued_responses=2)
    aborted_r8: list[int] = []

    class _FakeSessionR8:
        def abort_inflight_handle(
            self, handle: int, *, reason: int = 0, send_cancel: bool = True
        ) -> None:
            del reason, send_cancel
            aborted_r8.append(handle)

    proxy_r8._session = _FakeSessionR8()
    proxy_r8._thread = threading.current_thread()
    req_r8 = GenerationRequest(
        prompt_token_ids=[1],
        sampling_params=SamplingParams(max_tokens=10, end_id=2, pad_id=0),
        streaming=True,
    )
    req_r8.set_id(1)
    res_r8 = GenerationResult(
        req_r8,
        background_error_handler=proxy_r8._handle_background_error,
        executor=proxy_r8,
    )
    proxy_r8._results[1] = res_r8
    proxy_r8._client_to_handle[1] = 88
    proxy_r8._handle_to_client[88] = 1
    proxy_r8._client_session_gen[1] = 1
    for step_idx in range(3):
        proxy_r8._on_frame_rows(
            step_idx + 1,
            [
                wire_codec.FrameRow(
                    handle=88,
                    seq=0,
                    tokens=[10 + step_idx],
                    finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                    row_flags=wire_codec.ROW_FLAG_FIRST_ROW if step_idx == 0 else 0,
                )
            ],
        )
    assert aborted_r8 == [88]
    with pytest.raises(RequestError, match="Slow consumer queue overflow"):
        res_r8.result(timeout=5.0)

    # download_hf_partial supports org/repo/subfolder via split_hf_repo_subfolder.
    snapshot_calls: list[tuple[str, list[str]]] = []

    def _fake_snapshot(repo_id: str, **kwargs: object) -> str:
        patterns = list(kwargs.get("allow_patterns") or ())
        snapshot_calls.append((repo_id, patterns))
        root = tmp_path / "hf_snap"
        sub = root / "sub_model"
        sub.mkdir(parents=True, exist_ok=True)
        return str(root)

    monkeypatch.setattr("tensorrt_llm.llmapi.utils.snapshot_download", _fake_snapshot)
    sub_dir = download_hf_partial("org/repo/sub_model", allow_patterns=["config.json"])
    assert sub_dir == tmp_path / "hf_snap" / "sub_model"
    assert snapshot_calls == [("org/repo", ["sub_model/config.json"])]

    # Setting both TLLM_EXECUTOR_ATTACH_INFO and TLLM_ENGINE_ENDPOINT raises ValueError.
    monkeypatch.setenv("TLLM_EXECUTOR_ATTACH_INFO", "/tmp/attach.json")
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "127.0.0.1:50051")
    with pytest.raises(ValueError, match="cannot be set at the same time"):
        GenerationExecutor.create(hf_model_dir=tmp_path)
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)

    # Out-of-range seq and invalid engine_lost_timeout/health_poll_interval are rejected.
    with pytest.raises(ValueError, match="engine_lost_timeout"):
        GenerationExecutorGrpcProxy(
            "127.0.0.1:50051",
            engine_lost_timeout=0.0,
            wait_ready=False,
            start_health_watcher=False,
        )
    with pytest.raises(ValueError, match="health_poll_interval"):
        GenerationExecutorGrpcProxy(
            "127.0.0.1:50051",
            health_poll_interval=float("nan"),
            wait_ready=False,
            start_health_watcher=False,
        )
    proxy_r12 = _make_proxy()
    req_r12 = GenerationRequest(
        prompt_token_ids=[1],
        sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
    )
    req_r12.set_id(1)
    res_r12 = GenerationResult(
        req_r12,
        background_error_handler=proxy_r12._handle_background_error,
        executor=proxy_r12,
    )
    proxy_r12._results[1] = res_r12
    proxy_r12._client_to_handle[1] = 91
    proxy_r12._handle_to_client[91] = 1
    proxy_r12._client_session_gen[1] = 1
    proxy_r12._on_frame_rows(
        1,
        [
            wire_codec.FrameRow(
                handle=91,
                seq=3,
                tokens=[5],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_REQUEST_DONE,
            )
        ],
    )
    with pytest.raises(RequestError, match="Failed to decode response payload"):
        res_r12.result(timeout=5.0)


def test_grpc_proxy_structured_errors_engine_fatal_and_prompt_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine errors stay structured, engine_fatal fails the engine, prompts are truncated.

    Truncation by truncate_prompt_tokens happens before the GenerationResult is built.
    """
    from collections.abc import Coroutine
    from queue import Queue

    from tensorrt_llm.executor import GenerationRequest, GenerationResult
    from tensorrt_llm.executor.utils import EngineDeadError, RequestError
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
    from tensorrt_llm.sampling_params import SamplingParams

    def _make_proxy() -> GenerationExecutorGrpcProxy:
        p = object.__new__(GenerationExecutorGrpcProxy)
        p.endpoint = "10.23.45.67:50051"
        p._closing = False
        p._shutdown_lock = threading.Lock()
        p.doing_shutdown = False
        p._engine_dead = False
        p._engine_lost_notified = False
        p._on_engine_lost = None
        p._fatal_error = None
        p._error_queue = Queue()
        p._healthy = True
        p._verified_ready = True
        p._reconnecting = False
        p._control_timeout = 2.0
        p._max_queued_responses = 16384
        p._llm_args = None
        p._session = None
        p._loop = None
        p._thread = None
        p._session_gen = 1
        p._results = {}
        p._results_lock = threading.Lock()
        p._client_id_lock = threading.Lock()
        p._client_to_handle = {}
        p._handle_to_client = {}
        p._client_session_gen = {}
        p._stop_entries_by_client = {}
        p._frag_states = {}
        p._wire_decode_logged_handles = set()
        p._capabilities = CapabilityCache()
        p._last_client_id = 1
        p.postproc_config = SimpleNamespace(num_postprocess_workers=0)
        return p

    def _register(
        proxy: GenerationExecutorGrpcProxy, client_id: int, handle: int
    ) -> GenerationResult:
        req = GenerationRequest(
            prompt_token_ids=[1],
            sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
        )
        req.set_id(client_id)
        res = GenerationResult(
            req, background_error_handler=proxy._handle_background_error, executor=proxy
        )
        proxy._results[client_id] = res
        proxy._client_to_handle[client_id] = handle
        proxy._handle_to_client[handle] = client_id
        proxy._client_session_gen[client_id] = 1
        return res

    def _error_row(handle: int, *, engine_fatal: bool) -> wire_codec.FrameRow:
        return wire_codec.FrameRow(
            handle=handle,
            seq=0,
            tokens=[],
            finish=pb.common_pb2.FINISH_REASON_ERROR,
            row_flags=wire_codec.ROW_FLAG_REQUEST_DONE | wire_codec.ROW_FLAG_HAS_EXTRA,
            extra=pb.output_pb2.RowExtra(
                error=pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                    retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                    field="sampling.top_k",
                    message="bad value from 10.23.45.67:50051",
                    engine_fatal=engine_fatal,
                )
            ),
        )

    # A non-fatal ERROR row reaches the caller as EngineRequestError with its ErrorInfo
    # fields and a redacted message; GenerationResult.error stays a str.
    proxy = _make_proxy()
    res_row = _register(proxy, 1, 101)
    proxy._on_frame_rows(1, [_error_row(101, engine_fatal=False)])
    with pytest.raises(EngineRequestError) as row_exc:
        res_row.result(timeout=5.0)
    assert isinstance(row_exc.value, RequestError)
    assert row_exc.value.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert row_exc.value.field == "sampling.top_k"
    assert row_exc.value.status_code == HTTPStatus.BAD_REQUEST
    assert "10.23.45.67" not in str(row_exc.value)
    assert isinstance(res_row.error, str) and "10.23.45.67" not in res_row.error
    assert proxy._fatal_error is None and not proxy._engine_dead

    # An engine_fatal ERROR row fails the request with its typed error, then fails every
    # other pending request and blocks new submissions.
    proxy_fatal = _make_proxy()
    res_fatal = _register(proxy_fatal, 1, 201)
    res_other = _register(proxy_fatal, 2, 202)
    proxy_fatal._on_frame_rows(1, [_error_row(201, engine_fatal=True)])
    with pytest.raises(EngineRequestError) as fatal_exc:
        res_fatal.result(timeout=5.0)
    assert fatal_exc.value.engine_fatal
    assert proxy_fatal._engine_dead and proxy_fatal._fatal_error is not None
    assert not proxy_fatal._healthy
    with pytest.raises(EngineDeadError):
        res_other.result(timeout=5.0)
    # An engine_fatal row whose own request is no longer pending still fails the engine.
    proxy_gone = _make_proxy()
    res_gone_other = _register(proxy_gone, 2, 402)
    proxy_gone._on_frame_rows(1, [_error_row(401, engine_fatal=True)])
    assert proxy_gone._engine_dead
    with pytest.raises(EngineDeadError):
        res_gone_other.result(timeout=5.0)
    # ERROR_CODE_UNSPECIFIED is normalized to ERROR_CODE_INTERNAL like SubmitAck errors.
    proxy_unspec = _make_proxy()
    res_unspec = _register(proxy_unspec, 1, 501)
    unspec_row = _error_row(501, engine_fatal=False)
    unspec_row.extra.error.code = pb.common_pb2.ERROR_CODE_UNSPECIFIED
    unspec_row.extra.error.ClearField("field")
    proxy_unspec._on_frame_rows(1, [unspec_row])
    with pytest.raises(EngineRequestError) as unspec_exc:
        res_unspec.result(timeout=5.0)
    assert unspec_exc.value.code == pb.common_pb2.ERROR_CODE_INTERNAL
    assert unspec_exc.value.field is None
    with pytest.raises(EngineDeadError):
        proxy_fatal.submit(
            GenerationRequest(
                prompt_token_ids=[1],
                sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
            )
        )

    # A SubmitAck rejection keeps code, retry_scope, field and HTTP status; engine_fatal
    # on the ack also marks the engine lost.
    class _RejectedStream:
        def __init__(self, exc: EngineRequestError) -> None:
            self._exc = exc

        async def wait_accepted(self) -> None:
            raise self._exc

    for fatal in (False, True):
        proxy_ack = _make_proxy()
        res_ack = _register(proxy_ack, 1, 301)
        res_ack_other = _register(proxy_ack, 2, 302)
        rejected = EngineRequestError(
            pb.common_pb2.ERROR_CODE_OVERLOADED,
            "queue full at 10.23.45.67:50051",
            retry_scope=pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
            engine_fatal=fatal,
        )
        asyncio.run(proxy_ack._watch_stream_accepted(1, _RejectedStream(rejected)))
        with pytest.raises(EngineRequestError) as ack_exc:
            res_ack.result(timeout=5.0)
        assert ack_exc.value.code == pb.common_pb2.ERROR_CODE_OVERLOADED
        assert ack_exc.value.retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
        assert ack_exc.value.status_code == rejected.status_code
        assert "10.23.45.67" not in str(ack_exc.value)
        assert isinstance(res_ack.error, str)
        assert proxy_ack._engine_dead is fatal
        if fatal:
            with pytest.raises(EngineDeadError):
                res_ack_other.result(timeout=5.0)
        else:
            assert 2 in proxy_ack._results

    # A fatal SubmitAck rejection for a request that is no longer pending still fails the engine.
    proxy_ack_gone = _make_proxy()
    asyncio.run(
        proxy_ack_gone._watch_stream_accepted(
            7,
            _RejectedStream(
                EngineRequestError(pb.common_pb2.ERROR_CODE_INTERNAL, "boom", engine_fatal=True)
            ),
        )
    )
    assert proxy_ack_gone._engine_dead

    # truncate_prompt_tokens on a token-id prompt is reflected in the GenerationResult.
    proxy_trunc = _make_proxy()

    def _fake_run_coro_sync(
        coro: Coroutine[object, object, object], timeout: float | None = None
    ) -> None:
        del timeout
        coro.close()

    monkeypatch.setattr(proxy_trunc, "_run_coro_sync", _fake_run_coro_sync, raising=False)
    req_trunc = GenerationRequest(
        prompt_token_ids=[11, 12, 13, 14, 15],
        sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0, truncate_prompt_tokens=2),
    )
    res_trunc = proxy_trunc.submit(req_trunc)
    assert list(req_trunc.prompt_token_ids) == [14, 15]
    assert list(res_trunc.prompt_token_ids) == [14, 15]


def test_grpc_proxy_remote_frontend_limits_clock_and_shutdown_sweep() -> None:
    """Remote-frontend prompt limits, arrival-time clock scope and the shutdown sweep.

    Remote frontends skip local prompt limits, send arrival time only over a Unix socket and
    fail pending results at shutdown even when the caller holds the results lock.
    """
    from queue import Queue

    from tensorrt_llm.executor import GenerationRequest, GenerationResult
    from tensorrt_llm.executor.utils import EngineDeadError
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
    from tensorrt_llm.llmapi.llm import LLM
    from tensorrt_llm.sampling_params import SamplingParams

    # The frontend's default max_num_tokens describes no engine, so it does not reject prompts.
    class _RemoteArgsLLM:
        _check_arguments = LLM._check_arguments
        _is_remote_engine_frontend = True

        def __init__(self) -> None:
            self.args = SimpleNamespace(
                enable_chunked_prefill=False,
                max_num_tokens=8192,
                parallel_config=SimpleNamespace(cp_size=1),
            )

    _RemoteArgsLLM()._check_arguments(20000, SamplingParams(max_tokens=4), is_gen_only=False)

    # arrival_time_ns is a same-machine stamp: only Unix-socket endpoints receive it.
    for endpoint, expected in (
        ("unix:///tmp/engine.sock", True),
        ("unix-abstract:engine", True),
        ("127.0.0.1:50051", False),
        ("dns:///engine:50051", False),
    ):
        p = object.__new__(GenerationExecutorGrpcProxy)
        p.endpoint = endpoint
        assert p._endpoint_is_local_socket() is expected

    # shutdown() run from a thread that already holds _results_lock (a GC finalizer on the
    # event-loop thread) must not deadlock; the pending result is failed once it is released.
    proxy = object.__new__(GenerationExecutorGrpcProxy)
    proxy.endpoint = "127.0.0.1:50051"
    proxy._closing = False
    proxy._shutdown_lock = threading.Lock()
    proxy.doing_shutdown = False
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._error_queue = Queue()
    proxy._healthy = True
    proxy._verified_ready = True
    proxy._loop = None
    proxy._thread = None
    proxy._close_task = None
    proxy._results = {}
    proxy._results_lock = threading.Lock()
    proxy._client_to_handle = {}
    proxy._handle_to_client = {}
    proxy._client_session_gen = {}
    proxy._stop_entries_by_client = {}
    proxy._frag_states = {}
    proxy._wire_decode_logged_handles = set()
    req = GenerationRequest(
        prompt_token_ids=[1],
        sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
    )
    req.set_id(1)
    pending = GenerationResult(req, executor=proxy)
    proxy._results[1] = pending
    finished = threading.Event()

    def _shutdown_holding_lock() -> None:
        with proxy._results_lock:
            proxy.shutdown()
        finished.set()

    caller = threading.Thread(target=_shutdown_holding_lock, daemon=True)
    caller.start()
    assert finished.wait(timeout=30.0), "shutdown() deadlocked while holding _results_lock"
    with pytest.raises(EngineDeadError):
        pending.result(timeout=10.0)


def test_grpc_proxy_review_followups_end_id_pickle_and_fragments() -> None:
    """Pin end_id stop handling, picklable engine errors, and fragment bounds."""
    import copy
    import pickle

    from tensorrt_llm.llmapi.engine_client.grpc_proxy import (
        _MAX_CONTINUATION_ENTRIES,
        GenerationExecutorGrpcProxy,
        _FragmentAssemblyState,
    )

    # Callers that pass every EOS id in stop_token_ids must not send end_id as a stop sequence.
    tok = _DummyTokenizer()
    mapper = RequestMapper(CapabilityCache(_make_caps()), tokenizer=tok)
    sp = SimpleNamespace(end_id=2, stop_token_ids=[2, 7], max_tokens=4)
    req = mapper.prepare_request(
        handle=11, prompt_token_ids=[1, 3], sampling_params=sp, validate=True
    ).request
    assert req.stop.end_id == 2
    assert [list(seq.tokens) for seq in req.stop.sequences] == [[7]]

    # Engine errors that reach LLM callers survive pickle and copy with their fields.
    err = EngineRequestError(
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        "bad value",
        retry_scope=pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
        field="sampling.top_k",
        engine_fatal=True,
    )
    for clone in (pickle.loads(pickle.dumps(err)), copy.copy(err), copy.deepcopy(err)):
        assert type(clone) is EngineRequestError
        assert str(clone) == str(err)
        assert clone.args == err.args
        assert clone.code == err.code
        assert clone.field == err.field
        assert clone.retry_scope == err.retry_scope
        assert clone.engine_fatal is True
        assert clone.status_code == err.status_code

    # A continuation's leading padding counts toward the entry limit.
    state = _FragmentAssemblyState()
    first = {
        "start": _MAX_CONTINUATION_ENTRIES - 1,
        "ids": [1],
        "entries": [None],
        "has_more": True,
    }
    assert state.feed_prompt_logprobs(first) is None
    last = {"start": _MAX_CONTINUATION_ENTRIES, "ids": [2], "entries": [None], "has_more": False}
    with pytest.raises(EngineProtocolError, match="exceeds limit"):
        state.feed_prompt_logprobs(last)

    # REQUEST_DONE rejects a sibling sequence that is still waiting for continuation rows.
    proxy = object.__new__(GenerationExecutorGrpcProxy)
    pending = _FragmentAssemblyState()
    pending.plp_active = True
    proxy._frag_states = {(5, 1): pending}
    done_flags = wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE
    step = SimpleNamespace(
        client_id=5,
        result=SimpleNamespace(sequence_index=0, row_flags=done_flags, finish_reasons=[]),
    )
    with pytest.raises(EngineProtocolError, match="sequence 1 at REQUEST_DONE"):
        proxy._reassemble_step_fragments(step)
    assert proxy._frag_states == {}


def test_grpc_proxy_engine_lost_overflow_perf_gating_and_cleanup() -> None:
    """Pin engine-lost teardown, typed slow-consumer errors, perf gating and state cleanup."""
    from queue import Queue

    from tensorrt_llm.executor import GenerationRequest, GenerationResult
    from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import perf_metrics_emitted
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import (
        GenerationExecutorGrpcProxy,
        _FragmentAssemblyState,
    )
    from tensorrt_llm.sampling_params import SamplingParams

    def _make_proxy(*, max_queued_responses: int = 16384) -> GenerationExecutorGrpcProxy:
        p = object.__new__(GenerationExecutorGrpcProxy)
        p.endpoint = "127.0.0.1:50051"
        p._closing = False
        p._shutdown_lock = threading.Lock()
        p.doing_shutdown = False
        p._engine_dead = False
        p._engine_lost_notified = False
        p._on_engine_lost = None
        p._fatal_error = None
        p._error_queue = Queue()
        p._healthy = True
        p._verified_ready = True
        p._reconnecting = False
        p._control_timeout = 2.0
        p._health_poll_interval = 0.0
        p._max_queued_responses = max_queued_responses
        p._llm_args = None
        p._session_gen = 1
        p._results = {}
        p._results_lock = threading.Lock()
        p._client_to_handle = {}
        p._handle_to_client = {}
        p._client_session_gen = {}
        p._stop_entries_by_client = {}
        p._frag_states = {}
        p._wire_decode_logged_handles = set()
        p._health_task = None
        p._close_task = None
        p._engine_lost_close_task = None
        p._session = None
        p._control = None
        p._loop = None
        p._thread = None
        p._cap_notice_gen = 0
        p._server_info_cache = None
        p._capabilities = CapabilityCache()
        p.postproc_config = SimpleNamespace(num_postprocess_workers=0)
        return p

    def _register(
        proxy: GenerationExecutorGrpcProxy, client_id: int, handle: int
    ) -> GenerationResult:
        req = GenerationRequest(
            prompt_token_ids=[1],
            sampling_params=SamplingParams(max_tokens=10, end_id=2, pad_id=0),
            streaming=True,
        )
        req.set_id(client_id)
        res = GenerationResult(
            req, background_error_handler=proxy._handle_background_error, executor=proxy
        )
        proxy._results[client_id] = res
        proxy._client_to_handle[client_id] = handle
        proxy._handle_to_client[handle] = client_id
        proxy._client_session_gen[client_id] = 1
        return res

    def _token_row(handle: int, token: int, *, first: bool) -> wire_codec.FrameRow:
        return wire_codec.FrameRow(
            handle=handle,
            seq=0,
            tokens=[token],
            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            row_flags=wire_codec.ROW_FLAG_FIRST_ROW if first else 0,
        )

    # A lost engine stops the health watch before another health RPC or reconnect.
    health_calls: list[float] = []

    class _Control:
        async def health(self, timeout: float) -> SimpleNamespace:
            health_calls.append(timeout)
            return SimpleNamespace(state=pb.control_pb2.HEALTH_STATE_SERVING)

    watched = _make_proxy()
    watched._control = _Control()
    watched._engine_dead = True
    asyncio.run(asyncio.wait_for(watched._watch_health(), timeout=2.0))
    assert health_calls == []

    # Declaring the engine lost cancels the health watch and closes the session.
    closed: list[bool] = []

    class _Session:
        async def close(self, *, cancel_inflight: bool = True) -> None:
            closed.append(cancel_inflight)

    async def _lose_engine() -> asyncio.Task[None]:
        p = _make_proxy()
        p._loop = asyncio.get_running_loop()
        p._session = _Session()
        p._health_task = asyncio.create_task(asyncio.sleep(30))
        p._mark_engine_lost("engine gone")
        close_task = p._engine_lost_close_task
        assert close_task is not None
        await asyncio.wait_for(close_task, timeout=5.0)
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(p._health_task, timeout=5.0)
        return p._health_task

    health_task = asyncio.run(_lose_engine())
    assert health_task.cancelled()
    assert closed == [True]

    # Slow-consumer overflow fails with a typed 503 error ahead of the unread backlog.
    overflow = _make_proxy(max_queued_responses=2)
    aborted: list[int] = []

    class _AbortSession:
        def abort_inflight_handle(
            self, handle: int, *, reason: int = 0, send_cancel: bool = True
        ) -> None:
            del reason, send_cancel
            aborted.append(handle)

    overflow._session = _AbortSession()
    overflow._thread = threading.current_thread()
    res = _register(overflow, 1, 88)
    for step_idx in range(3):
        overflow._on_frame_rows(step_idx + 1, [_token_row(88, 10 + step_idx, first=step_idx == 0)])
    assert aborted == [88]
    assert res.queue.qsize() == 3
    queued_first = res.queue.queue[0]
    assert isinstance(queued_first.error_msg, EngineRequestError)
    with pytest.raises(EngineRequestError, match="Slow consumer queue overflow") as overflow_exc:
        res.result(timeout=5.0)
    assert overflow_exc.value.code == pb.common_pb2.ERROR_CODE_SLOW_CONSUMER
    assert overflow_exc.value.status_code == HTTPStatus.SERVICE_UNAVAILABLE

    # The time breakdown follows the same perf gate as RequestMapper.
    from_args = SimpleNamespace(return_perf_metrics=True, _return_perf_metrics_from_llm_args=True)
    explicit = SimpleNamespace(return_perf_metrics=True, _return_perf_metrics_from_llm_args=False)
    gate = {"default_perf": False, "forced_perf": False}
    assert perf_metrics_emitted(from_args, perf_supported=False, **gate) is False
    assert perf_metrics_emitted(from_args, perf_supported=True, **gate) is True
    assert perf_metrics_emitted(explicit, perf_supported=False, **gate) is True
    assert (
        perf_metrics_emitted(explicit, default_perf=False, perf_supported=False, forced_perf=True)
        is False
    )

    # A failed GetInfo after reconnect drops server info cached from the previous engine.
    class _FailingControl:
        async def get_info(self, timeout: float) -> object:
            raise grpc.aio.AioRpcError(
                grpc.StatusCode.UNAVAILABLE, grpc.aio.Metadata(), grpc.aio.Metadata(), "down"
            )

    stale = _make_proxy()
    stale._control = _FailingControl()
    stale._server_info_cache = object()
    stale._last_iter_seen_by_rank = {}
    stale._last_load_stat_key = None
    stale._verify_tokenizer_fingerprint = lambda: None
    stale._build_request_mapper = lambda: None
    asyncio.run(stale._on_session_reconnected())
    assert stale._server_info_cache is None

    # A decode failure drops the fragment state of every sequence of that request.
    leaking = _make_proxy()
    leaking._thread = threading.current_thread()
    _register(leaking, 5, 55)
    pending = _FragmentAssemblyState()
    pending.plp_active = True
    leaking._frag_states = {(5, 1): pending, (6, 0): _FragmentAssemblyState()}

    def _raise(step_rsp: object) -> None:
        raise EngineProtocolError("broken continuation")

    leaking._reassemble_step_fragments = _raise
    leaking._on_frame_rows(1, [_token_row(55, 10, first=True)])
    assert list(leaking._frag_states) == [(6, 0)]

    # The event-loop thread clears _loop and _thread only after its teardown finishes.
    looped = _make_proxy()
    looped._start_event_loop_thread()
    loop_thread = looped._thread
    assert loop_thread is not None and looped._loop is not None
    looped._loop.call_soon_threadsafe(looped._loop.stop)
    loop_thread.join(timeout=5.0)
    assert not loop_thread.is_alive()
    assert looped._loop is None and looped._thread is None


def test_prompt_logprobs_bounds_and_strict_column_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject oversized start/count/topk, trailing column bytes, and payload_ref."""
    # Oversized start with count=0 (e.g. 0xFFFFFFFF) must be rejected before allocation.
    plp_huge_start = pb.output_pb2.PromptLogprobs(start=0xFFFFFFFF, count=0, has_more=False)
    with pytest.raises(EngineProtocolError, match="start\\+count"):
        decode_prompt_logprobs_proto(plp_huge_start)

    # Oversized count must be rejected before unpacking inline bytes.
    plp_huge_count = pb.output_pb2.PromptLogprobs(
        start=0, count=_MAX_CONTINUATION_ENTRIES + 1, has_more=False
    )
    with pytest.raises(EngineProtocolError, match="start\\+count"):
        decode_prompt_logprobs_proto(plp_huge_count)

    # start + count exceeding limit across valid pieces is rejected before unpacking.
    plp_range_overflow = pb.output_pb2.PromptLogprobs(
        start=_MAX_CONTINUATION_ENTRIES, count=1, has_more=False
    )
    with pytest.raises(EngineProtocolError, match="start\\+count"):
        decode_prompt_logprobs_proto(plp_range_overflow)

    # Topk candidate count exceeding limit is rejected before unpacking topk columns.
    plp_huge_topk = pb.output_pb2.PromptLogprobs(
        start=0,
        count=1,
        ids=struct.pack("<i", 10),
        sampled=struct.pack("<f", -0.5),
        topk_offsets=struct.pack("<2I", 0, _MAX_PROMPT_LOGPROBS_TOPK_ENTRIES + 1),
    )
    with pytest.raises(EngineProtocolError, match="topk candidates"):
        decode_prompt_logprobs_proto(plp_huge_topk)

    # Cumulative topk count across continuation fragments is bounded in FrameDecoder.
    # Use a small budget of 5 and send three 2-candidate fragments so the counter must genuinely
    # accumulate across fragments (2 + 2 <= 5, then + 2 > 5).
    monkeypatch.setattr(frame_decoder_mod, "_MAX_PROMPT_LOGPROBS_TOPK_ENTRIES", 5)
    decoder = FrameDecoder()
    frag1 = pb.output_pb2.PromptLogprobs(
        start=0,
        count=1,
        ids=struct.pack("<i", 10),
        sampled=struct.pack("<f", -0.1),
        topk_offsets=struct.pack("<2I", 0, 2),
        topk_ids=struct.pack("<2i", 10, 11),
        topk_logprobs=struct.pack("<2f", -0.1, -0.2),
        has_more=True,
    )
    frag2 = pb.output_pb2.PromptLogprobs(
        start=1,
        count=1,
        ids=struct.pack("<i", 12),
        sampled=struct.pack("<f", -0.3),
        topk_offsets=struct.pack("<2I", 0, 2),
        topk_ids=struct.pack("<2i", 12, 13),
        topk_logprobs=struct.pack("<2f", -0.3, -0.4),
        has_more=True,
    )
    frag3 = pb.output_pb2.PromptLogprobs(
        start=2,
        count=1,
        ids=struct.pack("<i", 14),
        sampled=struct.pack("<f", -0.5),
        topk_offsets=struct.pack("<2I", 0, 2),
        topk_ids=struct.pack("<2i", 14, 15),
        topk_logprobs=struct.pack("<2f", -0.5, -0.6),
        has_more=False,
    )
    frame1 = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=10,
                seq=0,
                tokens=[1],
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=pb.output_pb2.RowExtra(
                    prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=frag1)
                ),
            )
        ],
        frame_seq=1,
    )
    decoder.decode(frame1)
    st = decoder.get_state(10, 0)
    assert st is not None
    assert st.prompt_logprobs_topk_entries == 2
    frame2 = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=10,
                seq=0,
                tokens=[2],
                row_flags=wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=pb.output_pb2.RowExtra(
                    prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=frag2)
                ),
            )
        ],
        frame_seq=2,
    )
    decoder.decode(frame2)
    st = decoder.get_state(10, 0)
    assert st is not None
    assert st.prompt_logprobs_topk_entries == 4
    frame3 = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=10,
                seq=0,
                tokens=[3],
                row_flags=wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=pb.output_pb2.RowExtra(
                    prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=frag3)
                ),
            )
        ],
        frame_seq=3,
    )
    with pytest.raises(EngineProtocolError, match="topk candidates"):
        decoder.decode(frame3)
    assert decoder.get_state(10, 0) is None

    # count=0 accepts either omitted topk_offsets or a single [0] CSR offset, while rejecting
    # non-zero offsets, bad offset lengths, or non-empty data columns.
    for empty_offsets in (b"", struct.pack("<I", 0)):
        plp_zero_csr = pb.output_pb2.PromptLogprobs(
            start=0, count=0, topk_offsets=empty_offsets, has_more=False
        )
        decoded_zero_csr = decode_prompt_logprobs_proto(plp_zero_csr)
        assert decoded_zero_csr.start == 0
        assert decoded_zero_csr.ids == []
        assert decoded_zero_csr.complete is True

    plp_zero_bad_offset = pb.output_pb2.PromptLogprobs(
        start=0, count=0, topk_offsets=struct.pack("<I", 1), has_more=False
    )
    with pytest.raises(EngineProtocolError, match="topk_offsets"):
        decode_prompt_logprobs_proto(plp_zero_bad_offset)

    plp_zero_extra_offsets = pb.output_pb2.PromptLogprobs(
        start=0, count=0, topk_offsets=struct.pack("<2I", 0, 0), has_more=False
    )
    with pytest.raises(EngineProtocolError, match="topk_offsets"):
        decode_prompt_logprobs_proto(plp_zero_extra_offsets)

    plp_zero_trailing = pb.output_pb2.PromptLogprobs(
        start=0, count=0, ids=struct.pack("<i", 1), has_more=False
    )
    with pytest.raises(EngineProtocolError, match="must be empty when count=0"):
        decode_prompt_logprobs_proto(plp_zero_trailing)

    # payload_ref (shm / blob) must be rejected inside decode_prompt_logprobs_proto even when count=0.
    plp_shm = pb.output_pb2.PromptLogprobs(
        start=0,
        count=0,
        shm=pb.common_pb2.ShmLocation(name="/trtllm_se_test", size=16),
    )
    with pytest.raises(EngineProtocolError, match="payload_ref=shm"):
        decode_prompt_logprobs_proto(plp_shm)

    plp_blob = pb.output_pb2.PromptLogprobs(
        start=0,
        count=1,
        blob=pb.common_pb2.BlobLocation(blob_id=1, size=16),
    )
    with pytest.raises(EngineProtocolError, match="payload_ref=blob"):
        decode_prompt_logprobs_proto(plp_blob)

    # topk_offsets=[0, 0] with non-empty topk_ids/topk_logprobs must raise EngineProtocolError.
    plp_zero_total_trailing = pb.output_pb2.PromptLogprobs(
        start=0,
        count=1,
        ids=struct.pack("<i", 10),
        sampled=struct.pack("<f", -0.5),
        topk_offsets=struct.pack("<2I", 0, 0),
        topk_ids=struct.pack("<i", 99),
    )
    with pytest.raises(EngineProtocolError, match="topk_ids"):
        decode_prompt_logprobs_proto(plp_zero_total_trailing)

    # Absent topk_offsets with non-empty topk_ids/topk_logprobs must raise EngineProtocolError.
    plp_no_offsets_trailing = pb.output_pb2.PromptLogprobs(
        start=0,
        count=1,
        ids=struct.pack("<i", 10),
        sampled=struct.pack("<f", -0.5),
        topk_logprobs=struct.pack("<f", -0.5),
    )
    with pytest.raises(EngineProtocolError, match="topk_offsets is absent"):
        decode_prompt_logprobs_proto(plp_no_offsets_trailing)

    # Column length mismatch raises EngineProtocolError (not raw ValueError).
    plp_bad_len = pb.output_pb2.PromptLogprobs(
        start=0,
        count=2,
        ids=struct.pack("<i", 10),
        sampled=struct.pack("<2f", -0.5, -0.4),
    )
    with pytest.raises(EngineProtocolError, match="prompt_logprobs.ids"):
        decode_prompt_logprobs_proto(plp_bad_len)


def test_frame_decoder_sibling_continuation_check_and_state_cleanup() -> None:
    """Detect unfinished sibling continuations on REQUEST_DONE and clean up on errors."""
    decoder = FrameDecoder()

    # seq=0 starts a PromptLogprobs continuation (has_more=True), then seq=1 arrives with
    # REQUEST_DONE -> must raise EngineProtocolError and clear all sequence states for the handle.
    partial_plp = pb.output_pb2.PromptLogprobs(
        start=0,
        count=1,
        ids=struct.pack("<i", 10),
        sampled=struct.pack("<f", -0.2),
        has_more=True,
    )
    f_start = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=20,
                seq=0,
                tokens=[5],
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=pb.output_pb2.RowExtra(
                    prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=partial_plp)
                ),
            ),
            wire_codec.FrameRow(
                handle=20,
                seq=1,
                tokens=[6],
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
            ),
        ],
        frame_seq=1,
    )
    decoder.decode(f_start)
    assert decoder.get_state(20, 0) is not None
    assert decoder.get_state(20, 1) is not None

    f_done_on_sibling = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=20,
                seq=1,
                tokens=[7],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
            )
        ],
        frame_seq=2,
    )
    with pytest.raises(EngineProtocolError, match="Incomplete PromptLogprobs.*seq=0"):
        decoder.decode(f_done_on_sibling)
    assert decoder.get_state(20, 0) is None
    assert decoder.get_state(20, 1) is None

    # Same check for sibling TimeBreakdown continuation when REQUEST_DONE arrives on another seq.
    partial_tb = pb.output_pb2.TimeBreakdown(has_more=True)
    f_tb_start = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=21,
                seq=0,
                tokens=[5],
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=pb.output_pb2.RowExtra(
                    final_info=pb.output_pb2.FinalInfo(time_breakdown=partial_tb)
                ),
            )
        ],
        frame_seq=3,
    )
    decoder.decode(f_tb_start)
    f_tb_done_sibling = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=21,
                seq=1,
                tokens=[8],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
            )
        ],
        frame_seq=4,
    )
    with pytest.raises(EngineProtocolError, match="Incomplete TimeBreakdown.*seq=0"):
        decoder.decode(f_tb_done_sibling)
    assert decoder.get_state(21, 0) is None
    assert decoder.get_state(21, 1) is None

    # FINISH_REASON_ERROR without ROW_FLAG_REQUEST_DONE clears only that sequence's state,
    # keeping sibling sequence state intact until its own terminal / REQUEST_DONE row arrives.
    f_err_start = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=22, seq=0, tokens=[1], row_flags=wire_codec.ROW_FLAG_FIRST_ROW
            ),
            wire_codec.FrameRow(
                handle=22, seq=1, tokens=[2], row_flags=wire_codec.ROW_FLAG_FIRST_ROW
            ),
        ],
        frame_seq=5,
    )
    decoder.decode(f_err_start)
    assert decoder.get_state(22, 0) is not None
    assert decoder.get_state(22, 1) is not None

    f_err_no_done = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=22,
                seq=0,
                tokens=[],
                finish=pb.common_pb2.FINISH_REASON_ERROR,
                row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=pb.output_pb2.RowExtra(
                    error=pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_INTERNAL, message="boom"
                    )
                ),
            )
        ],
        frame_seq=6,
    )
    err_rows = decoder.decode(f_err_no_done)
    assert len(err_rows) == 1
    assert err_rows[0].finish == pb.common_pb2.FINISH_REASON_ERROR
    assert decoder.get_state(22, 0) is None
    assert decoder.get_state(22, 1) is not None

    # Decode exception inside _apply_row cleans up handle state without leaking _states.
    f_bad_row = wire_codec.encode_frame(
        [wire_codec.FrameRow(handle=23, seq=0, tokens=[9], replace_from=0)],
        frame_seq=7,
    )
    with pytest.raises(EngineProtocolError, match="replace_from"):
        decoder.decode(f_bad_row)
    assert decoder.get_state(23, 0) is None

    # Multi-row frame: seq 0 ERROR|SEQ_FINAL does not drop seq 1's ERROR|SEQ_FINAL|REQUEST_DONE
    # (which preserves seq 1's earlier tokens), while duplicate rows after REQUEST_DONE are skipped
    # and all handle state is cleared.
    f_multi_err_init = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=24, seq=0, tokens=[11], row_flags=wire_codec.ROW_FLAG_FIRST_ROW
            ),
            wire_codec.FrameRow(
                handle=24, seq=1, tokens=[42], row_flags=wire_codec.ROW_FLAG_FIRST_ROW
            ),
        ],
        frame_seq=8,
    )
    decoder.decode(f_multi_err_init)
    f_err_and_sibling = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=24,
                seq=0,
                tokens=[],
                finish=pb.common_pb2.FINISH_REASON_ERROR,
                row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=pb.output_pb2.RowExtra(
                    error=pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_INTERNAL, message="seq 0 error"
                    )
                ),
            ),
            wire_codec.FrameRow(
                handle=24,
                seq=1,
                tokens=[],
                finish=pb.common_pb2.FINISH_REASON_ERROR,
                row_flags=(
                    wire_codec.ROW_FLAG_SEQ_FINAL
                    | wire_codec.ROW_FLAG_REQUEST_DONE
                    | wire_codec.ROW_FLAG_HAS_EXTRA
                ),
                extra=pb.output_pb2.RowExtra(
                    error=pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_INTERNAL, message="seq 1 done"
                    )
                ),
            ),
            wire_codec.FrameRow(
                handle=24,
                seq=1,
                tokens=[],
                finish=pb.common_pb2.FINISH_REASON_ERROR,
                row_flags=(
                    wire_codec.ROW_FLAG_SEQ_FINAL
                    | wire_codec.ROW_FLAG_REQUEST_DONE
                    | wire_codec.ROW_FLAG_HAS_EXTRA
                ),
                extra=pb.output_pb2.RowExtra(
                    error=pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_INTERNAL, message="duplicate done"
                    )
                ),
            ),
        ],
        frame_seq=9,
    )
    multi_err_rows = decoder.decode(f_err_and_sibling)
    assert [r.seq for r in multi_err_rows] == [0, 1]
    assert multi_err_rows[1].is_request_done is True
    assert multi_err_rows[1].error is not None
    assert multi_err_rows[1].error.message == "seq 1 done"
    assert multi_err_rows[1].all_token_ids == [42]
    assert decoder.get_state(24, 0) is None
    assert decoder.get_state(24, 1) is None


def test_redact_addresses_hardening_and_error_info_field() -> None:
    """Redact multi-target ipv4/ipv6, IPv4-mapped/zone/[::1], JSON delimiters, and ErrorInfo.field."""
    # Multi-target ipv4: and ipv6: redact both the full target and each bare host.
    assert (
        redact_addresses(
            "backend 10.0.0.1 and 10.0.0.2 overloaded",
            "ipv4:10.0.0.1:50051,10.0.0.2:50052",
        )
        == "backend <engine> and <engine> overloaded"
    )
    assert (
        redact_addresses(
            "peer [fd00::1] and fd00::2 unreachable",
            "ipv6:[fd00::1]:50051,[fd00::2]:50052",
        )
        == "peer <engine> and <engine> unreachable"
    )
    assert (
        redact_addresses("peers ipv4:10.0.0.1:50051,10.0.0.2:50052 failed")
        == "peers <engine> failed"
    )
    assert (
        redact_addresses("peers ipv6:[fd00::1]:50051,[fd00::2]:50052 failed")
        == "peers <engine> failed"
    )

    # IPv4-mapped IPv6, zone IDs, and short [::1] forms are redacted.
    assert redact_addresses("peer [::ffff:10.0.0.1]:50051 refused") == "peer <engine> refused"
    assert redact_addresses("peer [fe80::1%eth0]:50051 refused") == "peer <engine> refused"
    assert (
        redact_addresses("peer [::1] and ::1 refused", "[::1]:50051")
        == "peer <engine> and <engine> refused"
    )
    # Bare IPv6 adjacent to sentence/message punctuation (":" / ".") is still redacted,
    # while distinct addresses sharing a suffix (e.g. "::1" inside "fe80::1") remain untouched.
    assert (
        redact_addresses("connect to fd00::1: connection refused", "ipv6:[fd00::1]:50051")
        == "connect to <engine>: connection refused"
    )
    assert (
        redact_addresses("Connection reset by peer fd00::1.", "ipv6:[fd00::1]:50051")
        == "Connection reset by peer <engine>."
    )
    assert (
        redact_addresses("peer:fd00::1 refused", "ipv6:[fd00::1]:50051") == "peer:<engine> refused"
    )
    # Hex-ending label prefixes (backend:, failed:, node1:) must not suppress bare IPv6 redaction.
    for labeled in ("backend:fd00::1", "failed:fd00::1", "node1:fd00::1"):
        prefix = labeled.split(":", 1)[0]
        assert redact_addresses(f"{labeled} refused", "ipv6:[fd00::1]:50051") == (
            f"{prefix}:<engine> refused"
        )
    # Non-hex tokens and longer IPv6 addresses sharing a prefix/suffix remain untouched.
    assert (
        redact_addresses("peer fe80::1 and ::1:2 failed", "[::1]:50051")
        == "peer fe80::1 and ::1:2 failed"
    )
    assert (
        redact_addresses("connect to fe80::1:2: connection refused", "[fe80::1]:50051")
        == "connect to fe80::1:2: connection refused"
    )
    assert redact_addresses("fe80::1:2:refused", "[fe80::1]:50051") == "fe80::1:2:refused"
    assert redact_addresses("fe80::1:refused", "[fe80::1]:50051") == "<engine>:refused"
    assert (
        redact_addresses("connect to 2001:db8::1:2.", "[2001:db8::1]:50051")
        == "connect to 2001:db8::1:2."
    )
    assert (
        redact_addresses("peer:2001:db8::1 refused", "[db8::1]:50051") == "peer:2001:db8::1 refused"
    )
    assert redact_addresses("backend::fd00::1 refused", "fd00::1") == "backend::<engine> refused"
    assert redact_addresses("peer 2001:db8::1 refused", "db8::1") == "peer 2001:db8::1 refused"
    # Bare IPv6 with configured port or attached zone is redacted without over-matching longer IPs.
    assert (
        redact_addresses("engine at fd00::1:50051 is shutting down", "[fd00::1]:50051")
        == "engine at <engine> is shutting down"
    )
    assert (
        redact_addresses("peer fd00::1%eth0 unreachable", "[fd00::1]:50051")
        == "peer <engine> unreachable"
    )
    assert (
        redact_addresses("peer fe80::1:8000 down", "[fe80::1%25eth0]:8000") == "peer <engine> down"
    )
    assert (
        redact_addresses("peer fd00::1:8000:Connection refused", "[fd00::1]:8000")
        == "peer <engine>:Connection refused"
    )
    assert (
        redact_addresses("peer fe80::1:50051 refused", "[::1]:50051")
        == "peer fe80::1:50051 refused"
    )
    assert (
        redact_addresses("ns::1 and ::1ms and fe80::1%enp0s3", "[::1]:50051")
        == "ns::1 and ::1ms and fe80::1%enp0s3"
    )
    assert (
        redact_addresses("peer fe80::1%enp0s3 stayed", "ipv6:[fe80::1%en]:50051")
        == "peer fe80::1%enp0s3 stayed"
    )
    assert (
        redact_addresses("peer fe80::1%eth0.vlan1 stayed", "ipv6:[fe80::1%eth0]:50051")
        == "peer fe80::1%eth0.vlan1 stayed"
    )
    # Bare IPv4:port and hex-only host:port targets still redact bare host occurrences.
    assert (
        redact_addresses("connect to 10.0.0.1 failed", "10.0.0.1:50051")
        == "connect to <engine> failed"
    )
    assert (
        redact_addresses("DNS lookup failed for cafe.beef", "cafe.beef:50051")
        == "DNS lookup failed for <engine>"
    )
    # Unbracketed ipv6: targets (::1, fd00::1, fe80::1%eth0) route through IPv6 variant logic.
    assert (
        redact_addresses("peer ::1 and fe80::1 refused", "ipv6:::1")
        == "peer <engine> and fe80::1 refused"
    )
    assert (
        redact_addresses("peer fd00::1 and fd00: other", "ipv6:fd00::1")
        == "peer <engine> and fd00: other"
    )
    assert (
        redact_addresses("peer fe80::1%25eth0 refused", "ipv6:fe80::1%eth0")
        == "peer <engine> refused"
    )
    assert (
        redact_addresses("dial fe80::1%eth0:50051 refused", "ipv6:[fe80::1%25eth0]:50051")
        == "dial <engine> refused"
    )
    assert (
        redact_addresses("fe80::1%eth0:refused", "ipv6:[fe80::1%eth0]:50051") == "<engine>:refused"
    )
    assert redact_addresses("peers ipv6:fd00::1,fd00::2 failed") == "peers <engine> failed"
    assert (
        redact_addresses("peers ipv6:%5Bfd00::1%5D:50051,%5Bfd00::2%5D:50052 failed")
        == "peers <engine> failed"
    )
    assert (
        redact_addresses("peers ipv6:%5bfd00::1%5d:50051,%5bfd00::2%5d:50052 failed")
        == "peers <engine> failed"
    )
    assert redact_addresses("peers ipv6:fd00::1,2001:db8:: failed") == "peers <engine> failed"
    assert redact_addresses("peers ipv6:2001:db8::,fd00::1 failed") == "peers <engine> failed"
    assert redact_addresses("peers ipv6:fd00::1,fe80::%eth0 failed") == "peers <engine> failed"
    assert (
        redact_addresses("peers ipv6:fd00::1,fd00::2%eth0:50052 failed") == "peers <engine> failed"
    )
    assert (
        redact_addresses("peer ipv6:fe80::1:2,fe80::1:3 failed", "ipv6:fe80::1")
        == "peer <engine> failed"
    )
    assert (
        redact_addresses("peer fd00::1%eth0:50051 refused", "[fd00::1]:50051")
        == "peer <engine> refused"
    )
    assert (
        redact_addresses("peer 2001:db8::1:8000:1 failed", "[2001:db8::1]:8000")
        == "peer 2001:db8::1:8000:1 failed"
    )
    assert redact_addresses("dial %5bfd00::1%5d:50051 refused") == "dial <engine> refused"
    assert (
        redact_addresses("dial fd00::1 refused", "ipv6:%5Bfd00::1%5D:50051")
        == "dial <engine> refused"
    )
    assert (
        redact_addresses("ipv6:[fd00::1]:50051,%5Bfd00::2%5D:50052: Failed", "ipv6:[fd00::1]:50051")
        == "<engine>: Failed"
    )
    assert (
        redact_addresses("ipv6:[fd00::1]:50051,fd00::2:Failed", "ipv6:[fd00::1]:50051")
        == "<engine>:Failed"
    )
    assert redact_addresses("ipv6:[fd00::1]:50051,fd00::2:Failed") == "<engine>:Failed"
    assert (
        redact_addresses("ipv6:[fd00::1]:50051,fd00::2: Failed", "ipv6:[fd00::1]:50051")
        == "<engine>: Failed"
    )
    assert redact_addresses("ipv6:[fd00::1]:50051,fd00::2: Failed") == "<engine>: Failed"
    assert redact_addresses("peer `ipv6:fd00::1` down", "[fd00::1]:50051") == "peer `<engine>` down"
    assert redact_addresses("peer `ipv6:fd00::1` down") == "peer `<engine>` down"
    assert (
        redact_addresses("err ipv6:fe80::1%eth0|next", "[fe80::1%eth0]:50051")
        == "err <engine>|next"
    )
    assert redact_addresses("err ipv6:fe80::1%eth0|next") == "err <engine>|next"
    assert redact_addresses("ipv6:2001:db8::1/64") == "<engine>/64"
    assert redact_addresses("ipv6:fd00::1!boom") == "<engine>!boom"
    assert redact_addresses("ipv6:[::1],ipv6:[::2]") == "<engine>,<engine>"
    assert redact_addresses("ipv6:[::1],retrying") == "<engine>,retrying"
    assert redact_addresses("ipv6:[::1],face:book") == "<engine>,face:book"
    assert (
        redact_addresses("ipv6:[fd00::1]:50051,[fd00::2]%eth0", "ipv6:[fd00::1]:50051")
        == "<engine>%eth0"
    )
    assert (
        redact_addresses("ipv4:10.0.0.1:50051,10.0.0.2%20failed", "ipv4:10.0.0.1:50051")
        == "<engine>%20failed"
    )
    assert (
        redact_addresses("peer ipv6:fe80::1%eth0 failed", "ipv6:fe80::1") == "peer <engine> failed"
    )
    assert (
        redact_addresses("ipv4:10.0.0.1:50051,12:34:56,status=503")
        == "<engine>,12:34:56,status=503"
    )
    assert (
        redact_addresses("ipv4:10.0.0.1:50051,12:34:56,status=503", "ipv4:10.0.0.1:50051")
        == "<engine>,12:34:56,status=503"
    )
    assert (
        redact_addresses("connect dns://10.0.0.1:53/[fd00::1] failed", "dns://10.0.0.1:53")
        == "connect <engine> failed"
    )
    assert (
        redact_addresses("connect dns://[fd00::1]:53/[fd00::2] failed", "dns://[fd00::1]:53")
        == "connect <engine> failed"
    )
    assert (
        redact_addresses("connect dns://10.0.0.1:53/[fd00::1]:50051 failed", "dns://10.0.0.1:53")
        == "connect <engine> failed"
    )
    assert (
        redact_addresses("dial `dns://10.0.0.1:53/svc` failed", "dns://10.0.0.1:53")
        == "dial `<engine>` failed"
    )
    assert (
        redact_addresses("dial dns://10.0.0.1:53/svc: Connection refused", "dns://10.0.0.1:53")
        == "dial <engine>: Connection refused"
    )
    # Non-ASCII/CJK-adjacent configured IPv6 hosts and addr.port notation are redacted (an ASCII
    # run glued directly to a non-ASCII word counts as part of that label unless it contains ":"),
    # while longer valid IPv6 literals (including dotted IPv4-embedded IPv6) and CJK "::" stay intact.
    assert redact_addresses("连接fd00::1失败", "[fd00::1]:50051") == "连接<engine>失败"
    assert (
        redact_addresses("fd00::1に接続できません", "[fd00::1]:50051") == "<engine>に接続できません"
    )
    assert redact_addresses("连接fe80::1%eth0失败", "[fe80::1%eth0]:50051") == "连接<engine>失败"
    assert redact_addresses("连接fd00::1:50051失败", "[fd00::1]:50051") == "连接<engine>失败"
    assert redact_addresses("连接::1失败", "[::1]:50051") == "连接<engine>失败"
    assert redact_addresses("连接2001:db8::1失败", "[db8::1]:50051") == "连接2001:<engine>失败"
    assert redact_addresses("连接2001:0:db8::1失败", "[db8::1]:50051") == "连接2001:0:db8::1失败"
    assert redact_addresses("连接：2001:db8::1失败", "[db8::1]:50051") == "连接：2001:db8::1失败"
    assert redact_addresses("连接fe80::1:2失败", "[fe80::1]:50051") == "连接fe80::1:2失败"
    assert redact_addresses("连接：fd00::1:9000失败", "[fd00::1]:50051") == "连接：fd00::1:9000失败"
    assert redact_addresses("连接：fd00::1失败", "[fd00::1]:50051") == "连接：<engine>失败"
    assert redact_addresses("节点1:fd00::1 refused", "[fd00::1]:50051") == "节点1:<engine> refused"
    assert (
        redact_addresses("节点12:fd00::1 refused", "[fd00::1]:50051") == "节点12:<engine> refused"
    )
    assert (
        redact_addresses("错误码1234:fd00::1 连接失败", "[fd00::1]:50051")
        == "错误码1234:<engine> 连接失败"
    )
    assert (
        redact_addresses("端口8080:fd00::1:50051 拒绝", "[fd00::1]:50051")
        == "端口8080:<engine> 拒绝"
    )
    assert redact_addresses("त्रुटि1:fd00::1 refused", "[fd00::1]:50051") == "त्रुटि1:<engine> refused"
    assert redact_addresses("ที่1234:fd00::1", "[fd00::1]:50051") == "ที่1234:<engine>"
    assert redact_addresses("模块::函数", "[::]:50051") == "模块::函数"
    assert (
        redact_addresses("peer fd00::1.50051 reset", "[fd00::1]:50051")
        == "peer <engine>.50051 reset"
    )
    assert (
        redact_addresses("peer fd00::1.2.3.4 reset", "[fd00::1]:50051")
        == "peer fd00::1.2.3.4 reset"
    )
    assert (
        redact_addresses("peer fd00::1.2.3.4.50051 reset", "[fd00::1]:50051")
        == "peer fd00::1.2.3.4.50051 reset"
    )
    assert (
        redact_addresses("peer fe80::1:2.50051 reset", "[fe80::1]:50051")
        == "peer fe80::1:2.50051 reset"
    )
    assert (
        redact_addresses("peer fe80::1%eth0.50051 reset", "[fe80::1%eth0]:50051")
        == "peer fe80::1%eth0.50051 reset"
    )
    # Hostnames ending in -ipv6/-dns/-unix/.vsock, parenthesized/comma unix: targets followed by
    # gRPC's ": reason", and a host named "engine" do not leak or nest "<engine>".
    assert (
        redact_addresses(
            "DNS resolution failed for gpu-node-ipv6:50051: timeout", "gpu-node-ipv6:50051"
        )
        == "DNS resolution failed for <engine>: timeout"
    )
    assert (
        redact_addresses("DNS resolution failed for gpu-node-ipv6:50051:404", "gpu-node-ipv6:50051")
        == "DNS resolution failed for <engine>:404"
    )
    assert (
        redact_addresses("DNS resolution failed for gpu-node-ipv6:50051:bad", "gpu-node-ipv6:50051")
        == "DNS resolution failed for <engine>:bad"
    )
    assert (
        redact_addresses("dial gpu-node-ipv6:50051.bak", "gpu-node-ipv6:50051")
        == "dial <engine>.bak"
    )
    assert (
        redact_addresses("GET http://gpu-node-ipv6:8000/metrics failed", "gpu-node-ipv6:50051")
        == "GET http://<engine>:8000/metrics failed"
    )
    assert (
        redact_addresses("KV peer gpu-node-unix-abstract:8001 down", "gpu-node-unix-abstract:50051")
        == "KV peer <engine>:8001 down"
    )
    assert (
        redact_addresses(
            "connect to unix:/workspace/run/gpu-node-ipv6:50051.kv-peer.sock failed",
            "gpu-node-ipv6:50051",
        )
        == "connect to <engine> failed"
    )
    assert "kv-peer" not in redact_addresses(
        "route unix:///workspace/run/engine.sock|unix:/workspace/run/kv-peer.sock failed",
        "unix:///workspace/run/engine.sock",
    )
    assert "kv-peer" not in redact_addresses(
        "route dns:///gpu-node-7:50051|unix:/workspace/run/kv-peer.sock failed",
        "dns:///gpu-node-7:50051",
    )
    assert "fd00::9" not in redact_addresses(
        "target=dns:///gpu-node-7:50051&peer=ipv6:fd00::9",
        "dns:///gpu-node-7:50051",
    )
    assert (
        redact_addresses("connect dns://10.0.0.1:53/GPU-NODE-DNS:50051 failed", "dns://10.0.0.1:53")
        == "connect <engine> failed"
    )
    assert (
        redact_addresses(
            "dial dns://10.0.0.1:53/gpu-node-IPV6:50051/secret-tenant failed",
            "dns://10.0.0.1:53",
        )
        == "dial <engine> failed"
    )
    assert (
        redact_addresses(
            "connect dns://10.0.0.1:53/coredns: Connection refused", "dns://10.0.0.1:53"
        )
        == "connect <engine>: Connection refused"
    )
    assert (
        redact_addresses(
            "connect dns://10.0.0.1:53/gpu-node-ipv6:50051 failed", "dns://10.0.0.1:53"
        )
        == "connect <engine> failed"
    )
    assert (
        redact_addresses("connect unix:///run/engine-unix: refused", "unix:///run/engine")
        == "connect <engine>: refused"
    )
    assert (
        redact_addresses("GET http://gpu-node-ipv6:8000/metrics failed", "gpu-node-ipv6")
        == "GET http://<engine>:8000/metrics failed"
    )
    assert (
        redact_addresses("peer-unix:/workspace/peer.sock refused", "peer-unix:50051")
        == "peer-<engine> refused"
    )
    assert (
        redact_addresses("peer-dns:///kv-peer:8001 failed", "peer-dns:50051")
        == "peer-<engine> failed"
    )
    assert (
        redact_addresses("dial kv-node.a-ipv6:53 failed", "dns://a-ipv6:53/kv-node.a-ipv6:50051")
        == "dial <engine>:53 failed"
    )
    assert (
        redact_addresses(
            "DNS resolution failed for gpu-node-dns:50051: timeout",
            "dns:///gpu-node-dns:50051",
        )
        == "DNS resolution failed for <engine>: timeout"
    )
    assert (
        redact_addresses(
            "DNS resolution failed for gpu-node-dns:50051:503",
            "dns:///gpu-node-dns:50051",
        )
        == "DNS resolution failed for <engine>:503"
    )
    assert (
        redact_addresses("connect failed for node-unix:50051", "node-unix:50051")
        == "connect failed for <engine>"
    )
    assert (
        redact_addresses("connect failed for a.vsock:50051", "a.vsock:50051")
        == "connect failed for <engine>"
    )
    assert redact_addresses("peer-unix:/workspace/peer.sock refused") == "peer-<engine> refused"
    assert redact_addresses("peer-unix:1234/engine.sock refused") == "peer-<engine> refused"
    assert redact_addresses("peer-unix-abstract:12345 refused") == "peer-<engine> refused"
    assert redact_addresses("kv-vsock:3:50051 refused") == "kv-<engine> refused"
    assert (
        redact_addresses("KV peer 10.0.0.9:8001 unreachable", "engine:50051")
        == "KV peer <engine> unreachable"
    )
    assert (
        redact_addresses("KV peer 10.0.0.9:8001 unreachable", "dns:///engine:50051")
        == "KV peer <engine> unreachable"
    )
    assert (
        redact_addresses(
            "unix:///workspace/run/(private)/engine.sock: Connection refused",
            "unix:///workspace/run/(private)/engine.sock",
        )
        == "<engine>: Connection refused"
    )
    assert (
        redact_addresses(
            "unix:///workspace/run/(private)/engine.sock:Connection refused",
            "unix:///workspace/run/(private)/engine.sock",
        )
        == "<engine>:Connection refused"
    )
    assert (
        redact_addresses(
            "dial `unix:///run/(private)/engine.sock` failed",
            "unix:///run/(private)/engine.sock",
        )
        == "dial `<engine>` failed"
    )
    assert (
        redact_addresses(
            "dial unix:///run/a,b/engine.sock: refused",
            "unix:///run/a,b/engine.sock",
        )
        == "dial <engine>: refused"
    )
    assert (
        redact_addresses(
            "dial unix:///run/(private)/engine.sock.bak failed",
            "unix:///run/(private)/engine.sock",
        )
        == "dial <engine> failed"
    )
    assert (
        redact_addresses(
            "unix:/workspace/models/llama(70b)/engine.sock: No such file or directory",
            "unix:///workspace/models/llama(70b)/engine.sock",
        )
        == "<engine>: No such file or directory"
    )
    assert (
        redact_addresses(
            "unix:///workspace/models/llama(70b)/engine.sock: No such file or directory",
            "unix:/workspace/models/llama(70b)/engine.sock",
        )
        == "<engine>: No such file or directory"
    )
    assert (
        redact_addresses(
            "unix-abstract:trtllm-engine(0): Address already in use",
            "unix-abstract:trtllm-engine(0)",
        )
        == "<engine>: Address already in use"
    )
    # Portless ipv6:[...], dns://[v6]:port/host, and triple-slash multi-target ipv4/ipv6.
    assert redact_addresses("peer ipv6:[fd00::1] failed") == "peer <engine> failed"
    assert redact_addresses('{"peer":"ipv6:[fd00::1]"}') == '{"peer":"<engine>"}'
    assert (
        redact_addresses("connect dns://[fd00::1]:53/secret-host.internal:50051 failed")
        == "connect <engine> failed"
    )
    assert (
        redact_addresses("peer ipv4:///10.0.0.1:50051,10.0.0.2:50052 failed")
        == "peer <engine> failed"
    )
    # Exact UDS socket paths containing embedded IP:port are redacted as a single unit while
    # preserving single-unit replacement across unix:/// vs unix:/ URI forms.
    assert (
        redact_addresses(
            "cannot open /run/private/10.0.0.1:50051.sock",
            "unix:///run/private/10.0.0.1:50051.sock",
        )
        == "cannot open <engine>"
    )
    assert (
        redact_addresses(
            "dial unix:/run/engine.sock refused",
            "unix:///run/engine.sock",
        )
        == "dial <engine> refused"
    )
    assert (
        redact_addresses(
            "dial unix:///run/engine.sock refused",
            "unix:/run/engine.sock",
        )
        == "dial <engine> refused"
    )
    assert (
        redact_addresses(
            "dial unix:/run/(private)/engine.sock refused",
            "unix:///run/(private)/engine.sock",
        )
        == "dial <engine> refused"
    )
    assert (
        redact_addresses(
            "dial unix:///run/(private)/engine.sock refused",
            "unix:/run/(private)/engine.sock",
        )
        == "dial <engine> refused"
    )
    assert (
        redact_addresses(
            "dial unix:/run/engine.sock.bak failed",
            "unix:///run/engine.sock",
        )
        == "dial <engine> failed"
    )
    assert (
        redact_addresses(
            "dial unix:///run/engine.sock.bak failed",
            "unix:/run/engine.sock",
        )
        == "dial <engine> failed"
    )
    # Non-IPv6 bracketed numbers must not be falsely redacted.
    assert redact_addresses("version [1.2]:80 and bucket [0]:128") == (
        "version [1.2]:80 and bucket [0]:128"
    )
    # RFC 6874 %25-encoded and raw % zone IDs interoperate without leaking interface names.
    assert (
        redact_addresses("peer fe80::1%eth0 refused", "ipv6:[fe80::1%25eth0]:50051")
        == "peer <engine> refused"
    )
    assert (
        redact_addresses("peer fe80::1%25eth0 refused", "ipv6:[fe80::1%eth0]:50051")
        == "peer <engine> refused"
    )
    # IPv4-mapped IPv6 bare host:port, dns:/// with scheme-suffix bare target, and portless %5B...%5D.
    assert (
        redact_addresses("peer ::ffff:10.0.0.1:50051 refused", "[::ffff:10.0.0.1]:50051")
        == "peer <engine> refused"
    )
    assert (
        redact_addresses("peer ::ffff:10.0.0.1:50051 refused", "ipv6:[::ffff:10.0.0.1]:50051")
        == "peer <engine> refused"
    )
    assert (
        redact_addresses(
            "peer 0:0:0:0:0:ffff:10.0.0.1:50051 refused", "[0:0:0:0:0:ffff:10.0.0.1]:50051"
        )
        == "peer <engine> refused"
    )
    assert redact_addresses("peer ::0:0:0:0:ffff:10.0.0.1:50051 refused") == "peer <engine> refused"
    assert redact_addresses("peer ::ffff:10.0.0.1%eth0:50051 refused") == "peer <engine> refused"
    assert (
        redact_addresses("peer:::ffff:10.0.0.1:50051 refused", "[::ffff:10.0.0.1]:50051")
        == "peer:<engine> refused"
    )
    assert (
        redact_addresses("backend:64:ff9b::10.0.0.1:50051 refused", "[64:ff9b::10.0.0.1]:50051")
        == "backend:<engine> refused"
    )
    assert redact_addresses("peer:10.0.0.1:50051 refused") == "peer:<engine> refused"
    assert redact_addresses("peer::10.0.0.1:50051 refused") == "peer::<engine> refused"
    assert redact_addresses("模块::10.0.0.1:50051 refused") == "模块::<engine> refused"
    assert (
        redact_addresses("1:2:3:4:5:6::7:8:9:a:10.0.0.1:50051") == "1:2:3:4:5:6::7:8:9:a:<engine>"
    )
    assert (
        redact_addresses("dial dns:///gpu-node-ipv6:50051 failed", "gpu-node-ipv6:50051")
        == "dial <engine> failed"
    )
    assert (
        redact_addresses("dial dns:gpu-node-ipv6:50051 failed", "gpu-node-ipv6:50051")
        == "dial <engine> failed"
    )
    assert (
        redact_addresses("dial ipv4:gpu-node-ipv6:50051 failed", "gpu-node-ipv6:50051")
        == "dial <engine> failed"
    )
    assert (
        redact_addresses("POST http://gpu-node-ipv6:50051/v1/chat failed", "gpu-node-ipv6:50051")
        == "POST http://<engine>/v1/chat failed"
    )
    assert (
        redact_addresses(
            "GET https://secret-cluster-dns:8443/metrics failed", "secret-cluster-dns:8443"
        )
        == "GET https://<engine>/metrics failed"
    )
    assert (
        redact_addresses(
            "call grpc://corp-node-unix:50051/Engine/Submit failed", "corp-node-unix:50051"
        )
        == "call grpc://<engine>/Engine/Submit failed"
    )
    assert (
        redact_addresses("dial DNS:///gpu-node-ipv6:50051:404 failed", "gpu-node-ipv6:50051")
        == "dial DNS:///<engine>:404 failed"
    )
    assert (
        redact_addresses("coredns:gpu-node-ipv6:50051:404 refused", "gpu-node-ipv6:50051")
        == "coredns:<engine>:404 refused"
    )
    assert (
        redact_addresses("peer:gpu-node-ipv6:50051:404 refused", "gpu-node-ipv6:50051")
        == "peer:<engine>:404 refused"
    )
    assert (
        redact_addresses("peer %5Bfd00::1%5D refused", "ipv6:%5Bfd00::1%5D:50051")
        == "peer <engine> refused"
    )
    assert (
        redact_addresses("peer %5bfd00::1%5d refused", "ipv6:[fd00::1]:50051")
        == "peer <engine> refused"
    )
    assert (
        redact_addresses("peer %5Bfd00::1%25eth0%5D refused", "ipv6:[fd00::1]:50051")
        == "peer <engine> refused"
    )
    assert (
        redact_addresses("peer %5Bfe80::1%25eth0%5D refused", "ipv6:[fe80::1%eth0]:50051")
        == "peer <engine> refused"
    )
    assert (
        redact_addresses("peer %5Bfe80::1%enp0s3%5D refused", "ipv6:[fe80::1%eth0]:50051")
        == "peer %5Bfe80::1%enp0s3%5D refused"
    )

    # JSON and parenthesis delimiters are preserved instead of consumed by greedy matching.
    assert (
        redact_addresses('{"target":"ipv4:10.0.0.1:50051","errno":111}')
        == '{"target":"<engine>","errno":111}'
    )
    assert redact_addresses("(unix:///tmp/a.sock), retry") == "(<engine>), retry"

    # Relative unix:/unix-abstract: and portless dns:/unix:// names are token-anchored, and
    # short (1-3 char) relative/abstract names or colon-containing abstract names do not corrupt prose.
    assert (
        redact_addresses("request unsupported on engine", "unix-abstract:port")
        == "request unsupported on engine"
    )
    assert (
        redact_addresses("failed on port (unix-abstract:port)", "unix-abstract:port")
        == "failed on <engine> (<engine>)"
    )
    assert (
        redact_addresses("failed to connect with id 12", "unix:to")
        == "failed to connect with id 12"
    )
    assert (
        redact_addresses("failed to connect with id 12", "unix-abstract:id")
        == "failed to connect with id 12"
    )
    assert (
        redact_addresses("xsvc:foo and svc:fooy stayed", "unix-abstract:svc:foo")
        == "xsvc:foo and svc:fooy stayed"
    )
    assert (
        redact_addresses("connect to svc:foo failed", "unix-abstract:svc:foo")
        == "connect to <engine> failed"
    )
    assert (
        redact_addresses("request unsupported on engine", "unix:port")
        == "request unsupported on engine"
    )
    for portless_target in ("dns:port", "dns:///port", "dns://10.0.0.2/port", "unix://port"):
        assert (
            redact_addresses("request unsupported on engine", portless_target)
            == "request unsupported on engine"
        )

    # ErrorInfo.field redacts embedded addresses while preserving standard dotted logical field paths.
    err = error_info_to_exception(
        pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            message="bad backend 10.0.0.1",
            field="route[10.0.0.2:50052]",
        ),
        target="ipv4:10.0.0.1:50051,10.0.0.2:50052",
    )
    assert err.field == "route[<engine>]"
    assert "10.0.0.1" not in str(err)
    assert "10.0.0.2" not in str(err)

    for logical_target in ("dns:///sampling:50051", "dns:///sampling", "sampling:50051"):
        for logical_field in ("sampling.top_k", "sampling"):
            logical_err = error_info_to_exception(
                pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                    message="invalid value from sampling",
                    field=logical_field,
                ),
                target=logical_target,
            )
            assert logical_err.field == logical_field
            assert "<engine>" in str(logical_err)

    for fqdn_field, expected_field in (
        ("internal.corp.example", "<engine>"),
        ("internal.corp.example.sub", "<engine>.sub"),
        ("route.internal.corp.example", "route.<engine>"),
    ):
        fqdn_err = error_info_to_exception(
            pb.common_pb2.ErrorInfo(
                code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                message="bad target",
                field=fqdn_field,
            ),
            target="dns:///internal.corp.example:50051",
        )
        assert fqdn_err.field == expected_field


def test_session_writer_loop_does_not_swallow_progress_on_oversized_submit() -> None:
    """Oversized single-request rejection in _writer_loop must not swallow unreported progress."""

    async def _run() -> None:
        caps = _make_caps()
        received_standalone_progress: list[int] = []
        progress_seen = asyncio.Event()

        class _AcceptOnlySvc(grpc_stubs.SessionServiceServicer):
            async def Stream(
                self,
                request_iterator: grpc.aio.StreamStreamCall[object, object],
                context: grpc.aio.ServicerContext[object, object],
            ) -> None:
                first = await request_iterator.__anext__()
                assert first.WhichOneof("payload") == "open"
                await context.write(
                    pb.session_pb2.ServerMessage(
                        accepted=pb.session_pb2.SessionAccepted(
                            version=pb.common_pb2.ProtocolVersion(
                                major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                            ),
                            session_id=91,
                            capabilities=caps,
                            limits=pb.session_pb2.SessionLimits(
                                max_submit_batch=16,
                                max_submit_bytes=1 << 20,
                                max_request_bytes=1 << 20,
                                progress_interval_frames=100,
                                progress_interval_ms=60_000,
                                session_stall_timeout_ms=120_000,
                            ),
                        )
                    )
                )
                async for msg in request_iterator:
                    if msg.WhichOneof("payload") == "progress":
                        received_standalone_progress.append(int(msg.progress.consumed_frame_seq))
                        progress_seen.set()

        server = grpc.aio.server()
        grpc_stubs.add_SessionServiceServicer_to_server(_AcceptOnlySvc(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()

        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        sess: SessionClient | None = None
        try:
            sess = SessionClient(channel, endpoint=f"127.0.0.1:{port}")
            await sess.open(timeout=5.0)
            assert sess.state is not None

            # Record unreported frame consumption while keeping standalone progress below threshold.
            sess._local_consumed_frame_seq = 5
            sess._last_reported_frame_seq = 0
            sess._unreported_frame_bytes = 512

            # Submit two requests that pass submit() checks, then tighten max_submit_bytes before
            # the writer loop runs so the single-request guard rejects them without writing.
            req1 = pb.request_pb2.Request(
                prompt_tokens=[1] * 32,
                phase=pb.common_pb2.PHASE_AGGREGATED,
                stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
            )
            req2 = pb.request_pb2.Request(
                prompt_tokens=[2] * 32,
                phase=pb.common_pb2.PHASE_AGGREGATED,
                stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
            )
            s1 = sess.submit(req1, validate=False)
            s2 = sess.submit(req2, validate=False)

            tight_limit = req1.ByteSize() // 2
            sess.state.limits.max_submit_bytes = tight_limit

            with pytest.raises(EngineRequestError) as exc1:
                await asyncio.wait_for(s1.wait_accepted(), timeout=5.0)
            assert exc1.value.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
            with pytest.raises(EngineRequestError) as exc2:
                await asyncio.wait_for(s2.wait_accepted(), timeout=5.0)
            assert exc2.value.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT

            # Nothing was written to the wire, so progress state must remain unreported.
            assert sess.reported_frame_seq == 0
            assert sess._unreported_frame_bytes == 512
            assert not received_standalone_progress

            # Directly trigger the post-shrink single-request guard (after the initial single_sb
            # check passes): keep _local_consumed_frame_seq below progress_interval_frames when
            # bumped across a varint boundary (127 -> 128 adds 1 byte, while 128 - 100 = 28 < 100)
            # so standalone Progress does NOT fire, proving the guard itself leaves progress
            # untouched when rejecting req4.
            req4 = pb.request_pb2.Request(
                handle=1000,
                prompt_tokens=[4] * 16,
                phase=pb.common_pb2.PHASE_AGGREGATED,
                stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
            )
            exact_req4 = pb.session_pb2.SubmitBatch(
                requests=[req4], consumed_frame_seq=127
            ).ByteSize()
            sess.state.limits.max_submit_bytes = exact_req4
            sess._local_consumed_frame_seq = 127
            sess._last_reported_frame_seq = 100
            sess._unreported_frame_bytes = 384
            s4 = RequestStream(sess, 1000, pb.common_pb2.PHASE_AGGREGATED)
            sess._inflight[1000] = s4
            orig_pending = sess._pending_submits

            class _BumpConsumedDeque(collections.deque[tuple[ProtoMessage, RequestStream]]):
                def __init__(self, target_sess: SessionClient, target_seq: int) -> None:
                    super().__init__()
                    self._target_sess = target_sess
                    self._target_seq = target_seq
                    self._bumped = False

                def popleft(self) -> tuple[ProtoMessage, RequestStream]:
                    item = super().popleft()
                    if not self._bumped:
                        self._bumped = True
                        self._target_sess._local_consumed_frame_seq = self._target_seq
                    return item

            bump_queue = _BumpConsumedDeque(sess, 128)
            bump_queue.append((req4, s4))
            sess._pending_submits = bump_queue
            try:
                sess._schedule_flush()
                with pytest.raises(EngineRequestError) as exc4:
                    await asyncio.wait_for(s4.wait_accepted(), timeout=5.0)
                assert exc4.value.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
                # Progress must remain unconsumed because req4 was never written to the wire.
                assert sess.reported_frame_seq == 100
                assert sess._unreported_frame_bytes == 384
                assert not received_standalone_progress
            finally:
                sess._pending_submits = orig_pending

            # When the post-shrink guard rejects a request and unreported frames ALSO exceed
            # progress_interval_frames, a real standalone Progress message must reach the server
            # instead of being silently swallowed before the continue.
            req5 = pb.request_pb2.Request(
                handle=1001,
                prompt_tokens=[5] * 16,
                phase=pb.common_pb2.PHASE_AGGREGATED,
                stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
            )
            exact_req5 = pb.session_pb2.SubmitBatch(
                requests=[req5], consumed_frame_seq=127
            ).ByteSize()
            sess.state.limits.max_submit_bytes = exact_req5
            sess._local_consumed_frame_seq = 127
            sess._last_reported_frame_seq = 100
            sess._unreported_frame_bytes = 256
            s5 = RequestStream(sess, 1001, pb.common_pb2.PHASE_AGGREGATED)
            sess._inflight[1001] = s5
            bump_queue_hi = _BumpConsumedDeque(sess, 1 << 40)
            bump_queue_hi.append((req5, s5))
            sess._pending_submits = bump_queue_hi
            try:
                sess._schedule_flush()
                with pytest.raises(EngineRequestError) as exc5:
                    await asyncio.wait_for(s5.wait_accepted(), timeout=5.0)
                assert exc5.value.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
                await asyncio.wait_for(progress_seen.wait(), timeout=5.0)
                assert received_standalone_progress[-1] == (1 << 40)
                assert sess.reported_frame_seq == (1 << 40)
            finally:
                sess._pending_submits = orig_pending
        finally:
            if sess is not None:
                await sess.close(cancel_inflight=False)
            await channel.close()
            await server.stop(grace=0.5)

    asyncio.run(_run())


def test_session_reconnect_does_not_retry_fatal_or_protocol_errors() -> None:
    """SessionClient.reconnect() must fail immediately on fatal EngineStartupError or EngineProtocolError."""

    async def _run() -> None:
        attempts = 0
        mode = "fatal_precondition"

        class _HandshakeFailSvc(grpc_stubs.SessionServiceServicer):
            async def Stream(
                self,
                request_iterator: grpc.aio.StreamStreamCall[object, object],
                context: grpc.aio.ServicerContext[object, object],
            ) -> None:
                nonlocal attempts
                attempts += 1
                await request_iterator.__anext__()
                if mode == "fatal_precondition":
                    await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "bad major")
                elif mode == "bad_major":
                    await context.write(
                        pb.session_pb2.ServerMessage(
                            accepted=pb.session_pb2.SessionAccepted(
                                version=pb.common_pb2.ProtocolVersion(
                                    major=pb.PROTOCOL_MAJOR + 99, minor=0
                                ),
                                session_id=1,
                            )
                        )
                    )
                elif mode == "protocol_err":
                    await context.write(
                        pb.session_pb2.ServerMessage(
                            submit_ack=pb.common_pb2.SubmitAck(batch_seq=1)
                        )
                    )
                elif mode == "transient":
                    await context.abort(grpc.StatusCode.UNAVAILABLE, "try again")

        server = grpc.aio.server()
        grpc_stubs.add_SessionServiceServicer_to_server(_HandshakeFailSvc(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()

        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        sess = SessionClient(channel, endpoint=f"127.0.0.1:{port}")
        try:
            # 1. FAILED_PRECONDITION -> EngineStartupError(fatal=True), 1 attempt only.
            attempts = 0
            mode = "fatal_precondition"
            with pytest.raises(EngineStartupError) as exc_fp:
                await sess.reconnect(timeout=5.0, max_attempts=3, backoff_s=0.01)
            assert exc_fp.value.fatal is True
            assert attempts == 1

            # 2. Protocol major mismatch -> EngineStartupError(fatal=True), 1 attempt only.
            attempts = 0
            mode = "bad_major"
            with pytest.raises(EngineStartupError) as exc_maj:
                await sess.reconnect(timeout=5.0, max_attempts=3, backoff_s=0.01)
            assert exc_maj.value.fatal is True
            assert attempts == 1

            # 3. Non-accepted first ServerMessage -> EngineProtocolError, 1 attempt only.
            attempts = 0
            mode = "protocol_err"
            with pytest.raises(EngineProtocolError):
                await sess.reconnect(timeout=5.0, max_attempts=3, backoff_s=0.01)
            assert attempts == 1

            # 4. Transient UNAVAILABLE -> EngineStartupError(fatal=False), retried max_attempts times.
            attempts = 0
            mode = "transient"
            with pytest.raises(EngineStartupError) as exc_tr:
                await sess.reconnect(timeout=5.0, max_attempts=3, backoff_s=0.01)
            assert exc_tr.value.fatal is False
            assert attempts == 3
        finally:
            await sess.close(cancel_inflight=False)
            await channel.close()
            await server.stop(grace=0.5)

    asyncio.run(_run())


def test_session_apply_submit_ack_batch_seq_zero_with_multiple_inflight_batches() -> None:
    """SubmitAck(batch_seq=0) preserves one-to-one FIFO alignment without queue drift."""

    async def _run() -> None:
        channel = grpc.aio.insecure_channel("127.0.0.1:1")
        sess = SessionClient(channel, endpoint="127.0.0.1:1")
        try:
            s1 = RequestStream(sess, 1, pb.common_pb2.PHASE_AGGREGATED)
            s2 = RequestStream(sess, 2, pb.common_pb2.PHASE_AGGREGATED)
            s2_live = RequestStream(sess, 20, pb.common_pb2.PHASE_AGGREGATED)
            s3 = RequestStream(sess, 3, pb.common_pb2.PHASE_AGGREGATED)
            sess._inflight[1] = s1
            sess._inflight[2] = s2
            sess._inflight[20] = s2_live
            sess._inflight[3] = s3
            sess._pending_batches.append((1, [1]))
            sess._pending_batches.append((2, [2, 20]))
            sess._pending_batches.append((3, [3]))

            # First batch_seq=0 ack pops head batch 1 (accepting handle 1) and rejects handle 2
            # by handle without pruning batch 2, preserving FIFO alignment for subsequent acks.
            ack1 = pb.common_pb2.SubmitAck(
                batch_seq=0,
                rejected=[
                    pb.common_pb2.RejectedRequest(
                        handle=2,
                        error=pb.common_pb2.ErrorInfo(
                            code=pb.common_pb2.ERROR_CODE_OVERLOADED, message="later rejected"
                        ),
                    )
                ],
            )
            sess._apply_submit_ack(ack1)

            assert s1.accepted is True
            assert s2.done is True
            assert isinstance(s2._terminal_error, EngineRequestError)
            assert s2._terminal_error.code == pb.common_pb2.ERROR_CODE_OVERLOADED
            assert 2 not in sess._inflight
            assert s2_live.accepted is False
            assert s3.accepted is False
            assert list(sess._pending_batches) == [(2, [2, 20]), (3, [3])]

            # Second batch_seq=0 ack pops batch 2 and rejects its live handle 20 (verifying that
            # rejected handles in the matched head batch fail wait_accepted instead of being marked
            # accepted); batch 3 stays pending until the third batch_seq=0 ack arrives.
            ack2 = pb.common_pb2.SubmitAck(
                batch_seq=0,
                rejected=[
                    pb.common_pb2.RejectedRequest(
                        handle=20,
                        error=pb.common_pb2.ErrorInfo(
                            code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                            message="batch 2 live rejected",
                        ),
                    )
                ],
            )
            sess._apply_submit_ack(ack2)
            assert s2_live.accepted is False
            with pytest.raises(EngineRequestError, match="batch 2 live rejected"):
                await asyncio.wait_for(s2_live.wait_accepted(), timeout=1.0)
            assert 20 not in sess._inflight
            assert s3.accepted is False
            assert list(sess._pending_batches) == [(3, [3])]

            # Third batch_seq=0 ack pops batch 3 and accepts handle 3 cleanly with no stale entries.
            sess._apply_submit_ack(pb.common_pb2.SubmitAck(batch_seq=0))
            assert s3.accepted is True
            assert not sess._pending_batches
        finally:
            await channel.close()

    asyncio.run(_run())


def _make_disagg_caps() -> pb.capabilities_pb2.Capabilities:
    caps = _make_caps()
    caps.sched.queue_age = True
    caps.sched.subagent_affinity = True
    caps.sched.conversation_id = True
    caps.disagg.CopyFrom(
        pb.capabilities_pb2.DisaggCapabilities(
            phases=[
                pb.common_pb2.PHASE_AGGREGATED,
                pb.common_pb2.PHASE_CONTEXT_ONLY,
                pb.common_pb2.PHASE_GENERATION_ONLY,
            ],
            schedule_styles=[
                pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
            ],
            transfer_backend="nvlink_fabric",
            instance_id="ctx-0",
            rendezvous=[
                pb.disagg_pb2.RendezvousTicket(
                    ctx_instance_id="ctx-0",
                    transfer_backend="nvlink_fabric",
                    endpoint="tcp://10.0.0.1:29700",
                    attention_dp_rank=0,
                )
            ],
            max_handoff_bytes=4096,
            kv_transfer_timeout_ms=5000,
            supports_release=True,
            max_num_sequences=1,
            max_beam_width=1,
        )
    )
    return caps


def test_disagg_handoff_round_trip_request_mapping_and_validation() -> None:
    """Verify CAP-15 validation, KvHandoff unpack/pack round-trip, and FrameDecoder handoff."""
    kv = pb.disagg_pb2.KvHandoff(
        disagg_request_id=9001,
        ctx_instance_id="ctx-0",
        ctx_engine_request_id=77,
        ctx_dp_rank=2,
        ctx_endpoint="tcp://10.0.0.1:29700",
        transfer_backend="nvlink_fabric",
        opaque_state=b"\xde\xad\xbe\xef",
        first_gen_tokens=[15],
        draft_tokens=[16, 17],
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        engine_state=b"dsv4-state",
    )
    signed = wire_codec.sign_handoff(kv, key=None, key_id="")
    prefill_usage = pb.common_pb2.PrefillUsage(prompt_tokens=12, cached_tokens=4)

    unpacked = signed_handoff_to_disaggregated_params(signed, prefill_usage=prefill_usage)
    assert unpacked.request_type == "context_only"
    assert unpacked.disagg_request_id == 9001
    assert unpacked.ctx_request_id == 77
    assert unpacked.ctx_dp_rank == 2
    assert unpacked.ctx_info_endpoint == "tcp://10.0.0.1:29700"
    assert unpacked.opaque_state == b"\xde\xad\xbe\xef"
    assert unpacked.first_gen_tokens == [15]
    assert unpacked.draft_tokens == [16, 17]
    assert unpacked.ctx_usage == {
        "prompt_tokens": 12,
        "completion_tokens": 0,
        "total_tokens": 12,
        "prompt_tokens_details": {"cached_tokens": 4},
    }
    assert unpacked.engine_state == b"dsv4-state"

    http_dict = signed_handoff_to_http_dict(signed, prefill_usage=prefill_usage)
    assert http_dict["disagg_request_id"] == 9001
    assert http_dict["ctx_request_id"] == 77
    assert http_dict["first_gen_tokens"] == [15]
    assert http_dict["draft_tokens"] == [16, 17]
    assert http_dict["encoded_opaque_state"] is not None

    # Pack back into PHASE_GENERATION_ONLY and verify RequestMapper + CAP-15 validation.
    unpacked.request_type = "generation_only"
    unpacked.orig_elapsed_s = 0.25
    caps = _make_disagg_caps()
    mapper = RequestMapper(
        CapabilityCache(caps), tokenizer=_DummyTokenizer(), server_role="CONTEXT"
    )

    ctx_mapped = mapper.prepare_request(
        handle=100,
        prompt_token_ids=[1, 2, 3],
        sampling_params=SimpleNamespace(max_tokens=8),
        disaggregated_params=ClientDisaggregatedParams(
            request_type="context_only",
            disagg_request_id=9001,
            schedule_style=ClientScheduleStyle.CONTEXT_FIRST,
        ),
        conversation_params=SimpleNamespace(conversation_id="conv-1"),
        scheduling_params=SimpleNamespace(subagent_affinity_id="parent-1"),
        validate=True,
    )
    assert ctx_mapped.request.phase == pb.common_pb2.PHASE_CONTEXT_ONLY
    assert ctx_mapped.request.disagg.request_id == 9001
    assert ctx_mapped.request.disagg.schedule_style == pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
    assert ctx_mapped.request.sched.subagent_affinity_id == "parent-1"

    gen_mapped = mapper.prepare_request(
        handle=101,
        prompt_token_ids=[1, 2, 3],
        sampling_params=SimpleNamespace(max_tokens=8),
        disaggregated_params=unpacked,
        validate=True,
    )
    assert gen_mapped.request.phase == pb.common_pb2.PHASE_GENERATION_ONLY
    assert gen_mapped.request.queue_age_us == 250_000
    assert gen_mapped.request.disagg.request_id == 9001
    assert gen_mapped.request.disagg.prefill_usage.prompt_tokens == 12
    assert gen_mapped.request.disagg.prefill_usage.cached_tokens == 4
    repacked_kv = pb.disagg_pb2.KvHandoff()
    repacked_kv.ParseFromString(gen_mapped.request.disagg.handoff.handoff_bytes)
    assert list(repacked_kv.first_gen_tokens) == [15]
    assert list(repacked_kv.draft_tokens) == [16, 17]
    assert repacked_kv.engine_state == b"dsv4-state"

    # subagent_affinity_id is forbidden outside PHASE_CONTEXT_ONLY.
    with pytest.raises(ValueError, match="PHASE_CONTEXT_ONLY"):
        mapper.prepare_request(
            handle=102,
            prompt_token_ids=[1, 2, 3],
            sampling_params=SimpleNamespace(max_tokens=8),
            conversation_params=SimpleNamespace(conversation_id="conv-1"),
            scheduling_params=SimpleNamespace(subagent_affinity_id="parent-1"),
            validate=True,
        )

    # GENERATION_ONLY without first_gen_tokens fails unless gen-first / remote_tail / benchmark.
    phase_missing, dp_missing = disaggregated_params_to_proto(
        ClientDisaggregatedParams(request_type="generation_only", disagg_request_id=9002),
        transfer_backend="nvlink_fabric",
    )
    assert phase_missing == pb.common_pb2.PHASE_GENERATION_ONLY
    assert dp_missing is not None
    with pytest.raises(ValueError, match="first_gen_tokens"):
        CapabilityCache(caps).validate_request(
            pb.request_pb2.Request(
                handle=103,
                prompt_tokens=[1, 2],
                phase=phase_missing,
                disagg=dp_missing,
                stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
            )
        )

    # FrameDecoder extracts RowExtra.handoff on FINISH_REASON_CONTEXT_DONE.
    frame = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=100,
                seq=0,
                tokens=[],
                finish=pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
                row_flags=(
                    wire_codec.ROW_FLAG_FIRST_ROW
                    | wire_codec.ROW_FLAG_SEQ_FINAL
                    | wire_codec.ROW_FLAG_REQUEST_DONE
                    | wire_codec.ROW_FLAG_HAS_EXTRA
                ),
                extra=pb.output_pb2.RowExtra(
                    handoff=signed,
                    final_info=pb.output_pb2.FinalInfo(prefill_usage=prefill_usage),
                ),
            )
        ],
        frame_seq=1,
    )
    decoded = FrameDecoder().decode(frame)
    assert len(decoded) == 1
    assert decoded[0].finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE
    assert decoded[0].handoff is not None
    assert decoded[0].handoff.handoff_bytes == signed.handoff_bytes


def test_control_client_release_handoffs_and_get_transceiver_state() -> None:
    """Verify ControlClient CTL-08 ReleaseHandoffs and CTL-09 GetTransceiverState."""

    async def _run() -> None:
        recorded: dict[str, object] = {}

        class _DisaggControlSvc(grpc_stubs.ControlServiceServicer):
            async def ReleaseHandoffs(self, request, context):
                recorded["items"] = [
                    (item.ctx_instance_id, int(item.disagg_request_id)) for item in request.items
                ]
                return pb.control_pb2.ReleaseHandoffsResponse(
                    results=[
                        pb.control_pb2.ReleaseHandoffResult(
                            key=item,
                            status=pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED,
                        )
                        for item in request.items
                    ]
                )

            async def GetTransceiverState(self, request, context):
                return pb.control_pb2.GetTransceiverStateResponse(state=b"transceiver-blob")

        server = grpc.aio.server()
        grpc_stubs.add_ControlServiceServicer_to_server(_DisaggControlSvc(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()

        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        try:
            ctrl = ControlClient(channel, timeout=5.0)
            resp = await ctrl.release_handoffs([("ctx-0", 11), ("ctx-0", 22)])
            assert len(resp.results) == 2
            assert all(
                r.status == pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED for r in resp.results
            )
            assert recorded == {"items": [("ctx-0", 11), ("ctx-0", 22)]}
            state = await ctrl.get_transceiver_state()
            assert state == b"transceiver-blob"
        finally:
            await channel.close()
            await server.stop(grace=0.5)

    asyncio.run(_run())


def test_grpc_proxy_context_done_normalizes_finish_reason_at_max_tokens() -> None:
    """CONTEXT_DONE rows reaching max_tokens emit FinishReason.LENGTH instead of NOT_FINISHED."""
    import threading
    from types import SimpleNamespace

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.codec import ZmqFinishReason
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.sampling_params import SamplingParams

    def _run_case(max_tokens: int) -> int:
        p = object.__new__(GenerationExecutorGrpcProxy)
        p.endpoint = "127.0.0.1:50051"
        p._results_lock = threading.Lock()
        p._results = {}
        p._client_to_handle = {}
        p._handle_to_client = {}
        p._client_session_gen = {}
        p._stop_entries_by_client = {}
        p._frag_states = {}
        p._wire_decode_logged_handles = set()
        p._control = None
        p._session = None
        p._session_gen = 1
        p._closing = False
        p._engine_dead = False
        p._engine_lost_notified = False
        p._engine_lost_error = None
        p._llm_args = None
        p._max_queued_responses = 16384
        p._loop = None
        p._thread = threading.current_thread()
        p._cap_notice_gen = 0
        p._server_info_cache = None
        p._capabilities = CapabilityCache()
        p.postproc_config = SimpleNamespace(num_postprocess_workers=0)

        req = GenerationRequest(
            prompt_token_ids=[1, 2],
            sampling_params=SamplingParams(max_tokens=max_tokens, end_id=2, pad_id=0),
            streaming=True,
        )
        req.set_id(1)
        res = GenerationResult(req, background_error_handler=p._handle_background_error, executor=p)
        p._results[1] = res
        p._client_to_handle[1] = 11
        p._handle_to_client[11] = 1
        p._client_session_gen[1] = 1

        kv = pb.disagg_pb2.KvHandoff(
            disagg_request_id=77,
            ctx_instance_id="ctx-0",
            ctx_engine_request_id=11,
            transfer_backend="nvlink_fabric",
            first_gen_tokens=[42],
        )
        signed = wire_codec.sign_handoff(kv, key=None, key_id="")
        row = wire_codec.FrameRow(
            handle=11,
            seq=0,
            tokens=[42],
            finish=pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
            row_flags=(
                wire_codec.ROW_FLAG_FIRST_ROW
                | wire_codec.ROW_FLAG_SEQ_FINAL
                | wire_codec.ROW_FLAG_REQUEST_DONE
                | wire_codec.ROW_FLAG_HAS_EXTRA
            ),
            extra=pb.output_pb2.RowExtra(handoff=signed),
        )
        p._on_frame_rows(1, [row])
        step_rsp = res.queue.get_nowait()
        fr = step_rsp.result.finish_reasons[0]
        return int(getattr(fr, "value", fr))

    assert _run_case(max_tokens=1) == int(ZmqFinishReason.LENGTH)
    assert _run_case(max_tokens=4) == int(ZmqFinishReason.NOT_FINISHED)
