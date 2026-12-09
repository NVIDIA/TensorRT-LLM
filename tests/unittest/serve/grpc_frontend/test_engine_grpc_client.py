# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the core trtllm.engine.v1 gRPC client package."""

from __future__ import annotations

import ast
import asyncio
import json
import struct
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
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
    DecodedRow,
    FrameDecoder,
    finish_reason_to_str,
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

    # Disagg / LoRA / Beam / ThinkingBudget / MM are rejected cleanly on the aggregated client.
    with pytest.raises(ValueError, match="disaggregated_params"):
        mapper.prepare_request(handle=10, prompt_token_ids=[1, 2], disaggregated_params=object())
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

            # R2-SESS-01: same-turn submit() + cancel() short-circuits locally without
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

            # R2-SESS-02: explicit near-UINT64_MAX handle must not prematurely exhaust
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
    """finalize_step_responses matches proxy_decode_raw_frame and handles errors/beam/logprobs."""
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.codec import _decode_frame_rows
    from tensorrt_llm.llmapi.engine_client.zmq_wire import finalize_step_responses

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
    ]
    step_rsps = _decode_frame_rows(rows, 3, unlink_shm=True)
    results_map = {
        11: SimpleNamespace(
            sampling_params=SimpleNamespace(
                use_beam_search=False,
                logprobs_simple_format=True,
                return_perf_metrics=False,
            )
        )
    }
    row_errors: list[tuple[int, Exception]] = []
    finalized = finalize_step_responses(step_rsps, results_map=results_map, row_errors=row_errors)
    assert row_errors == []
    assert len(finalized) == 2
    ok_rsp = finalized[0]
    assert ok_rsp.client_id == 11
    assert ok_rsp.result is not None
    assert ok_rsp.result.is_final is True
    assert ok_rsp.result.output_token_ids == [[5, 6]]
    assert ok_rsp.result.log_probs == [pytest.approx([-0.2, -0.4])]
    err_rsp = finalized[1]
    assert isinstance(err_rsp, ErrorResponse)
    assert err_rsp.client_id == 12
    assert "engine failed" in err_rsp.error_msg
