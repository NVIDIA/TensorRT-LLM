# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the core trtllm.engine.v1 gRPC client package."""

from __future__ import annotations

import ast
import asyncio
import collections
import contextlib
import json
import math
import shutil
import struct
import threading
import time
from collections.abc import AsyncIterator, Awaitable
from http import HTTPStatus
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypeVar

import grpc
import pytest
from google.protobuf.message import Message as ProtoMessage
from grpc_health.v1 import health_pb2, health_pb2_grpc
from test_common.engine_client import make_stub_proxy as _make_stub_proxy

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.conversation_params import ConversationParams
from tensorrt_llm.executor.worker_capabilities import populate_worker_model_metadata
from tensorrt_llm.llmapi.engine_client.grpc import frame_decoder as frame_decoder_mod
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import (
    CapabilityCache,
    LocalTokenizerFingerprint,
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
    EngineValidationError,
    PublicErrorCategory,
    error_code_to_category,
    error_code_to_http_status,
    error_code_to_public_message,
    error_info_to_exception,
    is_client_fault_error_code,
)
from tensorrt_llm.llmapi.engine_client.grpc.frame_decoder import (
    _MAX_CONTINUATION_ENTRIES,
    _MAX_PROMPT_LOGPROBS_TOPK_ENTRIES,
    DecodedRow,
    FrameDecoder,
    decode_prompt_logprobs_proto,
    finish_reason_to_str,
)
from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import (
    RequestMapper,
    apply_prompt_truncation,
    tokenize_stop_sequences,
)
from tensorrt_llm.llmapi.engine_client.grpc.session import RequestStream, SessionClient
from tensorrt_llm.scheduling_params import SchedulingParams

if TYPE_CHECKING:
    from tensorrt_llm.executor import GenerationRequest, GenerationResult
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


def _register(
    proxy: GenerationExecutorGrpcProxy,
    client_id: int,
    handle: int,
    request: GenerationRequest | None = None,
    *,
    streaming: bool = False,
) -> GenerationResult:
    """Register a pending request without a session."""
    from tensorrt_llm.executor import GenerationRequest, GenerationResult
    from tensorrt_llm.sampling_params import SamplingParams

    handler = proxy._handle_background_error if request is None else None
    if request is None:
        request = GenerationRequest(
            prompt_token_ids=[1],
            sampling_params=SamplingParams(max_tokens=10 if streaming else 4, end_id=2, pad_id=0),
            streaming=streaming,
        )
    request.set_id(client_id)
    result = GenerationResult(request, background_error_handler=handler, executor=proxy)
    proxy._results[client_id] = result
    proxy._client_to_handle[client_id] = handle
    proxy._handle_to_client[handle] = client_id
    proxy._client_session_gen[client_id] = proxy._session_gen
    return result


def _check_prompt_perplexity(result: GenerationResult, mean_logprob: float) -> None:
    from tensorrt_llm.metrics import MetricNames, RequestEventTiming

    result.record_stats(
        result.outputs[0],
        {
            RequestEventTiming.ARRIVAL_TIME: 1.0,
            RequestEventTiming.FIRST_TOKEN_TIME: 1.5,
            RequestEventTiming.LAST_TOKEN_TIME: 2.0,
        },
    )
    assert result.metrics_dict[MetricNames.PREFILL_PERPLEXITY] == pytest.approx(
        math.exp(-mean_logprob)
    )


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
        error_code_to_category(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT)
        == PublicErrorCategory.CLIENT_FAULT
    )
    assert (
        error_code_to_category(pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT)
        == PublicErrorCategory.OVERLOAD
    )
    assert (
        error_code_to_category(pb.common_pb2.ERROR_CODE_ENGINE_DEAD)
        == PublicErrorCategory.TRANSPORT
    )
    assert error_code_to_category(pb.common_pb2.ERROR_CODE_INTERNAL) == PublicErrorCategory.INTERNAL
    assert not hasattr(pkg, "redact_addresses")

    # All remote ErrorInfo payloads emit static endpoint-free text and proto-allowlisted fields.
    client_err = error_info_to_exception(
        pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            message="validation failed on 127.0.0.1:9999 via unix:///run/private/engine.sock",
            field="sampling.temperature",
        ),
        target="127.0.0.1:9999",
    )
    assert client_err.http_status == HTTPStatus.BAD_REQUEST
    assert client_err.category == PublicErrorCategory.CLIENT_FAULT
    assert client_err.field == "sampling.temperature"
    assert client_err.accepted is True
    assert client_err.engine_message == error_code_to_public_message(
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    )
    assert "127.0.0.1" not in str(client_err)
    assert "/run/private/engine.sock" not in str(client_err)

    unaccepted_err = error_info_to_exception(
        pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
            message="prompt too long",
        ),
        target="127.0.0.1:9999",
        accepted=False,
    )
    assert unaccepted_err.accepted is False
    assert unaccepted_err.code == int(pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG)

    internal_err = error_info_to_exception(
        pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_INTERNAL,
            message="dial failed at 127.0.0.1:9999",
            field="internal.host",
        ),
        target="127.0.0.1:9999",
    )
    assert internal_err.http_status == HTTPStatus.INTERNAL_SERVER_ERROR
    assert internal_err.category == PublicErrorCategory.INTERNAL
    assert internal_err.field is None
    assert internal_err.engine_message == error_code_to_public_message(
        pb.common_pb2.ERROR_CODE_INTERNAL
    )
    assert "127.0.0.1" not in str(internal_err)


def test_tekken_worker_capabilities(tmp_path: Path, monkeypatch) -> None:
    from test_common.mistral_tekken import bundled_tekken_file, write_hf_tokenizer

    from tensorrt_llm._torch.models.checkpoints.mistral.tokenizer import MistralTokenizer

    root = tmp_path / "nested"
    root.mkdir()
    path = root / "tekken.json"
    shutil.copyfile(bundled_tekken_file(), path)
    (root / "chat_template.jinja").write_text("template")
    (root / "generation_config.json").write_text('{"eos_token_id":7}')
    (tmp_path / "generation_config.json").write_text('{"eos_token_id":9}')
    local = MistralTokenizer.from_pretrained(str(path))
    worker = SimpleNamespace(llm_args=SimpleNamespace(tokenizer=local))
    direct = _make_caps()
    direct.model.Clear()
    populate_worker_model_metadata(worker, None, direct, preserve_existing=True)
    assert direct.model.bos_token_id == 1
    assert not direct.HasField("tokenizer")
    req = RequestMapper(CapabilityCache(direct)).prepare_request(handle=1, prompt_token_ids=[42])
    assert (req.request.stop.end_id, req.request.stop.pad_id) == (2, 11)

    worker._hf_model_dir = tmp_path
    worker.llm_args.tokenizer = SimpleNamespace(
        is_hub_tokenizer=True,
        hub_tokenizer_dir=root,
        transformers_tokenizer=local.transformers_tokenizer,
    )
    caps = _make_caps()
    populate_worker_model_metadata(worker, None, caps)
    assert caps.tokenizer.vocab_size == 131072
    assert list(caps.tokenizer.eos_token_ids) == [2, 7]
    cache = CapabilityCache(caps)
    assert cache.check_tokenizer_fingerprint(local, tmp_path) == []
    with monkeypatch.context() as patch:
        patch.setattr(Path, "is_file", lambda _: pytest.fail("Unexpected file lookup"))
        assert (
            cache.check_tokenizer_fingerprint(
                local, tmp_path, verify_files=False, generation_eos_token_ids=(7,)
            )
            == []
        )

    worker._hf_model_dir = root
    worker.llm_args.tokenizer = None
    native = pb.capabilities_pb2.Capabilities()
    populate_worker_model_metadata(worker, None, native)
    assert native.tokenizer == caps.tokenizer
    assert list(native.model.eos_token_ids) == [7]
    with path.open("a") as file:
        file.write(" ")
    with pytest.raises(EngineStartupError, match="files_sha256"):
        cache.check_tokenizer_fingerprint(local, tmp_path)
    write_hf_tokenizer(root)
    dual = pb.capabilities_pb2.Capabilities()
    populate_worker_model_metadata(worker, None, dual)
    assert dual.tokenizer.vocab_size == 6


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
    proxy = _make_stub_proxy(check_fingerprint=True)
    proxy._verify_tokenizer_files = False
    proxy._tokenizer = tok
    proxy._hf_model_dir = str(tmp_path)
    files_only_proto = compute_local_tokenizer_fingerprint(tok).to_proto()
    files_only_proto.files_sha256 = b"\x00" * 32
    caps_files_only = _make_caps()
    caps_files_only.tokenizer.CopyFrom(files_only_proto)
    proxy._capabilities = CapabilityCache(caps_files_only)
    # The generation config on disk declares an extra EOS, which must not be read.
    from unittest.mock import patch

    with patch.object(Path, "is_file", side_effect=AssertionError("unexpected file probe")):
        asyncio.run(proxy._verify_session_tokenizer())
    caps_files_only.tokenizer.eos_token_ids.append(9)
    with pytest.raises(EngineStartupError, match="eos_token_ids"):
        asyncio.run(proxy._verify_session_tokenizer())

    # Combine the tokenizer's 2 with the cached generation EOS without probing either directory.
    proxy._generation_eos_token_ids = (9,)
    with patch.object(Path, "is_file", side_effect=AssertionError("unexpected file probe")):
        asyncio.run(proxy._verify_session_tokenizer())
    proxy._generation_eos_token_ids = (7,)
    with pytest.raises(EngineStartupError, match="eos_token_ids"):
        asyncio.run(proxy._verify_session_tokenizer())
    proxy._generation_eos_token_ids = ()
    proxy._capabilities = CapabilityCache(caps_bad)
    with pytest.raises(EngineStartupError, match="vocab_size"):
        asyncio.run(proxy._verify_session_tokenizer())
    proxy._tokenizer = SimpleNamespace(vocab_size="invalid")
    with pytest.raises(EngineStartupError, match="cannot fingerprint"):
        asyncio.run(proxy._verify_session_tokenizer())

    vocab_only = SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1})
    assert compute_local_tokenizer_fingerprint(vocab_only).vocab_size == 2
    assert compute_local_tokenizer_fingerprint(SimpleNamespace(n_vocab=3)).vocab_size == 3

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
    assert req.output.HasField("logprob_rank") and not req.output.logprob_rank
    assert not req.output.HasField("prompt_logprob_rank")  # Inherits generation rank.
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


@pytest.mark.parametrize("prompt", [False, True])
def test_request_mapper_logprob_rank_defaults(prompt: bool) -> None:
    """Omitted rank defaults to true, so a mapper must opt out on rankless engines."""
    from tensorrt_llm.sampling_params import SamplingParams

    cache = CapabilityCache(_make_caps())
    params = SamplingParams(prompt_logprobs=2) if prompt else SamplingParams(logprobs=2)
    req = (
        RequestMapper(cache, tokenizer=_DummyTokenizer())
        .prepare_request(handle=1, prompt_token_ids=[1], sampling_params=params)
        .request
    )
    rank = "prompt_logprob_rank" if prompt else "logprob_rank"
    assert req.output.HasField(rank) and not getattr(req.output, rank)
    req.output.ClearField(rank)
    with pytest.raises(EngineValidationError) as exc:
        cache.validate_request(req)
    assert exc.value.field == f"output.{rank}"
    assert exc.value.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED


@pytest.mark.parametrize("end_id", [-1, 128001, 7])
def test_request_mapper_explicit_end_id_replaces_model_eos(end_id: int) -> None:
    """An explicit end id suppresses model EOS defaults while preserving user stops."""
    from tensorrt_llm.sampling_params import SamplingParams

    mapper = RequestMapper(CapabilityCache(_make_caps()), extra_eos_token_ids=[128001, 128009])
    req = mapper.prepare_request(
        handle=1,
        prompt_token_ids=[1],
        sampling_params=SamplingParams(end_id=end_id, stop_token_ids=[9]),
    ).request
    assert req.stop.end_id == end_id
    assert [list(seq.tokens) for seq in req.stop.sequences] == [[9]]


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
    entries_outer = tokenize_stop_sequences(outer_wrapper, stop_strings=["END", "END"])
    assert entries_outer == [("END", (40, 41))]
    assert outer_wrapper.outer_calls == [("END", False)]
    assert inner_tekken.calls == []

    inner_only_wrapper = SimpleNamespace(tokenizer=inner_tekken)
    entries_inner = tokenize_stop_sequences(inner_only_wrapper, stop_strings=["END"])
    assert entries_inner == [("END", (30, 31))]
    assert inner_tekken.calls == [("END", False, False)]


def test_request_mapper_missing_tokenizer_and_unknown_vocab() -> None:
    """A missing tokenizer or vocabulary limit must still produce field-specific errors."""
    caps = _make_caps()
    caps.model.vocab_size = 0
    worker = SimpleNamespace(llm_args=SimpleNamespace(tokenizer=SimpleNamespace(vocab_size=2)))
    populate_worker_model_metadata(worker, None, caps, preserve_existing=True)
    assert caps.model.vocab_size == 0
    mapper = RequestMapper(CapabilityCache(caps))
    mapper.prepare_request(handle=1, prompt_token_ids=[2])
    with pytest.raises(EngineValidationError) as exc:
        mapper.prepare_request(handle=1, prompt_token_ids=[-1])
    assert exc.value.field == "prompt_tokens"
    with pytest.raises(EngineValidationError) as exc:
        mapper.prepare_request(
            handle=1, prompt_token_ids=[1], sampling_params=SimpleNamespace(bad="x")
        )
    assert exc.value.field == "stop.bad_sequences"
    caps.model.vocab_size = 3
    with pytest.raises(EngineValidationError) as exc:
        RequestMapper(CapabilityCache(caps)).prepare_request(handle=1, prompt_token_ids=[3])
    assert exc.value.field == "prompt_tokens"


@pytest.mark.parametrize("supported", [False, True])
def test_request_mapper_conversation_id(supported: bool) -> None:
    """Only the mapper may omit an unsupported conversation hint."""
    caps = _make_caps()
    caps.sched.conversation_id = supported
    cache = CapabilityCache(caps)
    req = (
        RequestMapper(cache)
        .prepare_request(
            handle=1,
            prompt_token_ids=[1],
            conversation_params=ConversationParams(conversation_id="sess-1"),
        )
        .request
    )
    if supported:
        assert req.sched.conversation_id == "sess-1"
    else:
        assert not req.sched.HasField("conversation_id")
        req.sched.conversation_id = "sess-1"
        with pytest.raises(EngineValidationError) as exc:
            cache.validate_request(req)
        assert exc.value.field == "sched.conversation_id"
        assert exc.value.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED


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


@pytest.mark.parametrize(
    "sched, field",
    [
        (SchedulingParams(attention_dp_rank=False), "sched.attention_dp_rank"),
        (SchedulingParams(attention_dp_rank=-1), "sched.attention_dp_rank"),
        (SimpleNamespace(attention_dp_relax=0), "sched.attention_dp_relax"),
        (SimpleNamespace(agent_hierarchy=[("planner",)]), "sched.agent_hierarchy"),
        (SimpleNamespace(agent_hierarchy=[("planner", 1 << 63)]), "sched.agent_hierarchy"),
    ],
)
def test_request_mapper_validates_before_omitting_hints(
    sched: SchedulingParams | SimpleNamespace, field: str
) -> None:
    """Malformed hints fail before the mapper can omit them or invoke protobuf."""
    mapper = RequestMapper(CapabilityCache(_make_sched_caps(parallel=_NO_ADP)))
    with pytest.raises(EngineValidationError) as exc:
        mapper.prepare_request(
            handle=1, prompt_token_ids=[1], scheduling_params=sched, validate=False
        )
    assert exc.value.field == field


def test_request_mapper_dp_targeting_defaults() -> None:
    """Relax defaults are harmless without DP, but an explicit opt-out can require support."""
    caps = _make_sched_caps(parallel=_NO_ADP)
    req = _map_sched(caps, SchedulingParams(attention_dp_rank=0), validate=True)
    assert not req.HasField("sched")

    caps.parallel.attention_dp_enabled = True
    caps.parallel.attention_dp_size = 4
    with pytest.raises(EngineValidationError) as exc:
        _map_sched(caps, SchedulingParams(attention_dp_relax=False), validate=True)
    assert exc.value.field == "sched.attention_dp_relax"


@pytest.mark.parametrize(
    "parallel",
    [
        _NO_ADP,
        pb.capabilities_pb2.ParallelCapabilities(attention_dp_size=4, attention_dp_enabled=True),
    ],
)
def test_request_mapper_dp_targeting_kept_when_it_has_effect(
    parallel: pb.capabilities_pb2.ParallelCapabilities,
) -> None:
    """Engines that accept DP targeting receive rank zero unchanged, whatever their topology."""
    caps = _make_sched_caps(parallel=parallel, dp_targeting=True)
    sched = SchedulingParams(attention_dp_rank=0, attention_dp_relax=False)
    req = _map_sched(caps, sched, validate=True)
    assert req.sched.HasField("attention_dp_rank") and req.sched.attention_dp_rank == 0
    assert req.sched.HasField("attention_dp_relax") and not req.sched.attention_dp_relax


def test_request_mapper_rejects_unsupported_or_out_of_range_dp_rank() -> None:
    """Nonzero ranks require targeting support and must fit the declared DP size."""
    sched_rank1 = SchedulingParams(attention_dp_rank=1, attention_dp_relax=False)

    # A nonzero rank on an engine without attention DP is still sent, and rejected.
    no_adp_caps = _make_sched_caps(parallel=_NO_ADP)
    req = _map_sched(no_adp_caps, sched_rank1, validate=False)
    assert req.sched.attention_dp_rank == 1
    assert req.sched.HasField("attention_dp_relax") and not req.sched.attention_dp_relax
    with pytest.raises(ValueError, match="sched.attention_dp_rank is not supported"):
        _map_sched(no_adp_caps, sched_rank1, validate=True)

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


def test_native_iteration_stats_include_disaggregated_request_and_rank_metrics() -> None:
    """Preserve per-request transfer units and expose rank observations at the top level."""
    from tensorrt_llm.executor.zmq_wire.control_stats import iteration_stats_from_native

    observations = {
        "kvTransferOutcomes": {"success": 1, "error": 2, "timeout": 3},
        "conversationActivity": {"10m": {"unique": 4, "complete": 1}},
    }
    stat = pb.stats_pb2.IterationStats(kv_iter_stats_json=json.dumps(observations).encode())
    transfer = stat.request_stats.add(engine_request_id=1).dis_serving
    transfer.kv_transfer_ms = 1.25
    transfer.kv_size_bytes = 2**35 + 3
    stat.request_stats.add(engine_request_id=2)

    row = iteration_stats_proto_to_native(stat)
    requests = row["requestStats"]
    assert isinstance(requests, list) and len(requests) == 2
    assert requests[0]["disServingStats"] == {"kvCacheTransferMS": 1.25, "kvCacheSize": 2**35 + 3}
    assert "disServingStats" not in requests[1]
    assert "kvCacheIterationStats" not in row
    for key, value in observations.items():
        assert row[key] == value

    # Engines following stats.proto pack untyped top-level metrics and queue-snapshot flags
    # into native_extra_json.
    wire_stat = iteration_stats_from_native(
        {
            "iter": 1,
            **observations,
            "isQueueSnapshot": True,
            "hostStepTimeMS": 0.0,
            "sharedPrefixAttnStats": {"hitCount": 3},
            "unlistedExtra": 9,
        }
    )
    assert wire_stat.HasField("native_extra_json") and not wire_stat.HasField("kv_iter_stats_json")
    wire_row = iteration_stats_proto_to_native(wire_stat)
    for key, value in observations.items():
        assert wire_row[key] == value
    assert wire_row["isQueueSnapshot"] is True
    assert wire_row["sharedPrefixAttnStats"] == {"hitCount": 3}
    assert "unlistedExtra" not in wire_row

    # kv_iter_stats_json takes precedence over native_extra_json on overlapping non-null keys;
    # explicit nulls, malformed payloads, and overly deep JSON objects are ignored cleanly.
    merged_stat = pb.stats_pb2.IterationStats(
        iter=2,
        kv_iter_stats_json=json.dumps(
            {"kvTransferOutcomes": {"success": 9}, "conversationActivity": None}
        ).encode(),
        native_extra_json=json.dumps(observations).encode(),
    )
    merged_row = iteration_stats_proto_to_native(merged_stat)
    assert merged_row["kvTransferOutcomes"] == {"success": 9}
    assert merged_row["conversationActivity"] == observations["conversationActivity"]
    deep_payload = b'{"kvTransferOutcomes":' + b"[" * 40 + b"1" + b"]" * 40 + b"}"
    for bad_extra in (b"7", b"\xff", deep_payload):
        bad_row = iteration_stats_proto_to_native(
            pb.stats_pb2.IterationStats(iter=3, native_extra_json=bad_extra)
        )
        assert bad_row["iter"] == 3
        assert "kvTransferOutcomes" not in bad_row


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
                request_iterator: AsyncIterator[pb.session_pb2.ClientMessage],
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
            assert isinstance(stats_resp, pb.control_pb2.GetIterationStatsResponse)
            assert iteration_stats_proto_to_native(stats_resp.stats[0])["iter"] == 7
            cap_resp = await ctrl.get_kv_capacity()
            assert isinstance(cap_resp, pb.control_pb2.KvCapacityResponse)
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
                request_iterator: AsyncIterator[pb.session_pb2.ClientMessage],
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
                request_iterator: AsyncIterator[pb.session_pb2.ClientMessage],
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
            assert len(drained_stats) == 1
            stat = drained_stats[0]
            assert isinstance(stat, pb.stats_pb2.IterationStats)
            assert int(stat.iter) == 1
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
    assert not isinstance(ok_rsp, ErrorResponse) and not isinstance(ok_proxy, ErrorResponse)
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
    assert not isinstance(beam_rsp, ErrorResponse) and not isinstance(beam_proxy, ErrorResponse)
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
                request_iterator: AsyncIterator[pb.session_pb2.ClientMessage],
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
    """Check metadata, stats, rollback, reassembly, stop sequences and public errors."""
    import concurrent.futures

    from tensorrt_llm.executor import GenerationExecutor, GenerationRequest, RequestError
    from tensorrt_llm.executor.zmq_wire.codec import encode_prompt_logprobs
    from tensorrt_llm.llmapi import RequestOutput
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

    from unittest.mock import Mock

    download = Mock(side_effect=OSError("offline"))
    monkeypatch.setattr("tensorrt_llm.llmapi.utils.download_hf_partial", download)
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

    monkeypatch.chdir(tmp_path)
    GenerationExecutor.create(
        hf_model_dir=tok_dir, llm_args=SimpleNamespace(tokenizer="./custom_tok/", model=tok_dir)
    )
    assert captured_proxy_kwargs["tokenizer_dir"] == tok_dir.resolve()
    GenerationExecutor.create(
        hf_model_dir=tmp_path, llm_args=SimpleNamespace(tokenizer="org/model/", model="org/model")
    )
    assert captured_proxy_kwargs["tokenizer_dir"] == tmp_path
    assert captured_proxy_kwargs["verify_tokenizer_files"] is True
    download.assert_not_called()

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

    # enable_iter_perf_stats on the LLM args opens the session with iteration stats,
    # and TRTLLM_DISAGG_ROLE uses normalize_disagg_role (ctx0/gen0/coordinator).
    for raw_env_role, expected_role in (
        ("ctx0", "context"),
        ("gen0", "generation"),
        ("coordinator", None),
    ):
        captured_proxy_kwargs.clear()
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", raw_env_role)
        GenerationExecutor.create(
            hf_model_dir=tmp_path,
            model_world_size=8,
            tokenizer=None,
            llm_args=SimpleNamespace(tokenizer=None, enable_iter_perf_stats=True),
            tokenizer_dir=tok_dir,
        )
        assert captured_proxy_kwargs["want_iteration_stats"] is True
        assert captured_proxy_kwargs["server_role"] == expected_role
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)

    # A malformed endpoint fails before any tokenizer download is attempted.
    download.assert_called_once()
    assert download.call_args.args == ("org/other-tokenizer",)
    download.reset_mock()
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "bad host:1")
    with pytest.raises(ValueError, match="TLLM_ENGINE_ENDPOINT"):
        GenerationExecutor.create(
            hf_model_dir=tmp_path,
            model_world_size=8,
            tokenizer=None,
            llm_args=SimpleNamespace(tokenizer="org/other-tokenizer", model="org/model"),
        )
    download.assert_not_called()
    monkeypatch.undo()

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
        assert elapsed < 2.5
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

        # get_stats(0) drains buffered session stats without issuing any control RPC.
        monkeypatch.undo()
        rpc_calls: list[str] = []
        buffered_stats: list[pb.stats_pb2.IterationStats] = []

        async def _rec_get_iter_stats(**kwargs: object) -> object:
            del kwargs
            rpc_calls.append("get_iteration_stats")
            return SimpleNamespace(stats=[])

        async def _rec_get_load(**kwargs: object) -> object:
            del kwargs
            rpc_calls.append("get_load")
            return pb.control_pb2.LoadInfo(running_requests=1)

        def _drain_buffered_stats() -> list[pb.stats_pb2.IterationStats]:
            drained = list(buffered_stats)
            buffered_stats.clear()
            return drained

        proxy._control = SimpleNamespace(
            get_iteration_stats=_rec_get_iter_stats,
            get_load=_rec_get_load,
        )
        proxy._session = SimpleNamespace(drain_iteration_stats=_drain_buffered_stats)
        try:
            assert proxy.get_stats(0) == []
            assert rpc_calls == []

            buffered_stats.append(pb.stats_pb2.IterationStats(iter=9))
            drained_zero = proxy.get_stats(0)
            assert len(drained_zero) == 1
            assert drained_zero[0]["iter"] == 9
            assert rpc_calls == []

            # A timed-out get_stats() call whose _fetch_stats still drains the session on the
            # proxy loop must buffer those stats so the next call delivers them without loss.
            gate_entered = threading.Event()
            release_loop = threading.Event()

            def _block_loop_briefly() -> None:
                gate_entered.set()
                release_loop.wait(timeout=3.0)

            buffered_stats.append(pb.stats_pb2.IterationStats(iter=10))
            proxy._loop.call_soon_threadsafe(_block_loop_briefly)
            assert gate_entered.wait(timeout=2.0)
            try:
                assert proxy.get_stats(timeout=0.0) == []
            finally:
                release_loop.set()

            # Wait briefly for the queued _fetch_stats coroutine to drain into _pending_stats_deque.
            recovered: list[dict[str, object]] = []
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not recovered:
                recovered = proxy.get_stats(0)
                if not recovered:
                    time.sleep(0.01)
            assert len(recovered) == 1
            assert recovered[0]["iter"] == 10
            assert proxy.get_stats(0) == []

            # A successful stats read larger than the bounded timeout-salvage deque (1,025 items)
            # must return every sample in full without truncating after advancing the cursor.
            big_batch = [pb.stats_pb2.IterationStats(iter=100 + i) for i in range(1025)]
            buffered_stats.extend(big_batch)
            full_batch = proxy.get_stats(0)
            assert len(full_batch) == 1025
            assert full_batch[0]["iter"] == 100
            assert full_batch[-1]["iter"] == 1124
            assert proxy.get_stats(0) == []

            # Zero-timeout async polls use the same 0.25 s cross-thread grace as get_stats(0)
            # and deliver all pushed stats without dropping rows.
            async def _check_aget_zero_no_drop() -> None:
                seen_iters: list[int] = []
                wait_timeouts: list[float | None] = []
                orig_wait_for = asyncio.wait_for

                _T = TypeVar("_T")

                async def _spy_wait_for(aw: Awaitable[_T], timeout: float | None = None) -> _T:
                    wait_timeouts.append(timeout)
                    return await orig_wait_for(aw, timeout=timeout)

                with monkeypatch.context() as mp:
                    mp.setattr(asyncio, "wait_for", _spy_wait_for)
                    for it in range(2000, 2020):
                        buffered_stats.append(pb.stats_pb2.IterationStats(iter=it))
                        entries = [e async for e in proxy.aget_stats(timeout=0)]
                        seen_iters.extend(int(e["iter"]) for e in entries)
                assert len(wait_timeouts) == 20
                assert all(t == pytest.approx(0.25) for t in wait_timeouts)
                deadline_a = time.monotonic() + 2.0
                while len(seen_iters) < 20 and time.monotonic() < deadline_a:
                    more = proxy.get_stats(0)
                    seen_iters.extend(int(e["iter"]) for e in more)
                    if len(seen_iters) < 20:
                        await asyncio.sleep(0.01)
                assert seen_iters == list(range(2000, 2020))

            asyncio.run(_check_aget_zero_no_drop())
            assert rpc_calls == []

            # A caller can abandon a completed handoff after a reconnect cleared the buffer.
            buffered_stats.append(pb.stats_pb2.IterationStats(iter=2020))
            assert proxy._loop is not None
            submitted = proxy._submit_fetch_stats(proxy._loop, rpc_timeout=0.0)
            assert submitted is not None
            stats_future, abandon = submitted
            assert [e["iter"] for e in stats_future.result(timeout=2.0)] == [2020]
            proxy._session_gen += 1
            proxy._pending_stats_deque.clear()
            abandon()
            assert not proxy._pending_stats_deque

            # GetIterationStats timeout salvage + busy-loop margin + rank=0 & multi-rank skew:
            # 1) When the proxy loop is briefly busy (0.3 s > 0.1 s RPC timeout), get_stats waits
            #    past the RPC deadline and returns the records in one RPC without dropping them.
            # 2) When a >1,024-record GetIterationStats reply finishes after caller timeout, the
            #    entire batch is buffered into _pending_stats_deque without eviction and delivered
            #    on the next poll, including explicit rank=0 on a single-rank engine.
            # 3) Multi-rank DP skew (>1,024 iters ahead on one rank) also advances without livelock.
            proxy._session = None
            proxy._last_iter_seen_by_rank.clear()
            proxy._capabilities.update(_make_sched_caps(parallel=_NO_ADP))
            rpc_stats_rank0 = [
                pb.stats_pb2.IterationStats(iter=3000 + i, rank=0) for i in range(1030)
            ]
            rank0_cursors: list[int | None] = []

            async def _rank0_get_iter_stats(
                *,
                since_iter: int | None = None,
                timeout: float | None = None,
            ) -> object:
                del timeout
                rank0_cursors.append(since_iter)
                remaining = [
                    s for s in rpc_stats_rank0 if since_iter is None or int(s.iter) > since_iter
                ]
                return SimpleNamespace(stats=remaining)

            proxy._control = SimpleNamespace(
                get_iteration_stats=_rank0_get_iter_stats,
                get_load=_rec_get_load,
            )
            busy_entered = threading.Event()

            def _hold_loop_300ms() -> None:
                busy_entered.set()
                time.sleep(0.3)

            proxy._loop.call_soon_threadsafe(_hold_loop_300ms)
            assert busy_entered.wait(timeout=2.0)
            busy_batch = proxy.get_stats(timeout=0.1)
            assert rank0_cursors == [None]
            assert [int(e["iter"]) for e in busy_batch] == list(range(3000, 4030))
            assert proxy.get_stats(timeout=1.0) == []
            assert rank0_cursors == [None, 4029]

            # Subsequent poll with new rank=0 records past 1,024 must not stall either, and if
            # the caller gives up past the wait margin, the late batch is salvaged whole.
            rpc_stats_rank0.extend(
                pb.stats_pb2.IterationStats(iter=4030 + i, rank=0) for i in range(1030)
            )
            orig_ctrl_timeout = proxy._control_timeout
            proxy._control_timeout = 0.05
            gate_rpc = threading.Event()
            release_rpc = threading.Event()

            def _block_for_rpc() -> None:
                gate_rpc.set()
                release_rpc.wait(timeout=2.0)

            try:
                proxy._loop.call_soon_threadsafe(_block_for_rpc)
                assert gate_rpc.wait(timeout=2.0)
                try:
                    assert proxy.get_stats(timeout=0.01) == []
                finally:
                    release_rpc.set()
            finally:
                proxy._control_timeout = orig_ctrl_timeout

            all_rpc_iters: list[int] = []
            deadline_rpc = time.monotonic() + 2.0
            while len(all_rpc_iters) < 1030 and time.monotonic() < deadline_rpc:
                batch = proxy.get_stats(timeout=1.0)
                all_rpc_iters.extend(int(e["iter"]) for e in batch)
                if len(all_rpc_iters) < 1030:
                    time.sleep(0.01)
            assert all_rpc_iters == list(range(4030, 5060))

            # Multi-rank DP skew: rank 0 lags at iter 100 while rank 1 advances >1,024 iters.
            proxy._last_iter_seen_by_rank.clear()
            proxy._capabilities.update(
                _make_sched_caps(
                    parallel=pb.capabilities_pb2.ParallelCapabilities(
                        attention_dp_enabled=True, attention_dp_size=3
                    )
                )
            )
            skew_cursors: list[int | None] = []
            skew_stats = [pb.stats_pb2.IterationStats(iter=100, rank=0)] + [
                pb.stats_pb2.IterationStats(iter=100 + i, rank=1) for i in range(1, 1150)
            ]

            async def _skew_get_iter_stats(
                *,
                since_iter: int | None = None,
                timeout: float | None = None,
            ) -> object:
                del timeout
                skew_cursors.append(since_iter)
                return SimpleNamespace(
                    stats=[s for s in skew_stats if since_iter is None or int(s.iter) > since_iter]
                )

            proxy._control = SimpleNamespace(
                get_iteration_stats=_skew_get_iter_stats,
                get_load=_rec_get_load,
            )
            first_skew = proxy.get_stats(timeout=1.0)
            assert len(first_skew) == 1150
            skew_stats.append(pb.stats_pb2.IterationStats(iter=12, rank=2))
            assert [e["iter"] for e in proxy.get_stats(timeout=1.0)] == [12]
            skew_stats.append(pb.stats_pb2.IterationStats(iter=1250, rank=1))
            next_skew = proxy.get_stats(timeout=1.0)
            assert [int(e["iter"]) for e in next_skew] == [1250]
            assert skew_cursors == [None, None, 12]

            # Aggregated (rank-unset) stats from an attention-DP engine advance as a single stream.
            proxy._last_iter_seen_by_rank.clear()
            proxy._capabilities.update(
                _make_sched_caps(
                    parallel=pb.capabilities_pb2.ParallelCapabilities(
                        attention_dp_enabled=True, attention_dp_size=4
                    )
                )
            )
            agg_cursors: list[int | None] = []
            agg_stats = [pb.stats_pb2.IterationStats(iter=50)]

            async def _agg_get_iter_stats(
                *,
                since_iter: int | None = None,
                timeout: float | None = None,
            ) -> object:
                del timeout
                agg_cursors.append(since_iter)
                return SimpleNamespace(
                    stats=[s for s in agg_stats if since_iter is None or int(s.iter) > since_iter]
                )

            proxy._control = SimpleNamespace(
                get_iteration_stats=_agg_get_iter_stats,
                get_load=_rec_get_load,
            )
            assert [e["iter"] for e in proxy.get_stats(timeout=1.0)] == [50]
            agg_stats.append(pb.stats_pb2.IterationStats(iter=51))
            assert [e["iter"] for e in proxy.get_stats(timeout=1.0)] == [51]
            assert agg_cursors == [None, 50]
        finally:
            proxy._session = None
            proxy._control = None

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
    res_frag = _register(proxy_frag, 1, 101, req_frag)

    # Each entry predicts the next token, including the first generated token.
    frag1 = encode_prompt_logprobs([-0.1, -0.2], [20, 30], start=0, has_more=True)
    frag2 = encode_prompt_logprobs([-0.3, -0.4], [40, 5], start=2, has_more=False)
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
    _check_prompt_perplexity(out_frag, -0.25)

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
    sp_a = SamplingParams(max_tokens=8)._setup(_DummyTokenizer(), None, None)
    eos_mapper = RequestMapper(CapabilityCache(_make_caps()), extra_eos_token_ids=[2, 99])
    mapped_a = eos_mapper.prepare_request(handle=201, prompt_token_ids=[1], sampling_params=sp_a)
    assert [list(seq.tokens) for seq in mapped_a.request.stop.sequences] == [[99]]
    req_a = GenerationRequest(prompt_token_ids=[1], sampling_params=sp_a)
    res_a = _register(proxy_stop, 1, 201, req_a)
    proxy_stop._stop_entries_by_client[1] = (mapped_a.stop_sequence_entries, set())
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
    res_b = _register(proxy_stop, 2, 202, req_b)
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
    res_c = _register(proxy_stop, 3, 203, req_c)
    out_c_wrap = RequestOutput._from_generation_result(res_c, "hi", tok)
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

    # Internal ERROR rows emit stable, endpoint-free messages without leaking engine addresses.
    proxy_internal = _make_stub_proxy()
    res_internal = _register(proxy_internal, 1, 301)
    proxy_internal._on_frame_rows(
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
        res_internal.result(timeout=5.0)
    err_text = str(exc_info.value)
    assert "10.23.45.67" not in err_text
    assert "192.168.1.9" not in err_text
    assert error_code_to_public_message(pb.common_pb2.ERROR_CODE_INTERNAL) in err_text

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
    res_shm_plp = _register(proxy_inline, 1, 401)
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
        res_t = _register(proxy_inline, cid_case, handle_case)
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


@pytest.mark.parametrize("first_lp", [-0.5, -1600.0])
def test_prompt_perplexity_with_hidden_first_token(first_lp: float) -> None:
    """Score the trimmed stop token and isolate unrepresentable perplexity."""
    from datetime import timedelta

    from tensorrt_llm.executor import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.codec import encode_prompt_logprobs
    from tensorrt_llm.metrics import MetricNames
    from tensorrt_llm.sampling_params import SamplingParams

    proxy = _make_stub_proxy()
    req = GenerationRequest(
        prompt_token_ids=[10, 20],
        sampling_params=SamplingParams(
            max_tokens=4,
            end_id=2,
            pad_id=0,
            stop_token_ids=[7],
            prompt_logprobs=0,
            prompt_logprobs_simple_format=False,
        ),
        arrival_time=timedelta(seconds=1),
    )
    pending = _register(proxy, 1, 11, req)
    proxy._stop_entries_by_client[1] = ([(7, (7,))], {7})
    plp = encode_prompt_logprobs([first_lp, -0.25], [20, 7], start=0, has_more=False)
    row = wire_codec.FrameRow(
        handle=11,
        seq=0,
        tokens=[7],
        finish=pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
        stop_index=0,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW
        | wire_codec.ROW_FLAG_SEQ_FINAL
        | wire_codec.ROW_FLAG_REQUEST_DONE
        | wire_codec.ROW_FLAG_HAS_EXTRA,
        extra=pb.output_pb2.RowExtra(
            prompt_info=pb.output_pb2.PromptInfo(prompt_len=2, prompt_logprobs=plp)
        ),
    )
    proxy._on_frame_rows(1, [row])
    result = pending.result(timeout=5.0)
    assert result.outputs[0].token_ids == []
    assert result.outputs[0].stop_reason == 7
    assert result.metrics_dict[MetricNames.PROMPT_TOKENS] == 2
    if first_lp == -0.5:
        assert result.metrics_dict[MetricNames.PREFILL_PERPLEXITY] == pytest.approx(math.exp(0.375))
    else:
        assert MetricNames.PREFILL_PERPLEXITY not in result.metrics_dict


def test_grpc_proxy_inline_refs_cancel_reason_and_prompt_logprobs_span() -> None:
    import enum

    from tensorrt_llm.executor.zmq_wire.codec import ZmqFinishReason
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import (
        _check_prompt_logprobs_span,
        _is_cancelled_reason,
    )

    proxy = _make_stub_proxy()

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

    from tensorrt_llm.executor import GenerationExecutor, GenerationRequest
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.utils import RequestError
    from tensorrt_llm.executor.zmq_wire.codec import encode_prompt_logprobs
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
        request_id="default-perf",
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
            request_id="explicit-perf",
            prompt_token_ids=[1, 2, 3],
            sampling_params=sp_explicit_perf,
            validate=True,
        )

    # PromptLogprobs start > 0 pads leading None entries AND logprobs=0 with
    # logprobs_simple_format=False preserves dict[int, Logprob] even when rank=False.
    proxy_logprobs = _make_stub_proxy(endpoint="127.0.0.1:50051")
    req_logprobs = GenerationRequest(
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
    res_logprobs = _register(proxy_logprobs, 1, 11, req_logprobs)
    partial_plp = encode_prompt_logprobs([-0.5, -0.25], [40, 7], start=2, has_more=False)
    proxy_logprobs._on_frame_rows(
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
    logprobs_result = res_logprobs.result(timeout=5.0)
    output = logprobs_result.outputs[0]
    assert output.prompt_logprobs is not None
    assert len(output.prompt_logprobs) == 4
    assert output.prompt_logprobs[:2] == [None, None]
    assert isinstance(output.prompt_logprobs[2], dict)
    assert isinstance(output.prompt_logprobs[2][40], Logprob)
    assert output.prompt_logprobs[2][40].logprob == pytest.approx(-0.5)
    assert isinstance(output.prompt_logprobs[3], dict)
    assert output.prompt_logprobs[3][7].logprob == pytest.approx(-0.25)
    assert output.logprobs is not None
    assert isinstance(output.logprobs[0], dict)
    assert isinstance(output.logprobs[0][7], Logprob)
    assert output.logprobs[0][7].logprob == pytest.approx(-0.75)
    _check_prompt_perplexity(logprobs_result, -0.375)

    # Unexpected frame_sink exception triggers on_sink_error so GenerationResult never hangs.
    proxy_sink = _make_stub_proxy(endpoint="127.0.0.1:50051")
    res_sink = _register(proxy_sink, 1, 21)

    async def _run_sink_error_direct() -> None:
        ch = grpc.aio.insecure_channel("127.0.0.1:50051")
        try:

            def _boom(_frame_seq: int, _rows: list[wire_codec.FrameRow]) -> None:
                raise RuntimeError("sink boom")

            sc = SessionClient(
                ch,
                frame_sink=_boom,
                on_sink_error=proxy_sink._on_session_sink_error,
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
    with pytest.raises(RequestError, match="Failed to decode engine response"):
        res_sink.result(timeout=5.0)

    # Phased sink error releases accepted context handoff and preserves phase-aware RetryScope.
    sink_released: list[tuple[str, int]] = []
    proxy_sink_ctx = _make_stub_proxy(endpoint="127.0.0.1:50051")
    proxy_sink_ctx._on_release_handoff = lambda inst, rid: sink_released.append((inst, rid))
    res_sink_ctx = _register(proxy_sink_ctx, 2, 22)

    async def _run_phased_sink_error() -> None:
        ch = grpc.aio.insecure_channel("127.0.0.1:50051")
        try:
            sc = SessionClient(
                ch,
                frame_sink=lambda _f, _r: (_ for _ in ()).throw(RuntimeError("ctx sink boom")),
                on_sink_error=proxy_sink_ctx._on_session_sink_error,
            )
            stream = RequestStream(sc, 22, pb.common_pb2.PHASE_CONTEXT_ONLY)
            stream.sent = True
            stream.accepted = True
            proxy_sink_ctx._handoff_tracker().register(
                2, pb.common_pb2.PHASE_CONTEXT_ONLY, ("ctx-sink", 9902), can_release_gen_key=False
            )
            proxy_sink_ctx._handoff_tracker().attach_stream(2, stream)
            sc._inflight[22] = stream
            sc._invoke_frame_sink(
                1,
                [
                    wire_codec.FrameRow(
                        handle=22,
                        seq=0,
                        tokens=[],
                        finish=pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_REQUEST_DONE,
                    )
                ],
            )
        finally:
            await ch.close()

    asyncio.run(_run_phased_sink_error())
    assert sink_released == [("ctx-sink", 9902)]
    with pytest.raises(EngineRequestError) as exc_sink_ctx:
        res_sink_ctx.result(timeout=5.0)
    assert exc_sink_ctx.value.retry_scope == pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID

    # Generation guard blocks stale cancel / abort from pre-reconnect session handle.
    reconnected = _make_stub_proxy(endpoint="127.0.0.1:50051")
    cancelled: list[tuple[int, int]] = []
    aborted: list[tuple[int, int]] = []

    class _ReconnectedSession:
        def cancel(self, handle: int, *, reason: int = 0) -> None:
            cancelled.append((handle, reason))

        def abort_inflight_handle(
            self, handle: int, *, reason: int = 0, send_cancel: bool = True
        ) -> None:
            del send_cancel
            aborted.append((handle, reason))

    reconnected._session = _ReconnectedSession()
    reconnected._session_gen = 2
    reconnected._cancel_on_loop(1, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED, 1)
    reconnected._abort_handle_on_loop(1, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED, 1)
    assert cancelled == []
    assert aborted == []
    reconnected._cancel_on_loop(1, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED, 2)
    assert cancelled == [(1, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)]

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
    proxy_invalid_seq = _make_stub_proxy(endpoint="127.0.0.1:50051")
    res_invalid_seq = _register(proxy_invalid_seq, 1, 91)
    proxy_invalid_seq._on_frame_rows(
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
    with pytest.raises(RequestError, match="Failed to decode engine response"):
        res_invalid_seq.result(timeout=5.0)


def test_grpc_proxy_structured_errors_engine_fatal_and_prompt_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine errors stay structured, engine_fatal fails the engine, prompts are truncated.

    Truncation by truncate_prompt_tokens happens before the GenerationResult is built.
    """
    from collections.abc import Coroutine

    from tensorrt_llm.executor import GenerationRequest
    from tensorrt_llm.executor.utils import EngineDeadError, RequestError
    from tensorrt_llm.sampling_params import SamplingParams

    def _error_row(
        handle: int,
        *,
        engine_fatal: bool,
        code: int = pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        message: str = "top_k must be >= 0",
        field: str = "sampling.top_k",
    ) -> wire_codec.FrameRow:
        return wire_codec.FrameRow(
            handle=handle,
            seq=0,
            tokens=[],
            finish=pb.common_pb2.FINISH_REASON_ERROR,
            row_flags=wire_codec.ROW_FLAG_REQUEST_DONE | wire_codec.ROW_FLAG_HAS_EXTRA,
            extra=pb.output_pb2.RowExtra(
                error=pb.common_pb2.ErrorInfo(
                    code=code,
                    retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                    field=field,
                    message=message,
                    engine_fatal=engine_fatal,
                )
            ),
        )

    # A non-fatal client-fault ERROR row reaches the caller as EngineRequestError with its
    # proto-allowlisted field and static public message (never echoing embedded endpoints).
    proxy = _make_stub_proxy(endpoint="dns:///sampling")
    res_row = _register(proxy, 1, 101)
    proxy._on_frame_rows(
        1,
        [
            _error_row(
                101,
                engine_fatal=False,
                message="bad value from 10.23.45.67:50051 via unix:///run/private/engine.sock",
            )
        ],
    )
    with pytest.raises(EngineRequestError) as row_exc:
        res_row.result(timeout=5.0)
    assert row_exc.value.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert row_exc.value.field == "sampling.top_k"
    assert row_exc.value.status_code == HTTPStatus.BAD_REQUEST
    assert row_exc.value.engine_message == error_code_to_public_message(
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    )
    assert isinstance(row_exc.value, RequestError)
    assert "10.23.45.67" not in str(row_exc.value)
    assert "/run/private/engine.sock" not in str(row_exc.value)
    assert isinstance(res_row.error, str) and "sampling.top_k" in res_row.error
    assert proxy._fatal_error is None and not proxy._engine_dead

    # A non-client (5xx/503) ERROR row replaces any raw endpoint text with a static public message.
    res_overload = _register(proxy, 2, 102)
    proxy._on_frame_rows(
        2,
        [
            _error_row(
                102,
                engine_fatal=False,
                code=pb.common_pb2.ERROR_CODE_OVERLOADED,
                message="queue full on 10.23.45.67:50051",
                field="output.tensors",
            )
        ],
    )
    with pytest.raises(EngineRequestError) as overload_exc:
        res_overload.result(timeout=5.0)
    assert overload_exc.value.code == pb.common_pb2.ERROR_CODE_OVERLOADED
    assert overload_exc.value.field == "output.tensors"
    assert "10.23.45.67" not in str(overload_exc.value)
    assert isinstance(res_overload.error, str) and "10.23.45.67" not in res_overload.error

    # An engine_fatal ERROR row fails the request with its typed error (withholding raw detail
    # and suppressing field), then fails every other pending request and blocks new submissions.
    proxy_fatal = _make_stub_proxy()
    res_fatal = _register(proxy_fatal, 1, 201)
    res_other = _register(proxy_fatal, 2, 202)
    proxy_fatal._on_frame_rows(
        1,
        [
            _error_row(
                201,
                engine_fatal=True,
                field="route.internal.corp.example",
                message="fatal internal failure on 10.23.45.67:50051",
            )
        ],
    )
    with pytest.raises(EngineRequestError) as fatal_exc:
        res_fatal.result(timeout=5.0)
    assert fatal_exc.value.engine_fatal
    assert fatal_exc.value.field is None
    assert "10.23.45.67" not in str(fatal_exc.value)
    assert "internal.corp.example" not in str(fatal_exc.value)
    assert proxy_fatal._engine_dead and proxy_fatal._fatal_error is not None
    assert not proxy_fatal._healthy
    with pytest.raises(EngineDeadError):
        res_other.result(timeout=5.0)
    # An engine_fatal row whose own request is no longer pending still fails the engine.
    proxy_gone = _make_stub_proxy()
    res_gone_other = _register(proxy_gone, 2, 402)
    proxy_gone._on_frame_rows(1, [_error_row(401, engine_fatal=True)])
    assert proxy_gone._engine_dead
    with pytest.raises(EngineDeadError):
        res_gone_other.result(timeout=5.0)
    # ERROR_CODE_UNSPECIFIED is normalized to ERROR_CODE_INTERNAL like SubmitAck errors.
    proxy_unspec = _make_stub_proxy()
    res_unspec = _register(proxy_unspec, 1, 501)
    unspec_row = _error_row(501, engine_fatal=False)
    assert isinstance(unspec_row.extra, pb.output_pb2.RowExtra)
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
        proxy_ack = _make_stub_proxy()
        res_ack = _register(proxy_ack, 1, 301)
        res_ack_other = _register(proxy_ack, 2, 302)
        rejected = error_info_to_exception(
            pb.common_pb2.ErrorInfo(
                code=pb.common_pb2.ERROR_CODE_OVERLOADED,
                message="queue full at 10.23.45.67:50051",
                retry_scope=pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
                field="output.tensors",
                engine_fatal=fatal,
            ),
            target=proxy_ack.endpoint,
            accepted=False,
        )
        asyncio.run(proxy_ack._watch_stream_accepted(1, _RejectedStream(rejected)))
        with pytest.raises(EngineRequestError) as ack_exc:
            res_ack.result(timeout=5.0)
        assert ack_exc.value.code == pb.common_pb2.ERROR_CODE_OVERLOADED
        assert ack_exc.value.retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
        assert ack_exc.value.field == (None if fatal else "output.tensors")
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
    proxy_ack_gone = _make_stub_proxy()
    asyncio.run(
        proxy_ack_gone._watch_stream_accepted(
            7,
            _RejectedStream(
                EngineRequestError(pb.common_pb2.ERROR_CODE_INTERNAL, "boom", engine_fatal=True)
            ),
        )
    )
    assert proxy_ack_gone._engine_dead

    failed = _make_stub_proxy()
    first = _register(failed, 1, 701)
    second = _register(failed, 2, 702)
    cause = RuntimeError("engine lost")
    failed._fail_all_pending_results(EngineDeadError(cause))
    err1, err2 = first.queue.get(timeout=1), second.queue.get(timeout=1)
    assert isinstance(err1, EngineDeadError) and isinstance(err2, EngineDeadError)
    assert err1 is not err2 and err1.root_cause is err2.root_cause is cause

    # Untyped str passed to _fail_all_pending_results is converted to a static INTERNAL error,
    # and _typed_row_errors maps post-processing decode failures vs untyped strings distinctly.
    proxy_str = _make_stub_proxy()
    res_str = _register(proxy_str, 1, 601)
    proxy_str._fail_all_pending_results("raw disconnect on 10.23.45.67:50051")
    with pytest.raises(EngineRequestError) as str_exc:
        res_str.result(timeout=5.0)
    assert str_exc.value.code == pb.common_pb2.ERROR_CODE_INTERNAL
    assert "10.23.45.67" not in str(str_exc.value)

    from tensorrt_llm.executor.utils import ErrorResponse as _ErrorResponse
    from tensorrt_llm.executor.zmq_wire.codec import ZmqStepResponse
    from tensorrt_llm.llmapi.engine_client._error_policy import (
        PUBLIC_DECODE_ERROR_MESSAGE as _PUB_DECODE,
    )
    from tensorrt_llm.llmapi.engine_client._error_policy import (
        PUBLIC_INTERNAL_ERROR_MESSAGE as _PUB_INTERNAL,
    )

    typed_dec = proxy_str._typed_row_errors(
        [_ErrorResponse(11, "Failed to decode response payload", 11)],
        [],
        decode_error_client_ids={11},
    )
    assert isinstance(typed_dec[0], _ErrorResponse)
    assert isinstance(typed_dec[0].error_msg, EngineRequestError)
    assert typed_dec[0].error_msg.engine_message == _PUB_DECODE
    assert typed_dec[0].error_msg.retry_scope == pb.common_pb2.RETRY_SCOPE_NONE

    typed_dec_ctx = proxy_str._typed_row_errors(
        [_ErrorResponse(13, "Failed to decode response payload", 13)],
        [],
        decode_error_client_ids={13},
        client_phases={13: int(pb.common_pb2.PHASE_CONTEXT_ONLY)},
    )
    assert isinstance(typed_dec_ctx[0], _ErrorResponse)
    assert isinstance(typed_dec_ctx[0].error_msg, EngineRequestError)
    assert typed_dec_ctx[0].error_msg.retry_scope == pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID

    typed_gen_row = proxy_str._typed_row_errors(
        [_ErrorResponse(14, "kv transfer failed", 14)],
        [
            ZmqStepResponse(
                client_id=14,
                request_id=14,
                result=None,
                error_msg="kv transfer failed",
                error_info={
                    "code": int(pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED),
                    "retry_scope": int(pb.common_pb2.RETRY_SCOPE_NONE),
                    "message": "kv transfer failed",
                },
                frame_seq=1,
            )
        ],
        client_phases={14: int(pb.common_pb2.PHASE_GENERATION_ONLY)},
    )
    assert isinstance(typed_gen_row[0], _ErrorResponse)
    assert isinstance(typed_gen_row[0].error_msg, EngineRequestError)
    assert typed_gen_row[0].error_msg.retry_scope == pb.common_pb2.RETRY_SCOPE_FROM_PREFILL

    typed_untyped = proxy_str._typed_row_errors(
        [_ErrorResponse(12, "leak 10.23.45.67:50051", 12)],
        [],
    )
    assert isinstance(typed_untyped[0], _ErrorResponse)
    assert isinstance(typed_untyped[0].error_msg, EngineRequestError)
    assert typed_untyped[0].error_msg.engine_message == _PUB_INTERNAL
    assert "10.23.45.67" not in str(typed_untyped[0].error_msg)

    # _on_session_disconnect classifies slow-consumer UNAVAILABLE as SLOW_CONSUMER (503) with
    # PHASE_AGGREGATED retry scope and delivers distinct EngineRequestError instances per pending
    # request (avoiding shared-traceback O(N^2) growth when re-raised across concurrent callers).
    # Unread rows already queued before the disconnect are preserved ahead of the terminal error.
    proxy_sc = _make_stub_proxy()
    res_sc_1 = _register(proxy_sc, 1, 701)
    res_sc_2 = _register(proxy_sc, 2, 702)
    res_sc_3 = _register(proxy_sc, 3, 703)
    backlog = object()
    res_sc_1.queue.put(backlog)
    proxy_sc._on_session_disconnect(
        grpc.aio.AioRpcError(
            grpc.StatusCode.UNAVAILABLE,
            grpc.aio.Metadata(),
            grpc.aio.Metadata(),
            details="session closed: slow consumer on 10.23.45.67:50051",
        )
    )
    assert res_sc_1.queue.get_nowait() is backlog
    sc_errs: list[EngineRequestError] = []
    for pending_res in (res_sc_1, res_sc_2, res_sc_3):
        with pytest.raises(EngineRequestError) as sc_exc:
            pending_res.result(timeout=5.0)
        assert sc_exc.value.code == pb.common_pb2.ERROR_CODE_SLOW_CONSUMER
        assert sc_exc.value.http_status == HTTPStatus.SERVICE_UNAVAILABLE
        assert sc_exc.value.retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
        assert "10.23.45.67" not in str(sc_exc.value)
        sc_errs.append(sc_exc.value)
    assert len({id(e) for e in sc_errs}) == 3

    proxy_dead = _make_stub_proxy()
    proxy_dead._engine_dead = True
    res_dead = _register(proxy_dead, 1, 704)
    dead_backlog = object()
    res_dead.queue.put(dead_backlog)
    proxy_dead._on_session_disconnect(None)
    assert res_dead.queue.get_nowait() is dead_backlog
    with pytest.raises(EngineDeadError):
        res_dead.result(timeout=5.0)

    # truncate_prompt_tokens on a token-id prompt is reflected in the GenerationResult.
    proxy_trunc = _make_stub_proxy()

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


def test_a_remote_invalid_argument_logs_as_a_rejection(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Both request-error loggers treat a remote non-fatal INVALID_ARGUMENT as a rejection.

    The decoder logs the engine's withheld raw text once; the server logs the
    request's outcome once.
    """
    import logging

    import tensorrt_llm.serve.openai_server as openai_server
    from tensorrt_llm.executor.utils import is_request_rejection
    from tensorrt_llm.llmapi.utils import print_traceback_on_error

    logged = []
    for level in ("error", "warning"):
        monkeypatch.setattr(openai_server.logger, level, lambda msg, lv=level: logged.append(lv))
    invalid, internal = pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT, pb.common_pb2.ERROR_CODE_INTERNAL
    for code, fatal, rejected in (
        (invalid, False, True),
        (invalid, True, False),
        (internal, False, False),
    ):
        logged.clear()
        caplog.clear()
        with caplog.at_level(
            logging.WARNING, logger="tensorrt_llm.llmapi.engine_client.grpc.errors"
        ):
            error = error_info_to_exception(
                pb.common_pb2.ErrorInfo(code=code, message="raw detail", engine_fatal=fatal)
            )
        assert [(r.name, r.levelname, "raw detail" in r.getMessage()) for r in caplog.records] == [
            (
                "tensorrt_llm.llmapi.engine_client.grpc.errors",
                "WARNING" if rejected else "ERROR",
                True,
            )
        ]

        @print_traceback_on_error
        def fail() -> None:
            raise error

        try:
            fail()
        except EngineRequestError as e:
            openai_server._log_request_error(e)
        assert logged == ["warning" if rejected else "error"]
        assert ("Traceback" in capfd.readouterr().err) != rejected

    class Lookalike(Exception):
        code_name, engine_fatal = "ERROR_CODE_INVALID_ARGUMENT", False

    assert not is_request_rejection(Lookalike("bad"))  # only a request error can be a rejection


def test_grpc_proxy_remote_frontend_limits_clock_and_shutdown_sweep() -> None:
    """Check remote prompt limits, arrival timestamps and synchronous shutdown."""
    from tensorrt_llm.executor.utils import EngineDeadError, RequestRejectedError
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
    # A local frontend refuses the same prompt as a client error.
    local = _RemoteArgsLLM()
    local._is_remote_engine_frontend = False
    with pytest.raises(RequestRejectedError, match="should not exceed max_num_tokens"):
        local._check_arguments(20000, SamplingParams(max_tokens=4), is_gen_only=False)

    # arrival_time_ns is a same-machine stamp: only Unix-socket endpoints receive it.
    for endpoint, expected in (
        ("unix:///tmp/engine.sock", True),
        ("unix-abstract:engine", True),
        ("127.0.0.1:50051", False),
        ("dns:///engine:50051", False),
    ):
        assert _make_stub_proxy(endpoint=endpoint)._endpoint_is_local_socket() is expected

    # With both locks available, shutdown must finish the sweep before it returns.
    proxy = _make_stub_proxy()
    pending = _register(proxy, 1, 101)
    proxy.shutdown()
    with pytest.raises(EngineDeadError):
        pending.result(timeout=0)


@pytest.mark.parametrize("held_lock", ["none", "results", "queue", "pool"])
def test_grpc_proxy_shutdown_from_finalizer(held_lock: str) -> None:
    """Shutdown sweeps inline when locks are free and defers when either lock is held."""
    from tensorrt_llm.executor import PostprocWorkerConfig
    from tensorrt_llm.executor.utils import EngineDeadError
    from tensorrt_llm.llmapi.engine_client.frontend_postproc import FrontendPostprocPool

    writers: list[threading.Thread] = []

    class _RecordingQueue(Queue[object]):
        def put(self, item: object, block: bool = True, timeout: float | None = None) -> None:
            writers.append(threading.current_thread())
            super().put(item, block, timeout)

    proxy = _make_stub_proxy()
    pool: FrontendPostprocPool | None = None
    if held_lock == "pool":
        pool = FrontendPostprocPool(
            PostprocWorkerConfig(num_postprocess_workers=1),
            tokenizer=None,
        )
        proxy._frontend_postproc_pool = pool
        proxy._FRONTEND_POSTPROC_SHUTDOWN_TIMEOUT_S = 0.05
    pending = _register(proxy, 1, 101)
    queue = _RecordingQueue()
    pending.queue = queue
    lock = (
        None
        if held_lock == "none"
        else (
            proxy._results_lock
            if held_lock == "results"
            else (pool._lock if held_lock == "pool" and pool is not None else queue.mutex)
        )
    )

    def _shutdown_maybe_holding_lock() -> None:
        if lock is None:
            proxy.shutdown()
        else:
            with lock:
                proxy.shutdown()

    caller = threading.Thread(target=_shutdown_maybe_holding_lock, daemon=True)
    caller.start()
    caller.join(timeout=2.0)
    assert not caller.is_alive(), "shutdown blocked on a lock held by its caller"
    if pool is not None:
        for shard in pool._shards:
            shard.thread.join(timeout=2.0)
            assert not shard.thread.is_alive()
    with pytest.raises(EngineDeadError):
        pending.result(timeout=2.0)
    (sweeper,) = writers
    if held_lock == "none":
        assert sweeper is caller
    else:
        sweeper.join(timeout=2.0)
        assert sweeper.daemon and not sweeper.is_alive()
        assert sweeper is not caller
    assert not proxy._results


def test_grpc_proxy_shutdown_from_postproc_formatter_shard_thread() -> None:
    """Calling proxy.shutdown() from inside a formatter must not deadlock or join current thread."""
    from tensorrt_llm.bindings import executor as tllm
    from tensorrt_llm.executor import GenerationRequest, PostprocWorkerConfig
    from tensorrt_llm.executor.postproc_worker import PostprocArgs, PostprocParams
    from tensorrt_llm.executor.zmq_wire.codec import ZmqStepResponse, ZmqStepResult
    from tensorrt_llm.llmapi.engine_client.frontend_postproc import FrontendPostprocPool
    from tensorrt_llm.sampling_params import SamplingParams

    proxy = _make_stub_proxy()
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(num_postprocess_workers=1),
        tokenizer=None,
    )
    proxy._frontend_postproc_pool = pool
    proxy._FRONTEND_POSTPROC_SHUTDOWN_TIMEOUT_S = 0.2
    shutdown_done = threading.Event()
    shutdown_errors: list[BaseException] = []

    def _formatter(record: object, _args: object) -> str:
        del record, _args
        try:
            proxy.shutdown()
        except BaseException as exc:  # noqa: BLE001
            shutdown_errors.append(exc)
        finally:
            shutdown_done.set()
        return "ok"

    req = GenerationRequest(
        prompt_token_ids=[1],
        sampling_params=SamplingParams(max_tokens=2),
        postproc_params=PostprocParams(
            post_processor=_formatter,
            postproc_args=PostprocArgs(),
        ),
    )
    result = _register(proxy, 1, 101, req)
    step = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[2]],
        finish_reasons=[tllm.FinishReason.END_ID],
    )
    pool.submit(
        ZmqStepResponse(client_id=1, request_id=1, result=step),
        result,
        proxy._retire_postprocessed_result,
    )
    assert shutdown_done.wait(timeout=2.0), "shutdown() hung inside postproc shard thread"
    assert not shutdown_errors
    pool._shards[0].thread.join(timeout=2.0)
    assert not pool._shards[0].thread.is_alive()
    assert not proxy._results


@pytest.mark.parametrize("fail_target", ["sweep", "pool"])
def test_grpc_proxy_shutdown_can_retry_after_thread_failure(
    monkeypatch: pytest.MonkeyPatch,
    fail_target: str,
) -> None:
    """A refused sweep or pool close must not turn a later shutdown into a no-op."""
    from tensorrt_llm.executor import PostprocWorkerConfig
    from tensorrt_llm.executor.utils import EngineDeadError
    from tensorrt_llm.llmapi.engine_client.frontend_postproc import FrontendPostprocPool

    proxy = _make_stub_proxy()
    pool: FrontendPostprocPool | None = None
    if fail_target == "pool":
        pool = FrontendPostprocPool(
            PostprocWorkerConfig(num_postprocess_workers=1),
            tokenizer=None,
        )
        proxy._frontend_postproc_pool = pool
    pending = _register(proxy, 1, 101)
    real_start = threading.Thread.start
    errors: list[BaseException] = []
    rejected_name = (
        "grpc_proxy_postproc_shutdown" if fail_target == "pool" else "grpc_proxy_shutdown_sweep"
    )

    def _reject_start(thread: threading.Thread) -> None:
        if thread.name == rejected_name:
            raise RuntimeError("cannot create thread")
        real_start(thread)

    def _shutdown_maybe_holding_lock() -> None:
        try:
            if fail_target == "sweep":
                with proxy._results_lock:
                    proxy.shutdown()
            else:
                proxy.shutdown()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", _reject_start)
        caller = threading.Thread(target=_shutdown_maybe_holding_lock, daemon=True)
        caller.start()
        caller.join(timeout=2.0)
    assert not caller.is_alive(), "shutdown blocked on a lock held by its caller"
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert "cannot create thread" in str(errors[0])
    if pool is not None:
        assert proxy._frontend_postproc_pool is pool
        assert proxy._results  # sweep did not run before pool retry
    proxy.shutdown()
    if pool is not None:
        pool._shards[0].thread.join(timeout=2.0)
        assert not pool._shards[0].thread.is_alive()
    with pytest.raises(EngineDeadError):
        pending.result(timeout=0)
    assert not proxy._results


def test_grpc_proxy_frame_row_remap_preserves_all_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remapping handle or stop reason keeps every FrameRow field intact without mutating input."""
    import copy
    import dataclasses

    from tensorrt_llm.executor import GenerationRequest
    from tensorrt_llm.llmapi.engine_client import grpc_proxy as grpc_proxy_mod
    from tensorrt_llm.sampling_params import SamplingParams

    proxy = _make_stub_proxy()
    req = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(use_beam_search=True, best_of=4, n=4, max_tokens=4),
    )
    _register(proxy, 42, 7, req)
    proxy._stop_entries_by_client[42] = ([(99, (99,))], set())
    captured: list[wire_codec.FrameRow] = []

    def _capture_decode(
        rows: list[wire_codec.FrameRow], *_args: object, **_kwargs: object
    ) -> list[object]:
        captured.extend(rows)
        return []

    monkeypatch.setattr(grpc_proxy_mod, "_decode_frame_rows", _capture_decode)
    row = wire_codec.FrameRow(
        handle=7,
        tokens=[11, 12],
        finish=pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
        seq=3,
        stop_index=0,
        replace_from=1,
        cum_logprob=-1.25,
        decoding_iter=5,
        cached_tokens=8,
        lp_sampled=[-0.5, -0.75],
        lp_rank=[1, 2],
        lp_topk=[[(11, -0.5)], [(12, -0.75)]],
        extra=pb.output_pb2.RowExtra(),
        avg_decoded_tokens_per_iter=2.5,
    )
    original = copy.deepcopy(row)
    proxy._on_frame_rows(1, [row])
    assert len(captured) == 1
    remapped = captured[0]
    assert remapped is not row
    assert row.handle == 7
    assert row.finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
    assert row.stop_index == 0
    assert remapped.handle == 42
    assert remapped.finish == pb.common_pb2.FINISH_REASON_END_ID
    assert remapped.stop_index == wire_codec.NO_STOP_INDEX
    for field in dataclasses.fields(wire_codec.FrameRow):
        assert getattr(row, field.name) == getattr(original, field.name), field.name
        if field.name in ("handle", "finish", "stop_index"):
            continue
        assert getattr(remapped, field.name) == getattr(original, field.name), field.name


def test_grpc_proxy_review_followups_end_id_pickle_and_fragments() -> None:
    """Pin end_id stop handling, picklable engine errors, and fragment bounds."""
    import copy
    import pickle

    from tensorrt_llm.llmapi.engine_client.grpc_proxy import (
        _MAX_CONTINUATION_ENTRIES,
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
    proxy = _make_stub_proxy()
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
    from tensorrt_llm.executor.utils import RequestError
    from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import perf_metrics_emitted
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import _FragmentAssemblyState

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

    watched = _make_stub_proxy(health_poll_interval=0.0)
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
        p = _make_stub_proxy()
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
    overflow = _make_stub_proxy(max_queued_responses=2)
    aborted: list[int] = []

    class _AbortSession:
        def abort_inflight_handle(
            self, handle: int, *, reason: int = 0, send_cancel: bool = True
        ) -> None:
            del reason, send_cancel
            aborted.append(handle)

    overflow._session = _AbortSession()
    overflow._thread = threading.current_thread()
    res = _register(overflow, 1, 88, streaming=True)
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
    assert overflow_exc.value.retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
    assert isinstance(overflow_exc.value, RequestError)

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

    stale = _make_stub_proxy(check_fingerprint=True)
    stale._control = _FailingControl()
    stale._server_info_cache = object()
    loop_thread = threading.current_thread()

    stale._tokenizer = _DummyTokenizer()
    stale._capabilities.update(_make_caps())
    stale._capabilities.capabilities.tokenizer.eos_token_ids.append(2)

    def _close_during_check() -> LocalTokenizerFingerprint | None:
        assert threading.current_thread() is not loop_thread
        stale._closing = True
        return compute_local_tokenizer_fingerprint(_DummyTokenizer())

    stale._compute_local_tokenizer_fingerprint = _close_during_check
    stale._build_request_mapper = lambda: pytest.fail("rebuilding mapper during shutdown")
    asyncio.run(stale._on_session_reconnected())
    assert stale._server_info_cache is None
    assert stale._closing

    async def _change_during_verification(mode: str) -> None:
        p = _make_stub_proxy(check_fingerprint=True)
        p._tokenizer = _DummyTokenizer()
        p._verify_tokenizer_files = False
        p._generation_eos_token_ids = (9,)
        p._last_iter_seen_by_rank = {0: 100}
        caps_init = _make_caps()
        caps_init.tokenizer.eos_token_ids.extend([2, 9])
        caps_init.tokenizer.files_sha256 = b"\x01" * 32
        p._capabilities.update(caps_init)
        loop = asyncio.get_running_loop()
        orig_compute = p._compute_local_tokenizer_fingerprint

        def _update() -> None:
            caps = _make_caps()
            if mode == "reordered_and_hash":
                caps.tokenizer.eos_token_ids.extend([9, 2])
                caps.tokenizer.files_sha256 = b"\x02" * 32
            elif mode == "cleared":
                caps.ClearField("tokenizer")
            else:
                caps.tokenizer.eos_token_ids.extend([2, 7])
            p._capabilities.update(caps)
            p._collect_new_iteration_stats([pb.stats_pb2.IterationStats(iter=1, rank=0)])

        def _compute_and_refresh() -> LocalTokenizerFingerprint | None:
            local_fp = orig_compute()
            loop.call_soon_threadsafe(_update)
            return local_fp

        p._compute_local_tokenizer_fingerprint = _compute_and_refresh
        if mode == "mismatch":
            with pytest.raises(EngineStartupError, match="eos_token_ids"):
                await p._on_session_reconnected()
        elif mode == "cleared":
            with pytest.raises(EngineStartupError, match="disappeared"):
                await p._on_session_reconnected()
        else:
            await p._on_session_reconnected()
        assert p._last_iter_seen_by_rank == {0: 1}

    asyncio.run(_change_during_verification("reordered_and_hash"))
    asyncio.run(_change_during_verification("mismatch"))
    asyncio.run(_change_during_verification("cleared"))

    # A decode failure drops the fragment state of every sequence of that request.
    leaking = _make_stub_proxy()
    leaking._thread = threading.current_thread()
    _register(leaking, 5, 55, streaming=True)
    pending = _FragmentAssemblyState()
    pending.plp_active = True
    leaking._frag_states = {(5, 1): pending, (6, 0): _FragmentAssemblyState()}

    def _raise(step_rsp: object) -> None:
        raise EngineProtocolError("broken continuation")

    leaking._reassemble_step_fragments = _raise
    leaking._on_frame_rows(1, [_token_row(55, 10, first=True)])
    assert list(leaking._frag_states) == [(6, 0)]

    # The event-loop thread clears _loop and _thread only after its teardown finishes.
    looped = _make_stub_proxy()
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
    assert isinstance(multi_err_rows[1].error, pb.common_pb2.ErrorInfo)
    assert multi_err_rows[1].error.message == "seq 1 done"
    assert multi_err_rows[1].all_token_ids == [42]
    assert decoder.get_state(24, 0) is None
    assert decoder.get_state(24, 1) is None


def test_public_error_policy_categories_disagg_dynamo_and_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Public error policy hides endpoints, keeps 4xx/disagg/Dynamo semantics, and logs raw detail."""
    import logging
    import pickle

    from tensorrt_llm.executor.utils import RequestError
    from tensorrt_llm.llmapi.engine_client._error_policy import (
        DEFAULT_MAX_PUBLIC_MESSAGE_CHARS,
        PUBLIC_DECODE_ERROR_MESSAGE,
        PUBLIC_STARTUP_TIMEOUT_MESSAGE,
        format_engine_disconnected_message,
        format_startup_rpc_error_message,
        sanitize_logical_field_name,
        sanitize_public_client_message,
    )

    # 1. Pure-stdlib helpers: strict logical-field allowlist & bounded client-message cleanup.
    assert sanitize_logical_field_name("sampling.top_k") is None
    assert sanitize_logical_field_name("db.internal.corp") is None
    allowed = {"sampling.top_k"}
    assert sanitize_logical_field_name("sampling.top_k", allowed_fields=allowed) == "sampling.top_k"
    assert sanitize_logical_field_name("internal.corp.example", allowed_fields=allowed) is None
    for bad_field in (
        "",
        "   ",
        "route[10.0.0.2:50052]",
        "ipv6:[fd00::1]:50051",
        "unix:///run/engine.sock",
        "10.0.0.1",
        "a" * 129,
        "sampling.top-k",
    ):
        assert sanitize_logical_field_name(bad_field, allowed_fields={bad_field}) is None

    for field, expected in (("stop.max_tokens", "stop.max_tokens"), ("10.0.0.1:50051", None)):
        error = pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE, field=field, message="mismatch"
        )
        assert error_info_to_exception(error).field == expected

    assert sanitize_public_client_message("  bad\x00\nvalue\r\n ", fallback="fallback") == (
        "bad value"
    )
    assert sanitize_public_client_message("bad\r\n\r\nvalue", fallback="fallback") == "bad value"
    assert sanitize_public_client_message("   \x00  ", fallback="fallback") == "fallback"
    long_msg = sanitize_public_client_message(
        "x" * (DEFAULT_MAX_PUBLIC_MESSAGE_CHARS + 50), fallback="f"
    )
    assert len(long_msg) == DEFAULT_MAX_PUBLIC_MESSAGE_CHARS
    assert long_msg.endswith("...")
    assert format_startup_rpc_error_message("UNAVAILABLE") == (
        "Engine session handshake failed (UNAVAILABLE)."
    )
    assert format_startup_rpc_error_message("http://10.0.0.1:50051") == (
        "Engine session handshake failed."
    )
    assert format_engine_disconnected_message("UNAVAILABLE") == (
        "Engine session disconnected (UNAVAILABLE)."
    )
    assert format_engine_disconnected_message("10.0.0.1:50051") == "Engine session disconnected."

    # 2. Every remote ErrorCode (including all 4xx client-fault codes, overload, disagg peer/KV
    #    transfer, transport, and internal) never echoes raw engine free text or non-schema fields
    #    (IPv4/IPv6/zone/UDS/URL/Unicode/internal DNS hostnames) and always logs raw detail.
    exotic_detail = (
        "dial ipv6:[2001:0db8::1%25eth0]:50051 / gpu-node-unix-abstract:8001 / "
        "unix:///run/secret/engine.sock / http://10.23.45.67:8001/v1 / 错误:fd00::2 refused"
    )
    exotic_target = "dns:///gpu-node-unix-abstract:50051"
    withheld_cases = [
        (
            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            HTTPStatus.BAD_REQUEST,
            PublicErrorCategory.CLIENT_FAULT,
        ),
        (
            pb.common_pb2.ERROR_CODE_UNSUPPORTED,
            HTTPStatus.BAD_REQUEST,
            PublicErrorCategory.CLIENT_FAULT,
        ),
        (
            pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
            HTTPStatus.BAD_REQUEST,
            PublicErrorCategory.CLIENT_FAULT,
        ),
        (
            pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED,
            HTTPStatus.BAD_REQUEST,
            PublicErrorCategory.CLIENT_FAULT,
        ),
        (
            pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED,
            HTTPStatus.BAD_REQUEST,
            PublicErrorCategory.CLIENT_FAULT,
        ),
        (
            pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
            HTTPStatus.BAD_REQUEST,
            PublicErrorCategory.CLIENT_FAULT,
        ),
        (
            pb.common_pb2.ERROR_CODE_ALREADY_EXISTS,
            HTTPStatus.CONFLICT,
            PublicErrorCategory.CLIENT_FAULT,
        ),
        (
            pb.common_pb2.ERROR_CODE_OVERLOADED,
            HTTPStatus.SERVICE_UNAVAILABLE,
            PublicErrorCategory.OVERLOAD,
        ),
        (
            pb.common_pb2.ERROR_CODE_DRAINING,
            HTTPStatus.SERVICE_UNAVAILABLE,
            PublicErrorCategory.OVERLOAD,
        ),
        (
            pb.common_pb2.ERROR_CODE_SLOW_CONSUMER,
            HTTPStatus.SERVICE_UNAVAILABLE,
            PublicErrorCategory.OVERLOAD,
        ),
        (
            pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
            HTTPStatus.SERVICE_UNAVAILABLE,
            PublicErrorCategory.TRANSPORT,
        ),
        (
            pb.common_pb2.ERROR_CODE_INTERNAL,
            HTTPStatus.INTERNAL_SERVER_ERROR,
            PublicErrorCategory.INTERNAL,
        ),
        (
            pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE,
            HTTPStatus.INTERNAL_SERVER_ERROR,
            PublicErrorCategory.INTERNAL,
        ),
        (
            pb.common_pb2.ERROR_CODE_DISAGG_UNAVAILABLE,
            HTTPStatus.SERVICE_UNAVAILABLE,
            PublicErrorCategory.OVERLOAD,
        ),
        (
            pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE,
            HTTPStatus.INTERNAL_SERVER_ERROR,
            PublicErrorCategory.INTERNAL,
        ),
        (
            pb.common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND,
            HTTPStatus.SERVICE_UNAVAILABLE,
            PublicErrorCategory.OVERLOAD,
        ),
        (
            pb.common_pb2.ERROR_CODE_PEER_UNREACHABLE,
            HTTPStatus.SERVICE_UNAVAILABLE,
            PublicErrorCategory.OVERLOAD,
        ),
        (
            pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED,
            HTTPStatus.SERVICE_UNAVAILABLE,
            PublicErrorCategory.OVERLOAD,
        ),
        (
            pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT,
            HTTPStatus.GATEWAY_TIMEOUT,
            PublicErrorCategory.OVERLOAD,
        ),
        (
            pb.common_pb2.ERROR_CODE_LORA_CONFLICT,
            HTTPStatus.BAD_REQUEST,
            PublicErrorCategory.CLIENT_FAULT,
        ),
        (
            pb.common_pb2.ERROR_CODE_LORA_LOAD_FAILED,
            HTTPStatus.BAD_REQUEST,
            PublicErrorCategory.CLIENT_FAULT,
        ),
        (
            pb.common_pb2.ERROR_CODE_BLOB_UNAVAILABLE,
            HTTPStatus.BAD_REQUEST,
            PublicErrorCategory.CLIENT_FAULT,
        ),
        (
            pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
            HTTPStatus.BAD_REQUEST,
            PublicErrorCategory.CLIENT_FAULT,
        ),
        (
            pb.common_pb2.ERROR_CODE_FAILED_PRECONDITION,
            HTTPStatus.CONFLICT,
            PublicErrorCategory.CLIENT_FAULT,
        ),
    ]
    assert {code for code, _, _ in withheld_cases} == {
        val.number
        for val in pb.common_pb2.ErrorCode.DESCRIPTOR.values
        if val.number != pb.common_pb2.ERROR_CODE_UNSPECIFIED
    }
    for code, expected_status, expected_cat in withheld_cases:
        caplog.clear()
        with caplog.at_level(
            logging.WARNING, logger="tensorrt_llm.llmapi.engine_client.grpc.errors"
        ):
            err = error_info_to_exception(
                pb.common_pb2.ErrorInfo(
                    code=code,
                    message=exotic_detail,
                    field="route[10.23.45.67:50051]",
                ),
                target=exotic_target,
                phase=pb.common_pb2.PHASE_GENERATION_ONLY,
                accepted=True,
            )
        assert err.http_status == expected_status
        assert err.category == expected_cat
        assert err.field is None
        assert err.engine_message == error_code_to_public_message(code)
        for leaked in (
            "2001:0db8",
            "gpu-node-unix-abstract",
            "/run/secret",
            "10.23.45.67",
            "fd00::2",
        ):
            assert leaked not in str(err)
        assert exotic_detail in caplog.text
        assert exotic_target in caplog.text

    # 3. Disaggregated phase-aware RetryScope rules survive for generation/context legs.
    for disagg_code in (
        pb.common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND,
        pb.common_pb2.ERROR_CODE_PEER_UNREACHABLE,
        pb.common_pb2.ERROR_CODE_KV_TRANSFER_FAILED,
        pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT,
    ):
        gen_err = error_info_to_exception(
            pb.common_pb2.ErrorInfo(code=disagg_code, message="peer 10.0.0.9:50051 failed"),
            target="10.0.0.9:50051",
            phase=pb.common_pb2.PHASE_GENERATION_ONLY,
            accepted=True,
        )
        assert gen_err.retry_scope == pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
        assert "10.0.0.9" not in str(gen_err)

    ctx_err = error_info_to_exception(
        pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_ALREADY_EXISTS,
            retry_scope=pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
            message="duplicate disagg_request_id",
        ),
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        accepted=False,
    )
    assert ctx_err.http_status == HTTPStatus.CONFLICT
    assert ctx_err.retry_scope == pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID

    # 4. Known proto logical field paths survive target-name collision, while dotted DNS hostnames
    #    and engine_fatal=True fields are rejected/suppressed and raw diagnostics are logged.
    for logical_target in ("dns:///sampling:50051", "dns:///sampling", "sampling:50051"):
        for logical_field in ("sampling.top_k", "sampling", "mm.io.video.num_frames"):
            logical_err = error_info_to_exception(
                pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                    message="validation failed on 10.23.45.67:50051 via unix:///run/private/engine.sock",
                    field=logical_field,
                ),
                target=logical_target,
            )
            assert logical_err.field == logical_field
            assert logical_err.engine_message == error_code_to_public_message(
                pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
            )
            assert "10.23.45.67" not in str(logical_err)
            assert "/run/private/engine.sock" not in str(logical_err)

    for hostname_field in (
        "internal.corp.example",
        "route.internal.corp.example",
        "mm.io.internal.corp.example",
        "mm.processor.secret.internal.corp.example",
    ):
        for host_code, host_fatal in (
            (pb.common_pb2.ERROR_CODE_OVERLOADED, False),
            (pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT, False),
            (pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT, True),
        ):
            caplog.clear()
            with caplog.at_level(
                logging.WARNING, logger="tensorrt_llm.llmapi.engine_client.grpc.errors"
            ):
                host_err = error_info_to_exception(
                    pb.common_pb2.ErrorInfo(
                        code=host_code,
                        field=hostname_field,
                        message="backend error on internal.corp.example:50051",
                        engine_fatal=host_fatal,
                    ),
                    target="dns:///internal.corp.example:50051",
                )
            assert host_err.field is None
            assert "internal.corp.example" not in str(host_err)
            assert hostname_field in caplog.text

    # Even a valid proto field is suppressed when engine_fatal=True.
    fatal_valid_field_err = error_info_to_exception(
        pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            field="sampling.top_k",
            message="fatal engine crash",
            engine_fatal=True,
        ),
        target="dns:///internal.corp.example:50051",
    )
    assert fatal_valid_field_err.field is None
    assert fatal_valid_field_err.engine_fatal is True

    # 5. Overloaded keeps allowlisted field (e.g. output.tensors) while dropping raw message.
    ov_err = error_info_to_exception(
        pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_OVERLOADED,
            field="output.tensors",
            message="quota exceeded on 10.0.0.5:50051",
        ),
        target="10.0.0.5:50051",
    )
    assert ov_err.field == "output.tensors"
    assert "10.0.0.5" not in str(ov_err)

    # 6. Pre-submit validation/capability rejections raise EngineValidationError, which subclasses
    #    both RequestError (for Dynamo -> HTTP 400 InvalidArgument) and ValueError (backward compat),
    #    keeps local non-proto logical fields, omits remote engine_name, and maps beam/bad fields.
    caps_with_host_name = _make_caps()
    caps_with_host_name.model.engine_name = "pod-secret.internal.corp.example:50051"
    cache = CapabilityCache(caps_with_host_name)
    mapper = RequestMapper(cache, tokenizer=_DummyTokenizer())
    with pytest.raises(EngineValidationError) as cap_exc:
        mapper.prepare_request(
            handle=1,
            prompt_token_ids=[1, 2, 3],
            sampling_params=SimpleNamespace(
                end_id=2,
                max_tokens=4,
                guided_decoding=SimpleNamespace(structural_tag="tag"),
            ),
            validate=True,
        )
    assert cap_exc.value.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert cap_exc.value.http_status == HTTPStatus.BAD_REQUEST
    assert cap_exc.value.field == "guided.structural_tag"
    assert cap_exc.value.category == PublicErrorCategory.CLIENT_FAULT
    cloned_val = pickle.loads(pickle.dumps(cap_exc.value))
    assert type(cloned_val) is EngineValidationError
    assert cloned_val.code == cap_exc.value.code
    assert cloned_val.field == cap_exc.value.field
    assert str(cloned_val) == str(cap_exc.value)
    assert isinstance(cap_exc.value, RequestError)
    assert isinstance(cap_exc.value, ValueError)

    # Unregistered logits_processors and unsupported kv.hints.protocol_version errors must not
    # reflect untrusted remote Capabilities strings (engine_name / kv.hints.versions).
    with pytest.raises(EngineValidationError) as lp_exc:
        mapper.prepare_request(
            handle=2,
            prompt_token_ids=[1, 2, 3],
            sampling_params=SimpleNamespace(end_id=2, max_tokens=4),
            logits_processor_names=["unknown_proc"],
            validate=True,
        )
    assert lp_exc.value.field == "logits_processors"
    assert "pod-secret.internal.corp.example" not in str(lp_exc.value)

    caps_kv_hints = _make_caps()
    caps_kv_hints.kv.hints.versions.extend(["1.0", "pod-secret.internal.corp.example:50051"])
    kv_req = pb.request_pb2.Request(
        handle=6,
        prompt_tokens=[1, 2],
        stop=pb.request_pb2.StopParams(end_id=2),
        kv=pb.request_pb2.KvParams(hints=pb.request_pb2.KvHints(protocol_version="9.9")),
    )
    with pytest.raises(EngineValidationError) as kv_exc:
        CapabilityCache(caps_kv_hints).validate_request(kv_req)
    assert kv_exc.value.field == "kv.hints.protocol_version"
    assert "pod-secret.internal.corp.example" not in str(kv_exc.value)

    # Local frontend-only validation fields survive EngineValidationError allowlist, while
    # bad_token_ids reports stop.bad_sequences and beam_width_array reports sampling.beam_width_array.
    local_val_err = EngineValidationError("bad prompt_embeds", field="prompt_embeds")
    assert local_val_err.field == "prompt_embeds"
    assert EngineValidationError("bad host", field="internal.corp.example").field is None
    with pytest.raises(EngineValidationError) as bad_word_exc:
        mapper.prepare_request(
            handle=3,
            prompt_token_ids=[1, 2, 3],
            sampling_params=SimpleNamespace(end_id=2, max_tokens=4, bad_token_ids=[-1]),
            validate=True,
        )
    assert bad_word_exc.value.field == "stop.bad_sequences"
    with pytest.raises(EngineValidationError) as bwa_exc:
        mapper.prepare_request(
            handle=4,
            prompt_token_ids=[1, 2, 3],
            sampling_params=SimpleNamespace(
                end_id=2, max_tokens=4, use_beam_search=False, beam_width_array=[2]
            ),
            validate=True,
        )
    assert bwa_exc.value.field == "sampling.beam_width_array"
    beam_req = pb.request_pb2.Request(
        handle=5,
        prompt_tokens=[1, 2],
        stop=pb.request_pb2.StopParams(end_id=2),
        sampling=pb.request_pb2.SamplingParams(beam_width=2),
    )
    with pytest.raises(EngineValidationError) as bw_exc:
        cache.validate_request(beam_req)
    assert bw_exc.value.field == "sampling.beam_width"

    # 7. Session handshake RPC/timeout errors and per-row decode errors emit endpoint-free messages
    #    while preserving full endpoint/detail diagnostics in server logs.
    async def _check_session_errors() -> None:
        class _FailHandshakeSvc(grpc_stubs.SessionServiceServicer):
            async def Stream(
                self,
                request_iterator: AsyncIterator[pb.session_pb2.ClientMessage],
                context: grpc.aio.ServicerContext[object, object],
            ) -> None:
                await request_iterator.__anext__()
                await context.abort(
                    grpc.StatusCode.UNAVAILABLE,
                    "backend down at ipv6:[fd00::99]:50051 and /run/engine.sock",
                )

        server = grpc.aio.server()
        grpc_stubs.add_SessionServiceServicer_to_server(_FailHandshakeSvc(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        endpoint = f"127.0.0.1:{port}"
        sess = SessionClient(channel, endpoint=endpoint)
        try:
            caplog.clear()
            with caplog.at_level(
                logging.WARNING, logger="tensorrt_llm.llmapi.engine_client.grpc.session"
            ):
                with pytest.raises(EngineStartupError) as rpc_exc:
                    await sess.open(timeout=5.0)
            assert str(rpc_exc.value) == "Engine session handshake failed (UNAVAILABLE)."
            assert "fd00::99" not in str(rpc_exc.value)
            assert "/run/engine.sock" not in str(rpc_exc.value)
            assert endpoint not in str(rpc_exc.value)
            assert "fd00::99" in caplog.text
            assert endpoint in caplog.text

            # Per-row decode failure isolates with static message and logs raw exception.
            s = RequestStream(sess, 77, pb.common_pb2.PHASE_AGGREGATED)
            sess._inflight[77] = s
            caplog.clear()
            with caplog.at_level(
                logging.WARNING, logger="tensorrt_llm.llmapi.engine_client.grpc.session"
            ):
                sess._fail_inflight_decode_error(
                    77,
                    raw_row_flags=wire_codec.ROW_FLAG_REQUEST_DONE,
                    exc=EngineProtocolError("bad frame from 10.99.88.77:50051"),
                )
            assert isinstance(s._terminal_error, EngineRequestError)
            assert s._terminal_error.engine_message == PUBLIC_DECODE_ERROR_MESSAGE
            assert "10.99.88.77" not in str(s._terminal_error)
            assert "10.99.88.77" in caplog.text
            assert PUBLIC_STARTUP_TIMEOUT_MESSAGE == "Engine session handshake timed out."
        finally:
            await sess.close(cancel_inflight=False)
            await channel.close()
            await server.stop(grace=0.5)

    asyncio.run(_check_session_errors())


def test_session_writer_loop_does_not_swallow_progress_on_oversized_submit() -> None:
    """Oversized single-request rejection in _writer_loop must not swallow unreported progress."""

    async def _run() -> None:
        caps = _make_caps()
        received_standalone_progress: list[int] = []
        progress_seen = asyncio.Event()

        class _AcceptOnlySvc(grpc_stubs.SessionServiceServicer):
            async def Stream(
                self,
                request_iterator: AsyncIterator[pb.session_pb2.ClientMessage],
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

            assert isinstance(sess.state.limits, pb.session_pb2.SessionLimits)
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
                request_iterator: AsyncIterator[pb.session_pb2.ClientMessage],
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
            with pytest.raises(EngineRequestError) as s2_live_exc:
                await asyncio.wait_for(s2_live.wait_accepted(), timeout=1.0)
            assert s2_live_exc.value.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
            assert s2_live_exc.value.engine_message == error_code_to_public_message(
                pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
            )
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


@pytest.mark.parametrize("prompt_logprobs", [True, False])
def test_frame_decoder_cancelled_continuation(prompt_logprobs: bool) -> None:
    """Cancellation may interrupt a continuation, but normal completion may not."""
    extra = pb.output_pb2.RowExtra()
    if prompt_logprobs:
        extra.prompt_info.prompt_logprobs.has_more = True
    else:
        extra.final_info.time_breakdown.has_more = True
    first = wire_codec.FrameRow(
        handle=1, tokens=[], row_flags=wire_codec.ROW_FLAG_FIRST_ROW, extra=extra
    )
    start = wire_codec.encode_frame([first], frame_seq=1)
    decoder = FrameDecoder()
    final = wire_codec.ROW_FLAG_SEQ_FINAL
    done = final | wire_codec.ROW_FLAG_REQUEST_DONE
    for flags in (final, done):
        decoder.decode(start)
        cancelled = wire_codec.FrameRow(
            handle=1, tokens=[], finish=pb.common_pb2.FINISH_REASON_CANCELLED, row_flags=flags
        )
        (row,) = decoder.decode(wire_codec.encode_frame([cancelled], frame_seq=2))
        assert row.finish == pb.common_pb2.FINISH_REASON_CANCELLED
        assert decoder.get_state(1) is None

    decoder.decode(start)
    normal = wire_codec.FrameRow(
        handle=1, tokens=[], finish=pb.common_pb2.FINISH_REASON_END_ID, row_flags=done
    )
    with pytest.raises(EngineProtocolError, match="Incomplete .* continuation"):
        decoder.decode(wire_codec.encode_frame([normal], frame_seq=2))


@pytest.mark.parametrize("use_sink", [False, True])
def test_session_cancel_unsent_multiple_sequences(use_sink: bool) -> None:
    """Each sequence gets a terminal row before the unsent request is retired."""

    async def _run() -> None:
        received: list[wire_codec.FrameRow] = []

        def _sink(frame_seq: int, frame_rows: list[wire_codec.FrameRow]) -> None:
            received.extend(frame_rows)

        async with grpc.aio.insecure_channel("127.0.0.1:1") as channel:
            session = SessionClient(channel, frame_sink=_sink if use_sink else None)
            request = pb.request_pb2.Request(handle=1)
            request.sampling.num_sequences = 3
            stream = RequestStream(session, 1, pb.common_pb2.PHASE_AGGREGATED)
            session._pending_submits.append((request, stream))
            session._inflight[1] = stream
            reason = pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
            assert session._cancel_unsent_submits(handles_to_cancel={1: reason}) == {1}
            assert not session._pending_submits and not session._inflight
            assert stream.accepted and stream.done and stream.cancelled_by_client
            rows = received if use_sink else [row async for row in stream]
            assert [row.seq for row in rows] == [0, 1, 2]
            flags = wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_SEQ_FINAL
            assert [row.row_flags for row in rows] == [
                flags,
                flags,
                flags | wire_codec.ROW_FLAG_REQUEST_DONE,
            ]
            assert all(row.finish == pb.common_pb2.FINISH_REASON_CANCELLED for row in rows)
            assert all(row.replace_from == wire_codec.NO_REPLACE_FROM for row in rows)

    asyncio.run(_run())


def test_session_retired_handle_forwards_only_engine_fatal_rows() -> None:
    """A late engine failure must reach the sink even after request retirement."""

    async def _run() -> None:
        received: list[wire_codec.FrameRow] = []
        async with grpc.aio.insecure_channel("127.0.0.1:1") as channel:
            session = SessionClient(channel, frame_sink=lambda _, rows: received.extend(rows))
            errors = [
                wire_codec.FrameRow(
                    handle=1,
                    tokens=[],
                    finish=pb.common_pb2.FINISH_REASON_ERROR,
                    extra=pb.output_pb2.RowExtra(error=pb.common_pb2.ErrorInfo(engine_fatal=fatal)),
                )
                for fatal in (False, True)
            ]
            session._forward_rows_to_sink(1, errors)
            assert received == [errors[1]]

    asyncio.run(_run())


def test_cancelled_wait_accepted_observes_late_rejection() -> None:
    """Abandoning an ack must neither leak a future exception nor hide a live waiter's error."""
    import gc
    import weakref

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        messages: list[str] = []
        loop.set_exception_handler(lambda _, context: messages.append(str(context["message"])))
        try:
            async with grpc.aio.insecure_channel("127.0.0.1:1") as channel:
                session = SessionClient(channel)
                for shared in (False, True):
                    stream = RequestStream(session, 1, pb.common_pb2.PHASE_AGGREGATED)
                    waiter = asyncio.create_task(stream.wait_accepted())
                    other = asyncio.create_task(stream.wait_accepted()) if shared else None
                    loop.call_soon(waiter.cancel)
                    with pytest.raises(asyncio.CancelledError):
                        await waiter
                    assert stream._accepted_future is not None
                    future_ref = weakref.ref(stream._accepted_future)
                    rejection = EngineRequestError(pb.common_pb2.ERROR_CODE_OVERLOADED, "busy")
                    stream._mark_rejected(rejection)
                    if other is not None:
                        with pytest.raises(EngineRequestError) as caught:
                            await asyncio.wait_for(other, timeout=1.0)
                        assert caught.value is rejection
                    else:
                        del stream, waiter
                        await asyncio.sleep(0)  # Drain callbacks scheduled by set_exception.
                        gc.collect()
                        assert future_ref() is None
            assert "Future exception was never retrieved" not in messages
        finally:
            loop.set_exception_handler(previous)

    asyncio.run(_run())
