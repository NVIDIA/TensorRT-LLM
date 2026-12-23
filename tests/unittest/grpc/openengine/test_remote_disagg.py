# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for OpenEngine Sidecar remote disaggregation."""

from __future__ import annotations

import base64
import time
from collections.abc import AsyncIterator, Sequence
from types import SimpleNamespace
from typing import cast

import pytest

grpc = pytest.importorskip(  # noqa: E402
    "grpc", reason='gRPC runtime not installed (pip install "grpcio>=1.73.1,<2")'
)
pytest.importorskip("grpc_health", reason="gRPC health runtime not installed")
from servicer_context import AbortError, FakeServicerContext  # noqa: E402

from tensorrt_llm.contracts.engine.v1 import bindings as engine_pb  # noqa: E402
from tensorrt_llm.disaggregated_params import (  # noqa: E402
    MIN_GLOBAL_ID,
    SIGNED_HANDOFF_OPAQUE_MAGIC,
    DisaggregatedParams,
    DisaggScheduleStyle,
)
from tensorrt_llm.executor.utils import EngineDeadError  # noqa: E402
from tensorrt_llm.grpc.openengine.bindings import (  # noqa: E402
    error_pb2,
    generation_pb2,
    lifecycle_pb2,
    server_pb2,
)
from tensorrt_llm.grpc.openengine.control import OpenEngineControlServicer  # noqa: E402
from tensorrt_llm.grpc.openengine.disagg import (  # noqa: E402
    disaggregated_params_from_request,
    prefill_ready_response,
)
from tensorrt_llm.grpc.openengine.metrics import OpenEngineMetrics, RequestMetrics  # noqa: E402
from tensorrt_llm.grpc.openengine.server import _kv_transfer_backend  # noqa: E402
from tensorrt_llm.grpc.openengine.servicer import OpenEngineInferenceServicer  # noqa: E402
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache  # noqa: E402
from tensorrt_llm.llmapi.engine_client.grpc.errors import (  # noqa: E402
    EngineRequestError,
    EngineUnavailableError,
    EngineUnsupportedError,
    EngineValidationError,
)

pytestmark = pytest.mark.cpu_only

_C = engine_pb.common_pb2


class _FakeTokenizer:
    def convert_ids_to_tokens(
        self, token_ids: Sequence[int], skip_special_tokens: bool = False
    ) -> list[str]:
        del skip_special_tokens
        return [f"t{tok}" for tok in token_ids]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(f"t{tok}" for tok in token_ids)


class _FakeResultHandle:
    def __init__(self, results: list[SimpleNamespace]) -> None:
        self._results = results
        self.aborted = False
        self.finished = False
        self.prompt_token_ids: list[int] = [1, 2]
        self.outputs: list[SimpleNamespace] = []
        self.cached_tokens = 0
        self.error = None

    async def __aiter__(self) -> AsyncIterator[SimpleNamespace]:
        for step in self._results:
            self.outputs = step.outputs
            self.finished = step.finished
            yield step

    def abort(self) -> None:
        self.aborted = True


class _FakeRemoteLlm:
    def __init__(
        self,
        caps: engine_pb.capabilities_pb2.Capabilities,
        results: list[SimpleNamespace] | None = None,
        *,
        submit_error: Exception | None = None,
        kv_load: dict[str, object] | None = None,
        enable_routing_load: bool = False,
    ) -> None:
        self.llm_id = "remote-oe-test"
        self.tokenizer = _FakeTokenizer()
        self.input_processor = SimpleNamespace()
        self.args = SimpleNamespace(
            guided_decoding_backend=None,
            kv_cache_config=None,
            cache_transceiver_config=None,
            mm_encoder_only=False,
            disable_mm_encoder=False,
            enable_attention_dp=False,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            context_parallel_size=1,
            max_seq_len=None,
            max_batch_size=None,
            max_num_tokens=None,
            reasoning_parser="",
            _enable_routing_load=enable_routing_load,
        )
        self._results = results or []
        self._submit_error = submit_error
        self.generate_kwargs: dict[str, object] | None = None
        self._executor = SimpleNamespace(
            is_external_grpc_engine=True,
            capabilities=CapabilityCache(caps),
            get_kv_cache_capacity=lambda: {"maxNumBlocks": 256, "tokensPerBlock": 64},
            get_kv_cache_load=lambda: (kv_load or {}),
            get_openengine_discovery=lambda: {},
        )

    def check_health(self) -> bool:
        return True

    def generate_async(self, *args: object, **kwargs: object) -> _FakeResultHandle:
        del args
        self.generate_kwargs = dict(kwargs)
        if self._submit_error is not None:
            raise self._submit_error
        return _FakeResultHandle(self._results)


def _remote_caps(
    *,
    phases: Sequence[int],
    transfer_backend: str = "nvlink_fabric",
    dp_size: int = 2,
    dp_targeting: bool = False,
    subagent_affinity: bool = True,
    conversation_id: bool = True,
    kv_events: bool = True,
) -> engine_pb.capabilities_pb2.Capabilities:
    caps = engine_pb.capabilities_pb2.Capabilities(
        parallel=engine_pb.capabilities_pb2.ParallelCapabilities(
            tp=2, pp=1, cp=1, attention_dp_enabled=dp_size > 1, attention_dp_size=dp_size
        ),
        model=engine_pb.capabilities_pb2.ModelCapabilities(
            max_seq_len=4096, max_batch_size=32, max_num_tokens=8192
        ),
    )
    caps.sched.dp_targeting = dp_targeting
    caps.sched.subagent_affinity = subagent_affinity
    caps.sched.conversation_id = conversation_id
    caps.kv.tokens_per_block = 64
    caps.kv.hash_algo = "v2_sha256_64"
    if kv_events:
        caps.kv.events.mode = engine_pb.capabilities_pb2.KV_EVENTS_MODE_PUSH
    if transfer_backend:
        caps.disagg.transfer_backend = transfer_backend
        caps.disagg.instance_id = "dsv4-p0"
        caps.disagg.phases.extend(phases)
        caps.disagg.schedule_styles.append(_C.SCHEDULE_STYLE_CONTEXT_FIRST)
    return caps


@pytest.mark.asyncio
async def test_remote_openengine_server_info_health_and_load_for_dsv4_disagg() -> None:
    # Mimics deepseek-engine (dsv4-serve-grpc): nvlink_fabric, internal DEP (dp_targeting=False),
    # single-phase CONTEXT_ONLY worker with GetLoad enabled.
    caps = _remote_caps(
        phases=[_C.PHASE_CONTEXT_ONLY],
        transfer_backend="nvlink_fabric",
        dp_size=2,
        dp_targeting=False,
    )
    load_snap: dict[str, object] = {
        "timestampUnixNanos": time.time_ns(),
        "usedKvBlocks": 40,
        "totalKvBlocks": 256,
        "runningRequests": 5,
        "queuedRequests": 3,
        "ranks": [
            {
                "rank": 0,
                "usedKvBlocks": 40,
                "totalKvBlocks": 256,
                "runningRequests": 5,
                "queuedRequests": 3,
            }
        ],
    }
    llm = _FakeRemoteLlm(caps, kv_load=load_snap, enable_routing_load=True)
    assert _kv_transfer_backend(llm) == "nvlink_fabric"

    class _DisagreeingFrontend:
        async def request(self, operation: str, **_kwargs: object) -> dict[str, object]:
            assert operation == "status"
            return {"count": 99, "ready": True, "stopping": False}

    inference = OpenEngineInferenceServicer(
        llm, model="deepseek-v4.1-flash", subagent_affinity_auth_key="secret"
    )
    control = OpenEngineControlServicer(
        llm,
        "deepseek-v4.1-flash",
        inference,
        frontend=_DisagreeingFrontend(),
        kv_transfer_backend=_kv_transfer_backend(llm),
    )

    info = await control.GetServerInfo(server_pb2.GetServerInfoRequest(), FakeServicerContext())
    assert info.engine_role == server_pb2.ENGINE_ROLE_PREFILL
    assert info.parallelism.data_parallel_size == 1  # routable_dp_size for internal DEP
    assert info.HasField("kv_connector")
    assert info.kv_connector.enabled is True
    assert info.kv_connector.transfer_backend == "nvlink_fabric"
    assert info.extra["trtllm_supports_subagent_affinity"] is True
    assert info.extra["trtllm_kv_event_hash_algo"] == "v2_sha256_64"

    # Single-phase remote worker skips aggregated inference probe cleanly.
    health = await control.Health(
        lifecycle_pb2.HealthRequest(include_inference_probe=True), FakeServicerContext()
    )
    assert health.state == lifecycle_pb2.HEALTH_STATE_READY
    checks = {c.name: c for c in health.checks}
    assert checks["kv_connector"].message == "nvlink_fabric"
    assert "not applicable" in checks["inference_probe"].message

    agg_load = await control.GetLoad(
        server_pb2.GetLoadRequest(include_per_rank=False), FakeServicerContext()
    )
    assert agg_load.running_requests == 5
    assert agg_load.queued_requests == 3
    assert list(agg_load.ranks) == []

    load = await control.GetLoad(
        server_pb2.GetLoadRequest(include_per_rank=True), FakeServicerContext()
    )
    assert load.used_kv_blocks == 40
    assert load.total_kv_blocks == 256
    # Remote GetLoad uses engine snapshot counts (running=5, queued=3), not frontend count (99).
    assert load.running_requests == 5
    assert load.queued_requests == 3
    assert len(load.ranks) == 1
    assert load.ranks[0].used_kv_blocks == 40
    assert load.ranks[0].running_requests == 5
    assert load.ranks[0].queued_requests == 3

    # Multi-rank remote GetLoad populates per-rank running_requests and queued_requests.
    dp_caps = _remote_caps(
        phases=[_C.PHASE_CONTEXT_ONLY],
        transfer_backend="nvlink_fabric",
        dp_size=2,
        dp_targeting=True,
    )
    dp_snap: dict[str, object] = {
        "timestampUnixNanos": time.time_ns(),
        "usedKvBlocks": 40,
        "totalKvBlocks": 256,
        "runningRequests": 7,
        "queuedRequests": 6,
        "ranks": [
            {
                "rank": 0,
                "usedKvBlocks": 15,
                "totalKvBlocks": 128,
                "runningRequests": 3,
                "queuedRequests": 2,
            },
            {
                "rank": 1,
                "usedKvBlocks": 25,
                "totalKvBlocks": 128,
                "runningRequests": 4,
                "queuedRequests": 4,
            },
        ],
    }
    dp_llm = _FakeRemoteLlm(dp_caps, kv_load=dp_snap, enable_routing_load=True)
    dp_inf = OpenEngineInferenceServicer(dp_llm, model="deepseek-v4.1-flash")
    dp_ctrl = OpenEngineControlServicer(
        dp_llm, "deepseek-v4.1-flash", dp_inf, frontend=_DisagreeingFrontend()
    )
    dp_load = await dp_ctrl.GetLoad(
        server_pb2.GetLoadRequest(include_per_rank=True), FakeServicerContext()
    )
    assert dp_load.running_requests == 7
    assert dp_load.queued_requests == 6
    assert [
        (r.data_parallel_rank, r.running_requests, r.queued_requests) for r in dp_load.ranks
    ] == [
        (0, 3, 2),
        (1, 4, 4),
    ]

    # Subagent affinity requires both sched.subagent_affinity and sched.conversation_id.
    import hashlib
    import hmac
    import json

    def _signed_subagent_req() -> tuple[generation_pb2.GenerateRequest, FakeServicerContext]:
        req = generation_pb2.GenerateRequest(
            request_id="sub-1", model="deepseek-v4.1-flash", prompt="hi"
        )
        req.extra.update({"conversation_id": "child-1", "request_type": "context_only"})
        payload = {
            "purpose": "x-trtllm-subagent-affinity-id",
            "model": "deepseek-v4.1-flash",
            "request_id": "sub-1",
            "conversation_id": "child-1",
            "subagent_affinity_id": "parent-1",
            "request_type": "context_only",
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
        sig = "sha256=" + hmac.new(b"secret", encoded, hashlib.sha256).hexdigest()
        ctx = FakeServicerContext(
            metadata=(
                ("x-trtllm-subagent-affinity-id", "parent-1"),
                ("x-trtllm-subagent-affinity-auth", sig),
            )
        )
        return req, ctx

    req_ok, ctx_ok = _signed_subagent_req()
    _ = [r async for r in inference.Generate(req_ok, ctx_ok)]
    assert llm.generate_kwargs is not None
    assert llm.generate_kwargs["scheduling_params"].subagent_affinity_id == "parent-1"

    # Dropping sched.conversation_id withdraws advertised support and rejects with UNIMPLEMENTED.
    llm._executor.capabilities.update(
        _remote_caps(
            phases=[_C.PHASE_CONTEXT_ONLY],
            transfer_backend="nvlink_fabric",
            subagent_affinity=True,
            conversation_id=False,
        )
    )
    info_no_conv = await control.GetServerInfo(
        server_pb2.GetServerInfoRequest(), FakeServicerContext()
    )
    assert info_no_conv.extra["trtllm_supports_subagent_affinity"] is False
    req_bad, ctx_bad = _signed_subagent_req()
    with pytest.raises(AbortError) as sub_err:
        async for _ in inference.Generate(req_bad, ctx_bad):
            pass
    assert sub_err.value.code == grpc.StatusCode.UNIMPLEMENTED
    assert "sched.conversation_id" in sub_err.value.details

    # Remote engine listing phases with empty transfer_backend must NOT skip the health probe.
    bad_disagg_caps = _remote_caps(phases=[], transfer_backend="")
    bad_disagg_caps.disagg.phases.append(_C.PHASE_CONTEXT_ONLY)
    bad_disagg_llm = _FakeRemoteLlm(
        bad_disagg_caps,
        submit_error=EngineRequestError(int(_C.ERROR_CODE_PHASE_NOT_SUPPORTED), "no backend"),
    )
    bad_inf = OpenEngineInferenceServicer(bad_disagg_llm, model="m")
    bad_ctrl = OpenEngineControlServicer(bad_disagg_llm, "m", bad_inf)
    bad_health = await bad_ctrl.Health(
        lifecycle_pb2.HealthRequest(include_inference_probe=True), FakeServicerContext()
    )
    assert bad_health.state == lifecycle_pb2.HEALTH_STATE_DEGRADED
    assert bad_disagg_llm.generate_kwargs is not None
    probe_checks = [c for c in bad_health.checks if c.name == "inference_probe"]
    assert len(probe_checks) == 1
    assert "no backend" in probe_checks[0].message


@pytest.mark.asyncio
async def test_remote_openengine_paired_prefill_ready_to_generation_only_roundtrip() -> None:
    signed_opaque = SIGNED_HANDOFF_OPAQUE_MAGIC + b"raw-signed-handoff-bytes"
    ctx_out_params = DisaggregatedParams(
        request_type="context_only",
        ctx_request_id=777,
        disagg_request_id=9001,
        ctx_info_endpoint="nvlink_fabric://rank0-group0",
        opaque_state=signed_opaque,
        first_gen_tokens=[42],
        draft_tokens=[43, 44],
        ctx_dp_rank=0,
        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
        remote_tail_start=128,
    )
    ctx_step = SimpleNamespace(
        finished=True,
        prompt_token_ids=[1, 2],
        cached_tokens=0,
        error=None,
        outputs=[
            SimpleNamespace(
                index=0,
                token_ids=[42],
                text="t42",
                finish_reason="length",
                stop_reason=None,
                logprobs=None,
                prompt_logprobs=None,
                disaggregated_params=ctx_out_params,
            )
        ],
    )
    p_llm = _FakeRemoteLlm(
        _remote_caps(phases=[_C.PHASE_CONTEXT_ONLY], transfer_backend="nvlink_fabric"),
        results=[ctx_step],
    )
    p_servicer = OpenEngineInferenceServicer(p_llm, model="deepseek-v4.1-flash")

    p_req = generation_pb2.GenerateRequest(
        request_id="p-req-1", model="deepseek-v4.1-flash", prompt="hello"
    )
    p_req.extra.update({"request_type": "context_only"})
    p_responses = [resp async for resp in p_servicer.Generate(p_req, FakeServicerContext())]
    ready_resps = [r for r in p_responses if r.WhichOneof("event") == "prefill_ready"]
    assert len(ready_resps) == 1
    kv_session = ready_resps[0].prefill_ready.kv_session
    assert kv_session.session_id == "777"
    assert kv_session.transfer_backend == "nvlink_fabric"

    # Forward KvSessionRef verbatim into remote GENERATION_ONLY OpenEngine sidecar.
    gen_step = SimpleNamespace(
        finished=True,
        prompt_token_ids=[1, 2],
        cached_tokens=0,
        error=None,
        outputs=[
            SimpleNamespace(
                index=0,
                token_ids=[42, 45],
                text="t42t45",
                finish_reason="stop",
                stop_reason=None,
                logprobs=None,
                prompt_logprobs=None,
                disaggregated_params=None,
            )
        ],
    )
    d_llm = _FakeRemoteLlm(
        _remote_caps(phases=[_C.PHASE_GENERATION_ONLY], transfer_backend="nvlink_fabric"),
        results=[gen_step],
    )
    d_servicer = OpenEngineInferenceServicer(d_llm, model="deepseek-v4.1-flash")
    d_control = OpenEngineControlServicer(
        d_llm, "deepseek-v4.1-flash", d_servicer, kv_transfer_backend=_kv_transfer_backend(d_llm)
    )
    d_info = await d_control.GetServerInfo(server_pb2.GetServerInfoRequest(), FakeServicerContext())
    assert d_info.engine_role == server_pb2.ENGINE_ROLE_DECODE
    assert d_info.kv_connector.transfer_backend == "nvlink_fabric"

    d_req = generation_pb2.GenerateRequest(
        request_id="d-req-1", model="deepseek-v4.1-flash", prompt="hello"
    )
    d_req.kv.session.CopyFrom(kv_session)
    d_responses = [resp async for resp in d_servicer.Generate(d_req, FakeServicerContext())]
    assert any(r.WhichOneof("event") == "finished" for r in d_responses)
    assert d_llm.generate_kwargs is not None
    passed_disagg = d_llm.generate_kwargs["disaggregated_params"]
    assert isinstance(passed_disagg, DisaggregatedParams)
    assert passed_disagg.request_type == "generation_only"
    assert passed_disagg.ctx_request_id == 777
    assert passed_disagg.disagg_request_id == 9001
    assert passed_disagg.opaque_state == signed_opaque
    assert passed_disagg.ctx_info_endpoint == "nvlink_fabric://rank0-group0"
    assert passed_disagg.ctx_dp_rank == 0
    assert passed_disagg.remote_tail_start == 128
    assert passed_disagg.draft_tokens == [43, 44]


@pytest.mark.asyncio
async def test_remote_openengine_rejects_mismatched_phase_and_non_disagg() -> None:
    # Context-only remote engine rejects generation_only and aggregated requests.
    ctx_only_llm = _FakeRemoteLlm(
        _remote_caps(phases=[_C.PHASE_CONTEXT_ONLY], transfer_backend="nvlink_fabric")
    )
    ctx_servicer = OpenEngineInferenceServicer(ctx_only_llm, model="m")

    agg_req = generation_pb2.GenerateRequest(request_id="agg-1", model="m", prompt="hi")
    with pytest.raises(AbortError) as agg_err:
        async for _ in ctx_servicer.Generate(agg_req, FakeServicerContext()):
            pass
    assert agg_err.value.code == grpc.StatusCode.UNIMPLEMENTED

    gen_req = generation_pb2.GenerateRequest(request_id="gen-1", model="m", prompt="hi")
    gen_req.kv.session.session_id = "12"
    gen_req.kv.session.attributes_struct.update(
        {"opaque_state": base64.b64encode(SIGNED_HANDOFF_OPAQUE_MAGIC + b"x").decode("ascii")}
    )
    with pytest.raises(AbortError) as gen_err:
        async for _ in ctx_servicer.Generate(gen_req, FakeServicerContext()):
            pass
    assert gen_err.value.code == grpc.StatusCode.UNIMPLEMENTED

    # Non-disagg remote engine leaves kv_connector unset and rejects context_only.
    non_disagg_llm = _FakeRemoteLlm(_remote_caps(phases=[], transfer_backend=""))
    assert _kv_transfer_backend(non_disagg_llm) == ""
    non_disagg_servicer = OpenEngineInferenceServicer(non_disagg_llm, model="m")
    non_disagg_ctrl = OpenEngineControlServicer(non_disagg_llm, "m", non_disagg_servicer)
    info = await non_disagg_ctrl.GetServerInfo(
        server_pb2.GetServerInfoRequest(), FakeServicerContext()
    )
    assert not info.HasField("kv_connector")

    ctx_req = generation_pb2.GenerateRequest(request_id="ctx-1", model="m", prompt="hi")
    ctx_req.extra.update({"request_type": "context_only"})
    with pytest.raises(AbortError) as ctx_err:
        async for _ in non_disagg_servicer.Generate(ctx_req, FakeServicerContext()):
            pass
    assert ctx_err.value.code == grpc.StatusCode.UNIMPLEMENTED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("submit_error", "expected_code"),
    [
        (EngineUnsupportedError("feature off"), grpc.StatusCode.UNIMPLEMENTED),
        (
            EngineValidationError("wrong phase", code=int(_C.ERROR_CODE_PHASE_NOT_SUPPORTED)),
            grpc.StatusCode.UNIMPLEMENTED,
        ),
        (EngineUnavailableError("engine down"), grpc.StatusCode.UNAVAILABLE),
        (EngineDeadError(RuntimeError("engine died")), grpc.StatusCode.INTERNAL),
        (
            EngineRequestError(int(_C.ERROR_CODE_HANDOFF_INVALID), "bad handoff"),
            grpc.StatusCode.INVALID_ARGUMENT,
        ),
        (
            EngineRequestError(int(_C.ERROR_CODE_HANDOFF_NOT_FOUND), "missing handoff"),
            grpc.StatusCode.FAILED_PRECONDITION,
        ),
    ],
)
async def test_remote_openengine_maps_remote_engine_client_errors(
    submit_error: Exception, expected_code: grpc.StatusCode
) -> None:
    llm = _FakeRemoteLlm(
        _remote_caps(phases=[_C.PHASE_CONTEXT_ONLY], transfer_backend="nvlink_fabric"),
        submit_error=submit_error,
    )
    servicer = OpenEngineInferenceServicer(llm, model="m")
    req = generation_pb2.GenerateRequest(request_id="err-1", model="m", prompt="hi")
    req.extra.update({"request_type": "context_only"})
    with pytest.raises(AbortError) as err:
        async for _ in servicer.Generate(req, FakeServicerContext()):
            pass
    assert err.value.code == expected_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phase", "request_type", "err_code", "expected_oe_code", "expected_retryable"),
    [
        (
            int(_C.PHASE_CONTEXT_ONLY),
            "context_only",
            int(_C.ERROR_CODE_HANDOFF_NOT_FOUND),
            error_pb2.ERROR_CODE_KV_SESSION_NOT_FOUND,
            False,
        ),
        (
            int(_C.PHASE_CONTEXT_ONLY),
            "context_only",
            int(_C.ERROR_CODE_KV_TRANSFER_FAILED),
            error_pb2.ERROR_CODE_KV_TRANSFER_FAILED,
            True,
        ),
        (
            int(_C.PHASE_GENERATION_ONLY),
            "generation_only",
            int(_C.ERROR_CODE_KV_TRANSFER_FAILED),
            error_pb2.ERROR_CODE_KV_TRANSFER_FAILED,
            False,
        ),
        (
            int(_C.PHASE_GENERATION_ONLY),
            "generation_only",
            int(_C.ERROR_CODE_ENGINE_DEAD),
            error_pb2.ERROR_CODE_OVERLOADED,
            False,
        ),
        (
            int(_C.PHASE_AGGREGATED),
            None,
            int(_C.ERROR_CODE_ENGINE_DEAD),
            error_pb2.ERROR_CODE_OVERLOADED,
            True,
        ),
        (
            int(_C.PHASE_AGGREGATED),
            None,
            int(_C.ERROR_CODE_SLOW_CONSUMER),
            error_pb2.ERROR_CODE_OVERLOADED,
            True,
        ),
    ],
)
async def test_remote_openengine_maps_streaming_engine_errors(
    phase: int,
    request_type: str | None,
    err_code: int,
    expected_oe_code: int,
    expected_retryable: bool,
) -> None:
    from tensorrt_llm.llmapi.engine_client.grpc.session import retry_scope_for_phase

    class _FailingStream:
        prompt_token_ids = [1, 2]
        outputs: list[object] = []
        cached_tokens = 0

        def __aiter__(self) -> AsyncIterator[object]:
            return self

        async def __anext__(self) -> object:
            raise EngineRequestError(
                err_code,
                "stream failure",
                retry_scope=retry_scope_for_phase(phase),
            )

        def abort(self) -> None:
            pass

    llm = _FakeRemoteLlm(
        _remote_caps(
            phases=[_C.PHASE_CONTEXT_ONLY, _C.PHASE_GENERATION_ONLY, _C.PHASE_AGGREGATED],
            transfer_backend="nvlink_fabric",
        )
    )
    llm.generate_async = lambda **kwargs: _FailingStream()  # type: ignore[method-assign]
    servicer = OpenEngineInferenceServicer(llm, model="m")
    req = generation_pb2.GenerateRequest(request_id="stream-err", model="m", prompt="hi")
    if request_type == "context_only":
        req.extra.update({"request_type": "context_only"})
    elif request_type == "generation_only":
        req.kv.session.session_id = "12"
        req.kv.session.attributes_struct.update(
            {
                "ctx_info_endpoint": "nvlink_fabric://rank0",
                "opaque_state": base64.b64encode(SIGNED_HANDOFF_OPAQUE_MAGIC + b"payload").decode(
                    "ascii"
                ),
            }
        )
    responses = [resp async for resp in servicer.Generate(req, FakeServicerContext())]
    assert len(responses) == 1
    assert responses[0].WhichOneof("event") == "error"
    assert responses[0].error.code == expected_oe_code
    assert responses[0].error.retryable is expected_retryable


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("err_code", "expected_grpc_status", "expected_outcome"),
    [
        (int(_C.ERROR_CODE_CONTEXT_TOO_LONG), grpc.StatusCode.INVALID_ARGUMENT, "rejected"),
        (int(_C.ERROR_CODE_HANDOFF_INVALID), grpc.StatusCode.INVALID_ARGUMENT, "rejected"),
        (int(_C.ERROR_CODE_PEER_INCOMPATIBLE), grpc.StatusCode.INTERNAL, "engine_error"),
    ],
)
async def test_remote_openengine_aborts_unaccepted_submit_ack_rejections(
    err_code: int,
    expected_grpc_status: grpc.StatusCode,
    expected_outcome: str,
) -> None:
    class _UnacceptedStream:
        prompt_token_ids = [1, 2]
        outputs: list[object] = []
        cached_tokens = 0

        def __aiter__(self) -> AsyncIterator[object]:
            return self

        async def __anext__(self) -> object:
            raise EngineRequestError(err_code, "rejected before accept", accepted=False)

        def abort(self) -> None:
            pass

    outcomes: list[tuple[str, str]] = []

    class _FakeMetrics:
        def start_request(self) -> RequestMetrics:
            return RequestMetrics(cast(OpenEngineMetrics, self))

        def record_outcome(self, phase: str, outcome: str) -> None:
            outcomes.append((phase, outcome))

    llm = _FakeRemoteLlm(
        _remote_caps(phases=[_C.PHASE_CONTEXT_ONLY], transfer_backend="nvlink_fabric")
    )
    llm.generate_async = lambda **kwargs: _UnacceptedStream()  # type: ignore[method-assign]
    servicer = OpenEngineInferenceServicer(
        llm, model="m", metrics=cast(OpenEngineMetrics, _FakeMetrics())
    )
    req = generation_pb2.GenerateRequest(request_id="unaccepted-1", model="m", prompt="hi")
    req.extra.update({"request_type": "context_only"})
    responses: list[object] = []
    with pytest.raises(AbortError) as err:
        async for resp in servicer.Generate(req, FakeServicerContext()):
            responses.append(resp)
    assert responses == []
    assert err.value.code == expected_grpc_status
    assert outcomes == [("prefill", expected_outcome)]


def test_openengine_disagg_extra_schedule_style_and_early_stop_metrics() -> None:
    global_id_63 = (1 << 62) + 555
    req = generation_pb2.GenerateRequest(request_id="gf-1", model="m", prompt="hi")
    req.extra.update(
        {
            "request_type": "context_only",
            "disagg_request_id": str(global_id_63),
            "schedule_style": int(DisaggScheduleStyle.GENERATION_FIRST),
        }
    )
    params = disaggregated_params_from_request(req)
    assert params is not None
    assert params.disagg_request_id == global_id_63
    assert params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST

    # Reject local-range IDs (< MIN_GLOBAL_ID) and lossy float64 IDs (>= 2**53).
    boundary_id = (1 << 53) + 1
    for bad_id in (
        555,
        MIN_GLOBAL_ID - 1,
        float(1 << 53),
        float(boundary_id),
        float(global_id_63),
        "-123",
    ):
        bad_id_req = generation_pb2.GenerateRequest(request_id="bad-id", model="m", prompt="hi")
        bad_id_req.extra.update({"request_type": "context_only", "disagg_request_id": bad_id})
        with pytest.raises(ValueError, match="disagg_request_id"):
            disaggregated_params_from_request(bad_id_req)

    # Decimal-string representation at/above 2**53 is lossless and accepted.
    str_boundary_req = generation_pb2.GenerateRequest(
        request_id="str-boundary", model="m", prompt="hi"
    )
    str_boundary_req.extra.update(
        {"request_type": "context_only", "disagg_request_id": str(boundary_id)}
    )
    decoded_boundary = disaggregated_params_from_request(str_boundary_req)
    assert decoded_boundary is not None
    assert decoded_boundary.disagg_request_id == boundary_id

    # Local mode rejects non-host:port endpoint even with SignedHandoff magic; remote accepts it.
    signed_req = generation_pb2.GenerateRequest(request_id="signed-ep", model="m", prompt="hi")
    signed_req.kv.session.session_id = "12"
    signed_req.kv.session.attributes_struct.update(
        {
            "ctx_info_endpoint": "nvlink_fabric://no-port",
            "opaque_state": base64.b64encode(SIGNED_HANDOFF_OPAQUE_MAGIC + b"payload").decode(
                "ascii"
            ),
        }
    )
    with pytest.raises(ValueError, match="not a usable address"):
        disaggregated_params_from_request(signed_req, is_remote=False)
    decoded_remote = disaggregated_params_from_request(signed_req, is_remote=True)
    assert decoded_remote is not None
    assert decoded_remote.ctx_info_endpoint == "nvlink_fabric://no-port"

    # Native (non-SignedHandoff) kv.session still rejects non-host:port endpoint in remote mode.
    bad_req = generation_pb2.GenerateRequest(request_id="bad-ep", model="m", prompt="hi")
    bad_req.kv.session.session_id = "12"
    bad_req.kv.session.attributes_struct.update(
        {"ctx_info_endpoint": "nvlink_fabric://no-port", "opaque_state": "AQ=="}
    )
    with pytest.raises(ValueError, match="not a usable address"):
        disaggregated_params_from_request(bad_req, is_remote=True)

    # Reject remote_tail_start above uint32 max.
    bad_tail = generation_pb2.GenerateRequest(request_id="bad-tail", model="m", prompt="hi")
    bad_tail.kv.session.session_id = "12"
    bad_tail.kv.session.attributes_struct.update(
        {"opaque_state": "AQ==", "remote_tail_start": 1 << 32}
    )
    with pytest.raises(ValueError, match="remote_tail_start"):
        disaggregated_params_from_request(bad_tail)

    # Round-trip prefill_ready_response preserves remote_tail_start.
    ready = prefill_ready_response(
        "r1",
        DisaggregatedParams(
            request_type="context_only",
            ctx_request_id=9,
            disagg_request_id=10,
            opaque_state=SIGNED_HANDOFF_OPAQUE_MAGIC + b"abc",
            remote_tail_start=64,
        ),
        transfer_backend="nvlink_fabric",
    )
    req_d = generation_pb2.GenerateRequest(request_id="r2", model="m", prompt="hi")
    req_d.kv.session.CopyFrom(ready.prefill_ready.kv_session)
    decoded = disaggregated_params_from_request(req_d)
    assert decoded is not None and decoded.remote_tail_start == 64

    # Early-stop prefill (finish_reason="stop", no handoff) completes cleanly instead of ENGINE_ERROR.
    recorded: list[object] = []
    fake_metrics = cast(
        OpenEngineMetrics,
        SimpleNamespace(
            record_result=lambda r: recorded.append(r),
            record_rpc=lambda *a, **kw: None,
        ),
    )
    rm = RequestMetrics(fake_metrics, phase="prefill")
    rm.accepted()
    early_stop_result = SimpleNamespace(outputs=[SimpleNamespace(finish_reason="stop")])
    rm.complete(early_stop_result, handoff_ready=False)
    assert rm._outcome.value == "completed"
    # Missing handoff with finish_reason="length" still records ENGINE_ERROR.
    rm_err = RequestMetrics(fake_metrics, phase="prefill")
    rm_err.accepted()
    missing_ho_result = SimpleNamespace(outputs=[SimpleNamespace(finish_reason="length")])
    rm_err.complete(missing_ho_result, handoff_ready=False)
    assert rm_err._outcome.value == "engine_error"


@pytest.mark.asyncio
async def test_openengine_generation_only_strict_attr_validation_and_dp_unavailable() -> None:
    from google.protobuf import struct_pb2

    from tensorrt_llm.grpc.openengine.control import _remote_snapshot_count
    from tensorrt_llm.grpc.openengine.disagg import disaggregated_params_from_request

    # 1. generation_only attributes_struct accepts lossless 63-bit string IDs and small ints.
    ok_req = generation_pb2.GenerateRequest(request_id="gen-ok", model="m", prompt="hi")
    ok_req.kv.session.session_id = "12"
    large_id = (1 << 62) + 77
    ok_req.kv.session.attributes_struct.update(
        {
            "opaque_state": "AQ==",
            "disagg_request_id": str(large_id),
            "ctx_dp_rank": 0,
            "schedule_style": int(DisaggScheduleStyle.CONTEXT_FIRST),
        }
    )
    decoded_ok = disaggregated_params_from_request(ok_req)
    assert decoded_ok is not None
    assert decoded_ok.disagg_request_id == large_id
    assert decoded_ok.ctx_dp_rank == 0
    assert decoded_ok.schedule_style == DisaggScheduleStyle.CONTEXT_FIRST

    # 2. Reject lossy float64 (>= 2^53), bool, negative, and null/non-scalar Struct values with
    # ValueError (mapped to INVALID_ARGUMENT rather than uncaught TypeError -> UNKNOWN).
    for field_name, bad_val in (
        ("disagg_request_id", 12.5),
        ("disagg_request_id", float(1 << 54)),
        ("disagg_request_id", True),
        ("disagg_request_id", -1),
        ("disagg_request_id", "9" * 30),
        ("ctx_dp_rank", 0.5),
        ("ctx_dp_rank", None),
        ("ctx_dp_rank", True),
        ("ctx_dp_rank", -1),
        ("ctx_dp_rank", 1 << 31),
        ("ctx_dp_rank", float(1 << 54)),
        ("ctx_dp_rank", 1e308),
        ("ctx_dp_rank", [0]),
        ("schedule_style", 0.5),
        ("schedule_style", True),
        ("schedule_style", "context_first"),
    ):
        bad_req = generation_pb2.GenerateRequest(request_id="gen-bad", model="m", prompt="hi")
        bad_req.kv.session.session_id = "12"
        struct_val = struct_pb2.Struct()
        struct_val.update({"opaque_state": "AQ==", field_name: bad_val})
        bad_req.kv.session.attributes_struct.CopyFrom(struct_val)
        with pytest.raises(ValueError, match=field_name):
            disaggregated_params_from_request(bad_req)

    # Float disagg_request_id error retains the decimal-string encoding hint.
    float_id_req = generation_pb2.GenerateRequest(request_id="gen-float-id", model="m", prompt="hi")
    float_id_req.kv.session.session_id = "12"
    float_id_req.kv.session.attributes_struct.update(
        {"opaque_state": "AQ==", "disagg_request_id": float(1 << 54)}
    )
    with pytest.raises(ValueError, match="decimal string"):
        disaggregated_params_from_request(float_id_req)

    # Huge invalid strings and containers are summarized in O(1) without reflecting payload bytes.
    for huge_val, expected_fragment in (
        ("x" * 4096, "len=4096"),
        (["\x00" * 4096], "list(len=1)"),
        ({"blob": "\x00" * 4096}, "dict(len=1)"),
    ):
        huge_req = generation_pb2.GenerateRequest(request_id="gen-huge", model="m", prompt="hi")
        huge_req.kv.session.session_id = "12"
        huge_req.kv.session.attributes_struct.update(
            {"opaque_state": "AQ==", "ctx_dp_rank": huge_val}
        )
        with pytest.raises(ValueError, match="ctx_dp_rank") as huge_exc:
            disaggregated_params_from_request(huge_req)
        err_text = str(huge_exc.value)
        assert len(err_text) < 256
        assert expected_fragment in err_text

    # Native uint32 kv.session.dp_rank fallback also enforces signed int32 upper bound.
    bad_dp_req = generation_pb2.GenerateRequest(request_id="gen-bad-dp", model="m", prompt="hi")
    bad_dp_req.kv.session.session_id = "12"
    bad_dp_req.kv.session.dp_rank = 1 << 31
    bad_dp_req.kv.session.attributes_struct.update({"opaque_state": "AQ=="})
    with pytest.raises(ValueError, match="kv.session.dp_rank"):
        disaggregated_params_from_request(bad_dp_req)

    # 3. _remote_snapshot_count prefers top-level, falls back to rank sum, clamps uint32, and
    # returns None when any rank omits the field.
    assert (
        _remote_snapshot_count({"runningRequests": 5}, [{"runningRequests": 2}], "runningRequests")
        == 5
    )
    assert (
        _remote_snapshot_count(
            {}, [{"runningRequests": 2}, {"runningRequests": 3}], "runningRequests"
        )
        == 5
    )
    assert _remote_snapshot_count({}, [{"runningRequests": 2}, {}], "runningRequests") is None

    # 4. GetServerInfo returns UNAVAILABLE when multi-DP remote engine reports empty ranks=[].
    caps = _remote_caps(
        phases=[_C.PHASE_GENERATION_ONLY],
        transfer_backend="nixl",
        dp_size=2,
        dp_targeting=True,
    )
    remote_llm = _FakeRemoteLlm(
        caps,
        kv_load={
            "timestampUnixNanos": time.time_ns(),
            "usedKvBlocks": 10,
            "totalKvBlocks": 64,
            "runningRequests": 1,
            "queuedRequests": 0,
            "ranks": [],
        },
        enable_routing_load=True,
    )
    inference = OpenEngineInferenceServicer(remote_llm, model="m")
    control = OpenEngineControlServicer(
        remote_llm,
        "m",
        inference,
        kv_transfer_backend=_kv_transfer_backend(remote_llm),
    )
    ctx = FakeServicerContext()
    with pytest.raises(AbortError) as exc_info:
        await control.GetServerInfo(server_pb2.GetServerInfoRequest(), ctx)
    assert exc_info.value.code == grpc.StatusCode.UNAVAILABLE
    assert "Per-rank KV capacity is unavailable" in exc_info.value.details

    with pytest.raises(AbortError) as load_exc_info:
        await control.GetLoad(server_pb2.GetLoadRequest(), FakeServicerContext())
    assert load_exc_info.value.code == grpc.StatusCode.UNAVAILABLE
    assert "per-rank load rows are unavailable" in load_exc_info.value.details
