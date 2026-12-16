# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the OpenEngine Control service."""

from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

grpc = pytest.importorskip(  # noqa: E402
    "grpc", reason='gRPC runtime not installed (pip install "grpcio>=1.73.1,<2")'
)
pytest.importorskip("grpc_health", reason="gRPC health runtime not installed")
from servicer_context import AbortError, FakeServicerContext  # noqa: E402

from tensorrt_llm.grpc.openengine.bindings import (  # noqa: E402
    generation_pb2,
    kv_pb2,
    lifecycle_pb2,
    lora_pb2,
    model_pb2,
    server_pb2,
)
from tensorrt_llm.grpc.openengine.capabilities import (  # noqa: E402
    MediaCapabilities,
    openengine_guides,
    remote_engine_capabilities,
    resolve_engine_facts,
    supports_image_routing,
)
from tensorrt_llm.grpc.openengine.control import OpenEngineControlServicer  # noqa: E402
from tensorrt_llm.grpc.openengine.servicer import OpenEngineInferenceServicer  # noqa: E402
from tensorrt_llm.llmapi import KVEventsConfig  # noqa: E402

# Runs on the CPU stage: the engine is stubbed, so nothing here needs a GPU.
pytestmark = pytest.mark.cpu_only

MODEL = "test-model"


@pytest.mark.parametrize("model_type", ["qwen3_vl", "qwen2_vl", "text"])
@pytest.mark.parametrize("enabled", [False, True, "auto"])
@pytest.mark.parametrize(
    "block_reuse,events_enabled,publisher",
    [(True, True, "zmq"), (False, True, "zmq"), (True, False, "zmq"), (True, True, "null")],
)
def test_image_routing_capability_requires_streaming_v2_and_validated_model(
    model_type, enabled, block_reuse, events_enabled, publisher
):
    llm = SimpleNamespace(
        input_processor=SimpleNamespace(config=SimpleNamespace(model_type=model_type)),
        args=SimpleNamespace(
            kv_cache_config=SimpleNamespace(
                use_kv_cache_manager_v2=enabled,
                enable_block_reuse=block_reuse,
                kv_events_config=SimpleNamespace(
                    enable_kv_cache_events=events_enabled, publisher=publisher
                ),
            )
        ),
    )
    expected = (
        enabled is True
        and model_type == "qwen3_vl"
        and block_reuse
        and events_enabled
        and publisher == "zmq"
    )
    assert supports_image_routing(llm, {"image"}) is expected
    assert not supports_image_routing(llm, set())
    llm.args.cache_transceiver_config = object()
    assert not supports_image_routing(llm, {"image"})


class _FakeHandle:
    aresult: Callable[[], Awaitable[None]]

    def __init__(self, fail: bool = False) -> None:
        self.aborted = False
        self._fail = fail

    def abort(self) -> None:
        if self._fail:
            raise RuntimeError("engine refused the abort")
        self.aborted = True


def _inference(active: dict | None = None) -> OpenEngineInferenceServicer:
    """A real inference servicer with a seeded in-flight table.

    Control is deliberately given the production servicer rather than a stand-in,
    so `active_request_count` / `abort_request_by_id` / `abort_all_requests` are
    the code actually under test -- a duplicate would pass by construction and
    would not catch a regression in the real methods.
    """
    servicer = OpenEngineInferenceServicer(_llm(), MODEL)
    servicer._active_requests.update(active or {})
    return servicer


def _llm(**overrides):
    args = SimpleNamespace(
        max_seq_len=4096,
        max_batch_size=16,
        max_num_tokens=8192,
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        enable_lora=False,
        guided_decoding_backend="xgrammar",
        max_beam_width=1,
        reasoning_parser=None,
        kv_cache_config=SimpleNamespace(tokens_per_block=32),
        _enable_routing_load=overrides.get("_enable_routing_load", "_kv_load" in overrides),
    )
    for key, value in overrides.items():
        if key.startswith("_"):
            continue
        setattr(args, key, value)
    shutdown = overrides.get("_executor_shutdown", False)
    unhealthy = overrides.get("_executor_unhealthy", False)
    executor = SimpleNamespace(
        is_shutdown=lambda: shutdown,
        check_health=lambda: not (shutdown or unhealthy),
        get_kv_cache_capacity=lambda: overrides.get("_kv_capacity", {}),
        get_openengine_discovery=lambda: overrides.get("_openengine_discovery", {}),
        get_kv_cache_load=lambda: overrides.get("_kv_load", {}),
    )
    return SimpleNamespace(
        args=args,
        llm_id="instance-1",
        tokenizer=overrides.get("_tokenizer", object()),
        input_processor=SimpleNamespace(
            supports_token_ids_input=overrides.get("_supports_token_ids_input", True)
        ),
        _executor=executor,
        _check_health=lambda: executor.check_health(),
    )


def _servicer(inference=None, kv_transfer_backend="NIXL", **overrides):
    return OpenEngineControlServicer(
        _llm(**overrides),
        MODEL,
        inference if inference is not None else _inference(),
        kv_transfer_backend=kv_transfer_backend,
    )


@pytest.mark.asyncio
async def test_server_info_reports_identity_parallelism_and_capacity():
    info = await _servicer(_kv_capacity={"maxNumBlocks": 100}).GetServerInfo(
        server_pb2.GetServerInfoRequest(), FakeServicerContext()
    )

    assert info.engine_name == "tensorrt_llm"
    assert info.instance_id == "instance-1"
    assert info.supported_models == [MODEL]
    assert info.schema_revision > 0
    assert info.parallelism.tensor_parallel_size == 2
    assert info.capacity.max_running_requests == 16
    assert info.capacity.max_batched_tokens == 8192
    assert info.capacity.kv_block_size == 32
    assert info.capacity.total_kv_blocks == 100
    assert info.kv_connector.enabled is True
    assert info.kv_connector.transfer_backend == "NIXL"
    # Abort(kv_session) is UNIMPLEMENTED, so cleanup must not be advertised: a
    # router that believed it would drop a prefill whose blocks stay pinned.
    assert info.kv_connector.supports_abort_cleanup is False


def test_kv_transfer_backend_detects_an_unset_backend_field():
    """cache_transceiver_config.backend is Optional and defaults to None.

    Leaving it unset is the documented way to take the default transceiver, so
    presence must be decided by the config object. Keying on the field made a
    correctly configured disagg worker advertise kv_connector.enabled=False.
    """
    from tensorrt_llm.grpc.openengine.server import _kv_transfer_backend

    unset = SimpleNamespace(
        args=SimpleNamespace(cache_transceiver_config=SimpleNamespace(backend=None))
    )
    assert _kv_transfer_backend(unset) == "DEFAULT"

    named = SimpleNamespace(
        args=SimpleNamespace(cache_transceiver_config=SimpleNamespace(backend="NIXL"))
    )
    assert _kv_transfer_backend(named) == "NIXL"

    absent = SimpleNamespace(args=SimpleNamespace(cache_transceiver_config=None))
    assert _kv_transfer_backend(absent) == ""


@pytest.mark.asyncio
async def test_server_info_omits_kv_connector_without_a_transceiver():
    info = await _servicer(kv_transfer_backend="").GetServerInfo(
        server_pb2.GetServerInfoRequest(), FakeServicerContext()
    )
    assert info.kv_connector.enabled is False


@pytest.mark.asyncio
async def test_model_info_reports_the_context_window_and_capabilities(tmp_path):
    control = _servicer()
    control._llm.args.model = str(tmp_path)
    control._llm.tokenizer = SimpleNamespace(name_or_path=str(tmp_path))
    info = await control.GetModelInfo(
        model_pb2.GetModelInfoRequest(model=MODEL), FakeServicerContext()
    )

    assert info.model_id == MODEL
    assert info.served_model_name == MODEL
    assert info.extra["trtllm_model_source"]["model_path"] == str(tmp_path)
    assert info.extra["trtllm_model_source"]["tokenizer_path"] == str(tmp_path)
    # A client sizes its default max_tokens against this, so it must be the
    # engine's real input+output window.
    assert info.max_context_length == 4096
    assert info.generation.guided_decoding.supported is True
    assert model_pb2.GUIDED_DECODING_MODE_JSON_SCHEMA in info.generation.guided_decoding.modes
    assert info.generation.output_logprobs.supported is True
    assert info.supports_token_ids_input is True
    assert info.supports_multimodal is False
    assert list(info.extra["trtllm_supported_modalities"]) == []


@pytest.mark.asyncio
async def test_model_info_advertises_loaded_image_support(monkeypatch):
    inference = _inference()
    monkeypatch.setattr(
        inference,
        "_media_capabilities",
        MediaCapabilities({"image": "<image_{}>"}),
    )

    info = await _servicer(inference=inference).GetModelInfo(
        model_pb2.GetModelInfoRequest(model=MODEL), FakeServicerContext()
    )

    assert info.supports_multimodal is True
    assert list(info.extra["trtllm_supported_modalities"]) == ["image"]


@pytest.mark.asyncio
@pytest.mark.parametrize("events_enabled", [False, True])
async def test_model_info_advertises_image_routing_only_with_events(monkeypatch, events_enabled):
    llm = _llm(
        kv_cache_config=SimpleNamespace(
            use_kv_cache_manager_v2=True,
            enable_block_reuse=True,
            tokens_per_block=32,
            kv_events_config=SimpleNamespace(
                enable_kv_cache_events=events_enabled, publisher="zmq"
            ),
        )
    )
    llm.input_processor = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_vl"))
    inference = OpenEngineInferenceServicer(llm, MODEL)
    monkeypatch.setattr(
        inference, "_media_capabilities", MediaCapabilities({"image": "<image_{}>"})
    )
    info = await OpenEngineControlServicer(llm, MODEL, inference).GetModelInfo(
        model_pb2.GetModelInfoRequest(model=MODEL), FakeServicerContext()
    )
    assert info.supports_multimodal
    if events_enabled:
        assert info.extra["trtllm_image_routing_version"] == 1
    else:
        assert "trtllm_image_routing_version" not in info.extra


@pytest.mark.asyncio
async def test_model_info_leaves_the_context_window_unset_when_unknown():
    """An unset limit means "unknown"; advertising zero would be a real claim."""
    info = await _servicer(max_seq_len=None).GetModelInfo(
        model_pb2.GetModelInfoRequest(), FakeServicerContext()
    )
    assert not info.HasField("max_context_length")


@pytest.mark.asyncio
async def test_model_info_reports_guided_decoding_unsupported_without_a_backend():
    info = await _servicer(guided_decoding_backend=None).GetModelInfo(
        model_pb2.GetModelInfoRequest(), FakeServicerContext()
    )
    assert info.generation.guided_decoding.supported is False
    assert list(info.generation.guided_decoding.modes) == []


@pytest.mark.asyncio
async def test_get_load_counts_in_flight_requests():
    inference = _inference({"a": _FakeHandle(), "b": _FakeHandle()})
    load = await _servicer(inference).GetLoad(server_pb2.GetLoadRequest(), FakeServicerContext())

    assert load.running_requests == 2
    assert load.instance_id == "instance-1"
    assert load.timestamp_unix_nanos > 0


@pytest.mark.asyncio
async def test_get_load_reports_kv_snapshot_and_honors_per_rank_opt_in():
    snapshot = {
        "timestampUnixNanos": 123,
        "usedKvBlocks": 7,
        "totalKvBlocks": 20,
        "ranks": [
            {
                "rank": 0,
                "runningRequests": 2,
                "usedKvBlocks": 7,
                "totalKvBlocks": 20,
            }
        ],
    }
    servicer = _servicer(_kv_load=snapshot)

    aggregate = await servicer.GetLoad(server_pb2.GetLoadRequest(), FakeServicerContext())
    per_rank = await servicer.GetLoad(
        server_pb2.GetLoadRequest(include_per_rank=True), FakeServicerContext()
    )

    assert aggregate.timestamp_unix_nanos > 123
    assert aggregate.used_kv_blocks == 7
    assert aggregate.total_kv_blocks == 20
    assert list(aggregate.ranks) == []
    assert per_rank.ranks[0].data_parallel_rank == 0
    assert per_rank.ranks[0].used_kv_blocks == 7


@pytest.mark.asyncio
async def test_get_load_rejects_stale_occupancy_while_request_is_active():
    snapshot = {
        "timestampUnixNanos": 1,
        "usedKvBlocks": 0,
        "totalKvBlocks": 20,
        "ranks": [{"rank": 0, "usedKvBlocks": 0, "totalKvBlocks": 20}],
    }
    servicer = _servicer(_inference({"request": _FakeHandle()}), _kv_load=snapshot)
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        await servicer.GetLoad(server_pb2.GetLoadRequest(), context)
    assert context.abort_code == grpc.StatusCode.UNAVAILABLE


@pytest.mark.asyncio
async def test_health_reports_ready_with_per_component_checks():
    response = await _servicer().Health(lifecycle_pb2.HealthRequest(), FakeServicerContext())

    assert response.state == lifecycle_pb2.HEALTH_STATE_READY
    names = {check.name for check in response.checks}
    assert {"grpc", "model", "kv_connector"} <= names
    assert all(check.state == lifecycle_pb2.HEALTH_STATE_READY for check in response.checks)


@pytest.mark.asyncio
async def test_abort_by_request_id_aborts_the_handle():
    handle = _FakeHandle()
    inference = _inference({"req-1": handle})

    response = await _servicer(inference).Abort(
        lifecycle_pb2.AbortRequest(request_id="req-1"), FakeServicerContext()
    )

    assert handle.aborted is True
    assert response.status == lifecycle_pb2.ABORT_STATUS_ABORTED


@pytest.mark.asyncio
async def test_abort_of_an_unknown_request_reports_already_finished():
    """The caller's intent already holds, so this is not an error."""
    response = await _servicer().Abort(
        lifecycle_pb2.AbortRequest(request_id="gone"), FakeServicerContext()
    )
    assert response.status == lifecycle_pb2.ABORT_STATUS_ALREADY_FINISHED


@pytest.mark.asyncio
async def test_abort_all_aborts_every_in_flight_request():
    handles = {"a": _FakeHandle(), "b": _FakeHandle()}
    inference = _inference(dict(handles))

    response = await _servicer(inference).Abort(
        lifecycle_pb2.AbortRequest(all_requests=lifecycle_pb2.AllRequests()), FakeServicerContext()
    )

    assert all(handle.aborted for handle in handles.values())
    assert response.status == lifecycle_pb2.ABORT_STATUS_ABORTED
    assert "2" in response.message


@pytest.mark.asyncio
async def test_abort_by_kv_session_is_unimplemented():
    """session_id is the engine's context request id, not a Generate request_id."""
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        await _servicer().Abort(
            lifecycle_pb2.AbortRequest(kv_session=kv_pb2.KvSessionRef(session_id="7")), context
        )
    assert context.abort_code == grpc.StatusCode.UNIMPLEMENTED


@pytest.mark.asyncio
async def test_abort_without_a_target_is_invalid():
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        await _servicer().Abort(lifecycle_pb2.AbortRequest(), context)
    assert context.abort_code == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rpc, request_message",
    [
        ("LoadLora", lora_pb2.LoadLoraRequest()),
        ("UnloadLora", lora_pb2.UnloadLoraRequest()),
        ("ListLoras", lora_pb2.ListLorasRequest()),
    ],
)
async def test_unsupported_rpcs_report_unimplemented(rpc, request_message):
    """Explicit UNIMPLEMENTED, so a client can tell "not supported" from "empty"."""
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        await getattr(_servicer(), rpc)(request_message, context)
    assert context.abort_code == grpc.StatusCode.UNIMPLEMENTED


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_lora", [False, True])
async def test_model_info_never_advertises_lora_that_generate_rejects(enable_lora):
    """Generate rejects `lora_name` unconditionally, even on an enable_lora build."""
    info = await _servicer(enable_lora=enable_lora).GetModelInfo(
        model_pb2.GetModelInfoRequest(), FakeServicerContext()
    )
    assert info.supports_lora is False


@pytest.mark.asyncio
async def test_model_info_capabilities_match_the_generate_path():
    """Advertising a capability Generate rejects turns discovery into failures."""
    info = await _servicer().GetModelInfo(model_pb2.GetModelInfoRequest(), FakeServicerContext())

    # `openengine-priority` is rejected by Generate.
    assert info.generation.supports_priority is False
    # `kv.bypass_prefix_cache` is rejected by Generate.
    assert info.generation.supports_prefix_cache_bypass is False
    # `kv.cache_salt` is read and forwarded to generate_async.
    assert info.generation.supports_cache_salt is True
    # n > 1 is served by sampling, not beam search, so max_beam_width is not the
    # limit and no limit is claimed.
    assert not info.generation.HasField("max_num_sequences")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("supported", "live_block_size"),
    [(True, 64), (False, None), (None, 64)],
    ids=["enabled", "disabled-with-static-capacity", "omitted"],
)
async def test_remote_engine_capabilities_forwarded_to_openengine_info(
    supported: bool | None, live_block_size: int | None
) -> None:
    from tensorrt_llm.contracts.engine.v1 import bindings as engine_pb
    from tensorrt_llm.grpc.openengine.server import _kv_transfer_backend
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache

    caps_proto = engine_pb.capabilities_pb2.Capabilities(
        parallel=engine_pb.capabilities_pb2.ParallelCapabilities(
            tp=4, pp=2, cp=1, attention_dp_enabled=True, attention_dp_size=4
        ),
        model=engine_pb.capabilities_pb2.ModelCapabilities(
            max_seq_len=2048, max_batch_size=6, max_num_tokens=4096
        ),
        disagg=engine_pb.capabilities_pb2.DisaggCapabilities(transfer_backend="nvlink_fabric"),
    )
    if supported is not None:
        caps_proto.sched.dp_targeting = supported
        caps_proto.kv.cache_salt = supported
        caps_proto.kv.tokens_per_block = 128
    llm = _llm(
        cache_transceiver_config=SimpleNamespace(backend="NIXL"),
        _kv_capacity={"maxNumBlocks": 100, "tokensPerBlock": live_block_size}
        if live_block_size is not None
        else {},
    )
    llm._executor.is_external_grpc_engine = True
    llm._executor.capabilities = CapabilityCache(caps_proto)
    servicer = OpenEngineControlServicer(
        llm, MODEL, _inference(), kv_transfer_backend=_kv_transfer_backend(llm)
    )

    server_info = await servicer.GetServerInfo(
        server_pb2.GetServerInfoRequest(), FakeServicerContext()
    )
    model_info = await servicer.GetModelInfo(model_pb2.GetModelInfoRequest(), FakeServicerContext())
    health = await servicer.Health(lifecycle_pb2.HealthRequest(), FakeServicerContext())
    assert server_info.extra["trtllm_supports_dp_rank_targeting"] is (supported is True)
    assert server_info.parallelism.tensor_parallel_size == 4
    assert server_info.parallelism.pipeline_parallel_size == 2
    assert server_info.parallelism.data_parallel_size == (4 if supported is True else 1)
    assert server_info.capacity.max_running_requests == 6
    assert server_info.capacity.max_batched_tokens == 4096
    assert server_info.capacity.kv_block_size == (live_block_size or 128)
    assert not server_info.capacity.HasField("total_kv_blocks")
    assert model_info.max_context_length == 2048
    assert model_info.generation.supports_cache_salt is (supported is True)
    assert not server_info.HasField("kv_connector")
    assert all(check.name != "kv_connector" for check in health.checks)


def test_local_executor_with_capabilities_stays_local() -> None:
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache

    llm = _llm()
    llm._executor.capabilities = CapabilityCache()
    assert remote_engine_capabilities(llm) is None
    assert "regex" in openengine_guides(llm)


def test_remote_engine_facts_pin_one_capability_snapshot() -> None:
    from tensorrt_llm.contracts.engine.v1.bindings import capabilities_pb2 as pb
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache

    class RefreshingCache(CapabilityCache):
        @property
        def capabilities(self) -> pb.Capabilities:
            # Replace the live snapshot between reading the protobuf and deriving the facts.
            current = super().capabilities
            self.update(pb.Capabilities())
            return current

    caps = pb.Capabilities()
    caps.guided.kinds.append(pb.GUIDED_DECODING_KIND_REGEX)
    caps.sched.conversation_id = True
    caps.kv.cache_salt = True
    llm = _llm()
    llm._executor.is_external_grpc_engine = True
    llm._executor.capabilities = RefreshingCache(caps)
    facts = resolve_engine_facts(llm)
    assert facts.guided_modes == {"regex"}
    assert facts.supports_cache_salt
    assert facts.remote is not None and facts.remote.supports_conversation_id
    assert not resolve_engine_facts(llm).guided_modes


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [True, False])
async def test_remote_discovery_requires_capabilities(shutdown: bool) -> None:
    llm = _llm()
    control = OpenEngineControlServicer(llm, MODEL, _inference())
    if shutdown:
        llm._is_remote_engine_frontend = True
        llm._executor = None
    else:
        llm._executor.is_external_grpc_engine = True
        llm._executor.capabilities = None
    with pytest.raises(AbortError, match="capabilities are unavailable") as error:
        await control.GetModelInfo(model_pb2.GetModelInfoRequest(), FakeServicerContext())
    assert error.value.code == grpc.StatusCode.UNAVAILABLE


@pytest.mark.asyncio
async def test_remote_generation_capabilities_match_request_mapper() -> None:
    from tensorrt_llm.contracts.engine.v1 import bindings as engine_pb
    from tensorrt_llm.grpc.openengine.request_mapping import sampling_params_from_request
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
    from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import RequestMapper

    pb = engine_pb.capabilities_pb2
    cache = CapabilityCache(
        pb.Capabilities(
            logprobs=pb.LogprobsCapabilities(
                max_top_k=5, prompt=pb.PromptLogprobsCapability(supported=True, max_top_k=2)
            ),
            guided=pb.GuidedDecodingCapabilities(
                kinds=[
                    pb.GUIDED_DECODING_KIND_REGEX,
                    pb.GUIDED_DECODING_KIND_STRUCTURAL_TAG,
                    pb.GUIDED_DECODING_KIND_CHOICE,
                ]
            ),
        )
    )
    llm = _llm(guided_decoding_backend="llguidance")
    llm._executor.is_external_grpc_engine = True
    llm._executor.capabilities = cache
    assert openengine_guides(llm) == {"regex", "structural_tag"}
    assert resolve_engine_facts(llm).guided_modes == openengine_guides(llm)
    control = OpenEngineControlServicer(llm, MODEL, _inference())
    model_request = model_pb2.GetModelInfoRequest()
    context = FakeServicerContext()
    generation = (await control.GetModelInfo(model_request, context)).generation
    assert generation.output_logprobs.supported and generation.output_logprobs.max_top_n == 5
    assert generation.prompt_logprobs.supported and generation.prompt_logprobs.max_top_n == 2
    assert generation.guided_decoding.supported
    assert set(generation.guided_decoding.modes) == {
        model_pb2.GUIDED_DECODING_MODE_REGEX,
        model_pb2.GUIDED_DECODING_MODE_STRUCTURAL_TAG,
    }

    request = generation_pb2.GenerateRequest()
    request.stopping.max_tokens = 4
    request.response.return_output_logprobs = True
    request.response.return_prompt_logprobs = True
    request.response.output_candidates.top_n = generation.output_logprobs.max_top_n
    request.response.prompt_candidates.top_n = generation.prompt_logprobs.max_top_n
    request.guided.regex = "[ab]+"
    mapper = RequestMapper(cache, default_end_id=2)

    def map_request() -> engine_pb.request_pb2.Request:
        return mapper.prepare_request(
            handle=1,
            prompt_token_ids=[1, 2, 3],
            sampling_params=sampling_params_from_request(
                request, allowed_guides=openengine_guides(llm)
            ),
        ).request

    mapped = map_request()
    assert (mapped.output.logprobs, mapped.output.prompt_logprobs) == (5, 2)
    assert mapped.guided.regex == "[ab]+"
    request.response.output_candidates.top_n += 1
    with pytest.raises(ValueError, match="output.logprobs=6 exceeds engine max_top_k=5"):
        map_request()
    request.response.output_candidates.top_n -= 1
    request.response.prompt_candidates.top_n += 1
    with pytest.raises(ValueError, match="output.prompt_logprobs=3 exceeds engine max_top_k=2"):
        map_request()
    request.response.prompt_candidates.top_n -= 1
    request.guided.json_schema = "{}"
    with pytest.raises(ValueError, match="json_schema.*remote engine"):
        map_request()
    request.guided.choice.choices.extend(["a", "b"])
    with pytest.raises(ValueError, match="choice.*OpenEngine adapter"):
        map_request()

    cache.update(pb.Capabilities(logprobs=pb.LogprobsCapabilities(max_top_k=0)))
    generation = (await control.GetModelInfo(model_request, context)).generation
    assert generation.output_logprobs.supported
    assert generation.output_logprobs.HasField("max_top_n")
    assert generation.output_logprobs.max_top_n == 0
    assert not generation.prompt_logprobs.supported
    assert not generation.guided_decoding.supported


@pytest.mark.asyncio
async def test_abort_leaves_cleanup_to_the_generate_stream():
    """The id must stay in the table until Generate's finally removes it.

    Popping it here would let a duplicate request_id slip past the ALREADY_EXISTS
    check while the original stream is still draining.
    """
    handle = _FakeHandle()
    inference = _inference({"req-1": handle})

    await _servicer(inference).Abort(
        lifecycle_pb2.AbortRequest(request_id="req-1"), FakeServicerContext()
    )

    assert handle.aborted is True
    assert inference.active_request_count() == 1
    assert "req-1" in inference._active_requests


@pytest.mark.asyncio
async def test_abort_fails_the_rpc_when_the_engine_refuses():
    """A refused abort must not be reported as ALREADY_FINISHED.

    AbortStatus has no failure value, and the request is still running and still
    holding KV blocks -- a caller told it had finished would stop tracking it.
    """
    handle = _FakeHandle(fail=True)
    inference = _inference({"req-1": handle})
    context = FakeServicerContext()

    with pytest.raises(AbortError):
        await _servicer(inference).Abort(lifecycle_pb2.AbortRequest(request_id="req-1"), context)

    assert handle.aborted is False
    assert context.abort_code == grpc.StatusCode.INTERNAL


@pytest.mark.asyncio
async def test_abort_all_fails_the_rpc_when_any_abort_is_refused():
    """A partial failure is not a success: the refused requests keep running."""
    good, bad = _FakeHandle(), _FakeHandle(fail=True)
    inference = _inference({"good": good, "bad": bad})
    context = FakeServicerContext()

    with pytest.raises(AbortError):
        await _servicer(inference).Abort(
            lifecycle_pb2.AbortRequest(all_requests=lifecycle_pb2.AllRequests()), context
        )

    assert good.aborted is True
    assert context.abort_code == grpc.StatusCode.INTERNAL
    assert "still running" in context.abort_details


@pytest.mark.asyncio
async def test_health_probe_is_not_applicable_to_text_only_input_models():
    llm = _llm(_supports_token_ids_input=False)

    def unexpected_generate(*args, **kwargs):
        pytest.fail("a token-only probe must not reach a prompt-only model")

    llm.generate_async = unexpected_generate
    servicer = OpenEngineControlServicer(llm, MODEL, _inference(), kv_transfer_backend="")
    response = await servicer.Health(
        lifecycle_pb2.HealthRequest(include_inference_probe=True), FakeServicerContext()
    )
    probe = next(check for check in response.checks if check.name == "inference_probe")
    assert probe.state == lifecycle_pb2.HEALTH_STATE_READY
    assert "not applicable" in probe.message
    assert "inference liveness was not tested" in probe.message
    assert response.state == lifecycle_pb2.HEALTH_STATE_READY


@pytest.mark.asyncio
async def test_health_inference_probe_is_bounded_and_aborts_a_stuck_request():
    """A wedged engine must yield DEGRADED, not a hung RPC or a leaked request."""
    import asyncio

    import tensorrt_llm.grpc.openengine.control as control_module

    handle = _FakeHandle()

    async def _never() -> None:
        await asyncio.sleep(3600)

    handle.aresult = _never
    llm = _llm()
    llm.generate_async = lambda *a, **k: handle

    servicer = OpenEngineControlServicer(llm, MODEL, _inference(), kv_transfer_backend="")
    original = control_module._INFERENCE_PROBE_TIMEOUT_SECONDS
    control_module._INFERENCE_PROBE_TIMEOUT_SECONDS = 0.05
    try:
        response = await servicer.Health(
            lifecycle_pb2.HealthRequest(include_inference_probe=True), FakeServicerContext()
        )
    finally:
        control_module._INFERENCE_PROBE_TIMEOUT_SECONDS = original

    probe = next(c for c in response.checks if c.name == "inference_probe")
    assert probe.state == lifecycle_pb2.HEALTH_STATE_DEGRADED
    assert response.state == lifecycle_pb2.HEALTH_STATE_DEGRADED
    # The probe request must not be left running on the engine.
    assert handle.aborted is True


@pytest.mark.asyncio
async def test_health_reports_not_ready_when_the_executor_is_shut_down():
    """A dead engine must not answer READY, or a probe keeps routing traffic in."""
    response = await _servicer(_executor_shutdown=True).Health(
        lifecycle_pb2.HealthRequest(), FakeServicerContext()
    )

    model_check = next(c for c in response.checks if c.name == "model")
    assert model_check.state == lifecycle_pb2.HEALTH_STATE_NOT_READY
    assert response.state == lifecycle_pb2.HEALTH_STATE_NOT_READY


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend, expects_structural_tag",
    [("xgrammar", True), ("llguidance", False)],
)
async def test_guided_modes_follow_the_configured_backend(backend, expects_structural_tag):
    """Only xgrammar builds structural tags; llguidance rejects them."""
    info = await _servicer(guided_decoding_backend=backend).GetModelInfo(
        model_pb2.GetModelInfoRequest(), FakeServicerContext()
    )

    modes = set(info.generation.guided_decoding.modes)
    assert info.generation.guided_decoding.supported is True
    assert model_pb2.GUIDED_DECODING_MODE_JSON_SCHEMA in modes
    assert (model_pb2.GUIDED_DECODING_MODE_STRUCTURAL_TAG in modes) is expects_structural_tag


@pytest.mark.asyncio
async def test_model_info_reports_the_logprob_candidate_ceiling():
    """The limit is a known enforced constant, so "unknown" would be dishonest."""
    from tensorrt_llm.sampling_params import MAX_TOP_LOGPROBS

    info = await _servicer().GetModelInfo(model_pb2.GetModelInfoRequest(), FakeServicerContext())

    assert info.generation.output_logprobs.max_top_n == MAX_TOP_LOGPROBS
    assert info.generation.prompt_logprobs.max_top_n == MAX_TOP_LOGPROBS


@pytest.mark.asyncio
async def test_health_reports_not_ready_for_a_crashed_engine_that_is_not_shut_down():
    """`is_shutdown()` is too weak a readiness signal.

    It only covers `doing_shutdown or _fatal_error`; a dead MPI worker whose
    error is still queued leaves it False. The LLM's own health contract drains
    that queue, so readiness must come from there or a probe keeps routing
    traffic into an engine where every request fails.
    """
    response = await _servicer(_executor_unhealthy=True).Health(
        lifecycle_pb2.HealthRequest(), FakeServicerContext()
    )

    model_check = next(c for c in response.checks if c.name == "model")
    assert model_check.state == lifecycle_pb2.HEALTH_STATE_NOT_READY
    assert response.state == lifecycle_pb2.HEALTH_STATE_NOT_READY
    # The executor here is running but unhealthy, so the message must not
    # claim it shut down.
    assert "shut down" not in model_check.message


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [RuntimeError, TypeError, AttributeError])
async def test_health_survives_a_raising_health_check(error_type):
    """A probe reports state; it must not turn an engine fault into an RPC error."""
    llm = _llm()
    llm._check_health = lambda: (_ for _ in ()).throw(error_type("engine gone"))
    servicer = OpenEngineControlServicer(llm, MODEL, _inference(), kv_transfer_backend="")

    response = await servicer.Health(lifecycle_pb2.HealthRequest(), FakeServicerContext())

    model_check = next(c for c in response.checks if c.name == "model")
    assert model_check.state == lifecycle_pb2.HEALTH_STATE_NOT_READY


@pytest.mark.asyncio
async def test_text_input_is_not_advertised_without_a_tokenizer():
    """A skip_tokenizer_init engine rejects every string prompt."""
    info = await _servicer(_tokenizer=None).GetModelInfo(
        model_pb2.GetModelInfoRequest(), FakeServicerContext()
    )
    assert info.supports_text_input is False
    # Token ids remain usable without a tokenizer.
    assert info.supports_token_ids_input is True


@pytest.mark.asyncio
async def test_text_input_is_advertised_when_a_tokenizer_exists():
    info = await _servicer().GetModelInfo(model_pb2.GetModelInfoRequest(), FakeServicerContext())
    assert info.supports_text_input is True


@pytest.mark.asyncio
async def test_token_ids_are_not_advertised_when_the_processor_ignores_them():
    info = await _servicer(_supports_token_ids_input=False).GetModelInfo(
        model_pb2.GetModelInfoRequest(), FakeServicerContext()
    )
    assert info.supports_text_input is True
    assert info.supports_token_ids_input is False


@pytest.mark.asyncio
async def test_health_probe_is_counted_by_get_load_and_released():
    """A probe occupies a scheduler slot, so GetLoad must report it.

    A router sizing itself on running_requests would otherwise send more traffic
    to an engine whose probes are already queued behind real work.
    """
    import asyncio

    started = asyncio.Event()
    release = asyncio.Event()
    handle = _FakeHandle()

    async def _blocking() -> None:
        started.set()
        await release.wait()

    handle.aresult = _blocking
    llm = _llm()
    llm.generate_async = lambda *a, **k: handle

    inference = _inference()
    servicer = OpenEngineControlServicer(llm, MODEL, inference, kv_transfer_backend="")

    probe = asyncio.ensure_future(
        servicer.Health(
            lifecycle_pb2.HealthRequest(include_inference_probe=True), FakeServicerContext()
        )
    )
    await started.wait()
    assert inference.active_request_count() == 1

    release.set()
    await probe
    assert inference.active_request_count() == 0


@pytest.mark.asyncio
async def test_concurrent_health_probes_share_one_engine_request():
    """A readiness loop must not stack one engine request per poll."""
    import asyncio

    release = asyncio.Event()
    handle = _FakeHandle()
    calls = 0

    async def _blocking() -> None:
        await release.wait()

    handle.aresult = _blocking
    llm = _llm()

    def _generate(*a, **k):
        nonlocal calls
        calls += 1
        return handle

    llm.generate_async = _generate

    servicer = OpenEngineControlServicer(llm, MODEL, _inference(), kv_transfer_backend="")
    request = lifecycle_pb2.HealthRequest(include_inference_probe=True)
    probes = [
        asyncio.ensure_future(servicer.Health(request, FakeServicerContext())) for _ in range(5)
    ]
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(*probes)

    assert calls == 1


def _kv_events(**overrides) -> KVEventsConfig:
    """A streaming KV-event config, using the real model so validation applies."""
    settings = {"enable_kv_cache_events": True, "endpoint": "tcp://*:5557"}
    settings.update(overrides)
    return KVEventsConfig(**settings)


def _kv_servicer(kv_events_config=None, **overrides):
    """A servicer whose engine publishes KV events, optionally under attention DP."""
    cache_config = SimpleNamespace(tokens_per_block=32, kv_events_config=kv_events_config)
    return _servicer(kv_cache_config=cache_config, **overrides)


@pytest.mark.asyncio
async def test_server_info_rejects_missing_streaming_discovery():
    """A worker RPC failure must not advertise routing without a node map."""
    servicer = _kv_servicer(_kv_events(), _openengine_discovery={})
    servicer._llm.args._openengine_discovery = {"engine_id": "incarnation"}
    context = FakeServicerContext()

    with pytest.raises(AbortError):
        await servicer.GetServerInfo(server_pb2.GetServerInfoRequest(), context)
    assert context.abort_code == grpc.StatusCode.UNAVAILABLE


@pytest.mark.asyncio
@pytest.mark.parametrize("events_enabled", [False, True])
@pytest.mark.parametrize("load_enabled", [False, True])
async def test_routing_capabilities_are_independent(events_enabled, load_enabled):
    snapshot = {
        "usedKvBlocks": 7,
        "totalKvBlocks": 20,
        "ranks": [{"rank": 0, "runningRequests": 0, "usedKvBlocks": 7, "totalKvBlocks": 20}],
    }
    servicer = _kv_servicer(
        _kv_events() if events_enabled else None,
        _enable_routing_load=load_enabled,
        _kv_load=snapshot,
        _openengine_discovery={"sources": [_runtime_source(0)]} if events_enabled else {},
    )
    info = await servicer.GetServerInfo(server_pb2.GetServerInfoRequest(), FakeServicerContext())
    assert info.extra["trtllm_supports_dp_rank_targeting"] is True
    assert (
        info.extra["trtllm_kv_event_hash_algo"]
        if "trtllm_kv_event_hash_algo" in info.extra
        else None
    ) == ("v2_sha256_64" if events_enabled else None)
    sources = await servicer.GetKvEventSources(
        kv_pb2.GetKvEventSourcesRequest(), FakeServicerContext()
    )
    assert bool(sources.sources) == events_enabled
    load = await servicer.GetLoad(server_pb2.GetLoadRequest(), FakeServicerContext())
    assert load.HasField("used_kv_blocks") == load_enabled


@pytest.mark.asyncio
async def test_server_info_advertises_first_turn_dp_rank_hint_with_conversation_affinity():
    inference = _inference()
    inference.subagent_affinity_auth_key = "shared-secret"
    affinity = _servicer(
        inference,
        enable_attention_dp=True,
        attention_dp_config=SimpleNamespace(kv_cache_routing_conversation_affinity=True),
    )
    affinity_info = await affinity.GetServerInfo(
        server_pb2.GetServerInfoRequest(), FakeServicerContext()
    )
    assert affinity_info.extra["trtllm_supports_dp_rank_targeting"] is True
    assert affinity_info.extra["trtllm_supports_subagent_affinity"] is True

    without_adp = _servicer(
        inference,
        enable_attention_dp=False,
        attention_dp_config=SimpleNamespace(kv_cache_routing_conversation_affinity=True),
    )
    info = await without_adp.GetServerInfo(server_pb2.GetServerInfoRequest(), FakeServicerContext())
    assert info.extra["trtllm_supports_subagent_affinity"] is False


@pytest.mark.asyncio
async def test_server_info_uses_actual_dp_capacity_without_exposing_load():
    snapshot = {
        "totalKvBlocks": 150,
        "ranks": [
            {"rank": 0, "totalKvBlocks": 100},
            {"rank": 1, "totalKvBlocks": 50},
        ],
    }
    servicer = _kv_servicer(
        _kv_events(),
        enable_attention_dp=True,
        tensor_parallel_size=2,
        _enable_routing_load=False,
        _kv_capacity={
            "maxNumBlocks": 100,
        },
        _openengine_discovery={"sources": [_runtime_source(0), _runtime_source(1)]},
        _kv_load=snapshot,
    )
    info = await servicer.GetServerInfo(server_pb2.GetServerInfoRequest(), FakeServicerContext())
    load = await servicer.GetLoad(server_pb2.GetLoadRequest(), FakeServicerContext())
    assert info.capacity.total_kv_blocks == 150
    assert not load.HasField("used_kv_blocks")


@pytest.mark.asyncio
async def test_enabled_load_without_snapshot_is_unavailable_not_disabled():
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        await _servicer(_enable_routing_load=True).GetLoad(server_pb2.GetLoadRequest(), context)
    assert context.abort_code == grpc.StatusCode.UNAVAILABLE


@pytest.mark.asyncio
async def test_kv_event_sources_are_empty_when_publishing_is_off():
    """Implemented-but-empty, not UNIMPLEMENTED.

    A client has to be able to tell "this engine publishes nothing right now"
    from "this engine cannot publish", because only the first is worth retrying
    against a differently configured replica.
    """
    response = await _kv_servicer().GetKvEventSources(
        kv_pb2.GetKvEventSourcesRequest(), FakeServicerContext()
    )
    assert list(response.sources) == []


@pytest.mark.asyncio
async def test_kv_event_sources_are_empty_for_a_null_publisher():
    """`publisher="null"` builds the event path without binding a socket."""
    config = _kv_events(publisher="null")
    response = await _kv_servicer(config).GetKvEventSources(
        kv_pb2.GetKvEventSourcesRequest(), FakeServicerContext()
    )
    assert list(response.sources) == []


def _runtime_source(rank, host="node-a"):
    return {
        "transport": "zmq",
        "encoding": "msgpack",
        "schema_version": 1,
        "data_parallel_rank": rank,
        "endpoint_addr": {"host": host, "port": 5557 + rank, "protocol": "tcp"},
        "replay_endpoint": f"tcp://{host}:{5657 + rank}",
    }


@pytest.mark.asyncio
async def test_kv_event_sources_return_actual_rank_descriptors():
    sources = [_runtime_source(0), _runtime_source(1, "node-b")]
    servicer = _kv_servicer(
        _kv_events(),
        enable_attention_dp=True,
        tensor_parallel_size=2,
        _openengine_discovery={"sources": sources},
    )
    response = await servicer.GetKvEventSources(
        kv_pb2.GetKvEventSourcesRequest(data_parallel_ranks=[1, 0, 1]),
        FakeServicerContext(),
    )
    assert [
        (source.data_parallel_rank, source.endpoint_addr.host) for source in response.sources
    ] == [
        (0, "node-a"),
        (1, "node-b"),
    ]
    assert response.sources[1].replay_endpoint == "tcp://node-b:5658"


@pytest.mark.asyncio
async def test_kv_event_sources_fail_when_live_discovery_is_missing_or_partial():
    servicer = _kv_servicer(_kv_events(), _openengine_discovery={})
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        await servicer.GetKvEventSources(kv_pb2.GetKvEventSourcesRequest(), context)
    assert context.abort_code == grpc.StatusCode.UNAVAILABLE

    servicer = _kv_servicer(
        _kv_events(),
        enable_attention_dp=True,
        tensor_parallel_size=2,
        _openengine_discovery={"sources": [_runtime_source(0)]},
    )
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        await servicer.GetKvEventSources(kv_pb2.GetKvEventSourcesRequest(), context)
    assert context.abort_code == grpc.StatusCode.FAILED_PRECONDITION


@pytest.mark.asyncio
async def test_kv_event_sources_reject_unknown_rank():
    servicer = _kv_servicer(_kv_events(), _openengine_discovery={"sources": [_runtime_source(0)]})
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        await servicer.GetKvEventSources(
            kv_pb2.GetKvEventSourcesRequest(data_parallel_ranks=[3]), context
        )
    assert context.abort_code == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.asyncio
async def test_server_info_reports_the_publishing_rank_count():
    """A client needs this to tell a complete set of KV event sources from a partial one."""
    info = await _servicer(enable_attention_dp=True, tensor_parallel_size=4).GetServerInfo(
        server_pb2.GetServerInfoRequest(), FakeServicerContext()
    )
    assert info.parallelism.data_parallel_size == 4

    aggregated = await _servicer(tensor_parallel_size=4).GetServerInfo(
        server_pb2.GetServerInfoRequest(), FakeServicerContext()
    )
    assert aggregated.parallelism.data_parallel_size == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_subscribe_kv_events_is_unimplemented(enabled):
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        await _kv_servicer(_kv_events() if enabled else None).SubscribeKvEvents(
            kv_pb2.SubscribeKvEventsRequest(), context
        )
    assert context.abort_code == grpc.StatusCode.UNIMPLEMENTED


@pytest.mark.threadleak(enabled=False)  # grpc.aio owns a process-wide polling thread.
def test_openengine_discovery_and_generation_via_grpc_proxy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise both OpenEngine servicers through a real remote LLM and one wire request."""
    import asyncio
    from collections.abc import Iterator
    from concurrent.futures import ThreadPoolExecutor

    from test_common.serve.fakes import make_fake_tokenizer
    from transformers import LlamaConfig

    from tensorrt_llm.contracts.engine.v1 import bindings as pb
    from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
    from tensorrt_llm.llmapi import LLM
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy

    tokenizer = make_fake_tokenizer()
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=len(tokenizer.tokenizer),
        eos_token_id=tokenizer.eos_token_id,
    ).save_pretrained(tmp_path)
    caps = pb.capabilities_pb2.Capabilities()
    caps.parallel.tp = 2
    caps.model.max_seq_len = 127
    caps.model.max_batch_size = 3
    caps.sched.conversation_id = False
    caps.guided.kinds.append(pb.capabilities_pb2.GUIDED_DECODING_KIND_REGEX)
    submitted: list[pb.request_pb2.Request] = []

    class MockEngine(grpc_stubs.ControlServiceServicer, grpc_stubs.SessionServiceServicer):
        def Health(self, request: object, context: object) -> pb.control_pb2.HealthResponse:
            return pb.control_pb2.HealthResponse(state=pb.control_pb2.HEALTH_STATE_SERVING)

        def GetInfo(self, request: object, context: object) -> pb.control_pb2.GetInfoResponse:
            return pb.control_pb2.GetInfoResponse(capabilities=caps)

        def GetKvCapacity(
            self, request: object, context: object
        ) -> pb.control_pb2.KvCapacityResponse:
            return pb.control_pb2.KvCapacityResponse(max_blocks=10, tokens_per_block=32)

        def Stream(
            self, request_iterator: Iterator[pb.session_pb2.ClientMessage], context: object
        ) -> Iterator[pb.session_pb2.ServerMessage]:
            session = pb.session_pb2.SessionAccepted(
                version=next(request_iterator).open.version, session_id=1, capabilities=caps
            )
            yield pb.session_pb2.ServerMessage(accepted=session)
            for message in request_iterator:
                if not message.HasField("submit_batch"):
                    continue
                (request,) = message.submit_batch.requests
                submitted.append(request)
                row = wire_codec.FrameRow(
                    handle=request.handle,
                    tokens=tokenizer.encode("ok", add_special_tokens=False),
                    finish=pb.common_pb2.FINISH_REASON_LENGTH,
                    row_flags=(
                        wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_REQUEST_DONE
                    ),
                )
                ack = pb.common_pb2.SubmitAck(batch_seq=1)
                frame = wire_codec.encode_frame([row], frame_seq=1, acks=[ack])
                yield pb.session_pb2.ServerMessage(frame=frame)

    async def exercise(llm: LLM) -> None:
        assert isinstance(llm._executor, GenerationExecutorGrpcProxy)
        inference = OpenEngineInferenceServicer(llm, MODEL)
        control = OpenEngineControlServicer(llm, MODEL, inference)
        server_info = await control.GetServerInfo(
            server_pb2.GetServerInfoRequest(), FakeServicerContext()
        )
        model_info = await control.GetModelInfo(
            model_pb2.GetModelInfoRequest(model=MODEL), FakeServicerContext()
        )
        assert server_info.parallelism.tensor_parallel_size == caps.parallel.tp
        assert server_info.capacity.max_running_requests == caps.model.max_batch_size
        assert server_info.capacity.kv_block_size == 32
        assert model_info.max_context_length == caps.model.max_seq_len
        assert model_info.generation.guided_decoding.modes == [model_pb2.GUIDED_DECODING_MODE_REGEX]

        request = generation_pb2.GenerateRequest(request_id="remote", model=MODEL, prompt="hi")
        request.stopping.max_tokens = 1
        request.guided.regex = "ok"
        request.extra.update({"conversation_id": "chat"})
        responses = [r async for r in inference.Generate(request, FakeServicerContext())]
        assert [r.WhichOneof("event") for r in responses] == ["token", "finished"]
        assert responses[0].token.text == "ok"
        (wire_request,) = submitted
        assert wire_request.guided.regex == request.guided.regex
        assert not wire_request.sched.HasField("conversation_id")

    with ThreadPoolExecutor(max_workers=2) as pool:
        server = grpc.server(pool)
        engine = MockEngine()
        grpc_stubs.add_ControlServiceServicer_to_server(engine, server)
        grpc_stubs.add_SessionServiceServicer_to_server(engine, server)
        port = server.add_insecure_port("127.0.0.1:0")
        monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", f"127.0.0.1:{port}")
        monkeypatch.setenv("TLLM_ENGINE_READY_TIMEOUT", "5")
        monkeypatch.setenv("TLLM_ENGINE_CONTROL_TIMEOUT", "5")
        server.start()
        try:
            with LLM(model=str(tmp_path), tokenizer=tokenizer, guided_decoding_backend=None) as llm:
                asyncio.run(asyncio.wait_for(exercise(llm), timeout=10))
        finally:
            server.stop(None).wait(timeout=5)
