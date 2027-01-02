# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for remote multi-frontend serving, router plugins, and timeout alignment."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from tensorrt_llm.commands import serve as serve_mod
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.llmapi.disagg_utils import (
    DisaggServerConfig,
    RouterConfig,
    ServerRole,
    extract_disagg_cfg,
    extract_router_config,
)
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
from tensorrt_llm.serve._frontend_processes import (
    _init_multi_frontend_mode,
    _spawn_attached_frontends,
)
from tensorrt_llm.serve.router import (
    ConversationRouter,
    PooledLoadBalancingRouter,
    RoundRobinRouter,
    Router,
    create_router,
    get_registered_routers,
    register_router,
    unregister_router,
)

pytestmark = pytest.mark.cpu_only

# ---------------------------------------------------------------------------
# Remote multi-frontend detection, spawning, UDS & Prometheus isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_offload_disabled_by_default_for_programmatic_config():
    from tensorrt_llm.serve.openai_disagg_service import OpenAIDisaggregatedService

    config = DisaggServerConfig(server_configs=[], schedule_style="generation_first")
    assert config.offload_generation_frontend is False
    assert config.offload_generation_frontend_bind_interface is None
    assert config.offload_generation_frontend_port == 18677

    # An image request must reach normal routing instead of the offload-only rejection.
    class ReachedRouter(Exception):
        pass

    service = SimpleNamespace(
        _config=config, _check_gen_only_disagg=AsyncMock(side_effect=ReachedRouter)
    )
    request = SimpleNamespace(messages=[{"role": "user", "content": [{"type": "image_url"}]}])
    with pytest.raises(ReachedRouter):
        await OpenAIDisaggregatedService._send_disagg_request_gen_first(service, request)
    service._check_gen_only_disagg.assert_awaited_once_with(request)


def test_offload_launcher_rejects_inherited_frontend_role(monkeypatch):
    monkeypatch.setenv("TLLM_EXECUTOR_ATTACH_INFO", '{"mode":"classic"}')
    monkeypatch.setenv("TLLM_EXECUTOR_FRONTEND_ID", "1")
    with pytest.raises(ValueError, match="Offload launch requires a local generation engine"):
        serve_mod.launch_server(
            "localhost",
            8000,
            {"backend": "pytorch", "model": "unused", "num_serve_frontends": 2},
            offload_frontend_dir="unused",
        )


def test_offload_env_overrides_protect_attachment_and_hide_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.llmapi.llm import BaseLLM

    llm = BaseLLM.__new__(BaseLLM)
    attach = '{"mode":"classic","offnode":true,"hmac_key":"old-secret"}'
    monkeypatch.setenv("TLLM_EXECUTOR_ATTACH_INFO", attach)
    monkeypatch.setenv("TLLM_OFFLOAD_CLOCK_DIR", "/unused")
    monkeypatch.setenv("TLLM_EXECUTOR_FRONTEND_ID", "1")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    monkeypatch.setenv("TEST_SETTING", "initial")
    with patch("tensorrt_llm.llmapi.llm.logger") as log:
        for name in ("TLLM_EXECUTOR_ATTACH_INFO", "TLLM_EXECUTOR_FRONTEND_ID", "TLLM_DISABLE_MPI"):
            with pytest.raises(ValueError, match=name) as exc:
                llm._process_env_overrides({"TEST_SETTING": "new-secret", name: ""})
            assert "secret" not in str(exc.value)
            assert os.environ["TEST_SETTING"] == "initial"
        assert os.environ["TLLM_EXECUTOR_ATTACH_INFO"] == attach

        # Outside offload, callers can still clear an inherited attachment.
        monkeypatch.delenv("TLLM_OFFLOAD_CLOCK_DIR")
        monkeypatch.setenv(
            "TLLM_EXECUTOR_ATTACH_INFO", '{"mode":"classic","hmac_key":"old-secret"}'
        )
        llm._process_env_overrides({"TLLM_EXECUTOR_ATTACH_INFO": "", "TEST_SETTING": "new-secret"})
        assert os.environ["TLLM_EXECUTOR_ATTACH_INFO"] == ""
        assert os.environ["TEST_SETTING"] == "new-secret"

        with pytest.raises(ValueError, match="Offload launch requires a local generation engine"):
            BaseLLM(
                model="unused",
                _offload_frontend_config={"dir": "unused"},
                env_overrides={"TLLM_EXECUTOR_ATTACH_INFO": "injected-secret"},
            )
        assert os.environ["TLLM_EXECUTOR_ATTACH_INFO"] == ""
        assert "secret" not in str(log.mock_calls)


def test_offload_frontend_ignores_engine_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.serve import _offload_frontend as frontend

    overrides = {"TLLM_EXECUTOR_ATTACH_INFO": "", "CUDA_VISIBLE_DEVICES": "0"}
    server = SimpleNamespace(
        type="gen", other_args={"model": "unused", "env_overrides": overrides.copy()}
    )
    config = SimpleNamespace(
        server_configs=[server], allow_request_chat_template=False, internal_request_auth_key=None
    )
    spec = dict(disagg_config_file="unused", instance_idx=0, gpus_per_node=2, host="local", port=1)
    monkeypatch.setenv("TLLM_OFFLOAD_FE_SPEC", json.dumps(spec))
    monkeypatch.delenv("TLLM_OFFLOAD_PARENT_PID", raising=False)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    monkeypatch.setattr(frontend, "parse_disagg_config_file", lambda path: config)
    monkeypatch.setattr(serve_mod, "_build_llm_args_from_disagg_server_cfg", lambda args: args)
    with patch.object(serve_mod, "launch_server") as launch:
        frontend.run_offload_attached_frontend()
    assert launch.call_args.kwargs["llm_args"] == {"model": "unused", "gpus_per_node": 2}
    assert server.other_args["env_overrides"] == overrides


def test_offload_request_queue_rejects_valid_result_heartbeat() -> None:
    from tensorrt_llm.executor._offload_session import derive_offload_keys
    from tensorrt_llm.executor.ipc import HmacVerificationError, ZeroMqQueue
    from tensorrt_llm.llmapi.engine_client import proxy
    from tensorrt_llm.llmapi.engine_client._offload_output import LauncherOutput

    keys = derive_offload_keys("test-key", "session", 1)
    launcher = Mock(
        _num_frontends=2,
        _offload_cfg=SimpleNamespace(bind_ip="127.0.0.1"),
        _multi_frontend_hmac=keys.frontend,
        _offload_request_hmac=keys.frontend_request,
        _enable_resource_governor=False,
    )
    launcher._serve_engine_queue_kwargs.return_value = {}
    with patch.object(proxy, "IpcQueue"), patch.object(proxy, "FusedIpcQueue") as result:
        result.side_effect = lambda address, **kwargs: Mock(address=address)
        queues = proxy.GenerationExecutorProxy._setup_queues(launcher)
    assert queues.request_queue_addr[1] == keys.frontend_request
    assert queues.result_queue_addr[1] == keys.frontend

    # Exercise the IPC codec without opening sockets or starting any workers.
    queue = ZeroMqQueue.__new__(ZeroMqQueue)
    queue.use_hmac_encryption = True
    queue.hmac_key = queues.result_queue_addr[1]
    heartbeat = LauncherOutput(0, "instance", 0, [])
    frame = queue._prepare_data(heartbeat)
    assert queue._parse_data(frame) == heartbeat
    queue.hmac_key = queues.request_queue_addr[1]
    with pytest.raises(HmacVerificationError):
        queue._parse_data(frame)
    assert queue._parse_data(queue._prepare_data(None)) is None


def test_init_multi_frontend_mode_detects_remote_attached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "127.0.0.1:50051")
    monkeypatch.delenv("TLLM_REMOTE_FRONTEND_ATTACHED", raising=False)

    launcher_mode = _init_multi_frontend_mode({"num_serve_frontends": 4}, enabled=True)
    assert launcher_mode.num_frontends == 4
    assert launcher_mode.is_attached_frontend is False
    assert launcher_mode.is_launcher is True

    # Explicit "0" or empty string must NOT enable remote attached mode.
    for falsy_val in ("0", "", "false"):
        monkeypatch.setenv("TLLM_REMOTE_FRONTEND_ATTACHED", falsy_val)
        non_attached = _init_multi_frontend_mode({"num_serve_frontends": 4}, enabled=True)
        assert non_attached.is_attached_frontend is False
        assert non_attached.is_launcher is True

    monkeypatch.setenv("TLLM_REMOTE_FRONTEND_ATTACHED", "1")
    attached_mode = _init_multi_frontend_mode({"num_serve_frontends": 4}, enabled=True)
    assert attached_mode.num_frontends == 4
    assert attached_mode.is_attached_frontend is True
    assert attached_mode.is_launcher is False

    # Without TLLM_ENGINE_ENDPOINT, TLLM_REMOTE_FRONTEND_ATTACHED alone must not trigger attach.
    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)
    local_mode = _init_multi_frontend_mode({"num_serve_frontends": 4}, enabled=True)
    assert local_mode.is_attached_frontend is False
    assert local_mode.is_launcher is True


def test_spawn_attached_frontends_remote_grpc_propagates_env_without_ipc_attach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawned: list[tuple[list[str], dict[str, str], tuple[int, ...]]] = []

    class _FakeChild:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def poll(self) -> int | None:
            return None

    def _fake_popen(
        argv: list[str],
        *,
        env: dict[str, str],
        pass_fds: list[int],
    ) -> _FakeChild:
        spawned.append((list(argv), dict(env), tuple(pass_fds)))
        ready_fd = int(env["TLLM_FRONTEND_READY_FD"])
        os.write(ready_fd, b"R")
        return _FakeChild(pid=1000 + len(spawned))

    monkeypatch.setattr("tensorrt_llm.serve._frontend_processes.subprocess.Popen", _fake_popen)
    monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "127.0.0.1:50051")
    monkeypatch.setenv("TLLM_EXECUTOR_ATTACH_INFO", "should-be-stripped")

    fake_executor = SimpleNamespace(
        is_external_grpc_engine=True,
        endpoint="127.0.0.1:50051",
    )
    fake_llm = SimpleNamespace(
        _executor=fake_executor,
        input_processor=SimpleNamespace(runs_without_gpu=True),
        args=SimpleNamespace(gpus_per_node=1),
    )

    children = _spawn_attached_frontends(
        fake_llm,
        3,
        extra_env={"TLLM_SERVE_LAUNCHER_UDS": "/tmp/launcher.sock"},
    )
    assert len(children) == 2
    assert len(spawned) == 2

    for idx, (argv, env, pass_fds) in enumerate(spawned, start=1):
        assert "--gpus_per_node" in argv
        assert env["TLLM_ENGINE_ENDPOINT"] == "127.0.0.1:50051"
        assert env["TLLM_REMOTE_FRONTEND_ATTACHED"] == "1"
        assert env["TLLM_EXECUTOR_FRONTEND_ID"] == str(idx)
        assert env["TLLM_DISABLE_MPI"] == "1"
        assert env["TLLM_SERVE_LAUNCHER_UDS"] == "/tmp/launcher.sock"
        assert "TLLM_EXECUTOR_ATTACH_INFO" not in env
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert len(pass_fds) == 1


def test_listen_on_launcher_uds_and_prometheus_dir_for_remote_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", "unused")
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    fake_llm = SimpleNamespace(
        _executor=SimpleNamespace(_multi_frontend_ipc_dir=str(tmp_path)),
        args=SimpleNamespace(return_perf_metrics=True, perf_metrics_output_dir=None),
    )
    sock, uds_path = serve_mod._listen_on_launcher_uds(fake_llm)
    try:
        assert Path(uds_path).parent == tmp_path
        assert Path(uds_path).exists()
        serve_mod._share_prometheus_multiproc_dir(fake_llm, os.path.dirname(uds_path))
        prom_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        assert prom_dir is not None
        assert Path(prom_dir).parent == tmp_path
        # Second call is a no-op (single shared directory across launcher and attached frontends).
        serve_mod._share_prometheus_multiproc_dir(fake_llm, os.path.dirname(uds_path))
        assert os.environ.get("PROMETHEUS_MULTIPROC_DIR") == prom_dir
    finally:
        sock.close()


# ---------------------------------------------------------------------------
# Custom router plugin registration, module:Class loader, strict ConversationRouter
# ---------------------------------------------------------------------------


class _DemoCustomRouter(RoundRobinRouter):
    def __init__(
        self,
        server_role: ServerRole,
        servers: list[str],
        metadata_server_cfg: object = None,
        metadata_server: object = None,
        *,
        custom_weight: float = 1.0,
        **kwargs: object,
    ) -> None:
        super().__init__(server_role, servers, metadata_server_cfg, metadata_server, **kwargs)
        self.custom_weight = custom_weight


class _DemoCustomConversationRouter(ConversationRouter):
    def __init__(
        self,
        server_role: ServerRole,
        servers: list[str] | None = None,
        metadata_server_cfg: object = None,
        metadata_server: object = None,
        *,
        custom_flag: bool = False,
        active_kv_ttl_s: float = 0.0,
        server_preparation_func: object = None,
        disagg_node_id: int = 0,
    ) -> None:
        super().__init__(
            server_role=server_role,
            servers=servers,
            metadata_server_cfg=metadata_server_cfg,
            metadata_server=metadata_server,
            active_kv_ttl_s=active_kv_ttl_s,
            server_preparation_func=server_preparation_func,
            disagg_node_id=disagg_node_id,
        )
        self.custom_flag = custom_flag


class _AbstractBrokenRouter(Router):
    pass


def test_register_and_create_custom_router_by_name() -> None:
    name = "unit_test_custom_rr"
    unregister_router(name)
    try:
        returned = register_router(name, _DemoCustomRouter)
        assert returned is _DemoCustomRouter
        assert get_registered_routers()[name] is _DemoCustomRouter

        # Duplicate registration without overwrite fails.
        with pytest.raises(ValueError, match="already registered"):
            register_router(name, _DemoCustomRouter)

        # Overwrite succeeds.
        register_router(name, _DemoCustomRouter, overwrite=True)

        router = create_router(
            RouterConfig(type="UNIT_TEST_CUSTOM_RR", args={"custom_weight": 2.5}),
            ["http://s0:8000", "http://s1:8000"],
        )
        assert isinstance(router, _DemoCustomRouter)
        assert router.custom_weight == 2.5
    finally:
        unregister_router(name)
    assert name not in get_registered_routers()


def test_register_router_rejects_builtin_override_and_invalid_classes() -> None:
    for builtin_name in ("round_robin", "load_balancing", "kv_cache_aware", "conversation"):
        with pytest.raises(ValueError, match="Cannot override built-in"):
            register_router(builtin_name, _DemoCustomRouter)

    with pytest.raises(ValueError, match="must not contain ':'"):
        register_router("pkg:cls", _DemoCustomRouter)

    with pytest.raises(ValueError, match="non-empty string"):
        register_router("   ", _DemoCustomRouter)

    bad_classes: tuple[object, ...] = (Router, _AbstractBrokenRouter, dict, "not-a-class")
    for bad_cls in bad_classes:
        with pytest.raises(ValueError, match="concrete subclass of Router"):
            register_router("bad_router_unit_test", bad_cls)


def test_create_router_loads_external_module_plugin_and_preserves_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod_name = "_unit_test_router_plugin_mod"
    fake_mod = types.ModuleType(mod_name)
    setattr(fake_mod, "MixedCaseRouter", _DemoCustomRouter)
    setattr(fake_mod, "MixedCaseConvRouter", _DemoCustomConversationRouter)
    setattr(fake_mod, "NotARouter", object)
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)

    # extract_router_config preserves mixed-case plugin specs while lowercasing built-ins.
    cfg = extract_router_config(
        {"router": {"type": f"{mod_name}:MixedCaseRouter", "custom_weight": 3.0}}
    )
    assert cfg.type == f"{mod_name}:MixedCaseRouter"
    router = create_router(cfg, ["http://s0:8000"])
    assert isinstance(router, _DemoCustomRouter)
    assert router.custom_weight == 3.0

    # Custom subclass of ConversationRouter may use active_kv_ttl_s.
    conv_cfg = RouterConfig(
        type=f"{mod_name}:MixedCaseConvRouter",
        args={"custom_flag": True, "active_kv_ttl_s": 5.0},
    )
    conv_router = create_router(conv_cfg, ["http://s0:8000"])
    assert isinstance(conv_router, _DemoCustomConversationRouter)
    assert conv_router.custom_flag is True

    # Invalid plugin specs and non-Router classes are rejected cleanly.
    for bad_spec in (
        "nonexistent_module_xyz_123:Cls",
        f"{mod_name}:MissingClass",
        f"{mod_name}:NotARouter",
        ":MissingModule",
        f"{mod_name}:",
        "bad-mod.name:Cls",
        "unregistered_router_name",
    ):
        with pytest.raises(ValueError):
            create_router(RouterConfig(type=bad_spec), ["http://s0:8000"])


def test_conversation_router_rejects_unknown_kwargs_and_accepts_extracted_config() -> None:
    bad_kwargs: dict[str, object] = {"unknown_typo_option": True}
    with pytest.raises(TypeError):
        ConversationRouter(
            server_role=ServerRole.CONTEXT,
            servers=["http://ctx0:8000"],
            **bad_kwargs,
        )

    with pytest.raises(TypeError):
        create_router(
            RouterConfig(type="conversation", args={"late_bind": True}),
            ["http://ctx0:8000"],
        )

    # Valid server_cfg with max_batch_size/max_num_tokens extracts cleanly for conversation router.
    disagg_cfg = extract_disagg_cfg(
        context_servers={
            "max_batch_size": 128,
            "max_num_tokens": 8192,
            "enable_tokenization_cache": True,
            "kv_cache_config": {"tokens_per_block": 64},
            "router": {"type": "Conversation", "active_kv_ttl_s": 10.0},
        }
    )
    router = create_router(disagg_cfg.ctx_router_config, ["http://ctx0:8000"])
    assert isinstance(router, ConversationRouter)


# ---------------------------------------------------------------------------
# 4-state kv_transfer_timeout_ms alignment (missing / None / 0 / positive)
# ---------------------------------------------------------------------------


def test_capability_cache_disagg_kv_transfer_timeout_ms_states() -> None:
    # State 1: non-disagg engine -> None (omitted from /server_info)
    non_disagg = CapabilityCache(pb.capabilities_pb2.Capabilities())
    assert non_disagg.disagg_kv_transfer_timeout_ms is None

    # State 3: disagg engine with proto3 uint32 default 0 -> 0 (explicitly unspecified)
    disagg_zero = pb.capabilities_pb2.Capabilities()
    disagg_zero.disagg.transfer_backend = "nixl"
    disagg_zero.disagg.phases.append(pb.common_pb2.PHASE_CONTEXT_ONLY)
    assert CapabilityCache(disagg_zero).disagg_kv_transfer_timeout_ms == 0

    # State 4: disagg engine with positive timeout -> positive int
    disagg_pos = pb.capabilities_pb2.Capabilities()
    disagg_pos.disagg.transfer_backend = "nixl"
    disagg_pos.disagg.phases.append(pb.common_pb2.PHASE_CONTEXT_ONLY)
    disagg_pos.disagg.kv_transfer_timeout_ms = 45000
    assert CapabilityCache(disagg_pos).disagg_kv_transfer_timeout_ms == 45000


@pytest.mark.parametrize(
    ("infos", "configured_ms", "expected_s"),
    [
        # State 1 (missing) with None configured
        ({"s0": {}}, None, None),
        # State 3 (0): proto3 unspecified -> conservatively fall back to configured
        ({"s0": {"kv_transfer_timeout_ms": 0}}, 60000.0, 60.0),
        ({"s0": {"kv_transfer_timeout_ms": 0}}, None, None),
        # Mixed {0, None}: 0 is unspecified, do NOT assume unbounded
        (
            {"s0": {"kv_transfer_timeout_ms": 0}, "s1": {"kv_transfer_timeout_ms": None}},
            30000.0,
            30.0,
        ),
        # State 4 (positive): smallest positive bound wins across mixed positive values
        (
            {"s0": {"kv_transfer_timeout_ms": 40000}, "s1": {"kv_transfer_timeout_ms": 12000}},
            60000.0,
            12.0,
        ),
    ],
)
def test_pooled_router_refresh_kv_timeout_four_states(
    infos: dict[str, dict[str, object]],
    configured_ms: float | None,
    expected_s: float | None,
) -> None:
    ctx_router = RoundRobinRouter(ServerRole.CONTEXT, list(infos.keys()))
    ctx_router._server_info.update(infos)
    gen_router = PooledLoadBalancingRouter(
        server_role=ServerRole.GENERATION,
        servers=["http://gen0:8000"],
        max_requests_per_server=2,
        kv_transfer_timeout_ms=configured_ms,
    )
    gen_router.set_context_router(ctx_router)
    gen_router._refresh_kv_timeout()
    assert gen_router._pool.kv_transfer_timeout_s == expected_s


@pytest.mark.parametrize("bad_timeout", [0, -100, True, float("inf"), float("nan")])
def test_pooled_router_rejects_invalid_configured_kv_timeout(bad_timeout: object) -> None:
    bad_kwargs: dict[str, object] = {"kv_transfer_timeout_ms": bad_timeout}
    with pytest.raises(ValueError, match="kv_transfer_timeout_ms"):
        PooledLoadBalancingRouter(
            server_role=ServerRole.GENERATION,
            servers=["http://gen0:8000"],
            max_requests_per_server=1,
            **bad_kwargs,
        )


# ---------------------------------------------------------------------------
# Periodic /server_info refresh for expiring GENERATION_FIRST tickets
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_router_refresh_server_infos_updates_ticket_and_retains_on_error() -> None:
    router = RoundRobinRouter(ServerRole.CONTEXT, ["http://ctx0:8000", "http://ctx1:8000"])
    router._prepared_ready_servers = {"http://ctx0:8000", "http://ctx1:8000"}
    router._health_check_timeout = None
    router._server_info = {
        "http://ctx0:8000": {
            "disaggregated_params": {"encoded_opaque_state": "ticket-v1"},
            "kv_transfer_timeout_ms": 30000,
        },
        "http://ctx1:8000": {"disaggregated_params": {"encoded_opaque_state": "ticket-old"}},
    }
    seen_timeouts: list[float | None] = []

    async def _fake_fetch(server: str, timeout: float | None) -> object:
        # Refresh must not hold router._lock while awaiting HTTP I/O.
        assert not router._lock.locked()
        seen_timeouts.append(timeout)
        if server == "http://ctx0:8000":
            return {"disaggregated_params": {"encoded_opaque_state": "ticket-v2"}}
        raise RuntimeError("transient error")

    router._fetch_server_info = AsyncMock(side_effect=_fake_fetch)
    await router.refresh_server_infos()
    assert all(t is not None and t > 0 for t in seen_timeouts)
    assert router.server_infos()["http://ctx0:8000"]["disaggregated_params"] == {
        "encoded_opaque_state": "ticket-v2"
    }
    # Missing kv_transfer_timeout_ms preserves the cached timeout.
    assert router.server_infos()["http://ctx0:8000"]["kv_transfer_timeout_ms"] == 30000
    # Failed refresh preserves the last known snapshot.
    assert router.server_infos()["http://ctx1:8000"]["disaggregated_params"] == {
        "encoded_opaque_state": "ticket-old"
    }

    # Empty disaggregated_params (e.g. during remote engine reconnect) keeps the cached ticket,
    # while a present kv_transfer_timeout_ms updates in place.
    router._fetch_server_info = AsyncMock(
        return_value={"disaggregated_params": {}, "kv_transfer_timeout_ms": 15000}
    )
    await router.refresh_server_infos()
    assert router.server_infos()["http://ctx0:8000"]["disaggregated_params"] == {
        "encoded_opaque_state": "ticket-v2"
    }
    assert router.server_infos()["http://ctx0:8000"]["kv_transfer_timeout_ms"] == 15000

    # Non-dict JSON payloads are ignored rather than corrupting _server_info.
    router._fetch_server_info = AsyncMock(return_value=["not-a-dict"])
    await router.refresh_server_infos()
    assert router.server_infos()["http://ctx0:8000"]["disaggregated_params"] == {
        "encoded_opaque_state": "ticket-v2"
    }


@pytest.mark.asyncio
async def test_router_monitor_refreshes_context_server_prepared_with_empty_disagg_params() -> None:
    import asyncio

    class _FakeMetadataServer:
        def get(self, key: str) -> dict[str, str]:
            del key
            return {"server_type": "context"}

    router = RoundRobinRouter(
        ServerRole.CONTEXT,
        ["http://ctx0:8000"],
        metadata_server=_FakeMetadataServer(),  # type: ignore[arg-type]
    )
    router.fetch_live_servers = AsyncMock(return_value={"k0": "http://ctx0:8000"})  # type: ignore[method-assign]
    router.check_servers_health = AsyncMock(return_value=["http://ctx0:8000"])  # type: ignore[method-assign]
    router._health_check_timeout = 1.0
    router._fetch_server_info = AsyncMock(
        side_effect=[
            {"disaggregated_params": {}},
            {"disaggregated_params": {"encoded_opaque_state": "ticket-after-reconnect"}},
        ]
    )
    await router.prepare_servers()
    assert router.server_infos()["http://ctx0:8000"]["disaggregated_params"] == {}

    original_sleep = asyncio.sleep

    async def _stop_after_one_poll(_delay: float) -> None:
        await original_sleep(0)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        # Patch asyncio.sleep inside router module to run exactly one monitor poll.
        from tensorrt_llm.serve import router as router_mod

        saved_sleep = router_mod.asyncio.sleep
        router_mod.asyncio.sleep = _stop_after_one_poll  # type: ignore[assignment]
        try:
            await router._monitor_servers(poll_interval=0.01)
        finally:
            router_mod.asyncio.sleep = saved_sleep

    assert router.server_infos()["http://ctx0:8000"]["disaggregated_params"] == {
        "encoded_opaque_state": "ticket-after-reconnect"
    }


@pytest.mark.asyncio
async def test_router_refresh_ignores_stale_response_after_server_readded() -> None:
    import asyncio

    router = RoundRobinRouter(ServerRole.CONTEXT, [])
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def _fetch(server: str, timeout: float | None) -> dict[str, object]:
        nonlocal calls
        del server, timeout
        calls += 1
        if calls == 1:
            return {"disaggregated_params": {"encoded_opaque_state": "ticket-reg1"}}
        if calls == 2:
            entered.set()
            await release.wait()
            return {"disaggregated_params": {"encoded_opaque_state": "stale-reg1-refresh"}}
        return {"disaggregated_params": {"encoded_opaque_state": "ticket-reg2"}}

    router._fetch_server_info = AsyncMock(side_effect=_fetch)
    assert await router.add_server("http://ctx0:8000") is True
    assert router.server_infos()["http://ctx0:8000"]["disaggregated_params"] == {
        "encoded_opaque_state": "ticket-reg1"
    }

    refresh_task = asyncio.create_task(router.refresh_server_infos())
    await asyncio.wait_for(entered.wait(), timeout=2.0)

    # Remove and re-add the same server while the older refresh is still awaiting HTTP I/O.
    await router.remove_server("http://ctx0:8000")
    assert await router.add_server("http://ctx0:8000") is True
    assert router.server_infos()["http://ctx0:8000"]["disaggregated_params"] == {
        "encoded_opaque_state": "ticket-reg2"
    }

    release.set()
    await asyncio.wait_for(refresh_task, timeout=2.0)
    # Stale refresh from registration 1 must NOT overwrite registration 2's snapshot.
    assert router.server_infos()["http://ctx0:8000"]["disaggregated_params"] == {
        "encoded_opaque_state": "ticket-reg2"
    }


@pytest.mark.asyncio
async def test_conversation_router_ignores_use_tokens_for_chat_and_generation_requests() -> None:
    from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest, CompletionRequest
    from tensorrt_llm.serve.openai_protocol import (
        DisaggregatedParams as ProtocolDisaggregatedParams,
    )

    servers = ["http://s0:8000", "http://s1:8000"]
    router = ConversationRouter(server_role=None, servers=servers, use_tokens=True)  # type: ignore[arg-type]
    requests = [
        ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hello world"}],
            disaggregated_params=ProtocolDisaggregatedParams(request_type="context_only"),
        ),
        CompletionRequest(
            model="m",
            prompt="hello world",
            disaggregated_params=ProtocolDisaggregatedParams(
                request_type="generation_only", ctx_request_id=1
            ),
        ),
        ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hello world"}],
            disaggregated_params=ProtocolDisaggregatedParams(
                request_type="generation_only", ctx_request_id=2
            ),
        ),
    ]
    for req in requests:
        selected, _info = await router.get_next_server(req)
        assert selected in servers
        await router.finish_request(req)


def test_extract_router_config_strips_builtin_whitespace() -> None:
    cfg = extract_router_config(
        {
            "kv_cache_config": {"tokens_per_block": 64},
            "enable_tokenization_cache": True,
            "router": {"type": " conversation "},
        }
    )
    assert cfg.type == "conversation"
    assert cfg.args["tokens_per_block"] == 64
    assert cfg.args["enable_tokenization_cache"] is True


def test_custom_router_plugin_rejects_dunder_and_skips_builtin_server_defaults() -> None:
    for bad_spec in ("__builtins__:dict", "tensorrt_llm.__init__:Router", "os:__name__"):
        with pytest.raises(ValueError, match="Invalid custom router plugin spec"):
            create_router(RouterConfig(type=bad_spec), ["http://ctx0:8000"])

    # Custom routers do not receive built-in server-level batching/KV defaults from server_cfg.
    disagg_cfg = extract_disagg_cfg(
        context_servers={
            "max_batch_size": 128,
            "max_num_tokens": 8192,
            "enable_tokenization_cache": True,
            "kv_cache_config": {"tokens_per_block": 64},
            "router": {"type": "my_custom_pkg.mod:MyRouter", "custom_flag": True},
        }
    )
    assert disagg_cfg.ctx_router_config is not None
    assert disagg_cfg.ctx_router_config.args == {"custom_flag": True}


@pytest.mark.asyncio
async def test_router_overlapping_prepare_preserves_success_when_later_attempt_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router = RoundRobinRouter(ServerRole.CONTEXT, ["http://ctx0:8000"])
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    calls = 0

    async def _fetch(server: str, timeout: float | None = None) -> dict[str, object]:
        nonlocal calls
        del timeout
        calls += 1
        if calls == 1:
            first_started.set()
            await release_first.wait()
            return {"disaggregated_params": {"ctx_info_endpoint": "nvlink://r0", "ticket": "t1"}}
        raise RuntimeError(f"transient failure for {server}")

    monkeypatch.setattr(router, "_fetch_server_info", _fetch)
    task1 = asyncio.create_task(router._prepare_server("http://ctx0:8000"))
    await first_started.wait()
    task2 = asyncio.create_task(router._prepare_server("http://ctx0:8000"))
    await task2
    release_first.set()
    await task1

    assert "http://ctx0:8000" in router.prepared_servers
    assert router._server_info["http://ctx0:8000"] == {
        "disaggregated_params": {"ctx_info_endpoint": "nvlink://r0", "ticket": "t1"}
    }

    # A slower overlapping prepare must not overwrite server_info populated by an earlier completion.
    router2 = RoundRobinRouter(ServerRole.CONTEXT, ["http://ctx1:8000"])
    slow_started = asyncio.Event()
    release_slow = asyncio.Event()
    calls2 = 0

    async def _fetch2(server: str, timeout: float | None = None) -> dict[str, object]:
        nonlocal calls2
        del server, timeout
        calls2 += 1
        if calls2 == 1:
            slow_started.set()
            await release_slow.wait()
            return {"disaggregated_params": {}}
        return {"disaggregated_params": {"ctx_info_endpoint": "nvlink://r1", "ticket": "fresh"}}

    monkeypatch.setattr(router2, "_fetch_server_info", _fetch2)
    slow_task = asyncio.create_task(router2._prepare_server("http://ctx1:8000"))
    await slow_started.wait()
    fast_task = asyncio.create_task(router2._prepare_server("http://ctx1:8000"))
    await fast_task
    release_slow.set()
    await slow_task

    assert "http://ctx1:8000" in router2.prepared_servers
    assert router2._server_info["http://ctx1:8000"] == {
        "disaggregated_params": {"ctx_info_endpoint": "nvlink://r1", "ticket": "fresh"}
    }


def test_router_plugin_rejects_builtin_module_and_handles_explicit_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from tensorrt_llm.llmapi.disagg_utils import BUILTIN_ROUTER_TYPES
    from tensorrt_llm.serve.router import (
        _BUILTIN_ROUTERS,
        CoordinatorDelegatingRouter,
        PooledLoadBalancingRouter,
        Router,
    )

    # Single source of truth between disagg_utils and router registry.
    assert frozenset(_BUILTIN_ROUTERS) == BUILTIN_ROUTER_TYPES

    # Internal tensorrt_llm.serve.router classes cannot bypass create_router guards via plugin spec.
    for spec in (
        "tensorrt_llm.serve.router:PooledLoadBalancingRouter",
        "tensorrt_llm.serve.router:CoordinatorDelegatingRouter",
        "tensorrt_llm.serve.router:LoadBalancingRouter",
    ):
        with pytest.raises(ValueError, match="Built-in router module"):
            create_router(RouterConfig(type=spec), ["http://ctx0:8000"])

    # Re-exported built-in classes in another module are also rejected.
    reexport_mod = types.ModuleType("_fake_reexport_router_mod")
    reexport_mod.Pooled = PooledLoadBalancingRouter  # type: ignore[attr-defined]
    reexport_mod.Coord = CoordinatorDelegatingRouter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_fake_reexport_router_mod", reexport_mod)
    for spec in ("_fake_reexport_router_mod:Pooled", "_fake_reexport_router_mod:Coord"):
        with pytest.raises(ValueError, match="Built-in router class"):
            create_router(RouterConfig(type=spec), ["http://ctx0:8000"])

    # register_router enforces the same built-in class guard.
    with pytest.raises(ValueError, match="Built-in router class"):
        register_router("alias_pooled_unit_test", PooledLoadBalancingRouter)

    # Custom router plugin with explicit __init__ (no **kwargs and no disagg_node_id) works cleanly.
    class _StrictInitRouter(Router):
        def __init__(
            self,
            server_role: ServerRole,
            servers: list[str],
            metadata_server_cfg: object = None,
            metadata_server: object = None,
            server_preparation_func: object = None,
            *,
            custom_tag: str = "default",
        ) -> None:
            super().__init__(
                server_role,
                servers,
                metadata_server_cfg,  # type: ignore[arg-type]
                metadata_server,  # type: ignore[arg-type]
                server_preparation_func=server_preparation_func,  # type: ignore[arg-type]
            )
            self.custom_tag = custom_tag

        def _on_servers_updated(self, old_servers: list[str], new_servers: list[str]) -> None:
            del old_servers, new_servers

        async def get_next_server(
            self,
            request: object,
            exclude_server: str | None = None,
            req_id: int | None = None,
        ) -> tuple[str, dict[str, object]]:
            del request, exclude_server, req_id
            return self._servers[0], {}

        async def finish_request(
            self,
            request: object,
            session: object = None,
            success: bool = True,
            req_id: int | None = None,
        ) -> None:
            del request, session, success, req_id

    strict_mod = types.ModuleType("_fake_strict_init_router_mod")
    _StrictInitRouter.__module__ = "_fake_strict_init_router_mod"
    strict_mod.StrictInitRouter = _StrictInitRouter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_fake_strict_init_router_mod", strict_mod)

    created = create_router(
        RouterConfig(
            type="_fake_strict_init_router_mod:StrictInitRouter",
            args={"custom_tag": "strict-ok"},
            server_role=ServerRole.CONTEXT,
        ),
        ["http://ctx0:8000"],
        disagg_node_id=3,
    )
    assert isinstance(created, _StrictInitRouter)
    assert created.custom_tag == "strict-ok"


@pytest.mark.asyncio
async def test_router_add_server_failure_cleans_reg_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router = RoundRobinRouter(ServerRole.CONTEXT, [])

    async def _always_fail(server: str, timeout: float | None = None) -> dict[str, object]:
        del timeout
        raise RuntimeError(f"unreachable {server}")

    monkeypatch.setattr(router, "_fetch_server_info", _always_fail)
    for idx in range(5):
        added = await router.add_server(f"http://bad-{idx}:8000")
        assert added is False
    assert router._server_reg_tokens == {}
    assert router._active_prepares == {}

    # Cross-generation remove/re-add overlap: a slow prepare from generation 1 must not prevent
    # a failing generation-2 add_server() from cleaning up its own registration token.
    router2 = RoundRobinRouter(ServerRole.CONTEXT, ["http://ctx0:8000"])
    gen1_started = asyncio.Event()
    release_gen1 = asyncio.Event()
    attempt = 0

    async def _gen_overlap_fetch(server: str, timeout: float | None = None) -> dict[str, object]:
        nonlocal attempt
        del timeout
        attempt += 1
        if attempt == 1:
            gen1_started.set()
            await release_gen1.wait()
            return {"disaggregated_params": {}}
        raise RuntimeError(f"gen2 unreachable {server}")

    monkeypatch.setattr(router2, "_fetch_server_info", _gen_overlap_fetch)
    gen1_task = asyncio.create_task(router2._prepare_server("http://ctx0:8000"))
    try:
        await asyncio.wait_for(gen1_started.wait(), timeout=2.0)
        await router2.remove_server("http://ctx0:8000")
        assert await router2.add_server("http://ctx0:8000") is False
        assert router2._server_reg_tokens == {}
    finally:
        release_gen1.set()
        try:
            await asyncio.wait_for(gen1_task, timeout=2.0)
        except asyncio.TimeoutError:
            gen1_task.cancel()
            await asyncio.gather(gen1_task, return_exceptions=True)
            raise
    assert router2._server_reg_tokens == {}
    assert router2._active_prepares == {}
    assert "http://ctx0:8000" not in router2.prepared_servers
    assert "http://ctx0:8000" not in router2.server_infos()
    assert "http://ctx0:8000" not in router2.servers

    # KvCacheAwareRouter config mismatch rejection must clean up _server_reg_tokens even when an
    # earlier generation's prepare for the same server URL is still suspended.
    from tensorrt_llm.serve.router import KvCacheAwareRouter

    kv_router = KvCacheAwareRouter(ServerRole.CONTEXT, ["http://kv-bad:8000"], tokens_per_block=32)
    kv_gen1_started = asyncio.Event()
    kv_release_gen1 = asyncio.Event()
    kv_attempt = 0

    async def _mismatch_fetch(server: str, timeout: float | None = None) -> dict[str, object]:
        nonlocal kv_attempt
        del server, timeout
        kv_attempt += 1
        if kv_attempt == 1:
            kv_gen1_started.set()
            await kv_release_gen1.wait()
            return {"tokens_per_block": 32}
        return {"tokens_per_block": 48}

    monkeypatch.setattr(kv_router, "_fetch_server_info", _mismatch_fetch)
    kv_gen1_task = asyncio.create_task(kv_router._prepare_server("http://kv-bad:8000"))
    try:
        await asyncio.wait_for(kv_gen1_started.wait(), timeout=2.0)
        await kv_router.remove_server("http://kv-bad:8000")
        with pytest.raises(RuntimeError, match="tokens_per_block mismatch"):
            await kv_router.add_server("http://kv-bad:8000")
        assert kv_router._server_reg_tokens == {}
    finally:
        kv_release_gen1.set()
        try:
            await asyncio.wait_for(kv_gen1_task, timeout=2.0)
        except asyncio.TimeoutError:
            kv_gen1_task.cancel()
            await asyncio.gather(kv_gen1_task, return_exceptions=True)
            raise
    assert kv_router._server_reg_tokens == {}
    assert kv_router._active_prepares == {}
    assert kv_router._server_state == {}
    assert "http://kv-bad:8000" not in kv_router.prepared_servers
    assert "http://kv-bad:8000" not in kv_router.server_infos()
    assert "http://kv-bad:8000" not in kv_router.servers

    # Unknown kv_cache_hash_algo rejection must also clean up via _accept_server_info.
    kv_algo_router = KvCacheAwareRouter(ServerRole.CONTEXT, [], tokens_per_block=32)

    async def _unknown_algo_fetch(server: str, timeout: float | None = None) -> dict[str, object]:
        del server, timeout
        return {"tokens_per_block": 32, "kv_cache_hash_algo": "unsupported_algo_v99"}

    monkeypatch.setattr(kv_algo_router, "_fetch_server_info", _unknown_algo_fetch)
    with pytest.raises(RuntimeError, match="Unknown kv_cache_hash_algo"):
        await kv_algo_router.add_server("http://kv-algo:8000")
    assert kv_algo_router._prepared_ready_servers == set()
    assert kv_algo_router._server_info == {}
    assert kv_algo_router._server_reg_tokens == {}
    assert kv_algo_router._active_prepares == {}
    assert kv_algo_router._server_state == {}

    # Cancelling an in-flight add_server must also unstage _server_state.
    kv_cancel_router = KvCacheAwareRouter(ServerRole.CONTEXT, [], tokens_per_block=32)
    cancel_started = asyncio.Event()

    async def _cancel_fetch(server: str, timeout: float | None = None) -> dict[str, object]:
        del server, timeout
        cancel_started.set()
        await asyncio.Event().wait()
        return {}

    monkeypatch.setattr(kv_cancel_router, "_fetch_server_info", _cancel_fetch)
    cancel_task = asyncio.create_task(kv_cancel_router.add_server("http://kv-cancel:8000"))
    await asyncio.wait_for(cancel_started.wait(), timeout=2.0)
    cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_task
    assert kv_cancel_router._server_reg_tokens == {}
    assert kv_cancel_router._active_prepares == {}
    assert kv_cancel_router._server_state == {}

    # Same-generation overlapping add_server on KvCacheAwareRouter: a failing second attempt must
    # preserve both the shared registration token and staged _server_state for the in-flight first.
    router_same = KvCacheAwareRouter(ServerRole.CONTEXT, [], tokens_per_block=32)
    same_started = asyncio.Event()
    release_same = asyncio.Event()
    same_attempt = 0

    async def _same_gen_fetch(server: str, timeout: float | None = None) -> dict[str, object]:
        nonlocal same_attempt
        del timeout
        same_attempt += 1
        if same_attempt == 1:
            same_started.set()
            await release_same.wait()
            return {
                "tokens_per_block": 32,
                "kv_cache_hash_algo": "v2_sha256",
                "disaggregated_params": {"ticket": "ok"},
            }
        raise RuntimeError(f"transient failure for {server}")

    monkeypatch.setattr(router_same, "_fetch_server_info", _same_gen_fetch)
    first_add = asyncio.create_task(router_same.add_server("http://ctx-same:8000"))
    try:
        await asyncio.wait_for(same_started.wait(), timeout=2.0)
        assert await router_same.add_server("http://ctx-same:8000") is False
        assert "http://ctx-same:8000" in router_same._server_reg_tokens
        assert "http://ctx-same:8000" in router_same._server_state
    finally:
        release_same.set()
        try:
            first_result = await asyncio.wait_for(first_add, timeout=2.0)
        except asyncio.TimeoutError:
            first_add.cancel()
            await asyncio.gather(first_add, return_exceptions=True)
            raise
    assert first_result is True
    assert "http://ctx-same:8000" in router_same.servers
    assert "http://ctx-same:8000" in router_same.prepared_servers
    assert await router_same._server_state["http://ctx-same:8000"].get_hash_algo() == "v2_sha256"
    assert router_same._active_prepares == {}
