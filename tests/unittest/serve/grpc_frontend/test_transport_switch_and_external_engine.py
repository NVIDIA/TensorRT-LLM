# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU unit & ASGI E2E tests for the DQ-4 transport switch, managed launcher, and external engine.

Covers:
1. Full DQ-4 environment-variable matrix (``TLLM_ENGINE_TRANSPORT`` x ``TLLM_ENGINE_PROTO_MODE``)
   plus offline ``GenerationExecutorProxy`` / ``GenerationExecutorFrontendProxy`` rejection of
   ``TLLM_ENGINE_TRANSPORT=grpc``.
2. ``commands/serve.py`` routing and ``launch_managed_grpc_serve`` unit tests verifying that the
   managed engine child receives ``TLLM_ENGINE_TRANSPORT=zmq`` and is torn down cleanly.
3. Standalone external custom-engine subprocess (pure CPU, implementing ONLY ``trtllm.engine.v1``
   gRPC with zero TRT-LLM engine internals) attached to ``ServeEngineLLM`` + ``OpenAIServer`` over
   ASGI ``httpx.AsyncClient`` for ``/health``, ``/server_info``, ``/v1/completions``,
   ``/v1/chat/completions`` (non-streaming & streaming), ``/v1/responses``, unsupported-capability
   HTTP 400 fail-fast, and client-disconnect cancellation.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from click.testing import CliRunner
from pydantic import BaseModel, Field

from tensorrt_llm.executor.zmq_wire.transport import (
    ENGINE_TRANSPORT_ENV_VAR,
    get_engine_transport,
    get_zmq_wire_mode,
    validate_engine_transport_and_proto_mode,
)

# grpc.aio's CyGRPC poller thread outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

_REPO_ROOT = Path(__file__).resolve().parents[4]


# ---------------------------------------------------------------------------
# 1. DQ-4 strict dual-switch environment variable matrix & offline LLM() guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("transport_env", "expected"),
    [
        (None, "zmq"),
        ("", "zmq"),
        ("zmq", "zmq"),
        ("ZMQ", "zmq"),
        ("  zmq  ", "zmq"),
        ("grpc", "grpc"),
        ("GRPC", "grpc"),
        ("  GrPc ", "grpc"),
    ],
)
def test_get_engine_transport_valid_values(
    monkeypatch: pytest.MonkeyPatch,
    transport_env: str | None,
    expected: str,
) -> None:
    if transport_env is None:
        monkeypatch.delenv(ENGINE_TRANSPORT_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(ENGINE_TRANSPORT_ENV_VAR, transport_env)
    assert get_engine_transport() == expected


@pytest.mark.parametrize("bad_transport", ["tcp", "ipc", "http", "1", "true", "auto", "off"])
def test_get_engine_transport_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
    bad_transport: str,
) -> None:
    monkeypatch.setenv(ENGINE_TRANSPORT_ENV_VAR, bad_transport)
    with pytest.raises(ValueError, match=ENGINE_TRANSPORT_ENV_VAR):
        get_engine_transport()


@pytest.mark.parametrize(
    ("transport_env", "proto_env", "expected"),
    [
        (None, None, ("zmq", "off")),
        ("", "", ("zmq", "off")),
        ("zmq", "off", ("zmq", "off")),
        ("zmq", "0", ("zmq", "off")),
        ("zmq", "false", ("zmq", "off")),
        ("zmq", "auto", ("zmq", "auto")),
        ("zmq", "1", ("zmq", "auto")),
        ("zmq", "strict", ("zmq", "strict")),
        ("grpc", "strict", ("grpc", "strict")),
        ("GRPC", "STRICT", ("grpc", "strict")),
        (" grpc ", " strict ", ("grpc", "strict")),
    ],
)
def test_dq4_valid_transport_and_proto_mode_matrix(
    monkeypatch: pytest.MonkeyPatch,
    transport_env: str | None,
    proto_env: str | None,
    expected: tuple[str, str],
) -> None:
    if transport_env is None:
        monkeypatch.delenv(ENGINE_TRANSPORT_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(ENGINE_TRANSPORT_ENV_VAR, transport_env)
    if proto_env is None:
        monkeypatch.delenv("TLLM_ENGINE_PROTO_MODE", raising=False)
    else:
        monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", proto_env)

    assert validate_engine_transport_and_proto_mode() == expected
    assert get_zmq_wire_mode() == expected[1]


@pytest.mark.parametrize(
    "proto_env",
    [None, "", "0", "off", "false", "1", "true", "auto", "bogus"],
)
def test_dq4_grpc_without_explicit_strict_raises(
    monkeypatch: pytest.MonkeyPatch,
    proto_env: str | None,
) -> None:
    """DQ-4: TLLM_ENGINE_TRANSPORT=grpc requires EXPLICIT TLLM_ENGINE_PROTO_MODE=strict."""
    monkeypatch.setenv(ENGINE_TRANSPORT_ENV_VAR, "grpc")
    if proto_env is None:
        monkeypatch.delenv("TLLM_ENGINE_PROTO_MODE", raising=False)
    else:
        monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", proto_env)

    with pytest.raises(ValueError, match="TLLM_ENGINE_PROTO_MODE=strict"):
        validate_engine_transport_and_proto_mode()


def test_dq4_override_arguments_bypass_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENGINE_TRANSPORT_ENV_VAR, "grpc")
    monkeypatch.delenv("TLLM_ENGINE_PROTO_MODE", raising=False)

    assert validate_engine_transport_and_proto_mode("zmq", "auto") == ("zmq", "auto")
    assert validate_engine_transport_and_proto_mode("grpc", "strict") == ("grpc", "strict")
    with pytest.raises(ValueError, match="TLLM_ENGINE_PROTO_MODE=strict"):
        validate_engine_transport_and_proto_mode("grpc", "auto")


def test_offline_executor_proxies_reject_grpc_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline GenerationExecutorProxy & FrontendProxy fail fast when transport=grpc."""
    proxy_mod = pytest.importorskip("tensorrt_llm.llmapi.engine_client.proxy")

    monkeypatch.setenv(ENGINE_TRANSPORT_ENV_VAR, "grpc")
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")

    with pytest.raises(ValueError, match="TLLM_ENGINE_TRANSPORT=grpc"):
        proxy_mod.GenerationExecutorProxy(worker_kwargs={})

    attach_info = {
        "result_addrs": ["ipc:///tmp/r0", "ipc:///tmp/r1"],
        "request_addr": "ipc:///tmp/req",
        "hmac_key": "00" * 32,
    }
    with pytest.raises(ValueError, match="TLLM_ENGINE_TRANSPORT=grpc"):
        proxy_mod.GenerationExecutorFrontendProxy(attach_info=attach_info, frontend_id=1)


# ---------------------------------------------------------------------------
# 2. CLI routing & managed-mode launcher unit tests
# ---------------------------------------------------------------------------


def _run_serve_cli_with_mocks(
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    *,
    env: Mapping[str, str | None] = (),
) -> tuple[object, dict[str, list[dict[str, object]]]]:
    """Invoke ``commands/serve.py`` with launchers stubbed out to verify routing & env setup."""
    serve_mod = pytest.importorskip("tensorrt_llm.commands.serve")
    launch_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.launch")

    for k, v in dict(env).items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)

    calls: dict[str, list[dict[str, object]]] = {
        "launch_server": [],
        "launch_engine_frontend": [],
        "launch_managed_grpc_serve": [],
        "launch_engine_grpc_server": [],
    }

    def _rec(name: str):
        def _fn(*pargs: object, **kwargs: object) -> None:
            calls[name].append(
                {
                    "args": pargs,
                    "kwargs": kwargs,
                    "env_transport": os.environ.get(ENGINE_TRANSPORT_ENV_VAR),
                }
            )

        return _fn

    monkeypatch.setattr(serve_mod, "get_is_diffusion_only_model", lambda _m: False)
    monkeypatch.setattr(serve_mod, "parse_metadata_server_config_file", lambda _p: None)
    monkeypatch.setattr(serve_mod, "_check_context_only_settings", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        serve_mod,
        "_provision_kv_cache_pool",
        lambda llm_args, owns_engine=True: _null_cm(llm_args),
    )
    monkeypatch.setattr(serve_mod, "launch_server", _rec("launch_server"))
    monkeypatch.setattr(launch_mod, "launch_engine_frontend", _rec("launch_engine_frontend"))
    monkeypatch.setattr(launch_mod, "launch_managed_grpc_serve", _rec("launch_managed_grpc_serve"))

    grpc_engine_server_mod = pytest.importorskip("tensorrt_llm.commands.serve_cli._engine_grpc")
    monkeypatch.setattr(
        grpc_engine_server_mod,
        "launch_engine_grpc_server",
        _rec("launch_engine_grpc_server"),
    )

    runner = CliRunner()
    result = runner.invoke(serve_mod.serve, args, catch_exceptions=True)
    return result, calls


@contextmanager
def _null_cm(value: object) -> Iterator[object]:
    yield value


def test_serve_cli_fails_fast_on_grpc_without_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    result, calls = _run_serve_cli_with_mocks(
        monkeypatch,
        ["dummy-model", "--gpus_per_node", "1"],
        env={ENGINE_TRANSPORT_ENV_VAR: "grpc", "TLLM_ENGINE_PROTO_MODE": "auto"},
    )
    assert result.exit_code != 0
    # Invalid transport/proto env combination surfaces as click.UsageError (exit code 2), not raw ValueError.
    assert result.exit_code == 2
    assert not isinstance(result.exception, ValueError)
    assert "TLLM_ENGINE_PROTO_MODE=strict" in result.output
    assert all(not v for v in calls.values())


def test_serve_cli_routes_managed_grpc_serve_under_strict_dual_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, calls = _run_serve_cli_with_mocks(
        monkeypatch,
        ["dummy-model", "--gpus_per_node", "1", "--port", "8123"],
        env={ENGINE_TRANSPORT_ENV_VAR: "grpc", "TLLM_ENGINE_PROTO_MODE": "strict"},
    )
    assert result.exit_code == 0, f"Unexpected CLI failure: {result.output} / {result.exception!r}"
    assert len(calls["launch_managed_grpc_serve"]) == 1
    assert not calls["launch_server"]
    assert not calls["launch_engine_frontend"]
    kw = calls["launch_managed_grpc_serve"][0]["kwargs"]
    assert kw["port"] == 8123
    # When timeouts are omitted in managed mode, forward None so launcher falls back to
    # facade defaults (1800.0s ready / 5.0s control).
    assert kw["ready_timeout"] is None
    assert kw["control_timeout"] is None


def test_serve_cli_managed_grpc_allows_timeouts_and_rejects_media_io_kwargs_and_visual_gen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Managed gRPC CLI validation (P2/A-03): timeouts allowed; media_io_kwargs & VisualGen rejected."""
    strict_env = {ENGINE_TRANSPORT_ENV_VAR: "grpc", "TLLM_ENGINE_PROTO_MODE": "strict"}

    # 1) Explicit --engine-ready-timeout & --engine-control-timeout are accepted in managed gRPC mode.
    res_ok, calls_ok = _run_serve_cli_with_mocks(
        monkeypatch,
        [
            "dummy-model",
            "--gpus_per_node",
            "1",
            "--engine-ready-timeout",
            "600",
            "--engine-control-timeout",
            "15",
        ],
        env=strict_env,
    )
    assert res_ok.exit_code == 0, f"Unexpected CLI failure: {res_ok.output} / {res_ok.exception!r}"
    assert len(calls_ok["launch_managed_grpc_serve"]) == 1
    kw = calls_ok["launch_managed_grpc_serve"][0]["kwargs"]
    assert kw["ready_timeout"] == 600.0
    assert kw["control_timeout"] == 15.0

    # 2) --media_io_kwargs is rejected in managed gRPC mode.
    res_media, calls_media = _run_serve_cli_with_mocks(
        monkeypatch,
        [
            "dummy-model",
            "--gpus_per_node",
            "1",
            "--media_io_kwargs",
            '{"image": {"resize": true}}',
        ],
        env=strict_env,
    )
    assert res_media.exit_code == 2
    assert "--media_io_kwargs" in res_media.output
    assert all(not v for v in calls_media.values())

    # 3) VisualGen is rejected under TLLM_ENGINE_TRANSPORT=grpc.
    res_vg, calls_vg = _run_serve_cli_with_mocks(
        monkeypatch,
        ["dummy-model", "--gpus_per_node", "1", "--enable_visual_gen"],
        env=strict_env,
    )
    assert res_vg.exit_code == 2
    assert "VisualGen" in res_vg.output
    assert all(not v for v in calls_vg.values())


def test_serve_cli_routes_engine_endpoint_to_launch_engine_frontend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, calls = _run_serve_cli_with_mocks(
        monkeypatch,
        [
            "dummy-model",
            "--engine-endpoint",
            "127.0.0.1:50051",
            "--engine-ready-timeout",
            "45",
            "--engine-control-timeout",
            "12",
        ],
        env={ENGINE_TRANSPORT_ENV_VAR: None, "TLLM_ENGINE_PROTO_MODE": None},
    )
    assert result.exit_code == 0, f"Unexpected CLI failure: {result.output} / {result.exception!r}"
    assert len(calls["launch_engine_frontend"]) == 1
    assert not calls["launch_managed_grpc_serve"]
    kw = calls["launch_engine_frontend"][0]["kwargs"]
    assert kw["endpoint"] == "127.0.0.1:50051"
    assert kw["ready_timeout"] == 45.0
    assert kw["control_timeout"] == 12.0


def test_serve_cli_omitted_timeouts_forward_none_and_fall_back_to_facade_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitted CLI timeouts pass None and fall back to facade defaults (1800.0s / 5.0s)."""
    facade_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.facade")
    launch_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.launch")
    multi_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.multi_frontend")

    assert facade_mod.DEFAULT_READY_TIMEOUT_S == 1800.0
    assert facade_mod.DEFAULT_CONTROL_TIMEOUT_S == 5.0

    # 1) --engine-endpoint path forwards None for both timeouts.
    with monkeypatch.context() as mp_cli:
        res_ext, calls_ext = _run_serve_cli_with_mocks(
            mp_cli,
            ["dummy-model", "--engine-endpoint", "127.0.0.1:50051"],
            env={ENGINE_TRANSPORT_ENV_VAR: None, "TLLM_ENGINE_PROTO_MODE": None},
        )
    assert res_ext.exit_code == 0, (
        f"Unexpected CLI failure: {res_ext.output} / {res_ext.exception!r}"
    )
    assert len(calls_ext["launch_engine_frontend"]) == 1
    ext_kw = calls_ext["launch_engine_frontend"][0]["kwargs"]
    assert ext_kw["ready_timeout"] is None
    assert ext_kw["control_timeout"] is None

    # 2) launch_engine_frontend(ready_timeout=None, control_timeout=None) resolves to 1800.0s / 5.0s.
    captured_single: list[dict[str, object]] = []
    monkeypatch.setattr(
        launch_mod,
        "launch_engine_client_server",
        lambda *_a, **kw: captured_single.append(kw),
    )
    launch_mod.launch_engine_frontend(
        host="127.0.0.1",
        port=8125,
        llm_args={"model": "dummy-model", "num_serve_frontends": 1},
        endpoint="127.0.0.1:50051",
        ready_timeout=None,
        control_timeout=None,
    )
    assert len(captured_single) == 1
    assert captured_single[0]["ready_timeout"] == 1800.0
    assert captured_single[0]["control_timeout"] == 5.0

    # 3) launch_managed_grpc_serve(ready_timeout=None, control_timeout=None) resolves to 1800.0s / 5.0s.
    monkeypatch.setenv(ENGINE_TRANSPORT_ENV_VAR, "grpc")
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setenv(launch_mod.MANAGED_ENGINE_ENDPOINT_ENV, "127.0.0.1:50051")
    captured_managed: list[dict[str, object]] = []
    monkeypatch.setattr(
        multi_mod,
        "launch_frontends",
        lambda cfg: captured_managed.append(
            {"ready_timeout": cfg.ready_timeout, "control_timeout": cfg.control_timeout}
        ),
    )
    launch_mod.launch_managed_grpc_serve(
        host="127.0.0.1",
        port=8126,
        llm_args={"model": "dummy-model", "num_serve_frontends": 1},
        ready_timeout=None,
        control_timeout=None,
    )
    assert captured_managed == [{"ready_timeout": 1800.0, "control_timeout": 5.0}]


def test_serve_cli_engine_grpc_server_forces_inner_transport_zmq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--grpc --grpc-protocol engine resets TLLM_ENGINE_TRANSPORT=zmq for inner PyTorchLLM."""
    result, calls = _run_serve_cli_with_mocks(
        monkeypatch,
        ["dummy-model", "--gpus_per_node", "1", "--grpc", "--grpc-protocol", "engine"],
        env={ENGINE_TRANSPORT_ENV_VAR: "grpc", "TLLM_ENGINE_PROTO_MODE": "strict"},
    )
    assert result.exit_code == 0, f"Unexpected CLI failure: {result.output} / {result.exception!r}"
    assert len(calls["launch_engine_grpc_server"]) == 1
    rec = calls["launch_engine_grpc_server"][0]
    assert rec["env_transport"] == "zmq"
    llm_args = rec["args"][2]
    assert isinstance(llm_args, dict)
    assert llm_args["env_overrides"][ENGINE_TRANSPORT_ENV_VAR] == "zmq"


@pytest.mark.parametrize(
    "flag",
    ["--engine-ready-timeout", "--engine-control-timeout"],
)
def test_serve_cli_rejects_timeouts_without_engine_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
) -> None:
    result, calls = _run_serve_cli_with_mocks(
        monkeypatch,
        ["dummy-model", "--gpus_per_node", "1", flag, "10"],
        env={ENGINE_TRANSPORT_ENV_VAR: None, "TLLM_ENGINE_PROTO_MODE": None},
    )
    assert result.exit_code == 2
    assert f"{flag} requires --engine-endpoint or TLLM_ENGINE_TRANSPORT=grpc" in result.output
    assert all(not v for v in calls.values())


@pytest.mark.parametrize(
    "flag",
    ["--engine-ready-timeout", "--engine-control-timeout"],
)
@pytest.mark.parametrize("bad_value", ["0", "-1", "inf", "nan"])
@pytest.mark.parametrize(
    ("mode_args", "env"),
    [
        (
            ["--engine-endpoint", "127.0.0.1:50051"],
            {ENGINE_TRANSPORT_ENV_VAR: None, "TLLM_ENGINE_PROTO_MODE": None},
        ),
        (
            ["--gpus_per_node", "1"],
            {ENGINE_TRANSPORT_ENV_VAR: "grpc", "TLLM_ENGINE_PROTO_MODE": "strict"},
        ),
    ],
)
def test_serve_cli_rejects_non_positive_or_non_finite_timeouts(
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
    bad_value: str,
    mode_args: list[str],
    env: Mapping[str, str | None],
) -> None:
    result, calls = _run_serve_cli_with_mocks(
        monkeypatch,
        ["dummy-model", *mode_args, flag, bad_value],
        env=env,
    )
    assert result.exit_code == 2
    assert f"{flag} must be a finite number greater than 0" in result.output
    assert all(not v for v in calls.values())


def test_launch_managed_grpc_serve_child_env_and_clean_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Managed launcher spawns engine child with TLLM_ENGINE_TRANSPORT=zmq and tears it down."""
    launch_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.launch")
    assert hasattr(launch_mod, "launch_managed_grpc_serve")

    monkeypatch.setenv(ENGINE_TRANSPORT_ENV_VAR, "grpc")
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")

    spawned: list[dict[str, object]] = []
    frontend_calls: list[dict[str, object]] = []

    class _FakeChildProc:
        def __init__(self, pid: int = 424242) -> None:
            self.pid = pid
            self.terminated = False
            self.killed = False
            self.waited = False
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = 0

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        def wait(self, timeout: float | None = None) -> int:
            self.waited = True
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

        def is_alive(self) -> bool:
            return self.returncode is None

        def join(self, timeout: float | None = None) -> None:
            self.waited = True
            if self.returncode is None:
                self.returncode = 0

    fake_child = _FakeChildProc()

    def _fake_popen(cmd: object, *args: object, **kwargs: object) -> _FakeChildProc:
        spawned.append({"kind": "popen", "cmd": cmd, "kwargs": kwargs})
        return fake_child

    def _fake_launch_frontend(*args: object, **kwargs: object) -> None:
        frontend_calls.append({"args": args, "kwargs": kwargs})
        # Simulate frontend exit to exercise the finally/teardown path.
        raise RuntimeError("frontend-stop-sentinel")

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(launch_mod, "launch_engine_frontend", _fake_launch_frontend)
    monkeypatch.setattr(
        launch_mod,
        "_wait_for_managed_engine_ready",
        lambda *_a, **_kw: "unix:///tmp/fake-managed-engine.sock",
    )

    with pytest.raises(RuntimeError, match="frontend-stop-sentinel"):
        launch_mod.launch_managed_grpc_serve(
            host="127.0.0.1",
            port=8124,
            llm_args={"model": "dummy-model", "num_serve_frontends": 1},
            ready_timeout=5.0,
            control_timeout=5.0,
        )

    assert spawned, "launch_managed_grpc_serve must spawn a managed engine child process"
    assert len(frontend_calls) == 1
    assert frontend_calls[0]["kwargs"]["endpoint"] == "unix:///tmp/fake-managed-engine.sock"
    assert frontend_calls[0]["kwargs"].get("reraise_sigterm") is False
    first = spawned[0]
    assert first["kind"] == "popen"
    child_env = first["kwargs"].get("env")
    assert isinstance(child_env, dict)
    assert child_env.get(ENGINE_TRANSPORT_ENV_VAR) == "zmq"
    assert fake_child.terminated is True
    assert fake_child.waited is True


def test_json_safe_preserves_unset_nested_pydantic_fields() -> None:
    """_json_safe dumps Pydantic models with exclude_unset=True so unset defaults stay unset (P19)."""
    launch_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.launch")

    class _NestedCfg(BaseModel):
        periodic_snapshot_interval: int | None = None
        enable_branch_snapshot: bool = False

    class _OuterCfg(BaseModel):
        mamba_state_cache_interval: int | None = None
        mamba_state_config: _NestedCfg = Field(default_factory=_NestedCfg)

    cfg = _OuterCfg(mamba_state_cache_interval=4)
    dumped = launch_mod._json_safe(cfg)
    assert isinstance(dumped, dict)
    assert dumped == {"mamba_state_cache_interval": 4}
    rebuilt = _OuterCfg.model_validate(dumped)
    assert "periodic_snapshot_interval" not in rebuilt.mamba_state_config.model_fields_set
    assert "enable_branch_snapshot" not in rebuilt.mamba_state_config.model_fields_set


def test_managed_engine_tears_down_server_and_llm_before_kv_cache_pool_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_managed_engine exits _provision_kv_cache_pool AFTER server.stop() and llm.shutdown() (P37)."""
    serve_mod = pytest.importorskip("tensorrt_llm.commands.serve")
    managed_mod = pytest.importorskip("tensorrt_llm.commands.serve_cli._managed_engine")
    grpc_server_mod = pytest.importorskip("tensorrt_llm.executor.grpc.server")
    import tensorrt_llm as trtllm_pkg

    events: list[str] = []

    @contextmanager
    def _tracking_pool(
        llm_args: dict[str, object], owns_engine: bool = True
    ) -> Iterator[dict[str, object]]:
        assert owns_engine is True
        events.append("pool_enter")
        try:
            yield llm_args
        finally:
            events.append("pool_exit")

    class _FakeLLM:
        def __init__(self, **_kwargs: object) -> None:
            events.append("llm_init")

        def shutdown(self) -> None:
            events.append("llm_shutdown")

    class _FakeEngineGrpcServer:
        def __init__(self, **_kwargs: object) -> None:
            self.address = "127.0.0.1:50099"
            events.append("server_init")

        async def start(self) -> None:
            events.append("server_start")
            # Trigger graceful SIGTERM right after startup so _serve_engine enters teardown.
            asyncio.get_running_loop().call_soon(os.kill, os.getpid(), signal.SIGTERM)

        async def stop(self) -> None:
            events.append("server_stop")

    monkeypatch.setattr(serve_mod, "_provision_kv_cache_pool", _tracking_pool)
    monkeypatch.setattr(serve_mod, "_check_context_only_settings", lambda *_a, **_kw: None)
    monkeypatch.setattr(grpc_server_mod, "EngineGrpcServer", _FakeEngineGrpcServer)
    monkeypatch.setattr(trtllm_pkg, "LLM", _FakeLLM, raising=False)

    cfg_path = tmp_path / "managed_engine.json"
    ready_file = tmp_path / "engine.ready"
    cfg_path.write_text(
        json.dumps(
            {
                "llm_args": {"model": "dummy-model"},
                "served_model_name": "dummy-model",
                "server_role_name": None,
                "internal_disagg_auth_key": None,
                "bind_host": "127.0.0.1",
                "bind_port": 0,
                "ready_file": str(ready_file),
                "parent_pid": 0,
            }
        ),
        encoding="utf-8",
    )

    prev_handler = signal.getsignal(signal.SIGTERM)
    try:
        managed_mod._run_managed_engine_from_config(str(cfg_path))
    finally:
        signal.signal(signal.SIGTERM, prev_handler)

    assert ready_file.is_file()
    assert events == [
        "pool_enter",
        "llm_init",
        "server_init",
        "server_start",
        "server_stop",
        "llm_shutdown",
        "pool_exit",
    ]


# ---------------------------------------------------------------------------
# 3. Standalone external custom-engine subprocess (pure trtllm.engine.v1) +
#    ServeEngineLLM + OpenAIServer ASGI E2E
# ---------------------------------------------------------------------------

# Standalone script using ONLY grpc + google.protobuf + trtllm.engine.v1 proto
# descriptors/wire_codec — ZERO imports from tensorrt_llm._torch, executor,
# llmapi, or serve.
_STANDALONE_CUSTOM_ENGINE_SCRIPT = textwrap.dedent(
    """
    from __future__ import annotations

    import asyncio
    import json
    import os
    import signal
    import sys
    import time
    import types
    from pathlib import Path

    # Bootstrap ONLY tensorrt_llm.contracts.engine.v1 without importing tensorrt_llm/__init__.py
    repo_root = sys.argv[1]
    port_file = Path(sys.argv[2])
    state_file = Path(sys.argv[3])

    pkg = types.ModuleType("tensorrt_llm")
    pkg.__path__ = [os.path.join(repo_root, "tensorrt_llm")]
    pkg.__version__ = "0.0.0-external-custom-engine"
    sys.modules["tensorrt_llm"] = pkg

    import grpc
    from grpc_health.v1 import health_pb2, health_pb2_grpc

    from tensorrt_llm.contracts.engine.v1 import bindings as pb
    from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec

    STATE = {
        "submitted_handles": [],
        "cancelled_handles": [],
    }

    def _flush_state() -> None:
        tmp = state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(STATE), encoding="utf-8")
        tmp.replace(state_file)

    def _build_capabilities():
        tok_fp = pb.capabilities_pb2.TokenizerFingerprint(
            vocab_size=32,
            eos_token_ids=[2],
            bos_token_id=1,
        )
        return pb.capabilities_pb2.Capabilities(
            model=pb.capabilities_pb2.ModelCapabilities(
                name="external-custom-engine-v1",
                served_names=["external-custom-engine-v1"],
                architecture="CustomMockLM",
                engine_name="external-custom-engine",
                engine_build="0.1.0",
                vocab_size=32,
                max_seq_len=4096,
                max_num_tokens=4096,
                max_batch_size=32,
                eos_token_ids=[2],
                bos_token_id=1,
                pad_token_id=0,
                stream_interval=1,
            ),
            tokenizer=tok_fp,
            sampling=pb.capabilities_pb2.SamplingCapabilities(
                max_num_sequences=4,
                temperature=pb.capabilities_pb2.FloatParamDomain(
                    kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                    min_value=0.0,
                    max_value=2.0,
                ),
                top_k=pb.capabilities_pb2.Uint32ParamDomain(
                    kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                    min_value=0,
                    max_value=32,
                ),
                top_p=pb.capabilities_pb2.FloatParamDomain(
                    kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                    min_value=0.0,
                    max_value=1.0,
                    min_exclusive=True,
                ),
                seed=pb.capabilities_pb2.Uint64ParamDomain(
                    kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
                ),
                logit_bias=pb.capabilities_pb2.LogitBiasCapability(supported=True, max_entries=64),
            ),
            beam=pb.capabilities_pb2.BeamCapabilities(
                max_beam_width=1,
                beam_width=pb.capabilities_pb2.Uint32ParamDomain(
                    kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES,
                    values=[1],
                    default_value=1,
                ),
            ),
            stop=pb.capabilities_pb2.StopCapabilities(
                min_tokens=pb.capabilities_pb2.Uint32ParamDomain(
                    kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
                ),
                max_sequences=8,
                max_sequence_len=8,
            ),
            logprobs=pb.capabilities_pb2.LogprobsCapabilities(
                max_top_k=5,
                rank=False,
                modes=[pb.request_pb2.LOGPROBS_MODE_RAW],
            ),
            guided=pb.capabilities_pb2.GuidedDecodingCapabilities(
                # Intentionally leave kinds empty to test HTTP 400 capability fail-fast.
                kinds=[],
            ),
            metrics=pb.capabilities_pb2.MetricsCapabilities(
                perf=True,
                iteration_stats=True,
            ),
        )

    def _make_limits():
        return pb.session_pb2.SessionLimits(
            max_rows_per_frame=64,
            max_frame_bytes=4 << 20,
            max_inflight_requests=64,
            max_submit_batch=16,
            max_submit_bytes=4 << 20,
            max_request_bytes=1 << 20,
            max_inline_tensor_bytes=1024,
            progress_interval_frames=2,
            merge_unconsumed_frames=8,
            merge_unconsumed_bytes=1 << 20,
            session_soft_unconsumed_bytes=2 << 20,
            session_hard_unconsumed_bytes=4 << 20,
            session_stall_timeout_ms=5000,
            session_blob_quota_bytes=16 << 20,
            progress_interval_ms=80,
        )

    class _HealthServicer(health_pb2_grpc.HealthServicer):
        async def Check(self, request, context):
            return health_pb2.HealthCheckResponse(
                status=health_pb2.HealthCheckResponse.SERVING
            )

    class _ControlServicer(grpc_stubs.ControlServiceServicer):
        async def GetInfo(self, request, context):
            return pb.control_pb2.GetInfoResponse(
                capabilities=_build_capabilities(),
                server=pb.control_pb2.ServerRuntimeInfo(
                    version=pb.common_pb2.ProtocolVersion(
                        major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                    ),
                    host_build="external-custom-engine-0.1",
                    started_at_unix_ms=int(time.time() * 1000),
                    host_clock_ns=time.monotonic_ns(),
                ),
            )

        async def Health(self, request, context):
            return pb.control_pb2.HealthResponse(
                state=pb.control_pb2.HEALTH_STATE_SERVING,
                checks=[pb.control_pb2.HealthCheckItem(name="adapter", ok=True)],
            )

        async def GetIterationStats(self, request, context):
            return pb.control_pb2.GetIterationStatsResponse()

    class _SessionServicer(grpc_stubs.SessionServiceServicer):
        async def Stream(self, request_iterator, context):
            first = await request_iterator.__anext__()
            if first.WhichOneof("payload") != "open":
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "expected open first")
                return
            eff_minor = min(first.open.version.minor, pb.PROTOCOL_MINOR)
            await context.write(
                pb.session_pb2.ServerMessage(
                    accepted=pb.session_pb2.SessionAccepted(
                        version=pb.common_pb2.ProtocolVersion(
                            major=pb.PROTOCOL_MAJOR, minor=eff_minor
                        ),
                        session_id=101,
                        capabilities=_build_capabilities(),
                        limits=_make_limits(),
                        host_clock_ns=time.monotonic_ns(),
                    )
                )
            )

            seq = 0
            active_tasks: dict[int, asyncio.Task] = {}
            write_lock = asyncio.Lock()

            async def _send(msg):
                async with write_lock:
                    await context.write(msg)

            async def _produce_tokens(req, ack_to_piggyback):
                nonlocal seq
                handle = int(req.handle)
                prompt_tokens = list(req.prompt_tokens)
                max_tokens = int(req.stop.max_tokens) if req.HasField("stop") and req.stop.max_tokens else 3
                # Token 25 triggers a slow stream so the client-disconnect test can abort cleanly.
                slow = 25 in prompt_tokens
                emit = [10, 11, 12] if not slow else [10, 11, 12, 13, 10, 11, 12, 13]
                if max_tokens > 0:
                    emit = emit[:max_tokens]
                try:
                    for idx, tid in enumerate(emit):
                        await asyncio.sleep(0.25 if slow else 0.005)
                        seq += 1
                        is_first = idx == 0
                        is_last = idx == len(emit) - 1
                        flags = 0
                        extra = None
                        if is_first:
                            flags |= wire_codec.ROW_FLAG_FIRST_ROW
                        if is_last:
                            flags |= wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE
                        if is_first or is_last:
                            flags |= wire_codec.ROW_FLAG_HAS_EXTRA
                            extra = pb.output_pb2.RowExtra()
                            if is_first:
                                extra.prompt_info.CopyFrom(
                                    pb.output_pb2.PromptInfo(
                                        engine_request_id=handle + 1000,
                                        prompt_len=len(prompt_tokens),
                                        max_tokens=max_tokens,
                                    )
                                )
                            if is_last:
                                extra.final_info.CopyFrom(
                                    pb.output_pb2.FinalInfo(
                                        usage=pb.output_pb2.Usage(
                                            prompt_tokens=len(prompt_tokens),
                                            completion_tokens=len(emit),
                                            cached_tokens=0,
                                        ),
                                        decoding=pb.output_pb2.DecodingStats(
                                            decoding_iter=len(emit),
                                            avg_decoded_tokens_per_iter=1.0,
                                        ),
                                    )
                                )
                        fr = (
                            pb.common_pb2.FINISH_REASON_END_ID
                            if is_last
                            else pb.common_pb2.FINISH_REASON_NOT_FINISHED
                        )
                        frame = wire_codec.encode_frame(
                            [
                                wire_codec.FrameRow(
                                    handle=handle,
                                    seq=0,
                                    tokens=[tid],
                                    finish=fr,
                                    row_flags=flags,
                                    extra=extra,
                                )
                            ],
                            frame_seq=seq,
                            iter_first=seq,
                            acks=[ack_to_piggyback] if (is_first and ack_to_piggyback is not None) else (),
                        )
                        await _send(pb.session_pb2.ServerMessage(frame=frame))
                except asyncio.CancelledError:
                    raise

            batch_seq = 0
            try:
                async for msg in request_iterator:
                    which = msg.WhichOneof("payload")
                    if which == "submit_batch":
                        batch_seq += 1
                        ack = pb.common_pb2.SubmitAck(batch_seq=batch_seq)
                        for idx, req in enumerate(msg.submit_batch.requests):
                            h = int(req.handle)
                            STATE["submitted_handles"].append(h)
                            _flush_state()
                            active_tasks[h] = asyncio.create_task(
                                _produce_tokens(req, ack if idx == 0 else None)
                            )
                    elif which == "cancel_batch":
                        for item in msg.cancel_batch.cancels:
                            h = int(item.handle)
                            STATE["cancelled_handles"].append(h)
                            _flush_state()
                            task = active_tasks.pop(h, None)
                            if task is not None and not task.done():
                                task.cancel()
            finally:
                for t in list(active_tasks.values()):
                    t.cancel()

    async def _main() -> None:
        server = grpc.aio.server()
        grpc_stubs.add_SessionServiceServicer_to_server(_SessionServicer(), server)
        grpc_stubs.add_ControlServiceServicer_to_server(_ControlServicer(), server)
        health_pb2_grpc.add_HealthServicer_to_server(_HealthServicer(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        _flush_state()
        port_file.write_text(str(port), encoding="utf-8")

        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop_event.set)
        await stop_event.wait()
        await server.stop(grace=1.0)

    asyncio.run(_main())
    """
)


class _SimpleChatTokenizer:
    """Minimal HF-compatible tokenizer wrapper for OpenAIServer ASGI E2E (no model weights)."""

    name_or_path = "external-custom-engine-v1"

    def __init__(self) -> None:
        self._id_to_tok: dict[int, str] = {
            0: "<pad>",
            1: "<bos>",
            2: "<eos>",
            10: "Hello",
            11: " ",
            12: "world",
            13: "!",
            20: "user",
            21: "hi",
            25: "SLOW_STREAM",
        }
        self._tok_to_id: dict[str, int] = {v: k for k, v in self._id_to_tok.items()}
        self.eos_token_id = 2
        self.bos_token_id = 1
        self.pad_token_id = 0
        self.vocab_size = 32
        self.all_special_ids = [0, 1, 2]
        self.all_special_tokens = ["<pad>", "<bos>", "<eos>"]
        self.chat_template = (
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant: "
        )
        # OpenAIServer accesses self.tokenizer.tokenizer on TransformersTokenizer wrappers.
        self.tokenizer = self

    def __len__(self) -> int:
        return self.vocab_size

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        **_kwargs: object,
    ) -> list[int]:
        out: list[int] = [self.bos_token_id] if add_special_tokens else []
        if "SLOW_STREAM" in text:
            out.append(25)
        for token in ("Hello", " ", "world", "!", "user", "hi"):
            if token in text:
                out.append(self._tok_to_id[token])
        return out or [21]

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
        spaces_between_special_tokens: bool = True,
    ) -> str:
        specials = {0, 1, 2}
        return "".join(
            self._id_to_tok.get(int(tid), f"<{tid}>")
            for tid in token_ids
            if not (skip_special_tokens and tid in specials)
        )

    def apply_chat_template(
        self,
        conversation: list[dict[str, object]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **_kwargs: object,
    ) -> str | list[int]:
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in conversation]
        if add_generation_prompt:
            parts.append("assistant:")
        rendered = "\n".join(parts)
        return self.encode(rendered) if tokenize else rendered

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._tok_to_id.get(token)


@contextmanager
def _spawn_external_custom_engine(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    script_path = tmp_path / "external_custom_engine.py"
    port_file = tmp_path / "engine.port"
    state_file = tmp_path / "engine.state.json"
    script_path.write_text(_STANDALONE_CUSTOM_ENGINE_SCRIPT, encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, str(script_path), str(_REPO_ROOT), str(port_file), str(state_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5.0)
                raise RuntimeError(
                    f"External mock engine exited early (rc={proc.returncode}):\n{out}\n{err}"
                )
            if port_file.exists() and port_file.read_text(encoding="utf-8").strip():
                port = int(port_file.read_text(encoding="utf-8").strip())
                yield f"127.0.0.1:{port}", state_file
                return
            time.sleep(0.05)
        raise TimeoutError("Timed out waiting for external custom engine subprocess to bind")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


def test_external_custom_engine_subprocess_openai_asgi_e2e(tmp_path: Path) -> None:
    """Attach ServeEngineLLM + OpenAIServer to a standalone external trtllm.engine.v1 subprocess."""
    facade_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.facade")
    openai_server_mod = pytest.importorskip("tensorrt_llm.serve.openai_server")
    ServeEngineLLM = facade_mod.ServeEngineLLM
    adapt_server = facade_mod.adapt_server
    OpenAIServer = openai_server_mod.OpenAIServer

    with _spawn_external_custom_engine(tmp_path) as (endpoint, state_file):
        # Verify the subprocess genuinely speaks trtllm.engine.v1 directly.
        async def _run_e2e() -> None:
            tok = _SimpleChatTokenizer()
            facade_args = SimpleNamespace(
                trust_remote_code=False,
                reasoning_parser=None,
                return_perf_metrics=False,
                perf_metrics_output_dir=None,
                enable_chunked_prefill=False,
                kv_cache_config=None,
                extended_runtime_perf_knob_config=None,
                speculative_config=None,
                max_batch_size=16,
                max_beam_width=1,
                max_seq_len=1024,
                max_num_tokens=1024,
                num_postprocess_workers=0,
                postprocess_tokenizer_dir=None,
                enable_iter_perf_stats=False,
                enable_iter_req_stats=False,
                garbage_collection_gen0_threshold=None,
                gather_generation_logits=False,
                backend="pytorch",
                guided_decoding_backend=None,
                num_serve_frontends=1,
                serve_frontend_affinity_port_stride=0,
                sleep_config=None,
                env_overrides={},
            )

            def _simple_input_processor(
                inputs: Mapping[str, object], _sampling_params: object
            ) -> tuple[list[int], dict[str, object]]:
                prompt_text = str(inputs.get("prompt", ""))
                return tok.encode(prompt_text, add_special_tokens=False), {}

            facade = ServeEngineLLM(
                endpoint=endpoint,
                args=facade_args,
                tokenizer=tok,
                input_processor=_simple_input_processor,
                ready_timeout=15.0,
                control_timeout=10.0,
                check_tokenizer_fingerprint=False,
            )
            server = OpenAIServer(
                generator=facade,
                model="external-custom-engine-v1",
                tool_parser=None,
                server_role=None,
                metadata_server_cfg=None,
                chat_template=tok.chat_template,
            )
            adapt_server(server, facade)

            await facade.start(wait_ready=True, subscribe_kv_events=False)
            transport = httpx.ASGITransport(app=server.app)
            try:
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://testserver",
                    timeout=20.0,
                ) as client:
                    # 1. /health and /server_info
                    r_health = await client.get("/health")
                    assert r_health.status_code == 200

                    r_info = await client.get("/server_info")
                    assert r_info.status_code == 200
                    info_body = r_info.json()
                    assert isinstance(info_body, dict)
                    engine_block = info_body.get("engine")
                    assert isinstance(engine_block, dict), info_body
                    assert engine_block.get("kind") == "trtllm.engine.v1"
                    assert engine_block.get("transport") == "tcp"
                    assert engine_block.get("connected") is True
                    # By default /server_info redacts raw endpoint and omits session_id (SEC-05).
                    assert "endpoint" not in engine_block
                    assert "session_id" not in engine_block
                    assert facade.endpoint == endpoint
                    assert facade._session is not None and int(facade._session.session_id) > 0

                    # 2. /v1/completions (non-streaming)
                    r_comp = await client.post(
                        "/v1/completions",
                        json={
                            "model": "external-custom-engine-v1",
                            "prompt": "Hello",
                            "max_tokens": 3,
                            "temperature": 0.0,
                        },
                    )
                    assert r_comp.status_code == 200, r_comp.text
                    comp_data = r_comp.json()
                    assert comp_data["choices"][0]["text"] == "Hello world"

                    # 3. /v1/chat/completions (non-streaming)
                    r_chat = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "external-custom-engine-v1",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 3,
                            "temperature": 0.0,
                        },
                    )
                    assert r_chat.status_code == 200, r_chat.text
                    chat_data = r_chat.json()
                    assert chat_data["choices"][0]["message"]["content"] == "Hello world"

                    # 4. /v1/chat/completions (streaming SSE)
                    streamed_pieces: list[str] = []
                    saw_done = False
                    async with client.stream(
                        "POST",
                        "/v1/chat/completions",
                        json={
                            "model": "external-custom-engine-v1",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 3,
                            "temperature": 0.0,
                            "stream": True,
                        },
                    ) as resp:
                        assert resp.status_code == 200
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            payload = line[len("data:") :].strip()
                            if payload == "[DONE]":
                                saw_done = True
                                break
                            chunk = json.loads(payload)
                            delta = chunk["choices"][0].get("delta", {})
                            if delta.get("content"):
                                streamed_pieces.append(delta["content"])
                    assert saw_done
                    assert "".join(streamed_pieces) == "Hello world"

                    # 5. /v1/responses (non-streaming)
                    r_resp = await client.post(
                        "/v1/responses",
                        json={
                            "model": "external-custom-engine-v1",
                            "input": "hi",
                            "max_output_tokens": 3,
                            "temperature": 0.0,
                        },
                    )
                    assert r_resp.status_code == 200, r_resp.text
                    resp_body = r_resp.json()
                    assert resp_body.get("status") == "completed"
                    output_texts = [
                        part.get("text", "")
                        for item in resp_body.get("output", [])
                        for part in item.get("content", [])
                        if isinstance(part, dict)
                    ]
                    assert "Hello world" in "".join(output_texts)

                    # 6. Unsupported capability fails fast with HTTP 400
                    # (external custom engine advertised guided.json_schema=False)
                    r_unsup = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "external-custom-engine-v1",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 3,
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "test_schema",
                                    "schema": {
                                        "type": "object",
                                        "properties": {"ok": {"type": "boolean"}},
                                    },
                                },
                            },
                        },
                    )
                    assert r_unsup.status_code == 400, r_unsup.text

                    # 7. Client-disconnect / cancellation propagates CancelBatch to external engine
                    req_out = facade.generate_async(
                        {"prompt_token_ids": [25, 21]},
                        sampling_params=SimpleNamespace(
                            max_tokens=8,
                            n=1,
                            detokenize=True,
                            end_id=2,
                            pad_id=0,
                            skip_special_tokens=True,
                            spaces_between_special_tokens=True,
                            include_stop_str_in_output=False,
                        ),
                        streaming=True,
                    )
                    ait = req_out.__aiter__()
                    first_chunk = await asyncio.wait_for(ait.__anext__(), timeout=10.0)
                    assert first_chunk.outputs[0].token_ids
                    req_out.abort()
                    # Wait briefly for CancelBatch flush to reach the external subprocess.
                    cancel_deadline = time.monotonic() + 5.0
                    cancelled_handles: list[int] = []
                    while time.monotonic() < cancel_deadline:
                        state = json.loads(state_file.read_text(encoding="utf-8"))
                        cancelled_handles = list(state.get("cancelled_handles", []))
                        if cancelled_handles:
                            break
                        await asyncio.sleep(0.05)
                    assert cancelled_handles, "Expected CancelBatch handle on external engine"
            finally:
                await facade.aclose()

        asyncio.run(_run_e2e())
