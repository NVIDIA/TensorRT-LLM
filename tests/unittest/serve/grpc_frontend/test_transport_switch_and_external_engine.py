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
import types
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Literal

import httpx
import pytest
from click.testing import CliRunner
from pydantic import BaseModel, Field, TypeAdapter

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
        "launch_smg_server": [],
        "launch_openengine_server": [],
    }

    def _rec(name: str) -> Callable[..., None]:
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

    # Stub optional SMG / OpenEngine gRPC server imports so CLI routing & env
    # forcing can be tested deterministically even when optional gRPC proto deps
    # are absent.
    fake_smg_mod = types.ModuleType("tensorrt_llm.grpc.smg.server")
    setattr(fake_smg_mod, "launch_smg_server", _rec("launch_smg_server"))
    monkeypatch.setitem(sys.modules, "tensorrt_llm.grpc.smg.server", fake_smg_mod)
    orig_find_spec = serve_mod.find_spec
    monkeypatch.setattr(
        serve_mod,
        "find_spec",
        lambda name, *a, **kw: (
            object() if name == "smg_grpc_proto" else orig_find_spec(name, *a, **kw)
        ),
    )

    fake_oe_mod = types.ModuleType("tensorrt_llm.grpc.openengine.server")
    setattr(fake_oe_mod, "launch_server", _rec("launch_openengine_server"))
    monkeypatch.setitem(sys.modules, "tensorrt_llm.grpc.openengine.server", fake_oe_mod)
    monkeypatch.setattr(
        serve_mod,
        "_init_multi_frontend_mode",
        lambda _llm_args, enabled=True: SimpleNamespace(is_attached_frontend=False),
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


@pytest.mark.parametrize(
    ("grpc_protocol", "call_key", "llm_args_getter"),
    [
        ("engine", "launch_engine_grpc_server", lambda rec: rec["args"][2]),
        ("smg", "launch_smg_server", lambda rec: rec["kwargs"]["llm_args"]),
        ("openengine", "launch_openengine_server", lambda rec: rec["kwargs"]["llm_args"]),
    ],
)
def test_serve_cli_grpc_servers_force_inner_transport_zmq_and_restore_env(
    monkeypatch: pytest.MonkeyPatch,
    grpc_protocol: str,
    call_key: str,
    llm_args_getter: object,
) -> None:
    """All --grpc protocols force TLLM_ENGINE_TRANSPORT=zmq during launch and restore env on exit."""
    result, calls = _run_serve_cli_with_mocks(
        monkeypatch,
        ["dummy-model", "--gpus_per_node", "1", "--grpc", "--grpc-protocol", grpc_protocol],
        env={ENGINE_TRANSPORT_ENV_VAR: "grpc", "TLLM_ENGINE_PROTO_MODE": "strict"},
    )
    assert result.exit_code == 0, f"Unexpected CLI failure: {result.output} / {result.exception!r}"
    assert len(calls[call_key]) == 1
    rec = calls[call_key][0]
    assert rec["env_transport"] == "zmq"
    assert callable(llm_args_getter)
    llm_args = llm_args_getter(rec)
    assert isinstance(llm_args, dict)
    assert llm_args["env_overrides"][ENGINE_TRANSPORT_ENV_VAR] == "zmq"
    # Outer process environment must be restored to its pre-call value on return.
    assert os.environ.get(ENGINE_TRANSPORT_ENV_VAR) == "grpc"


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
    assert first["kwargs"].get("start_new_session") is (os.name == "posix")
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


def test_json_safe_preserves_pydantic_discriminated_union_tags() -> None:
    """_json_safe preserves single-Literal union discriminators at top level and nested models."""
    launch_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.launch")

    class _AlphaMode(BaseModel):
        mode: Literal["alpha"] = "alpha"
        size: int = 16

    class _BetaMode(BaseModel):
        mode: Literal["beta"] = "beta"
        ratio: float = 0.5

    class _TransportA(BaseModel):
        kind: Literal["nixl"] = "nixl"
        timeout_s: float = 30.0

    class _TransportB(BaseModel):
        kind: Literal["fabric"] = "fabric"
        compact: bool = False

    class _OuterUnionHolder(BaseModel):
        policy: Annotated[_AlphaMode | _BetaMode, Field(discriminator="mode")]
        transport: Annotated[_TransportA | _TransportB, Field(discriminator="kind")]

    # Construct union members without explicitly passing their defaulted Literal tags.
    holder = _OuterUnionHolder(policy=_BetaMode(ratio=0.75), transport=_TransportA())
    assert "mode" not in holder.policy.model_fields_set
    assert "kind" not in holder.transport.model_fields_set

    dumped = launch_mod._json_safe(holder)
    assert isinstance(dumped, dict)
    assert dumped["policy"] == {"mode": "beta", "ratio": 0.75}
    assert dumped["transport"] == {"kind": "nixl"}
    rebuilt = _OuterUnionHolder.model_validate(dumped)
    assert isinstance(rebuilt.policy, _BetaMode)
    assert rebuilt.policy.ratio == 0.75
    assert isinstance(rebuilt.transport, _TransportA)
    assert "timeout_s" not in rebuilt.transport.model_fields_set

    # Also verify real TensorRT-LLM discriminated-union configs round-trip cleanly through JSON.
    llm_args_mod = pytest.importorskip("tensorrt_llm.llmapi.llm_args")
    cuda_cfg = llm_args_mod.DecodeCudaGraphConfig(max_batch_size=32)
    qsa_cfg = llm_args_mod.QSASparseAttentionConfig(enable_heuristic_topk=True)
    nixl_cfg = llm_args_mod.RemoteNixlTransportConfig(transfer_timeout_s=15.0)
    assert "mode" not in cuda_cfg.model_fields_set
    assert "algorithm" not in qsa_cfg.model_fields_set
    assert "kind" not in nixl_cfg.model_fields_set

    cuda_dumped = json.loads(json.dumps(launch_mod._json_safe(cuda_cfg)))
    qsa_dumped = json.loads(json.dumps(launch_mod._json_safe(qsa_cfg)))
    nixl_dumped = json.loads(json.dumps(launch_mod._json_safe(nixl_cfg)))

    assert cuda_dumped.get("mode") == "decode"
    assert qsa_dumped.get("algorithm") == "qsa"
    assert nixl_dumped.get("kind") == "nixl"
    assert isinstance(
        TypeAdapter(llm_args_mod.CudaGraphConfigType).validate_python(cuda_dumped),
        llm_args_mod.DecodeCudaGraphConfig,
    )
    assert isinstance(
        TypeAdapter(llm_args_mod.SparseAttentionConfig).validate_python(qsa_dumped),
        llm_args_mod.QSASparseAttentionConfig,
    )
    assert isinstance(
        TypeAdapter(llm_args_mod.RemoteTransportConfig).validate_python(nixl_dumped),
        llm_args_mod.RemoteNixlTransportConfig,
    )

    # Nested discriminated union inside MoeConfig.
    if hasattr(llm_args_mod, "MoePerLayerDynamicLoadBalancerConfig"):
        dyn_lb = llm_args_mod.MoePerLayerDynamicLoadBalancerConfig(
            num_slots=8,
            planner="halo_q",
        )
        assert "mode" not in dyn_lb.model_fields_set
        moe_cfg = llm_args_mod.MoeConfig(load_balancer=dyn_lb)
        moe_dumped = json.loads(json.dumps(launch_mod._json_safe(moe_cfg)))
        assert isinstance(moe_dumped.get("load_balancer"), dict)
        assert moe_dumped["load_balancer"].get("mode") == "per_layer_dynamic"
        moe_rebuilt = llm_args_mod.MoeConfig.model_validate(moe_dumped)
        assert isinstance(
            moe_rebuilt.load_balancer,
            llm_args_mod.MoePerLayerDynamicLoadBalancerConfig,
        )


def test_single_frontend_and_managed_grpc_sigterm_teardown_and_reraise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-frontend and managed-gRPC paths run teardown before re-raising SIGTERM."""
    launch_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.launch")
    multi_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.multi_frontend")
    openai_server_mod = pytest.importorskip("tensorrt_llm.serve.openai_server")

    # 1) Standalone single-frontend launch_frontends() forwards reraise_sigterm and runs facade.aclose().
    events: list[str] = []
    reraised: list[int] = []

    class _FakeFacade:
        def __init__(self) -> None:
            self.args = SimpleNamespace(serve_graceful_shutdown_timeout_s=None)

        async def start(self, **_kw: object) -> None:
            events.append("facade_start")

        async def aclose(self) -> None:
            events.append("facade_aclose")

    class _FakeServer:
        def __init__(self, **_kw: object) -> None:
            self.app = SimpleNamespace()
            self._tokenization_owners = SimpleNamespace(
                close=lambda: events.append("close_tokenization_owners")
            )

        async def __call__(
            self,
            host: str,
            port: int,
            *,
            sockets: list[object] | None = None,
        ) -> None:
            del host, port, sockets
            events.append("server_enter")
            # Deliver real SIGTERM to our own process while _SigtermGuard is active.
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.sleep(5.0)

    monkeypatch.setattr(signal, "raise_signal", lambda sig: reraised.append(int(sig)))
    monkeypatch.setattr(
        launch_mod.ServeEngineLLM,
        "from_llm_args",
        classmethod(lambda cls, *_a, **_kw: _FakeFacade()),
    )
    monkeypatch.setattr(openai_server_mod, "OpenAIServer", _FakeServer)
    monkeypatch.setattr(launch_mod, "adapt_server", lambda _s, _f: None)
    monkeypatch.setattr(
        "tensorrt_llm.serve.middleware.user_middleware._apply_fastapi_middlewares",
        lambda _app, _mw: None,
    )

    multi_mod.launch_frontends(
        multi_mod.FrontendLaunchConfig(
            host="127.0.0.1",
            port=8129,
            llm_args={"model": "dummy-model", "num_serve_frontends": 1},
            endpoint="127.0.0.1:50051",
            ready_timeout=5.0,
            control_timeout=5.0,
            reraise_sigterm=True,
        )
    )
    assert events == [
        "facade_start",
        "server_enter",
        "facade_aclose",
        "close_tokenization_owners",
    ]
    assert reraised == [int(signal.SIGTERM)]

    # 2) Managed gRPC mode runs single-frontend teardown AND engine termination before re-raising SIGTERM.
    events.clear()
    reraised.clear()
    monkeypatch.setenv(ENGINE_TRANSPORT_ENV_VAR, "grpc")
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")

    class _FakeManagedProc:
        def __init__(self) -> None:
            self.pid = 424243
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            events.append("engine_terminate")
            self.returncode = 0

        def kill(self) -> None:
            events.append("engine_kill")
            self.returncode = -9

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            events.append("engine_wait")
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: _FakeManagedProc())
    monkeypatch.setattr(
        launch_mod,
        "_wait_for_managed_engine_ready",
        lambda *_a, **_kw: "unix:///tmp/fake-managed-sigterm.sock",
    )

    launch_mod.launch_managed_grpc_serve(
        host="127.0.0.1",
        port=8130,
        llm_args={"model": "dummy-model", "num_serve_frontends": 1},
        ready_timeout=5.0,
        control_timeout=5.0,
    )
    assert events == [
        "facade_start",
        "server_enter",
        "facade_aclose",
        "close_tokenization_owners",
        "engine_terminate",
        "engine_wait",
    ]
    assert reraised == [int(signal.SIGTERM)]


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group isolation required")
def test_managed_engine_process_group_terminates_descendant_workers(tmp_path: Path) -> None:
    """Managed process-group cleanup kills descendant worker processes (both parent & self-exit)."""
    launch_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.launch")

    # 1) _terminate_managed_engine kills both leader and spawned descendant in its process group.
    child_pid_file = tmp_path / "descendant.pid"
    leader_code = textwrap.dedent(
        """
        import pathlib, subprocess, sys, time
        pid_file = pathlib.Path(sys.argv[1])
        worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        pid_file.write_text(str(worker.pid), encoding="utf-8")
        time.sleep(60)
        """
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", leader_code, str(child_pid_file)],
        start_new_session=True,
    )
    descendant_pid: int | None = None
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if child_pid_file.is_file() and child_pid_file.read_text(encoding="utf-8").strip():
                descendant_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
                break
            time.sleep(0.05)
        assert descendant_pid is not None and descendant_pid > 1

        launch_mod._terminate_managed_engine(proc, grace_s=2.0, process_group=True)
        assert proc.poll() is not None

        # Descendant must also be gone after process-group termination.
        kill_deadline = time.monotonic() + 5.0
        descendant_alive = True
        while time.monotonic() < kill_deadline:
            try:
                os.kill(descendant_pid, 0)
            except ProcessLookupError:
                descendant_alive = False
                break
            time.sleep(0.05)
        assert descendant_alive is False, f"Orphaned descendant pid={descendant_pid} survived"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
        if descendant_pid is not None:
            try:
                os.kill(descendant_pid, signal.SIGKILL)
            except OSError:
                pass

    # 2) _managed_engine._terminate_own_process_group_children kills sibling workers before os._exit().
    child_pid_file_2 = tmp_path / "descendant2.pid"
    self_term_code = textwrap.dedent(
        """
        import os, pathlib, subprocess, sys, types
        repo_root = sys.argv[1]
        pid_file = pathlib.Path(sys.argv[2])
        pkg = types.ModuleType("tensorrt_llm")
        pkg.__path__ = [os.path.join(repo_root, "tensorrt_llm")]
        sys.modules["tensorrt_llm"] = pkg
        from tensorrt_llm.commands.serve_cli import _managed_engine
        worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        pid_file.write_text(str(worker.pid), encoding="utf-8")
        _managed_engine._terminate_own_process_group_children(grace_s=0.3)
        os._exit(0)
        """
    )
    proc2 = subprocess.Popen(
        [sys.executable, "-c", self_term_code, str(_REPO_ROOT), str(child_pid_file_2)],
        start_new_session=True,
    )
    descendant_pid_2: int | None = None
    try:
        rc2 = proc2.wait(timeout=10.0)
        assert rc2 == 0
        descendant_pid_2 = int(child_pid_file_2.read_text(encoding="utf-8").strip())
        kill_deadline = time.monotonic() + 5.0
        descendant_alive = True
        while time.monotonic() < kill_deadline:
            try:
                os.kill(descendant_pid_2, 0)
            except ProcessLookupError:
                descendant_alive = False
                break
            time.sleep(0.05)
        assert descendant_alive is False, (
            f"Orphaned worker pid={descendant_pid_2} survived os._exit"
        )
    finally:
        if proc2.poll() is None:
            proc2.kill()
            proc2.wait(timeout=5.0)
        if descendant_pid_2 is not None:
            try:
                os.kill(descendant_pid_2, signal.SIGKILL)
            except OSError:
                pass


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
        "logit_bias_counts": [],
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
                # Token 26 triggers expanded_prompt_tokens + cached_tokens to test usage refresh.
                slow = 25 in prompt_tokens
                expand_prompt = 26 in prompt_tokens
                expanded_tokens = (prompt_tokens + [10] * 10) if expand_prompt else []
                eff_prompt_len = len(expanded_tokens) if expand_prompt else len(prompt_tokens)
                cached_tok_count = 6 if expand_prompt else 0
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
                                pi_kwargs = {
                                    "engine_request_id": handle + 1000,
                                    "prompt_len": eff_prompt_len,
                                    "max_tokens": max_tokens,
                                }
                                if expanded_tokens:
                                    pi_kwargs["expanded_prompt_tokens"] = expanded_tokens
                                extra.prompt_info.CopyFrom(pb.output_pb2.PromptInfo(**pi_kwargs))
                            if is_last:
                                extra.final_info.CopyFrom(
                                    pb.output_pb2.FinalInfo(
                                        usage=pb.output_pb2.Usage(
                                            prompt_tokens=eff_prompt_len,
                                            completion_tokens=len(emit),
                                            cached_tokens=cached_tok_count,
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
                            lb_count = (
                                len(req.sampling.logit_bias)
                                if req.HasField("sampling")
                                else 0
                            )
                            STATE["logit_bias_counts"].append(lb_count)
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
            26: "EXPAND_PROMPT",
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
        if "EXPAND_PROMPT" in text:
            out.append(26)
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

                    # 5. /v1/responses (non-streaming) + extra unknown fields ignored + expanded prompt usage
                    state_before = json.loads(state_file.read_text(encoding="utf-8"))
                    prev_lb_len = len(state_before.get("logit_bias_counts", []))
                    r_resp = await client.post(
                        "/v1/responses",
                        json={
                            "model": "external-custom-engine-v1",
                            "input": "hi",
                            "max_output_tokens": 3,
                            "temperature": 0.0,
                            # ResponsesRequest allows extra keys; unvalidated logit_bias and
                            # chat_template_kwargs must not leak onto gRPC generate_async.
                            "logit_bias": {"10": 100.0},
                            "chat_template_kwargs": "not-a-mapping",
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
                    state_after = json.loads(state_file.read_text(encoding="utf-8"))
                    new_lb_counts = list(state_after.get("logit_bias_counts", []))[prev_lb_len:]
                    assert new_lb_counts == [0]

                    # 5b. Non-streaming /v1/responses with num_postprocess_workers=0 refreshes
                    # usage.input_tokens, total_tokens, and cached_tokens after prompt expansion.
                    r_exp = await client.post(
                        "/v1/responses",
                        json={
                            "model": "external-custom-engine-v1",
                            "input": "EXPAND_PROMPT hi",
                            "max_output_tokens": 3,
                            "temperature": 0.0,
                        },
                    )
                    assert r_exp.status_code == 200, r_exp.text
                    exp_body = r_exp.json()
                    exp_usage = exp_body.get("usage")
                    assert isinstance(exp_usage, dict), exp_body
                    # Unexpanded prompt is < 10 tokens; engine expands it by +10 tokens and reports
                    # 6 cached tokens.
                    assert exp_usage["input_tokens"] > 10
                    assert exp_usage["output_tokens"] == 3
                    assert exp_usage["total_tokens"] == exp_usage["input_tokens"] + 3
                    assert exp_usage["input_tokens_details"]["cached_tokens"] == 6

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

                    # 8. /server_info reflects live self._session.connected (false once closed, M3)
                    await facade._session.close(cancel_inflight=True)
                    r_info_disc = await client.get("/server_info")
                    assert r_info_disc.status_code == 200
                    disc_block = r_info_disc.json().get("engine")
                    assert isinstance(disc_block, dict)
                    assert disc_block.get("connected") is False
            finally:
                await facade.aclose()

        asyncio.run(_run_e2e())


# ---------------------------------------------------------------------------
# 4. OpenAIServer / Responses API gRPC frontend regression tests
# ---------------------------------------------------------------------------


def test_openai_responses_request_data_kwargs_and_harmony_thinking_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Responses gRPC kwargs ignore extra logit_bias/chat_template_kwargs and reject Harmony budget."""
    openai_server_mod = pytest.importorskip("tensorrt_llm.serve.openai_server")
    openai_protocol_mod = pytest.importorskip("tensorrt_llm.serve.openai_protocol")
    from test_common.serve.app_factory import AggConfig, isolated_serve_env

    ResponsesRequest = openai_protocol_mod.ResponsesRequest

    class _FakeGrpcGenerator:
        args = SimpleNamespace(reasoning_parser="deepseek_r1")

        def generate_async(
            self,
            inputs: object,
            sampling_params: object,
            *,
            logit_bias: object = None,
            reasoning_parser: object = None,
            tokenizer: object = None,
            chat_template_kwargs: object = None,
            **_kw: object,
        ) -> object:
            del (
                inputs,
                sampling_params,
                logit_bias,
                reasoning_parser,
                tokenizer,
                chat_template_kwargs,
            )
            return SimpleNamespace()

    tok = _SimpleChatTokenizer()
    with isolated_serve_env(tmp_path, AggConfig()) as env:
        srv = env.server
        srv.generator = _FakeGrpcGenerator()
        srv.tokenizer = tok
        srv.use_harmony = False

        req_with_extras = ResponsesRequest.model_validate(
            {
                "model": "test-model",
                "input": "hi",
                "logit_bias": {"10": 5.0},
                "chat_template_kwargs": ["not-a-dict"],
            }
        )
        kwargs_std = srv._responses_request_data_kwargs(req_with_extras)
        assert kwargs_std == {
            "logit_bias": None,
            "reasoning_parser": "deepseek_r1",
            "tokenizer": tok,
            "chat_template_kwargs": None,
        }

        srv.use_harmony = True
        kwargs_harmony = srv._responses_request_data_kwargs(req_with_extras)
        assert kwargs_harmony == {
            "logit_bias": None,
            "reasoning_parser": "gpt_oss",
            "tokenizer": tok,
            "chat_template_kwargs": None,
        }

        # On Harmony, openai_responses rejects thinking_token_budget with HTTP 400.
        srv.enable_store = False
        srv.conversation_store = None
        srv.model_config = None
        srv.processor = None
        srv.multimodal_server_config = None
        srv.chat_template = None
        srv.tool_parser = None
        srv._internal_disagg_auth_key = None
        srv.metrics_collector = None
        srv.model = "harmony-model"

        async def _fake_preprocess(**_kw: object) -> tuple[list[int], object]:
            return [1, 2], SimpleNamespace(thinking_token_budget=16, stop=None, stop_token_ids=None)

        monkeypatch.setattr(openai_server_mod, "responses_api_request_preprocess", _fake_preprocess)

        req_harmony_budget = ResponsesRequest.model_validate(
            {
                "model": "harmony-model",
                "input": "hi",
                "thinking_token_budget": 16,
            }
        )
        raw_req = SimpleNamespace(headers={}, state=SimpleNamespace())
        resp = asyncio.run(srv.openai_responses(req_harmony_budget, raw_req))
        assert resp.status_code == 400
        assert "thinking_token_budget is not supported by the Harmony" in resp.body.decode("utf-8")


@pytest.mark.parametrize("pooled", [True, False])
def test_openai_responses_streaming_early_aborted_promise_exits_cleanly(
    tmp_path: Path, pooled: bool
) -> None:
    """Early-aborted ServeEngineRequestOutput (pooled or non-pooled) exits streaming /v1/responses cleanly."""
    openai_protocol_mod = pytest.importorskip("tensorrt_llm.serve.openai_protocol")
    dispatch_mod = pytest.importorskip("tensorrt_llm.serve.grpc_frontend.postproc_dispatch")
    from test_common.serve.app_factory import AggConfig, isolated_serve_env

    ResponsesRequest = openai_protocol_mod.ResponsesRequest

    class _EarlyAbortedPromise:
        def __init__(self, *, is_pooled: bool) -> None:
            self.request_id = "req-early-abort"
            self.prompt_token_ids = [1, 2]
            self.finished = True
            self._aborted = True
            self.error: str | None = None
            self._pp_session = object() if is_pooled else None
            self.outputs = [
                SimpleNamespace(index=0, text="", token_ids=[], _postprocess_result=None)
            ]

        def aborted(self) -> bool:
            return self._aborted

        def abort(self) -> None:
            self._aborted = True

        def __aiter__(self) -> _EarlyAbortedPromise:
            return self

        async def __anext__(self) -> _EarlyAbortedPromise:
            raise StopAsyncIteration

    class _FakeFacade:
        def __init__(self, *, is_pooled: bool) -> None:
            self._is_pooled = is_pooled
            self.args = SimpleNamespace(
                reasoning_parser=None,
                return_perf_metrics=False,
                perf_metrics_output_dir=None,
                num_postprocess_workers=1 if is_pooled else 0,
            )
            self.postproc_pool = object() if is_pooled else None

        def generate_async(
            self,
            inputs: object,
            sampling_params: object,
            *,
            logit_bias: object = None,
            reasoning_parser: object = None,
            tokenizer: object = None,
            chat_template_kwargs: object = None,
            **_kw: object,
        ) -> _EarlyAbortedPromise:
            del (
                inputs,
                sampling_params,
                logit_bias,
                reasoning_parser,
                tokenizer,
                chat_template_kwargs,
            )
            return _EarlyAbortedPromise(is_pooled=self._is_pooled)

    tok = _SimpleChatTokenizer()
    facade = _FakeFacade(is_pooled=pooled)
    with isolated_serve_env(tmp_path, AggConfig()) as env:
        srv = env.server
        srv.generator = facade
        srv.tokenizer = tok
        srv.model = "test-model"
        srv.model_config = None
        srv.processor = None
        srv.use_harmony = False
        srv.enable_store = False
        srv.conversation_store = None
        srv.multimodal_server_config = None
        srv.chat_template = tok.chat_template
        srv.tool_parser = None
        srv._internal_disagg_auth_key = None
        srv.metrics_collector = None
        srv._collect_perf_metrics = False
        srv._expose_perf_metrics = False
        srv._perf_metrics_writer = None
        srv._adjusted_steady_clock = SimpleNamespace(now=lambda: 0.0)
        srv._postproc_dispatch_for = (
            facade,
            dispatch_mod.FacadePostprocDispatch(enabled=pooled),
        )

        async def _run() -> list[str]:
            req = ResponsesRequest.model_validate(
                {
                    "model": "test-model",
                    "input": "hi",
                    "stream": True,
                    "max_output_tokens": 3,
                }
            )
            raw_req = SimpleNamespace(
                headers={},
                state=SimpleNamespace(no_client_connection=True),
            )
            resp = await srv.openai_responses(req, raw_req)
            chunks: list[str] = []
            async for chunk in resp.body_iterator:
                if isinstance(chunk, bytes):
                    chunks.append(chunk.decode("utf-8"))
                else:
                    chunks.append(str(chunk))
            return chunks

        emitted = asyncio.run(_run())
    joined = "".join(emitted)
    # Initial response.created / response.in_progress events may be emitted, but no
    # TypeError / response.failed / response.incomplete / error event should occur after early abort.
    assert "response.failed" not in joined
    assert "response.incomplete" not in joined
    assert "event: error" not in joined


@pytest.mark.parametrize("model_type", ["mistral_common", "mistral_large_4"])
def test_mistral_native_models_keep_local_media_loading_with_media_references(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_type: str,
) -> None:
    """Mistral-native models bypass media_references so parse_chat_messages_coroutines resolves media."""
    responses_utils_mod = pytest.importorskip("tensorrt_llm.serve.responses_utils")
    openai_server_mod = pytest.importorskip("tensorrt_llm.serve.openai_server")
    openai_protocol_mod = pytest.importorskip("tensorrt_llm.serve.openai_protocol")
    ResponsesRequest = openai_protocol_mod.ResponsesRequest

    # 1) responses_utils._create_input_tokens must NOT call media_references or pass resolve_media=False.
    media_ref_calls: list[object] = []
    parse_resolve_flags: list[bool] = []

    def _fake_media_refs(messages: list[object]) -> dict[str, list[str]]:
        media_ref_calls.append(messages)
        return {"image": ["http://example.com/a.png"]}

    def _fake_parse_coroutines(
        messages: object,
        model_config: object,
        mm_server_cfg: object,
        **kwargs: object,
    ) -> tuple[list[dict[str, object]], object, list[int], list[str]]:
        del messages, model_config, mm_server_cfg
        parse_resolve_flags.append(bool(kwargs.get("resolve_media", True)))

        async def _mm_coro() -> tuple[dict[str, list[object]], dict[str, object]]:
            return ({"image": [object()]}, {})

        return (
            [{"role": "user", "content": "describe", "media": ["img"]}],
            _mm_coro(),
            [1],
            ["image"],
        )

    async def _fake_render_with_media(
        render_resources: object,
        mm_coroutines: object,
        **_kwargs: object,
    ) -> tuple[object, tuple[dict[str, list[object]], dict[str, object]]]:
        del render_resources
        assert hasattr(mm_coroutines, "__await__")
        mm_data, mm_emb = await mm_coroutines
        return SimpleNamespace(text=None, token_ids=[1, 10, 11]), (mm_data, mm_emb)

    monkeypatch.setattr(
        responses_utils_mod, "parse_chat_messages_coroutines", _fake_parse_coroutines
    )
    monkeypatch.setattr(
        responses_utils_mod, "render_conversation_with_media", _fake_render_with_media
    )
    monkeypatch.setattr(
        responses_utils_mod,
        "rendered_hf_chat_template_source",
        lambda **_kw: None,
    )

    req = ResponsesRequest.model_validate(
        {
            "model": "mistral-model",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "describe"},
                        {"type": "input_image", "image_url": "http://example.com/a.png"},
                    ],
                }
            ],
        }
    )
    model_cfg = SimpleNamespace(model_type=model_type)
    inputs, sampling_params = asyncio.run(
        responses_utils_mod.request_preprocess(
            request=req,
            prev_response=None,
            conversation_store=None,
            enable_store=False,
            use_harmony=False,
            tokenizer=_SimpleChatTokenizer(),
            model_config=model_cfg,
            processor=None,
            reasoning_parser=None,
            media_references=_fake_media_refs,
        )
    )
    assert media_ref_calls == [], "media_references must be bypassed for Mistral-native models"
    assert parse_resolve_flags == [True], "resolve_media must remain True for Mistral-native models"
    assert isinstance(inputs, dict)
    assert "prompt_token_ids" in inputs
    assert "multi_modal_data" in inputs
    # Because prompt is token IDs (not text prompt), add_special_tokens must not be forced False.
    assert sampling_params.add_special_tokens is True

    # 2) OpenAIServer.openai_responses must pass media_references=None for Mistral-native models.
    passed_media_refs: list[object] = []

    class _StopAfterPreprocess(RuntimeError):
        pass

    async def _capture_preprocess(**kwargs: object) -> tuple[list[int], object]:
        passed_media_refs.append(kwargs.get("media_references"))
        raise _StopAfterPreprocess("captured")

    class _FakeFacadeWithMediaRefs:
        args = SimpleNamespace(
            reasoning_parser=None,
            gather_generation_logits=False,
            backend="pytorch",
            guided_decoding_backend=None,
        )

        def media_references(
            self, messages: object, media_io_kwargs: object = None
        ) -> dict[str, list[str]]:
            del messages, media_io_kwargs
            return {"image": ["http://example.com/a.png"]}

    from test_common.serve.app_factory import AggConfig, isolated_serve_env

    with isolated_serve_env(tmp_path, AggConfig()) as env:
        srv = env.server
        srv.generator = _FakeFacadeWithMediaRefs()
        srv.tokenizer = _SimpleChatTokenizer()
        srv.model = "mistral-model"
        srv.model_config = model_cfg
        srv.processor = None
        srv.use_harmony = False
        srv.enable_store = False
        srv.conversation_store = None
        srv.multimodal_server_config = None
        srv.chat_template = None
        srv.tool_parser = None
        srv._internal_disagg_auth_key = None
        srv.metrics_collector = None

        monkeypatch.setattr(
            openai_server_mod, "responses_api_request_preprocess", _capture_preprocess
        )
        raw_req = SimpleNamespace(headers={}, state=SimpleNamespace())
        asyncio.run(srv.openai_responses(req, raw_req))
        assert passed_media_refs == [None]

        # 3) OpenAIServer.openai_chat must also bypass media_references and keep resolve_media=True.
        chat_resolve_flags: list[bool] = []
        chat_media_ref_called: list[bool] = []

        class _ChatFacadeWithMediaRefs(_FakeFacadeWithMediaRefs):
            def media_references(
                self, messages: object, media_io_kwargs: object = None
            ) -> dict[str, list[str]]:
                del messages, media_io_kwargs
                chat_media_ref_called.append(True)
                return {"image": ["http://example.com/a.png"]}

        def _capture_chat_parse(
            messages: object,
            model_config: object,
            mm_server_cfg: object,
            **kwargs: object,
        ) -> object:
            del messages, model_config, mm_server_cfg
            chat_resolve_flags.append(bool(kwargs.get("resolve_media", True)))
            raise _StopAfterPreprocess("captured-chat")

        srv.generator = _ChatFacadeWithMediaRefs()
        srv.allow_request_chat_template = False
        monkeypatch.setattr(
            openai_server_mod, "parse_chat_messages_coroutines", _capture_chat_parse
        )
        chat_req = openai_protocol_mod.ChatCompletionRequest.model_validate(
            {
                "model": "mistral-model",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "http://example.com/a.png"},
                            },
                        ],
                    }
                ],
            }
        )
        asyncio.run(srv.openai_chat(chat_req, raw_req))
    assert chat_media_ref_called == []
    assert chat_resolve_flags == [True]
