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
"""trtllm-serve defaults TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE to auto, except co-located servers."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.mmap_utils import RELEASE_CHECKPOINT_PAGE_CACHE_ENV as _ENV
from tensorrt_llm.commands import serve
from tensorrt_llm.commands.serve_cli import disaggregated as disagg_module

pytestmark = pytest.mark.cpu_only


class _LlmBuilt(Exception):
    """Raised by the stand-in LLM once launch_server reaches model construction."""


class _FakeHostComm:
    def __init__(self, peer_instance_ids: list[int]) -> None:
        self._peer_ids = peer_instance_ids
        self.gathered_ids: list[int] = []
        self.freed = False

    def allgather(self, instance_idx: int) -> list[int]:
        self.gathered_ids.append(instance_idx)
        return [instance_idx, *self._peer_ids]

    def Free(self) -> None:
        self.freed = True


class _FakeWorldComm:
    def __init__(self, host_comm: _FakeHostComm) -> None:
        self._host_comm = host_comm
        self.split_types: list[int] = []

    def Split_type(self, split_type: int) -> _FakeHostComm:
        self.split_types.append(split_type)
        return self._host_comm


class _FakeSubComm:
    def __init__(self, peer_flags: list[bool]) -> None:
        self._peer_flags = peer_flags
        self.gathered_flags: list[bool] = []

    def allgather(self, local_flag: bool) -> list[bool]:
        self.gathered_flags.append(local_flag)
        return [local_flag, *self._peer_flags]


class _FakeMPICommExecutor:
    def __init__(self, comm: _FakeSubComm) -> None:
        self.comm = comm

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: object) -> bool:
        return False


def _unset_env(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Remove ``name`` while guaranteeing monkeypatch restores its prior absence."""
    monkeypatch.setenv(name, "")
    monkeypatch.delenv(name)


def _run_launch_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, llm_args: dict[str, Any]
) -> tuple[Mock, dict[str, Any]]:
    llm = Mock(side_effect=_LlmBuilt)
    monkeypatch.setattr(serve, "PyTorchLLM", llm)
    for key, default in (("backend", "pytorch"), ("model", "dummy"), ("num_serve_frontends", 1)):
        llm_args.setdefault(key, default)
    with pytest.raises(_LlmBuilt):
        serve.launch_server("127.0.0.1", 0, llm_args, report_addr=str(tmp_path / "addr"))
    llm.assert_called_once()
    return llm, llm.call_args.kwargs


def _run_serve_cli(
    monkeypatch: pytest.MonkeyPatch,
    cli_args: list[str],
    llm_args: dict[str, Any],
    *,
    protocol: str = "http",
) -> dict[str, Any]:
    _unset_env(monkeypatch, "TLLM_EXECUTOR_ATTACH_INFO")
    monkeypatch.setattr(serve, "get_is_diffusion_only_model", lambda *_a, **_k: False)
    monkeypatch.setattr(serve, "device_count", lambda: 1)
    monkeypatch.setattr(serve, "get_llm_args", lambda *_a, **_k: (llm_args, None))

    captured: dict[str, Any] = {}

    def _capture(*_args: Any, **kwargs: Any) -> None:
        captured.update(kwargs["llm_args"])

    if protocol == "http":
        monkeypatch.setattr(serve, "launch_server", _capture)
    elif protocol == "openengine":
        from tensorrt_llm.grpc.openengine import server as oe_server

        monkeypatch.setattr(oe_server, "launch_server", _capture)
    elif protocol == "smg":
        monkeypatch.setattr(
            serve, "find_spec", lambda name: object() if name == "smg_grpc_proto" else None
        )
        fake_smg_server = SimpleNamespace(launch_smg_server=_capture)
        monkeypatch.setitem(sys.modules, "tensorrt_llm.grpc.smg.server", fake_smg_server)
    else:
        raise AssertionError(f"Unknown protocol: {protocol}")

    serve.serve(args=cli_args, standalone_mode=False)
    return captured


def test_launch_server_defaults_page_cache_release_to_auto_for_pytorch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _unset_env(monkeypatch, _ENV)
    caller_args: dict[str, Any] = {"backend": "pytorch", "model": "dummy", "num_serve_frontends": 1}

    _, built_kwargs = _run_launch_server(monkeypatch, tmp_path, caller_args)

    assert built_kwargs["env_overrides"][_ENV] == "auto"
    assert "env_overrides" not in caller_args


@pytest.mark.parametrize("env_value", [None, "auto"], ids=["env-unset", "env-auto"])
def test_launch_server_respects_explicit_env_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env_value: str | None
) -> None:
    if env_value is None:
        _unset_env(monkeypatch, _ENV)
    else:
        monkeypatch.setenv(_ENV, env_value)
    caller_overrides = {_ENV: "0", "OTHER_VAR": "x"}

    _, built_kwargs = _run_launch_server(monkeypatch, tmp_path, {"env_overrides": caller_overrides})

    assert built_kwargs["env_overrides"][_ENV] == "0"
    assert built_kwargs["env_overrides"]["OTHER_VAR"] == "x"
    assert caller_overrides == {_ENV: "0", "OTHER_VAR": "x"}


@pytest.mark.parametrize("env_value", ["0", "auto", "1"])
def test_launch_server_forwards_process_environment_to_env_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env_value: str
) -> None:
    monkeypatch.setenv(_ENV, env_value)
    caller_overrides = {"OTHER_VAR": "x"}
    caller_args: dict[str, Any] = {"env_overrides": caller_overrides}

    _, built_kwargs = _run_launch_server(monkeypatch, tmp_path, caller_args)

    assert built_kwargs["env_overrides"][_ENV] == env_value
    assert built_kwargs["env_overrides"]["OTHER_VAR"] == "x"
    assert caller_overrides == {"OTHER_VAR": "x"}


@pytest.mark.parametrize(
    "protocol, cli_args",
    [
        ("http", ["dummy/model"]),
        ("openengine", ["dummy/model", "--grpc", "--grpc-protocol", "openengine"]),
        ("smg", ["dummy/model", "--grpc", "--grpc-protocol", "smg"]),
    ],
    ids=["http", "grpc-openengine", "grpc-smg"],
)
def test_serve_cli_defaults_page_cache_release_to_auto_for_http_and_grpc(
    monkeypatch: pytest.MonkeyPatch, protocol: str, cli_args: list[str]
) -> None:
    _unset_env(monkeypatch, _ENV)
    caller_args: dict[str, Any] = {"backend": "pytorch", "model": "dummy", "num_serve_frontends": 1}

    launched_llm_args = _run_serve_cli(monkeypatch, cli_args, caller_args, protocol=protocol)

    assert launched_llm_args["env_overrides"][_ENV] == "auto"
    assert "env_overrides" not in caller_args


@pytest.mark.parametrize(
    "caller_overrides, expected",
    [
        (None, "auto"),
        ({_ENV: "0", "OTHER_VAR": "x"}, "0"),
    ],
    ids=["forwards-cli-env", "preserves-yaml-override-over-cli-env"],
)
def test_serve_cli_forwards_cli_env_and_preserves_yaml_override(
    monkeypatch: pytest.MonkeyPatch,
    caller_overrides: dict[str, str] | None,
    expected: str,
) -> None:
    monkeypatch.setenv(_ENV, "auto")
    caller_args: dict[str, Any] = {"backend": "pytorch", "model": "dummy", "num_serve_frontends": 1}
    if caller_overrides is not None:
        caller_args["env_overrides"] = dict(caller_overrides)

    launched_llm_args = _run_serve_cli(
        monkeypatch,
        ["dummy/model", "--grpc", "--grpc-protocol", "openengine"],
        caller_args,
        protocol="openengine",
    )

    assert launched_llm_args["env_overrides"][_ENV] == expected
    if caller_overrides is None:
        assert "env_overrides" not in caller_args
    else:
        assert launched_llm_args["env_overrides"]["OTHER_VAR"] == "x"


@pytest.mark.parametrize(
    "colocated_env, caller_overrides, env_value, expected",
    [
        ("1", None, None, "0"),
        ("0", None, None, "auto"),
        ("1", {_ENV: "1"}, None, "1"),
        ("1", None, "auto", "auto"),
        ("1", {_ENV: "0"}, "auto", "0"),
    ],
    ids=[
        "colocated-default-0",
        "dedicated-default-auto",
        "colocated-explicit-override",
        "colocated-forwards-cli-env",
        "colocated-yaml-override-beats-cli-env",
    ],
)
def test_disaggregated_mpi_worker_client_sets_page_cache_default_by_colocation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    colocated_env: str,
    caller_overrides: dict[str, str] | None,
    env_value: str | None,
    expected: str,
) -> None:
    if env_value is None:
        _unset_env(monkeypatch, _ENV)
    else:
        monkeypatch.setenv(_ENV, env_value)
    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "0")
    monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT, "1")
    monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX, "0")
    monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_COLOCATED_INSTANCES, colocated_env)
    _unset_env(monkeypatch, serve.DisaggLauncherEnvs.TLLM_DISAGG_ROLE)

    fake_cfg = SimpleNamespace(
        server_configs=[SimpleNamespace(type="ctx", hostname="127.0.0.1", port=0, other_args={})],
        ctx_frontend_affinity=None,
        allow_request_chat_template=False,
        internal_request_auth_key=None,
    )
    built_args: dict[str, Any] = {"backend": "pytorch", "model": "dummy"}
    if caller_overrides is not None:
        built_args["env_overrides"] = dict(caller_overrides)

    monkeypatch.setattr(
        disagg_module._command_telemetry,
        "apply_disaggregated_telemetry_config",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(disagg_module, "parse_disagg_config_file", lambda _path: fake_cfg)
    monkeypatch.setattr(serve, "_build_llm_args_from_disagg_server_cfg", lambda _other: built_args)
    monkeypatch.setattr(disagg_module, "mpi_rank", lambda: 0)
    orig_launch = serve.launch_server
    monkeypatch.setattr(
        serve,
        "launch_server",
        lambda *a, **kw: orig_launch(*a, report_addr=str(tmp_path / "addr"), **kw),
    )
    llm = Mock(side_effect=_LlmBuilt)
    monkeypatch.setattr(serve, "PyTorchLLM", llm)

    with pytest.raises(_LlmBuilt):
        disagg_module.disaggregated_mpi_worker.callback(
            config_file=str(tmp_path / "disagg.yaml"), log_level="info", telemetry=False
        )

    assert llm.call_args.kwargs["env_overrides"][_ENV] == expected


@pytest.mark.parametrize(
    "is_leader, instance_idx, peer_host_instances, peer_flags, expected_env",
    [
        (True, 0, [0, 0, 0], [False], "0"),
        (True, 0, [0, 1, 1], [False], "1"),
        (True, 0, [0, 0, 0], [True], "1"),
        (False, 1, [0, 1, 1], [False], None),
    ],
    ids=[
        "leader-dedicated-host",
        "leader-shared-host",
        "leader-asymmetric-shared-peer-host",
        "worker-joins-colocation-collectives",
    ],
)
def test_disaggregated_mpi_worker_probes_colocation_on_all_ranks_and_frees_comm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    is_leader: bool,
    instance_idx: int,
    peer_host_instances: list[int],
    peer_flags: list[bool],
    expected_env: str | None,
) -> None:
    _unset_env(monkeypatch, serve.DisaggLauncherEnvs.TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT)
    _unset_env(monkeypatch, serve.DisaggLauncherEnvs.TLLM_DISAGG_COLOCATED_INSTANCES)
    _unset_env(monkeypatch, serve.DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX)
    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "0")

    host_comm = _FakeHostComm(peer_host_instances)
    world_comm = _FakeWorldComm(host_comm)
    sub_comm = _FakeSubComm(peer_flags)
    fake_mpi = SimpleNamespace(COMM_WORLD=world_comm, COMM_TYPE_SHARED=42)
    fake_mpi4py = SimpleNamespace(
        MPI=fake_mpi, futures=SimpleNamespace(MPICommExecutor=_FakeMPICommExecutor)
    )
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi4py)
    monkeypatch.setitem(sys.modules, "mpi4py.futures", fake_mpi4py.futures)

    fake_cfg = SimpleNamespace(
        server_configs=[
            SimpleNamespace(type="ctx", hostname="127.0.0.1", port=0, other_args={}),
            SimpleNamespace(type="gen", hostname="127.0.0.1", port=0, other_args={}),
        ],
        ctx_frontend_affinity=None,
    )
    monkeypatch.setattr(
        disagg_module._command_telemetry,
        "apply_disaggregated_telemetry_config",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(disagg_module, "parse_disagg_config_file", lambda _path: fake_cfg)
    monkeypatch.setattr(disagg_module, "set_cuda_device", lambda: None)
    monkeypatch.setattr(
        "tensorrt_llm.llmapi.disagg_utils.split_world_comm",
        lambda _cfgs: (is_leader, instance_idx, sub_comm),
    )
    monkeypatch.setattr("tensorrt_llm._utils.set_mpi_comm", lambda _comm: None)
    monkeypatch.setattr("tensorrt_llm._utils.global_mpi_rank", lambda: instance_idx)
    monkeypatch.setattr("tensorrt_llm._utils.mpi_rank", lambda: 0 if is_leader else 1)
    monkeypatch.setattr(serve, "_build_llm_args_from_disagg_server_cfg", lambda _other: {})

    captured_env: dict[str, str | None] = {}

    def _capture_leader(
        _sub_comm: Any, _instance_idx: int, _config_file: str, _log_level: str
    ) -> None:
        captured_env["colocated"] = disagg_module.os.environ.get(
            serve.DisaggLauncherEnvs.TLLM_DISAGG_COLOCATED_INSTANCES
        )

    monkeypatch.setattr(disagg_module, "_launch_disaggregated_leader", _capture_leader)

    disagg_module.disaggregated_mpi_worker.callback(
        config_file=str(tmp_path / "disagg.yaml"), log_level="info", telemetry=False
    )

    assert world_comm.split_types == [fake_mpi.COMM_TYPE_SHARED]
    assert host_comm.gathered_ids == [instance_idx]
    assert len(sub_comm.gathered_flags) == 1
    assert host_comm.freed is True
    if is_leader:
        assert captured_env["colocated"] == expected_env
    else:
        assert serve.DisaggLauncherEnvs.TLLM_DISAGG_COLOCATED_INSTANCES not in serve.os.environ
