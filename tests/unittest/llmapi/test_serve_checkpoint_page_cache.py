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
from unittest.mock import Mock

import pytest

from tensorrt_llm.commands import serve

pytestmark = pytest.mark.cpu_only

_ENV = "TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE"


class _LlmBuilt(Exception):
    """Raised by the stand-in LLM once launch_server reaches model construction."""


class _FakeHostComm:
    def __init__(self, instance_ids_on_host: list[int]) -> None:
        self._ids = instance_ids_on_host
        self.freed = False

    def allgather(self, instance_idx: int) -> list[int]:
        return list(self._ids)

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

    def allgather(self, local_flag: bool) -> list[bool]:
        return [local_flag, *self._peer_flags]


def _run_launch_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, llm_args: dict
) -> tuple[Mock, dict]:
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
    llm_args: dict,
    *,
    protocol: str = "http",
) -> dict:
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.setattr(serve, "get_is_diffusion_only_model", lambda *_a, **_k: False)
    monkeypatch.setattr(serve, "device_count", lambda: 1)
    monkeypatch.setattr(serve, "get_llm_args", lambda *_a, **_k: (llm_args, None))

    captured: dict = {}

    def _capture(*_a, **kwargs):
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
    monkeypatch.delenv(_ENV, raising=False)
    caller_args = {"backend": "pytorch", "model": "dummy", "num_serve_frontends": 1}

    _, built_kwargs = _run_launch_server(monkeypatch, tmp_path, caller_args)

    assert built_kwargs["env_overrides"][_ENV] == "auto"
    assert "env_overrides" not in caller_args


@pytest.mark.parametrize("explicit_value", ["0", "1"])
def test_launch_server_respects_explicit_env_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, explicit_value: str
) -> None:
    monkeypatch.delenv(_ENV, raising=False)
    caller_overrides = {_ENV: explicit_value, "OTHER_VAR": "x"}

    _, built_kwargs = _run_launch_server(monkeypatch, tmp_path, {"env_overrides": caller_overrides})

    assert built_kwargs["env_overrides"][_ENV] == explicit_value
    assert built_kwargs["env_overrides"]["OTHER_VAR"] == "x"


@pytest.mark.parametrize("env_value", ["0", "1"])
def test_launch_server_respects_process_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env_value: str
) -> None:
    monkeypatch.setenv(_ENV, env_value)

    _, built_kwargs = _run_launch_server(monkeypatch, tmp_path, {})

    assert _ENV not in (built_kwargs.get("env_overrides") or {})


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
    monkeypatch.delenv(_ENV, raising=False)
    caller_args = {"backend": "pytorch", "model": "dummy", "num_serve_frontends": 1}

    launched_llm_args = _run_serve_cli(monkeypatch, cli_args, caller_args, protocol=protocol)

    assert launched_llm_args["env_overrides"][_ENV] == "auto"
    assert "env_overrides" not in caller_args


@pytest.mark.parametrize(
    "protocol, cli_args",
    [
        ("openengine", ["dummy/model", "--grpc", "--grpc-protocol", "openengine"]),
        ("smg", ["dummy/model", "--grpc", "--grpc-protocol", "smg"]),
    ],
    ids=["grpc-openengine", "grpc-smg"],
)
def test_serve_cli_grpc_respects_process_env_and_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch, protocol: str, cli_args: list[str]
) -> None:
    monkeypatch.setenv(_ENV, "0")
    launched_from_env = _run_serve_cli(
        monkeypatch,
        cli_args,
        {"backend": "pytorch", "model": "dummy", "num_serve_frontends": 1},
        protocol=protocol,
    )
    assert _ENV not in (launched_from_env.get("env_overrides") or {})

    monkeypatch.delenv(_ENV, raising=False)
    launched_from_override = _run_serve_cli(
        monkeypatch,
        cli_args,
        {
            "backend": "pytorch",
            "model": "dummy",
            "num_serve_frontends": 1,
            "env_overrides": {_ENV: "0", "OTHER_VAR": "y"},
        },
        protocol=protocol,
    )
    assert launched_from_override["env_overrides"][_ENV] == "0"
    assert launched_from_override["env_overrides"]["OTHER_VAR"] == "y"


@pytest.mark.parametrize(
    "protocol, cli_args",
    [
        ("http", ["dummy/model"]),
        ("openengine", ["dummy/model", "--grpc", "--grpc-protocol", "openengine"]),
        ("smg", ["dummy/model", "--grpc", "--grpc-protocol", "smg"]),
    ],
    ids=["http", "grpc-openengine", "grpc-smg"],
)
def test_serve_cli_leaves_non_pytorch_backend_untouched(
    monkeypatch: pytest.MonkeyPatch, protocol: str, cli_args: list[str]
) -> None:
    monkeypatch.delenv(_ENV, raising=False)
    launched_llm_args = _run_serve_cli(
        monkeypatch,
        cli_args,
        {"backend": "trt", "model": "dummy", "num_serve_frontends": 1},
        protocol=protocol,
    )

    assert _ENV not in (launched_llm_args.get("env_overrides") or {})


@pytest.mark.parametrize(
    "colocated_env, expected",
    [
        ("1", "0"),
        ("0", "auto"),
        (None, "auto"),
    ],
)
def test_disaggregated_mpi_worker_client_sets_page_cache_default_by_colocation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    colocated_env: str | None,
    expected: str,
) -> None:
    monkeypatch.delenv(_ENV, raising=False)
    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "0")
    monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT, "1")
    monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX, "0")
    if colocated_env is None:
        monkeypatch.delenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_COLOCATED_INSTANCES, raising=False)
    else:
        monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_COLOCATED_INSTANCES, colocated_env)
    monkeypatch.delenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_ROLE, raising=False)

    fake_cfg = SimpleNamespace(
        server_configs=[
            SimpleNamespace(type="ctx", hostname="127.0.0.1", port=18080, other_args={})
        ],
        ctx_frontend_affinity=None,
        allow_request_chat_template=False,
        internal_request_auth_key=None,
    )
    monkeypatch.setattr(
        serve._command_telemetry, "apply_disaggregated_telemetry_config", lambda *_a, **_k: None
    )
    monkeypatch.setattr(serve, "parse_disagg_config_file", lambda _path: fake_cfg)
    monkeypatch.setattr(
        serve,
        "_build_llm_args_from_disagg_server_cfg",
        lambda _other: {"backend": "pytorch", "model": "dummy"},
    )
    monkeypatch.setattr(serve, "mpi_rank", lambda: 0)
    llm = Mock(side_effect=_LlmBuilt)
    monkeypatch.setattr(serve, "PyTorchLLM", llm)

    with pytest.raises(_LlmBuilt):
        serve.disaggregated_mpi_worker.callback(
            config_file=str(tmp_path / "disagg.yaml"), log_level="info", telemetry=False
        )

    assert llm.call_args.kwargs["env_overrides"][_ENV] == expected


def test_disaggregated_mpi_worker_client_preserves_explicit_override_when_colocated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(_ENV, raising=False)
    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "0")
    monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT, "1")
    monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX, "0")
    monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_COLOCATED_INSTANCES, "1")
    monkeypatch.delenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_ROLE, raising=False)

    fake_cfg = SimpleNamespace(
        server_configs=[
            SimpleNamespace(type="ctx", hostname="127.0.0.1", port=18080, other_args={})
        ],
        ctx_frontend_affinity=None,
        allow_request_chat_template=False,
        internal_request_auth_key=None,
    )
    monkeypatch.setattr(
        serve._command_telemetry, "apply_disaggregated_telemetry_config", lambda *_a, **_k: None
    )
    monkeypatch.setattr(serve, "parse_disagg_config_file", lambda _path: fake_cfg)
    monkeypatch.setattr(
        serve,
        "_build_llm_args_from_disagg_server_cfg",
        lambda _other: {"backend": "pytorch", "model": "dummy", "env_overrides": {_ENV: "1"}},
    )
    monkeypatch.setattr(serve, "mpi_rank", lambda: 0)
    llm = Mock(side_effect=_LlmBuilt)
    monkeypatch.setattr(serve, "PyTorchLLM", llm)

    with pytest.raises(_LlmBuilt):
        serve.disaggregated_mpi_worker.callback(
            config_file=str(tmp_path / "disagg.yaml"), log_level="info", telemetry=False
        )

    assert llm.call_args.kwargs["env_overrides"][_ENV] == "1"


@pytest.mark.parametrize(
    "host_instances, peer_flags, expected_env",
    [
        ([0, 0, 0, 0], [False], "0"),
        ([0, 0, 1, 1], [False], "1"),
        ([0, 0, 0, 0], [True], "1"),
    ],
    ids=["dedicated-host", "shared-host", "asymmetric-shared-peer-host"],
)
def test_disaggregated_mpi_worker_leader_exports_colocation_flag_and_frees_comm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    host_instances: list[int],
    peer_flags: list[bool],
    expected_env: str,
) -> None:
    monkeypatch.delenv(
        serve.DisaggLauncherEnvs.TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT, raising=False
    )
    monkeypatch.delenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_COLOCATED_INSTANCES, raising=False)
    monkeypatch.delenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX, raising=False)
    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "0")

    host_comm = _FakeHostComm(host_instances)
    world_comm = _FakeWorldComm(host_comm)
    sub_comm = _FakeSubComm(peer_flags)
    fake_mpi = SimpleNamespace(COMM_WORLD=world_comm, COMM_TYPE_SHARED=42)
    fake_mpi4py = SimpleNamespace(MPI=fake_mpi, futures=SimpleNamespace(MPICommExecutor=Mock()))
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi4py)
    monkeypatch.setitem(sys.modules, "mpi4py.futures", fake_mpi4py.futures)

    fake_cfg = SimpleNamespace(
        server_configs=[
            SimpleNamespace(type="ctx", hostname="127.0.0.1", port=18080, other_args={})
        ],
        ctx_frontend_affinity=None,
    )
    monkeypatch.setattr(
        serve._command_telemetry, "apply_disaggregated_telemetry_config", lambda *_a, **_k: None
    )
    monkeypatch.setattr(serve, "parse_disagg_config_file", lambda _path: fake_cfg)
    monkeypatch.setattr(serve, "set_cuda_device", lambda: None)
    monkeypatch.setattr(
        "tensorrt_llm.llmapi.disagg_utils.split_world_comm",
        lambda _cfgs: (True, 0, sub_comm),
    )
    monkeypatch.setattr("tensorrt_llm._utils.set_mpi_comm", lambda _comm: None)
    monkeypatch.setattr("tensorrt_llm._utils.global_mpi_rank", lambda: 0)
    monkeypatch.setattr("tensorrt_llm._utils.mpi_rank", lambda: 0)
    monkeypatch.setattr(serve, "_build_llm_args_from_disagg_server_cfg", lambda _other: {})

    captured_env: dict[str, str | None] = {}

    def _capture_leader(_sub_comm, _instance_idx, _config_file, _log_level):
        captured_env["colocated"] = serve.os.environ.get(
            serve.DisaggLauncherEnvs.TLLM_DISAGG_COLOCATED_INSTANCES
        )

    monkeypatch.setattr(serve, "_launch_disaggregated_leader", _capture_leader)

    serve.disaggregated_mpi_worker.callback(
        config_file=str(tmp_path / "disagg.yaml"), log_level="info", telemetry=False
    )

    assert captured_env["colocated"] == expected_env
    assert world_comm.split_types == [fake_mpi.COMM_TYPE_SHARED]
    assert host_comm.freed is True
