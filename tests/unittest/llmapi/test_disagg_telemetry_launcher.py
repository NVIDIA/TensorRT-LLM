# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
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
"""Smoke tests for disaggregated launcher telemetry environment propagation."""

import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from click.testing import CliRunner

from tensorrt_llm.commands import serve
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _isolate_prometheus_multiproc_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent launcher tests from reusing a deleted Prometheus temp dir."""
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)


def _mock_llmapi_modules(
    monkeypatch: pytest.MonkeyPatch,
    split_mpi_env: Callable[[], tuple[dict[str, str], dict[str, str]]],
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm.llmapi.mgmn_leader_node",
        SimpleNamespace(launch_server_main=lambda sub_comm: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm.executor.mpi_session",
        SimpleNamespace(split_mpi_env=split_mpi_env),
    )


def test_disaggregated_command_sets_shared_deployment_id(monkeypatch) -> None:
    """The top-level disagg launcher assigns one deployment id for child workers."""
    monkeypatch.delenv(
        serve.DisaggLauncherEnvs.TLLM_DISAGG_DEPLOYMENT_ID,
        raising=False,
    )

    disagg_config = SimpleNamespace(
        hostname="127.0.0.1",
        port=0,
        schedule_style=None,
        num_workers=1,
        disagg_coordinator_url=None,
    )
    fake_socket = mock.MagicMock()
    fake_socket.__enter__.return_value = fake_socket
    deployment_id = SimpleNamespace(hex="deploy123")

    with (
        mock.patch.object(serve.uuid, "uuid4", return_value=deployment_id),
        mock.patch.object(serve, "parse_disagg_config_file", return_value=disagg_config),
        mock.patch.object(serve._command_telemetry, "apply_disaggregated_telemetry_config"),
        mock.patch.object(serve.socket, "socket", return_value=fake_socket),
        mock.patch.object(serve, "parse_metadata_server_config_file", return_value=None),
        mock.patch.object(serve, "OpenAIDisaggServer"),
        mock.patch.object(serve.uvloop, "run"),
    ):
        serve.disaggregated.callback(
            config_file="disagg.yaml",
            metadata_server_config_file=None,
            server_start_timeout=180,
            request_timeout=180,
            log_level="info",
            metrics_log_interval=0,
            schedule_style=None,
            telemetry=True,
            report_addr=None,
        )

    assert os.environ[serve.DisaggLauncherEnvs.TLLM_DISAGG_DEPLOYMENT_ID] == "deploy123"
    assert os.environ[serve.DisaggLauncherEnvs.TLLM_DISAGG_ROLE] == "server_coordinator"
    fake_socket.bind.assert_called_once_with(("127.0.0.1", 0))


def test_disaggregated_command_identifies_coordinator(monkeypatch) -> None:
    """A multi-frontend deployment labels its coordinator process explicitly."""
    disagg_config = SimpleNamespace(
        hostname="127.0.0.1",
        port=8000,
        schedule_style=None,
        num_workers=2,
        disagg_coordinator_url=None,
    )

    with (
        mock.patch.object(serve, "parse_disagg_config_file", return_value=disagg_config),
        mock.patch.object(serve._command_telemetry, "apply_disaggregated_telemetry_config"),
        mock.patch.object(serve, "parse_metadata_server_config_file", return_value=None),
        mock.patch.object(serve, "_serve_coordinator_and_fleet") as serve_coordinator,
    ):
        serve.disaggregated.callback(
            config_file="disagg.yaml",
            metadata_server_config_file=None,
            server_start_timeout=180,
            request_timeout=180,
            log_level="info",
            metrics_log_interval=0,
            schedule_style=None,
            telemetry=True,
            report_addr=None,
        )

    assert os.environ[serve.DisaggLauncherEnvs.TLLM_DISAGG_ROLE] == "coordinator"
    serve_coordinator.assert_called_once()


def test_disaggregated_command_accepts_no_telemetry() -> None:
    """The public disaggregated command has an effective CLI opt-out."""
    disagg_config = SimpleNamespace(
        hostname="127.0.0.1",
        port=0,
        schedule_style=None,
        num_workers=1,
        disagg_coordinator_url=None,
    )
    fake_socket = mock.MagicMock()
    fake_socket.__enter__.return_value = fake_socket

    with (
        mock.patch.object(serve, "parse_disagg_config_file", return_value=disagg_config),
        mock.patch.object(
            serve._command_telemetry, "apply_disaggregated_telemetry_config"
        ) as apply_config,
        mock.patch.object(serve.socket, "socket", return_value=fake_socket),
        mock.patch.object(serve, "parse_metadata_server_config_file", return_value=None),
        mock.patch.object(serve, "OpenAIDisaggServer"),
        mock.patch.object(serve.uvloop, "run"),
    ):
        result = CliRunner().invoke(
            serve.disaggregated,
            ["--no-telemetry", "--config", "disagg.yaml"],
        )

    assert result.exit_code == 0, result.output
    apply_config.assert_called_once_with(
        "disagg.yaml",
        telemetry=False,
    )


@pytest.mark.parametrize("schedule_style", ["context_first", "generation_first"])
def test_launch_disagg_fleet_propagates_resolved_schedule_style(
    monkeypatch,
    schedule_style,
) -> None:
    """Fleet children receive the resolved CLI-or-config schedule style."""
    real_popen = subprocess.Popen
    observed_envs = []
    fleet_processes = []
    registered_cleanups = []
    signal_handlers = {}

    class _FakePopen:
        pid = 12345

        def __init__(self, _command, **kwargs):
            observed_envs.append(kwargs["env"])
            fleet_processes.append(self)
            self.returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -signal.SIGTERM

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            self.returncode = -signal.SIGKILL

    disagg_config = SimpleNamespace(
        hostname="127.0.0.1",
        port=8000,
        schedule_style=schedule_style,
    )
    monkeypatch.setattr(serve.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(serve.atexit, "register", registered_cleanups.append)
    monkeypatch.setattr(
        serve.signal,
        "signal",
        lambda signal_number, handler: signal_handlers.__setitem__(signal_number, handler),
    )
    monkeypatch.setenv("TRTLLM_NO_USAGE_STATS", "1")
    monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_ROLE, "coordinator")

    serve._launch_disagg_fleet(
        disagg_config,
        "disagg.yaml",
        None,
        180,
        180,
        1,
        "http://coordinator:8001",
    )

    assert observed_envs[0][serve.DisaggWorkerEnvs.TLLM_DISAGG_SCHEDULE_STYLE] == schedule_style
    assert observed_envs[0]["TRTLLM_NO_USAGE_STATS"] == "1"
    assert serve.DisaggLauncherEnvs.TLLM_DISAGG_ROLE not in observed_envs[0]
    assert signal_handlers[signal.SIGTERM] is serve._command_telemetry.raise_signal_exit
    with pytest.raises(serve._command_telemetry.SignalExit):
        signal_handlers[signal.SIGTERM](signal.SIGTERM, None)
    assert fleet_processes[0].poll() is None
    registered_cleanups[0]()
    assert fleet_processes[0].poll() == -signal.SIGTERM

    child = real_popen(
        [
            sys.executable,
            "-c",
            "import os,sys; sys.exit(0 if os.environ.get('TRTLLM_NO_USAGE_STATS') == '1' else 1)",
        ],
        env=observed_envs[0],
    )
    assert child.wait(timeout=10) == 0


@pytest.mark.parametrize(
    ("config_style", "resolved_style"),
    [
        ("context_first", "generation_first"),
        ("generation_first", "context_first"),
    ],
)
def test_build_fleet_worker_applies_resolved_schedule_style(
    monkeypatch,
    config_style,
    resolved_style,
) -> None:
    """A fleet worker overrides its reparsed YAML with the parent resolution."""
    disagg_config = SimpleNamespace(schedule_style=config_style)
    monkeypatch.setenv(serve.DisaggWorkerEnvs.TLLM_DISAGG_CONFIG_FILE, "disagg.yaml")
    monkeypatch.setenv(
        serve.DisaggWorkerEnvs.TLLM_DISAGG_COORDINATOR_URL,
        "http://coordinator:8001",
    )
    monkeypatch.setenv(
        serve.DisaggWorkerEnvs.TLLM_DISAGG_SCHEDULE_STYLE,
        resolved_style,
    )

    with (
        mock.patch.object(serve, "parse_disagg_config_file", return_value=disagg_config),
        mock.patch.object(serve, "parse_metadata_server_config_file", return_value=None),
        mock.patch.object(serve, "OpenAIDisaggServer") as mock_server,
    ):
        serve._build_disagg_server_from_env()

    assert disagg_config.schedule_style == resolved_style
    assert mock_server.call_args.kwargs["config"] is disagg_config


@pytest.mark.parametrize("signal_number", [signal.SIGTERM, signal.SIGINT])
def test_launch_disaggregated_leader_signal_cleans_up_and_reports(
    monkeypatch,
    signal_number,
) -> None:
    """The leader preserves env and unwinds signals through normal cleanup."""
    observed = {}
    installed_handlers = {}
    handler_registrations = []
    original_handlers = {
        signal.SIGTERM: signal.SIG_DFL,
        signal.SIGINT: signal.SIG_IGN,
    }

    child = mock.MagicMock(pid=12345)
    child.poll.side_effect = [None, -signal.SIGTERM]
    child.wait.return_value = -signal.SIGTERM

    def _fake_popen(command, **kwargs):
        observed.update(command=command, env=kwargs["env"])
        return child

    def _install_handler(signum, handler):
        installed_handlers[signum] = handler
        handler_registrations.append((signum, handler))

    def _raise_installed_signal(_sub_comm):
        installed_handlers[signal_number](signal_number, None)

    monkeypatch.setenv(
        serve.DisaggLauncherEnvs.TLLM_DISAGG_DEPLOYMENT_ID,
        "deploy123",
    )
    monkeypatch.setenv("TRTLLM_NO_USAGE_STATS", "1")
    monkeypatch.setattr(serve, "_child_p_global", None)
    monkeypatch.setattr(serve, "find_free_ipc_addr", lambda: "ipc://fake-proxy")
    monkeypatch.setattr(serve.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(
        serve.signal,
        "getsignal",
        lambda signum: original_handlers[signum],
    )
    monkeypatch.setattr(serve.signal, "signal", _install_handler)
    monkeypatch.setattr(serve.sys, "argv", ["trtllm-serve"])
    _mock_llmapi_modules(monkeypatch, lambda: (dict(os.environ), {}))
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm.llmapi.mgmn_leader_node",
        SimpleNamespace(launch_server_main=_raise_installed_signal),
    )

    with (
        mock.patch.object(
            serve._command_telemetry.usage,
            "get_observed_signal",
            return_value=0,
        ),
        mock.patch.object(
            serve._command_telemetry.usage,
            "record_observed_signal",
        ) as record_signal,
        mock.patch.object(
            serve._command_telemetry.usage,
            "report_exit",
        ) as report_exit,
        pytest.raises(serve._command_telemetry.SignalExit) as raised,
    ):
        serve._command_telemetry.run_with_terminal_reporting(
            lambda: serve._launch_disaggregated_leader(
                SimpleNamespace(Get_rank=lambda: 0), 2, "disagg.yaml", "info"
            ),
            default_usage_context="disaggregated",
        )

    assert observed["env"][serve.DisaggLauncherEnvs.TLLM_DISAGG_DEPLOYMENT_ID] == "deploy123"
    assert observed["env"][serve.DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX] == "2"
    assert observed["env"]["TRTLLM_NO_USAGE_STATS"] == "1"
    assert (
        observed["env"][serve.DisaggLauncherEnvs.TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT] == "1"
    )
    assert observed["command"] == [
        sys.executable,
        "-S",
        str(Path(serve.__file__).resolve().parents[1] / "llmapi" / "_llmapi_process_guard.py"),
        "--parent-pid",
        str(os.getpid()),
        "--term-grace",
        "5",
        "--autonomous",
        "--role",
        "proxy",
        "--",
        "python3",
        "trtllm-serve",
        "disaggregated_mpi_worker",
        "-c",
        "disagg.yaml",
        "--log_level",
        "info",
    ]
    assert handler_registrations[:2] == [
        (signal.SIGTERM, serve._command_telemetry.raise_signal_exit),
        (signal.SIGINT, serve._command_telemetry.raise_signal_exit),
    ]
    assert raised.value.signal_number == signal_number
    assert raised.value.code == 128 + signal_number
    child.terminate.assert_called_once_with()
    child.wait.assert_called_once_with(timeout=30)
    child.kill.assert_not_called()
    assert installed_handlers == original_handlers
    record_signal.assert_called_once_with(signal_number)
    outcome = report_exit.call_args.args[0]
    assert outcome.termination_kind == "signal"
    assert outcome.exit_code == 128 + signal_number
    assert outcome.signal_number == signal_number


def test_fleet_worker_uses_process_wide_telemetry_setting() -> None:
    """The direct fleet boundary does not construct an enabled override."""
    with (
        mock.patch.object(serve, "apply_usage_session_config") as apply_config,
        mock.patch.object(serve, "_run_fleet_worker_impl"),
        mock.patch.object(
            serve._command_telemetry.usage,
            "get_observed_signal",
            return_value=0,
        ),
        mock.patch.object(serve._command_telemetry.usage, "set_lifecycle_phase"),
        mock.patch.object(
            serve._command_telemetry.usage,
            "report_exit",
        ) as report_exit,
    ):
        serve._run_fleet_worker()

    assert apply_config.call_args.args == ()
    assert report_exit.call_args.kwargs["telemetry_config"] is None
    assert report_exit.call_args.kwargs["default_usage_context"] == "disaggregated"


def test_disaggregated_mpi_worker_exposes_telemetry_option() -> None:
    """Independent MPI deployment roots can apply the same CLI opt-out."""
    parameter_names = {parameter.name for parameter in serve.disaggregated_mpi_worker.params}
    assert "telemetry" in parameter_names


@pytest.mark.parametrize(
    ("server_type", "expected_role"),
    [
        ("ctx", "context"),
        ("gen", "generation"),
    ],
)
def test_launch_disaggregated_server_sets_worker_role(
    monkeypatch,
    server_type,
    expected_role,
) -> None:
    """Worker launch maps disagg server type to telemetry role env."""
    monkeypatch.setenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX, "0")
    monkeypatch.delenv(serve.DisaggLauncherEnvs.TLLM_DISAGG_ROLE, raising=False)

    llm_args = {"model": "dummy/model"}
    server_config = SimpleNamespace(
        type=server_type, hostname="127.0.0.1", port=8000, profiles=None
    )
    disagg_config = SimpleNamespace(
        server_configs=[server_config],
        allow_request_chat_template=False,
    )

    with (
        mock.patch.object(serve, "parse_disagg_config_file", return_value=disagg_config),
        mock.patch.object(serve, "mpi_rank", return_value=0),
        mock.patch.object(serve, "launch_server") as mock_launch_server,
    ):
        serve._launch_disaggregated_server("disagg.yaml", llm_args)

    assert os.environ[serve.DisaggLauncherEnvs.TLLM_DISAGG_ROLE] == expected_role
    mock_launch_server.assert_called_once_with(
        host="127.0.0.1",
        port=8000,
        llm_args=llm_args,
        allow_request_chat_template=False,
        multi_frontend_enabled=False,
    )


def test_rank_info_key_is_carried_by_transceiver_config():
    import pickle

    args: dict[str, object] = {"cache_transceiver_config": {"backend": "NIXL"}}
    serve._set_rank_info_auth_key(args, b"shared-key")
    config = args["cache_transceiver_config"]
    assert isinstance(config, CacheTransceiverConfig)
    assert pickle.loads(pickle.dumps(config))._rank_info_auth_key == b"shared-key"
    assert "_rank_info_auth_key" not in args
    assert "_rank_info_auth_key" not in config.model_dump()
    assert not config._track_profile_writers
    serve._set_rank_info_auth_key(args, None, worker_profiles=True)
    profile = pickle.loads(pickle.dumps(args["cache_transceiver_config"]))
    assert profile._track_profile_writers and not profile.enable_kv_sleep
    assert profile._rank_info_auth_key == b"shared-key"
    assert "_track_profile_writers" not in profile.model_dump()


@pytest.mark.parametrize("protocol", ["openengine", "smg"])
@pytest.mark.parametrize("key", [None, "deployment-key"])
@pytest.mark.parametrize("with_transceiver", [False, True])
def test_grpc_cli_propagates_rank_info_key(tmp_path, monkeypatch, protocol, key, with_transceiver):
    config = tmp_path / "worker.yaml"
    config.write_text(
        (f"internal_request_auth_key: {key}\n" if key is not None else "")
        + ("cache_transceiver_config:\n  backend: NIXL\n" if with_transceiver else "")
    )
    launch = mock.Mock()
    module = SimpleNamespace(launch_server=launch, launch_smg_server=launch)
    monkeypatch.setitem(sys.modules, f"tensorrt_llm.grpc.{protocol}.server", module)
    monkeypatch.setattr(serve, "get_is_diffusion_only_model", lambda _: False)
    monkeypatch.setattr(serve, "device_count", lambda: 1)
    monkeypatch.setattr(serve, "find_spec", lambda _: object())

    serve.main(
        args=["dummy/model", "--config", str(config), "--grpc", "--grpc-protocol", protocol],
        standalone_mode=False,
    )

    launch.assert_called_once()
    llm_args = launch.call_args.kwargs["llm_args"]
    transceiver = llm_args.get("cache_transceiver_config")
    if not with_transceiver:
        assert transceiver is None
    elif key is None:
        assert transceiver == {"backend": "NIXL"}
    else:
        assert transceiver.backend == "NIXL"
        assert transceiver._rank_info_auth_key == key.encode()
        assert "_rank_info_auth_key" not in transceiver.model_dump()
    assert "internal_request_auth_key" not in llm_args


@pytest.mark.parametrize("role", ["CONTEXT", "GENERATION"])
def test_openengine_fixed_role_launch(tmp_path, monkeypatch, role):
    config = tmp_path / "fixed.yaml"
    config.write_text("cache_transceiver_config:\n  backend: NIXL\n")
    launch = mock.Mock()
    monkeypatch.setitem(
        sys.modules, "tensorrt_llm.grpc.openengine.server", SimpleNamespace(launch_server=launch)
    )
    monkeypatch.setattr(serve, "get_is_diffusion_only_model", lambda _: False)
    monkeypatch.setattr(serve, "device_count", lambda: 1)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "unset")
    cli = ["dummy/model", "--config", str(config), "--grpc", "--grpc-protocol"]
    serve.main(args=[*cli, "openengine", "--server_role", role], standalone_mode=False)
    kwargs = launch.call_args.kwargs
    assert kwargs["fixed_role"] == role
    assert kwargs["worker_profiles"] is None
    assert kwargs["llm_args"]["env_overrides"]["TRTLLM_DISAGG_ROLE"] == role.lower()
    assert os.environ["TRTLLM_DISAGG_ROLE"] == role.lower()
    with pytest.raises(ValueError, match="server_role"):
        serve.main(args=[*cli, "smg", "--server_role", role], standalone_mode=False)
    launch.assert_called_once()


@pytest.mark.parametrize(
    "initial_adp,engine_routing,size", [(False, True, 8), (True, False, 2), (True, True, 8)]
)
def test_openengine_worker_profile_launch(tmp_path, monkeypatch, initial_adp, engine_routing, size):
    import yaml

    from tensorrt_llm.llmapi.worker_profiles import ATTENTION_LAYOUT_START

    args = dict(
        tensor_parallel_size=size,
        moe_expert_parallel_size=size,
        gpus_per_node=size,
        modeling_v2="off",
        disable_mm_encoder=True,
        max_num_tokens=1024,
        max_batch_size=32,
        kv_cache_config=dict(use_kv_cache_manager_v2=True, enable_block_reuse=False),
        cache_transceiver_config=dict(backend="NIXL", transceiver_runtime="PYTHON"),
    )
    config = tmp_path / "profiles.yaml"
    config.write_text(
        yaml.safe_dump(
            dict(
                args,
                enable_attention_dp=initial_adp,
                profile_name="one",
                alternative=[
                    dict(
                        profile_name="two", llm_args=dict(args, enable_attention_dp=not initial_adp)
                    )
                ],
            )
        )
    )
    launch = mock.Mock()
    monkeypatch.setitem(
        sys.modules, "tensorrt_llm.grpc.openengine.server", SimpleNamespace(launch_server=launch)
    )
    monkeypatch.setattr(serve, "get_is_diffusion_only_model", lambda _: False)
    monkeypatch.setattr(serve, "device_count", lambda: size)
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", "test-control")
    role = "GENERATION" if engine_routing else "CONTEXT"
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    cli = [
        "dummy/model",
        "--config",
        str(config),
        "--server_role",
        role,
        "--grpc",
        "--grpc-protocol",
        "openengine",
    ]
    if engine_routing:
        cli.extend(["--openengine-worker-routing", "engine"])
    serve.main(args=cli, standalone_mode=False)
    kwargs = launch.call_args.kwargs
    assert kwargs["engine_managed_routing"] is engine_routing
    assert [p.enable_attention_dp for p in kwargs["worker_profiles"]] == [
        initial_adp,
        not initial_adp,
    ]
    assert kwargs["runtime_control_api_key"] == "test-control"
    prepared = kwargs["llm_args"]
    assert prepared["enable_attention_dp"]
    assert kwargs["fixed_role"] is None
    layout = "DEP" if initial_adp else "TEP"
    assert prepared["env_overrides"][ATTENTION_LAYOUT_START] == f"{layout}{size}"
    assert prepared["cache_transceiver_config"]._track_profile_writers
    assert "runtime_control_api_key" not in prepared

    if engine_routing:
        with pytest.raises(ValueError, match="KV events"):
            serve.main(args=[*cli, "--openengine-enable-load-metrics"], standalone_mode=False)
        data = yaml.safe_load(config.read_text())
        data["alternative"][0]["role"] = "CONTEXT"
        config.write_text(yaml.safe_dump(data))
        with pytest.raises(ValueError, match="fixed CONTEXT or GENERATION"):
            serve.main(args=cli, standalone_mode=False)
        launch.assert_called_once()
