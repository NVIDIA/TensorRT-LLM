#!/usr/bin/env python3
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
"""Run `jenkins/scripts/slurm_model_express_services.sh` as the sbatch launch script does.

Stub `srun` and `enroot` commands stand in for Slurm and the service images: the `srun` stub
listens on the port that Redis or the ModelExpress server would, or plays the peer step of a
two-node job. Stub `scontrol` and `ip` commands give the job's nodes and the batch host's address.
"""

import json
import os
import random
import signal
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SERVICES = REPO_ROOT / "jenkins" / "scripts" / "slurm_model_express_services.sh"

# `srun [--options] <service command>` logs its arguments to FAKE_SRUN_ARGV_LOG and
# `<service> <port> <pid>` to FAKE_SERVICE_LOG. Then it listens on the service's port until it
# is killed, or exits at once when FAKE_FAILING_SERVICE names it. The service that
# FAKE_SIGTERM_IGNORING_SERVICE names ignores SIGTERM. A command that ends with `peer.sh` is the
# peer step. It logs its netrc to FAKE_PEER_NETRC_LOG and, as its download does, deletes it after
# FAKE_PEER_DOWNLOAD_SECONDS, unless FAKE_PEER_KEEPS_NETRC is set. Then it exits at once with
# FAKE_PEER_EXITS, with status FAKE_PEER_EXIT_CODE (default 0), or runs until the spool's shutdown
# file appears, or, with FAKE_PEER_IGNORES_SHUTDOWN, until it is killed. With FAKE_SRUN_ENV_LOG,
# every call also logs its step, its BASH_ENV, the names of the job credentials that it has, and
# its HF_HUB_OFFLINE; never the credentials' values.
_SRUN_STUB = """#!/usr/bin/env python3
import json
import os
import signal
import socket
import sys
import time

with open(os.environ["FAKE_SRUN_ARGV_LOG"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
args = sys.argv[1:]
while args and args[0].startswith("--"):
    args.pop(0)
if os.environ.get("FAKE_SRUN_ENV_LOG"):
    credentials = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GITHUB_CLONE_TOKEN", "S3_SECRET_KEY",
                   "NGC_API_KEY", "NGC_CLI_API_KEY")
    if args[0].endswith("peer.sh"):
        step = "peer"
    else:
        step = "redis" if args[0] == "redis-server" else "server"
    with open(os.environ["FAKE_SRUN_ENV_LOG"], "a") as log:
        log.write(json.dumps({
            "step": step,
            "BASH_ENV": os.environ.get("BASH_ENV"),
            "credentials": sorted(name for name in credentials if name in os.environ),
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        }) + "\\n")
if args[0].endswith("peer.sh"):
    with open(os.environ["FAKE_SERVICE_LOG"], "a") as log:
        log.write(f"peer 0 {os.getpid()}\\n")
    netrc = os.environ.get("ARTIFACTORY_NETRC") or None
    with open(os.environ["FAKE_PEER_NETRC_LOG"], "w") as log:
        json.dump(
            {
                "path": netrc,
                "content": open(netrc).read() if netrc else None,
                "mode": os.stat(netrc).st_mode & 0o777 if netrc else None,
                "job_netrc": os.environ.get("MX_JOB_NETRC"),
            },
            log,
        )
    if netrc and not os.environ.get("FAKE_PEER_KEEPS_NETRC"):
        time.sleep(float(os.environ.get("FAKE_PEER_DOWNLOAD_SECONDS", "0")))
        os.remove(netrc)
    if os.environ.get("FAKE_PEER_EXITS"):
        code = int(os.environ.get("FAKE_PEER_EXIT_CODE", "0"))
        print("fake peer step: exiting with", code, flush=True)
        sys.exit(code)
    shutdown = os.path.join(os.environ["MX_E2E_PEER_DIR"], "shutdown")
    while os.environ.get("FAKE_PEER_IGNORES_SHUTDOWN") or not os.path.exists(shutdown):
        time.sleep(0.1)
    sys.exit(0)
name = "redis" if args[0] == "redis-server" else "server"
port = int(args[args.index("--port") + 1]) if "--port" in args else int(args[-1])
with open(os.environ["FAKE_SERVICE_LOG"], "a") as log:
    log.write(f"{name} {port} {os.getpid()}\\n")
if os.environ.get("FAKE_FAILING_SERVICE") == name:
    sys.exit(3)
if os.environ.get("FAKE_SIGTERM_IGNORING_SERVICE") == name:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
listener = socket.socket()
listener.bind(("127.0.0.1", port))
listener.listen(8)
while True:
    connection, _ = listener.accept()
    connection.close()
"""

# `enroot info` names a data directory of this user; `enroot import -o <file>` fails, or writes
# the file when FAKE_ENROOT_IMPORT_SUCCEEDS is set.
_ENROOT_STUB = """#!/bin/bash
if [ "$1" = info ]; then
    echo "ENROOT_DATA_PATH=$FAKE_ENROOT_DATA"
    exit 0
fi
echo import >> "$FAKE_ENROOT_LOG"
if [ -n "${FAKE_ENROOT_IMPORT_SUCCEEDS:-}" ]; then
    echo squashfs > "$3"
    exit 0
fi
exit 1
"""

# `scontrol show hostnames` prints the nodes in FAKE_NODES, and `ip -4 route get` names the
# batch host's address 10.1.2.3.
_SCONTROL_STUB = """#!/bin/bash
printf '%s\\n' $FAKE_NODES
"""
_IP_STUB = """#!/bin/bash
echo "192.0.2.1 via 10.1.0.1 dev eth0 src 10.1.2.3 uid 1000"
"""

# `mv` fails when FAKE_MV_FAILS is set, and is the real `mv` otherwise.
_MV_STUB = """#!/bin/bash
if [ -n "${FAKE_MV_FAILS:-}" ]; then
    exit 1
fi
exec /bin/mv "$@"
"""

# The shell options and ERR trap of the sbatch launch script, the ModelExpress prelude, and a
# stand-in for the test step.
_LAUNCH = """set -xEeuo pipefail
trap 'rc=$?; echo "Error on line $LINENO: $BASH_COMMAND (exit $rc)"; exit $rc' ERR
source "$SERVICES_SCRIPT"
mx_services_start
echo "TEST_STEP $MODEL_EXPRESS_URL $MX_METADATA_PORT $MX_WORKER_GRPC_PORT $TRTLLM_MX_E2E_REQUIRED"
"""

# A caller without the launch script's errexit and ERR trap, which relies on the exit status of
# `mx_services_start` alone.
_PLAIN_CALLER = """source "$SERVICES_SCRIPT"
mx_services_start && echo "TEST_STEP $MODEL_EXPRESS_URL"
"""


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def _started_services(tmp_path: Path) -> list[tuple[str, int, int]]:
    """Return the `(service, port, pid)` of every service step that the stub `srun` started."""
    log = tmp_path / "services.log"
    if not log.exists():
        return []
    return [
        (name, int(port), int(pid))
        for name, port, pid in (line.split() for line in log.read_text().splitlines())
    ]


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# Runs a launch script, as the `launch` fixture describes.
_Launch = Callable[..., subprocess.CompletedProcess]


@pytest.fixture
def launch(tmp_path: Path) -> Iterator[_Launch]:
    """Run a launch script with the stubs first on PATH; extra keyword arguments set its environment."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "srun", _SRUN_STUB)
    _write_executable(bin_dir / "enroot", _ENROOT_STUB)
    _write_executable(bin_dir / "mv", _MV_STUB)
    _write_executable(bin_dir / "scontrol", _SCONTROL_STUB)
    _write_executable(bin_dir / "ip", _IP_STUB)

    def run(script: str = _LAUNCH, **environment: str) -> subprocess.CompletedProcess:
        env = {
            **{key: value for key, value in os.environ.items() if key != "BASH_ENV"},
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "SERVICES_SCRIPT": str(SERVICES),
            "jobWorkspace": str(tmp_path / "workspace"),
            # Spreads concurrent runs over the port blocks.
            "SLURM_JOB_ID": str(random.randrange(1_000_000)),
            "MX_REDIS_IMAGE": "registry#redis:7-alpine",
            "MX_SERVER_IMAGE": "registry#modelexpress-server:0.5.1",
            "MX_SERVICES_ENROOT": "0",
            "MX_PORT_LOCK_DIR": str(tmp_path / "port-lock"),
            # The stub services start in well under a second, so the readiness checks need not
            # wait as long as for real containers.
            "MX_READY_POLL_SECONDS": "0.2",
            "MX_READY_SETTLE_SECONDS": "0.5",
            "FAKE_SERVICE_LOG": str(tmp_path / "services.log"),
            "FAKE_SRUN_ARGV_LOG": str(tmp_path / "srun-argv.log"),
            "FAKE_PEER_NETRC_LOG": str(tmp_path / "peer-netrc.json"),
            **environment,
        }
        return subprocess.run(
            ["bash", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )

    yield run
    for _, _, pid in _started_services(tmp_path):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_services_listen_on_the_job_port_block_until_the_job_exits(
    launch: _Launch, tmp_path: Path
) -> None:
    result = launch()

    assert result.returncode == 0, result.stdout + result.stderr
    (test_step,) = [line for line in result.stdout.splitlines() if line.startswith("TEST_STEP ")]
    _, url, metadata_port, worker_grpc_port, required = test_step.split()
    services = {name: port for name, port, _ in _started_services(tmp_path)}
    redis_port = services["redis"]
    # A 16-port block that ends below the 4096-port window that other CI tests probe below the
    # default ephemeral range.
    assert (redis_port - 10000) % 16 == 0
    assert redis_port + 15 < 28672
    assert services["server"] == redis_port + 1
    assert url == f"http://127.0.0.1:{redis_port + 1}"
    assert int(metadata_port) == redis_port + 2
    assert int(worker_grpc_port) == redis_port + 10
    assert required == "1"
    ports = (tmp_path / "workspace" / "model_express_services" / "ports.env").read_text()
    assert f"MX_WORKER_GRPC_PORT={worker_grpc_port}" in ports.splitlines()
    for name, _, pid in _started_services(tmp_path):
        assert not _is_running(pid), f"the {name} service outlived the job"


def test_a_service_that_ignores_sigterm_is_killed_when_the_job_exits(
    launch: _Launch, tmp_path: Path
) -> None:
    result = launch(FAKE_SIGTERM_IGNORING_SERVICE="server", MX_STOP_TIMEOUT="1")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "TEST_STEP" in result.stdout
    assert "still runs after SIGTERM; killing it" in result.stdout
    for name, _, pid in _started_services(tmp_path):
        assert not _is_running(pid), f"the {name} service outlived the job"


@pytest.mark.parametrize("failing_service", ["redis", "server"])
def test_a_service_that_exits_at_startup_fails_the_job_before_the_test_step(
    launch: _Launch, tmp_path: Path, failing_service: str
) -> None:
    result = launch(FAKE_FAILING_SERVICE=failing_service)

    assert result.returncode != 0
    assert "TEST_STEP" not in result.stdout
    assert "exited before listening" in result.stdout + result.stderr
    for name, _, pid in _started_services(tmp_path):
        assert not _is_running(pid), f"the {name} service outlived the job"


@pytest.mark.parametrize("script", [_LAUNCH, _PLAIN_CALLER], ids=["launch-script", "plain-caller"])
def test_failed_image_imports_fail_the_job_and_remove_the_credentials(
    launch: _Launch, tmp_path: Path, script: str
) -> None:
    credentials = tmp_path / "mx-enroot-config"
    credentials.mkdir()
    (credentials / ".credentials").write_text("machine registry login user password secret\n")
    enroot_data = tmp_path / "enroot-data"
    enroot_data.mkdir()

    result = launch(
        script,
        MX_SERVICES_ENROOT="1",
        MX_CONTAINER_DIR=str(tmp_path / "containers"),
        MX_ENROOT_CONFIG_PATH=str(credentials),
        MX_IMPORT_RETRY_DELAY="0",
        FAKE_ENROOT_DATA=str(enroot_data),
        FAKE_ENROOT_LOG=str(tmp_path / "enroot.log"),
    )

    assert result.returncode != 0
    assert "TEST_STEP" not in result.stdout
    assert (tmp_path / "enroot.log").read_text().splitlines() == ["import"] * 3
    assert not credentials.exists()
    assert not list(enroot_data.glob(".enroot-import.*"))
    assert not _started_services(tmp_path)


@pytest.mark.parametrize("script", [_LAUNCH, _PLAIN_CALLER], ids=["launch-script", "plain-caller"])
def test_an_imported_image_that_cannot_be_cached_fails_the_job(
    launch: _Launch, tmp_path: Path, script: str
) -> None:
    credentials = tmp_path / "mx-enroot-config"
    credentials.mkdir()
    enroot_data = tmp_path / "enroot-data"
    enroot_data.mkdir()
    containers = tmp_path / "containers"

    result = launch(
        script,
        MX_SERVICES_ENROOT="1",
        MX_CONTAINER_DIR=str(containers),
        MX_ENROOT_CONFIG_PATH=str(credentials),
        FAKE_ENROOT_DATA=str(enroot_data),
        FAKE_ENROOT_LOG=str(tmp_path / "enroot.log"),
        FAKE_ENROOT_IMPORT_SUCCEEDS="1",
        FAKE_MV_FAILS="1",
    )

    assert result.returncode != 0
    assert "TEST_STEP" not in result.stdout
    assert "could not move the imported image" in result.stdout + result.stderr
    assert (tmp_path / "enroot.log").read_text().splitlines() == ["import"]
    assert not credentials.exists()
    # Neither the image nor its temporary file is left in the cache; only the import lock is.
    assert [path.suffix for path in containers.iterdir()] == [".lock"]
    assert not _started_services(tmp_path)


# A two-node launch script: the services, then the peer step, then a stand-in for the test step.
# The stand-in reports whether the peer step's copy of the netrc is left.
_TWO_NODE_LAUNCH = """set -xEeuo pipefail
trap 'rc=$?; echo "Error on line $LINENO: $BASH_COMMAND (exit $rc)"; exit $rc' ERR
source "$SERVICES_SCRIPT"
mx_services_start
mx_peer_start --container-name=test-container "$PEER_SCRIPT"
if [ -n "$ARTIFACTORY_NETRC" ] && [ -e "$ARTIFACTORY_NETRC.peer" ]; then copy=left; else copy=gone; fi
echo "TEST_STEP $MODEL_EXPRESS_URL netrc-copy=$copy"
"""


def _srun_calls(tmp_path: Path) -> list[list[str]]:
    """Return the arguments of every `srun` call of the launch script."""
    log = tmp_path / "srun-argv.log"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _two_node_environment(tmp_path: Path, **environment: str) -> dict[str, str]:
    return {
        "SLURM_JOB_NUM_NODES": "2",
        "SLURM_JOB_NODELIST": "node[a-b]",
        "SLURMD_NODENAME": "nodea",
        "FAKE_NODES": "nodea nodeb",
        "MX_SERVER_BIND": "0.0.0.0",
        "MX_E2E_PEER_DIR": str(tmp_path / "workspace" / "mx_peer_spool"),
        "PEER_SCRIPT": str(tmp_path / "slurm_model_express_peer.sh"),
        "ARTIFACTORY_NETRC": "",
        **environment,
    }


def test_single_node_services_listen_on_loopback_on_any_node(
    launch: _Launch, tmp_path: Path
) -> None:
    result = launch()

    assert result.returncode == 0, result.stdout + result.stderr
    calls = _srun_calls(tmp_path)
    assert len(calls) == 2
    assert not [arg for call in calls for arg in call if arg.startswith("--nodelist")]
    (server_call,) = [call for call in calls if "redis-server" not in call]
    assert server_call[-2] == "127.0.0.1"


def test_two_node_services_run_on_the_batch_host_and_listen_on_its_address(
    launch: _Launch, tmp_path: Path
) -> None:
    result = launch(_TWO_NODE_LAUNCH, **_two_node_environment(tmp_path))

    assert result.returncode == 0, result.stdout + result.stderr
    (test_step,) = [line for line in result.stdout.splitlines() if line.startswith("TEST_STEP ")]
    services = {name: port for name, port, _ in _started_services(tmp_path)}
    # The other node reaches the server at the batch host's address.
    assert test_step.split()[1] == f"http://10.1.2.3:{services['server']}"
    service_calls = [
        call
        for call in _srun_calls(tmp_path)
        if call[-1] != str(tmp_path / "slurm_model_express_peer.sh")
    ]
    assert len(service_calls) == 2
    for call in service_calls:
        assert "--overlap" in call and "--nodelist=nodea" in call
    (server_call,) = [call for call in service_calls if "redis-server" not in call]
    assert server_call[-2] == "0.0.0.0"


def test_peer_step_runs_on_the_other_node_and_stops_with_the_job(
    launch: _Launch, tmp_path: Path
) -> None:
    spool = tmp_path / "workspace" / "mx_peer_spool"

    result = launch(_TWO_NODE_LAUNCH, **_two_node_environment(tmp_path))

    assert result.returncode == 0, result.stdout + result.stderr
    (peer_call,) = [call for call in _srun_calls(tmp_path) if call[-1].endswith("peer.sh")]
    assert peer_call[:3] == ["--nodes=1", "--ntasks=1", "--nodelist=nodeb"]
    assert "--overlap" not in peer_call
    assert "--container-name=test-container" in peer_call
    assert (spool / "shutdown").is_file()
    assert (spool / "peer_step.exit").read_text().strip() == "0"
    for name, _, pid in _started_services(tmp_path):
        assert not _is_running(pid), f"the {name} step outlived the job"


def test_service_steps_get_no_job_credentials_and_the_peer_step_keeps_bash_env(
    launch: _Launch, tmp_path: Path
) -> None:
    """The server has no authentication and listens on every interface of the batch host."""
    hook = tmp_path / "bash_env.sh"
    hook.write_text("", encoding="utf-8")
    credentials = {
        name: "fake-credential"
        for name in (
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "GITHUB_CLONE_TOKEN",
            "S3_SECRET_KEY",
            "NGC_API_KEY",
            "NGC_CLI_API_KEY",
        )
    }
    environment_log = tmp_path / "srun-env.log"

    result = launch(
        _TWO_NODE_LAUNCH,
        **_two_node_environment(
            tmp_path,
            BASH_ENV=str(hook),
            HF_HUB_OFFLINE="0",
            FAKE_SRUN_ENV_LOG=str(environment_log),
            **credentials,
        ),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    steps = {
        record["step"]: record
        for record in map(json.loads, environment_log.read_text(encoding="utf-8").splitlines())
    }
    assert steps["redis"] == {
        "step": "redis",
        "BASH_ENV": None,
        "credentials": [],
        "HF_HUB_OFFLINE": "0",
    }
    assert steps["server"] == {
        "step": "server",
        "BASH_ENV": None,
        "credentials": [],
        "HF_HUB_OFFLINE": "1",
    }
    # The peer step runs in the test container, as the test step does.
    assert steps["peer"]["BASH_ENV"] == str(hook)
    assert steps["peer"]["credentials"] == sorted(credentials)


@pytest.mark.parametrize(
    "addresses, server_host",
    [
        pytest.param("fd00::5 2001:db8::7 10.9.8.7 10.9.8.8 ", "10.9.8.7", id="ipv6-first"),
        pytest.param("fd00::5 ", None, id="no-ipv4"),
    ],
)
def test_without_a_route_source_the_server_url_names_the_first_ipv4_address(
    launch: _Launch, tmp_path: Path, addresses: str, server_host: str | None
) -> None:
    _write_executable(
        tmp_path / "bin" / "ip", '#!/bin/bash\necho "192.0.2.1 via 10.1.0.1 dev eth0 uid 1000"\n'
    )
    _write_executable(tmp_path / "bin" / "hostname", f'#!/bin/bash\necho "{addresses}"\n')

    result = launch(MX_SERVER_BIND="0.0.0.0")

    if server_host is None:
        assert result.returncode != 0
        assert "no routable IPv4 address" in result.stdout + result.stderr
        assert not _started_services(tmp_path)
        return
    assert result.returncode == 0, result.stdout + result.stderr
    (test_step,) = [line for line in result.stdout.splitlines() if line.startswith("TEST_STEP ")]
    services = {name: port for name, port, _ in _started_services(tmp_path)}
    assert test_step.split()[1] == f"http://{server_host}:{services['server']}"


def test_a_server_bind_other_than_loopback_or_every_interface_fails_the_job(
    launch: _Launch, tmp_path: Path
) -> None:
    result = launch(MX_SERVER_BIND="10.1.2.3")

    assert result.returncode != 0
    assert "MX_SERVER_BIND must be 127.0.0.1 or 0.0.0.0" in result.stdout + result.stderr
    assert not _started_services(tmp_path)


def test_a_failed_peer_step_puts_the_end_of_its_log_in_the_job_log(
    launch: _Launch, tmp_path: Path
) -> None:
    result = launch(
        _TWO_NODE_LAUNCH,
        **_two_node_environment(tmp_path, FAKE_PEER_EXITS="1", FAKE_PEER_EXIT_CODE="3"),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "peer step on nodeb ended with status 3" in result.stdout
    assert "fake peer step: exiting with 3" in result.stdout


def test_peer_step_that_ignores_the_shutdown_file_is_stopped(
    launch: _Launch, tmp_path: Path
) -> None:
    spool = tmp_path / "workspace" / "mx_peer_spool"

    result = launch(
        _TWO_NODE_LAUNCH,
        **_two_node_environment(
            tmp_path,
            FAKE_PEER_IGNORES_SHUTDOWN="1",
            MX_PEER_STOP_TIMEOUT="1",
            MX_STOP_TIMEOUT="1",
        ),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "still runs after the shutdown file; stopping it" in result.stdout
    assert (spool / "peer_step.exit").read_text().strip() != "0"
    for name, _, pid in _started_services(tmp_path):
        assert not _is_running(pid), f"the {name} step outlived the job"


def test_peer_start_clears_the_spool_of_an_earlier_run(launch: _Launch, tmp_path: Path) -> None:
    """A requeued job runs the launch script again in the same workspace."""
    spool = tmp_path / "workspace" / "mx_peer_spool"
    (spool / "requests").mkdir(parents=True)
    (spool / "requests" / "donor-0123abcd.json").write_text("{}\n", encoding="utf-8")
    for name in ("agent.json", "agent.heartbeat", "agent.exit", "peer_step.exit", "shutdown"):
        (spool / name).write_text("stale\n", encoding="utf-8")

    result = launch(_TWO_NODE_LAUNCH, **_two_node_environment(tmp_path))

    assert result.returncode == 0, result.stdout + result.stderr
    assert not (spool / "requests" / "donor-0123abcd.json").exists()
    assert not (spool / "agent.json").exists()
    assert (spool / "peer_step.exit").read_text().strip() == "0"


def test_peer_start_without_another_node_fails_the_job(launch: _Launch, tmp_path: Path) -> None:
    result = launch(_TWO_NODE_LAUNCH, **_two_node_environment(tmp_path, FAKE_NODES="nodea"))

    assert result.returncode != 0
    assert "TEST_STEP" not in result.stdout
    assert "no node besides nodea" in result.stdout + result.stderr
    for name, _, pid in _started_services(tmp_path):
        assert not _is_running(pid), f"the {name} step outlived the job"


def _job_netrc(tmp_path: Path) -> Path:
    netrc = tmp_path / "workspace" / "artifactory.netrc"
    netrc.parent.mkdir(parents=True, exist_ok=True)
    netrc.write_text("machine artifactory login user password secret\n", encoding="utf-8")
    netrc.chmod(0o600)
    return netrc


def test_test_step_starts_after_the_peer_step_deletes_its_netrc_copy(
    launch: _Launch, tmp_path: Path
) -> None:
    """Each step downloads with its own netrc, and no copy is left when the test step starts."""
    netrc = _job_netrc(tmp_path)

    result = launch(
        _TWO_NODE_LAUNCH,
        **_two_node_environment(
            tmp_path, ARTIFACTORY_NETRC=str(netrc), FAKE_PEER_DOWNLOAD_SECONDS="1"
        ),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    peer_netrc = json.loads((tmp_path / "peer-netrc.json").read_text())
    assert peer_netrc["path"] == f"{netrc}.peer"
    assert peer_netrc["content"] == netrc.read_text(encoding="utf-8")
    assert peer_netrc["mode"] == 0o600
    # The peer step waits for the test step to delete this one before it starts the agent.
    assert peer_netrc["job_netrc"] == str(netrc)
    assert "netrc-copy=gone" in result.stdout
    # The test step's download deletes the job's netrc itself.
    assert netrc.is_file()


@pytest.mark.parametrize(
    "peer_environment",
    [
        pytest.param({"MX_PEER_DOWNLOAD_TIMEOUT": "1"}, id="download-timeout"),
        pytest.param({"FAKE_PEER_EXITS": "1"}, id="peer-step-ended"),
    ],
)
def test_a_netrc_copy_that_the_peer_step_keeps_is_deleted_before_the_test_step(
    launch: _Launch, tmp_path: Path, peer_environment: dict[str, str]
) -> None:
    netrc = _job_netrc(tmp_path)

    result = launch(
        _TWO_NODE_LAUNCH,
        **_two_node_environment(
            tmp_path,
            ARTIFACTORY_NETRC=str(netrc),
            FAKE_PEER_KEEPS_NETRC="1",
            **peer_environment,
        ),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "kept its netrc copy; deleting it before the test step" in result.stdout
    assert "netrc-copy=gone" in result.stdout


# The peer step's install in short. A stand-in for the netrc deletion of slurm_install.sh gets the
# hold, and the download calls it. Then the install starts.
_PEER_INSTALL = """remove_artifactory_netrc() { rm -f "$ARTIFACTORY_NETRC"; }
source "$SERVICES_SCRIPT"
declare -F mx_peer_hold_install_for_job_netrc > /dev/null || exit 9
mx_peer_hold_install_for_job_netrc
remove_artifactory_netrc
if [ -e "$MX_JOB_NETRC" ]; then echo "INSTALL job-netrc=left"; else echo "INSTALL job-netrc=gone"; fi
"""


def _peer_install_environment(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, str]]:
    job_netrc = _job_netrc(tmp_path)
    copy = Path(f"{job_netrc}.peer")
    copy.write_text(job_netrc.read_text(encoding="utf-8"), encoding="utf-8")
    spool = tmp_path / "workspace" / "mx_peer_spool"
    spool.mkdir(parents=True)
    environment = {
        "ARTIFACTORY_NETRC": str(copy),
        "MX_JOB_NETRC": str(job_netrc),
        "MX_E2E_PEER_DIR": str(spool),
    }
    return job_netrc, copy, spool, environment


# The test step's download ends while the peer step waits for it. The first pause of the wait
# reports whether the peer step's copy is already gone, and deletes the job's netrc.
_TEST_STEP_DOWNLOAD_DURING_THE_WAIT = """sleep() {
    if [ -e "$ARTIFACTORY_NETRC" ]; then echo "WAIT copy=left"; else echo "WAIT copy=gone"; fi
    rm -f "$MX_JOB_NETRC"
}
"""


def test_peer_step_installs_only_after_the_test_step_deletes_the_job_netrc(
    launch: _Launch, tmp_path: Path
) -> None:
    """The peer step deletes its copy at once, and then waits for the test step's download."""
    _job_netrc_path, _copy, _spool, environment = _peer_install_environment(tmp_path)

    result = launch(_TEST_STEP_DOWNLOAD_DURING_THE_WAIT + _PEER_INSTALL, **environment)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == ["WAIT copy=gone", "INSTALL job-netrc=gone"]


def test_peer_step_stops_before_the_install_when_the_job_ends_first(
    launch: _Launch, tmp_path: Path
) -> None:
    job_netrc, copy, spool, environment = _peer_install_environment(tmp_path)
    (spool / "shutdown").write_text("shutdown\n", encoding="utf-8")

    result = launch(_PEER_INSTALL, **environment)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "the peer step stops" in result.stdout
    assert "INSTALL" not in result.stdout
    assert not copy.exists()
    assert job_netrc.exists()
