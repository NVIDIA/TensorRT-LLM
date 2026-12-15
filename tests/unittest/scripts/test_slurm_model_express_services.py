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
listens on the port that Redis or the ModelExpress server would.
"""

import os
import random
import signal
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SERVICES = REPO_ROOT / "jenkins" / "scripts" / "slurm_model_express_services.sh"

# `srun [--options] <service command>`: logs `<service> <port> <pid>`, then listens on the
# service's port until it is killed, or exits at once when FAKE_FAILING_SERVICE names it. The
# service that FAKE_SIGTERM_IGNORING_SERVICE names ignores SIGTERM.
_SRUN_STUB = """#!/usr/bin/env python3
import os
import signal
import socket
import sys

args = sys.argv[1:]
while args and args[0].startswith("--"):
    args.pop(0)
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


@pytest.fixture
def launch(tmp_path: Path):
    """Run a launch script with the stubs first on PATH; extra keyword arguments set its environment."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "srun", _SRUN_STUB)
    _write_executable(bin_dir / "enroot", _ENROOT_STUB)
    _write_executable(bin_dir / "mv", _MV_STUB)

    def run(script: str = _LAUNCH, **environment: str) -> subprocess.CompletedProcess:
        env = {
            **os.environ,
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
            **environment,
        }
        env.pop("BASH_ENV", None)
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


def test_services_listen_on_the_job_port_block_until_the_job_exits(launch, tmp_path: Path) -> None:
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
    launch, tmp_path: Path
) -> None:
    result = launch(FAKE_SIGTERM_IGNORING_SERVICE="server", MX_STOP_TIMEOUT="1")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "TEST_STEP" in result.stdout
    assert "still runs after SIGTERM; killing it" in result.stdout
    for name, _, pid in _started_services(tmp_path):
        assert not _is_running(pid), f"the {name} service outlived the job"


@pytest.mark.parametrize("failing_service", ["redis", "server"])
def test_a_service_that_exits_at_startup_fails_the_job_before_the_test_step(
    launch, tmp_path: Path, failing_service: str
) -> None:
    result = launch(FAKE_FAILING_SERVICE=failing_service)

    assert result.returncode != 0
    assert "TEST_STEP" not in result.stdout
    assert "exited before listening" in result.stdout + result.stderr
    for name, _, pid in _started_services(tmp_path):
        assert not _is_running(pid), f"the {name} service outlived the job"


@pytest.mark.parametrize("script", [_LAUNCH, _PLAIN_CALLER], ids=["launch-script", "plain-caller"])
def test_failed_image_imports_fail_the_job_and_remove_the_credentials(
    launch, tmp_path: Path, script: str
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
    launch, tmp_path: Path, script: str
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
