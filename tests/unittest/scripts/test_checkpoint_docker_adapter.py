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
"""Exercise the real local host transaction without Docker, a GPU or privilege."""

import copy
import errno
import importlib
import json
import re
import runpy
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from os import stat_result
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

HERE = Path(__file__).resolve().parents[3] / "examples" / "serve" / "checkpoint"
sys.path.insert(0, str(HERE))
try:
    deployment = importlib.import_module("deployment")
    coordinator = importlib.import_module("coordinator")
    adapter = importlib.import_module("docker_adapter")
    control_probe = importlib.import_module("docker_control_probe")
    verify_listener = control_probe.verify_listener
finally:
    sys.path.remove(str(HERE))

pytestmark = pytest.mark.cpu_only
RUN_DOCKER = adapter._run
TEMPLATE, ATTEMPT = "a" * 32, "b" * 32
SOURCE, TARGET, HELPER = "1" * 64, "2" * 64, "3" * 64
IMAGE, DRIVER = "sha256:" + "4" * 64, "sha256:" + "5" * 64
GPU = "GPU-12345678-1234-4321-abcd-0123456789ab"
IDENTITY = {
    "source_session_id": "engine-source",
    "template_id": TEMPLATE,
    "profile_digest": "6" * 64,
    "cohort_digest": "7" * 64,
}
KEY = "test-key"
AUTH = runpy.run_path(str(HERE.parents[2] / "tensorrt_llm/serve/runtime_control_auth.py"))
LIBRARIES = {
    "libcuinterpose.so": {"sha256": "e" * 64},
    "libcuinterpose_core.so": {"sha256": "f" * 64},
}


def status_headers() -> dict[str, str]:
    return AUTH["build_runtime_control_auth_headers"](KEY, "GET", "/checkpoint/status", b"")


def test_terminal_broker_outcomes_match_host_driver() -> None:
    source = (deployment.DRIVER / "main.go").read_text()
    outcomes = dict(
        re.findall(r'^\s*broker(NotStarted|Unknown|Committed)\s*= "([^"]+)"$', source, re.M)
    )
    assert outcomes["Unknown"] not in adapter._CONFIRMED_BROKER_OUTCOMES
    assert set(adapter._CONFIRMED_BROKER_OUTCOMES) == {
        outcomes["NotStarted"],
        outcomes["Committed"],
    }


def status(serving: bool) -> dict:
    session = ATTEMPT if serving else IDENTITY["source_session_id"]
    binding = {k: v for k, v in IDENTITY.items() if k != "source_session_id"}
    profile = {k: binding[k] for k in ("profile_digest", "cohort_digest")}
    rank = {
        "rank": 0,
        "session_id": session,
        "state_digest": "d" * 64,
        **profile,
        "checks": ["activation_committed"]
        if serving
        else ["admission_closed", "scheduler_drained", "no_external_exposure"],
    }
    return {
        "stage": "serving" if serving else "capture_safe",
        "state_version": 7,
        "operation": {
            **binding,
            "session_id": session,
            "state_version": 7,
            "operation_id": "f" * 32,
            "rank_results": [rank],
            "status": "completed",
            "cleanup_status": "not_requested",
            "readiness_id": "e" * 64 if serving else None,
            "native_prepare_not_dispatched": False,
            "error": None,
        },
        "readiness": {
            **{
                k: serving
                for k in [
                    "admission_open",
                    "memory_ready",
                    "serving_ready",
                    "runtime_ready",
                    "validation_passed",
                ]
            },
            "capture_safe": not serving,
        },
        "remaining_seconds": None if serving else 100,
        "source_session_id": IDENTITY["source_session_id"],
        "restore_session_id": ATTEMPT if serving else None,
        "profile": {
            **profile,
            "ranks": [0],
            "drain_policies": ["natural"],
            "capture_policies": ["resident"],
        },
    }


class ExternalHost:
    """Only the external Docker command, health RPC and kernel boot ID are substituted."""

    def __init__(self, root: Path, patch: pytest.MonkeyPatch) -> None:
        self.cfg = deployment.Deployment(
            root,
            GPU,
            DRIVER,
            Path("/var/lib/docker"),
            "0" * 32,
            {"interpose/" + k: v["sha256"] for k, v in LIBRARIES.items()},
        )
        for d in ["warp-state", "controls", "controls/" + TEMPLATE, "checkpoints", "interpose"]:
            (root / d).mkdir(mode=0o700)
        boot = root / "boot_id"
        boot.write_text("host-boot")
        patch.setattr(adapter, "BOOT_ID", boot)
        patch.setattr(adapter, "geteuid", lambda: 0)
        patch.setattr(adapter, "_run", self.run)
        patch.setattr(adapter, "_docker_exchange", self.exchange)
        patch.setattr(deployment, "check_health", self.health)
        self.calls = []
        self.objects = {SOURCE: self.obj(SOURCE, True)}
        self.live = {SOURCE: status(False), TARGET: status(True)}
        self.replay = AUTH["RuntimeControlReplayCache"]()
        self.helper_updates = {}
        self.terminate = True
        self.top = b"PID\n120"
        self.uncertain = False
        self.ready = True
        self.healthy = True
        self.artifact = root / "checkpoints" / "artifacts" / TEMPLATE / "containers" / "main"

    def obj(self, cid: str, source: bool) -> dict:
        owner = TEMPLATE if source else ATTEMPT
        return {
            "id": cid,
            "image": IMAGE,
            "labels": {adapter.LABEL: owner},
            "networks": {"none": {}},
            "healthcheck": None,
            "user": "",
            "state": {
                "Running": True,
                "OOMKilled": False,
                "Error": "",
                "ExitCode": 137,
                "Paused": False,
                "Restarting": False,
                "StartedAt": "start",
                "Status": "running",
                "Pid": 110 if source else 120,
            },
            "host": {
                "Mounts": [
                    {
                        "Type": "bind",
                        "Source": str(self.cfg.root / "controls" / owner),
                        "Target": "/snapshot-control",
                    }
                ],
                "NetworkMode": "none",
                "PidMode": "",
                "IpcMode": "private",
                "Privileged": False,
                "RestartPolicy": {"Name": "no"},
                "AutoRemove": False,
                "PortBindings": {},
                "PublishAllPorts": False,
                "CapAdd": [],
                "Devices": [],
                "VolumesFrom": [],
                "SecurityOpt": None,
                "NanoCpus": 16_000_000_000,
                "CpuQuota": 0,
                "CpuPeriod": 0,
                "ShmSize": 1 << 30,
                "Memory": 128 << 30,
                "MemorySwap": 128 << 30,
                "DeviceRequests": [{"DeviceIDs": [GPU], "Count": 0, "Capabilities": [["gpu"]]}],
            },
            "mounts": [
                {
                    "Type": "bind",
                    "Source": str(self.cfg.root / src),
                    "Destination": dst,
                    "RW": rw,
                    "Propagation": "rprivate",
                }
                for src, dst, rw in [
                    ("controls/" + owner, "/snapshot-control", True),
                    ("interpose", "/tmp/snapshot-cuda", False),
                ]
            ],
            "path": adapter.LAUNCHER if source else "/bin/sleep",
            "args": ["--library", "/tmp/snapshot-cuda/libcuinterpose.so", "--", "trtllm-serve"]
            if source
            else ["infinity"],
        }

    def health(self, cfg: deployment.Deployment, *, deadline: float) -> dict:
        assert cfg == self.cfg and deadline > time.monotonic()
        if not self.healthy:
            raise ValueError("broker unavailable")
        return {"healthy": True}

    def exchange(
        self,
        container: str,
        port: int,
        path: str,
        deadline: float,
        request: Callable[[], tuple[dict, bytes]],
    ) -> bytes:
        assert port == 8000 and deadline > time.monotonic()
        headers, body = request()
        assert body == b""
        if path == "/ready":
            assert not headers
            if not self.ready:
                raise ValueError("not ready")
            return b""
        assert path == "/checkpoint/status"
        AUTH["validate_runtime_control_request"](KEY, "GET", path, body, headers, self.replay)
        return json.dumps(self.live[container]).encode()

    def run(self, argv: list[str], deadline: float, data: bytes = b"") -> bytes:
        assert tuple(argv[:2]) == deployment.DOCKER and deadline > time.monotonic()
        cmd = argv[2:]
        self.calls.append(cmd)
        if cmd[:2] == ["container", "ls"]:
            assert cmd[2:4] == ["--all", "--no-trunc"] and cmd[-2:] == ["--format", "{{.ID}}"]
            objects = list(self.objects.values())
            for i in range(4, len(cmd) - 2, 2):
                assert cmd[i] == "--filter"
                field, value = cmd[i + 1].split("=", 1)
                if field == "id":
                    objects = [o for o in objects if o["id"] == value]
                elif field == "label":
                    label, expected = value.split("=", 1)
                    objects = [o for o in objects if o["labels"].get(label) == expected]
                else:
                    assert field == "name" and value == f"^/warp-target-{ATTEMPT}$"
                    objects = [o for o in objects if o.get("name") == f"/warp-target-{ATTEMPT}"]
            return "\n".join(o["id"] for o in objects).encode()
        if cmd[:2] == ["container", "inspect"]:
            assert cmd[-2] == adapter._INSPECT
            return json.dumps(self.objects[cmd[-1]]).encode()
        if cmd[0] == "exec":
            assert adapter._CONTROL in cmd
            assert cmd[1:3] == ["--env", "TRTLLM_RUNTIME_CONTROL_API_KEY="]
            owner = self.objects[cmd[3]]["labels"][adapter.LABEL]
            st = (self.cfg.root / "controls" / owner).stat()
            return json.dumps([st.st_dev, st.st_ino, "/snapshot-control", GPU]).encode()
        if cmd[0] == "create" and cmd[-1] == DRIVER:
            assert "--privileged" in cmd
            owner = next(x.split("=")[1] for x in cmd if x.startswith(adapter.LABEL + "="))
            token = next(x.split("=")[1] for x in cmd if x.startswith(adapter._HELPER_TOKEN + "="))
            self.objects[HELPER] = {
                "id": HELPER,
                "image": DRIVER,
                "labels": {
                    adapter.LABEL: owner,
                    deployment._LABEL: self.cfg.deployment_id,
                    adapter._HELPER_TOKEN: token,
                },
                "state": {"Status": "created", "Running": False, "Pid": 0},
            }
            return HELPER.encode()
        if cmd[0] == "create":
            assert cmd[-3:] == ["/bin/sleep", IMAGE, "infinity"] and "--privileged" not in cmd
            assert "--network=none" in cmd and f"{adapter.LABEL}={ATTEMPT}" in cmd
            assert {"--shm-size=1g", "--cpus=16", "--memory=128g", "--memory-swap=128g"} <= set(
                cmd[: cmd.index(IMAGE)]
            )
            self.objects[TARGET] = self.obj(TARGET, False)
            self.objects[TARGET]["name"] = f"/warp-target-{ATTEMPT}"
            self.objects[TARGET]["state"].update(Status="created", Running=False, Pid=0)
            return TARGET.encode()
        if cmd == ["start", TARGET]:
            self.objects[TARGET]["state"].update(Status="running", Running=True, Pid=120)
            return TARGET.encode()
        if cmd == ["top", TARGET, "-eo", "pid"]:
            return self.top
        if cmd == ["start", "--attach", "--interactive", HELPER]:
            req = json.loads(data)
            assert set(req) == {
                "operation",
                "attempt",
                "artifact",
                "container",
                "image",
                "interpose",
                "containerd_socket",
                "timeout_seconds",
                "deadline_monotonic",
            }
            assert (
                req["containerd_socket"] == deployment.CONTAINERD_SOCKET and req["image"] == IMAGE
            )
            assert req["timeout_seconds"] > 0 and req["interpose"] is True
            cid = req["container"]
            op = req["operation"]
            assert req["deadline_monotonic"] == deadline - (0 if op == "inspect" else 2)
            self.objects[HELPER]["state"] = {
                "Status": "exited",
                "Running": False,
                "Pid": 0,
                "ExitCode": 0,
                "OOMKilled": False,
            }
            if self.uncertain:
                self.objects[HELPER]["state"].update(Status="running", Running=True)
                raise TimeoutError("lost helper reply")
            result = {
                "snapshot_revision": deployment.SNAPSHOT_REVISION,
                "status": "PASS",
                "operation": op,
                "attempt": req["attempt"],
                "artifact": TEMPLATE,
                "container": cid,
                "host_pid": self.objects[cid]["state"]["Pid"],
            }
            if op == "capture":
                assert (self.cfg.root / "controls" / TEMPLATE / "ready-for-snapshot").is_file()
                if self.terminate:
                    self.objects[SOURCE]["state"].update(Status="exited", Running=False, Pid=0)
                self.artifact.mkdir(parents=True)
                (self.artifact / "inventory.img").write_bytes(b"captured bytes")
                (self.artifact / "manifest.yaml").write_text(
                    yaml.safe_dump(
                        {
                            "artifact": {"contentUID": TEMPLATE, "containerName": "main"},
                            "k8s": {"containerId": SOURCE, "imageId": IMAGE},
                            "cuinterpose": {"pids": [2], "libraries": LIBRARIES},
                            "cudaRestore": {"sourceGpuUuids": [GPU], "pids": [2]},
                        }
                    )
                )
                result.update(
                    source_terminated=True,
                    legacy_artifact_path=f"/checkpoints/artifacts/{TEMPLATE}/containers/main",
                )
            if op == "restore":
                result.update(restored_pid=22, memory_ready=True)
            return json.dumps({**result, **self.helper_updates}).encode()
        if cmd == ["rm", HELPER]:
            assert not self.objects[HELPER]["state"]["Running"]
            del self.objects[HELPER]
            return HELPER.encode()
        if cmd == ["rm", TARGET]:
            assert not self.objects[TARGET]["state"]["Running"]
            del self.objects[TARGET]
            return TARGET.encode()
        if cmd[0] == "kill":
            self.objects[cmd[1]]["state"].update(Status="exited", Running=False, Pid=0)
            return b""
        raise AssertionError(cmd)

    def call(
        self,
        action: str,
        attempt: str | None = None,
        *,
        template: str = TEMPLATE,
        budget: float = 200,
        **fields: object,
    ) -> dict:
        attempt = attempt or (
            template if action in ("bind_source", "retire_preflight", "capture") else ATTEMPT
        )
        return adapter.dispatch(
            self.cfg,
            {
                "version": 1,
                "action": action,
                "attempt": attempt,
                "template": template,
                "deadline_monotonic": time.monotonic() + budget,
                "input": fields,
            },
        )["result"]

    def capture(self) -> dict:
        assert self.call("bind_source", source=SOURCE) == {
            "source": SOURCE,
            "control_container": SOURCE,
            "control_port": 8000,
        }
        return self.call(
            "capture", source=SOURCE, identity=IDENTITY, status_headers=status_headers()
        )

    def restore(self, receipt: dict) -> dict:
        return self.call(
            "restore", source=SOURCE, identity=IDENTITY, artifact_digest=receipt["artifact_digest"]
        )


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ExternalHost:
    return ExternalHost(tmp_path, monkeypatch)


@pytest.mark.parametrize("setting", ["missing", "custom", "empty"])
def test_bind_requires_known_security_options(host: ExternalHost, setting: str) -> None:
    config = host.objects[SOURCE]["host"]
    if setting == "empty":
        config["SecurityOpt"] = []
        assert host.call("bind_source", source=SOURCE)["source"] == SOURCE
        return
    if setting == "missing":
        del config["SecurityOpt"]
    else:
        config["SecurityOpt"] = ["label=custom"]
    with pytest.raises(ValueError, match="Unsupported workload isolation"):
        host.call("bind_source", source=SOURCE)


def use_docker_cli(
    host: ExternalHost,
    patch: pytest.MonkeyPatch,
    attached: Callable[[list[str], dict], subprocess.CompletedProcess] | None = None,
) -> None:
    def run(
        cmd: list[str], *, input: bytes, timeout: float, **kwargs: object
    ) -> subprocess.CompletedProcess:
        assert cmd[:3] == [*deployment.DOCKER, "--config"]
        argv = [*cmd[:2], *cmd[4:]]
        deadline = time.monotonic() + timeout
        if argv[2:4] == ["start", "--attach"]:
            request = json.loads(input)
            if attached is not None:
                assert argv[-1] == HELPER
                return attached(argv, request)
            deadline = request["deadline_monotonic"] + (
                0 if request["operation"] == "inspect" else 2
            )
        return subprocess.CompletedProcess(cmd, 0, host.run(argv, deadline, input))

    patch.setattr(adapter, "_run", RUN_DOCKER)
    patch.setattr(adapter.subprocess, "run", run)


@contextmanager
def lookup_eio(patch: pytest.MonkeyPatch, entry: Path, *, after: int = 0) -> Iterator[None]:
    """Model Python 3.14's exists() suppressing even EIO; lstat() still reports the error."""
    exists, lstat = Path.exists, Path.lstat

    def checked(path: Path) -> stat_result:
        nonlocal after
        if path == entry:
            if not after:
                raise OSError(errno.EIO, "injected lookup error", str(entry))
            after -= 1
        return lstat(path)

    def quiet(path: Path, **kwargs: bool) -> bool:
        if path != entry:
            return exists(path, **kwargs)
        try:
            checked(path)
        except OSError:
            return False
        return True

    with patch.context() as scoped:
        scoped.setattr(Path, "lstat", checked)
        scoped.setattr(Path, "exists", quiet)
        yield


@contextmanager
def expire_on_sync(
    monkeypatch: pytest.MonkeyPatch, entry: Path, *, elapsed: float = 300
) -> Iterator[None]:
    now = time.monotonic()
    sync = coordinator._sync_dir

    def late_sync(path: Path) -> None:
        nonlocal now
        sync(path)
        if path == entry.parent and entry.exists():
            now += elapsed

    with monkeypatch.context() as patch:
        patch.setattr(coordinator, "time", SimpleNamespace(monotonic=lambda: now))
        patch.setattr(coordinator, "_sync_dir", late_sync)
        patch.setattr(adapter, "_sync_dir", late_sync)
        yield


@pytest.fixture
def bundled_host(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch
) -> tuple[coordinator.Host, list[str]]:
    backend = coordinator.Host(deployment=host.cfg.root / "deployment.json")
    actions = []

    def dispatch_json(
        cmd: list, *, input: bytes, env: dict, timeout: float, **kwargs: object
    ) -> subprocess.CompletedProcess:
        assert cmd == backend.command and cmd[3] == HERE / "docker_adapter.py"
        assert KEY.encode() not in input and KEY not in env.values()
        assert timeout > 0
        request = json.loads(input)
        actions.append(request["action"])
        receipt = adapter.dispatch(host.cfg, request)
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(receipt).encode())

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setattr(coordinator.subprocess, "run", dispatch_json)
    monkeypatch.setattr(coordinator, "secrets", SimpleNamespace(token_hex=lambda n: ATTEMPT))
    return backend, actions


def test_bundled_coordinator_round_trip(
    host: ExternalHost,
    bundled_host: tuple[coordinator.Host, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend, actions = bundled_host
    state = host.cfg.root / "operator"
    state.mkdir(mode=0o700)
    probe = {"prompt_token_ids": [17], "expected_token_ids": [7, 9]}
    host.ready = False

    class EnginePeer(coordinator.EngineClient):
        def __init__(self, port: int, key: str, *, container: str) -> None:
            super().__init__(port, key)
            self.container = container

        def prepare(
            self,
            template_id: str,
            budget: float,
            probe: dict,
            *,
            before_dispatch: Callable[[], None],
            on_send: Callable[[], None] | None = None,
        ) -> dict:
            assert self.container == SOURCE and template_id == TEMPLATE
            before_dispatch()
            assert on_send is not None
            on_send()
            return {**IDENTITY, "capture_deadline": time.monotonic() + budget}

        def validate_and_activate(
            self, identity: dict, session_id: str, result_id: str, probe: dict, budget: float
        ) -> None:
            assert self.container == TARGET and identity == IDENTITY
            assert session_id == result_id == ATTEMPT
            host.ready = True

    def generate(
        target: str, port: int, model: str, prompt: list[int], max_tokens: int, budget: float
    ) -> list[int]:
        assert target == TARGET and port == 8000 and prompt == [42]
        return [3]

    monkeypatch.setattr(coordinator, "EngineClient", EnginePeer)
    monkeypatch.setattr(coordinator, "generate_tokens", generate)
    coordinator.capture(state, TEMPLATE, SOURCE, probe, backend, KEY, 60)
    target = coordinator.restore(state, TEMPLATE, backend, KEY, 60)
    assert target == TARGET and not host.objects[SOURCE]["state"]["Running"]
    assert coordinator.generate(state, TEMPLATE, target, backend, "resident-tp1", [42], 1, 60) == [
        3
    ]
    assert actions == ["bind_source", "capture", "restore", "publish", "resolve"]
    with (
        lookup_eio(monkeypatch, state / TEMPLATE / "active-restore.json"),
        pytest.raises(OSError) as exc,
    ):
        coordinator.generate(state, TEMPLATE, target, backend, "resident-tp1", [42], 1, 60)
    assert exc.value.errno == errno.EIO
    assert actions.count("resolve") == 1


def test_claim_requires_readable_fences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pending = tmp_path / "pending-operation.json"
    with lookup_eio(monkeypatch, pending), pytest.raises(OSError) as exc:
        with coordinator._transaction(tmp_path, tmp_path, TEMPLATE, "capture", 60, bundled=True):
            pytest.fail("admitted a new operation with an unreadable deployment fence")
    assert exc.value.errno == errno.EIO and not pending.exists()

    directory = tmp_path / TEMPLATE
    journal = directory / ATTEMPT
    journal.mkdir(parents=True)
    (journal / "contained.json").write_text(json.dumps({"attempt": ATTEMPT}))
    active = directory / "active-restore.json"
    active.write_text(json.dumps({"attempt": ATTEMPT}))
    with lookup_eio(monkeypatch, active), pytest.raises(OSError) as exc:
        with coordinator._transaction(
            tmp_path, tmp_path, TEMPLATE, "restore", 60, bundled=True
        ) as claim:
            claim(ATTEMPT, "restore")
            raise RuntimeError("interrupted restore")
    assert exc.value.errno == errno.EIO
    assert json.loads(pending.read_bytes())["attempt"] == ATTEMPT and active.is_file()


def test_dangling_claim_is_not_absent(tmp_path: Path) -> None:
    (tmp_path / "pending-operation.json").symlink_to(tmp_path / "missing")
    with pytest.raises(RuntimeError, match="Unconfirmed deployment"):
        with coordinator._transaction(tmp_path, tmp_path, TEMPLATE, "capture", 60, bundled=True):
            pytest.fail("admitted a new operation despite a dangling deployment fence")


def test_helper_attach_isolated_from_terminal_signals(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        assert kwargs["start_new_session"] is True
        assert cmd[-4:] == ["start", "--attach", "--interactive", HELPER]
        return subprocess.CompletedProcess(cmd, 0, stdout=b"reply")

    monkeypatch.setattr(adapter.subprocess, "run", run)
    assert (
        adapter._run(
            [*deployment.DOCKER, "start", "--attach", "--interactive", HELPER],
            time.monotonic() + 30,
        )
        == b"reply"
    )


@pytest.mark.parametrize(
    "kind", ["deadline", "restore_cleanup", "host_operation", "private detail", None]
)
def test_helper_failure_only_exposes_allowlisted_kind(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture, kind: str | None
) -> None:
    def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        assert kwargs["stderr"] == subprocess.DEVNULL and kwargs["check"] is False
        raw = (
            json.dumps({"status": "FAIL", "failure_kind": kind, "error": "private detail"}).encode()
            if kind is not None
            else b"private non-JSON output"
        )
        return subprocess.CompletedProcess(cmd, 1, stdout=raw)

    monkeypatch.setattr(adapter.subprocess, "run", run)
    with pytest.raises(RuntimeError) as exc:
        adapter._run(
            [*deployment.DOCKER, "start", "--attach", "--interactive", HELPER],
            time.monotonic() + 30,
        )
    suffix = f": {kind}" if kind in ("deadline", "restore_cleanup", "host_operation") else ""
    assert str(exc.value) == f"Snapshot helper failed{suffix}"
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("exit_code", [0, 137])
def test_private_lifecycle_and_publication(host: ExternalHost, exit_code: int) -> None:
    host.objects[SOURCE]["state"]["ExitCode"] = exit_code
    captured = host.capture()
    assert captured["source_terminated"] and len(captured["artifact_digest"]) == 64
    host.helper_updates["restored_pid"] = 37
    restored = host.restore(captured)
    assert restored["authority_established"] and restored["isolated"]
    assert restored["control_container"] == restored["target"] == TARGET
    assert restored["control_port"] == 8000 and restored["host_result_id"] == ATTEMPT

    def assert_restored_listener() -> None:
        assert any(
            cmd[0] == "exec"
            and cmd[3] == TARGET
            and cmd[-3] == str(host.helper_updates["restored_pid"])
            and cmd[-2]
            and 0 < float(cmd[-2]) <= 5
            for cmd in host.calls
        )

    assert_restored_listener()
    with pytest.raises(FileNotFoundError):
        host.call("resolve", target=TARGET)
    host.ready = False
    with pytest.raises(ValueError, match="not ready"):
        host.call("publish", target=TARGET, status_headers=status_headers())
    host.ready = True
    host.live[TARGET]["operation"]["session_id"] = "other"
    with pytest.raises(RuntimeError, match="stale checkpoint"):
        host.call("publish", target=TARGET, status_headers=status_headers())
    host.live[TARGET] = status(True)
    host.live[TARGET]["operation"]["rank_results"][0]["state_digest"] = "a" * 64
    with pytest.raises(ValueError, match="Activated state differs"):
        host.call("publish", target=TARGET, status_headers=status_headers())
    assert not (host.cfg.root / "warp-state" / ATTEMPT / "published.json").exists()
    host.live[TARGET] = status(True)
    host.calls.clear()
    assert host.call("publish", target=TARGET, status_headers=status_headers())["published"]
    assert_restored_listener()
    host.calls.clear()
    assert host.call("resolve", target=TARGET)["control_container"] == TARGET
    assert_restored_listener()
    with pytest.raises(ValueError, match="published"):
        host.call("discard")
    assert host.objects[TARGET]["state"]["Running"]
    assert not (host.cfg.root / "warp-state" / ATTEMPT / "discard-intent").exists()
    host.objects[TARGET]["state"]["StartedAt"] = "restarted"
    with pytest.raises(ValueError, match="not bound"):
        host.call("resolve", target=TARGET)


@pytest.mark.parametrize(
    "fault", ["broker", "owner", "network", "port", "control", "mount", "gpu", "helper"]
)
def test_preflight_before_source_quiescence(host: ExternalHost, fault: str) -> None:
    obj = host.objects[SOURCE]
    if fault == "broker":
        host.healthy = False
    elif fault == "owner":
        obj["labels"][adapter.LABEL] = ATTEMPT
    elif fault == "network":
        obj["host"]["NetworkMode"] = "host"
    elif fault == "port":
        obj["host"]["PortBindings"] = {"8000/tcp": [{"HostPort": "8000"}]}
    elif fault == "control":
        (host.cfg.root / "controls" / TEMPLATE / "restore-complete").touch()
    elif fault == "mount":
        obj["mounts"][0]["Source"] = "/etc"
    elif fault == "gpu":
        obj["host"]["DeviceRequests"][0]["DeviceIDs"].append("other")
    elif fault == "helper":
        host.helper_updates["snapshot_revision"] = "stale"
    with pytest.raises((ValueError, RuntimeError)):
        host.call("bind_source", source=SOURCE)
    assert (
        obj["state"]["Running"]
        and not (host.cfg.root / "controls" / TEMPLATE / "ready-for-snapshot").exists()
    )
    assert not (host.cfg.root / "warp-state" / TEMPLATE / "binding.json").exists()


def test_capture_rechecks_live_proof_before_marker(host: ExternalHost) -> None:
    host.call("bind_source", source=SOURCE)
    host.live[SOURCE]["operation"]["template_id"] = ATTEMPT
    with pytest.raises(RuntimeError, match="stale checkpoint"):
        host.call("capture", source=SOURCE, identity=IDENTITY, status_headers=status_headers())
    assert not (host.cfg.root / "controls" / TEMPLATE / "ready-for-snapshot").exists()
    assert host.call("discard", TEMPLATE)["contained"]
    assert not host.objects[SOURCE]["state"]["Running"]


def test_refuses_unreadable_root_owned_artifacts_before_prepare(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "geteuid", lambda: 1000)
    with pytest.raises(ValueError, match="host-root operator"):
        host.call("bind_source", source=SOURCE)
    assert not host.calls


@pytest.mark.parametrize(
    "fault",
    [{"OOMKilled": True}, {"Error": "runtime error"}, {"ExitCode": 139}, {"ExitCode": None}],
)
def test_abnormal_exit_cannot_publish_artifact(host: ExternalHost, fault: dict) -> None:
    host.objects[SOURCE]["state"].update(fault)
    with pytest.raises(ValueError, match="Abnormal source termination"):
        host.capture()
    assert not (host.cfg.root / "warp-state" / TEMPLATE / "artifact.json").exists()


@pytest.mark.parametrize("owned", [True, False])
def test_discard_created_target(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch, owned: bool
) -> None:
    captured = host.capture()

    def fail_start(argv: list[str], deadline: float, data: bytes = b"") -> bytes:
        if argv[2:] == ["start", TARGET]:
            obj = host.objects[TARGET]
            obj["state"].update(Status="created", Running=False, Pid=0)
            if not owned:
                obj["labels"][adapter.LABEL] = TEMPLATE
            raise RuntimeError("GPU unavailable")
        return host.run(argv, deadline, data)

    monkeypatch.setattr(adapter, "_run", fail_start)
    with pytest.raises(RuntimeError, match="GPU unavailable"):
        host.restore(captured)
    if owned:
        assert host.call("discard") == {"contained": True}
        assert TARGET not in host.objects
    else:
        with pytest.raises(ValueError, match="unverified target"):
            host.call("discard")
        assert TARGET in host.objects
    assert (host.cfg.root / "warp-state" / TEMPLATE / "artifact.json").exists()


def test_driver_pass_does_not_prove_termination(host: ExternalHost) -> None:
    host.terminate = False
    with pytest.raises(ValueError, match="process state"):
        host.capture()
    assert not (host.cfg.root / "warp-state" / TEMPLATE / "artifact.json").exists()


@pytest.mark.parametrize("fault", ["bytes", "symlink", "identity", "digest"])
def test_restore_rejects_modified_artifact_before_create(host: ExternalHost, fault: str) -> None:
    receipt = host.capture()
    identity = copy.copy(IDENTITY)
    if fault == "bytes":
        (host.artifact / "inventory.img").write_bytes(b"modified bytes")
    elif fault == "symlink":
        (host.artifact / "escape").symlink_to(host.cfg.root)
    elif fault == "identity":
        identity["profile_digest"] = "a" * 64
    else:
        receipt["artifact_digest"] = "b" * 64
    with pytest.raises(ValueError):
        host.call(
            "restore", source=SOURCE, identity=identity, artifact_digest=receipt["artifact_digest"]
        )
    assert TARGET not in host.objects


def test_restore_rejects_changed_runtime_constraints(host: ExternalHost) -> None:
    captured = host.capture()
    host.objects[SOURCE]["host"]["ReadonlyRootfs"] = True
    host.calls.clear()
    with pytest.raises(ValueError, match="runtime constraints changed"):
        host.restore(captured)
    assert ["start", "--attach", "--interactive", HELPER] not in host.calls


def test_reject_non_inert_target_and_contain_only_owned_target(host: ExternalHost) -> None:
    captured = host.capture()
    host.top += b"\n132"
    with pytest.raises(ValueError, match="placeholder"):
        host.restore(captured)
    host.objects[TARGET]["labels"][adapter.LABEL] = TEMPLATE
    with pytest.raises(ValueError, match="owned"):
        host.call("discard")
    assert host.objects[TARGET]["state"]["Running"]
    host.objects[TARGET]["labels"][adapter.LABEL] = ATTEMPT
    assert host.call("discard") == {"contained": True}
    assert host.call("discard") == {"contained": True}
    assert not host.objects[TARGET]["state"]["Running"]
    assert (host.cfg.root / "warp-state" / TEMPLATE / "artifact.json").exists()
    with pytest.raises(ValueError, match="discarded"):
        host.restore(captured)


def test_capture_intent_sync_cannot_authorize_a_late_ready_marker(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    host.call("bind_source", source=SOURCE)
    intent = host.cfg.root / "warp-state" / TEMPLATE / "capture-intent"
    host.calls.clear()
    with expire_on_sync(monkeypatch, intent), pytest.raises(TimeoutError):
        host.call("capture", source=SOURCE, identity=IDENTITY, status_headers=status_headers())
    assert json.loads(intent.read_bytes()) == {"source": SOURCE}
    assert not (host.cfg.root / "controls" / TEMPLATE / "ready-for-snapshot").exists()
    assert host.objects[SOURCE]["state"]["Running"]
    assert not any(cmd[0] in ("create", "start", "kill", "rm") for cmd in host.calls)


@pytest.mark.parametrize("broker", [True, False], ids=["broker", "published"])
def test_discard_requires_readable_fence_after_helper_exit(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch, broker: bool
) -> None:
    state = host.cfg.root / "warp-state"
    journal = state / ATTEMPT
    captured = host.capture()
    if broker:
        host.helper_updates["attempt"] = TEMPLATE
        with pytest.raises(RuntimeError, match="stale Snapshot"):
            host.restore(captured)
        fence = state / "broker-pending.json"
    else:
        host.restore(captured)
        assert host.call("publish", target=TARGET, status_headers=status_headers())["published"]
        fence = journal / "published.json"
    original = fence.read_bytes()
    assert HELPER not in host.objects
    host.calls.clear()
    if broker:
        other = "c" * 32
        with lookup_eio(monkeypatch, fence), pytest.raises(OSError) as exc:
            host.call("bind_source", template=other, source=SOURCE)
        assert exc.value.errno == errno.EIO and not (state / other).exists()
    # Admit the owning discard through dispatch, then fail its independent cleanup guard.
    with lookup_eio(monkeypatch, fence, after=int(broker)), pytest.raises(OSError) as exc:
        host.call("discard")
    assert exc.value.errno == errno.EIO
    assert fence.read_bytes() == original and host.objects[TARGET]["state"]["Running"]
    assert not (journal / "discarded.json").exists()
    assert not any(cmd[0] in ("kill", "rm") for cmd in host.calls)


def test_late_helper_does_not_imply_containment(host: ExternalHost) -> None:
    captured = host.capture()
    host.uncertain = True
    with pytest.raises(ValueError, match="exit unconfirmed"):
        host.restore(captured)
    with pytest.raises(ValueError, match="outstanding helper"):
        host.call("discard")
    assert not (host.cfg.root / "warp-state" / ATTEMPT / "discarded.json").exists()
    host.objects[HELPER]["state"].update(Status="exited", Running=False)
    with pytest.raises(ValueError, match="PageBroker transaction unconfirmed"):
        host.call("discard")
    assert host.objects[TARGET]["state"]["Running"] and HELPER not in host.objects
    assert (host.cfg.root / "warp-state/broker-pending.json").is_file()
    assert not (host.cfg.root / "warp-state" / ATTEMPT / "discarded.json").exists()


@pytest.mark.parametrize(
    ("op", "outcome"),
    [
        ("restore", "skipped-commit-and-abort"),
        ("restore", "stale-pass"),
        ("restore", "lost-start-reply"),
        ("capture", "lost-output"),
        ("capture", "crashed-helper"),
    ],
)
def test_unconfirmed_broker_transaction_survives_workload_exit(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch, op: str, outcome: str
) -> None:
    captured = host.capture() if op == "restore" else None
    if captured is None:
        host.call("bind_source", source=SOURCE)
    owner = TEMPLATE if op == "capture" else ATTEMPT
    cid = SOURCE if op == "capture" else TARGET
    state = host.cfg.root / "warp-state"
    pending = state / "broker-pending.json"
    assert not pending.exists()

    def failed_transaction(argv: list[str], deadline: float, data: bytes = b"") -> bytes:
        if (
            outcome == "lost-start-reply"
            and argv[2:4] == ["container", "inspect"]
            and argv[-1] == HELPER
        ):
            raise TimeoutError("helper unreachable until reconciliation")
        if argv[2:] != ["start", "--attach", "--interactive", HELPER]:
            return host.run(argv, deadline, data)
        record = json.loads(pending.read_bytes())
        assert (record["attempt"], record["container"], record["op"], record["helper"]) == (
            owner,
            cid,
            op,
            HELPER,
        )
        if outcome == "lost-start-reply":
            assert host.objects[HELPER]["state"]["Status"] == "created"
            raise TimeoutError("lost start reply")
        reply = json.loads(host.run(argv, deadline, data))
        if outcome == "skipped-commit-and-abort":
            # A failed staging unmount returns RestoreCleanupError without committing or aborting.
            host.objects[HELPER]["state"]["ExitCode"] = 1
            raise RuntimeError("Snapshot helper failed: restore_cleanup")
        if outcome == "stale-pass":
            return json.dumps({**reply, "attempt": "0" * 32}).encode()
        if outcome == "crashed-helper":
            host.objects[HELPER]["state"]["ExitCode"] = 137
            return json.dumps(reply).encode()
        return b""

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "_run", failed_transaction)
        with pytest.raises((ValueError, RuntimeError, TimeoutError)):
            if captured is None:
                host.call(
                    "capture", source=SOURCE, identity=IDENTITY, status_headers=status_headers()
                )
            else:
                host.restore(captured)
    host.objects[cid]["state"].update(Status="exited", Running=False, Pid=0)
    with pytest.raises(ValueError, match="PageBroker transaction unconfirmed"):
        host.call("discard", owner)
    assert HELPER not in host.objects and pending.is_file()
    assert not (state / owner / "discarded.json").exists()
    with pytest.raises(ValueError, match="PageBroker transaction unconfirmed"):
        host.call("retire_preflight")
    with pytest.raises(ValueError, match="PageBroker transaction unconfirmed"):
        host.call("bind_source", template="c" * 32, source=SOURCE)
    assert not (state / ("c" * 32)).exists()


@pytest.mark.parametrize("outcome", ["running", "exited", "missing", "too-late"])
def test_preflight_checks_exact_inert_command(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    calls = []

    def run(argv: list[str], **kwargs):
        calls.append(argv)
        assert argv == ["/bin/sleep", "infinity"] and kwargs["timeout"] == 0.25
        if outcome == "running":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        if outcome == "missing":
            raise FileNotFoundError(argv[0])
        return subprocess.CompletedProcess(argv, 1)

    monkeypatch.setattr(control_probe.subprocess, "run", run)
    if outcome == "running":
        control_probe.verify_restore_entrypoint(5)
    else:
        error = {"missing": FileNotFoundError, "exited": ValueError, "too-late": TimeoutError}
        with pytest.raises(error[outcome]):
            control_probe.verify_restore_entrypoint(0.1 if outcome == "too-late" else 5)
    assert len(calls) == int(outcome != "too-late")


def test_incompatible_restore_entrypoint_leaves_source_unbound(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(argv: list[str], deadline: float, data: bytes = b"") -> bytes:
        if argv[2] == "exec" and argv[-3] == "" and argv[-2]:
            assert argv[5] == SOURCE and argv[-4] == adapter._CONTROL
            raise subprocess.CalledProcessError(1, argv)
        return host.run(argv, deadline, data)

    monkeypatch.setattr(adapter, "_run", run)
    with pytest.raises(subprocess.CalledProcessError):
        host.call("bind_source", source=SOURCE)
    assert not (host.cfg.root / "warp-state" / TEMPLATE / "binding.json").exists()
    assert host.objects[SOURCE]["state"]["Running"]


def test_control_probe_main_checks_source_before_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(control_probe.sys, "argv", ["probe", "", "5", "8000"])
    monkeypatch.setattr(control_probe, "os", SimpleNamespace(stat=lambda path: None))
    verify = Mock(side_effect=ValueError("unsupported entrypoint"))
    connect = Mock(side_effect=AssertionError("listener reached before source check"))
    monkeypatch.setattr(control_probe, "verify_restore_entrypoint", verify)
    monkeypatch.setattr(control_probe.socket, "create_connection", connect)
    with pytest.raises(ValueError, match="unsupported entrypoint"):
        control_probe.main()
    verify.assert_called_once_with(5)
    connect.assert_not_called()


@pytest.mark.parametrize("stage", ["helper-create", "helper-start", "target-create"])
def test_config_allocation_failure_is_proven_unsent(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    captured = None if stage == "helper-create" else host.capture()
    owner = TEMPLATE if captured is None else ATTEMPT
    state = host.cfg.root / "warp-state"
    host.calls.clear()

    def no_space(*args, **kwargs):
        raise OSError(errno.ENOSPC, "no space for Docker config")

    def run(argv: list[str], deadline: float, data: bytes = b"") -> bytes:
        commands = {
            "helper-create": argv[2] == "create" and argv[-1] == DRIVER,
            "helper-start": argv[2:4] == ["start", "--attach"],
            "target-create": argv[2] == "create" and "/bin/sleep" in argv,
        }
        with monkeypatch.context() as scoped:
            if commands[stage]:
                scoped.setattr(adapter.tempfile, "TemporaryDirectory", no_space)
            return RUN_DOCKER(argv, deadline, data)

    with monkeypatch.context() as patch:
        use_docker_cli(host, patch)
        patch.setattr(adapter, "_run", run)
        with pytest.raises(adapter._NotDispatched, match="configuration") as exc:
            if captured is None:
                host.call("bind_source", source=SOURCE)
            else:
                host.restore(captured)
    assert exc.value.__cause__.errno == errno.ENOSPC
    assert not any(cmd[:2] == ["start", "--attach"] for cmd in host.calls)
    if stage != "helper-start":
        assert not any(cmd[0] == "create" for cmd in host.calls)
    action = "retire_preflight" if captured is None else "discard"
    assert host.call(action, owner) == (
        {"preflight_retired": True} if captured is None else {"contained": True}
    )
    assert HELPER not in host.objects and not (state / "broker-pending.json").exists()


def test_lost_attached_reply_is_not_unsent(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = host.capture()

    def lose_reply(argv: list[str], req: dict) -> subprocess.CompletedProcess:
        host.run(argv, req["deadline_monotonic"] + 2, json.dumps(req).encode())
        raise OSError(errno.EIO, "lost attached reply")

    with monkeypatch.context() as patch:
        use_docker_cli(host, patch, lose_reply)
        with pytest.raises(OSError, match="lost attached reply"):
            host.restore(captured)
    state = host.cfg.root / "warp-state"
    assert not list((state / ATTEMPT).glob("helper-start-unsent-*"))
    with pytest.raises(ValueError, match="PageBroker transaction unconfirmed"):
        host.call("discard")
    assert (state / "broker-pending.json").is_file()


@pytest.mark.parametrize(
    "stage", ["helper-create", "helper-start", "reply-window", "target-create"]
)
def test_known_unsent_after_link_fsync(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    captured = None if stage == "helper-create" else host.capture()
    owner = TEMPLATE if captured is None else ATTEMPT
    state = host.cfg.root / "warp-state"
    journal = state / owner
    token = "8" * 32
    marker = {
        "helper-create": "helper-pending",
        "helper-start": "helper-" + token,
        "reply-window": "helper-" + token,
        "target-create": "create-intent",
    }[stage]
    host.calls.clear()
    with monkeypatch.context() as patch:
        patch.setattr(adapter, "secrets", SimpleNamespace(token_hex=lambda n: token))
        use_docker_cli(host, patch)
        elapsed = 199 if stage == "reply-window" else 300
        with expire_on_sync(patch, journal / marker, elapsed=elapsed), pytest.raises(TimeoutError):
            if captured is None:
                host.call("bind_source", source=SOURCE)
            else:
                host.restore(captured)
    assert (journal / marker).is_file()
    assert not any(cmd[:2] == ["start", "--attach"] for cmd in host.calls)
    if stage in ("helper-start", "reply-window"):
        assert json.loads((journal / marker).read_bytes()) == {"helper": HELPER}
        assert (state / "broker-pending.json").is_file()
        assert host.objects[HELPER]["state"]["Status"] == "created"
    else:
        assert not any(cmd[0] == "create" for cmd in host.calls)
        assert HELPER not in host.objects and TARGET not in host.objects
    action = "retire_preflight" if captured is None else "discard"
    outcome = {"preflight_retired": True} if captured is None else {"contained": True}
    # Evidence from a different generation must not release even an empty lookup.
    (evidence,) = journal.glob("*-unsent*")
    original = evidence.read_bytes()
    evidence.write_text(json.dumps({**json.loads(original), "token": "9" * 32}))
    with pytest.raises(ValueError, match="Mismatched non-dispatch"):
        host.call(action, owner)
    evidence.write_bytes(original)
    assert host.call(action, owner) == outcome
    assert HELPER not in host.objects and not (state / "broker-pending.json").exists()
    if captured is None:
        assert host.objects[SOURCE]["state"]["Running"] and ["kill", SOURCE] not in host.calls
    elif stage == "helper-start":
        assert not host.objects[TARGET]["state"]["Running"]


@pytest.mark.parametrize(
    ("op", "outcome", "fault"),
    [
        ("restore", "not_started", ""),
        ("capture", "committed", ""),
        ("restore", "unknown", ""),
        ("restore", "committed", "cleanup"),
        ("restore", "not_started", "missing-outcome"),
        ("restore", "committed", "late"),
        ("restore", "committed", "reply-window"),
        ("restore", "not_started", "lost"),
        ("restore", "not_started", "cli-exit"),
        ("restore", "committed", "container-exit"),
        ("restore", "committed", "oom"),
        ("restore", "committed", "generation"),
        ("restore", "not_started", "broker-journal"),
        *(
            ("restore", "not_started", key)
            for key in ("operation", "attempt", "artifact", "container", "snapshot_revision")
        ),
    ],
)
def test_attached_fail_only_releases_proven_broker_outcome(
    host: ExternalHost,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture,
    op: str,
    outcome: str,
    fault: str,
) -> None:
    captured = host.capture() if op == "restore" else None
    if captured is None:
        host.call("bind_source", source=SOURCE)
    owner, cid = (ATTEMPT, TARGET) if captured else (TEMPLATE, SOURCE)
    state = host.cfg.root / "warp-state"
    pending = state / "broker-pending.json"
    with monkeypatch.context() as patch:

        def fail(argv: list[str], request: dict) -> subprocess.CompletedProcess:
            assert request["operation"] == op and pending.is_file()
            host.objects[HELPER]["state"].update(
                Status="exited",
                Running=False,
                Pid=0,
                ExitCode=137 if fault == "container-exit" else 1,
                OOMKilled=fault == "oom",
            )
            if fault == "lost":
                raise subprocess.TimeoutExpired(argv, 1)
            if fault in ("late", "reply-window"):
                delay = 3 if fault == "late" else 1
                patch.setattr(
                    coordinator,
                    "time",
                    SimpleNamespace(monotonic=lambda: request["deadline_monotonic"] + delay),
                )
            if fault == "generation":
                host.objects[HELPER]["labels"][adapter._HELPER_TOKEN] = "9" * 32
            if fault == "broker-journal":
                record = json.loads(pending.read_bytes())
                pending.write_text(json.dumps({**record, "token": "9" * 32}))
            report = {k: request[k] for k in ("operation", "attempt", "artifact", "container")}
            report.update(
                status="FAIL",
                snapshot_revision=deployment.SNAPSHOT_REVISION,
                error="private detail",
                failure_kind="restore_cleanup" if fault == "cleanup" else "host_operation",
                broker_outcome=outcome,
            )
            if fault in report:
                report[fault] = "different"
            if fault == "missing-outcome":
                del report["broker_outcome"]
            return subprocess.CompletedProcess(
                argv, 125 if fault == "cli-exit" else 1, json.dumps(report).encode()
            )

        use_docker_cli(host, patch, fail)
        with pytest.raises(
            (RuntimeError, ValueError, TimeoutError, subprocess.TimeoutExpired)
        ) as exc:
            if captured:
                host.restore(captured)
            else:
                host.call(
                    "capture", source=SOURCE, identity=IDENTITY, status_headers=status_headers()
                )
    assert "private detail" not in str(exc.value)
    assert "private detail" not in "".join(capfd.readouterr())
    assert not any(
        (state / owner / name).exists()
        for name in ("artifact.json", "restored.json", "published.json", "discarded.json")
    )
    assert host.objects[cid]["state"]["Running"]
    if fault not in ("", "reply-window") or outcome == "unknown":
        assert pending.is_file()
        with pytest.raises(ValueError):
            host.call("discard", owner)
        assert pending.is_file() and host.objects[cid]["state"]["Running"]
    else:
        assert str(exc.value) == "Snapshot helper failed: host_operation"
        assert not pending.exists() and HELPER not in host.objects
        assert host.call("discard", owner) == {"contained": True}
        assert not host.objects[cid]["state"]["Running"]


@pytest.mark.parametrize(
    ("report", "stop", "fault"),
    [
        ("pass", "before-retire", ""),
        ("not_started", "inspect", ""),
        ("committed", "before-retire", ""),
        ("pass", "remove", ""),
        ("pass", "inspect", "oom"),
        ("committed", "inspect", "exit"),
        ("not_started", "inspect", "wrong-token"),
    ],
)
def test_reconcile_helper_result_after_cleanup_timeout(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch, report: str, stop: str, fault: str
) -> None:
    """Recover an on-time report only for the same operation and a verified helper exit."""
    captured = host.capture()
    state = host.cfg.root / "warp-state"
    pending = state / "broker-pending.json"
    journal = state / ATTEMPT

    with monkeypatch.context() as patch:
        run = host.run

        def interrupt(argv: list[str], deadline: float, data: bytes = b"") -> bytes:
            """Stop cleanup before or after the broker fence is removed."""
            cmd = argv[2:]
            if (
                stop == "inspect" and cmd[:2] == ["container", "inspect"] and cmd[-1] == HELPER
            ) or (stop == "remove" and cmd == ["rm", HELPER]):
                raise TimeoutError("cleanup expired")
            return run(argv, deadline, data)

        def finish(argv: list[str], request: dict) -> subprocess.CompletedProcess:
            """Deliver a valid report through the real Docker response parser."""
            reply = run(argv, request["deadline_monotonic"] + 2, json.dumps(request).encode())
            if stop == "before-retire":
                # Expire the next budget check after the attached CLI has returned its report.
                patch.setattr(adapter, "_remaining", Mock(side_effect=[1, TimeoutError()]))
            if report == "pass":
                return subprocess.CompletedProcess(argv, 0, reply)
            host.objects[HELPER]["state"]["ExitCode"] = 1
            failure = {**json.loads(reply), "status": "FAIL", "broker_outcome": report}
            return subprocess.CompletedProcess(argv, 1, json.dumps(failure).encode())

        patch.setattr(host, "run", interrupt)
        use_docker_cli(host, patch, finish)
        with pytest.raises(TimeoutError):
            host.restore(captured)
    assert pending.exists() == (stop != "remove")
    assert not (journal / "restored.json").exists()
    if fault == "oom":
        host.objects[HELPER]["state"]["OOMKilled"] = True
    elif fault == "exit":
        host.objects[HELPER]["state"]["ExitCode"] = 137
    elif fault == "wrong-token":
        path = next(journal.glob("helper-exit-*"))
        path.write_text(json.dumps({**json.loads(path.read_bytes()), "token": "0" * 32}))
    if fault:
        with pytest.raises(ValueError, match="PageBroker transaction unconfirmed"):
            host.call("discard")
        assert pending.is_file() and host.objects[TARGET]["state"]["Running"]
    else:
        assert host.call("discard") == {"contained": True}
        assert not pending.exists() and not host.objects[TARGET]["state"]["Running"]
    assert HELPER not in host.objects and not (journal / "published.json").exists()


@pytest.mark.parametrize(
    ("outcome", "error", "fenced"),
    [
        ("pass", None, False),
        ("committed", adapter._HelperFailed, False),
        ("unsent", adapter._DispatchTimeout, False),
        ("unverified-exit", ValueError, True),
        ("cleanup-timeout", TimeoutError, True),
        ("conflict", FileExistsError, True),
    ],
)
def test_helper_cleanup_after_receipt_io_error(
    host: ExternalHost,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    error: type[Exception] | None,
    fenced: bool,
) -> None:
    """Use only verified live evidence when the recovery record cannot be linked."""
    captured = host.capture()
    host.calls.clear()
    state = host.cfg.root / "warp-state"
    journal = state / ATTEMPT
    token = "8" * 32
    unsent = outcome == "unsent"
    receipt = journal / (("helper-start-unsent-" if unsent else "helper-exit-") + token)
    link = coordinator.os.link
    failures: list[Path] = []

    def fail_link(src: Path, dst: Path) -> None:
        """Fail only the recovery record, leaving the required journal writes intact."""
        if dst == receipt:
            failures.append(dst)
            if outcome == "conflict":
                dst.write_text('{"exit_code":1}')
                return link(src, dst)
            if outcome == "cleanup-timeout":
                patch.setattr(adapter, "_remaining", Mock(side_effect=TimeoutError))
            raise OSError(errno.ENOSPC if unsent else errno.EIO, "receipt write failed")
        link(src, dst)

    def finish(argv: list[str], request: dict) -> subprocess.CompletedProcess:
        """Return the helper report independently of the observed Docker exit."""
        reply = host.run(argv, request["deadline_monotonic"] + 2, json.dumps(request).encode())
        if outcome == "committed":
            host.objects[HELPER]["state"]["ExitCode"] = 1
            failure = {**json.loads(reply), "status": "FAIL", "broker_outcome": "committed"}
            return subprocess.CompletedProcess(argv, 1, json.dumps(failure).encode())
        if outcome == "unverified-exit":
            host.objects[HELPER]["state"]["OOMKilled"] = True
        return subprocess.CompletedProcess(argv, 0, reply)

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "secrets", SimpleNamespace(token_hex=lambda n: token))
        patch.setattr(coordinator.os, "link", fail_link)
        use_docker_cli(host, patch, finish)
        if error is None:
            assert host.restore(captured)["target"] == TARGET
        else:
            # Leave time for cleanup but less than one second for the helper to start.
            clock = (
                expire_on_sync(patch, journal / ("helper-" + token), elapsed=197.5)
                if unsent
                else nullcontext()
            )
            with clock, pytest.raises(error):
                host.restore(captured)

    if unsent:
        assert not any(cmd[:2] == ["start", "--attach"] for cmd in host.calls)
    assert failures == [receipt] and receipt.exists() == (outcome == "conflict")
    assert not (journal / "published.json").exists()
    pending = state / "broker-pending.json"
    if fenced:
        with pytest.raises(ValueError, match="PageBroker transaction unconfirmed"):
            host.call("discard")
        assert pending.is_file() and host.objects[TARGET]["state"]["Running"]
    else:
        assert not pending.exists() and HELPER not in host.objects
        assert host.call("discard") == {"contained": True}


@pytest.mark.parametrize("fault", ["sync", "expired", "crash", "conflict", "broker-unlink"])
def test_helper_start_gate_sync_error(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Keep the unstarted helper available for discard even if the gate does not survive."""
    captured = host.capture()
    host.calls.clear()
    state = host.cfg.root / "warp-state"
    token = "8" * 32
    gate = state / ATTEMPT / ("helper-" + token)
    pending = state / "broker-pending.json"
    intent = gate.parent / "helper-pending"
    sync = coordinator._sync_dir
    unlink = Path.unlink

    def fail_broker_unlink(path: Path, missing_ok: bool = False) -> None:
        """Keep the matching broker record after the gate sync failure."""
        if path == pending:
            raise OSError(errno.EIO, "broker unlink failed")
        unlink(path, missing_ok=missing_ok)

    def fail_gate_sync(path: Path) -> None:
        """Fail the gate sync and, for a crash, all later syncs of the same directory."""
        if path == gate.parent and gate.exists():
            if fault != "crash":
                patch.setattr(coordinator, "_sync_dir", sync)
                patch.setattr(adapter, "_sync_dir", sync)
            if fault == "expired":
                late = time.monotonic() + 300
                patch.setattr(coordinator, "time", SimpleNamespace(monotonic=lambda: late))
            elif fault == "conflict":
                record = json.loads(pending.read_bytes())
                pending.write_text(json.dumps({**record, "helper": SOURCE}))
            elif fault == "broker-unlink":
                patch.setattr(Path, "unlink", fail_broker_unlink)
            raise OSError(errno.EIO, "start gate sync failed")
        sync(path)

    with monkeypatch.context() as patch:
        use_docker_cli(host, patch)
        patch.setattr(adapter, "secrets", SimpleNamespace(token_hex=lambda n: token))
        patch.setattr(coordinator, "_sync_dir", fail_gate_sync)
        patch.setattr(adapter, "_sync_dir", fail_gate_sync)
        if fault == "conflict":
            error = pytest.raises(ValueError, match="PageBroker transaction unconfirmed")
        elif fault == "broker-unlink":
            error = pytest.raises(OSError, match="broker unlink failed")
        else:
            error = pytest.raises(OSError, match="start gate sync failed")
        with error:
            host.restore(captured)

    assert not any(cmd[:2] == ["start", "--attach"] for cmd in host.calls)
    assert not (gate.parent / "published.json").exists()
    if fault in ("conflict", "broker-unlink"):
        assert pending.is_file() and HELPER in host.objects
        for _ in range(2):
            with pytest.raises(ValueError, match="PageBroker transaction unconfirmed"):
                host.call("discard")
            assert pending.is_file() and host.objects[TARGET]["state"]["Running"]
            assert not (gate.parent / "published.json").exists()
        return
    if fault == "crash":
        # Lose the unsynced gate. The earlier helper intent must still be available.
        gate.unlink()
    assert intent.is_file()
    assert not pending.exists()
    assert host.objects[HELPER]["state"]["Status"] == "created"
    assert host.call("discard") == {"contained": True}
    assert HELPER not in host.objects and not intent.exists()
    assert not host.objects[TARGET]["state"]["Running"]


@pytest.mark.parametrize("legacy_fence", [False, True])
def test_broker_intent_timeout_requires_start_gate_evidence(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch, legacy_fence: bool
) -> None:
    captured = host.capture()
    host.calls.clear()
    pending = host.cfg.root / "warp-state/broker-pending.json"
    with expire_on_sync(monkeypatch, pending), pytest.raises(TimeoutError):
        host.restore(captured)
    assert pending.is_file() and host.objects[HELPER]["state"]["Status"] == "created"
    assert ["start", "--attach", "--interactive", HELPER] not in host.calls
    if legacy_fence:
        record = json.loads(pending.read_bytes())
        del record["start_gate"]
        pending.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="PageBroker transaction unconfirmed"):
            host.call("discard")
        assert (
            pending.exists() and HELPER in host.objects and host.objects[TARGET]["state"]["Running"]
        )
        return
    assert host.call("discard") == {"contained": True}
    assert not pending.exists() and HELPER not in host.objects
    assert not host.objects[TARGET]["state"]["Running"]


def test_interrupted_journal_init_can_retire_preflight(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = host.cfg.root / "warp-state" / TEMPLATE
    with expire_on_sync(monkeypatch, journal), pytest.raises(TimeoutError):
        host.call("bind_source", source=SOURCE)
    assert json.loads((journal / "owner.json").read_bytes()) == {"template": TEMPLATE}
    with pytest.raises(ValueError, match="Wrong template"):
        host.call("discard", TEMPLATE, template=ATTEMPT)
    assert host.call("retire_preflight") == {"preflight_retired": True}
    with pytest.raises(ValueError, match="Preflight retired"):
        host.call("bind_source", source=SOURCE)
    assert not host.calls and host.objects[SOURCE]["state"]["Running"]


@pytest.mark.parametrize("bound", [False, True])
def test_retire_preflight_preserves_source_and_fences_late_bind(
    host: ExternalHost, bound: bool
) -> None:
    if bound:
        host.call("bind_source", source=SOURCE)
    host.calls.clear()
    with pytest.raises(ValueError, match="source/destination"):
        host.call("retire_preflight", ATTEMPT)
    with pytest.raises(ValueError, match="fields"):
        host.call("retire_preflight", source=SOURCE)
    assert host.call("retire_preflight") == {"preflight_retired": True}
    assert host.call("retire_preflight") == {"preflight_retired": True}
    with pytest.raises(ValueError, match="Preflight retired"):
        host.call("bind_source", source=SOURCE)
    with pytest.raises(ValueError, match="Preflight retired"):
        host.call("discard", TEMPLATE)
    assert not host.calls and host.objects[SOURCE]["state"]["Running"]


def test_retire_preflight_retries_only_stopped_inspect_helper(host: ExternalHost) -> None:
    host.uncertain = True
    with pytest.raises(ValueError, match="outstanding helper"):
        host.call("bind_source", source=SOURCE)
    assert not (host.cfg.root / "warp-state/broker-pending.json").exists()
    with pytest.raises(ValueError, match="outstanding helper"):
        host.call("retire_preflight")
    with pytest.raises(ValueError, match="Preflight retired"):
        host.call("bind_source", source=SOURCE)
    host.objects[HELPER]["state"].update(Status="exited", Running=False, Pid=0)
    assert host.call("retire_preflight") == {"preflight_retired": True}
    assert host.call("retire_preflight") == {"preflight_retired": True}
    assert HELPER not in host.objects and host.objects[SOURCE]["state"]["Running"]


def test_retire_preflight_refuses_capture_intent(host: ExternalHost) -> None:
    host.capture()
    with pytest.raises(ValueError, match="mutating attempt"):
        host.call("retire_preflight")
    assert not (host.cfg.root / "warp-state" / TEMPLATE / "preflight-retire-intent").exists()


@pytest.mark.parametrize("cut", ["staged", "mismatch", "committed"])
def test_publication_recovery_on_either_side_of_commit(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    host.restore(host.capture())
    journal = host.cfg.root / "warp-state" / ATTEMPT
    staged, committed = journal / "publication-staged.json", journal / "published.json"
    with (
        expire_on_sync(monkeypatch, committed if cut == "committed" else staged),
        pytest.raises(TimeoutError),
    ):
        host.call("publish", target=TARGET, status_headers=status_headers())
    assert staged.exists() == (cut != "committed")
    assert committed.exists() == (cut == "committed")
    if cut == "committed":
        assert host.call("resolve", target=TARGET)["published"]
        with pytest.raises(ValueError, match="published"):
            host.call("discard")
        assert host.objects[TARGET]["state"]["Running"]
        return
    host.calls.clear()
    with pytest.raises(FileNotFoundError):
        host.call("resolve", target=TARGET)
    assert not host.calls
    if cut == "mismatch":
        staged.write_text(json.dumps({**json.loads(staged.read_bytes()), "target": SOURCE}))
        with pytest.raises(ValueError, match="Unconfirmed staged publication"):
            host.call("discard")
        assert host.objects[TARGET]["state"]["Running"] and not host.calls
    else:
        assert host.call("discard") == {"contained": True}
        assert not host.objects[TARGET]["state"]["Running"] and not committed.exists()
        with pytest.raises(ValueError, match="discarded"):
            host.call("publish", target=TARGET, status_headers=status_headers())


def test_partial_legacy_publication_cannot_resolve_or_discard(host: ExternalHost) -> None:
    host.restore(host.capture())
    journal = host.cfg.root / "warp-state" / ATTEMPT
    receipt = {"attempt": ATTEMPT, "template": TEMPLATE, "target": TARGET, "control_port": 8000}
    coordinator._save(journal / "published.json", receipt)
    host.calls.clear()
    with pytest.raises(FileNotFoundError):
        host.call("resolve", target=TARGET)
    with pytest.raises(ValueError, match="published"):
        host.call("discard")
    assert not host.calls and host.objects[TARGET]["state"]["Running"]
    coordinator._save(journal / "publication-committed.json", receipt)
    assert host.call("resolve", target=TARGET)["published"]


def test_missing_helper_id_fences_until_owned_create_is_visible(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    def lose_create(argv: list[str], deadline: float, data: bytes = b"") -> bytes:
        result = host.run(argv, deadline, data)
        if argv[2] == "create" and argv[-1] == DRIVER:
            raise TimeoutError("lost create reply")
        return result

    monkeypatch.setattr(adapter, "_run", lose_create)
    with pytest.raises(TimeoutError, match="create reply"):
        host.call("bind_source", source=SOURCE)
    helper = host.objects.pop(HELPER)
    with pytest.raises(ValueError, match="create outcome unknown"):
        host.call("discard", TEMPLATE)
    with pytest.raises(ValueError, match="Discard pending"):
        host.call("bind_source", source=SOURCE)
    host.objects[HELPER] = helper
    helper["labels"][deployment._LABEL] = "different deployment"
    with pytest.raises(ValueError, match="create outcome unknown"):
        host.call("discard", TEMPLATE)
    helper["labels"][deployment._LABEL] = host.cfg.deployment_id
    assert host.call("discard", TEMPLATE) == {"contained": True}
    assert host.call("discard", TEMPLATE) == {"contained": True}
    assert HELPER not in host.objects and host.objects[SOURCE]["state"]["Running"]


def test_removed_helper_with_lost_reply_can_be_reconciled(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = host.capture()

    def lose_rm(argv: list[str], deadline: float, data: bytes = b"") -> bytes:
        result = host.run(argv, deadline, data)
        if argv[2:] == ["rm", HELPER]:
            raise TimeoutError("lost removal reply")
        return result

    monkeypatch.setattr(adapter, "_run", lose_rm)
    with pytest.raises(TimeoutError, match="removal reply"):
        host.restore(captured)
    assert HELPER not in host.objects
    assert host.call("discard") == {"contained": True}
    assert not host.objects[TARGET]["state"]["Running"]


def test_lost_target_start_reply_fences_unknown_generation(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = host.capture()

    def lose_start(argv: list[str], deadline: float, data: bytes = b"") -> bytes:
        result = host.run(argv, deadline, data)
        if argv[2:] == ["start", TARGET]:
            raise TimeoutError("lost start reply")
        return result

    monkeypatch.setattr(adapter, "_run", lose_start)
    with pytest.raises(TimeoutError, match="start reply"):
        host.restore(captured)
    with pytest.raises(ValueError, match="process identity"):
        host.call("discard")
    assert host.objects[TARGET]["state"]["Running"] and ["kill", TARGET] not in host.calls
    host.objects[TARGET]["state"].update(Status="exited", Running=False, Pid=0)
    assert host.call("discard") == {"contained": True}


def test_helper_preserves_fractional_execution_budget(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the integer timeout from shortening the host driver's absolute deadline."""
    host.call("bind_source", source=SOURCE)
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now)

    def check_budget(argv: list[str], request: dict) -> subprocess.CompletedProcess:
        """Check the exact wire values consumed by the Go deadline binder."""
        assert request["deadline_monotonic"] == now + 1.75
        assert request["timeout_seconds"] == 2
        reply = host.run(argv, now + 3.75, json.dumps(request).encode())
        return subprocess.CompletedProcess(argv, 0, reply)

    use_docker_cli(host, monkeypatch, check_budget)
    host.call(
        "capture", budget=3.75, source=SOURCE, identity=IDENTITY, status_headers=status_headers()
    )


@pytest.mark.parametrize("stage", ["inspect", "before-create", "after-create"])
def test_helper_refuses_insufficient_budget(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Keep the reply window available even if creating the helper takes too long."""
    if stage != "inspect":
        host.call("bind_source", source=SOURCE)
        host.calls.clear()
    remaining = adapter._remaining
    budget = 0.25 if stage == "inspect" else 2.75
    monkeypatch.setattr(
        adapter,
        "_remaining",
        lambda deadline: (
            budget if stage == "before-create" or HELPER in host.objects else remaining(deadline)
        ),
    )
    with pytest.raises(ValueError, match="Insufficient Snapshot budget"):
        if stage == "inspect":
            host.call("bind_source", source=SOURCE)
        else:
            host.call("capture", source=SOURCE, identity=IDENTITY, status_headers=status_headers())
    assert any(cmd[0] == "create" for cmd in host.calls) == (stage != "before-create")
    assert not any(cmd[0] == "start" for cmd in host.calls)
    assert HELPER not in host.objects and host.objects[SOURCE]["state"]["Running"]
    assert not (host.cfg.root / "warp-state" / TEMPLATE / "helper-pending").exists()


def test_target_create_and_remove_with_lost_replies(
    host: ExternalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = host.capture()

    def lose_reply(argv: list[str], deadline: float, data: bytes = b"") -> bytes:
        result = host.run(argv, deadline, data)
        if argv[2] == "create" or argv[2:] == ["rm", TARGET]:
            raise TimeoutError("lost daemon reply")
        return result

    monkeypatch.setattr(adapter, "_run", lose_reply)
    with pytest.raises(TimeoutError, match="daemon reply"):
        host.restore(captured)
    directory = host.cfg.root / "warp-state" / ATTEMPT
    target = host.objects.pop(TARGET)
    with pytest.raises(ValueError, match="create outcome unknown"):
        host.call("discard")
    host.objects[TARGET] = target
    mount = target["host"]["Mounts"][0]
    expected = mount["Source"]
    mount["Source"] = "/other/deployment"
    with pytest.raises(ValueError, match="unverified target"):
        host.call("discard")
    assert not (directory / "target.json").exists()
    mount["Source"] = expected
    with pytest.raises(TimeoutError, match="daemon reply"):
        host.call("discard")
    assert TARGET not in host.objects and not (directory / "discarded.json").exists()
    assert host.call("discard") == {"contained": True}
    assert host.call("discard") == {"contained": True}


def test_discard_matches_process_without_workload_exec(host: ExternalHost) -> None:
    host.restore(host.capture())
    host.calls.clear()
    state = host.objects[TARGET]["state"]
    started = state["StartedAt"]
    state["StartedAt"] = "restarted"
    with pytest.raises(ValueError, match="replacement process"):
        host.call("discard")
    assert state["Running"]
    state["StartedAt"] = started
    assert host.call("discard") == {"contained": True}
    assert not state["Running"] and not any(cmd[0] == "exec" for cmd in host.calls)


def test_refuses_arbitrary_target_and_input_before_docker(host: ExternalHost) -> None:
    with pytest.raises(ValueError, match="digest"):
        host.call("bind_source", source="tcp://remote:2375")
    with pytest.raises(ValueError, match="fields"):
        host.call("bind_source", source=SOURCE, containerd_socket="/tmp/containerd.sock")
    assert not host.calls


def test_custom_storage_requires_real_device_bytes(host: ExternalHost) -> None:
    host.capture()
    path = host.artifact / "manifest.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["cudaRestore"]["customStorage"] = True
    path.write_text(yaml.safe_dump(manifest))
    device = host.artifact / "device-0.bin"
    device.touch()
    args = (host.cfg, TEMPLATE, SOURCE, IMAGE, time.monotonic() + 10)
    with pytest.raises(ValueError, match="GPU CustomStorage"):
        adapter._artifact(*args)
    device.write_bytes(b"stored GPU bytes")
    original = adapter._artifact(*args)
    device.write_bytes(b"different GPU bytes")
    assert adapter._artifact(*args) != original


def test_socket_must_belong_to_restored_tree(tmp_path: Path) -> None:
    net = tmp_path / "net"
    net.mkdir()
    row = "0: 0100007F:1F40 00000000:0000 0A 0:0 0:0 0 0 0 231\n"
    (net / "tcp").write_text("header\n" + row)
    for pid, ppid in [(1, 0), (2, 1), (3, 2)]:
        task = tmp_path / str(pid)
        (task / "fd").mkdir(parents=True)
        (task / "stat").write_text(f"{pid} (worker (GPU)) S {ppid} 0 0")
    (tmp_path / "3/fd/5").symlink_to("socket:[231]")
    verify_listener(tmp_path, 8000, 2)
    (tmp_path / "1/fd/6").symlink_to("socket:[231]")
    with pytest.raises(ValueError, match="not owned"):
        verify_listener(tmp_path, 8000, 2)
    (net / "tcp").write_text("header\n" + row.replace("0100007F", "00000000"))
    with pytest.raises(ValueError, match="loopback"):
        verify_listener(tmp_path, 8000, None)
