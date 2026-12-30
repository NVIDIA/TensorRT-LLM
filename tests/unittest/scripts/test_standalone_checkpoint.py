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
"""Standalone checkpoint transactions against a simulated host adapter and engine."""

import importlib
import json
import os
import re
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from textwrap import dedent
from types import ModuleType
from unittest.mock import ANY, Mock, call

import pytest

pytestmark = pytest.mark.cpu_only

TEMPLATE = "a" * 32
SOURCE = "b" * 64
TARGETS = ("1" * 64, "2" * 64)
DIGEST = "c" * 64
PROBE = {"prompt_token_ids": [17], "expected_token_ids": [23, 29]}
IDENTITY = {
    "template_id": TEMPLATE,
    "source_session_id": "source-session",
    "profile_digest": "d" * 64,
    "cohort_digest": "e" * 64,
}
ADAPTER = Path("/operator/checkpoint-adapter")
KEY = "test-engine-credential"
BUDGET = 120.0


@pytest.fixture
def coordinator(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    directory = Path(__file__).resolve().parents[3] / "examples/serve/checkpoint"
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("coordinator")


@pytest.fixture
def peers(coordinator: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Mock:
    peers = Mock()
    for name in ("SLURM_JOB_ID", "KUBERNETES_SERVICE_HOST"):
        monkeypatch.delenv(name, raising=False)

    def prepare(
        template: str,
        budget: float,
        probe: dict,
        *,
        before_dispatch: Callable[[], None],
        on_send: Callable[[], None],
    ) -> dict:
        before_dispatch()
        on_send()
        return peers.engine.return_value.prepare.return_value

    peers.engine.return_value.prepare.side_effect = prepare
    peers.engine.return_value.prepare.return_value = {
        **IDENTITY,
        "remaining_seconds": 60.0,
        "capture_deadline": time.monotonic() + 60,
    }
    peers.engine.return_value.validate_and_activate.return_value = None
    peers.engine.return_value.status_headers.return_value = {"signed": "status"}
    monkeypatch.setattr(coordinator, "EngineClient", peers.engine)
    peers.bind_source.return_value = {"source": SOURCE, "control_port": 1234}
    peers.discard.return_value = {"contained": True}
    peers.publish.side_effect = lambda attempt, target, **proof: {
        "target": target,
        "published": True,
    }
    peers.retire_preflight.return_value = {"preflight_retired": True}

    def snapshot(action: str, attempt: str, container: str, **facts: object) -> dict:
        return {
            "snapshot_revision": coordinator.SNAPSHOT_REVISION,
            "operation": action,
            "attempt": attempt,
            "artifact": TEMPLATE,
            "container": container,
            "status": "PASS",
            **facts,
        }

    def captured(attempt: str, **fields: object) -> dict:
        return {
            "source": SOURCE,
            "identity": IDENTITY,
            "artifact_digest": DIGEST,
            "source_terminated": True,
            "snapshot": snapshot("capture", attempt, SOURCE, source_terminated=True),
        }

    targets = iter(TARGETS)

    def restored(attempt: str, **fields: object) -> dict:
        target = next(targets)
        return {
            "source": SOURCE,
            "identity": IDENTITY,
            "artifact_digest": DIGEST,
            "target": target,
            "control_port": 4321,
            "isolated": True,
            "authority_established": True,
            "host_result_id": attempt,
            "snapshot": snapshot("restore", attempt, target, memory_ready=True, restored_pid=123),
        }

    peers.capture.side_effect = captured
    peers.restore.side_effect = restored

    def run(
        argv: list[Path],
        *,
        input: bytes,
        stdout: int,
        env: dict,
        timeout: float,
        check: bool,
        start_new_session: bool,
    ) -> subprocess.CompletedProcess:
        request = json.loads(input)
        bundled = argv != [ADAPTER]
        if bundled:
            assert argv == coordinator.Host().command
        assert stdout == subprocess.PIPE and check
        assert start_new_session
        assert env == {"PATH": os.defpath}
        assert KEY.encode() not in input
        assert set(request) == {
            "version",
            "action",
            "attempt",
            "template",
            "deadline_monotonic",
            "input",
        }
        assert request["version"] == 1 and request["template"] == TEMPLATE
        assert 0 < timeout <= BUDGET and request["deadline_monotonic"] > 0
        action = request["action"]
        assert action in {
            "bind_source",
            "capture",
            "restore",
            "publish",
            "discard",
            "retire_preflight",
        }
        result = getattr(peers, action)(request["attempt"], **request["input"])
        if bundled and action in ("bind_source", "restore"):
            result = {
                **result,
                "control_container": result["source" if action == "bind_source" else "target"],
            }
        receipt = {k: request[k] for k in ("version", "action", "attempt", "template")}
        receipt.update(status="succeeded", result=result)
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(receipt).encode())

    monkeypatch.setattr(coordinator.subprocess, "run", run)
    return peers


@pytest.fixture
def capture(coordinator: ModuleType, tmp_path: Path, peers: Mock) -> Callable[[], None]:
    return partial(
        coordinator.capture,
        tmp_path,
        TEMPLATE,
        SOURCE,
        PROBE,
        coordinator.Host(ADAPTER),
        KEY,
        BUDGET,
    )


@pytest.fixture
def restore(coordinator: ModuleType, tmp_path: Path, peers: Mock) -> Callable[[], str]:
    return partial(coordinator.restore, tmp_path, TEMPLATE, coordinator.Host(ADAPTER), KEY, BUDGET)


def test_capture_then_two_distinct_restores(capture, restore, peers: Mock, tmp_path: Path) -> None:
    capture()
    manifest = tmp_path / TEMPLATE / "manifest.json"
    assert not (manifest.parent / "pending-capture.json").exists()
    assert json.loads(manifest.read_bytes()) == {
        "version": 1,
        "source": SOURCE,
        "identity": IDENTITY,
        "artifact_digest": DIGEST,
        "probe": PROBE,
    }
    assert peers.mock_calls == [
        call.bind_source(TEMPLATE, source=SOURCE),
        call.engine(1234, KEY),
        call.engine().prepare(TEMPLATE, ANY, PROBE, before_dispatch=ANY, on_send=ANY),
        call.capture(TEMPLATE, source=SOURCE, identity=IDENTITY),
    ]
    sessions = {TEMPLATE, IDENTITY["source_session_id"]}
    for expected_target in TARGETS:
        peers.reset_mock()
        target = restore()
        session = peers.restore.call_args.args[0]
        assert session not in sessions
        sessions.add(session)
        assert target == expected_target
        assert peers.mock_calls == [
            call.restore(session, source=SOURCE, identity=IDENTITY, artifact_digest=DIGEST),
            call.engine(4321, KEY),
            call.engine().validate_and_activate(IDENTITY, session, session, PROBE, ANY),
            call.publish(session, target=target),
        ]


def test_bundled_backend_does_not_need_an_external_executable(
    coordinator: ModuleType, tmp_path: Path
) -> None:
    host = coordinator.Host()
    assert host.command[3:] == [
        Path(coordinator.__file__).with_name("docker_adapter.py"),
        "--deployment",
        coordinator.DEFAULT_DEPLOYMENT,
    ]
    config = tmp_path / "deployment.json"
    assert coordinator.Host(deployment=config).command[-1] == config
    with pytest.raises(ValueError, match="not both"):
        coordinator.Host(ADAPTER, deployment=config)
    with pytest.raises(ValueError, match="absolute"):
        coordinator.Host(deployment=Path("relative.json"))


@pytest.mark.parametrize(
    "gate",
    [
        "no-journal",
        "no-intent",
        "no-published",
        "no-ack",
        "wrong-attempt",
        "unconfirmed",
        "wrong-container",
        "ok",
    ],
)
def test_fresh_request_requires_all_publication_records(
    coordinator: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate: str
) -> None:
    attempt, target = "1" * 32, TARGETS[0]
    journal = tmp_path / TEMPLATE / attempt
    (tmp_path / TEMPLATE).mkdir(mode=0o700)
    journal.mkdir(mode=0o700)
    if gate != "no-journal":
        if gate != "no-intent":
            coordinator._save(journal / "publishing.json", {"target": target})
        if gate != "no-published":
            coordinator._save(journal / "published.json", {"target": target})
        if gate != "no-ack":
            coordinator._save(
                journal / "publication-acknowledged.json",
                {"attempt": TEMPLATE if gate == "wrong-attempt" else attempt, "target": target},
            )
    host = Mock(bundled=True)
    host.call.return_value = {
        "published": gate != "unconfirmed",
        "target": target,
        "control_port": 8000,
        "control_container": SOURCE if gate == "wrong-container" else target,
    }
    request = Mock(return_value=[31, 32])
    monkeypatch.setattr(coordinator, "generate_tokens", request)
    args = (tmp_path, TEMPLATE, target, host, "Qwen3", [7], 2, BUDGET)
    if gate == "ok":
        assert coordinator.generate(*args) == [31, 32]
        request.assert_called_once_with(target, 8000, "Qwen3", [7], 2, ANY)
    else:
        with pytest.raises((ValueError, RuntimeError)):
            coordinator.generate(*args)
        request.assert_not_called()
    if gate in ("no-journal", "no-intent", "no-published", "no-ack", "wrong-attempt"):
        host.call.assert_not_called()
    else:
        host.call.assert_called_once_with("resolve", attempt, TEMPLATE, ANY, target=target)


def test_bundled_engine_channel_uses_only_the_verified_container(
    coordinator: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = Mock()
    monkeypatch.setattr(coordinator, "EngineClient", engine)
    host = coordinator.Host()
    for invalid in ({}, {"control_container": TARGETS[0]}):
        with pytest.raises(RuntimeError, match="owned container"):
            host.engine({"control_port": 8000, **invalid}, SOURCE, KEY)
    engine.assert_not_called()
    host.engine({"control_port": 8000, "control_container": SOURCE}, SOURCE, KEY)
    engine.assert_called_once_with(8000, KEY, container=SOURCE)


def test_missing_deployment_rejects_capture_before_source_mutation(
    coordinator: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Execute the shipped adapter process; no site driver or GPU is required for preflight."""
    for key in ("SLURM_JOB_ID", "KUBERNETES_SERVICE_HOST"):
        monkeypatch.delenv(key, raising=False)
    engine = Mock()
    monkeypatch.setattr(coordinator, "EngineClient", engine)
    missing = tmp_path / "deployment.json"
    with pytest.raises(subprocess.CalledProcessError):
        coordinator.capture(
            tmp_path, TEMPLATE, SOURCE, PROBE, coordinator.Host(deployment=missing), KEY, BUDGET
        )
    engine.assert_not_called()
    assert not (tmp_path / TEMPLATE).exists()
    assert str(missing) in capfd.readouterr().err


@pytest.mark.parametrize(
    "fault", ["stale-snapshot", "driver-not-terminated", "source-not-terminated"]
)
def test_failed_capture_never_commits_manifest(
    capture, restore, peers: Mock, tmp_path: Path, fault: str
) -> None:
    result = peers.capture.side_effect(TEMPLATE)
    if fault == "stale-snapshot":
        result["snapshot"]["attempt"] = "0" * 32
    elif fault == "driver-not-terminated":
        result["snapshot"]["source_terminated"] = False
    else:
        result["source_terminated"] = False
    peers.capture.side_effect = None
    peers.capture.return_value = result
    with pytest.raises(RuntimeError):
        capture()
    peers.discard.assert_called_once_with(TEMPLATE)
    assert not (tmp_path / TEMPLATE / "manifest.json").exists()
    peers.reset_mock()
    with pytest.raises(FileNotFoundError):
        restore()
    with pytest.raises(FileExistsError):
        capture()
    assert not peers.mock_calls


def test_duplicate_capture_and_stale_manifest(
    capture, restore, peers: Mock, tmp_path: Path
) -> None:
    capture()
    peers.reset_mock()
    path = tmp_path / TEMPLATE / "manifest.json"
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        capture()
    assert path.read_bytes() == original
    manifest = json.loads(original)
    manifest["identity"]["template_id"] = "0" * 32
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        restore()
    assert not peers.mock_calls


def test_elapsed_capture_deadline_prevents_host_capture(
    capture, peers: Mock, tmp_path: Path
) -> None:
    prepare = peers.engine.return_value.prepare
    prepare.return_value["capture_deadline"] = time.monotonic() - 1
    assert prepare.return_value["remaining_seconds"] > 0
    with pytest.raises(TimeoutError):
        capture()
    prepare.assert_called_once_with(TEMPLATE, ANY, PROBE, before_dispatch=ANY, on_send=ANY)
    peers.capture.assert_not_called()
    peers.discard.assert_called_once_with(TEMPLATE)
    assert not (tmp_path / TEMPLATE / "manifest.json").exists()


@pytest.mark.parametrize(
    "fault", ["preflight-get-failed", "deadline-after-journal", "prepare-reply-lost"]
)
def test_prepare_failure_does_not_discard_unconfirmed_source(
    capture, peers: Mock, tmp_path: Path, fault: str
) -> None:
    directory = tmp_path / TEMPLATE
    pending = directory / "pending-capture.json"

    def fail_prepare(
        template: str,
        budget: float,
        probe: dict,
        *,
        before_dispatch: Callable[[], None],
        on_send: Callable[[], None],
    ) -> None:
        assert not directory.exists()
        if fault == "preflight-get-failed":
            raise ConnectionError("preflight GET failed")
        before_dispatch()
        assert pending.is_file()
        if fault == "deadline-after-journal":
            raise TimeoutError("preparation deadline expired before send")
        on_send()
        raise TimeoutError("prepare reply lost")

    peers.engine.return_value.prepare.side_effect = fail_prepare
    with pytest.raises(ConnectionError if fault == "preflight-get-failed" else TimeoutError):
        capture()
    expected = [
        call.bind_source(TEMPLATE, source=SOURCE),
        call.engine(1234, KEY),
        call.engine().prepare(TEMPLATE, ANY, PROBE, before_dispatch=ANY, on_send=ANY),
    ]
    if fault != "preflight-get-failed":
        assert pending.is_file()
        assert (directory / "prepare-not-sent.json").exists() == (fault == "deadline-after-journal")
        assert not (directory / "manifest.json").exists()
    else:
        assert not directory.exists()
    assert peers.mock_calls == expected


@pytest.mark.parametrize("stop", ["custom_preflight", "custom_prepare", "custom_capture"])
def test_custom_capture_process_death(coordinator: ModuleType, tmp_path: Path, stop: str) -> None:
    # Exit at a durable claim without running capture's finally or unlocking in Python.
    child = dedent("""
        import os, sys
        from pathlib import Path
        from unittest.mock import Mock
        sys.path.insert(0, sys.argv[1])
        from coordinator import capture, _transaction
        state, stop, template, source = Path(sys.argv[2]), *sys.argv[3:]
        host = Mock(bundled=False)
        host.call.return_value = {"source": source}
        def prepare(*args, before_dispatch, on_send):
            before_dispatch()
            on_send()
            return {"capture_deadline": 1.0}
        host.engine.return_value.prepare.side_effect = prepare
        with _transaction(state, state, template, "capture", 20, bundled=False) as save:
            def claim(attempt, phase):
                save(attempt, phase)
                if phase == stop:
                    os._exit(77)
            capture(state, template, source, {"prompt_token_ids":[1], "expected_token_ids":[2,3]},
                    host, "test", 20, claim=claim)
    """)
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            child,
            str(Path(coordinator.__file__).parent),
            str(tmp_path),
            stop,
            TEMPLATE,
            SOURCE,
        ],
        timeout=10,
        check=False,
    )
    assert proc.returncode == 77
    pending = tmp_path / "pending-operation.json"
    assert json.loads(pending.read_bytes())["command"] == stop
    assert not (tmp_path / TEMPLATE / "prepare-not-sent.json").exists()
    host = Mock(bundled=False)
    host.call.return_value = {"contained": True}
    txn = partial(coordinator._transaction, tmp_path, tmp_path, TEMPLATE, bundled=False)
    if stop == "custom_prepare":
        with pytest.raises(RuntimeError, match="outcome unconfirmed"), txn("reconcile", BUDGET):
            coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
        assert pending.is_file()
    else:
        with txn("reconcile", BUDGET):
            coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
        assert not pending.exists()
    if stop == "custom_capture":
        host.call.assert_called_once_with("discard", TEMPLATE, TEMPLATE, ANY)
    else:
        host.call.assert_not_called()


@pytest.mark.parametrize("command,budget", [("capture", 3.1), ("restore", 3.0)])
def test_short_initial_budget_does_not_claim_deployment(
    coordinator: ModuleType, tmp_path: Path, command: str, budget: float
) -> None:
    """Reject an impossible bundled budget without consuming a source or restore attempt."""
    txn = partial(coordinator._transaction, tmp_path, tmp_path, TEMPLATE, command, bundled=True)
    with pytest.raises(ValueError, match="Insufficient Snapshot budget"), txn(budget):
        pytest.fail("started an operation with insufficient budget")
    assert not (tmp_path / "pending-operation.json").exists()
    with txn(BUDGET):
        pass


@pytest.mark.parametrize("case", ["bundled", "bundled-short", "custom", "custom-claim-sync-error"])
def test_cli_capture_claim_when_prepare_was_never_sent(
    coordinator, peers, tmp_path, monkeypatch, case
) -> None:
    bundled = case.startswith("bundled")
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps(PROBE))
    argv = [
        "coordinator",
        "--state",
        str(tmp_path),
        "--template",
        TEMPLATE,
        "--budget",
        str(BUDGET),
    ]
    if bundled:
        monkeypatch.setattr(
            importlib.import_module("deployment"),
            "load_deployment",
            Mock(return_value=Mock(root=tmp_path)),
        )
    else:
        argv += ["--host-adapter", str(ADAPTER)]
    monkeypatch.setattr(sys, "argv", [*argv, "capture", "--source", SOURCE, "--probe", str(probe)])
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", KEY)
    pending = tmp_path / "pending-operation.json"
    save = coordinator._save

    def save_then_fail(path, record, **kwargs):
        save(path, record, **kwargs)
        if case == "custom-claim-sync-error" and path == pending:
            raise OSError("claim sync failed")

    def prepare(*args, before_dispatch, on_send):
        before_dispatch()
        if case == "bundled-short":
            monkeypatch.setattr(coordinator, "_remaining", lambda deadline: 2.75)
            on_send()
            pytest.fail("prepared a source without enough budget for the bundled helper")
        raise TimeoutError("prepare not sent")

    peers.engine.return_value.prepare.side_effect = prepare
    with monkeypatch.context() as patch:
        patch.setattr(coordinator, "_save", save_then_fail)
        with pytest.raises(
            OSError,
            match="claim sync failed" if case == "custom-claim-sync-error" else "prepare not sent",
        ):
            coordinator.main()
    receipt = tmp_path / TEMPLATE / "prepare-not-sent.json"
    assert json.loads(receipt.read_bytes()) == {"attempt": TEMPLATE}
    peers.capture.assert_not_called()
    peers.discard.assert_not_called()
    if case != "custom":
        assert pending.is_file()
        peers.reset_mock()
        monkeypatch.setattr(sys, "argv", [*argv, "reconcile"])
        coordinator.main()
        assert peers.mock_calls == ([call.retire_preflight(TEMPLATE)] if bundled else [])
    assert not pending.exists()
    assert receipt.is_file()
    peers.reset_mock()
    monkeypatch.setattr(sys, "argv", [*argv, "capture", "--source", SOURCE, "--probe", str(probe)])
    with pytest.raises(FileExistsError):
        coordinator.main()
    assert not peers.mock_calls


def test_uncertain_manifest_save_blocks_restore(
    coordinator: ModuleType,
    capture,
    restore,
    peers: Mock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = tmp_path / TEMPLATE
    manifest = directory / "manifest.json"
    pending = directory / "pending-capture.json"
    save = coordinator._save

    def save_then_fail(path: Path, record: dict, **kwargs) -> None:
        save(path, record, **kwargs)
        if path == manifest:
            assert pending.is_file()
            raise OSError("manifest save unconfirmed")

    with monkeypatch.context() as patch:
        patch.setattr(coordinator, "_save", save_then_fail)
        with pytest.raises(OSError, match="manifest save unconfirmed"):
            capture()
    assert json.loads(manifest.read_bytes())["artifact_digest"] == DIGEST
    assert pending.is_file()
    peers.reset_mock()
    with pytest.raises(RuntimeError, match="publication is unconfirmed"):
        restore()
    assert not peers.mock_calls


@pytest.mark.parametrize(
    "fault",
    [
        "stale-snapshot",
        "bare-snapshot",
        "wrong-host-result",
        "isolated",
        "authority_established",
        "timeout",
    ],
)
def test_host_failure_never_activates(capture, restore, peers: Mock, fault: str) -> None:
    capture()
    peers.reset_mock()
    restored = peers.restore.side_effect

    def faulty(attempt: str, **fields: object) -> dict:
        result = restored(attempt, **fields)
        if fault == "bare-snapshot":
            return result["snapshot"]
        if fault == "stale-snapshot":
            result["snapshot"]["attempt"] = TEMPLATE
        elif fault == "wrong-host-result":
            result["host_result_id"] = TEMPLATE
        elif fault in ("isolated", "authority_established"):
            result[fault] = False
        else:
            raise TimeoutError("restore reply lost")
        return result

    peers.restore.side_effect = faulty
    with pytest.raises(TimeoutError if fault == "timeout" else RuntimeError):
        restore()
    attempt = peers.restore.call_args.args[0]
    assert peers.mock_calls == [
        call.restore(attempt, source=SOURCE, identity=IDENTITY, artifact_digest=DIGEST),
        call.discard(attempt),
    ]


@pytest.mark.parametrize("contained", [True, False])
def test_validation_failure_never_publishes(capture, restore, peers: Mock, contained: bool) -> None:
    capture()
    peers.reset_mock()
    validate = peers.engine.return_value.validate_and_activate
    validate.side_effect = RuntimeError("token mismatch")
    peers.discard.return_value = {"contained": contained}
    with pytest.raises(RuntimeError, match="token mismatch"):
        restore()
    attempt = peers.restore.call_args.args[0]
    validate.assert_called_once_with(IDENTITY, attempt, attempt, PROBE, ANY)
    peers.discard.assert_called_once_with(attempt)
    peers.publish.assert_not_called()
    peers.reset_mock()
    if not contained:
        with pytest.raises(FileExistsError):
            restore()
        assert not peers.mock_calls
    else:
        validate.side_effect = None
        assert restore() == TARGETS[1]


def test_lost_publish_reply_blocks_another_attempt(
    capture, restore, peers: Mock, tmp_path: Path
) -> None:
    capture()
    peers.reset_mock()
    peers.publish.side_effect = TimeoutError("publish reply lost")
    with pytest.raises(TimeoutError, match="publish reply lost"):
        restore()
    attempt = peers.restore.call_args.args[0]
    peers.publish.assert_called_once_with(attempt, target=TARGETS[0])
    peers.discard.assert_not_called()
    assert (
        json.loads((tmp_path / TEMPLATE / "active-restore.json").read_bytes())["attempt"] == attempt
    )
    peers.reset_mock()
    with pytest.raises(FileExistsError):
        restore()
    assert not peers.mock_calls


def test_sigint_during_restore_keeps_deployment_fenced(
    capture: Callable[[], None],
    coordinator: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interrupt a real coordinator after dispatch but before a restore receipt."""
    capture()
    adapter = tmp_path / "adapter"
    adapter.write_text(
        f"#!{sys.executable} -I\n"
        + dedent("""\
            import json, signal, sys
            request = json.load(sys.stdin)
            if request["action"] != "restore":
                sys.exit(1)  # No proof of containment on discard.
            signal.alarm(20)
            print("Adapter diagnostic", file=sys.stderr)
            print("restore-attempt=" + request["attempt"], file=sys.stderr, flush=True)
            signal.pause()
            """),
        encoding="utf-8",
    )
    adapter.chmod(0o700)
    cli = [coordinator.__file__, "--state", str(tmp_path), "--host-adapter", str(adapter)]
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", KEY)
    with subprocess.Popen(
        [sys.executable, *cli, "--template", TEMPLATE, "restore"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as proc:
        try:
            assert proc.stderr is not None
            # A diagnostic and the marker can arrive in one read or across several reads.
            dispatched = re.compile(rb"^restore-attempt=([0-9a-f]{32})\n", re.MULTILINE)
            deadline = time.monotonic() + 10
            diagnostics = b""
            while (marker := dispatched.search(diagnostics)) is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([proc.stderr], [], [], remaining)[0]:
                    pytest.fail(f"Timed out waiting for restore dispatch: {diagnostics!r}")
                chunk = os.read(proc.stderr.fileno(), 4096)
                if not chunk:
                    pytest.fail(f"stderr closed before restore dispatch: {diagnostics!r}")
                diagnostics = diagnostics[-4096:] + chunk
            attempt = marker[1].decode("ascii")
            active = tmp_path / TEMPLATE / "active-restore.json"
            assert json.loads(active.read_bytes()) == {"attempt": attempt}
            proc.send_signal(signal.SIGINT)
            stdout, stderr = proc.communicate(timeout=10)
        finally:
            proc.kill()
    assert proc.returncode != 0 and stdout == b"", stderr
    journal = active.parent / attempt
    assert not (journal / "publishing.json").exists()
    assert not (journal / "published.json").exists()
    assert not (journal / "publication-acknowledged.json").exists()
    assert json.loads(active.read_bytes()) == {"attempt": attempt}
    pending = tmp_path / "pending-operation.json"
    assert json.loads(pending.read_bytes())["attempt"] == attempt
    monkeypatch.setattr(sys, "argv", [*cli, "--template", "e" * 32, "restore"])
    with pytest.raises(RuntimeError, match="Unconfirmed deployment operation"):
        coordinator.main()
    assert json.loads(pending.read_bytes())["attempt"] == attempt


@pytest.mark.parametrize("marker", ["SLURM_JOB_ID", "KUBERNETES_SERVICE_HOST"])
def test_bundled_host_refuses_managed_environment_before_dispatch(
    coordinator, tmp_path, monkeypatch, marker
):
    monkeypatch.setenv(marker, "set")
    run = Mock()
    monkeypatch.setattr(coordinator.subprocess, "run", run)
    with pytest.raises(ValueError, match="standalone host"):
        coordinator.Host().call("bind_source", TEMPLATE, TEMPLATE, time.monotonic() + BUDGET)
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps(PROBE))
    monkeypatch.setattr(
        importlib.import_module("deployment"),
        "load_deployment",
        Mock(return_value=Mock(root=tmp_path)),
    )
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", KEY)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coordinator",
            "--state",
            str(tmp_path),
            "--template",
            TEMPLATE,
            "capture",
            "--source",
            SOURCE,
            "--probe",
            str(probe),
        ],
    )
    with pytest.raises(ValueError, match="standalone host"):
        coordinator.main()
    assert not (tmp_path / "pending-operation.json").exists()
    assert not (tmp_path / TEMPLATE).exists()
    run.assert_not_called()


@pytest.mark.parametrize("command,attempt", [("capture", TEMPLATE), ("restore", "f" * 32)])
def test_reconcile_does_not_assume_missing_journal_means_no_dispatch(
    coordinator, tmp_path, command, attempt
):
    txn = partial(coordinator._transaction, tmp_path, tmp_path, TEMPLATE, bundled=True)
    with pytest.raises(TimeoutError), txn(command, BUDGET) as claim:
        claim(attempt, command)
        raise TimeoutError("no local journal")
    host = Mock(bundled=True)
    with pytest.raises(RuntimeError, match="journal is missing"), txn("reconcile", BUDGET):
        coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
    assert (tmp_path / "pending-operation.json").is_file()
    host.call.assert_not_called()


@pytest.mark.parametrize("stop", ["after-claim", "before-promotion", "after-promotion"])
def test_reconcile_restore_claim_at_dispatch_boundary(
    coordinator, tmp_path, capture, restore, peers, stop
):
    capture()
    txn = partial(coordinator._transaction, tmp_path, tmp_path, TEMPLATE, bundled=False)
    with pytest.raises(InterruptedError), txn("restore", BUDGET) as claim:

        def interrupt(attempt: str, phase: str) -> None:
            if stop == "before-promotion" and phase == "restore":
                raise InterruptedError
            claim(attempt, phase)
            if stop == "after-claim" or phase == "restore":
                raise InterruptedError

        restore(claim=interrupt)
    peers.restore.assert_not_called()
    host = Mock(bundled=False)
    host.call.return_value = {"contained": True}
    record = tmp_path / "pending-operation.json"
    attempt = json.loads(record.read_bytes())["attempt"]
    with txn("reconcile", BUDGET):
        outcome = coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
    if stop == "after-promotion":
        assert outcome == "contained"
        host.call.assert_called_once_with("discard", attempt, TEMPLATE, ANY)
    else:
        assert outcome == "restore not dispatched"
        host.call.assert_not_called()
    assert not record.exists()
    assert not (tmp_path / TEMPLATE / "active-restore.json").exists()
    assert restore() == TARGETS[0]


def test_bundled_failure_does_not_start_cleanup_without_operator(coordinator):
    host = Mock(bundled=True)
    assert not coordinator._contain(host, TEMPLATE, TEMPLATE)
    host.call.assert_not_called()


def test_deployment_lock_precedes_preflight_and_spans_state_roots(coordinator, tmp_path):
    other = tmp_path / "other"
    other.mkdir(mode=0o700)
    txn = partial(coordinator._transaction, bundled=True)
    with txn(tmp_path, tmp_path, TEMPLATE, "capture", BUDGET):
        for command in ("capture", "restore", "generate", "reconcile"):
            with (
                pytest.raises(RuntimeError, match="busy"),
                txn(tmp_path, other, "e" * 32, command, BUDGET),
            ):
                pytest.fail("contending command reached preflight")
    assert list(other.iterdir()) == []


def test_reconcile_capture_needs_confirmed_containment(coordinator, tmp_path, capture, peers):
    txn = partial(coordinator._transaction, tmp_path, tmp_path, bundled=False)
    peers.capture.side_effect = TimeoutError("late hash")
    peers.discard.return_value = {"contained": False}
    with pytest.raises(TimeoutError), txn(TEMPLATE, "capture", BUDGET) as claim:
        capture(claim=claim)
    marker = tmp_path / "pending-operation.json"
    assert marker.exists()
    assert not (tmp_path / TEMPLATE / "manifest.json").exists()
    with (
        pytest.raises(RuntimeError, match="another state root or template"),
        txn("1" * 32, "reconcile", BUDGET),
    ):
        coordinator._reconcile(tmp_path, tmp_path, "1" * 32, BUDGET, coordinator.Host(ADAPTER))
    with pytest.raises(RuntimeError, match="Unconfirmed"), txn("1" * 32, "capture", BUDGET):
        pytest.fail("different template bypassed an uncertain deployment")
    host = coordinator.Host(ADAPTER)
    with pytest.raises(RuntimeError, match="containment"), txn(TEMPLATE, "reconcile", BUDGET):
        coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
    assert marker.exists()
    peers.discard.return_value = {"contained": True}
    with txn(TEMPLATE, "reconcile", BUDGET):
        assert coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host) == "contained"
    assert not marker.exists()
    assert (tmp_path / TEMPLATE / "pending-capture.json").exists()


@pytest.mark.parametrize(
    "case", ["custom-uncertain", "bundled-published", "bundled-not-ready", "legacy-shared-root"]
)
def test_reconcile_cannot_adopt_a_host_only_publish(coordinator, tmp_path, capture, peers, case):
    capture()
    bundled = case != "custom-uncertain"
    host = coordinator.Host(None if bundled else ADAPTER)
    error = (
        RuntimeError("/ready failed")
        if case == "bundled-not-ready"
        else TimeoutError("lost publish receipt")
    )
    peers.publish.side_effect = error
    txn = partial(coordinator._transaction, tmp_path, tmp_path, TEMPLATE, bundled=bundled)
    with pytest.raises(type(error), match=str(error)), txn("restore", BUDGET) as claim:
        coordinator.restore(tmp_path, TEMPLATE, host, KEY, BUDGET, claim=claim)
    attempt = peers.restore.call_args.args[0]
    journal = tmp_path / TEMPLATE / attempt
    assert json.loads((journal / "publishing.json").read_bytes()) == {"target": TARGETS[0]}
    peers.discard.assert_not_called()
    peers.reset_mock()

    def reconcile():
        with txn("reconcile", BUDGET):
            return coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)

    wrong_backend = Mock(bundled=not bundled)
    with pytest.raises(RuntimeError, match="backend that owns"), txn("reconcile", BUDGET):
        coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, wrong_backend)
    wrong_backend.call.assert_not_called()
    assert (tmp_path / "pending-operation.json").is_file()
    if case == "legacy-shared-root":
        claim_path = tmp_path / "pending-operation.json"
        old_claim = json.loads(claim_path.read_bytes())
        del old_claim["bundled"]
        claim_path.write_text(json.dumps(old_claim))
        (tmp_path / "deployment.json").touch()
        with pytest.raises(RuntimeError, match="original deadline"):
            reconcile()
        assert (tmp_path / TEMPLATE / "active-restore.json").is_file() and claim_path.is_file()
        assert not peers.mock_calls
        return
    if case == "bundled-not-ready":
        assert reconcile() == "contained"
        with pytest.raises(ValueError, match="No confirmed publication"):
            coordinator.generate(tmp_path, TEMPLATE, TARGETS[0], host, "model", [1], 1, BUDGET)
    else:
        if bundled:
            peers.discard.side_effect = RuntimeError("Cannot discard published target")
        with pytest.raises(
            RuntimeError,
            match="Cannot discard published target" if bundled else "original deadline",
        ):
            reconcile()
        with pytest.raises(RuntimeError, match="blocked"):
            coordinator.generate(
                tmp_path, TEMPLATE, TARGETS[0], coordinator.Host(), "model", [1], 1, BUDGET
            )
    assert peers.mock_calls == ([call.discard(attempt)] if bundled else [])
    assert (tmp_path / "pending-operation.json").exists() == (case != "bundled-not-ready")
    assert (tmp_path / TEMPLATE / "active-restore.json").exists() == (case != "bundled-not-ready")
    assert (journal / "contained.json").exists() == (case == "bundled-not-ready")
    assert not (journal / "published.json").exists()
    assert not (journal / "publication-acknowledged.json").exists()


@pytest.mark.parametrize(
    "bundled,records",
    [
        (True, "matching"),
        (True, "wrong-ack"),
        (True, "ack-only"),
        (False, "matching"),
        (False, "wrong-ack"),
    ],
)
def test_reconcile_interrupted_publication_cleanup_resolves_only(
    coordinator, tmp_path, capture, peers, monkeypatch, bundled, records
) -> None:
    capture()
    txn = partial(coordinator._transaction, tmp_path, tmp_path, TEMPLATE, bundled=bundled)
    active = tmp_path / TEMPLATE / "active-restore.json"
    unlink = Path.unlink

    def interrupt(path: Path, *, missing_ok: bool = False) -> None:
        if path == active:
            raise InterruptedError("cleanup interrupted")
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt)
        with (
            pytest.raises(InterruptedError, match="cleanup interrupted"),
            txn("restore", BUDGET) as claim,
        ):
            host = coordinator.Host(None if bundled else ADAPTER)
            coordinator.restore(tmp_path, TEMPLATE, host, KEY, BUDGET, claim=claim)
    target = TARGETS[0]
    attempt = json.loads(active.read_bytes())["attempt"]
    ack = active.parent / attempt / "publication-acknowledged.json"
    assert json.loads(ack.read_bytes()) == {"attempt": attempt, "target": target}
    peers.publish.assert_called_once_with(
        attempt, target=target, **({"status_headers": {"signed": "status"}} if bundled else {})
    )
    peers.discard.assert_not_called()
    host = Mock(bundled=bundled)
    if not bundled and records == "matching":
        with txn("reconcile", BUDGET):
            assert (
                coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
                == f"confirmed existing publication from coordinator records: {target}"
            )
        assert not active.exists() and not (tmp_path / "pending-operation.json").exists()
        host.call.assert_not_called()
        return
    if records != "matching":
        if records == "ack-only":
            (ack.parent / "published.json").unlink()
        else:
            ack.write_text(json.dumps({"attempt": attempt, "target": TARGETS[1]}))
        with pytest.raises(RuntimeError, match="original deadline"), txn("reconcile", BUDGET):
            coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
        host.call.assert_not_called()
    else:
        host.call.return_value = {"published": False}
        with (
            pytest.raises(RuntimeError, match="Host publication is unconfirmed"),
            txn("reconcile", BUDGET),
        ):
            coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
        host.call.assert_called_once_with("resolve", attempt, TEMPLATE, ANY, target=target)
    assert active.exists() and (tmp_path / "pending-operation.json").exists()
    host.call.reset_mock()
    with pytest.raises(RuntimeError, match="blocked"):
        coordinator.generate(
            tmp_path, TEMPLATE, target, coordinator.Host(), "model", [1], 1, BUDGET
        )
    host.call.assert_not_called()
    if records == "matching":
        host.call.return_value = {"published": True, "target": target, "control_container": target}
        with txn("reconcile", BUDGET):
            assert (
                coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
                == f"confirmed existing publication: {target}"
            )
        host.call.assert_called_once_with("resolve", attempt, TEMPLATE, ANY, target=target)
        assert not active.exists() and not (tmp_path / "pending-operation.json").exists()
        host.call.return_value["control_port"] = 8000
        request = Mock(return_value=[23])
        monkeypatch.setattr(coordinator, "generate_tokens", request)
        assert coordinator.generate(tmp_path, TEMPLATE, target, host, "model", [1], 1, BUDGET) == [
            23
        ]
        request.assert_called_once_with(target, 8000, "model", [1], 1, ANY)


def test_lost_preflight_reply_fences_other_template_without_killing_source(coordinator, tmp_path):
    host = Mock(bundled=True)
    host.call.side_effect = [
        TimeoutError("lost inspect reply"),
        {"preflight_retired": False},
        {"preflight_retired": True},
    ]
    txn = partial(coordinator._transaction, tmp_path, tmp_path, bundled=True)
    with pytest.raises(TimeoutError), txn(TEMPLATE, "capture", BUDGET) as claim:
        coordinator.capture(tmp_path, TEMPLATE, SOURCE, PROBE, host, KEY, BUDGET, claim=claim)
    host.engine.assert_not_called()
    with pytest.raises(RuntimeError, match="Unconfirmed"), txn("0" * 32, "capture", BUDGET):
        pytest.fail("another source was admitted with an unresolved inspect helper")
    with (
        pytest.raises(RuntimeError, match="retirement is unconfirmed"),
        txn(TEMPLATE, "reconcile", BUDGET),
    ):
        coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
    with txn(TEMPLATE, "reconcile", BUDGET):
        assert coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host) == (
            "preflight retired; source was not prepared; use a new source and template"
        )
    assert [op.args[0] for op in host.call.call_args_list] == [
        "bind_source",
        "retire_preflight",
        "retire_preflight",
    ]


@pytest.mark.parametrize(
    "operation, record",
    [("capture", "manifest.json"), ("capture", "pending-removed"), ("restore", "published.json")],
)
def test_fsync_that_crosses_deadline_cannot_publish(
    coordinator, tmp_path, capture, restore, peers, monkeypatch, operation, record
):
    if operation == "restore":
        capture()
    clock = time.monotonic
    sync = coordinator._sync_dir
    late = False

    def slow_sync(directory):
        nonlocal late
        sync(directory)
        if record == "pending-removed":
            late |= (directory / "manifest.json").exists() and not (
                directory / "pending-capture.json"
            ).exists()
        elif (directory / record).exists():
            late = True

    monkeypatch.setattr(coordinator, "_sync_dir", slow_sync)
    monkeypatch.setattr(time, "monotonic", lambda: clock() + (BUDGET * 2 if late else 0))
    txn = partial(coordinator._transaction, tmp_path, tmp_path, TEMPLATE, bundled=True)
    host = coordinator.Host()
    with pytest.raises(TimeoutError), txn(operation, BUDGET) as claim:
        if operation == "capture":
            coordinator.capture(tmp_path, TEMPLATE, SOURCE, PROBE, host, KEY, BUDGET, claim=claim)
        else:
            coordinator.restore(tmp_path, TEMPLATE, host, KEY, BUDGET, claim=claim)
    directory = tmp_path / TEMPLATE
    if operation == "capture":
        assert (directory / "pending-capture.json").exists() == (record == "manifest.json")
        assert not (directory / "capture-committed.json").exists()
        with pytest.raises(RuntimeError, match="publication is unconfirmed"):
            restore()
        peers.discard.return_value = {"contained": False}
        with pytest.raises(RuntimeError, match="containment"), txn("reconcile", BUDGET):
            coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
        assert (tmp_path / "pending-operation.json").is_file()
        assert not (directory / "contained-capture.json").exists()
        peers.discard.return_value = {"contained": True}
        with txn("reconcile", BUDGET):
            assert (
                coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
                == "capture not committed; template unusable"
            )
        assert peers.discard.call_args_list == [call(TEMPLATE), call(TEMPLATE)]
        assert not (tmp_path / "pending-operation.json").exists()
        assert json.loads((directory / "contained-capture.json").read_bytes()) == {
            "attempt": TEMPLATE
        }
        assert not (directory / "capture-committed.json").exists()
        with pytest.raises(RuntimeError, match="publication is unconfirmed"):
            restore()
        with pytest.raises(FileExistsError):
            capture()
        peers.restore.assert_not_called()
    else:
        assert (directory / "active-restore.json").exists()
        journal = directory / peers.restore.call_args.args[0]
        assert (journal / "published.json").is_file()
        assert not (journal / "publication-acknowledged.json").exists()
        host = Mock(bundled=True)
        with pytest.raises(RuntimeError, match="original deadline"), txn("reconcile", BUDGET):
            coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
        with pytest.raises(RuntimeError, match="blocked"):
            coordinator.generate(tmp_path, TEMPLATE, TARGETS[0], host, "model", [1], 1, BUDGET)
        host.call.assert_not_called()


@pytest.mark.parametrize("proof", ["missing", "mismatched", "visible"])
def test_capture_proof_write_error_requires_matching_commit(
    coordinator, tmp_path, capture, restore, monkeypatch, proof
) -> None:
    txn = partial(coordinator._transaction, tmp_path, tmp_path, TEMPLATE, bundled=False)
    commit = tmp_path / TEMPLATE / "capture-committed.json"
    save = coordinator._save

    def fail_proof(path: Path, record: dict, **kwargs) -> None:
        if path != commit or proof != "missing":
            save(path, record, **kwargs)
        if path == commit:
            raise OSError("proof write unconfirmed")

    with monkeypatch.context() as patch:
        patch.setattr(coordinator, "_save", fail_proof)
        with (
            pytest.raises(OSError, match="proof write unconfirmed"),
            txn("capture", BUDGET) as claim,
        ):
            capture(claim=claim)
    host = Mock(bundled=False)
    if proof == "visible":
        assert json.loads(commit.read_bytes()) == {"attempt": TEMPLATE, "artifact_digest": DIGEST}
        with txn("reconcile", BUDGET):
            assert (
                coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
                == "capture committed"
            )
        host.call.assert_not_called()
        assert restore() == TARGETS[0]
    else:
        if proof == "mismatched":
            commit.write_text(json.dumps({"attempt": TEMPLATE, "artifact_digest": "0" * 64}))
        with pytest.raises(RuntimeError, match="publication is unconfirmed"):
            restore()
        host.call.return_value = {"contained": True}
        with txn("reconcile", BUDGET):
            assert (
                coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host)
                == "capture not committed; template unusable"
            )
        host.call.assert_called_once_with("discard", TEMPLATE, TEMPLATE, ANY)
        with pytest.raises(RuntimeError, match="publication is unconfirmed"):
            restore()
        # A later matching record cannot resurrect an already contained capture.
        commit.write_text(json.dumps({"attempt": TEMPLATE, "artifact_digest": DIGEST}))
        with pytest.raises(RuntimeError, match="containment"):
            restore()
    assert not (tmp_path / "pending-operation.json").exists()


@pytest.mark.parametrize(
    "expiry,can_record", [("intent-sync", True), ("intent-sync", False), ("host-call", True)]
)
def test_publish_timeout_before_subprocess_never_sends_publish(
    coordinator, tmp_path, capture, peers, monkeypatch, expiry, can_record
):
    capture()
    host = coordinator.Host()
    host_call = host.call
    clock = time.monotonic
    sync = coordinator._sync_dir
    late = False

    def slow_sync(directory: Path) -> None:
        nonlocal late
        sync(directory)
        if expiry == "intent-sync" and (directory / "publishing.json").exists():
            late = True

    def expire_at_call(action, *args, **kwargs):
        nonlocal late
        if expiry == "host-call" and action == "publish":
            late = True
        return host_call(action, *args, **kwargs)

    txn = partial(coordinator._transaction, tmp_path, tmp_path, TEMPLATE, bundled=True)
    with monkeypatch.context() as patch:
        patch.setattr(host, "call", expire_at_call)
        patch.setattr(coordinator, "_sync_dir", slow_sync)
        patch.setattr(time, "monotonic", lambda: clock() + (2 * BUDGET if late else 0))
        if not can_record:
            patch.setattr(Path, "rename", Mock(side_effect=OSError("cannot record non-dispatch")))
        with (
            pytest.raises(TimeoutError if can_record else OSError),
            txn("restore", BUDGET) as claim,
        ):
            coordinator.restore(tmp_path, TEMPLATE, host, KEY, BUDGET, claim=claim)
    attempt = peers.restore.call_args.args[0]
    peers.publish.assert_not_called()
    peers.discard.assert_not_called()
    active = tmp_path / TEMPLATE / "active-restore.json"
    assert active.is_file()
    assert late
    if can_record:
        not_sent = active.parent / attempt / "publish-not-sent.json"
        assert json.loads(not_sent.read_bytes()) == {"target": TARGETS[0]}
        assert not (not_sent.parent / "publishing.json").exists()
    else:
        assert (active.parent / attempt / "publishing.json").is_file()
    with txn("reconcile", BUDGET):
        assert coordinator._reconcile(tmp_path, tmp_path, TEMPLATE, BUDGET, host) == "contained"
    peers.discard.assert_called_once_with(attempt)
    assert not active.exists() and not (tmp_path / "pending-operation.json").exists()


@pytest.mark.parametrize("reply", ["succeeded", "stale-attempt", "pending"])
def test_host_subprocess_receipt(
    coordinator: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reply: str
) -> None:
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", KEY)
    attempt = "f" * 32
    deadline = time.monotonic() + BUDGET
    envelope = {"version": 1, "action": "bind_source", "template": TEMPLATE, "attempt": attempt}
    request = {**envelope, "deadline_monotonic": deadline, "input": {"source": SOURCE}}
    adapter = tmp_path / "host adapter"
    adapter.write_text(
        f"#!{sys.executable} -I\n"
        + dedent(f"""\
            import json
            import os
            import sys

            assert "TRTLLM_RUNTIME_CONTROL_API_KEY" not in os.environ
            request = json.load(sys.stdin)
            assert request == {request!r}
            receipt = {{k: request[k] for k in ("version", "action", "template", "attempt")}}
            if {reply!r} == "stale-attempt":
                receipt["attempt"] = "0" * 32
            receipt["status"] = {"pending" if reply == "pending" else "succeeded"!r}
            receipt["result"] = {{"source": request["input"]["source"], "control_port": 1234}}
            json.dump(receipt, sys.stdout)
            """),
        encoding="utf-8",
    )
    adapter.chmod(0o700)
    host = coordinator.Host(adapter)
    if reply == "succeeded":
        assert host.call("bind_source", attempt, TEMPLATE, deadline, source=SOURCE) == {
            "source": SOURCE,
            "control_port": 1234,
        }
    else:
        with pytest.raises(RuntimeError, match="receipt"):
            host.call("bind_source", attempt, TEMPLATE, deadline, source=SOURCE)
