# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coordinate a resident checkpoint from outside the worker and MPI failure domain."""

import argparse
import fcntl
import json
import math
import os
import re
import secrets
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from docker_control_probe import ENTRYPOINT_PROBE_SECONDS
from engine_client import EngineClient, generate_tokens, validate_probe

SNAPSHOT_REVISION = "4b1300a82c6676df020c201fa884cc602251e12e"
DEFAULT_DEPLOYMENT = Path("/var/lib/trtllm-warp/deployment.json")
BUNDLED_HELPER_REPLY_SECONDS = 2


def _remaining(deadline: float) -> float:
    """Return the remaining monotonic budget, or raise TimeoutError on expiry."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("Checkpoint deadline expired")
    return left


class Host:
    """Use the bundled Docker adapter unless an operator selects another backend."""

    def __init__(self, executable: Path | None = None, *, deployment: Path | None = None) -> None:
        """Select deployment configuration without passing engine credentials to the adapter."""
        self.bundled = executable is None
        if executable is not None:
            if not executable.is_absolute() or deployment is not None:
                raise ValueError("Use an absolute host adapter path or a deployment, not both")
            self.command = [executable]
        else:
            config = deployment if deployment is not None else DEFAULT_DEPLOYMENT
            if not config.is_absolute():
                raise ValueError("Use an absolute deployment configuration path")
            self.command = [
                Path(sys.executable),
                "-E",
                "-s",
                Path(__file__).resolve().with_name("docker_adapter.py"),
                "--deployment",
                config,
            ]

    def engine(self, result: dict, expected: str, key: str) -> EngineClient:
        """Bind engine control to the host-verified instance, never a restored listener alone."""
        port = _port(result)
        if not self.bundled:
            return EngineClient(port, key)
        if not _digest(expected) or result.get("control_container") != expected:
            raise RuntimeError("The private control channel does not match the owned container")
        return EngineClient(port, key, container=expected)

    def check_environment(self) -> None:
        """Refuse managed environments before claiming or launching bundled operations."""
        if self.bundled and any(
            k in os.environ for k in ("SLURM_JOB_ID", "KUBERNETES_SERVICE_HOST")
        ):
            raise ValueError("Run the bundled adapter from an authorized standalone host")

    def call(
        self,
        action: str,
        attempt: str,
        template: str,
        deadline: float,
        *,
        on_launch: Callable[[], None] | None = None,
        **fields: object,
    ) -> dict:
        """Request one bounded host operation and verify its final receipt.

        Args:
            action: Operation in the local host-adapter contract.
            attempt: Template ID for source operations, or the destination attempt ID for restore.
            template: Immutable template identifier.
            deadline: Local host monotonic deadline, shared with the adapter.
            on_launch: Mark possible dispatch after local checks, just before subprocess launch.
            **fields: Operation-specific inputs, never engine credentials.

        Returns:
            The correlated final result, not a progress marker.

        Raises:
            subprocess.CalledProcessError: The adapter exited unsuccessfully.
            subprocess.TimeoutExpired: The adapter did not exit within its budget.
            TimeoutError: The operation deadline expired.
            ValueError: The environment or receipt is invalid.
            RuntimeError: The receipt does not identify this operation.
        """
        envelope = {"version": 1, "action": action, "attempt": attempt, "template": template}
        request = {**envelope, "deadline_monotonic": deadline, "input": fields}
        self.check_environment()
        payload = json.dumps(request).encode()
        timeout = _remaining(deadline)
        if on_launch is not None:
            on_launch()
        run = subprocess.run(
            self.command,
            input=payload,
            stdout=subprocess.PIPE,
            env={"PATH": os.defpath},
            start_new_session=True,
            timeout=timeout,
            check=True,
        )
        _remaining(deadline)
        receipt = json.loads(run.stdout)
        if (
            not isinstance(receipt, dict)
            or any(receipt.get(k) != v for k, v in envelope.items())
            or receipt.get("status") != "succeeded"
            or not isinstance(receipt.get("result"), dict)
        ):
            raise RuntimeError(f"No matching final host receipt for {action}")
        return receipt["result"]


def _entry_exists(path: Path, *, regular: bool = False) -> bool:
    """Only a missing directory entry is absent; unreadable state must keep the fence."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if regular and not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular checkpoint record: {path}")
    return True


def _private_dir(path: Path) -> None:
    """Reject a state directory shared with the workload or other local users."""
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("State directory must be owned by the operator and private (0700)")


def _sync_dir(directory: Path) -> None:
    """Persist changes to this directory's entries."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _save(
    path: Path, record: dict, *, deadline: float | None = None, replace: bool = False
) -> None:
    """Persist a private record. Only a locked deployment claim transition replaces one."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(record, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            if deadline is not None:
                _remaining(deadline)
            if replace:
                os.replace(temp, path)
            else:
                os.link(temp, path)
            _sync_dir(path.parent)
            if deadline is not None:
                _remaining(deadline)
        finally:
            temp.unlink(missing_ok=True)


def _attest_on_time(path: Path, record: dict, deadline: float) -> None:
    """Record that the preceding I/O returned on time, not that this receipt's fsync did.

    Write errors propagate. Recovery can use a matching receipt that survived an error,
    but cannot reconstruct the clock observation if the receipt is missing.
    """
    _remaining(deadline)
    _save(path, record)


def _start(state: Path, template: str, budget: float) -> tuple[Path, float]:
    """Check the operator state root, identifier and finite operation budget."""
    _private_dir(state)
    if not re.fullmatch("[0-9a-f]{32}", template):
        raise ValueError("Expected a 32-character lowercase hexadecimal template ID")
    if not math.isfinite(budget) or not 0 < budget <= 3600:
        raise ValueError("Budget must be positive and at most 3600 seconds")
    return state / template, time.monotonic() + budget


def _port(result: dict) -> int:
    """Return the port of an adapter-bound, private loopback control channel."""
    port = result.get("control_port")
    if type(port) is not int or not 1 <= port <= 65535:
        raise RuntimeError("No valid control endpoint for the owned target")
    return port


def _digest(value: object) -> bool:
    """Check a full immutable container ID or SHA-256 hex digest."""
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _check_driver(result: dict, action: str, attempt: str, template: str, container: str) -> None:
    """Require the selected Snapshot driver's final result for this owned container."""
    raw = result.get("snapshot")
    expected = {
        "snapshot_revision": SNAPSHOT_REVISION,
        "operation": action,
        "attempt": attempt,
        "artifact": template,
        "container": container,
        "status": "PASS",
    }
    if not isinstance(raw, dict) or any(raw.get(k) != v for k, v in expected.items()):
        raise RuntimeError("Missing or stale Snapshot driver result")
    if action == "capture" and raw.get("source_terminated") is not True:
        raise RuntimeError("Snapshot driver did not confirm source termination")
    if action == "restore" and (
        raw.get("memory_ready") is not True
        or type(raw.get("restored_pid")) is not int
        or raw["restored_pid"] <= 0
    ):
        raise RuntimeError("Snapshot driver did not confirm process restore")


def _contain(host: Host, attempt: str, template: str) -> bool:
    """Return true only when the adapter confirms containment of this attempt."""
    if host.bundled:
        print(f"Attempt {attempt} remains fenced; run reconcile before reuse", file=sys.stderr)
        return False
    try:
        result = host.call("discard", attempt, template, time.monotonic() + 30)
        if result.get("contained") is True:
            return True
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError):
        pass
    print(f"Host containment unconfirmed; reconcile attempt {attempt}", file=sys.stderr)
    return False


def _committed_manifest(directory: Path, template: str) -> dict | None:
    """Validate the manifest; return it only with positive evidence of an on-time commit."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    commit = directory / "capture-committed.json"
    digest = manifest["artifact_digest"]
    identity = manifest["identity"]
    if (
        type(manifest["version"]) is not int
        or manifest["version"] != 1
        or not isinstance(identity, dict)
        or set(identity) != {"source_session_id", "template_id", "profile_digest", "cohort_digest"}
        or identity["template_id"] != template
        or not isinstance(identity["source_session_id"], str)
        or not 0 < len(identity["source_session_id"]) <= 128
        or not _digest(identity["profile_digest"])
        or not _digest(identity["cohort_digest"])
        or not _digest(manifest["source"])
        or not _digest(digest)
    ):
        raise ValueError("Invalid template manifest")
    validate_probe(manifest["probe"])
    if not _entry_exists(commit) or json.loads(commit.read_bytes()) != {
        "attempt": template,
        "artifact_digest": digest,
    }:
        return None
    if _entry_exists(directory / "pending-capture.json") or _entry_exists(
        directory / "contained-capture.json"
    ):
        raise RuntimeError("Capture commit conflicts with pending work or containment")
    return manifest


def capture(
    state: Path,
    template: str,
    source: str,
    probe: dict,
    host: Host,
    key: str,
    budget: float,
    *,
    claim: Callable[[str, str], None] | None = None,
) -> None:
    """Prepare a resident source and publish its manifest only after host capture.

    Args:
        state: Private operator-owned directory outside the captured job.
        template: New, single-use template ID.
        source: Full immutable ID of the pre-warmed source container.
        probe: Deterministic generation prompt and reference token IDs.
        host: Independently authorized host adapter.
        key: Source engine control credential.
        budget: Seconds through manifest sync and durable pending-marker removal.
        claim: Record deployment ownership before prepare can change the source.
    """
    directory, deadline = _start(state, template, budget)
    if not _digest(source):
        raise ValueError("Expected a full immutable source container ID")
    validate_probe(probe)
    if _entry_exists(directory):
        raise FileExistsError(directory)
    # The source is already warm. Its immutable host ownership label was set at launch.
    attempt = template
    pending = directory / "pending-capture.json"
    journaled = False
    dispatched = False
    prepared = False
    manifest_saved = False

    def before_dispatch() -> None:
        """Claim the template once, after read-only preflight and before any mutation."""
        nonlocal journaled
        directory.mkdir(mode=0o700)
        _sync_dir(state)
        _save(pending, {"attempt": attempt, "source": source})
        journaled = True
        if claim is not None:
            if host.bundled:
                claim(attempt, "capture")
            else:
                claim(attempt, "custom_preflight")
                claim(attempt, "custom_prepare")

    def on_send() -> None:
        nonlocal dispatched
        if host.bundled and _remaining(deadline) < BUNDLED_HELPER_REPLY_SECONDS + 1:
            raise TimeoutError("Insufficient Snapshot budget; prepare not sent")
        dispatched = True

    try:
        if host.bundled and claim is not None:
            claim(attempt, "source_preflight")
        bound = host.call("bind_source", attempt, template, deadline, source=source)
        if bound.get("source") != source:
            raise RuntimeError("Control endpoint does not belong to the source")
        engine = host.engine(bound, source, key)
        evidence = engine.prepare(
            template, _remaining(deadline), probe, before_dispatch=before_dispatch, on_send=on_send
        )
        if not host.bundled and claim is not None:
            claim(attempt, "custom_capture")
        prepared = True
        safe_until = evidence["capture_deadline"]
        if type(safe_until) not in (float, int) or not math.isfinite(safe_until):
            raise ValueError("Missing capture-safe deadline")
        deadline = min(deadline, safe_until)
        _remaining(deadline)
        identity = {
            k: evidence[k]
            for k in ("source_session_id", "template_id", "profile_digest", "cohort_digest")
        }
        proof = {"status_headers": engine.status_headers()} if host.bundled else {}
        result = host.call(
            "capture", attempt, template, deadline, source=source, identity=identity, **proof
        )
        _check_driver(result, "capture", attempt, template, source)
        digest = result.get("artifact_digest")
        if (
            result.get("source") != source
            or result.get("identity") != identity
            or result.get("source_terminated") is not True
            or not _digest(digest)
        ):
            raise RuntimeError("Host did not confirm a complete artifact and source termination")
        _remaining(deadline)
        _save(
            directory / "manifest.json",
            {
                "version": 1,
                "source": source,
                "identity": identity,
                "artifact_digest": digest,
                "probe": probe,
            },
            deadline=deadline,
        )
        manifest_saved = True
        pending.unlink()
        _sync_dir(directory)
        _attest_on_time(
            directory / "capture-committed.json",
            {"attempt": attempt, "artifact_digest": digest},
            deadline,
        )
    finally:
        if journaled and not dispatched:
            _save(directory / "prepare-not-sent.json", {"attempt": attempt})
        if (
            dispatched
            and (host.bundled or prepared)
            and not manifest_saved
            and _contain(host, attempt, template)
        ):
            _save(directory / "contained-capture.json", {"attempt": attempt})


def restore(
    state: Path,
    template: str,
    host: Host,
    key: str,
    budget: float,
    *,
    claim: Callable[[str, str], None] | None = None,
) -> str:
    """Restore an isolated candidate and publish it only after engine activation.

    Args:
        state: Private state directory used for capture.
        template: Published template ID.
        host: Independently authorized host adapter.
        key: Credential for the destination control channel.
        budget: Seconds through restore, activation and sync of the local publication record.
        claim: Record deployment ownership before creating a new target.

    Returns:
        The published target's immutable container ID.
    """
    directory, deadline = _start(state, template, budget)
    _private_dir(directory)
    manifest = _committed_manifest(directory, template)
    if manifest is None:
        raise RuntimeError("Capture publication is unconfirmed; reconcile the source attempt")
    identity = manifest["identity"]
    source, digest = manifest["source"], manifest["artifact_digest"]
    attempt = secrets.token_hex(16)
    active = directory / "active-restore.json"
    if _entry_exists(active):
        raise FileExistsError(active)
    if claim is not None:
        claim(attempt, "restore_pre_dispatch")
    journal = directory / attempt
    journal.mkdir(mode=0o700)
    _save(journal / "restore.json", {"attempt": attempt, "template": template})
    # Syncing the active fence also persists the attempt directory entry before dispatch.
    _save(active, {"attempt": attempt})
    if claim is not None:
        claim(attempt, "restore")
    intent = journal / "publishing.json"
    publishing = False
    retired = False

    def on_publish_launch() -> None:
        nonlocal publishing
        publishing = True

    try:
        result = host.call(
            "restore",
            attempt,
            template,
            deadline,
            source=source,
            identity=identity,
            artifact_digest=digest,
        )
        target = result.get("target")
        if (
            not _digest(target)
            or target == source
            or result.get("source") != source
            or result.get("artifact_digest") != digest
            or result.get("identity") != identity
            or result.get("isolated") is not True
            or result.get("authority_established") is not True
            or result.get("host_result_id") != attempt
        ):
            raise RuntimeError(
                "Host did not establish this isolated destination and restore result"
            )
        _check_driver(result, "restore", attempt, template, target)
        engine = host.engine(result, target, key)
        engine.validate_and_activate(
            identity, attempt, attempt, manifest["probe"], _remaining(deadline)
        )
        # After possible dispatch, only the bundled adapter can guard discard against publication.
        _save(intent, {"target": target})
        proof = {"status_headers": engine.status_headers()} if host.bundled else {}
        _remaining(deadline)
        result = host.call(
            "publish",
            attempt,
            template,
            deadline,
            on_launch=on_publish_launch,
            target=target,
            **proof,
        )
        if result.get("target") != target or result.get("published") is not True:
            raise RuntimeError("Host publication is unconfirmed")
        _save(journal / "published.json", {"target": target}, deadline=deadline)
        _attest_on_time(
            journal / "publication-acknowledged.json",
            {"attempt": attempt, "target": target},
            deadline,
        )
        retired = True
        return target
    finally:
        if publishing and not retired:
            print(
                f"Publication uncertain; reconcile host attempt {attempt} before retry",
                file=sys.stderr,
            )
        elif not retired:
            if _entry_exists(intent):
                # Only this live attempt knows it never entered the adapter's publish call.
                intent.rename(journal / "publish-not-sent.json")
                _sync_dir(journal)
            retired = _contain(host, attempt, template)
            if retired:
                _save(journal / "contained.json", {"attempt": attempt})
        if retired:
            active.unlink()
            _sync_dir(directory)


def _acknowledged_target(journal: Path) -> str | None:
    """Return only a target with matching intent, publication and on-time acknowledgment."""
    ack = journal / "publication-acknowledged.json"
    if not _entry_exists(ack, regular=True) or _entry_exists(journal / "publish-not-sent.json"):
        return None
    receipt = json.loads(ack.read_bytes())
    if not isinstance(receipt, dict):
        return None
    target = receipt.get("target")
    if not _digest(target) or receipt != {"attempt": journal.name, "target": target}:
        return None
    for name in ("publishing.json", "published.json"):
        path = journal / name
        if not _entry_exists(path, regular=True) or json.loads(path.read_bytes()) != {
            "target": target
        }:
            return None
    return target


def _resolve_publication(
    host: Host, attempt: str, template: str, deadline: float, target: str
) -> dict:
    """Verify the existing route without issuing another publish or discard."""
    if not host.bundled:
        raise RuntimeError("Cannot verify this publication; keep the attempt fenced")
    route = host.call("resolve", attempt, template, deadline, target=target)
    if (
        route.get("published") is not True
        or route.get("target") != target
        or route.get("control_container") != target
    ):
        raise RuntimeError("Host publication is unconfirmed; keep the attempt fenced")
    return route


def generate(
    state: Path,
    template: str,
    target: str,
    host: Host,
    model: str,
    prompt_token_ids: list[int],
    max_tokens: int,
    budget: float,
) -> list[int]:
    """Send one fresh inference request via the bundled backend's published local route."""
    directory, deadline = _start(state, template, budget)
    if not host.bundled or not _digest(target):
        raise ValueError("Generation requires the bundled adapter and a full destination ID")
    _private_dir(directory)
    if _entry_exists(directory / "active-restore.json"):
        raise RuntimeError("Restore transaction is unconfirmed; generation is blocked")
    for journal in directory.iterdir():
        if not re.fullmatch(r"[0-9a-f]{32}", journal.name):
            continue
        _private_dir(journal)
        if _acknowledged_target(journal) != target:
            continue
        route = _resolve_publication(host, journal.name, template, deadline, target)
        return generate_tokens(
            target, _port(route), model, prompt_token_ids, max_tokens, _remaining(deadline)
        )
    raise ValueError("No confirmed publication for this destination")


@contextmanager
def _transaction(
    root: Path, state: Path, template: str, command: str, budget: float, *, bundled: bool
) -> Iterator[Callable[[str, str], None]]:
    """Serialize CLI operations before preflight; retain unconfirmed work across CLI exits."""
    directory, _ = _start(state, template, budget)
    if bundled and command in ("capture", "restore"):
        probe = ENTRYPOINT_PROBE_SECONDS if command == "capture" else 0
        if budget <= probe + BUNDLED_HELPER_REPLY_SECONDS + 1:
            raise ValueError("Insufficient Snapshot budget for the bundled helper")
    _private_dir(root)
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    pending = root / "pending-operation.json"
    claimed = None

    def claim(attempt: str, phase: str) -> None:
        nonlocal claimed
        info = state.stat()
        record = {
            "command": phase,
            "bundled": bundled,
            "template": template,
            "state": str(state.resolve()),
            "state_inode": [info.st_dev, info.st_ino],
            "attempt": attempt,
        }
        phases = {
            "capture": ("source_preflight", "capture")
            if bundled
            else ("custom_preflight", "custom_prepare", "custom_capture"),
            "restore": ("restore_pre_dispatch", "restore"),
        }.get(command, ())
        if phase not in phases or (claimed is None and phase not in (phases[0], command)):
            raise RuntimeError("Unexpected deployment claim phase")
        if claimed is not None and (
            claimed != attempt
            or phase == phases[0]
            or json.loads(pending.read_bytes())
            != {**record, "command": phases[phases.index(phase) - 1]}
        ):
            raise RuntimeError("Cannot replace a different deployment claim")
        _save(pending, record, replace=claimed is not None)
        claimed = attempt

    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("Deployment is busy; no operation was started") from e
        if command != "reconcile" and _entry_exists(pending):
            raise RuntimeError("Unconfirmed deployment operation; reconcile it before retrying")
        completed = False
        try:
            yield claim
            completed = True
        finally:
            # An unsuccessful command may already have confirmed host containment.
            contained = False
            if claimed and not completed:
                receipt = (
                    directory / "contained-capture.json"
                    if command == "capture"
                    else directory / claimed / "contained.json"
                )
                contained = _entry_exists(receipt) and json.loads(receipt.read_bytes()) == {
                    "attempt": claimed
                }
                if command == "restore" and _entry_exists(directory / "active-restore.json"):
                    contained = False
                if command == "capture" and not bundled and _prepare_not_sent(directory, claimed):
                    contained = True
            if (completed and (claimed or command == "reconcile")) or contained:
                pending.unlink()
                _sync_dir(root)
    finally:
        os.close(fd)


def _prepare_not_sent(directory: Path, attempt: str) -> bool:
    marker = directory / "prepare-not-sent.json"
    return _entry_exists(marker, regular=True) and json.loads(marker.read_bytes()) == {
        "attempt": attempt
    }


def _reconcile(root: Path, state: Path, template: str, budget: float, host: Host) -> str:
    """Retire unsent work, confirm an existing commit, or contain an attempt. Never publish."""
    directory, deadline = _start(state, template, budget)
    record = json.loads((root / "pending-operation.json").read_bytes())
    attempt = record["attempt"]
    info = state.stat()
    if (
        record.get("state") != str(state.resolve())
        or record.get("state_inode") != [info.st_dev, info.st_ino]
        or record.get("template") != template
        or not isinstance(attempt, str)
        or not re.fullmatch(r"[0-9a-f]{32}", attempt)
    ):
        raise RuntimeError("The pending operation belongs to another state root or template")
    if "bundled" in record and record["bundled"] is not host.bundled:
        raise RuntimeError("Reconcile with the backend that owns the pending operation")
    phase = record["command"]
    if phase in ("custom_preflight", "custom_prepare", "custom_capture"):
        if record.get("bundled") is not False or host.bundled or attempt != template:
            raise RuntimeError("Invalid custom capture claim; keep the deployment fenced")
        if phase == "custom_preflight" or (
            phase == "custom_prepare" and _prepare_not_sent(directory, attempt)
        ):
            return "prepare not sent; template retired"
        if phase == "custom_prepare":
            raise RuntimeError("Prepare outcome unconfirmed; keep the source fenced")
    preflight_only = record["command"] == "source_preflight" or (
        record["command"] == "capture" and _prepare_not_sent(directory, attempt)
    )
    if preflight_only and attempt == template:
        if not host.bundled:
            if record["command"] != "capture" or record.get("bundled") is not False:
                raise RuntimeError("A bundled preflight requires the bundled adapter")
            return "prepare not sent; template retired"
        result = host.call("retire_preflight", attempt, template, deadline)
        if result.get("preflight_retired") is not True:
            raise RuntimeError(
                "Host preflight retirement is unconfirmed; keep the deployment fenced"
            )
        return "preflight retired; source was not prepared; use a new source and template"
    outcome = "contained"
    if phase in ("capture", "custom_capture") and attempt == template:
        pending = directory / "pending-capture.json"
        if _entry_exists(pending) and json.loads(pending.read_bytes()).get("attempt") != attempt:
            raise RuntimeError("Capture journal does not match the claimed attempt")
        if _entry_exists(directory / "manifest.json"):
            if _committed_manifest(directory, template) is not None:
                _sync_dir(directory)
                return "capture committed"
            outcome = "capture not committed; template unusable"
        elif not _entry_exists(pending):
            raise RuntimeError("Capture journal is missing; keep the deployment fenced")
        contained = directory / "contained-capture.json"
        if not host.bundled and phase == "capture" and not _entry_exists(contained):
            raise RuntimeError("Legacy prepare outcome unconfirmed; keep the source fenced")
    elif record["command"] in ("restore_pre_dispatch", "restore") and attempt != template:
        active = directory / "active-restore.json"
        journal = directory / attempt
        if _entry_exists(active) and json.loads(active.read_bytes()) != {"attempt": attempt}:
            raise RuntimeError("Another restore owns this template")
        if record["command"] == "restore_pre_dispatch":
            active.unlink(missing_ok=True)
            _sync_dir(directory)
            return "restore not dispatched"
        if not _entry_exists(active) and not _entry_exists(journal):
            raise RuntimeError("Restore journal is missing; keep the deployment fenced")
        _private_dir(journal)
        if json.loads((journal / "restore.json").read_bytes()) != {
            "attempt": attempt,
            "template": template,
        }:
            raise RuntimeError("Restore journal does not match the claimed attempt")
        if any(
            _entry_exists(journal / name)
            for name in ("publishing.json", "published.json", "publication-acknowledged.json")
        ):
            # An untagged claim in a shared state/deployment root cannot identify the adapter.
            shared_legacy_root = (
                "bundled" not in record
                and root.samefile(state)
                and _entry_exists(root / "deployment.json")
            )
            target = _acknowledged_target(journal)
            if target is not None:
                _sync_dir(journal)
                if host.bundled:
                    _resolve_publication(host, attempt, template, deadline, target)
                elif shared_legacy_root:
                    raise RuntimeError(
                        "Cannot identify the publication backend; keep the attempt fenced"
                    )
                active.unlink(missing_ok=True)
                _sync_dir(directory)
                if host.bundled:
                    return f"confirmed existing publication: {target}"
                return f"confirmed existing publication from coordinator records: {target}"
            # Only a lone intent can be settled by the bundled adapter's guarded discard.
            if (
                not host.bundled
                or shared_legacy_root
                or any(
                    _entry_exists(journal / name)
                    for name in (
                        "published.json",
                        "publication-acknowledged.json",
                        "publish-not-sent.json",
                    )
                )
            ):
                raise RuntimeError(
                    "Publication not confirmed within its original deadline; keep the attempt fenced"
                )
            intent = json.loads((journal / "publishing.json").read_bytes())
            if (
                not isinstance(intent, dict)
                or set(intent) != {"target"}
                or not _digest(intent["target"])
            ):
                raise RuntimeError("Invalid publication intent; keep the attempt fenced")
        contained = journal / "contained.json"
    else:
        raise RuntimeError("Deployment claim is inconsistent")
    if not _entry_exists(contained):
        result = host.call("discard", attempt, template, deadline)
        if result.get("contained") is not True:
            raise RuntimeError("Host could not confirm containment; keep the attempt fenced")
        _save(contained, {"attempt": attempt})
    elif json.loads(contained.read_bytes()) != {"attempt": attempt}:
        raise RuntimeError("Containment record does not match the claimed attempt")
    if record["command"] == "restore":
        active.unlink(missing_ok=True)
        _sync_dir(directory)
    return outcome


def main() -> None:
    """Run one opt-in CPU-side transaction; do not start a server or change normal startup."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--deployment", type=Path, help=f"WARP host configuration (default: {DEFAULT_DEPLOYMENT})"
    )
    backend.add_argument("--host-adapter", type=Path, help="Override the bundled host adapter")
    parser.add_argument("--template", required=True)
    parser.add_argument("--budget", type=float, default=300)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("capture")
    source.add_argument("--source", required=True)
    source.add_argument("--probe", required=True, type=Path)
    commands.add_parser("restore")
    commands.add_parser(
        "reconcile", help="Confirm the recorded outcome or contain an owned attempt"
    )
    inference = commands.add_parser(
        "generate", help="Send a fresh request to a published local target"
    )
    inference.add_argument("--target", required=True)
    inference.add_argument("--model", required=True)
    inference.add_argument("--prompt-token-ids", required=True, type=int, nargs="+")
    inference.add_argument("--max-tokens", type=int, default=4)
    args = parser.parse_args()
    host = Host(args.host_adapter, deployment=args.deployment)
    host.check_environment()
    if host.bundled:
        from deployment import load_deployment

        root = load_deployment(Path(host.command[-1])).root
    else:
        root = args.state
    with _transaction(
        root, args.state, args.template, args.command, args.budget, bundled=host.bundled
    ) as claim:
        _execute(args, host, parser, claim, root)


def _execute(
    args: argparse.Namespace,
    host: Host,
    parser: argparse.ArgumentParser,
    claim: Callable[[str, str], None],
    root: Path,
) -> None:
    if args.command == "reconcile":
        print(_reconcile(root, args.state, args.template, args.budget, host))
        return
    if args.command == "generate":
        print(
            json.dumps(
                generate(
                    args.state,
                    args.template,
                    args.target,
                    host,
                    args.model,
                    args.prompt_token_ids,
                    args.max_tokens,
                    args.budget,
                )
            )
        )
        return
    key = os.environ.get("TRTLLM_RUNTIME_CONTROL_API_KEY")
    if not key:
        parser.error("Supply this endpoint's TRTLLM_RUNTIME_CONTROL_API_KEY")
    if args.command == "capture":
        capture(
            args.state,
            args.template,
            args.source,
            json.loads(args.probe.read_bytes()),
            host,
            key,
            args.budget,
            claim=claim,
        )
        print(args.template)
    else:
        print(restore(args.state, args.template, host, key, args.budget, claim=claim))


if __name__ == "__main__":
    main()
