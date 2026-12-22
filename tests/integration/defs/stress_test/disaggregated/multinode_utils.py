# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded coordination for two-node stress tests with one pytest task per node."""

import errno
import hashlib
import hmac
import json
import os
import re
import secrets
import select
import shutil
import socket
import stat
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path

from test_common.socket_utils import recv_exact


def _expand_nodelist(nodelist: str) -> list[str]:
    """Expand Slurm's comma-separated hosts and bracketed numeric ranges."""
    groups = re.split(r",(?![^\[]*\])", nodelist)
    hosts = []
    for group in groups:
        match = re.fullmatch(r"(.+?)\[([\d,-]+)\]", group)
        if match is None:
            if not group or "[" in group or "]" in group:
                raise ValueError(f"Unsupported Slurm node list: {nodelist}")
            hosts.append(group)
            continue
        prefix, suffixes = match.groups()
        for suffix in suffixes.split(","):
            start, separator, end = suffix.partition("-")
            if separator:
                if not start.isdigit() or not end.isdigit() or int(end) < int(start):
                    raise ValueError(f"Invalid Slurm node range: {suffix}")
                hosts.extend(
                    f"{prefix}{number:0{len(start)}d}" for number in range(int(start), int(end) + 1)
                )
            elif suffix.isdigit():
                hosts.append(f"{prefix}{suffix}")
            else:
                raise ValueError(f"Invalid Slurm node suffix: {suffix}")
    return hosts


def slurm_topology(environ: Mapping[str, str]) -> tuple[int, list[str]]:
    """Validate the active Slurm step and resolve its two hostnames."""
    expected = {"SLURM_STEP_NUM_NODES": "2", "SLURM_STEP_NUM_TASKS": "2", "SLURM_LOCALID": "0"}
    for name, value in expected.items():
        if environ.get(name) != value:
            raise ValueError(
                f"Requires two Slurm nodes and one task per node: {name} must be {value}"
            )
    rank = int(environ["SLURM_NODEID"])
    if rank not in (0, 1) or int(environ["SLURM_PROCID"]) != rank:
        raise ValueError("Slurm process rank must equal node rank (0 or 1)")
    hosts = _expand_nodelist(environ["SLURM_STEP_NODELIST"])
    if len(hosts) != 2 or len(set(hosts)) != 2:
        raise ValueError(f"Expected two distinct Slurm step hosts, got {hosts}")
    return rank, hosts


def wait_for_signal(
    connection: socket.socket,
    expected: bytes,
    timeout: float,
    check: Callable[[], None],
) -> None:
    """Wait for one protocol message while checking the locally owned processes."""
    deadline = time.monotonic() + timeout
    received = bytearray()
    while len(received) < len(expected):
        check()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Peer did not send {expected!r} within {timeout}s")
        if not select.select([connection], [], [], min(1.0, remaining))[0]:
            continue
        chunk = connection.recv(len(expected) - len(received))
        if not chunk:
            raise RuntimeError(f"Peer exited before sending {expected!r}")
        received.extend(chunk)
    if received != expected:
        raise RuntimeError(f"Expected peer message {expected!r}, received {bytes(received)!r}")


def check_peer(connection: socket.socket, allowed: bytes = b"") -> bytes:
    """Fail on peer exit; consume and return an explicitly allowed readiness byte.

    Args:
        connection: Authenticated control socket.
        allowed: Readiness bytes permitted at this protocol stage. Consuming
            readiness allows subsequent polls to detect EOF behind it.
    """
    if select.select([connection], [], [], 0)[0]:
        message = connection.recv(1, socket.MSG_PEEK)
        if not message or message[0] not in allowed:
            raise RuntimeError(f"Peer task stopped during test work (message={message!r})")
        return connection.recv(1)
    return b""


@contextmanager
def shared_log_directory(
    rank: int, connection: socket.socket, base: Path, timeout: float = 300
) -> Iterator[Path]:
    """Share one runtime directory on the nodes' shared working filesystem.

    Args:
        rank: Node rank, 0 for coordinator and 1 for generation.
        connection: Authenticated control connection.
        base: Shared root for runtime logs and the allocation's private control key.
        timeout: Log-path handoff budget in seconds.
    """
    previous_timeout = connection.gettimeout()
    connection.settimeout(timeout)
    directory = None
    published = False
    try:
        if rank == 0:
            base.mkdir(parents=True, exist_ok=True)
            directory = Path(tempfile.mkdtemp(dir=base.resolve()))
            payload = json.dumps(str(directory)).encode()
            if len(payload) >= 8192:
                raise ValueError("Shared log directory path is too long")
            published = True
            connection.sendall(payload + b"\n")
            wait_for_signal(connection, b"L", timeout, lambda: None)
            if not (directory / "node-1.ready").is_file():
                raise RuntimeError("Both nodes must access the same shared log directory")
        else:
            payload = bytearray()
            while len(payload) < 8192:
                chunk = connection.recv(1)
                if not chunk:
                    raise RuntimeError("Coordinator exited before sharing the log directory")
                if chunk == b"\n":
                    break
                payload.extend(chunk)
            else:
                raise ValueError("Shared log directory path is too long")
            candidate = Path(json.loads(payload)).resolve()
            if candidate.parent != base.resolve() or not candidate.is_dir():
                raise RuntimeError(f"Coordinator log directory is not under {base}: {candidate}")
            directory = candidate
            (directory / "node-1.ready").touch()
            connection.sendall(b"L")
        connection.settimeout(previous_timeout)
        yield directory
    finally:
        connection.settimeout(previous_timeout)
        if directory is not None and rank == 0:
            if not published or (
                (directory / "archive.complete").is_file() and (directory / "node-1.done").is_file()
            ):
                shutil.rmtree(directory, ignore_errors=True)
            else:
                print(f"Cleanup incomplete; retaining logs in {directory}", flush=True)


def _append_status(directory: Path, message: str) -> None:
    try:
        with (directory / "archive_status.log").open("a") as stream:
            stream.write(message + "\n")
    except OSError as error:
        print(f"Could not record archive status in {directory}: {error}: {message}", flush=True)


def archive_logs(directory: Path, destination: Path) -> None:
    """Copy all available logs, retaining sources on any incomplete archival.

    Args:
        directory: Shared runtime log directory.
        destination: Persistent pytest artifact directory.
    """
    failed = False
    status = directory / "archive_status.log"
    try:
        destination.mkdir(parents=True, exist_ok=True)
        _append_status(destination, "Archive in progress")
    except OSError as error:
        _append_status(directory, f"Could not create archive destination: {error}")
        return
    closed = all((directory / f"node-{rank}.closed").is_file() for rank in (0, 1))
    if not closed:
        _append_status(directory, "Incomplete archive: not all log writers confirmed closure")

    def copy(path: Path) -> None:
        nonlocal failed
        try:
            shutil.copy2(path, destination / path.name)
        except OSError as error:
            failed = True
            message = f"Could not archive {path}: {error}"
            print(message, flush=True)
            _append_status(directory, message)
            _append_status(destination, message)

    if status.exists():
        copy(status)
    for path in sorted(directory.glob("*.log")):
        if path != status:
            copy(path)
    if status.exists():
        copy(status)
    if closed and not failed and not status.exists():
        try:
            (destination / "archive_status.log").unlink(missing_ok=True)
            (directory / "archive.complete").touch()
        except OSError as error:
            _append_status(directory, f"Could not confirm archive completion: {error}")
            _append_status(destination, str(error))


@contextmanager
def log_writer_stack(
    rank: int, connection: socket.socket, directory: Path, timeout: float, *, destination: Path
) -> Iterator[ExitStack]:
    """Close servers and archive before allowing the generation task to exit.

    Args:
        rank: Node rank (0 or 1).
        connection: Authenticated peer connection, half-closed on teardown.
        directory: Shared runtime log directory.
        timeout: Single peer teardown budget in seconds, after local servers close.
        destination: Persistent archive location, written only by rank 0.
    """
    servers = ExitStack()
    try:
        yield servers
    finally:
        closed = False
        try:
            servers.close()
            closed = True
        finally:
            _finish_log_writers(rank, connection, directory, timeout, closed, destination)


def _wait_for_marker(directory: Path, names: tuple[str, ...], deadline: float) -> bool:
    while not any((directory / name).exists() for name in names):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.1, remaining))
    return True


def _finish_log_writers(
    rank: int,
    connection: socket.socket,
    directory: Path,
    timeout: float,
    closed: bool,
    destination: Path,
) -> None:
    """Publish local writer state, then synchronize archival within one deadline."""
    deadline = time.monotonic() + timeout
    try:
        connection.shutdown(socket.SHUT_WR)
    except OSError:
        pass
    try:
        if closed or rank == 1:
            (directory / f"node-{rank}.{'closed' if closed else 'failed'}").touch()
        if not closed:
            _append_status(directory, f"Incomplete archive: node {rank} server teardown failed")
        if rank == 0:
            if not _wait_for_marker(directory, ("node-1.closed", "node-1.failed"), deadline):
                _append_status(directory, "Generation log writer did not confirm closure")
            archive_logs(directory, destination)
            (directory / "archive.finished").touch()
            if not _wait_for_marker(directory, ("node-1.done",), deadline):
                _append_status(directory, "Generation task did not acknowledge archive completion")
        else:
            if not _wait_for_marker(directory, ("archive.finished",), deadline):
                _append_status(directory, "Coordinator did not confirm archive completion")
            (directory / "node-1.done").touch()
    except OSError as error:
        _append_status(directory, f"Log teardown incomplete: {error}")


@contextmanager
def _control_key(rank: int, base: Path, identity: bytes, deadline: float) -> Iterator[bytes]:
    """Share a random key through an account-private, allocation-scoped directory."""
    directory = base.resolve() / f".control-{identity.hex()}"
    key_path = directory / "key"
    if rank == 0:
        base.mkdir(parents=True, exist_ok=True)
        if directory.is_symlink():
            directory.unlink()
        elif directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(mode=0o700)
        directory.chmod(0o700)
    try:
        if rank == 0:
            key = secrets.token_bytes(32)
            descriptor = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(key)
        else:
            while True:
                try:
                    permissions = directory.lstat()
                    if (
                        not stat.S_ISDIR(permissions.st_mode)
                        or permissions.st_uid != os.getuid()
                        or permissions.st_mode & 0o077
                    ):
                        raise PermissionError(
                            "Control key directory must be private to the QA account"
                        )
                    key = key_path.read_bytes()
                    if len(key) == 32:
                        break
                except FileNotFoundError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Coordinator did not publish its control key")
                time.sleep(0.1)
        yield key
    finally:
        if rank == 0:
            key_path.unlink(missing_ok=True)
            shutil.rmtree(directory, ignore_errors=True)


def _authenticate_peer(connection: socket.socket, rank: int, key: bytes, identity: bytes) -> None:
    """Prove knowledge of the shared key in both directions using a fresh challenge."""
    deadline = time.monotonic() + (connection.gettimeout() or 5)

    def receive() -> bytes:
        try:
            return recv_exact(connection, 32, max(0, deadline - time.monotonic()))
        except EOFError as error:
            raise ConnectionError("Peer disconnected during authentication") from error

    if rank == 0:
        challenge = secrets.token_bytes(32)
        connection.sendall(challenge)
        if not hmac.compare_digest(
            receive(), hmac.digest(key, b"generation" + challenge + identity, "sha256")
        ):
            raise PermissionError("Control peer authentication failed")
        connection.sendall(hmac.digest(key, b"context" + challenge + identity, "sha256"))
    else:
        challenge = receive()
        connection.sendall(hmac.digest(key, b"generation" + challenge + identity, "sha256"))
        if not hmac.compare_digest(
            receive(), hmac.digest(key, b"context" + challenge + identity, "sha256")
        ):
            raise PermissionError("Coordinator authentication failed")


def _retryable_connection_error(error: OSError) -> bool:
    if isinstance(error, socket.gaierror):
        return error.errno == socket.EAI_AGAIN
    return isinstance(error, (ConnectionError, TimeoutError, FileNotFoundError)) or error.errno in (
        errno.EHOSTUNREACH,
        errno.ENETUNREACH,
    )


@contextmanager
def peer_connection(
    rank: int, host: str, port: int, test_id: str, base: Path, timeout: float = 300
) -> Iterator[socket.socket]:
    """Authenticate both tasks in the same Slurm job, step, and selected test.

    Args:
        rank: Node rank, 0 for coordinator or 1 for generation.
        host: Routable coordinator hostname used by rank 1.
        port: Control listener port; rank 0 binds all interfaces.
        test_id: Pytest node ID scoped to this invocation.
        base: Shared filesystem root holding logs and the private control key.
        timeout: Overall key publication, connection and authentication budget.
    """
    deadline = time.monotonic() + timeout
    step = os.environ.get("SLURM_STEP_ID") or os.environ["SLURM_STEPID"]
    identity = hashlib.sha256(f"{os.environ['SLURM_JOB_ID']}:{step}:{test_id}".encode()).digest()
    if rank == 0:
        with _control_key(rank, base, identity, deadline) as key, socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("", port))
            listener.listen(4)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("No authenticated generation task connected")
                listener.settimeout(remaining)
                try:
                    connection, _ = listener.accept()
                except TimeoutError as error:
                    raise TimeoutError("No authenticated generation task connected") from error
                try:
                    connection.settimeout(min(5, max(0.001, deadline - time.monotonic())))
                    _authenticate_peer(connection, rank, key, identity)
                    break
                except (ConnectionError, PermissionError, TimeoutError):
                    connection.close()
                    print("Rejected unauthenticated stress control peer", flush=True)
            # A retry cannot read this attempt's key after its peer has paired.
            (base.resolve() / f".control-{identity.hex()}" / "key").unlink(missing_ok=True)
            with connection:
                connection.settimeout(5)
                yield connection
    else:
        last_error = None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Could not authenticate with coordinator at {host}:{port}"
                ) from last_error
            connection = None
            try:
                with _control_key(rank, base, identity, deadline) as key:
                    remaining = deadline - time.monotonic()
                    connection = socket.create_connection(
                        (host, port), timeout=min(5, max(0.001, remaining))
                    )
                    connection.settimeout(min(5, max(0.001, deadline - time.monotonic())))
                    _authenticate_peer(connection, rank, key, identity)
                break
            except OSError as error:
                if connection is not None:
                    connection.close()
                # A stale key can fail authentication while the coordinator restarts.
                if not _retryable_connection_error(error) and not (
                    isinstance(error, PermissionError) and "authentication failed" in str(error)
                ):
                    raise
                last_error = error
                time.sleep(min(1, max(0, deadline - time.monotonic())))
        with connection:
            connection.settimeout(5)
            yield connection
