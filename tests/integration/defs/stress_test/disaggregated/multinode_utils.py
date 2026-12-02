# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded coordination for two-node stress tests with one pytest task per node."""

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


def check_peer(connection: socket.socket) -> None:
    """Fail if the peer task exits or sends an unexpected message during load."""
    if select.select([connection], [], [], 0)[0]:
        message = connection.recv(1, socket.MSG_PEEK)
        raise RuntimeError(f"Peer task stopped during stress work (message={message!r})")


@contextmanager
def shared_log_directory(
    rank: int, connection: socket.socket, base: Path, timeout: float = 300
) -> Iterator[Path]:
    """Share one runtime directory on the nodes' shared working filesystem."""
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
        if directory is not None:
            (directory / f"node-{rank}.done").touch()
            if rank == 0:
                deadline = time.monotonic() + timeout
                while published and not (directory / "node-1.done").exists():
                    if time.monotonic() >= deadline:
                        print(f"Peer cleanup incomplete; retaining logs in {directory}", flush=True)
                        break
                    time.sleep(0.1)
                else:
                    if not published or (directory / "archive.complete").is_file():
                        shutil.rmtree(directory)
                    else:
                        print(f"Archive incomplete; retaining logs in {directory}", flush=True)


def archive_logs(directory: Path, destination: Path) -> None:
    """Retain source logs unless closed writers were archived without copy errors."""
    destination.mkdir(parents=True, exist_ok=True)
    closed = all((directory / f"node-{rank}.closed").is_file() for rank in (0, 1))
    if not closed:
        (directory / "archive_status.log").write_text(
            "Incomplete archive: not all log writers confirmed closure.\n"
        )
    for path in sorted(directory.glob("*.log")):
        shutil.copy2(path, destination / path.name)
    if closed and not (directory / "archive_status.log").exists():
        (directory / "archive.complete").touch()


@contextmanager
def log_writer_stack(
    rank: int, connection: socket.socket, directory: Path, timeout: float
) -> Iterator[ExitStack]:
    """Publish closure only after every server context finishes teardown successfully."""
    servers = ExitStack()
    try:
        yield servers
    finally:
        closed = False
        try:
            servers.close()
            closed = True
        finally:
            finish_log_writers(rank, connection, directory, timeout, closed=closed)


def finish_log_writers(
    rank: int,
    connection: socket.socket,
    directory: Path,
    timeout: float = 300,
    *,
    closed: bool = True,
) -> None:
    """Close local writers before archiving, releasing a peer waiting for completion."""
    try:
        connection.shutdown(socket.SHUT_WR)
    except OSError:
        pass
    (directory / f"node-{rank}.{'closed' if closed else 'failed'}").touch()
    if not closed:
        (directory / "archive_status.log").write_text(
            f"Incomplete archive: node {rank} server teardown failed.\n"
        )
    if rank == 0:
        deadline = time.monotonic() + timeout
        while not (directory / "node-1.closed").exists():
            if (directory / "node-1.failed").exists():
                break
            if time.monotonic() >= deadline:
                (directory / "archive_status.log").write_text(
                    "Incomplete archive: generation log writer did not confirm closure.\n"
                )
                print(
                    f"Generation log writer did not close; archiving available logs in {directory}",
                    flush=True,
                )
                break
            time.sleep(0.1)


@contextmanager
def _control_key(rank: int, base: Path, identity: bytes, deadline: float) -> Iterator[bytes]:
    """Share a random key through an account-private, allocation-scoped directory."""
    directory = base.resolve() / f".control-{identity.hex()}"
    key_path = directory / "key"
    if rank == 0:
        base.mkdir(parents=True, exist_ok=True)
        directory.mkdir(mode=0o700)
    try:
        if rank == 0:
            key = secrets.token_bytes(32)
            descriptor = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(key)
        else:
            while True:
                try:
                    permissions = directory.stat()
                    if (
                        permissions.st_uid != os.getuid()
                        or stat.S_IMODE(permissions.st_mode) != 0o700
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
            directory.rmdir()


def _authenticate_peer(connection: socket.socket, rank: int, key: bytes, identity: bytes) -> None:
    """Prove knowledge of the shared key in both directions using a fresh challenge."""
    deadline = time.monotonic() + (connection.gettimeout() or 5)

    def receive() -> bytes:
        payload = bytearray()
        while len(payload) < 32:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Control peer authentication timed out")
            connection.settimeout(remaining)
            chunk = connection.recv(32 - len(payload))
            if not chunk:
                raise ConnectionError("Peer disconnected during authentication")
            payload.extend(chunk)
        return bytes(payload)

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


@contextmanager
def peer_connection(
    rank: int, host: str, port: int, test_id: str, base: Path, timeout: float = 300
) -> Iterator[socket.socket]:
    """Authenticate both tasks within the same Slurm job, step, and selected test."""
    deadline = time.monotonic() + timeout
    step = os.environ.get("SLURM_STEP_ID") or os.environ["SLURM_STEPID"]
    identity = hashlib.sha256(f"{os.environ['SLURM_JOB_ID']}:{step}:{test_id}".encode()).digest()
    with _control_key(rank, base, identity, deadline) as key:
        if rank == 0:
            with socket.socket() as listener:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((host, port))
                listener.listen(4)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("No authenticated generation task connected")
                    listener.settimeout(remaining)
                    connection, _ = listener.accept()
                    connection.settimeout(min(5, remaining))
                    try:
                        _authenticate_peer(connection, rank, key, identity)
                        break
                    except (ConnectionError, PermissionError, TimeoutError):
                        connection.close()
                        print("Rejected unauthenticated stress control peer", flush=True)
        else:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Could not connect to coordinator at {host}:{port}")
                try:
                    connection = socket.create_connection((host, port), timeout=min(5, remaining))
                    break
                except (ConnectionRefusedError, TimeoutError):
                    time.sleep(min(1, remaining))
        with connection:
            connection.settimeout(5)
            if rank == 1:
                _authenticate_peer(connection, rank, key, identity)
            yield connection
