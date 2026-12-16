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
"""CPU unit tests for MPI torch.distributed bootstrap in initialization.py."""

from __future__ import annotations

import fcntl
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator, MutableMapping
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import psutil
import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.distributed import initialization

pytestmark = pytest.mark.cpu_only

_DIST_ENV_VARS = ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "GLOO_SOCKET_IFNAME")


class _InProcessWorld:
    """Thread-synchronized in-process stand-in for an MPI intracomm."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._lock = threading.Lock()
        self._bcast_barrier = threading.Barrier(world_size)
        self._allgather_barrier = threading.Barrier(world_size)
        self._allreduce_barrier = threading.Barrier(world_size)
        self._bcast_value = None
        self._allgather_values: list[object] = [None] * world_size
        self._allreduce_values: list[int] = [0] * world_size

    def make_comm(self, rank: int) -> _InProcessComm:
        return _InProcessComm(self, rank)

    def _wait(self, barrier: threading.Barrier) -> None:
        try:
            barrier.wait(timeout=10.0)
        except threading.BrokenBarrierError as exc:
            raise AssertionError("MPI collective stranded or timed out") from exc

    def bcast(self, rank: int, obj: object, root: int = 0) -> object:
        if rank == root:
            self._bcast_value = obj
        self._wait(self._bcast_barrier)
        result = self._bcast_value
        self._wait(self._bcast_barrier)
        return result

    def allgather(self, rank: int, obj: object) -> list[object]:
        with self._lock:
            self._allgather_values[rank] = obj
        self._wait(self._allgather_barrier)
        result = list(self._allgather_values)
        self._wait(self._allgather_barrier)
        return result

    def allreduce(self, rank: int, val: int) -> int:
        with self._lock:
            self._allreduce_values[rank] = val
        self._wait(self._allreduce_barrier)
        total = sum(self._allreduce_values)
        self._wait(self._allreduce_barrier)
        return total


class _InProcessComm:
    """Per-rank view of ``_InProcessWorld``."""

    def __init__(self, world: _InProcessWorld, rank: int) -> None:
        self._world = world
        self._rank = rank

    def Get_rank(self) -> int:
        return self._rank

    def Get_size(self) -> int:
        return self._world.world_size

    def bcast(self, obj: object, root: int = 0) -> object:
        return self._world.bcast(self._rank, obj, root=root)

    def allgather(self, obj: object) -> list[object]:
        return self._world.allgather(self._rank, obj)

    def allreduce(self, val: int) -> int:
        return self._world.allreduce(self._rank, val)


class _ThreadLocalEnviron(MutableMapping[str, str]):
    """Per-rank os.environ mapping so concurrent rank threads isolate env mutations."""

    def __init__(self, base: MutableMapping[str, str], tls: threading.local) -> None:
        self._base = base
        self._tls = tls

    def _mapping(self) -> MutableMapping[str, str]:
        return getattr(self._tls, "env", self._base)

    def __getitem__(self, key: str) -> str:
        return self._mapping()[key]

    def __setitem__(self, key: str, value: str) -> None:
        self._mapping()[key] = value

    def __delitem__(self, key: str) -> None:
        del self._mapping()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._mapping())

    def __len__(self) -> int:
        return len(self._mapping())


class _ScopedOs:
    """OS module proxy for initialization.py that isolates os.environ per rank thread."""

    def __init__(self, environ: MutableMapping[str, str]) -> None:
        self.environ = environ

    def __getattr__(self, name: str):
        return getattr(os, name)


class _TestTcpListener:
    """Local TCP listener: either accepts silently (tarpit) or sends fixed wrong bytes (decoy)."""

    def __init__(self, payload: bytes | None = None) -> None:
        self._payload = payload
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self._sock.settimeout(0.05)
        self.port = self._sock.getsockname()[1]
        self._held: list[socket.socket] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if self._payload is None:
                self._held.append(conn)
            else:
                try:
                    conn.sendall(self._payload)
                except OSError:
                    pass
                finally:
                    conn.close()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        for conn in self._held:
            conn.close()
        self._sock.close()

    def __enter__(self) -> _TestTcpListener:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class _FixedSourceUdpSocket:
    """UDP route-probe socket stub returning a configured local IP or raising OSError."""

    def __init__(self, local_ip: str | None) -> None:
        self._local_ip = local_ip

    def connect(self, _addr: object) -> None:
        if self._local_ip is None:
            raise OSError("no default route")

    def getsockname(self) -> tuple[str, int]:
        assert self._local_ip is not None
        return (self._local_ip, 0)

    def __enter__(self) -> _FixedSourceUdpSocket:
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass


class _ProxyConn:
    """Wraps a real TCP socket while reporting the simulated peer local source IP."""

    def __init__(
        self,
        inner: socket.socket,
        source_ip: str,
        *,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self._inner = inner
        self._source_ip = source_ip
        self._on_close = on_close

    def getsockname(self) -> tuple[str, int]:
        return (self._source_ip, self._inner.getsockname()[1])

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def __enter__(self) -> _ProxyConn:
        self._inner.__enter__()
        return self

    def __exit__(self, *exc_info: object) -> None:
        try:
            self._inner.__exit__(*exc_info)
        finally:
            if self._on_close is not None:
                self._on_close()


def _clear_dist_env(monkeypatch) -> None:
    for key in _DIST_ENV_VARS:
        monkeypatch.delenv(key, raising=False)


def _patch_udp_route_probe(monkeypatch, local_ip: str | None) -> None:
    orig_socket = socket.socket

    def fake_socket(family=socket.AF_INET, sock_type=socket.SOCK_STREAM, *args, **kwargs):
        if sock_type == socket.SOCK_DGRAM:
            return _FixedSourceUdpSocket(local_ip)
        return orig_socket(family, sock_type, *args, **kwargs)

    monkeypatch.setattr(socket, "socket", fake_socket)


def _patch_loopback_redirects(
    monkeypatch,
    redirect_hosts: Collection[str],
    *,
    reject_hosts: Collection[str] = ("127.0.1.1",),
) -> list[str]:
    """Redirect simulated remote candidate IPs to 127.0.0.1 and reject remote loopback."""
    orig_create_connection = socket.create_connection
    orig_tcp_store = dist.TCPStore
    probed_hosts: list[str] = []

    def fake_create_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, *args, **kwargs):
        host, port = address
        probed_hosts.append(host)
        if host in reject_hosts:
            raise ConnectionRefusedError("remote cannot reach loopback")
        if host in redirect_hosts:
            return _ProxyConn(
                orig_create_connection(("127.0.0.1", port), timeout=timeout),
                host,
            )
        return orig_create_connection(address, timeout=timeout, *args, **kwargs)

    def wrapped_tcp_store(host_name, port, *args, **kwargs):
        if host_name in redirect_hosts:
            return orig_tcp_store("127.0.0.1", port, *args, **kwargs)
        return orig_tcp_store(host_name, port, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", fake_create_connection)
    monkeypatch.setattr(dist, "TCPStore", wrapped_tcp_store)
    return probed_hosts


def _invoke_bootstrap(kind: str, world_size: int) -> None:
    if kind == "cutedsl":
        initialization.ensure_cutedsl_torch_distributed(world_size)
    elif kind == "deepgemm":
        initialization.ensure_deepgemm_torch_distributed()
    else:
        raise ValueError(f"unknown bootstrap kind: {kind}")


def _run_in_process_ranks(
    monkeypatch,
    *,
    hostnames: list[str],
    gethostbyname: Callable[[str], str],
    target: Callable[[], None],
    patch_cuda: bool = True,
) -> tuple[
    dict[int, dict[str, object]],
    dict[int, str | None],
    dict[int, dict[str, str]],
    dict[int, BaseException],
]:
    """Run ``target`` concurrently across an in-process MPI world and collect results/errors."""
    import tensorrt_llm._utils as utils

    world_size = len(hostnames)
    world = _InProcessWorld(world_size)
    tls = threading.local()
    base_env = dict(os.environ)
    captured: dict[int, dict[str, object]] = {}
    gloo_env_during_init: dict[int, str | None] = {}
    rank_envs: dict[int, dict[str, str]] = {rank: dict(base_env) for rank in range(world_size)}
    errors: dict[int, BaseException] = {}
    scoped_environ = _ThreadLocalEnviron(os.environ, tls)

    def fake_init_pg(**kwargs):
        captured[tls.rank] = kwargs
        gloo_env_during_init[tls.rank] = scoped_environ.get("GLOO_SOCKET_IFNAME")

    monkeypatch.setattr(socket, "gethostname", lambda: tls.hostname)
    monkeypatch.setattr(socket, "gethostbyname", gethostbyname)
    monkeypatch.setattr(utils, "mpi_comm", lambda: tls.comm)
    monkeypatch.setattr(utils, "mpi_rank", lambda: tls.rank)
    monkeypatch.setattr(utils, "mpi_world_size", lambda: world_size)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", fake_init_pg)
    if patch_cuda:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def run_rank(rank: int, hostname: str) -> None:
        tls.rank = rank
        tls.hostname = hostname
        tls.env = rank_envs[rank]
        tls.comm = world.make_comm(rank)
        try:
            target()
        except BaseException as exc:
            errors[rank] = exc

    threads = [
        threading.Thread(target=run_rank, args=(rank, hostname))
        for rank, hostname in enumerate(hostnames)
    ]
    orig_init_os = initialization.os
    initialization.os = _ScopedOs(scoped_environ)  # type: ignore[assignment]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15.0)
            assert not thread.is_alive(), "bootstrap rank thread timed out"
    finally:
        initialization.os = orig_init_os

    return captured, gloo_env_during_init, rank_envs, errors


def test_deepgemm_bootstrap_uses_sub_communicator_launcher_and_errors(monkeypatch):
    """DeepGEMM uses mpi_comm(), propagates MPI errors, honors matching MASTER_ADDR, and bcasts failures."""
    import tensorrt_llm._utils as utils

    class _PoisonCommWorld:
        def Get_rank(self):
            raise AssertionError("MPI.COMM_WORLD must not be queried")

        def Get_size(self):
            raise AssertionError("MPI.COMM_WORLD must not be queried")

        def Split_type(self, *_args, **_kwargs):
            raise AssertionError("MPI.COMM_WORLD.Split_type must not be called")

        def bcast(self, *_args, **_kwargs):
            raise AssertionError("MPI.COMM_WORLD.bcast must not be called")

    monkeypatch.setitem(
        sys.modules,
        "mpi4py",
        SimpleNamespace(MPI=SimpleNamespace(COMM_WORLD=_PoisonCommWorld(), COMM_TYPE_SHARED=1)),
    )
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 5)
    monkeypatch.setenv("MASTER_ADDR", "outer-launcher")
    monkeypatch.setenv("MASTER_PORT", "29400")
    monkeypatch.setenv("RANK", "5")
    monkeypatch.setenv("WORLD_SIZE", "8")

    # Genuine MPI rank-query errors propagate rather than silently returning.
    monkeypatch.setattr(
        utils,
        "mpi_world_size",
        MagicMock(side_effect=RuntimeError("communicator failure")),
    )
    with pytest.raises(RuntimeError, match="communicator failure"):
        initialization.ensure_deepgemm_torch_distributed()

    # Sub-communicator rendezvous across 2 ranks without touching MPI.COMM_WORLD or os.environ.
    captured, _gloo_env, rank_envs, errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["same-node", "same-node"],
        gethostbyname=lambda _name: "127.0.0.1",
        target=initialization.ensure_deepgemm_torch_distributed,
        patch_cuda=False,
    )
    assert not errors, f"unexpected rank errors: {errors}"
    assert set(captured.keys()) == {0, 1}
    assert captured[0]["world_size"] == 2
    assert captured[1]["world_size"] == 2
    assert captured[1]["device_id"] == torch.device("cuda", 5)
    assert captured[0]["store"].port == captured[1]["store"].port
    captured[0]["store"].set("subcomm-key", "ok")
    assert captured[1]["store"].get("subcomm-key") == b"ok"
    for env in rank_envs.values():
        assert env["MASTER_ADDR"] == "outer-launcher"
        assert env["MASTER_PORT"] == "29400"
        assert env["RANK"] == "5"
        assert env["WORLD_SIZE"] == "8"

    # Matching launcher env control: honors MASTER_ADDR on a fresh port without mutating env.
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.2")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    captured, _gloo_env, rank_envs, errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["same-node", "same-node"],
        gethostbyname=lambda _name: "127.0.0.1",
        target=initialization.ensure_deepgemm_torch_distributed,
        patch_cuda=False,
    )
    assert not errors, f"unexpected launcher rank errors: {errors}"
    assert captured[0]["store"].host == "127.0.0.2"
    assert captured[0]["store"].port != 29500
    assert captured[1]["store"].port == captured[0]["store"].port
    assert all(env["MASTER_PORT"] == "29500" for env in rank_envs.values())

    # Rank-0 store failure propagates through the broadcast so peers raise together.
    monkeypatch.setattr(dist, "TCPStore", MagicMock(side_effect=RuntimeError("bind failed")))
    captured, _gloo_env, _rank_envs, fail_errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["same-node", "same-node"],
        gethostbyname=lambda _name: "127.0.0.1",
        target=initialization.ensure_deepgemm_torch_distributed,
        patch_cuda=False,
    )
    assert set(fail_errors.keys()) == {0, 1}
    assert all(type(exc) is RuntimeError for exc in fail_errors.values())
    assert not captured


def test_cutedsl_multinode_loopback_probe_skips_tarpit_decoy_and_ambiguous_nics(monkeypatch):
    """CuTe DSL bounds tarpits, skips bad/ambiguous/1-char NICs, preserves first-IPv4 multi-IP, and stops early."""
    _clear_dist_env(monkeypatch)

    # Feed raw platform tuples through real psutil.net_if_addrs() so its family-sorting
    # wrapper runs on the IPv6-first mixed-family interface too.
    raw_if_addrs = [
        ("lo", int(socket.AF_INET), "127.0.0.1", None, None, None),
        ("lo", int(socket.AF_INET6), "::1", None, None, None),
        ("eth_decoy", int(socket.AF_INET), "10.254.0.3", None, None, None),
        ("eth_tarpit", int(socket.AF_INET), "10.254.0.4", None, None, None),
        ("eth_multi", int(socket.AF_INET), "10.254.0.9", None, None, None),
        ("eth_multi", int(socket.AF_INET), "10.254.0.5", None, None, None),
        ("eth_mixed", int(socket.AF_INET6), "fe80::1%eth_mixed", None, None, None),
        ("eth_mixed", int(socket.AF_INET), "10.254.0.6", None, None, None),
        ("a", int(socket.AF_INET), "10.254.0.7", None, None, None),
        ("eth_good", int(socket.AF_INET), "10.254.0.2", None, None, None),
        ("eth_good", int(socket.AF_INET), "10.254.0.12", None, None, None),
        ("eth_unused", int(socket.AF_INET), "10.254.0.8", None, None, None),
    ]
    fake_stats = {name: SimpleNamespace(isup=True) for name, *_ in raw_if_addrs}

    with (
        _TestTcpListener(payload=b"wrong-nonce-1234") as decoy,
        _TestTcpListener(payload=None) as tarpit,
    ):
        orig_create_connection = socket.create_connection
        orig_tcp_store = dist.TCPStore
        probed_hosts: list[str] = []
        probed_ports: list[int] = []
        tarpit_durations: list[float] = []
        master_fds: list[int] = []

        def fake_create_connection(
            address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, *args, **kwargs
        ):
            host, port = address
            probed_hosts.append(host)
            probed_ports.append(port)
            if host in ("127.0.1.1", "10.254.0.9"):
                raise ConnectionRefusedError("simulated unreachable address")
            if host == "10.254.0.3":
                return _ProxyConn(
                    orig_create_connection(("127.0.0.1", decoy.port), timeout=timeout),
                    "10.254.0.3",
                )
            if host == "10.254.0.4":
                probe_start = time.monotonic()
                return _ProxyConn(
                    orig_create_connection(("127.0.0.1", tarpit.port), timeout=timeout),
                    "10.254.0.4",
                    on_close=lambda: tarpit_durations.append(time.monotonic() - probe_start),
                )
            if host in ("10.254.0.5", "10.254.0.6", "10.254.0.7", "10.254.0.2"):
                return _ProxyConn(
                    orig_create_connection(("127.0.0.1", port), timeout=timeout),
                    host,
                )
            return orig_create_connection(address, timeout=timeout, *args, **kwargs)

        def wrapped_tcp_store(host_name, port, *args, **kwargs):
            if kwargs.get("is_master", False):
                if "master_listen_fd" in kwargs:
                    master_fds.append(kwargs["master_listen_fd"])
                return orig_tcp_store("127.0.0.1", port, *args, **kwargs)
            if host_name == "10.254.0.2":
                return orig_tcp_store("127.0.0.1", port, *args, **kwargs)
            return orig_tcp_store(host_name, port, *args, **kwargs)

        monkeypatch.setattr(psutil._psplatform, "net_if_addrs", lambda: list(raw_if_addrs))
        monkeypatch.setattr(psutil, "net_if_stats", lambda: fake_stats)
        _patch_udp_route_probe(monkeypatch, None)
        monkeypatch.setattr(socket, "create_connection", fake_create_connection)
        monkeypatch.setattr(dist, "TCPStore", wrapped_tcp_store)

        captured, gloo_env, rank_envs, errors = _run_in_process_ranks(
            monkeypatch,
            hostnames=["node0", "node1"],
            gethostbyname=lambda _name: "127.0.1.1",
            target=lambda: initialization.ensure_cutedsl_torch_distributed(2),
        )

        assert not errors, f"unexpected rank errors: {errors}"
        assert len(tarpit_durations) == 1
        assert tarpit_durations[0] < 5.0, (
            f"tarpit probe was not bounded: took {tarpit_durations[0]:.2f}s"
        )
        assert set(captured.keys()) == {0, 1}
        assert len(master_fds) == 1
        assert "10.254.0.5" in probed_hosts
        assert "10.254.0.6" in probed_hosts
        assert "10.254.0.7" in probed_hosts
        assert "10.254.0.8" not in probed_hosts
        store0 = captured[0]["store"]
        store1 = captured[1]["store"]
        assert store0.port == probed_ports[0]
        assert store1.port == store0.port
        store0.set("handoff-key", "handoff-ok")
        assert store1.get("handoff-key") == b"handoff-ok"
        assert gloo_env == {0: "eth_good", 1: "eth_good"}
        assert all("GLOO_SOCKET_IFNAME" not in env for env in rank_envs.values())


def test_cutedsl_gloo_ifname_override_and_byte_length_handling(monkeypatch):
    """1-byte GLOO_SOCKET_IFNAME is overridden & restored on both CuTe DSL paths; >1-byte is preserved."""
    _clear_dist_env(monkeypatch)

    fake_addrs = {"eth_good": [SimpleNamespace(family=socket.AF_INET, address="10.254.0.2")]}
    fake_stats = {"eth_good": SimpleNamespace(isup=True)}
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: fake_addrs)
    monkeypatch.setattr(psutil, "net_if_stats", lambda: fake_stats)
    _patch_udp_route_probe(monkeypatch, "10.254.0.2")
    _patch_loopback_redirects(monkeypatch, {"10.254.0.2"})

    # Path 1: loopback rank 0 with 1-byte GLOO_SOCKET_IFNAME="a" overrides & restores "a".
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "a")
    _captured, gloo_env, rank_envs, errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["node0", "node1"],
        gethostbyname=lambda _name: "127.0.1.1",
        target=lambda: initialization.ensure_cutedsl_torch_distributed(2),
    )
    assert not errors, f"unexpected errors (loopback rank 0, 1-byte env): {errors}"
    assert gloo_env == {0: "eth_good", 1: "eth_good"}
    assert all(env.get("GLOO_SOCKET_IFNAME") == "a" for env in rank_envs.values())

    # Path 2: routable rank 0 + loopback peer with 1-byte GLOO_SOCKET_IFNAME="a" overrides
    # peer during init and restores "a" afterward.
    _captured, gloo_env, rank_envs, errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["node0", "node1"],
        gethostbyname=lambda name: "10.254.0.2" if name == "node0" else "127.0.1.1",
        target=lambda: initialization.ensure_cutedsl_torch_distributed(2),
    )
    assert not errors, f"unexpected errors (routable rank 0, loopback peer): {errors}"
    assert gloo_env == {0: "a", 1: "eth_good"}
    assert all(env.get("GLOO_SOCKET_IFNAME") == "a" for env in rank_envs.values())

    # Multi-byte 1-character GLOO_SOCKET_IFNAME ("\u00e9" = 2 UTF-8 bytes) is honored by
    # ProcessGroupGloo (std::string::size() > 1) and must not be silently replaced.
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "\u00e9")
    _captured, gloo_env, rank_envs, errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["node0", "node1"],
        gethostbyname=lambda _name: "127.0.1.1",
        target=lambda: initialization.ensure_cutedsl_torch_distributed(2),
    )
    assert not errors, f"unexpected errors (2-byte UTF-8 env): {errors}"
    assert gloo_env == {0: "\u00e9", 1: "\u00e9"}
    assert all(env.get("GLOO_SOCKET_IFNAME") == "\u00e9" for env in rank_envs.values())


def test_cutedsl_ipv6_link_local_first_interface_is_rejected_for_global_first_nic(monkeypatch):
    """On IPv6-only NICs, a link-local-first NIC is skipped while a global-first NIC is accepted."""
    _clear_dist_env(monkeypatch)

    snic = SimpleNamespace
    fake_addrs = {
        "eth_v6_multi": [
            snic(family=socket.AF_INET6, address="fe80::1%eth_v6_multi"),
            snic(family=socket.AF_INET6, address="2001:db8::5"),
        ],
        "eth_v6_good": [
            snic(family=socket.AF_INET6, address="2001:db8::2"),
            snic(family=socket.AF_INET6, address="fe80::2%eth_v6_good"),
        ],
    }
    fake_stats = {name: SimpleNamespace(isup=True) for name in fake_addrs}
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: fake_addrs)
    monkeypatch.setattr(psutil, "net_if_stats", lambda: fake_stats)
    _patch_udp_route_probe(monkeypatch, None)
    probed_hosts = _patch_loopback_redirects(monkeypatch, {"2001:db8::5", "2001:db8::2"})

    _captured, gloo_env, rank_envs, errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["node0", "node1"],
        gethostbyname=lambda _name: "127.0.1.1",
        target=lambda: initialization.ensure_cutedsl_torch_distributed(2),
    )

    assert not errors, f"unexpected rank errors: {errors}"
    assert "2001:db8::5" in probed_hosts
    assert "2001:db8::2" in probed_hosts
    assert gloo_env == {0: "eth_v6_good", 1: "eth_v6_good"}
    assert all("GLOO_SOCKET_IFNAME" not in env for env in rank_envs.values())


def test_deepgemm_identical_hostnames_across_hosts_hands_off_listener(monkeypatch):
    """Identical hostnames across hosts still fall back to a reachable non-loopback address."""
    _clear_dist_env(monkeypatch)

    snic = SimpleNamespace
    fake_addrs = {
        "eth_good": [snic(family=socket.AF_INET, address="10.254.0.5")],
        "eth_unused": [snic(family=socket.AF_INET, address="10.254.0.8")],
    }
    fake_stats = {name: SimpleNamespace(isup=True) for name in fake_addrs}
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: fake_addrs)
    monkeypatch.setattr(psutil, "net_if_stats", lambda: fake_stats)
    _patch_udp_route_probe(monkeypatch, None)
    probed_hosts = _patch_loopback_redirects(monkeypatch, {"10.254.0.5"})

    captured, _gloo_env, _rank_envs, errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["worker", "worker"],
        gethostbyname=lambda _name: "127.0.1.1",
        target=initialization.ensure_deepgemm_torch_distributed,
    )

    assert not errors, f"unexpected rank errors: {errors}"
    assert "10.254.0.8" not in probed_hosts
    captured[0]["store"].set("same-host-key", "ok")
    assert captured[1]["store"].get("same-host-key") == b"ok"


@pytest.mark.parametrize("kind", ["cutedsl", "deepgemm"])
def test_multinode_loopback_no_reachable_address_raises_collectively(monkeypatch, kind):
    """When no candidate reaches rank 0's listener, every rank raises RuntimeError without stranding."""
    _clear_dist_env(monkeypatch)

    fake_addrs = {"eth0": [SimpleNamespace(family=socket.AF_INET, address="10.254.0.3")]}
    fake_stats = {"eth0": SimpleNamespace(isup=True)}
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: fake_addrs)
    monkeypatch.setattr(psutil, "net_if_stats", lambda: fake_stats)
    _patch_udp_route_probe(monkeypatch, None)
    monkeypatch.setattr(
        socket,
        "create_connection",
        MagicMock(side_effect=ConnectionRefusedError("unreachable")),
    )

    captured, _gloo_env, _rank_envs, errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["node0", "node1"],
        gethostbyname=lambda _name: "127.0.1.1",
        target=lambda: _invoke_bootstrap(kind, 2),
    )

    assert set(errors.keys()) == {0, 1}
    for rank, exc in errors.items():
        assert type(exc) is RuntimeError, f"rank {rank} raised {exc!r} instead of RuntimeError"
        assert "loopback" in str(exc)
    assert not captured


@pytest.mark.parametrize("rank0_is_loopback", [True, False])
def test_cutedsl_unmappable_gloo_interface_fails_collectively(monkeypatch, rank0_is_loopback):
    """When Gloo interface mapping fails for a loopback rank, all ranks raise collectively."""
    _clear_dist_env(monkeypatch)
    # Also verify a 1-character GLOO_SOCKET_IFNAME does not bypass the collective check.
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "a")

    net_if_addrs = MagicMock(side_effect=OSError("no netif"))
    monkeypatch.setattr(psutil, "net_if_addrs", net_if_addrs)
    _patch_udp_route_probe(monkeypatch, "10.254.0.2")
    probed_hosts = _patch_loopback_redirects(monkeypatch, {"10.254.0.2"})

    captured, _gloo_env, rank_envs, errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["node0", "node1"],
        gethostbyname=lambda name: (
            "10.254.0.2" if (not rank0_is_loopback and name == "node0") else "127.0.1.1"
        ),
        target=lambda: initialization.ensure_cutedsl_torch_distributed(2),
    )

    assert set(errors.keys()) == {0, 1}
    if rank0_is_loopback:
        assert "10.254.0.2" in probed_hosts
        assert net_if_addrs.call_count >= 3
    else:
        assert net_if_addrs.call_count >= 1
    for rank, exc in errors.items():
        assert type(exc) is RuntimeError, f"rank {rank} raised {exc!r}"
        assert "GLOO_SOCKET_IFNAME" in str(exc)
    assert all(env.get("GLOO_SOCKET_IFNAME") == "a" for env in rank_envs.values())
    assert not captured


def _is_same_open_inode(fd: int, orig_id: tuple[int, int]) -> bool:
    try:
        cur = os.fstat(fd)
    except OSError:
        return False
    return (cur.st_dev, cur.st_ino) == orig_id


def _verify_post_adoption_fd_survival() -> None:
    """Run in an isolated process: verify post-adoption failure spares an exact-fd replacement."""
    with pytest.MonkeyPatch.context() as mp:
        _clear_dist_env(mp)
        orig_tcp_store = dist.TCPStore
        handed_fds: list[int] = []
        pipe_entries: list[tuple[int, tuple[int, int]]] = []
        acquire_errors: list[BaseException] = []

        def post_adoption_failing_tcp_store(host_name, port, *args, **kwargs):
            fd = kwargs.get("master_listen_fd")
            assert fd is not None
            st = os.fstat(fd)
            orig_id = (st.st_dev, st.st_ino)
            handed_fds.append(fd)
            try:
                return orig_tcp_store(
                    "127.0.0.1",
                    port,
                    *args,
                    **{
                        **kwargs,
                        "wait_for_workers": True,
                        "timeout": timedelta(milliseconds=100),
                    },
                )
            except Exception:
                assert not _is_same_open_inode(fd, orig_id)
                r_fd, w_fd = os.pipe()
                try:
                    if fd not in (r_fd, w_fd):
                        dup_fd = fcntl.fcntl(r_fd, fcntl.F_DUPFD_CLOEXEC, fd)
                        if dup_fd != fd:
                            os.close(dup_fd)
                            err = AssertionError(
                                f"could not acquire released listener fd {fd} "
                                f"(F_DUPFD_CLOEXEC returned {dup_fd})"
                            )
                            acquire_errors.append(err)
                            raise err
                        os.close(r_fd)
                        r_fd = dup_fd
                except BaseException:
                    for pfd in (r_fd, w_fd):
                        try:
                            os.close(pfd)
                        except OSError:
                            pass
                    raise
                for pfd in (r_fd, w_fd):
                    pst = os.fstat(pfd)
                    pipe_entries.append((pfd, (pst.st_dev, pst.st_ino)))
                raise

        mp.setattr(dist, "TCPStore", post_adoption_failing_tcp_store)
        try:
            captured, _gloo_env, _rank_envs, errors = _run_in_process_ranks(
                mp,
                hostnames=["same-node", "same-node"],
                gethostbyname=lambda _name: "127.0.1.1",
                target=initialization.ensure_deepgemm_torch_distributed,
            )
            assert not acquire_errors, f"failed to acquire released fd: {acquire_errors[0]}"
            assert set(errors.keys()) == {0, 1}
            assert all(type(exc) is RuntimeError for exc in errors.values())
            assert not captured
            assert len(handed_fds) == 1
            assert len(pipe_entries) == 2
            released_fd = handed_fds[0]
            r_fd, r_id = pipe_entries[0]
            w_fd, w_id = pipe_entries[1]
            assert released_fd in (r_fd, w_fd), (
                f"replacement pipe {(r_fd, w_fd)} does not occupy released listener fd {released_fd}"
            )
            assert _is_same_open_inode(r_fd, r_id)
            assert _is_same_open_inode(w_fd, w_id)
            assert os.write(w_fd, b"x") == 1
            assert os.read(r_fd, 1) == b"x"
        finally:
            for pfd, _pid in pipe_entries:
                try:
                    os.close(pfd)
                except OSError:
                    pass


def test_handoff_failure_handles_both_adoption_phases_and_requires_acceptor_stop(monkeypatch):
    """Handoff closes unadopted fds, never closes adopted/reused fds, and requires acceptor stop."""
    _clear_dist_env(monkeypatch)

    orig_tcp_store = dist.TCPStore

    # Part A: Pre-adoption native failure leaves master_listen_fd open inside TCPStore;
    # handoff cleanup must close the unadopted socket so it does not keep listening.
    pre_adoption_fds: list[tuple[int, tuple[int, int], int]] = []

    def pre_adoption_failing_tcp_store(host_name, port, *args, **kwargs):
        fd = kwargs.get("master_listen_fd")
        assert fd is not None
        st = os.fstat(fd)
        pre_adoption_fds.append((fd, (st.st_dev, st.st_ino), port))
        return orig_tcp_store(
            "127.0.0.1",
            70000,
            *args,
            **{**kwargs, "timeout": timedelta(milliseconds=100)},
        )

    monkeypatch.setattr(dist, "TCPStore", pre_adoption_failing_tcp_store)
    captured, _gloo_env, _rank_envs, errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["same-node", "same-node"],
        gethostbyname=lambda _name: "127.0.1.1",
        target=initialization.ensure_deepgemm_torch_distributed,
    )
    assert set(errors.keys()) == {0, 1}
    assert all(type(exc) is RuntimeError for exc in errors.values())
    assert not captured
    assert len(pre_adoption_fds) == 1
    unadopted_fd, unadopted_id, unadopted_port = pre_adoption_fds[0]
    assert not _is_same_open_inode(unadopted_fd, unadopted_id)
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", unadopted_port), timeout=0.5).close()

    # Part B: Post-adoption native failure on loopback (missing second worker) closes
    # master_listen_fd inside C++ TCPStore; run in an isolated process so the test owns a
    # replacement pipe at that exact descriptor number and verifies its survival.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, sys; "
                "spec = importlib.util.spec_from_file_location('_init_test_sub', sys.argv[1]); "
                "assert spec is not None and spec.loader is not None; "
                "mod = importlib.util.module_from_spec(spec); "
                "sys.modules[spec.name] = mod; "
                "spec.loader.exec_module(mod); "
                "mod._verify_post_adoption_fd_survival()"
            ),
            __file__,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, (
        f"isolated post-adoption fd check failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    # Part C: Synchronize on the acceptor entering its blocked second accept() before
    # handoff runs; rank 0 must not enter TCPStore and must broadcast handoff failure.
    orig_socket = socket.socket
    orig_create_connection = socket.create_connection
    release_acceptor = threading.Event()
    entered_second_accept = threading.Event()
    served_one = threading.Event()
    tcp_store_mock = MagicMock()

    class _DelayedAcceptSocket(orig_socket):
        def accept(self):
            if served_one.is_set():
                entered_second_accept.set()
                release_acceptor.wait(timeout=10.0)
                raise socket.timeout("delayed acceptor wakeup")
            conn, addr = super().accept()
            served_one.set()
            return conn, addr

    def wrapped_socket(family=socket.AF_INET, sock_type=socket.SOCK_STREAM, *args, **kwargs):
        if sock_type == socket.SOCK_STREAM:
            return _DelayedAcceptSocket(family, sock_type, *args, **kwargs)
        return orig_socket(family, sock_type, *args, **kwargs)

    def synced_create_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, *args, **kwargs):
        conn = orig_create_connection(address, timeout=timeout, *args, **kwargs)
        return _ProxyConn(
            conn,
            conn.getsockname()[0],
            on_close=lambda: entered_second_accept.wait(timeout=5.0),
        )

    monkeypatch.setattr(socket, "socket", wrapped_socket)
    monkeypatch.setattr(socket, "create_connection", synced_create_connection)
    monkeypatch.setattr(dist, "TCPStore", tcp_store_mock)
    try:
        captured, _gloo_env, _rank_envs, errors = _run_in_process_ranks(
            monkeypatch,
            hostnames=["same-node", "same-node"],
            gethostbyname=lambda _name: "127.0.1.1",
            target=initialization.ensure_deepgemm_torch_distributed,
        )
    finally:
        release_acceptor.set()
        for thread in threading.enumerate():
            if thread.name == "trtllm-dist-probe":
                thread.join(timeout=5.0)

    assert entered_second_accept.is_set()
    assert set(errors.keys()) == {0, 1}
    assert all(type(exc) is RuntimeError for exc in errors.values())
    assert "probe acceptor" in str(errors[0])
    assert "probe acceptor" in str(errors[1])
    tcp_store_mock.assert_not_called()
    assert not captured


@pytest.mark.parametrize("kind", ["cutedsl", "deepgemm"])
def test_single_host_loopback_and_already_initialized_controls(monkeypatch, kind):
    """Already-initialized groups are a no-op and single-host loopback stops at 127.0.1.1."""
    init_pg = MagicMock()
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "init_process_group", init_pg)

    _invoke_bootstrap(kind, 2)
    init_pg.assert_not_called()

    _clear_dist_env(monkeypatch)
    fake_addrs = {"eth0": [SimpleNamespace(family=socket.AF_INET, address="10.254.0.8")]}
    fake_stats = {"eth0": SimpleNamespace(isup=True)}
    probed_hosts: list[str] = []
    orig_create_connection = socket.create_connection

    def spy_create_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, *args, **kwargs):
        probed_hosts.append(address[0])
        return orig_create_connection(address, timeout=timeout, *args, **kwargs)

    monkeypatch.setattr(psutil, "net_if_addrs", lambda: fake_addrs)
    monkeypatch.setattr(psutil, "net_if_stats", lambda: fake_stats)
    _patch_udp_route_probe(monkeypatch, None)
    monkeypatch.setattr(socket, "create_connection", spy_create_connection)

    captured, _gloo_env, rank_envs, errors = _run_in_process_ranks(
        monkeypatch,
        hostnames=["same-node", "same-node"],
        gethostbyname=lambda _name: "127.0.1.1",
        target=lambda: _invoke_bootstrap(kind, 2),
    )

    assert not errors, f"unexpected rank errors: {errors}"
    assert set(captured.keys()) == {0, 1}
    assert captured[0]["store"].host == "127.0.1.1"
    assert captured[1]["store"].host == "127.0.1.1"
    assert captured[0]["store"].port == captured[1]["store"].port
    assert "10.254.0.8" not in probed_hosts
    assert all("GLOO_SOCKET_IFNAME" not in env for env in rank_envs.values())
