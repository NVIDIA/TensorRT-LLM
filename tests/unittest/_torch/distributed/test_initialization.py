# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for Lamport MPI process-group rendezvous across worker reuse and split comms."""

from __future__ import annotations

import os
import socket
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest
import torch
import torch.distributed as dist
from _torch.distributed._ioctl_stub import stub_getifaddrs, stub_interface_ioctl
from torch.distributed.constants import default_pg_timeout

import tensorrt_llm._utils as utils
from tensorrt_llm._torch.disaggregation.native import utils as native_utils
from tensorrt_llm._torch.distributed import initialization
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tep4.ops.comm import (
    _lamport as glm_lamport,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _lamport as mistral_lamport,
)
from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_deepgemm import MegaMoEDeepGemm

pytestmark = pytest.mark.cpu_only


def _mock_comm(*, rank: int, world: int, bcast=None):
    comm = Mock()
    comm.Get_rank.return_value = rank
    comm.Get_size.return_value = world
    comm.bcast.side_effect = bcast if bcast is not None else (lambda value, root: value)
    comm.allgather.side_effect = lambda name: [name] * world
    return comm


def _set_mock_mpi_comm(monkeypatch: pytest.MonkeyPatch, comm: Mock) -> None:
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    monkeypatch.setattr(utils, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(
        utils,
        "MPI",
        SimpleNamespace(Is_initialized=lambda: True, Is_finalized=lambda: False),
    )
    monkeypatch.setattr(utils, "mpi_comm", lambda c=comm: c)


def _apply_env(monkeypatch: pytest.MonkeyPatch, env: dict[str, str | None]) -> None:
    for key, val in env.items():
        if val is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, val)


def _clear_socket_ifname_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "NCCL_SOCKET_FAMILY"):
        monkeypatch.delenv(key, raising=False)


def _run_root_and_peer(
    monkeypatch,
    caller_rank0,
    caller_rank1,
    *,
    root_host: str = "loopback-host",
    peer_host: str = "loopback-host",
    root_env: dict[str, str | None] | None = None,
    peer_env: dict[str, str | None] | None = None,
) -> tuple[dist.TCPStore, dist.TCPStore]:
    """Run rank 0 then rank 1 with real TCPStore creation and return both stores."""
    captured_stores: list[dist.TCPStore] = []
    broadcast_payload: list[object] = []

    def _bcast_root(value, root):
        broadcast_payload.append(value)
        return value

    monkeypatch.setattr(
        dist, "init_process_group", lambda **kwargs: captured_stores.append(kwargs.get("store"))
    )

    _clear_socket_ifname_env(monkeypatch)
    if root_env is not None:
        _apply_env(monkeypatch, root_env)
    comm_rank0 = _mock_comm(rank=0, world=2, bcast=_bcast_root)
    comm_rank0.allgather.side_effect = lambda _name: [root_host, peer_host]
    monkeypatch.setattr(socket, "gethostname", lambda: root_host)
    _set_mock_mpi_comm(monkeypatch, comm_rank0)
    caller_rank0()
    assert len(captured_stores) == 1
    root_store = captured_stores.pop()
    assert isinstance(root_store, dist.TCPStore)
    assert root_store.host == "127.0.0.1"

    if peer_env is not None:
        _apply_env(monkeypatch, peer_env)
    comm_rank1 = _mock_comm(rank=1, world=2, bcast=lambda _val, root: broadcast_payload[0])
    comm_rank1.allgather.side_effect = lambda _name: [root_host, peer_host]
    monkeypatch.setattr(socket, "gethostname", lambda: peer_host)
    _set_mock_mpi_comm(monkeypatch, comm_rank1)
    caller_rank1()
    assert len(captured_stores) == 1
    peer_store = captured_stores.pop()
    assert isinstance(peer_store, dist.TCPStore)
    assert peer_store is not root_store
    return root_store, peer_store


def _tcp_store_supports_libuv() -> bool:
    """True when this PyTorch build supports the libuv TCPStore backend."""
    try:
        dist.TCPStore(
            "127.0.0.1",
            0,
            1,
            is_master=True,
            timeout=timedelta(seconds=2),
            wait_for_workers=False,
            use_libuv=True,
        )
    except RuntimeError as err:
        first_line = str(err).splitlines()[0] if str(err) else ""
        if "without libuv support" in first_line.lower():
            return False
        raise
    return True


def test_lamport_reused_worker_uses_distinct_tcp_stores_and_fresh_namespaces(monkeypatch):
    """Repeated Lamport inits under stale launcher env get distinct real TCPStore ports."""
    if not _tcp_store_supports_libuv():
        monkeypatch.setenv("USE_LIBUV", "0")
    for key, val in {
        "MASTER_ADDR": "127.0.0.2",
        "MASTER_PORT": "62792",
        "RANK": "0",
        "WORLD_SIZE": "1",
    }.items():
        monkeypatch.setenv(key, val)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(socket, "gethostbyname", lambda _name: "127.0.0.1")
    monkeypatch.setattr(initialization, "default_pg_timeout", timedelta(seconds=2))

    retained_stores: list[dist.TCPStore] = []
    ports: list[int] = []

    for lifecycle in range(2):
        root_store, peer_store = _run_root_and_peer(
            monkeypatch,
            lambda: glm_lamport.ensure_process_group(rank=0, world=2),
            lambda: glm_lamport.ensure_process_group(rank=1, world=2),
        )
        ports.append(root_store.port)
        retained_stores.append(root_store)
        # Non-blocking check before writing so reconnecting to lifecycle 0's retained
        # store fails immediately instead of blocking in Store.get().
        assert not peer_store.check(["comm_id"])
        root_store.set("comm_id", f"comm-{lifecycle}")
        assert peer_store.get("comm_id") == f"comm-{lifecycle}".encode()

    assert ports[0] != ports[1]
    assert retained_stores[0].get("comm_id") == b"comm-0"
    assert os.environ["MASTER_ADDR"] == "127.0.0.2"
    assert os.environ["MASTER_PORT"] == "62792"
    assert os.environ["RANK"] == "0"
    assert os.environ["WORLD_SIZE"] == "1"


@pytest.mark.parametrize(
    ("env_rank", "env_world"),
    [("1", "4"), ("5", "8")],
)
def test_lamport_split_model_comm_uses_subcomm_fresh_store(monkeypatch, env_rank, env_world):
    """Split MPI workers rendezvous on their model sub-comm even when launcher env is set."""
    for key, val in {
        "MASTER_ADDR": "fixed-host",
        "MASTER_PORT": "29500",
        "RANK": env_rank,
        "WORLD_SIZE": env_world,
    }.items():
        monkeypatch.setenv(key, val)

    sub_comm = _mock_comm(
        rank=1, world=4, bcast=lambda _val, root: ("10.0.0.10", 41234, False, None, None)
    )
    _set_mock_mpi_comm(monkeypatch, sub_comm)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    fake_store = Mock()
    tcp_store = Mock(return_value=fake_store)
    monkeypatch.setattr(dist, "TCPStore", tcp_store)
    init_pg = Mock()
    monkeypatch.setattr(dist, "init_process_group", init_pg)

    glm_lamport.ensure_process_group(rank=1, world=4)

    sub_comm.bcast.assert_called_once_with(None, root=0)
    tcp_store.assert_called_once()
    assert tcp_store.call_args.args == ("10.0.0.10", 41234, 4)
    assert tcp_store.call_args.kwargs["is_master"] is False
    assert tcp_store.call_args.kwargs["timeout"] == default_pg_timeout
    init_pg.assert_called_once_with(
        backend="nccl",
        rank=1,
        world_size=4,
        device_id=torch.device("cuda", 1),
        store=fake_store,
    )

    # A mismatch against the configured subgroup must fail before any collective,
    # even under python -O where assert statements are removed.
    sub_comm.bcast.reset_mock()
    tcp_store.reset_mock()
    init_pg.reset_mock()
    with pytest.raises(RuntimeError, match="expected rank 5 of 8"):
        glm_lamport.ensure_process_group(rank=5, world=8)
    sub_comm.bcast.assert_not_called()
    tcp_store.assert_not_called()
    init_pg.assert_not_called()


@pytest.mark.parametrize(
    ("caller", "discovered_addr"),
    [
        (lambda: glm_lamport.ensure_process_group(rank=0, world=4), "10.20.30.40"),
        (lambda: mistral_lamport.ensure_process_group(rank=0, world=4), "10.20.30.41"),
        (MegaMoEDeepGemm._maybe_init_dist_from_mpi, "10.20.30.40"),
    ],
    ids=["glm_lamport", "mistral_lamport", "deepgemm"],
)
@pytest.mark.parametrize(
    ("master_addr", "master_port", "use_launcher_addr"),
    [
        ("10.20.30.50", "29500", True),
        ("127.0.0.1", None, False),
    ],
    ids=["complete_launcher", "missing_master_port"],
)
def test_rank_zero_mpi_launcher_addr_selection(
    monkeypatch, caller, discovered_addr, master_addr, master_port, use_launcher_addr
):
    """Rank 0 keeps MASTER_ADDR on a fresh port only when the launcher env is complete."""
    _clear_socket_ifname_env(monkeypatch)
    monkeypatch.setenv("MASTER_ADDR", master_addr)
    if master_port is None:
        monkeypatch.delenv("MASTER_PORT", raising=False)
    else:
        monkeypatch.setenv("MASTER_PORT", master_port)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "4")

    comm = _mock_comm(rank=0, world=4)
    _set_mock_mpi_comm(monkeypatch, comm)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(socket, "gethostname", lambda: "node0")
    monkeypatch.setattr(
        socket, "gethostbyname", lambda _name: "127.0.1.1" if use_launcher_addr else "10.20.30.40"
    )
    monkeypatch.setattr(
        native_utils, "get_local_ip", lambda: "127.0.0.1" if use_launcher_addr else "10.20.30.41"
    )

    fake_store = Mock(port=45123)
    tcp_store = Mock(return_value=fake_store)
    monkeypatch.setattr(dist, "TCPStore", tcp_store)
    init_pg = Mock()
    monkeypatch.setattr(dist, "init_process_group", init_pg)

    caller()

    expected_addr = master_addr if use_launcher_addr else discovered_addr
    tcp_store.assert_called_once()
    assert tcp_store.call_args.args == (expected_addr, 0, 4)
    assert tcp_store.call_args.kwargs["is_master"] is True
    assert tcp_store.call_args.kwargs["timeout"] == default_pg_timeout
    assert tcp_store.call_args.kwargs["wait_for_workers"] is False
    comm.bcast.assert_called_once()
    init_pg.assert_called_once_with(
        backend="nccl",
        rank=0,
        world_size=4,
        device_id=torch.device("cuda", 0),
        store=fake_store,
    )


def test_multinode_mpi_root_broadcasts_verified_unicast_addr_on_fresh_port(monkeypatch):
    """Multi-node rank 0 resolves and broadcasts a verified numeric unicast IP on port 0."""
    _apply_env(
        monkeypatch,
        {
            "MASTER_ADDR": "node0.cluster",
            "MASTER_PORT": "29500",
            "RANK": "0",
            "WORLD_SIZE": "2",
        },
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(native_utils, "get_local_ip", lambda: "172.17.0.1")
    monkeypatch.setattr(
        psutil,
        "net_if_addrs",
        lambda: {
            "lo": [SimpleNamespace(family=socket.AF_INET, address="127.0.0.1", broadcast=None)],
            "eth0": [
                SimpleNamespace(
                    family=socket.AF_INET, address="10.20.30.50", broadcast="10.20.30.255"
                )
            ],
        },
    )
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.1.1", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("10.20.30.50", 0)),
        ],
    )

    broadcast_payload: list[object] = []

    def _bcast_root(value, root):
        broadcast_payload.append(value)
        return value

    _set_mock_mpi_comm(monkeypatch, _mock_comm(rank=0, world=8, bcast=_bcast_root))
    root_store = Mock(port=45123)
    peer_store = Mock()
    tcp_store = Mock(side_effect=[root_store, peer_store])
    monkeypatch.setattr(dist, "TCPStore", tcp_store)
    monkeypatch.setattr(dist, "init_process_group", Mock())

    mistral_lamport.ensure_process_group(rank=0, world=8)

    assert tcp_store.call_args_list[0].args == ("10.20.30.50", 0, 8)
    assert tcp_store.call_args_list[0].kwargs["is_master"] is True

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 0)),
        ],
    )
    _apply_env(monkeypatch, {"RANK": "1", "WORLD_SIZE": "2"})
    _set_mock_mpi_comm(
        monkeypatch, _mock_comm(rank=4, world=8, bcast=lambda _val, root: broadcast_payload[0])
    )
    mistral_lamport.ensure_process_group(rank=4, world=8)

    assert tcp_store.call_args_list[1].args == ("10.20.30.50", 45123, 8)
    assert tcp_store.call_args_list[1].kwargs["is_master"] is False


@pytest.mark.parametrize(
    ("master_addr", "env_rank", "env_world", "world"),
    [
        ("10.20.30.255", "0", "2", 8),
        ("10.20.30.99", "0", "2", 8),
        ("127.0.0.1", "0", "2", 8),
        ("0.0.0.0", "0", "2", 8),
        ("224.0.0.1", "0", "2", 8),
        ("255.255.255.255", "0", "2", 8),
        ("a" * 64 + ".example", "0", "2", 8),
        ("10.20.30.50", "1", "2", 8),
        ("10.20.30.50", "0", "1", 8),
        ("10.20.30.50", "0", "8", 4),
    ],
    ids=[
        "subnet_broadcast_addr",
        "non_local_addr",
        "loopback_addr",
        "unspecified_addr",
        "multicast_addr",
        "limited_broadcast_addr",
        "overlong_dns_label",
        "non_root_launcher_rank",
        "stale_singleton_world",
        "split_outer_world",
    ],
)
def test_multinode_mpi_root_rejects_unverified_or_split_launcher_addr(
    monkeypatch, master_addr, env_rank, env_world, world
):
    """Mismatched launcher envs fall back to resolve_host unless verified local unicast with 1 < WORLD_SIZE < world."""
    _clear_socket_ifname_env(monkeypatch)
    _apply_env(
        monkeypatch,
        {
            "MASTER_ADDR": master_addr,
            "MASTER_PORT": "29500",
            "RANK": env_rank,
            "WORLD_SIZE": env_world,
        },
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(native_utils, "get_local_ip", lambda: "172.17.0.1")
    monkeypatch.setattr(
        psutil,
        "net_if_addrs",
        lambda: {
            "lo": [SimpleNamespace(family=socket.AF_INET, address="127.0.0.1", broadcast=None)],
            "eth0": [
                SimpleNamespace(
                    family=socket.AF_INET, address="10.20.30.50", broadcast="10.20.30.255"
                )
            ],
        },
    )

    _set_mock_mpi_comm(monkeypatch, _mock_comm(rank=0, world=world))
    tcp_store = Mock(return_value=Mock(port=45123))
    monkeypatch.setattr(dist, "TCPStore", tcp_store)
    monkeypatch.setattr(dist, "init_process_group", Mock())

    mistral_lamport.ensure_process_group(rank=0, world=world)

    tcp_store.assert_called_once()
    assert tcp_store.call_args.args == ("172.17.0.1", 0, world)
    assert tcp_store.call_args.kwargs["is_master"] is True


@pytest.mark.parametrize(
    ("root_env", "peer_env", "expected_peer_host"),
    [
        (
            {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500", "RANK": "0", "WORLD_SIZE": "2"},
            {"MASTER_ADDR": "127.0.0.2", "MASTER_PORT": "29500", "RANK": "1", "WORLD_SIZE": "2"},
            "127.0.0.2",
        ),
        (
            {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": None, "RANK": "0", "WORLD_SIZE": "2"},
            {
                "MASTER_ADDR": "unrelated.invalid",
                "MASTER_PORT": "29500",
                "RANK": "1",
                "WORLD_SIZE": "2",
            },
            "127.0.0.1",
        ),
        (
            {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500", "RANK": "0", "WORLD_SIZE": "2"},
            {
                "MASTER_ADDR": "unrelated.invalid",
                "MASTER_PORT": "29501",
                "RANK": "1",
                "WORLD_SIZE": "2",
            },
            "127.0.0.1",
        ),
        (
            {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500", "RANK": "0", "WORLD_SIZE": "2"},
            {
                "MASTER_ADDR": "unrelated.invalid",
                "MASTER_PORT": "29500",
                "RANK": "0",
                "WORLD_SIZE": "1",
            },
            "127.0.0.1",
        ),
    ],
    ids=[
        "matching_alias",
        "root_rejected_launcher",
        "mismatched_launcher_port",
        "stale_peer_world",
    ],
)
def test_mpi_peer_launcher_addr_follows_root_broadcast(
    monkeypatch, root_env, peer_env, expected_peer_host
):
    """Peers use their launcher alias only when rank 0 accepted the same launcher port."""
    if not _tcp_store_supports_libuv():
        monkeypatch.setenv("USE_LIBUV", "0")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(socket, "gethostbyname", lambda _name: "127.0.0.1")
    monkeypatch.setattr(initialization, "default_pg_timeout", timedelta(seconds=2))

    root_store, peer_store = _run_root_and_peer(
        monkeypatch,
        lambda: glm_lamport.ensure_process_group(rank=0, world=2),
        lambda: glm_lamport.ensure_process_group(rank=1, world=2),
        root_env=root_env,
        peer_env=peer_env,
    )
    assert peer_store.host == expected_peer_host
    assert peer_store.port == root_store.port
    root_store.set("alias_check", "ok")
    assert peer_store.get("alias_check") == b"ok"


def test_lamport_root_store_failure_propagates_to_all_ranks(monkeypatch):
    """Launcher-aware rank-0 store failures broadcast cleanly and raise RuntimeError on all ranks."""
    _clear_socket_ifname_env(monkeypatch)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(socket, "gethostbyname", lambda _name: "127.0.0.1")
    monkeypatch.setattr(dist, "TCPStore", Mock(side_effect=RuntimeError("bind failed")))
    init_pg = Mock()
    monkeypatch.setattr(dist, "init_process_group", init_pg)

    broadcast_payload: list[object] = []

    def _bcast_root(value, root):
        broadcast_payload.append(value)
        return value

    _set_mock_mpi_comm(monkeypatch, _mock_comm(rank=0, world=2, bcast=_bcast_root))
    with pytest.raises(RuntimeError, match=r"rank 0 could not host.*bind failed"):
        glm_lamport.ensure_process_group(rank=0, world=2)

    assert len(broadcast_payload) == 1
    _set_mock_mpi_comm(
        monkeypatch, _mock_comm(rank=1, world=2, bcast=lambda _val, root: broadcast_payload[0])
    )
    with pytest.raises(RuntimeError, match=r"rank 0 could not host.*bind failed"):
        glm_lamport.ensure_process_group(rank=1, world=2)
    init_pg.assert_not_called()


@pytest.mark.parametrize("mpi_mode", ["singleton_mpi", "disabled_mpi", "uninitialized_mpi"])
def test_lamport_non_mpi_launcher_honors_matching_env(monkeypatch, mpi_mode):
    """Genuine non-MPI launches with valid matching env use env:// without querying disabled/uninitialized MPI."""
    single_comm = _mock_comm(rank=0, world=1)
    mpi_comm_guard = Mock(
        side_effect=AssertionError(
            "Must not query mpi_comm() when MPI is disabled or uninitialized"
        )
    )
    if mpi_mode == "singleton_mpi":
        _set_mock_mpi_comm(monkeypatch, single_comm)
    elif mpi_mode == "disabled_mpi":
        monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
        monkeypatch.setattr(utils, "ENABLE_MULTI_DEVICE", True)
        monkeypatch.setattr(
            utils,
            "MPI",
            SimpleNamespace(Is_initialized=lambda: True, Is_finalized=lambda: False),
        )
        monkeypatch.setattr(utils, "mpi_comm", mpi_comm_guard)
    else:
        monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
        monkeypatch.setattr(utils, "ENABLE_MULTI_DEVICE", True)
        monkeypatch.setattr(
            utils,
            "MPI",
            SimpleNamespace(Is_initialized=lambda: False, Is_finalized=lambda: False),
        )
        monkeypatch.setattr(utils, "mpi_comm", mpi_comm_guard)

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    init_pg = Mock()
    monkeypatch.setattr(dist, "init_process_group", init_pg)

    for key, val in {
        "MASTER_ADDR": "launcher-host",
        "MASTER_PORT": "29501",
        "RANK": "2",
        "WORLD_SIZE": "4",
    }.items():
        monkeypatch.setenv(key, val)

    glm_lamport.ensure_process_group(rank=2, world=4)

    if mpi_mode == "singleton_mpi":
        single_comm.Get_size.assert_called_once()
        single_comm.bcast.assert_not_called()
    else:
        mpi_comm_guard.assert_not_called()
    init_pg.assert_called_once_with(
        backend="nccl",
        rank=2,
        world_size=4,
        device_id=torch.device("cuda", 2),
    )

    if mpi_mode != "singleton_mpi":
        monkeypatch.setenv("WORLD_SIZE", "1")
        with pytest.raises(RuntimeError, match="MPI is disabled or uninitialized"):
            glm_lamport.ensure_process_group(rank=2, world=4)
        mpi_comm_guard.assert_not_called()


@pytest.mark.parametrize(
    ("caller_rank0", "caller_rank1"),
    [
        (
            lambda: glm_lamport.ensure_process_group(rank=0, world=2),
            lambda: glm_lamport.ensure_process_group(rank=1, world=2),
        ),
        (
            MegaMoEDeepGemm._maybe_init_dist_from_mpi,
            MegaMoEDeepGemm._maybe_init_dist_from_mpi,
        ),
    ],
    ids=["lamport", "deepgemm"],
)
@pytest.mark.parametrize(
    ("use_libuv_env", "expected_libuv"),
    [(None, True), ("0", False)],
    ids=["default_libuv", "use_libuv_0"],
)
def test_mpi_rendezvous_honors_use_libuv_and_shared_network_loopback(
    monkeypatch, caller_rank0, caller_rank1, use_libuv_env, expected_libuv
):
    """Lamport and DeepGEMM honor USE_LIBUV=0 and allow reachable loopback across distinct hostnames."""
    for key in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    _clear_socket_ifname_env(monkeypatch)
    if use_libuv_env is None:
        if not _tcp_store_supports_libuv():
            pytest.skip("PyTorch was built without libuv TCPStore support")
        monkeypatch.delenv("USE_LIBUV", raising=False)
    else:
        monkeypatch.setenv("USE_LIBUV", use_libuv_env)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(socket, "gethostbyname", lambda _name: "127.0.0.1")
    monkeypatch.setattr(initialization, "default_pg_timeout", timedelta(seconds=2))

    root_store, peer_store = _run_root_and_peer(
        monkeypatch,
        caller_rank0,
        caller_rank1,
        root_host="container-a",
        peer_host="container-b",
    )
    assert root_store.port > 0
    assert root_store.libuvBackend is expected_libuv
    assert peer_store.libuvBackend is expected_libuv

    root_store.set("shared_ns_key", "ok")
    assert peer_store.get("shared_ns_key") == b"ok"


def _setup_rank0_mpi_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hostname_ip: str,
    ifaces: dict[bytes, str],
    ifaddr_records: tuple[tuple[bytes, str | None], ...] | None = None,
    down: tuple[bytes, ...] = (),
    gloo_ifname: bytes | None = None,
    nccl_ifname: bytes | None = None,
    nccl_family: str | None = None,
    local_ip: str = "172.17.0.1",
):
    for key in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    _clear_socket_ifname_env(monkeypatch)
    if gloo_ifname is not None:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", os.fsdecode(gloo_ifname))
    if nccl_ifname is not None:
        monkeypatch.setenv("NCCL_SOCKET_IFNAME", os.fsdecode(nccl_ifname))
    if nccl_family is not None:
        monkeypatch.setenv("NCCL_SOCKET_FAMILY", nccl_family)
    seen_ioctl = stub_interface_ioctl(monkeypatch, ifaces)
    records = (
        ((b"lo", "127.0.0.1"), *ifaddr_records)
        if ifaddr_records is not None
        else ((b"lo", "127.0.0.1"), *ifaces.items())
    )
    stub_getifaddrs(monkeypatch, records, down=down)
    monkeypatch.setattr(socket, "gethostname", lambda: "node-0")
    monkeypatch.setattr(socket, "gethostbyname", lambda _name: hostname_ip)
    monkeypatch.setattr(native_utils, "get_local_ip", lambda: local_ip)

    comm = _mock_comm(rank=0, world=2)
    comm.allgather.side_effect = lambda _name: ["node-0", "node-1"]
    _set_mock_mpi_comm(monkeypatch, comm)
    monkeypatch.setattr(utils, "mpi_rank", lambda: 0)
    monkeypatch.setattr(utils, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(initialization, "set_nccl_env_defaults", lambda: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)

    tcp_store = Mock(return_value=Mock(port=45123))
    monkeypatch.setattr(dist, "TCPStore", tcp_store)
    init_pg = Mock()
    monkeypatch.setattr(dist, "init_process_group", init_pg)
    return comm, tcp_store, init_pg, seen_ioctl


@pytest.mark.parametrize(
    "caller_name",
    ["deepgemm", "glm_lamport", "mistral_lamport", "model_streamer"],
)
def test_nccl_mpi_bootstraps_use_nccl_socket_ifname_on_loopback_hosts(monkeypatch, caller_name):
    """Each NCCL-only MPI TCPStore bootstrap selects NCCL_SOCKET_IFNAME over Gloo's bridge and heuristics."""
    comm, tcp_store, init_pg, _seen_ioctl = _setup_rank0_mpi_bootstrap(
        monkeypatch,
        hostname_ip="127.0.1.1",
        ifaces={b"docker0": "172.17.0.1", b"eth0": "10.0.0.42"},
        gloo_ifname=b"docker0",
        nccl_ifname=b"eth0",
        local_ip="172.17.0.1",
    )

    if caller_name == "deepgemm":
        MegaMoEDeepGemm._maybe_init_dist_from_mpi()
    elif caller_name == "glm_lamport":
        glm_lamport.ensure_process_group(rank=0, world=2)
    elif caller_name == "mistral_lamport":
        mistral_lamport.ensure_process_group(rank=0, world=2)
    else:
        with initialization.model_streamer_torch_distributed(0, 2):
            pass

    tcp_store.assert_called_once()
    assert tcp_store.call_args.args == ("10.0.0.42", 0, 2)
    assert tcp_store.call_args.kwargs["is_master"] is True
    assert comm.bcast.call_args.args[0][0] == "10.0.0.42"
    init_pg.assert_called_once()


@pytest.mark.parametrize(
    (
        "gloo_ifname",
        "nccl_ifname",
        "nccl_family",
        "down",
        "hostname_ip",
        "expected_host",
        "ifaddr_records",
    ),
    [
        (None, b"eth", None, (), "127.0.1.1", "10.0.0.42", None),
        (b"docker0", b"=missing,docker,eth0", None, (), "127.0.1.1", "10.0.0.42", None),
        (b"docker0", b"=missing,==docker0,eth0", None, (), "127.0.1.1", "10.0.0.42", None),
        (b"docker0", b"=missing, docker0,eth0", None, (), "127.0.1.1", "10.0.0.42", None),
        (None, b"eth", None, (b"eth0",), "127.0.1.1", "10.0.0.45", None),
        (None, b"=eth0,eth1", None, (b"eth0",), "127.0.1.1", "10.0.0.45", None),
        (None, b"eth", None, (b"eth0", b"eth1"), "10.20.30.40", "10.20.30.40", None),
        (None, b"eth0", "AF_INET6", (), "10.20.30.40", "10.20.30.40", None),
        (None, b"fabric", None, (), "127.0.1.1", "10.0.0.46", None),
        (None, b"=fabric0,fabric1", None, (), "127.0.1.1", "10.0.0.46", None),
        (None, b"fabric0,fabric1", None, (), "127.0.1.1", "10.0.0.46", None),
        (None, b"=eth0", None, (), "127.0.1.1", "10.0.0.42", None),
        (
            None,
            b"eth",
            None,
            (),
            "127.0.1.1",
            "10.0.0.51",
            ((b"eth0", None), (b"eth0:1", "10.0.0.51"), (b"eth1", "10.0.0.45")),
        ),
        (
            None,
            b"=eth0:1",
            None,
            (),
            "127.0.1.1",
            "10.0.0.42",
            ((b"eth0", "10.0.0.42"), (b"eth0:1", "10.0.0.51")),
        ),
        (
            None,
            b"=" + b",".join(f"m{i}".encode() for i in range(15)) + b",eth0,docker0",
            None,
            (),
            "127.0.1.1",
            "10.0.0.42",
            None,
        ),
        (None, b"missing,,eth0", None, (), "127.0.1.1", "10.0.0.42", None),
        (None, b"bad\xff,eth0", None, (), "127.0.1.1", "10.0.0.42", None),
        (None, b"=ifname15bytes00x", None, (), "10.20.30.40", "10.20.30.40", None),
        (b"docker0", b"=eth", None, (), "10.20.30.40", "10.20.30.40", None),
        (b"docker0", None, None, (), "10.20.30.40", "10.20.30.40", None),
        (None, b"d", None, (), "10.20.30.40", "10.20.30.40", None),
        (None, b"^lo,docker0", None, (), "10.20.30.40", "10.20.30.40", None),
        (None, b"\xff", None, (), "10.20.30.40", "10.20.30.40", None),
        (
            None,
            b"eth",
            None,
            (),
            "10.20.30.40",
            "10.20.30.40",
            ((b"eth0", "240.1.2.3"), (b"eth1", "10.0.0.45")),
        ),
    ],
    ids=[
        "nccl_prefix_match",
        "nccl_exact_list_later_entry",
        "nccl_exact_list_preserves_inner_equals",
        "nccl_exact_list_preserves_leading_space",
        "nccl_prefix_skips_non_running_first_match",
        "nccl_exact_list_skips_non_running_first_match",
        "nccl_all_down_falls_back_to_hostname",
        "nccl_af_inet6_falls_back_to_hostname",
        "nccl_prefix_preserves_enumeration_order",
        "nccl_exact_list_preserves_enumeration_order",
        "nccl_prefix_list_preserves_enumeration_order",
        "nccl_exact_ignores_unrelated_non_utf8_iface",
        "nccl_prefix_matches_labeled_ipv4_on_running_eth0",
        "nccl_exact_strips_port_qualifier",
        "nccl_selector_honors_16_entry_limit",
        "nccl_skips_empty_entry_in_list",
        "non_utf8_first_then_valid",
        "overlong_ifname_no_truncation_control",
        "exact_only_no_prefix_control",
        "gloo_bridge_only_control",
        "one_byte_nccl_control",
        "exclusion_list_control",
        "single_non_utf8_byte_control",
        "nccl_non_routable_first_match_falls_back",
    ],
)
def test_nccl_selector_parsing_and_os_bytes(
    monkeypatch,
    gloo_ifname,
    nccl_ifname,
    nccl_family,
    down,
    hostname_ip,
    expected_host,
    ifaddr_records,
):
    """Shared NCCL selector handles prefixes, IFF_RUNNING, AF_INET6, single '=', OS bytes, and length bounds."""
    if nccl_ifname == b"=eth0":

        def _fail_psutil_utf8():
            raise UnicodeDecodeError("utf-8", b"other\xff", 5, 6, "invalid start byte")

        monkeypatch.setattr(psutil, "net_if_addrs", _fail_psutil_utf8)

    comm, tcp_store, init_pg, _seen_ioctl = _setup_rank0_mpi_bootstrap(
        monkeypatch,
        hostname_ip=hostname_ip,
        ifaces={
            b"docker0": "172.17.0.1",
            b"other\xff": "10.0.0.49",
            b"eth0": "10.0.0.42",
            b"eth1": "10.0.0.45",
            b"ifname15bytes00": "10.0.0.44",
            b"fabric1": "10.0.0.46",
            b"fabric0": "10.0.0.47",
            b"fabric": "10.0.0.48",
        },
        ifaddr_records=ifaddr_records,
        down=down,
        gloo_ifname=gloo_ifname,
        nccl_ifname=nccl_ifname,
        nccl_family=nccl_family,
    )
    if nccl_ifname is not None:
        assert os.environb[b"NCCL_SOCKET_IFNAME"] == nccl_ifname

    with initialization.model_streamer_torch_distributed(0, 2):
        pass

    tcp_store.assert_called_once()
    assert tcp_store.call_args.args == (expected_host, 0, 2)
    assert comm.bcast.call_args.args[0][0] == expected_host
    init_pg.assert_called_once()


@pytest.mark.parametrize(
    ("gloo_ifname", "nccl_ifname", "expected_host"),
    [
        (None, b"eth", None),
        (b"fabric6", b"a", "10.0.0.43"),
    ],
    ids=[
        "prefix_only_hits_loopback_guard",
        "single_byte_exact_nccl_fallback",
    ],
)
def test_cutedsl_preserves_legacy_exact_name_policy(
    monkeypatch, gloo_ifname, nccl_ifname, expected_host
):
    """CuTe DSL keeps exact-only lookup (guarding NCCL prefixes) and its 1-byte exact fallback."""
    comm, tcp_store, init_pg, _seen_ioctl = _setup_rank0_mpi_bootstrap(
        monkeypatch,
        hostname_ip="127.0.1.1",
        ifaces={b"eth0": "10.0.0.42", b"a": "10.0.0.43"},
        gloo_ifname=gloo_ifname,
        nccl_ifname=nccl_ifname,
    )

    if expected_host is None:
        with pytest.raises(RuntimeError, match=r"\[MegaMoECuteDsl\].*loopback 127\.0\.1\.1"):
            initialization.ensure_cutedsl_torch_distributed(2)
        init_pg.assert_not_called()
    else:
        initialization.ensure_cutedsl_torch_distributed(2)
        tcp_store.assert_called_once()
        assert tcp_store.call_args.args == (expected_host, 0, 2)
        assert comm.bcast.call_args.args[0][0] == expected_host
        init_pg.assert_called_once()


def test_cutedsl_bootstrap_joins_world_when_logging_fails(monkeypatch):
    """A local logging failure after store exchange must not strand the other ranks."""
    _, tcp_store, init_pg, _ = _setup_rank0_mpi_bootstrap(
        monkeypatch, hostname_ip="10.0.0.42", ifaces={b"eth0": "10.0.0.42"}
    )
    info = Mock(side_effect=MemoryError("logging"))
    monkeypatch.setattr(initialization.logger, "info", info)

    assert initialization.ensure_cutedsl_torch_distributed(2, allow_store_refusal=True) is None
    tcp_store.assert_called_once()
    info.assert_called_once()
    init_pg.assert_called_once()
    assert init_pg.call_args.kwargs["store"] is tcp_store.return_value
