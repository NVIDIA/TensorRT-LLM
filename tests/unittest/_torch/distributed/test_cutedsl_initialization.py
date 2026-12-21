# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for CuTeDSL bootstrap on hosts with loopback hostname mappings."""

from __future__ import annotations

import os
import socket
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

import tensorrt_llm._utils as utils
from tensorrt_llm._torch.distributed import initialization

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def bootstrap(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, Mock]:
    comm = Mock()
    comm.bcast.side_effect = lambda value, root: value
    comm.allgather.return_value = ["node0", "node1"]
    monkeypatch.setattr(utils, "mpi_comm", lambda: comm)
    monkeypatch.setattr(utils, "mpi_rank", lambda: 0)
    monkeypatch.setattr(utils, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(socket, "gethostname", lambda: "node0")
    monkeypatch.setattr(socket, "gethostbyname", Mock(return_value="127.0.1.1"))
    udp_socket = Mock()
    udp_socket.__enter__ = Mock(return_value=udp_socket)
    udp_socket.__exit__ = Mock(return_value=False)
    udp_socket.getsockname.return_value = ("10.94.168.208", 12345)
    monkeypatch.setattr(socket, "socket", Mock(return_value=udp_socket))
    tcp_store = Mock(return_value=Mock(port=45123))
    monkeypatch.setattr(dist, "TCPStore", tcp_store)
    init_pg = Mock()
    monkeypatch.setattr(dist, "init_process_group", init_pg)
    return udp_socket, tcp_store, init_pg


@pytest.mark.parametrize("dns_failure", [False, True], ids=["loopback_hosts", "broken_dns"])
def test_cutedsl_broadcasts_routed_address(
    monkeypatch: pytest.MonkeyPatch, bootstrap: tuple[Mock, Mock, Mock], dns_failure: bool
) -> None:
    """All ranks use rank 0's routed IP and fresh port without changing launcher env."""
    udp_socket, tcp_store, init_pg = bootstrap
    if dns_failure:
        monkeypatch.setattr(socket, "gethostbyname", Mock(side_effect=socket.gaierror("no DNS")))
    launcher_env = {"MASTER_ADDR": "stale-host", "MASTER_PORT": "29500"}
    for key, value in launcher_env.items():
        monkeypatch.setenv(key, value)
    comm = utils.mpi_comm()

    initialization.ensure_cutedsl_torch_distributed(ep_size=2)

    socket.socket.assert_called_once_with(socket.AF_INET, socket.SOCK_DGRAM)
    udp_socket.connect.assert_called_once()
    udp_socket.__exit__.assert_called_once()
    tcp_store.assert_called_once_with(
        "10.94.168.208",
        0,
        2,
        is_master=True,
        timeout=initialization.default_pg_timeout,
        wait_for_workers=False,
    )
    payload = comm.bcast.call_args.args[0]
    assert payload == ("10.94.168.208", 45123, False, None)
    comm.allgather.assert_not_called()
    assert init_pg.call_args.kwargs["store"] is tcp_store.return_value

    tcp_store.reset_mock()
    init_pg.reset_mock()
    monkeypatch.setattr(utils, "mpi_rank", lambda: 1)
    comm.bcast.side_effect = lambda value, root: payload
    initialization.ensure_cutedsl_torch_distributed(ep_size=2)

    tcp_store.assert_called_once_with(
        "10.94.168.208",
        45123,
        2,
        is_master=False,
        timeout=initialization.default_pg_timeout,
    )
    assert init_pg.call_args.kwargs["store"] is tcp_store.return_value
    assert {key: os.environ[key] for key in launcher_env} == launcher_env
    # Only rank 0 discovers the address; peers use the broadcast verbatim.
    udp_socket.connect.assert_called_once()


def test_cutedsl_keeps_non_loopback_hostname(bootstrap: tuple[Mock, Mock, Mock]) -> None:
    """Working hostname resolution does not probe or change the selected interface."""
    _, tcp_store, _ = bootstrap
    socket.gethostbyname.return_value = "10.94.168.209"

    initialization.ensure_cutedsl_torch_distributed(ep_size=2)

    socket.socket.assert_not_called()
    assert tcp_store.call_args.args[0] == "10.94.168.209"


@pytest.mark.parametrize("routed_addr", [None, "127.0.0.1", "169.254.1.1", "0.0.0.0"])
def test_cutedsl_no_routable_address_fails_on_all_hosts(
    monkeypatch: pytest.MonkeyPatch,
    bootstrap: tuple[Mock, Mock, Mock],
    routed_addr: str | None,
) -> None:
    """An unavailable route never turns multi-host loopback into a hanging client connection."""
    udp_socket, tcp_store, init_pg = bootstrap
    if routed_addr is None:
        udp_socket.connect.side_effect = OSError("Network is unreachable")
    else:
        udp_socket.getsockname.return_value = (routed_addr, 12345)
    comm = utils.mpi_comm()

    with pytest.raises(RuntimeError, match="got loopback 127.0.1.1"):
        initialization.ensure_cutedsl_torch_distributed(ep_size=2)
    payload = comm.bcast.call_args.args[0]
    tcp_store.reset_mock()
    monkeypatch.setattr(utils, "mpi_rank", lambda: 1)
    comm.bcast.side_effect = lambda value, root: payload

    with pytest.raises(RuntimeError, match="got loopback 127.0.1.1"):
        initialization.ensure_cutedsl_torch_distributed(ep_size=2)
    tcp_store.assert_not_called()
    init_pg.assert_not_called()
    udp_socket.__exit__.assert_called_once()


def test_cutedsl_single_host_can_still_use_loopback(bootstrap: tuple[Mock, Mock, Mock]) -> None:
    """Offline single-host MPI launches keep their loopback fallback."""
    udp_socket, tcp_store, init_pg = bootstrap
    udp_socket.connect.side_effect = OSError("Network is unreachable")
    utils.mpi_comm().allgather.return_value = ["node0", "node0"]

    initialization.ensure_cutedsl_torch_distributed(ep_size=2)

    assert tcp_store.call_args.args[0] == "127.0.1.1"
    init_pg.assert_called_once()
