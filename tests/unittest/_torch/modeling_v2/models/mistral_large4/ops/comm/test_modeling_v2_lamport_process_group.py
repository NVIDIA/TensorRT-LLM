# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the Lamport process group's cross-node rendezvous."""

import os
import socket
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm import _utils as trtllm_utils
from tensorrt_llm._torch.disaggregation.native import utils as native_utils
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import _lamport

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def process_group(monkeypatch):
    for name in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    initialize = Mock()
    monkeypatch.setattr(dist, "init_process_group", initialize)
    return initialize


def _mpi_comm(monkeypatch, rank, address=None, size=8):
    """The engine's communicator (`tensorrt_llm._utils.mpi_comm()`) as rank `rank` of `size`.
    `MPI.COMM_WORLD` is a larger world that nothing may use."""
    comm = Mock()
    comm.Get_size.return_value = size
    comm.Get_rank.return_value = rank
    comm.bcast.side_effect = lambda value, root: value if rank == root else address
    monkeypatch.setattr(trtllm_utils, "mpi_comm", lambda: comm)
    world = Mock(side_effect=AssertionError("COMM_WORLD is not the engine's communicator"))
    world.Get_size.side_effect = world.Get_rank.side_effect = world.bcast.side_effect = (
        AssertionError("COMM_WORLD is not the engine's communicator")
    )
    monkeypatch.setitem(
        sys.modules, "mpi4py", SimpleNamespace(MPI=SimpleNamespace(COMM_WORLD=world))
    )
    return comm


def test_mpi_root_broadcasts_routable_address_for_loopback_hostname(monkeypatch, process_group):
    comm = _mpi_comm(monkeypatch, rank=0)
    monkeypatch.setattr(socket, "gethostname", lambda: "rank-zero")
    monkeypatch.setattr(socket, "gethostbyname", lambda name: "127.0.1.1")
    listener = MagicMock()
    listener.__enter__.return_value = listener
    listener.getsockname.return_value = ("0.0.0.0", 23456)
    route = MagicMock()
    route.__enter__.return_value = route
    route.getsockname.return_value = ("10.20.30.40", 54321)
    monkeypatch.setattr(
        socket,
        "socket",
        lambda family=socket.AF_INET, kind=socket.SOCK_STREAM: (
            route if kind == socket.SOCK_DGRAM else listener
        ),
    )

    assert _lamport.ensure_process_group(rank=0, world=8) is True

    listener.bind.assert_called_once_with(("", 0))
    route.connect.assert_called_once_with(("10.255.255.255", 1))
    comm.bcast.assert_called_once_with(("10.20.30.40", 23456), root=0)
    assert os.environ["MASTER_ADDR"] == "10.20.30.40"
    assert os.environ["MASTER_PORT"] == "23456"
    process_group.assert_called_once_with(
        backend="nccl", rank=0, world_size=8, device_id=torch.device("cuda", 2)
    )


def test_explicit_rendezvous_environment_skips_discovery(monkeypatch, process_group):
    for name, value in {
        "MASTER_ADDR": "explicit-master.example",
        "MASTER_PORT": "34567",
        "RANK": "3",
        "WORLD_SIZE": "8",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    discover = Mock(side_effect=AssertionError("Explicit rendezvous must not discover an address"))
    monkeypatch.setattr(native_utils, "get_local_ip", discover)

    assert _lamport.ensure_process_group(rank=3, world=8) is True

    discover.assert_not_called()
    assert os.environ["MASTER_ADDR"] == "explicit-master.example"
    assert os.environ["MASTER_PORT"] == "34567"
    process_group.assert_called_once_with(
        backend="nccl", rank=3, world_size=8, device_id=torch.device("cuda", 2)
    )


def test_mpi_nonroot_uses_broadcast_address(monkeypatch, process_group):
    comm = _mpi_comm(monkeypatch, rank=5, address=("10.20.30.40", 23456))
    discover = Mock(side_effect=AssertionError("Only rank zero chooses the rendezvous address"))
    monkeypatch.setattr(native_utils, "get_local_ip", discover)
    open_socket = Mock(side_effect=AssertionError("Only rank zero chooses the rendezvous port"))
    monkeypatch.setattr(socket, "socket", open_socket)

    assert _lamport.ensure_process_group(rank=5, world=8) is True

    discover.assert_not_called()
    open_socket.assert_not_called()
    comm.bcast.assert_called_once_with(None, root=0)
    assert os.environ["MASTER_ADDR"] == "10.20.30.40"
    assert os.environ["MASTER_PORT"] == "23456"
    process_group.assert_called_once_with(
        backend="nccl", rank=5, world_size=8, device_id=torch.device("cuda", 2)
    )


def test_existing_group_and_disaggregated_communicator(monkeypatch, process_group):
    """Existing process group is reused; disaggregated ranks use their own MPI communicator
    and reject mismatched communicators."""
    # Disaggregated generation server (8 ranks inside a 12-rank MPI world).
    for name, value in {
        "MASTER_ADDR": "world-master.example",
        "MASTER_PORT": "29500",
        "RANK": "9",
        "WORLD_SIZE": "12",
    }.items():
        monkeypatch.setenv(name, value)
    comm = _mpi_comm(monkeypatch, rank=5, address=("10.20.30.40", 23456))
    assert _lamport.ensure_process_group(rank=5, world=8) is True
    comm.bcast.assert_called_once_with(None, root=0)
    assert os.environ["MASTER_ADDR"] == "10.20.30.40"
    assert os.environ["MASTER_PORT"] == "23456"

    # Mismatched communicator is refused before init_process_group.
    process_group.reset_mock()
    _mpi_comm(monkeypatch, rank=9, size=12)
    with pytest.raises(AssertionError, match="rank 9 of 12"):
        _lamport.ensure_process_group(rank=5, world=8)
    process_group.assert_not_called()

    # Already-initialized process group is returned as-is without reinitializing.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 6)
    assert _lamport.ensure_process_group(rank=6, world=8) is False
    process_group.assert_not_called()


def test_build_workspace_sizes_ready_flags_by_four_row_blocks(monkeypatch):
    import torch.distributed._symmetric_memory as symm_mem

    allocations = []

    def fake_empty(shape, *, dtype, device):
        allocations.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device="cpu")

    class _FakeHandle:
        multicast_ptr = 0

        def __init__(self, tensor):
            self._tensor = tensor

        def get_buffer(self, peer, shape, dtype):
            assert tuple(shape) == tuple(self._tensor.shape)
            assert dtype == self._tensor.dtype
            return self._tensor

    monkeypatch.setattr(_lamport, "ensure_process_group", lambda rank, world: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    cap = [(10, 7)]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: cap[0])
    monkeypatch.setattr(symm_mem, "empty", fake_empty)
    monkeypatch.setattr(symm_mem, "rendezvous", lambda tensor, group: _FakeHandle(tensor))
    monkeypatch.setattr(
        torch, "zeros", lambda size, dtype, device: torch.empty(size, dtype=dtype, device="cpu")
    )
    monkeypatch.setattr(
        torch, "tensor", lambda data, dtype, device: torch.as_tensor(data, dtype=dtype)
    )
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)
    recorded: dict[str, dict] = {}

    def _rec(name: str):
        def _fn(*_a, **kw):
            key = f"{name}_add2" if kw.get("add_second_input") else name
            recorded[key] = dict(kw)
            return key

        return _fn

    monkeypatch.setattr(_lamport._ar, "compile_pure_for_rank", _rec("pure"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_for_rank", _rec("fused"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_out_quant_for_rank", _rec("quant"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_twoshot_for_rank", _rec("twoshot"))

    ws = _lamport.build_workspace(
        hidden=8, eps=1e-5, max_rows=32768, rank=0, world=8, add_second_input=True
    )
    assert allocations == [
        ((3, 8, 32768 * 8), torch.bfloat16),
        ((3, 2, 8192), torch.int32),
    ]
    assert tuple(ws.flags.shape) == (3, 2, 8192)
    assert ws.flags.numel() * ws.flags.element_size() == 192 * 1024
    assert all(tuple(pf.shape) == (3, 2, 8192) for pf in ws.peer_flags)
    # SM107 leaves parallel_poll_peers unset so SM107 TP8/TP16 uses its tuned heuristic.
    for key in ("pure", "fused", "fused_add2", "quant", "twoshot"):
        assert "parallel_poll_peers" not in recorded[key]

    # Non-SM107 (e.g. SM103 GB300) explicitly disables parallel_poll_peers on fused compiles only.
    cap[0] = (10, 3)
    recorded.clear()
    _lamport.build_workspace(
        hidden=8, eps=1e-5, max_rows=32768, rank=0, world=8, add_second_input=True
    )
    assert "parallel_poll_peers" not in recorded["pure"]
    assert "parallel_poll_peers" not in recorded["twoshot"]
    for key in ("fused", "fused_add2", "quant"):
        assert recorded[key]["parallel_poll_peers"] is False

    allocations.clear()
    ws_odd = _lamport.build_workspace(hidden=8, eps=1e-5, max_rows=10, rank=0, world=4)
    assert allocations == [
        ((3, 4, 10 * 8), torch.bfloat16),
        ((3, 2, 3), torch.int32),
    ]
    assert tuple(ws_odd.flags.shape) == (3, 2, 3)
