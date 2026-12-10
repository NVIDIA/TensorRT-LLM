# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the Lamport process group's cross-node rendezvous and topology checks."""

import ctypes
import os
import socket
from contextlib import nullcontext
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.constants import default_pg_timeout

from tensorrt_llm import _utils as trtllm_utils
from tensorrt_llm._torch.disaggregation.native import utils as native_utils
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _lamport,
    _lamport_topology,
)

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
    """The engine's communicator (`tensorrt_llm._utils.mpi_comm()`) as rank `rank` of `size`."""
    comm = Mock()
    comm.Get_size.return_value = size
    comm.Get_rank.return_value = rank
    comm.bcast.side_effect = lambda value, root: value if rank == root else address
    comm.allgather.side_effect = lambda name: [name] * size
    monkeypatch.setattr(trtllm_utils, "mpi_comm", lambda: comm)
    return comm


@pytest.mark.parametrize("dns_addr", ["127.0.1.1", "172.17.0.2"])
def test_mpi_root_broadcasts_routable_address_via_get_local_ip(
    monkeypatch, process_group, dns_addr
):
    comm = _mpi_comm(monkeypatch, rank=0)
    monkeypatch.setattr(socket, "gethostname", lambda: "rank-zero")
    monkeypatch.setattr(socket, "gethostbyname", lambda name: dns_addr)
    route = MagicMock()
    route.__enter__.return_value = route
    route.getsockname.return_value = ("10.20.30.40", 54321)
    monkeypatch.setattr(
        socket,
        "socket",
        lambda family=socket.AF_INET, kind=socket.SOCK_STREAM: route,
    )
    fake_store = Mock(port=23456)
    tcp_store = Mock(return_value=fake_store)
    monkeypatch.setattr(dist, "TCPStore", tcp_store)

    _lamport.ensure_process_group(rank=0, world=8)

    route.connect.assert_called_once_with(("10.255.255.255", 1))
    tcp_store.assert_called_once_with(
        "10.20.30.40",
        0,
        8,
        is_master=True,
        timeout=default_pg_timeout,
        wait_for_workers=False,
    )
    comm.bcast.assert_called_once_with(("10.20.30.40", 23456, False, None), root=0)
    assert os.environ["MASTER_ADDR"] == ""
    assert os.environ["MASTER_PORT"] == ""
    process_group.assert_called_once_with(
        backend="nccl",
        rank=0,
        world_size=8,
        device_id=torch.device("cuda", 2),
        store=fake_store,
    )


def test_explicit_rendezvous_environment_skips_discovery(monkeypatch, process_group):
    for name, value in {
        "MASTER_ADDR": "explicit-master.example",
        "MASTER_PORT": "34567",
        "RANK": "3",
        "WORLD_SIZE": "8",
    }.items():
        monkeypatch.setenv(name, value)
    single_comm = Mock()
    single_comm.Get_size.return_value = 1
    single_comm.Get_rank.return_value = 0
    monkeypatch.setattr(trtllm_utils, "mpi_comm", lambda: single_comm)
    discover = Mock(side_effect=AssertionError("Explicit rendezvous must not discover an address"))
    monkeypatch.setattr(native_utils, "get_local_ip", discover)

    _lamport.ensure_process_group(rank=3, world=8)

    discover.assert_not_called()
    single_comm.bcast.assert_not_called()
    assert os.environ["MASTER_ADDR"] == "explicit-master.example"
    assert os.environ["MASTER_PORT"] == "34567"
    process_group.assert_called_once_with(
        backend="nccl", rank=3, world_size=8, device_id=torch.device("cuda", 2)
    )


def test_mpi_nonroot_uses_broadcast_address(monkeypatch, process_group):
    comm = _mpi_comm(monkeypatch, rank=5, address=("10.20.30.40", 23456, False, None))
    discover = Mock(side_effect=AssertionError("Only rank zero chooses the rendezvous address"))
    monkeypatch.setattr(native_utils, "get_local_ip", discover)
    open_socket = Mock(side_effect=AssertionError("Only rank zero chooses the rendezvous port"))
    monkeypatch.setattr(socket, "socket", open_socket)
    fake_store = Mock()
    tcp_store = Mock(return_value=fake_store)
    monkeypatch.setattr(dist, "TCPStore", tcp_store)

    _lamport.ensure_process_group(rank=5, world=8)

    discover.assert_not_called()
    open_socket.assert_not_called()
    comm.bcast.assert_called_once_with(None, root=0)
    tcp_store.assert_called_once_with(
        "10.20.30.40",
        23456,
        8,
        is_master=False,
        timeout=default_pg_timeout,
    )
    assert os.environ["MASTER_ADDR"] == ""
    assert os.environ["MASTER_PORT"] == ""
    process_group.assert_called_once_with(
        backend="nccl",
        rank=5,
        world_size=8,
        device_id=torch.device("cuda", 2),
        store=fake_store,
    )


def test_existing_group_and_disaggregated_communicator(monkeypatch, process_group):
    """Existing process group is reused; disaggregated ranks use their own MPI communicator
    with a fresh TCPStore without mutating env, and reject mismatched communicators."""
    # Disaggregated generation server (8 ranks inside a 12-rank MPI world).
    for name, value in {
        "MASTER_ADDR": "world-master.example",
        "MASTER_PORT": "29500",
        "RANK": "9",
        "WORLD_SIZE": "12",
    }.items():
        monkeypatch.setenv(name, value)
    comm = _mpi_comm(monkeypatch, rank=5, address=("10.20.30.40", 23456, False, None))
    fake_store = Mock()
    tcp_store = Mock(return_value=fake_store)
    monkeypatch.setattr(dist, "TCPStore", tcp_store)

    _lamport.ensure_process_group(rank=5, world=8)

    comm.bcast.assert_called_once_with(None, root=0)
    tcp_store.assert_called_once_with(
        "10.20.30.40", 23456, 8, is_master=False, timeout=default_pg_timeout
    )
    assert os.environ["MASTER_ADDR"] == "world-master.example"
    assert os.environ["MASTER_PORT"] == "29500"
    process_group.assert_called_once_with(
        backend="nccl",
        rank=5,
        world_size=8,
        device_id=torch.device("cuda", 2),
        store=fake_store,
    )

    # Mismatched communicator is refused before any collective or init_process_group.
    process_group.reset_mock()
    tcp_store.reset_mock()
    _mpi_comm(monkeypatch, rank=9, size=12)
    with pytest.raises(RuntimeError, match="rank 9 of 12"):
        _lamport.ensure_process_group(rank=5, world=8)
    tcp_store.assert_not_called()
    process_group.assert_not_called()

    # Already-initialized process group is returned as-is without reinitializing.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 6)
    _lamport.ensure_process_group(rank=6, world=8)
    process_group.assert_not_called()


def test_rank_zero_preserves_matching_launcher_master_addr_on_fresh_port(
    monkeypatch, process_group
):
    """Rank 0 preserves MASTER_ADDR on port 0 only when the full launcher env matches."""
    for name, value in {
        "MASTER_ADDR": "10.20.30.50",
        "MASTER_PORT": "29500",
        "RANK": "0",
        "WORLD_SIZE": "8",
    }.items():
        monkeypatch.setenv(name, value)
    comm = _mpi_comm(monkeypatch, rank=0)
    discover = Mock(side_effect=AssertionError("Matching launcher env should keep MASTER_ADDR"))
    monkeypatch.setattr(native_utils, "get_local_ip", discover)
    fake_store = Mock(port=45123)
    tcp_store = Mock(return_value=fake_store)
    monkeypatch.setattr(dist, "TCPStore", tcp_store)

    _lamport.ensure_process_group(rank=0, world=8)

    discover.assert_not_called()
    tcp_store.assert_called_once_with(
        "10.20.30.50",
        0,
        8,
        is_master=True,
        timeout=default_pg_timeout,
        wait_for_workers=False,
    )
    comm.bcast.assert_called_once_with(("10.20.30.50", 45123, False, None), root=0)
    assert os.environ["MASTER_ADDR"] == "10.20.30.50"
    assert os.environ["MASTER_PORT"] == "29500"
    process_group.assert_called_once_with(
        backend="nccl",
        rank=0,
        world_size=8,
        device_id=torch.device("cuda", 2),
        store=fake_store,
    )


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

    def gather_on_one_host(peers, value):
        peers[:] = [value] * len(peers)

    monkeypatch.setattr(_lamport, "ensure_process_group", lambda rank, world: None)
    monkeypatch.setattr(dist, "all_gather_object", gather_on_one_host)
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
        ((3, 2, 8192), torch.int32),
        ((3, 8, 32768 * 8), torch.bfloat16),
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
        ((3, 2, 3), torch.int32),
        ((3, 4, 10 * 8), torch.bfloat16),
    ]
    assert tuple(ws_odd.flags.shape) == (3, 2, 3)


@pytest.mark.parametrize(
    ("remote_domain", "remote_error", "import_denied", "expected"),
    [
        ((b"rack-a", 0), None, False, None),
        ((b"rack-b", 0), None, False, "NVLink domain"),
        ((b"rack-a", 1), None, False, "NVLink domain"),
        (None, "NVLink fabric is not ready", False, "Rank 4 on tray-b"),
        ((b"rack-a", 0), "cannot export CUDA fabric memory", False, "Rank 4 on tray-b"),
        ((b"rack-a", 0), None, True, "could not import rank 4"),
    ],
)
def test_cross_host_lamport_requires_shared_fabric(
    monkeypatch, remote_domain, remote_error, import_denied, expected
):
    topology = _lamport_topology
    monkeypatch.setattr(socket, "gethostname", lambda: "tray-a")
    monkeypatch.setattr(topology.symm_mem, "get_backend", lambda device: "CUDA")
    monkeypatch.setattr(topology, "_fabric_domain", lambda device: (b"rack-a", 0))
    monkeypatch.setattr(topology, "_export_fabric_handle", lambda buf: b"local")
    ok = topology.cuda.CUresult.CUDA_SUCCESS
    imported = Mock(
        return_value=(topology.cuda.CUresult.CUDA_ERROR_NOT_PERMITTED, 0)
        if import_denied
        else (ok, 123)
    )
    released = Mock(return_value=(ok,))
    monkeypatch.setattr(topology.cuda, "cuMemImportFromShareableHandle", imported)
    monkeypatch.setattr(topology.cuda, "cuMemRelease", released)

    def all_gather(peers, local):
        if local == "tray-a":
            peers[:] = ["tray-a"] * 4 + ["tray-b"] * 4
        elif isinstance(local, tuple):
            peers[:] = [local] * 4 + [(remote_domain, "CUDA", b"remote", remote_error)] * 4
        else:
            peers[:] = [local] + [None] * 7

    monkeypatch.setattr(dist, "all_gather_object", all_gather)
    buffer = torch.empty(1)
    if expected:
        with pytest.raises(RuntimeError, match=expected):
            topology.check_lamport_topology(buffer, 8)
        released.assert_not_called()
    else:
        topology.check_lamport_topology(buffer, 8)
        assert imported.call_count == released.call_count == 4
        imported.assert_called_with(bytearray(b"remote"), topology._FABRIC)


@pytest.mark.parametrize(
    ("ready", "status", "uuid", "valid"),
    [
        (True, 0, bytes(range(16)), True),
        (False, 0, bytes(range(16)), False),
        (True, 1, bytes(range(16)), False),
        (True, 0, bytes(16), False),
    ],
)
def test_fabric_domain_uses_bound_gpu_and_requires_completed_registration(
    monkeypatch, ready, status, uuid, valid
):
    topology = _lamport_topology
    nvml = topology.pynvml
    monkeypatch.setattr(topology, "pynvml_context", nullcontext)
    device_uuid = Mock(return_value="GPU-remapped")
    monkeypatch.setattr(topology, "get_device_uuid", device_uuid)
    lookup = Mock(return_value="device handle")
    monkeypatch.setattr(nvml, "nvmlDeviceGetHandleByUUID", lookup)

    def fabric_info(handle, ptr):
        assert handle == "device handle"
        info = ctypes.cast(ptr, ctypes.POINTER(nvml.c_nvmlGpuFabricInfo_v2_t)).contents
        info.clusterUuid[:] = uuid
        info.cliqueId = 0
        info.state = (
            nvml.NVML_GPU_FABRIC_STATE_COMPLETED
            if ready
            else nvml.NVML_GPU_FABRIC_STATE_NOT_STARTED
        )
        info.status = status

    monkeypatch.setattr(nvml, "nvmlDeviceGetGpuFabricInfoV", fabric_info)
    if valid:
        assert topology._fabric_domain(3) == (uuid, 0)
    else:
        with pytest.raises(RuntimeError, match="NVLink fabric is not ready"):
            topology._fabric_domain(3)
    device_uuid.assert_called_once_with(3)
    lookup.assert_called_once_with("GPU-remapped")
