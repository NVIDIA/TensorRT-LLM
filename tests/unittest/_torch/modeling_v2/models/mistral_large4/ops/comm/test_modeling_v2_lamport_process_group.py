# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the Lamport process group's cross-node rendezvous."""

import ctypes
import os
import socket
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.distributed as dist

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


def _mpi_comm(monkeypatch, rank, address=None):
    comm = Mock()
    comm.Get_size.return_value = 8
    comm.Get_rank.return_value = rank
    comm.bcast.side_effect = lambda value, root: value if rank == root else address
    monkeypatch.setitem(
        sys.modules, "mpi4py", SimpleNamespace(MPI=SimpleNamespace(COMM_WORLD=comm))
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

    _lamport.ensure_process_group(rank=0, world=8)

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

    _lamport.ensure_process_group(rank=3, world=8)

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

    _lamport.ensure_process_group(rank=5, world=8)

    discover.assert_not_called()
    open_socket.assert_not_called()
    comm.bcast.assert_called_once_with(None, root=0)
    assert os.environ["MASTER_ADDR"] == "10.20.30.40"
    assert os.environ["MASTER_PORT"] == "23456"
    process_group.assert_called_once_with(
        backend="nccl", rank=5, world_size=8, device_id=torch.device("cuda", 2)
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
    monkeypatch.setattr(symm_mem, "empty", fake_empty)
    monkeypatch.setattr(symm_mem, "rendezvous", lambda tensor, group: _FakeHandle(tensor))
    monkeypatch.setattr(
        torch, "zeros", lambda size, dtype, device: torch.empty(size, dtype=dtype, device="cpu")
    )
    monkeypatch.setattr(
        torch, "tensor", lambda data, dtype, device: torch.as_tensor(data, dtype=dtype)
    )
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)
    monkeypatch.setattr(_lamport._ar, "compile_pure_for_rank", lambda *a, **kw: "pure")
    monkeypatch.setattr(_lamport._ar, "compile_fused_for_rank", lambda *a, **kw: "fused")
    monkeypatch.setattr(_lamport._ar, "compile_fused_out_quant_for_rank", lambda *a, **kw: "quant")
    monkeypatch.setattr(_lamport._ar, "compile_fused_twoshot_for_rank", lambda *a, **kw: "twoshot")

    ws = _lamport.build_workspace(hidden=8, eps=1e-5, max_rows=32768, rank=0, world=8)
    assert allocations == [
        ((3, 2, 8192), torch.int32),
        ((3, 8, 32768 * 8), torch.bfloat16),
    ]
    assert tuple(ws.flags.shape) == (3, 2, 8192)
    assert ws.flags.numel() * ws.flags.element_size() == 192 * 1024
    assert all(tuple(pf.shape) == (3, 2, 8192) for pf in ws.peer_flags)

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
