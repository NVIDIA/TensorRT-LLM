# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the Lamport process group's cross-node rendezvous."""

import ctypes
import os
import pickle
import socket
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.constants import default_pg_timeout

__extra_import_path__ = ["~/tests/integration"]

import tensorrt_llm._utils as utils
from tensorrt_llm._torch.disaggregation.native import utils as native_utils
from tensorrt_llm._torch.distributed import peer_buffers
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _lamport,
    _lamport_topology,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def process_group(monkeypatch):
    for name in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE"):
        monkeypatch.setenv(name, "")
    for name in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    initialize = Mock()
    monkeypatch.setattr(dist, "init_process_group", initialize)
    return initialize


def _mpi_comm(monkeypatch, rank, address=None, size=8):
    comm = Mock()
    comm.Get_size.return_value = size
    comm.Get_rank.return_value = rank
    comm.bcast.side_effect = lambda value, root: value if rank == root else address
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    monkeypatch.setattr(utils, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(
        utils,
        "MPI",
        SimpleNamespace(Is_initialized=lambda: True, Is_finalized=lambda: False),
    )
    monkeypatch.setattr(utils, "mpi_comm", lambda: comm)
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

    def _udp_socket(family=socket.AF_INET, kind=socket.SOCK_STREAM):
        assert (family, kind) == (socket.AF_INET, socket.SOCK_DGRAM)
        return route

    monkeypatch.setattr(socket, "socket", _udp_socket)
    fake_store = Mock(port=23456)
    tcp_store = Mock(return_value=fake_store)
    monkeypatch.setattr(dist, "TCPStore", tcp_store)

    _lamport.ensure_process_group(rank=0, world=8)

    route.connect.assert_called_once_with(("10.255.255.255", 1))
    tcp_store.assert_called_once()
    assert tcp_store.call_args.args == ("10.20.30.40", 0, 8)
    assert tcp_store.call_args.kwargs["is_master"] is True
    assert tcp_store.call_args.kwargs["timeout"] == default_pg_timeout
    assert tcp_store.call_args.kwargs["wait_for_workers"] is False
    comm.bcast.assert_called_once_with(("10.20.30.40", 23456, False, None, None), root=0)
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
    single_comm = _mpi_comm(monkeypatch, rank=0, size=1)
    discover = Mock(side_effect=AssertionError("Explicit rendezvous must not discover an address"))
    monkeypatch.setattr(native_utils, "get_local_ip", discover)

    _lamport.ensure_process_group(rank=3, world=8)

    discover.assert_not_called()
    single_comm.Get_size.assert_called_once()
    single_comm.bcast.assert_not_called()
    assert os.environ["MASTER_ADDR"] == "explicit-master.example"
    assert os.environ["MASTER_PORT"] == "34567"
    process_group.assert_called_once_with(
        backend="nccl", rank=3, world_size=8, device_id=torch.device("cuda", 2)
    )


def test_mpi_nonroot_uses_broadcast_address(monkeypatch, process_group):
    comm = _mpi_comm(monkeypatch, rank=5, address=("10.20.30.40", 23456, False, None, None))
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
    tcp_store.assert_called_once()
    assert tcp_store.call_args.args == ("10.20.30.40", 23456, 8)
    assert tcp_store.call_args.kwargs["is_master"] is False
    assert tcp_store.call_args.kwargs["timeout"] == default_pg_timeout
    assert os.environ["MASTER_ADDR"] == ""
    assert os.environ["MASTER_PORT"] == ""
    process_group.assert_called_once_with(
        backend="nccl",
        rank=5,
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
            if kw.get("add_second_input"):
                key = f"{name}_add2"
            elif kw.get("skip_publish"):
                if (
                    name == "fused"
                    and f"{name}_skip_publish" in recorded
                    and kw.get("ctas_per_row") != _lamport._MID_CTAS_PER_ROW
                ):
                    key = f"{name}_skip_publish_moe"
                else:
                    key = f"{name}_skip_publish"
            else:
                key = name
            if kw.get("ctas_per_row") == _lamport._MID_CTAS_PER_ROW:
                key = f"{key}_mid"
            recorded[key] = dict(kw)
            return key

        return _fn

    monkeypatch.setattr(_lamport._ar, "compile_pure_for_rank", _rec("pure"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_for_rank", _rec("fused"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_out_quant_for_rank", _rec("quant"))
    monkeypatch.setattr(_lamport._ar, "compile_fused_twoshot_for_rank", _rec("twoshot"))
    monkeypatch.setattr(
        _lamport._ar, "compile_fused_twoshot_out_quant_for_rank", _rec("twoshot_quant")
    )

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
    assert ws.fused_skip_publish is None
    assert recorded["pure"]["pure_elide_self_rank"] is True
    # SM107 leaves parallel_poll_peers unset so SM107 TP8/TP16 uses its tuned heuristic.
    for key in ("pure", "fused", "fused_add2", "quant", "twoshot"):
        assert "parallel_poll_peers" not in recorded[key]

    # SM103 (GB300) explicitly enables parallel_poll_peers on fused compiles; skip_publish
    # compiles only when multicast is available.
    cap[0] = (10, 3)
    recorded.clear()
    ws_no_mc = _lamport.build_workspace(
        hidden=8,
        eps=1e-5,
        max_rows=32768,
        rank=0,
        world=8,
        add_second_input=True,
        skip_publish=True,
    )
    assert ws_no_mc.fused_skip_publish is None
    assert ws_no_mc.fused_quant_skip_publish is None
    assert "parallel_poll_peers" not in recorded["pure"]
    assert "parallel_poll_peers" not in recorded["twoshot"]
    for key in ("fused", "fused_add2", "quant"):
        assert recorded[key]["parallel_poll_peers"] is True

    class _FakeMcHandle(_FakeHandle):
        multicast_ptr = 0x10000

    monkeypatch.setattr(symm_mem, "rendezvous", lambda tensor, group: _FakeMcHandle(tensor))
    recorded.clear()
    ws_mc = _lamport.build_workspace(
        hidden=8,
        eps=1e-5,
        max_rows=32768,
        rank=0,
        world=4,
        add_second_input=True,
        skip_publish=True,
        twoshot_quant=True,
    )
    assert ws_mc.fused_skip_publish == "fused_skip_publish"
    assert recorded["fused_skip_publish"]["skip_publish"] is True
    assert recorded["fused_skip_publish"]["multicast_publish"] is True
    assert recorded["fused_skip_publish"]["elide_self_rank"] is False
    assert recorded["fused_skip_publish"]["pdl_release_policy"] == "entry"
    assert ws_mc.fused_skip_publish_moe == ws_mc.fused_skip_publish
    assert ws_mc.fused_quant_skip_publish == "quant_skip_publish"
    assert recorded["quant_skip_publish"]["skip_publish"] is True
    assert recorded["quant_skip_publish"]["multicast_publish"] is True
    assert recorded["quant_skip_publish"]["elide_self_rank"] is False
    assert ws_mc.fused_twoshot_quant == "twoshot_quant"
    assert recorded["twoshot_quant"]["pdl_release_policy"] == "output_safe"
    # SM103 world=4 keeps parallel_poll_peers=False while preserving HEAD two-shot defaults.
    for key in ("fused", "fused_add2", "quant"):
        assert recorded[key]["parallel_poll_peers"] is False
    assert "direct" not in recorded["twoshot"]
    assert "clear_mode" not in recorded["twoshot"]
    assert tuple(ws_mc.flags.shape) == (3, 2, 8192)
    assert ws_mc.twoshot_above == _lamport.TWOSHOT_ABOVE
    assert ws_no_mc.twoshot_above == _lamport.TWOSHOT_ABOVE
    assert "direct" not in recorded["pure"]
    assert ws.fused_twoshot_quant is None
    assert ws_mc.fused_mid is None

    # SM103 world=8 and world=16 with hidden=6144 compile dual-geometry mid-M kernels (c4_t256),
    # elide_self_rank=False on all skip_publish kernels (matching y.store / out.store elision on
    # wo and MoE AR-push callers), and 152-SM NVLS two-shot (rows_per_cta=2, tpb=768).
    for world_sz, expect_low_tpb, expect_ts_above, expect_elide in (
        (8, None, 640, False),
        (16, 96, 384, False),
    ):
        recorded.clear()
        ws_w = _lamport.build_workspace(
            hidden=6144,
            eps=1e-5,
            max_rows=64,
            rank=0,
            world=world_sz,
            add_second_input=True,
            skip_publish=True,
        )
        assert ws_w.fused_mid == "fused_mid"
        assert ws_w.fused_quant_mid == "quant_mid"
        assert ws_w.fused_add2_mid == "fused_add2_mid"
        assert ws_w.fused_skip_publish_mid == "fused_skip_publish_mid"
        assert ws_w.fused_quant_skip_publish_mid == "quant_skip_publish_mid"
        assert ws_w.twoshot_above == expect_ts_above
        assert tuple(ws_w.flags.shape) == (3, 2, 32)
        assert recorded["twoshot"]["direct"] == 0
        assert recorded["twoshot"]["max_ctas"] == 152
        assert recorded["twoshot"]["consumer_ctas"] == 0
        assert recorded["twoshot"]["rows_per_cta"] == 2
        assert recorded["twoshot"]["threads_per_block"] == 768
        assert recorded["twoshot"]["clear_mode"] == 2
        assert recorded["twoshot"]["early_release_sum"] is True
        assert recorded["fused"].get("fused_threads_per_block") == expect_low_tpb
        assert recorded["quant"].get("threads_per_block") == expect_low_tpb
        assert recorded["fused_mid"]["ctas_per_row"] == 4
        assert recorded["fused_mid"]["fused_threads_per_block"] == 256
        assert recorded["quant_mid"]["ctas_per_row"] == 4
        assert recorded["quant_mid"]["threads_per_block"] == 256
        assert recorded["fused_skip_publish"]["elide_self_rank"] is expect_elide
        assert recorded["fused_skip_publish"]["pdl_release_policy"] == "entry"
        if expect_elide:
            assert ws_w.fused_skip_publish_moe == "fused_skip_publish_moe"
            assert recorded["fused_skip_publish_moe"]["elide_self_rank"] is False
            assert recorded["fused_skip_publish_moe"]["pdl_release_policy"] == "entry"
        else:
            assert ws_w.fused_skip_publish_moe == ws_w.fused_skip_publish
        assert recorded["fused_skip_publish_mid"]["elide_self_rank"] is expect_elide
        assert recorded["fused_skip_publish_mid"]["pdl_release_policy"] == "entry"
        assert recorded["quant_skip_publish_mid"]["elide_self_rank"] is expect_elide
        assert recorded["fused"]["pdl_release_policy"] == "entry"
        assert recorded["fused_mid"]["pdl_release_policy"] == "entry"

    # Other capabilities explicitly disable parallel_poll_peers on fused compiles.
    cap[0] = (10, 0)
    recorded.clear()
    _lamport.build_workspace(
        hidden=8, eps=1e-5, max_rows=32768, rank=0, world=8, add_second_input=True
    )
    for key in ("fused", "fused_add2", "quant"):
        assert recorded[key]["parallel_poll_peers"] is False

    allocations.clear()
    ws_odd = _lamport.build_workspace(hidden=8, eps=1e-5, max_rows=10, rank=0, world=4)
    assert allocations == [
        ((3, 2, 3), torch.int32),
        ((3, 4, 10 * 8), torch.bfloat16),
    ]
    assert tuple(ws_odd.flags.shape) == (3, 2, 3)

    # TRTLLM_ENABLE_PDL=0 propagates False to every compile, including both two-shot builds.
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    cap[0] = (10, 3)
    recorded.clear()
    _lamport.build_workspace(
        hidden=8,
        eps=1e-5,
        max_rows=32768,
        rank=0,
        world=4,
        add_second_input=True,
        skip_publish=True,
        twoshot_quant=True,
    )
    assert recorded["twoshot"]["use_pdl"] is False
    assert recorded["twoshot_quant"]["use_pdl"] is False
    assert all(kw["use_pdl"] is False for kw in recorded.values())


def test_build_workspace_aborts_before_buffer_allocation_and_rendezvous(monkeypatch):
    import torch.distributed._symmetric_memory as symm_mem

    allocations = []

    def fake_empty(shape, *, dtype, device):
        allocations.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device="cpu")

    rendezvous = Mock(
        side_effect=AssertionError("Rendezvous must not run after topology rejection")
    )
    monkeypatch.setattr(_lamport, "ensure_process_group", lambda rank, world: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(symm_mem, "empty", fake_empty)
    monkeypatch.setattr(symm_mem, "rendezvous", rendezvous)
    monkeypatch.setattr(
        _lamport,
        "check_lamport_topology",
        Mock(side_effect=RuntimeError("cross-host peer memory rejected")),
    )

    with pytest.raises(RuntimeError, match="cross-host peer memory rejected"):
        _lamport.build_workspace(hidden=8, eps=1e-5, max_rows=32768, rank=0, world=8)

    assert allocations == [((3, 2, 8192), torch.int32)]
    rendezvous.assert_not_called()


@pytest.mark.parametrize(
    ("export_ok", "payload"),
    [
        (True, SimpleNamespace(data=b"fabric-bytes")),
        (True, b"raw-fabric-bytes"),
        (False, b"unused"),
    ],
)
def test_export_fabric_handle_checks_status_and_releases_retained_handle(
    monkeypatch, export_ok, payload
):
    topology = _lamport_topology
    ok = topology.cuda.CUresult.CUDA_SUCCESS
    status = ok if export_ok else topology.cuda.CUresult.CUDA_ERROR_NOT_PERMITTED
    buffer = torch.empty(1)
    retained = Mock(return_value=(ok, 77))
    exported = Mock(return_value=(status, payload))
    released = Mock(return_value=(ok,))
    monkeypatch.setattr(topology.cuda, "cuMemRetainAllocationHandle", retained)
    monkeypatch.setattr(topology.cuda, "cuMemExportToShareableHandle", exported)
    monkeypatch.setattr(topology.cuda, "cuMemRelease", released)

    if export_ok:
        expected = getattr(payload, "data", payload)
        assert topology._export_fabric_handle(buffer) == expected
    else:
        with pytest.raises(
            RuntimeError,
            match=r"cannot export symmetric memory as a CUDA fabric handle \(CUDA_ERROR_NOT_PERMITTED\)",
        ):
            topology._export_fabric_handle(buffer)

    retained.assert_called_once_with(buffer.data_ptr())
    exported.assert_called_once_with(77, topology._FABRIC, 0)
    released.assert_called_once_with(77)


@pytest.mark.parametrize(
    (
        "local_export_ok",
        "remote_domain",
        "remote_error",
        "import_denied",
        "remote_import_error",
        "expected",
    ),
    [
        (True, (b"rack-a", 0), None, False, None, None),
        (True, (b"rack-b", 0), None, False, None, "NVLink domain"),
        (True, (b"rack-a", 1), None, False, None, "NVLink domain"),
        (True, None, "NVLink fabric is not ready", False, None, "Rank 4 on tray-b"),
        (
            False,
            (b"rack-a", 0),
            None,
            False,
            None,
            "Rank 0 on tray-a: cannot export symmetric memory as a CUDA fabric handle",
        ),
        (
            True,
            (b"rack-a", 0),
            "cannot export symmetric memory as a CUDA fabric handle (CUDA_ERROR_NOT_SUPPORTED)",
            False,
            None,
            "Rank 4 on tray-b: cannot export symmetric memory as a CUDA fabric handle",
        ),
        (True, (b"rack-a", 0), None, True, None, "could not import rank 4"),
        (
            True,
            (b"rack-a", 0),
            None,
            False,
            "could not import rank 0's fabric handle: CUDA_ERROR_NOT_PERMITTED",
            "Rank 4 on tray-b: could not import rank 0's fabric handle",
        ),
    ],
)
def test_cross_host_lamport_requires_shared_fabric(
    monkeypatch,
    local_export_ok,
    remote_domain,
    remote_error,
    import_denied,
    remote_import_error,
    expected,
):
    topology = _lamport_topology
    monkeypatch.setattr(peer_buffers, "peer_host_info", lambda: ("tray-a", "host-a"))
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(topology.symm_mem, "get_backend", lambda device: "CUDA")
    monkeypatch.setattr(topology, "_fabric_domain", lambda device: (b"rack-a", 0))
    ok = topology.cuda.CUresult.CUDA_SUCCESS
    export_status = ok if local_export_ok else topology.cuda.CUresult.CUDA_ERROR_NOT_SUPPORTED
    monkeypatch.setattr(topology.cuda, "cuMemRetainAllocationHandle", Mock(return_value=(ok, 55)))
    monkeypatch.setattr(
        topology.cuda,
        "cuMemExportToShareableHandle",
        Mock(return_value=(export_status, SimpleNamespace(data=b"local"))),
    )
    imported = Mock(
        return_value=(topology.cuda.CUresult.CUDA_ERROR_NOT_PERMITTED, 0)
        if import_denied
        else (ok, 123)
    )
    released = Mock(return_value=(ok,))
    monkeypatch.setattr(topology.cuda, "cuMemImportFromShareableHandle", imported)
    monkeypatch.setattr(topology.cuda, "cuMemRelease", released)

    def all_gather(peers, local):
        if local == ("tray-a", "host-a"):
            peers[:] = [local] * 4 + [("tray-b", "host-b")] * 4
        elif isinstance(local, tuple):
            peers[:] = [local] * 4 + [(remote_domain, "CUDA", b"remote", remote_error)] * 4
        else:
            peers[:] = [local] * 4 + [remote_import_error] * 4

    monkeypatch.setattr(dist, "all_gather_object", all_gather)
    buffer = torch.empty(1)
    if expected:
        with pytest.raises(RuntimeError, match=expected):
            topology.check_lamport_topology(buffer, 8)
        expected_releases = [55] + ([123] * 4 if remote_import_error else [])
        assert [call.args[0] for call in released.call_args_list] == expected_releases
    else:
        topology.check_lamport_topology(buffer, 8)
        assert imported.call_count == 4
        assert [call.args[0] for call in released.call_args_list] == [55, 123, 123, 123, 123]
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


def test_lamport_recognizes_one_host_across_containers(monkeypatch):
    def gather(peers, local):
        peers[:] = [(f"container-{rank}", "same-boot") for rank in range(len(peers))]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(_lamport_topology, "_fabric_domain", Mock(side_effect=AssertionError))
    _lamport_topology.check_lamport_topology(torch.empty(1), 8)
    _lamport_topology._fabric_domain.assert_not_called()


def test_peer_host_ids_use_hostnames_if_one_worker_cannot_read_boot_id(monkeypatch):
    monkeypatch.setattr(socket, "gethostname", lambda: "tray-a")
    monkeypatch.setattr(peer_buffers.Path, "read_text", Mock(side_effect=PermissionError))
    here = peer_buffers.peer_host_info()
    assert peer_buffers.peer_host_ids([here, ("tray-a", "boot-a"), ("tray-b", "boot-b")]) == [
        "tray-a",
        "tray-a",
        "tray-b",
    ]


def test_probe_worker_placement_uses_installed_module_and_rank_ordinal(monkeypatch):
    from cuda.bindings import driver as cuda

    probe = peer_buffers.probe_worker_placement
    assert probe.__module__.startswith("tensorrt_llm.")

    payload = pickle.dumps(probe)
    unpickled = pickle.loads(payload)
    assert unpickled is probe

    world_comm = Mock()
    world_comm.Get_rank.return_value = 5
    monkeypatch.setitem(
        sys.modules, "mpi4py", SimpleNamespace(MPI=SimpleNamespace(COMM_WORLD=world_comm))
    )
    monkeypatch.setattr(socket, "gethostname", lambda: "hgx-b300-02")
    monkeypatch.setattr(peer_buffers.Path, "read_text", lambda path: "boot-id\n")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda ordinal: f"NVIDIA B300 #{ordinal}")
    ok = cuda.CUresult.CUDA_SUCCESS
    init = Mock(return_value=(ok,))
    monkeypatch.setattr(cuda, "cuInit", init)
    get_device = Mock(return_value=(ok, 50))
    get_attr = Mock(return_value=(ok, 0))
    monkeypatch.setattr(cuda, "cuDeviceGet", get_device)
    monkeypatch.setattr(cuda, "cuDeviceGetAttribute", get_attr)

    assert unpickled() == (("hgx-b300-02", "boot-id"), "NVIDIA B300 #5", False)
    init.assert_called_once_with(0)
    get_device.assert_called_once_with(5)
    get_attr.assert_called_once_with(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, 50
    )

    # A driver failure must not be reported as a device without fabric support.
    get_attr.return_value = (cuda.CUresult.CUDA_ERROR_INVALID_VALUE, 0)
    with pytest.raises(RuntimeError, match="CUDA Driver API error.*CUDA_ERROR_INVALID_VALUE"):
        unpickled()

    init.return_value = (cuda.CUresult.CUDA_ERROR_NOT_INITIALIZED,)
    with pytest.raises(RuntimeError, match="CUDA_ERROR_NOT_INITIALIZED"):
        peer_buffers.device_supports_fabric(5)

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="no CUDA devices visible"):
        unpickled()


@pytest.mark.parametrize(
    ("target_name", "deployment", "spawn_proxy", "world_size", "placement", "outcome"),
    [
        (
            "_TepTarget",
            "tep8",
            True,
            8,
            [("hgx-a", "NVIDIA B300 SXM6 AC", False)] * 4
            + [("hgx-b", "NVIDIA B300 SXM6 AC", False)] * 4,
            "skip",
        ),
        (
            "_TpTarget",
            "tp8_1m",
            True,
            8,
            [("hgx-a", "NVIDIA B300 SXM6 AC", False)] * 4
            + [("hgx-b", "NVIDIA B300 SXM6 AC", False)] * 4,
            "skip",
        ),
        (
            "_TepTarget",
            "tep8",
            True,
            8,
            [("hgx-a", "NVIDIA B300 SXM6 AC", False)] * 8,
            "run",
        ),
        (
            "_TepTarget",
            "tep8",
            True,
            8,
            [("tray-a", "NVIDIA GB300", True)] * 4 + [("tray-b", "NVIDIA GB300", True)] * 4,
            "run",
        ),
        (
            "_TepTarget",
            "tep8",
            True,
            8,
            [("tray-a", "NVIDIA GB300", False)] * 4 + [("tray-b", "NVIDIA GB300", False)] * 4,
            "run",
        ),
        (
            "_TepTarget",
            "tep8",
            True,
            8,
            [("hgx-a", "NVIDIA B300 SXM6 AC", True)] * 4
            + [("hgx-b", "NVIDIA B300 SXM6 AC", True)] * 4,
            "run",
        ),
        (
            "_TepTarget",
            "tep8",
            True,
            8,
            [("hgx-a", "NVIDIA B300", False)] * 4 + [("tray-b", "NVIDIA GB300", False)] * 4,
            "run",
        ),
        ("_TepTarget", "tep8", True, 8, [("hgx-a", "NVIDIA B300", False)] * 7, "incomplete"),
        ("_TpTarget", "tp4", True, 8, None, "bypass"),
        ("_DepTarget", "dep8", True, 8, None, "bypass"),
        ("_TepTarget", "tep8", False, 8, None, "bypass"),
        ("_TepTarget", "tep8", True, 4, None, "bypass"),
        (
            "_TepTarget",
            "tep8",
            True,
            8,
            RuntimeError("worker CUDA query failed"),
            "error",
        ),
    ],
)
def test_mistral_large4_accuracy_placement_skip_policy(
    monkeypatch, tmp_path, target_name, deployment, spawn_proxy, world_size, placement, outcome
):
    monkeypatch.setenv("LLM_MODELS_ROOT", str(tmp_path))
    from defs.accuracy.modeling_v2.mistral_large4 import _common as ml4_common

    from tensorrt_llm.executor import mpi_session, utils

    submitted = []

    class _FakeSession:
        def submit_sync(self, fn):
            # RemoteMpiCommSessionServer unpickles the task before client sys.path injection.
            unpickled = pickle.loads(pickle.dumps(fn))
            assert unpickled.__module__.startswith("tensorrt_llm.")
            submitted.append(unpickled)
            if isinstance(placement, BaseException):
                return placement
            return [((host, host), gpu, fabric) for host, gpu, fabric in placement]

    create_session = Mock(return_value=_FakeSession())
    monkeypatch.setattr(utils, "get_spawn_proxy_process_env", lambda: spawn_proxy)
    monkeypatch.setattr(mpi_session, "get_mpi_world_size", lambda: world_size)
    monkeypatch.setattr(utils, "create_mpi_comm_session", create_session)

    target = getattr(ml4_common, target_name)
    if outcome == "skip":
        with pytest.raises(pytest.skip.Exception, match="Cross-host HGX B300"):
            target.serving(deployment)
    elif outcome == "incomplete":
        with pytest.raises(RuntimeError, match="Expected 8 worker placements, got 7"):
            target.serving(deployment)
    elif outcome == "error":
        with pytest.raises(RuntimeError, match="worker CUDA query failed"):
            target.serving(deployment)
    else:
        layout, bounds = target.serving(deployment)
        assert layout["tensor_parallel_size"] == (4 if deployment == "tp4" else 8)
        assert bounds["max_seq_len"] == (1048576 if deployment.endswith("_1m") else 32768)

    if outcome == "bypass":
        create_session.assert_not_called()
        assert submitted == []
    else:
        create_session.assert_called_once_with(8)
        assert submitted == [peer_buffers.probe_worker_placement]


def test_cute_dsl_allreduce_add_rmsnorm_rejects_read_self_from_peer_at_mid_rows(monkeypatch):
    """`skip_publish=True, read_self_from_peer=True` must fail at `rows >= MID_ROWS_MIN`
    instead of falling through to `elide_self_rank=True` `fused_skip_publish_mid`."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm import (
        cute_dsl_allreduce_add_rmsnorm as ar_mod,
    )

    called: list[str] = []
    ws = SimpleNamespace(
        max_rows=64,
        twoshot_above=384,
        fused=lambda *a: called.append("fused"),
        fused_mid=lambda *a: called.append("fused_mid"),
        fused_twoshot=lambda *a: called.append("fused_twoshot"),
        fused_skip_publish=lambda *a: called.append("fused_skip_publish"),
        fused_skip_publish_moe=lambda *a: called.append("fused_skip_publish_moe"),
        fused_skip_publish_mid=lambda *a: called.append("fused_skip_publish_mid"),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(ar_mod, "tail", lambda _ws, fused=True: [])

    op = ar_mod.cute_dsl_allreduce_add_rmsnorm
    w = torch.empty(8, dtype=torch.bfloat16)

    for bad_rows in (_lamport.MID_ROWS_MIN, _lamport.MID_ROWS_MIN + 4):
        p = torch.empty((bad_rows, 8), dtype=torch.bfloat16)
        r = torch.empty_like(p)
        o = torch.empty_like(p)
        with pytest.raises(AssertionError, match="read_self_from_peer"):
            op.is_valid(p, r, w, o, ws, skip_publish=True, read_self_from_peer=True)
        with pytest.raises(ValueError, match="read_self_from_peer"):
            op(p, r, w, o, ws, skip_publish=True, read_self_from_peer=True)
    assert called == []

    # Below MID_ROWS_MIN, read_self_from_peer routes to fused_skip_publish_moe.
    low_rows = _lamport.MID_ROWS_MIN - 1
    p_low = torch.empty((low_rows, 8), dtype=torch.bfloat16)
    op.is_valid(p_low, p_low, w, p_low, ws, skip_publish=True, read_self_from_peer=True)
    op(p_low, p_low, w, p_low, ws, skip_publish=True, read_self_from_peer=True)
    assert called == ["fused_skip_publish_moe"]

    # At MID_ROWS_MIN without read_self_from_peer, skip_publish routes to fused_skip_publish_mid.
    called.clear()
    p_mid = torch.empty((_lamport.MID_ROWS_MIN, 8), dtype=torch.bfloat16)
    op.is_valid(p_mid, p_mid, w, p_mid, ws, skip_publish=True, read_self_from_peer=False)
    op(p_mid, p_mid, w, p_mid, ws, skip_publish=True, read_self_from_peer=False)
    assert called == ["fused_skip_publish_mid"]
