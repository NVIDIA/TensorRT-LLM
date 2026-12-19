# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import gc
import inspect
import sys
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch
from test_common.rank_barrier import (
    BoundedGroupComm,
    BoundedMpiParent,
    FullWorldMpiParent,
    run_ranks,
)

from tensorrt_llm._torch.distributed import ops as dist_ops
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def _fake_cuda_driver(
    multicast_supported: int,
    fabric_supported: int,
    *,
    cu_init_result: int = 0,
):
    class _CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_NOT_INITIALIZED = 3

    class _CUdeviceAttribute:
        CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED = 132
        CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED = 135

    def cu_device_get_attribute(attr, cu_dev):
        del cu_dev
        if attr == _CUdeviceAttribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED:
            return (_CUresult.CUDA_SUCCESS, multicast_supported)
        if attr == _CUdeviceAttribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED:
            return (_CUresult.CUDA_SUCCESS, fabric_supported)
        raise AssertionError(f"Unexpected attribute query: {attr}")

    return SimpleNamespace(
        CUresult=_CUresult,
        CUdevice_attribute=_CUdeviceAttribute,
        cuInit=lambda flags: (cu_init_result,),
        cuDeviceGet=lambda idx: (_CUresult.CUDA_SUCCESS, idx),
        cuDeviceGetAttribute=cu_device_get_attribute,
    )


def _install_fake_cuda_driver(monkeypatch, fake_driver) -> None:
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)
    cuda_bindings = sys.modules.get("cuda.bindings")
    if cuda_bindings is not None:
        monkeypatch.setattr(cuda_bindings, "driver", fake_driver, raising=False)
    else:
        monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=fake_driver))


@pytest.fixture(autouse=True)
def _clear_mcast_caches():
    def _clear():
        cached = getattr(dist_ops, "_mcast_device_supported_cached", None)
        if cached is not None:
            cached.cache_clear()

    _clear()
    yield
    _clear()


def _setup_mnnvl_env(monkeypatch, parent) -> None:
    monkeypatch.delenv("TLLM_TEST_MNNVL", raising=False)
    monkeypatch.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
    monkeypatch.setattr(dist_ops.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: parent)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


@pytest.mark.parametrize(
    ("multicast_attr", "fabric_attr", "use_fabric", "expected"),
    [
        (0, 0, False, False),
        (0, 1, False, False),
        (1, 0, False, True),
        (1, 0, True, False),
        (1, 1, True, True),
    ],
)
def test_mcast_device_supported_checks_driver_attributes(
    monkeypatch, multicast_attr, fabric_attr, use_fabric, expected
):
    fake_driver = _fake_cuda_driver(multicast_attr, fabric_attr)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _install_fake_cuda_driver(monkeypatch, fake_driver)
    assert dist_ops.mcast_device_supported(0, use_fabric_handle=use_fabric) is expected


def test_mcast_device_supported_preserves_driver_errors_without_caching(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    failing_driver = _fake_cuda_driver(1, 1, cu_init_result=3)
    _install_fake_cuda_driver(monkeypatch, failing_driver)
    with pytest.raises(RuntimeError, match="cuInit"):
        dist_ops.mcast_device_supported(0, use_fabric_handle=False)

    healthy_driver = _fake_cuda_driver(1, 1, cu_init_result=0)
    _install_fake_cuda_driver(monkeypatch, healthy_driver)
    assert dist_ops.mcast_device_supported(0, use_fabric_handle=False) is True


@pytest.mark.parametrize(
    (
        "world_size",
        "gpus_per_node",
        "explicitly_requested",
        "multicast_attr",
        "fabric_attr",
        "expected",
    ),
    [
        (4, 4, True, 0, 0, False),
        (8, 4, False, 1, 0, False),
        (4, 4, True, 1, 0, True),
        (8, 4, False, 1, 1, True),
    ],
)
def test_is_mnnvl_requires_multicast_device_capability(
    monkeypatch,
    world_size,
    gpus_per_node,
    explicitly_requested,
    multicast_attr,
    fabric_attr,
    expected,
):
    fake_driver = _fake_cuda_driver(multicast_attr, fabric_attr)
    parent = BoundedMpiParent(world_size)
    _setup_mnnvl_env(monkeypatch, parent)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _install_fake_cuda_driver(monkeypatch, fake_driver)

    def _run(rank: int) -> bool:
        mapping = Mapping(
            world_size=world_size,
            rank=rank,
            gpus_per_node=gpus_per_node,
            tp_size=world_size,
        )
        return dist_ops.MNNVLAllReduce.is_mnnvl(
            mapping, torch.bfloat16, explicitly_requested=explicitly_requested
        )

    out = run_ranks([lambda r=r: _run(r) for r in range(world_size)], on_error=parent.abort)
    assert out == [expected] * world_size


def test_is_mnnvl_agrees_on_multicast_and_nvlink_disagreement(monkeypatch):
    parent = BoundedMpiParent(2)
    _setup_mnnvl_env(monkeypatch, parent)
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: device_idx == 0,
        raising=False,
    )

    out = run_ranks(
        [
            lambda r=r: dist_ops.MNNVLAllReduce.is_mnnvl(
                Mapping(world_size=2, rank=r, gpus_per_node=2, tp_size=2),
                torch.bfloat16,
                explicitly_requested=True,
            )
            for r in range(2)
        ],
        on_error=parent.abort,
    )
    assert out == [False, False]

    # One rank failing MnnvlMemory.supports_mnnvl() must still vote instead of stranding its peer.
    parent2 = BoundedMpiParent(2)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: parent2)
    local_rank_state = threading.local()
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: True,
        raising=False,
    )
    monkeypatch.setattr(
        MnnvlMemory,
        "supports_mnnvl",
        staticmethod(lambda: local_rank_state.rank == 0),
    )

    def _run_nvlink_check(rank: int) -> bool:
        local_rank_state.rank = rank
        return dist_ops.MNNVLAllReduce.is_mnnvl(
            Mapping(world_size=2, rank=rank, gpus_per_node=2, tp_size=2),
            torch.bfloat16,
            explicitly_requested=True,
        )

    out = run_ranks([lambda r=r: _run_nvlink_check(r) for r in range(2)], on_error=parent2.abort)
    assert out == [False, False]


def test_is_mnnvl_propagates_driver_error_across_tp_ranks(monkeypatch):
    parent = BoundedMpiParent(2)
    _setup_mnnvl_env(monkeypatch, parent)

    def _probe(device_idx: int, use_fabric_handle: bool = False) -> bool:
        del use_fabric_handle
        if device_idx == 1:
            raise RuntimeError("CUDA Driver API error in cuInit: CUDA_ERROR_NOT_INITIALIZED")
        return True

    monkeypatch.setattr(dist_ops, "mcast_device_supported", _probe, raising=False)

    _, errs = run_ranks(
        [
            lambda r=r: dist_ops.MNNVLAllReduce.is_mnnvl(
                Mapping(world_size=2, rank=r, gpus_per_node=2, tp_size=2),
                torch.bfloat16,
                explicitly_requested=True,
            )
            for r in range(2)
        ],
        on_error=parent.abort,
        allow_errors=True,
    )
    assert isinstance(errs[1], RuntimeError) and "cuInit" in str(errs[1])
    assert isinstance(errs[0], RuntimeError) and "another TP rank" in str(errs[0])


def test_pp_stages_decide_and_allocate_workspace_comm_independently(monkeypatch):
    """Capable TP group (0, 1) must not block on declined TP group (2, 3) during workspace setup."""
    parent = BoundedMpiParent(4)
    _setup_mnnvl_env(monkeypatch, parent)
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: device_idx in (0, 1),
        raising=False,
    )

    def _run_stage(rank: int):
        mapping = Mapping(world_size=4, rank=rank, gpus_per_node=4, tp_size=2, pp_size=2)
        enabled = dist_ops.MNNVLAllReduce.is_mnnvl(
            mapping, torch.bfloat16, explicitly_requested=True
        )
        if not enabled:
            return (False, None)
        ws_comm = dist_ops._get_mnnvl_workspace_comm(mapping)
        return (True, ws_comm.Get_size())

    out = run_ranks([lambda r=r: _run_stage(r) for r in range(4)], on_error=parent.abort)
    assert out == [(True, 2), (True, 2), (False, None), (False, None)]
    assert (0, 1) in parent.created_groups
    assert (2, 3) in parent.created_groups


def test_is_mnnvl_overlapping_vs_sequential_calls_never_strand_ranks(monkeypatch):
    """Overlapping calls on rank 0 paired with sequential calls on rank 1 must issue equal votes."""
    pg = BoundedGroupComm(2)

    class _RankSerializedPg:
        """Serializes rank-local collective calls so rank 0 always pairs with rank 1, not itself."""

        def __init__(self, inner: BoundedGroupComm) -> None:
            self._inner = inner
            self._rank_lock = threading.Lock()

        def size(self) -> int:
            return self._inner.size()

        def _get_backend(self, device):
            backend = self._inner._get_backend(device)
            lock = self._rank_lock

            class _LockedBackend:
                def allreduce(self, tensors):
                    with lock:
                        return backend.allreduce(tensors)

            return _LockedBackend()

    pg0 = _RankSerializedPg(pg)
    pg1 = _RankSerializedPg(pg)
    monkeypatch.delenv("TLLM_TEST_MNNVL", raising=False)
    monkeypatch.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
    monkeypatch.setattr(dist_ops.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: True,
        raising=False,
    )

    m0 = SimpleNamespace(
        tp_size=2,
        tp_rank=0,
        tp_group=[0, 1],
        enable_attention_dp=False,
        tp_group_pg=pg0,
        has_cp=lambda: False,
        is_multi_node=lambda: False,
    )
    m1 = SimpleNamespace(
        tp_size=2,
        tp_rank=1,
        tp_group=[0, 1],
        enable_attention_dp=False,
        tp_group_pg=pg1,
        has_cp=lambda: False,
        is_multi_node=lambda: False,
    )

    entered = threading.Barrier(2, timeout=5.0)
    orig_probe = dist_ops.mcast_device_supported

    def _overlap_probe(device_idx, use_fabric_handle=False):
        if threading.current_thread().name.startswith("r0-"):
            entered.wait()
        return orig_probe(device_idx, use_fabric_handle)

    monkeypatch.setattr(dist_ops, "mcast_device_supported", _overlap_probe)

    def _r0():
        r0_out = [None, None]
        r0_err = [None, None]

        def _call(idx):
            try:
                r0_out[idx] = dist_ops.MNNVLAllReduce.is_mnnvl(
                    m0, torch.bfloat16, explicitly_requested=True
                )
            except BaseException as exc:  # noqa: BLE001
                r0_err[idx] = exc
                pg.abort()
                entered.abort()

        t0 = threading.Thread(target=_call, args=(0,), name="r0-a", daemon=True)
        t1 = threading.Thread(target=_call, args=(1,), name="r0-b", daemon=True)
        t0.start()
        t1.start()
        t0.join(timeout=10.0)
        t1.join(timeout=10.0)
        assert not t0.is_alive() and not t1.is_alive()
        assert r0_err == [None, None]
        return r0_out

    def _r1():
        first = dist_ops.MNNVLAllReduce.is_mnnvl(m1, torch.bfloat16, explicitly_requested=True)
        second = dist_ops.MNNVLAllReduce.is_mnnvl(m1, torch.bfloat16, explicitly_requested=True)
        return [first, second]

    out = run_ranks([_r0, _r1], on_error=lambda: (pg.abort(), entered.abort()))
    assert out == [[True, True], [True, True]]
    assert pg.allreduce_calls == 4


def test_mcast_group_supported_tracks_cuda_device_switches_and_releases_owners(monkeypatch):
    """Switching CUDA devices on the same ProcessGroup re-probes; retired owners are never retained."""
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    rank_device = threading.local()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: rank_device.dev)
    queried: list[int] = []

    def _probe(device_idx: int, use_fabric_handle: bool = False) -> bool:
        del use_fabric_handle
        queried.append(device_idx)
        return device_idx == 0

    monkeypatch.setattr(dist_ops, "mcast_device_supported", _probe, raising=False)

    pg = BoundedGroupComm(2)
    mappings = [
        SimpleNamespace(
            tp_size=2,
            tp_rank=r,
            tp_group=[0, 1],
            enable_attention_dp=False,
            tp_group_pg=pg,
        )
        for r in (0, 1)
    ]

    def _run_with_devices(devs: tuple[int, int]) -> list[bool]:
        def _worker(r: int) -> bool:
            rank_device.dev = devs[r]
            return dist_ops.mcast_group_supported(mappings[r], False)

        return run_ranks([lambda r=r: _worker(r) for r in (0, 1)], on_error=pg.abort)

    assert _run_with_devices((0, 0)) == [True, True]
    queried.clear()
    assert _run_with_devices((0, 1)) == [False, False]
    assert sorted(queried) == [0, 1]

    # Verify dropping retired ProcessGroup owners leaves zero retained references.
    refs = []
    for _ in range(32):
        temp_pg = BoundedGroupComm(2)
        refs.append(weakref.ref(temp_pg))
        temp_maps = [
            SimpleNamespace(
                tp_size=2,
                tp_rank=r,
                tp_group=[0, 1],
                enable_attention_dp=False,
                tp_group_pg=temp_pg,
            )
            for r in (0, 1)
        ]
        assert run_ranks(
            [
                lambda r=r, ms=temp_maps: (
                    setattr(rank_device, "dev", 0),
                    dist_ops.mcast_group_supported(ms[r], False),
                )[1]
                for r in (0, 1)
            ],
            on_error=temp_pg.abort,
        ) == [True, True]
        del temp_pg, temp_maps
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_non_mpi_rejects_mismatched_process_group_participants(monkeypatch):
    """A TP2 mapping with a size-1 ProcessGroup (e.g. repurpose_helix_cp_to_tp) must be rejected."""
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    rank_device = threading.local()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: rank_device.dev)
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: device_idx == 0,
        raising=False,
    )

    # Simulate Mapping.repurpose_helix_cp_to_tp(): tp_size=2, tp_group=[0, 1], but mesh pg has size 1.
    size1_pgs = [BoundedGroupComm(1), BoundedGroupComm(1)]

    def _run_rank(r: int) -> bool:
        rank_device.dev = r
        m = SimpleNamespace(
            tp_size=2,
            tp_rank=r,
            tp_group=[0, 1],
            enable_attention_dp=False,
            tp_group_pg=size1_pgs[r],
        )
        with pytest.raises(RuntimeError, match="does not match mapping TP group"):
            dist_ops._get_mnnvl_workspace_comm(m)
        return dist_ops.mcast_group_supported(m, False)

    out = run_ranks([lambda r=r: _run_rank(r) for r in (0, 1)])
    assert out == [False, False]

    # A ProcessGroup with matching size=2 but mismatched rank() must also be rejected.
    wrong_rank_pg = SimpleNamespace(size=lambda: 2, rank=lambda: 1)
    m_bad_rank = SimpleNamespace(
        tp_size=2, tp_rank=0, tp_group=[0, 1], enable_attention_dp=False, tp_group_pg=wrong_rank_pg
    )
    rank_device.dev = 0
    with pytest.raises(RuntimeError, match="does not match mapping TP group"):
        dist_ops._get_mnnvl_workspace_comm(m_bad_rank)
    assert dist_ops.mcast_group_supported(m_bad_rank, False) is False
    # mcast_group_supported must not expose a caller comm bypass around participant validation.
    assert "comm" not in inspect.signature(dist_ops.mcast_group_supported).parameters


def test_full_world_mpi_reuses_parent_and_rejects_singleton(monkeypatch):
    """Full-world MPI uses the parent communicator directly without Create_group; singleton is rejected."""
    full_parent = FullWorldMpiParent(2)
    _setup_mnnvl_env(monkeypatch, full_parent)
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: True,
        raising=False,
    )

    def _run(r: int) -> list[bool]:
        full_parent.set_rank(r)
        m = Mapping(world_size=2, rank=r, gpus_per_node=2, tp_size=2)
        return [
            dist_ops.MNNVLAllReduce.is_mnnvl(m, torch.bfloat16, explicitly_requested=True)
            for _ in range(3)
        ]

    assert run_ranks([lambda r=r: _run(r) for r in range(2)], on_error=full_parent.abort) == [
        [True] * 3,
        [True] * 3,
    ]
    assert full_parent.create_group_calls == 0
    assert full_parent.allreduce_calls == 6

    singleton = BoundedMpiParent(1)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: singleton)
    mapping = Mapping(world_size=2, rank=0, gpus_per_node=2, tp_size=2)
    assert dist_ops.mcast_group_supported(mapping, False) is False
    assert (
        dist_ops.MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16, explicitly_requested=True)
        is False
    )


def test_peer_buffers_preserves_unicast_mnnvl_when_fabric_works_without_multicast(
    monkeypatch,
):
    fake_driver = _fake_cuda_driver(multicast_supported=0, fabric_supported=1)
    monkeypatch.delenv("TLLM_TEST_MNNVL", raising=False)
    monkeypatch.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
    monkeypatch.setattr(dist_ops.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _install_fake_cuda_driver(monkeypatch, fake_driver)
    monkeypatch.setattr("tensorrt_llm._ipc_utils.can_access_peer", lambda mapping: False)

    mapping = Mapping(world_size=8, rank=0, gpus_per_node=4, tp_size=8)
    assert PeerBuffers._group_transport(mapping) is PeerTransport.MNNVL


def test_capture_check_propagates_errors_and_works_without_cuda_driver(monkeypatch):
    # 0-GPU host: torch.cuda.is_available() == False must never call is_current_stream_capturing().
    parent_cpu = BoundedMpiParent(2)
    _setup_mnnvl_env(monkeypatch, parent_cpu)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: (_ for _ in ()).throw(RuntimeError("no CUDA driver")),
    )
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: True,
        raising=False,
    )
    out_cpu = run_ranks(
        [
            lambda r=r: dist_ops.MNNVLAllReduce.is_mnnvl(
                Mapping(world_size=2, rank=r, gpus_per_node=2, tp_size=2),
                torch.bfloat16,
                explicitly_requested=True,
            )
            for r in range(2)
        ],
        on_error=parent_cpu.abort,
    )
    assert out_cpu == [True, True]

    # GPU host: capture-status failure on 1 of 4 ranks propagates cleanly without stranding peers.
    parent_gpu = BoundedMpiParent(4)
    _setup_mnnvl_env(monkeypatch, parent_gpu)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    rank_state = threading.local()

    def _capture_probe() -> bool:
        if rank_state.rank == 1:
            raise RuntimeError("stream capture query fault")
        return False

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _capture_probe)

    def _run_rank(rank: int) -> bool:
        rank_state.rank = rank
        return dist_ops.MNNVLAllReduce.is_mnnvl(
            Mapping(world_size=4, rank=rank, gpus_per_node=4, tp_size=4),
            torch.bfloat16,
            explicitly_requested=True,
        )

    _, errs = run_ranks(
        [lambda r=r: _run_rank(r) for r in range(4)],
        on_error=parent_gpu.abort,
        allow_errors=True,
    )
    assert isinstance(errs[1], RuntimeError) and "stream capture query fault" in str(errs[1])
    for r in (0, 2, 3):
        assert isinstance(errs[r], RuntimeError) and "another TP rank" in str(errs[r])


def test_adp_vocab_parallel_head_preserves_nvml_fallback_and_propagates_cuda_errors(monkeypatch):
    import pynvml

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm import (
        adp_vocab_parallel_head as adp_head,
    )

    monkeypatch.delenv("TLLM_TEST_MNNVL", raising=False)
    monkeypatch.setattr(dist_ops.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)

    rank_state = threading.local()

    def _color_split_comms(mappings: list[Mapping]) -> tuple[dict[int, BoundedGroupComm], object]:
        """Build BoundedGroupComms matching production MnnvlMemory.comm_split_color_key membership."""
        by_color: dict[int, list[int]] = {}
        for m in mappings:
            color, _ = MnnvlMemory.comm_split_color_key(m)
            by_color.setdefault(color, []).append(m.rank)
        comms = {color: BoundedGroupComm(len(ranks)) for color, ranks in by_color.items()}

        def _get_comm(m: Mapping) -> BoundedGroupComm:
            color, _ = MnnvlMemory.comm_split_color_key(m)
            return comms[color]

        return comms, _get_comm

    # 1. 4-rank TP: one rank raises pynvml.NVMLError -> preserved fallback returns False on all 4.
    tp4_maps = [
        Mapping(world_size=4, rank=r, gpus_per_node=4, tp_size=4, moe_ep_size=4) for r in range(4)
    ]
    comms4, get_comm4 = _color_split_comms(tp4_maps)
    assert len(comms4) == 1
    monkeypatch.setattr(MnnvlMemory, "get_comm", staticmethod(get_comm4))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: True,
        raising=False,
    )

    def _nvml_probe() -> bool:
        if rank_state.rank == 1:
            raise pynvml.NVMLError(pynvml.NVML_ERROR_UNKNOWN)
        return True

    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(_nvml_probe))

    def _run4(rank: int) -> bool:
        rank_state.rank = rank
        return adp_head.exchange_supported(tp4_maps[rank])

    assert (
        run_ranks(
            [lambda r=r: _run4(r) for r in range(4)],
            on_error=lambda: [c.abort() for c in comms4.values()],
        )
        == [False] * 4
    )

    # 2. 4-rank TP: unexpected CUDA context error in get_device_capability propagates on all 4.
    comms4_err, get_comm4_err = _color_split_comms(tp4_maps)
    monkeypatch.setattr(MnnvlMemory, "get_comm", staticmethod(get_comm4_err))
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))

    def _cap_probe():
        if rank_state.rank == 2:
            raise RuntimeError("CUDA driver context error")
        return (10, 3)

    monkeypatch.setattr(torch.cuda, "get_device_capability", _cap_probe)
    _, errs4 = run_ranks(
        [lambda r=r: _run4(r) for r in range(4)],
        on_error=lambda: [c.abort() for c in comms4_err.values()],
        allow_errors=True,
    )
    assert isinstance(errs4[2], RuntimeError) and "CUDA driver context error" in str(errs4[2])
    for r in (0, 1, 3):
        assert isinstance(errs4[r], RuntimeError) and "another rank" in str(errs4[r])

    # 3. 32-rank DEP32 reserve_tray_exchange with real MnnvlMemory.comm_split_color_key membership:
    # group16 inner colors are singletons, yet a CUDA error on 1 rank must propagate to all 32
    # through the parent gather without stranding the other 31 peers.
    dep32_group16 = [
        Mapping(world_size=32, rank=r, gpus_per_node=4, tp_size=16, pp_size=2) for r in range(32)
    ]
    comms32_inner, get_comm32_inner = _color_split_comms(dep32_group16)
    assert len(comms32_inner) == 32  # real production color key yields singleton inner groups
    monkeypatch.setattr(MnnvlMemory, "get_comm", staticmethod(get_comm32_inner))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(adp_head, "mpi_disabled", lambda: False)
    monkeypatch.setattr(adp_head.socket, "gethostname", lambda: f"tray-{rank_state.rank // 4}")

    parent32_comm = BoundedGroupComm(32)

    class _OrderedParent32:
        def Get_size(self) -> int:  # noqa: N802
            return 32

        def allgather(self, obj: object) -> list[object]:
            return parent32_comm.allgather_ordered(rank_state.rank, obj)

    monkeypatch.setattr(adp_head, "mpi_comm", lambda: _OrderedParent32())

    def _cuda_probe(device_idx: int, use_fabric_handle: bool = False) -> bool:
        del use_fabric_handle
        if rank_state.rank == 1:
            raise RuntimeError("CUDA Driver API error in cuInit: fault")
        return True

    monkeypatch.setattr(dist_ops, "mcast_device_supported", _cuda_probe, raising=False)

    def _run32(rank: int):
        rank_state.rank = rank
        return adp_head.reserve_tray_exchange(
            Mapping(
                world_size=32,
                rank=rank,
                gpus_per_node=4,
                tp_size=32,
                moe_ep_size=32,
                enable_attention_dp=True,
            ),
            enabled=True,
        )

    _, errs32 = run_ranks(
        [lambda r=r: _run32(r) for r in range(32)],
        on_error=lambda: (parent32_comm.abort(), [c.abort() for c in comms32_inner.values()]),
        allow_errors=True,
    )
    assert isinstance(errs32[1], RuntimeError) and "cuInit: fault" in str(errs32[1])
    for r in range(32):
        if r != 1:
            assert isinstance(errs32[r], RuntimeError) and "another rank" in str(errs32[r])

    # 4. 32-rank DEP32 placement probe: if one rank's get_device_capability() fails before the
    # initial parent gather, all 32 ranks still converge and raise without stranding peers.
    def _placement_cap():
        if rank_state.rank == 3:
            raise RuntimeError("CUDA placement probe fault")
        return (10, 3)

    monkeypatch.setattr(torch.cuda, "get_device_capability", _placement_cap)
    _, errs32_place = run_ranks(
        [lambda r=r: _run32(r) for r in range(32)],
        on_error=parent32_comm.abort,
        allow_errors=True,
    )
    assert isinstance(errs32_place[3], RuntimeError) and "placement probe fault" in str(
        errs32_place[3]
    )
    for r in range(32):
        if r != 3:
            assert isinstance(errs32_place[r], RuntimeError) and "another rank" in str(
                errs32_place[r]
            )
