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
    fabric_attr_result: int = 0,
):
    class _CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_NOT_INITIALIZED = 3
        CUDA_ERROR_UNKNOWN = 999

    class _CUdeviceAttribute:
        CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED = 132
        CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED = 135

    def cu_device_get_attribute(attr, cu_dev):
        del cu_dev
        if attr == _CUdeviceAttribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED:
            return (_CUresult.CUDA_SUCCESS, multicast_supported)
        if attr == _CUdeviceAttribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED:
            return (fabric_attr_result, fabric_supported)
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

    # Multicast succeeds but fabric attribute query errors -> propagates error without caching.
    fabric_fail_driver = _fake_cuda_driver(1, 1, fabric_attr_result=999)
    _install_fake_cuda_driver(monkeypatch, fabric_fail_driver)
    with pytest.raises(RuntimeError, match="CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED"):
        dist_ops.mcast_device_supported(0, use_fabric_handle=True)

    _install_fake_cuda_driver(monkeypatch, healthy_driver)
    assert dist_ops.mcast_device_supported(0, use_fabric_handle=True) is True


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
        lambda device_idx, use_fabric_handle=False: not use_fabric_handle,
        raising=False,
    )

    def _make_mapping(rank: int, rank_pg, *, multi_node: bool):
        return SimpleNamespace(
            tp_size=2,
            tp_rank=rank,
            tp_group=[0, 1],
            enable_attention_dp=False,
            tp_group_pg=rank_pg,
            has_cp=lambda: False,
            is_multi_node=lambda: multi_node,
        )

    entered = threading.Barrier(2, timeout=5.0)
    orig_probe = dist_ops.mcast_device_supported

    def _overlap_probe(device_idx, use_fabric_handle=False):
        if threading.current_thread().name.startswith("r0-"):
            entered.wait()
        return orig_probe(device_idx, use_fabric_handle)

    monkeypatch.setattr(dist_ops, "mcast_device_supported", _overlap_probe)

    for multi_node, expected in ((False, True), (True, False)):
        entered.reset()
        m0 = _make_mapping(0, pg0, multi_node=multi_node)
        m1 = _make_mapping(1, pg1, multi_node=multi_node)

        def _r0(mapping=m0):
            r0_out = [None, None]
            r0_err = [None, None]

            def _call(idx):
                try:
                    r0_out[idx] = dist_ops.MNNVLAllReduce.is_mnnvl(
                        mapping, torch.bfloat16, explicitly_requested=True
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

        def _r1(mapping=m1):
            first = dist_ops.MNNVLAllReduce.is_mnnvl(
                mapping, torch.bfloat16, explicitly_requested=True
            )
            second = dist_ops.MNNVLAllReduce.is_mnnvl(
                mapping, torch.bfloat16, explicitly_requested=True
            )
            return [first, second]

        out = run_ranks([_r0, _r1], on_error=lambda: (pg.abort(), entered.abort()))
        assert out == [[expected, expected], [expected, expected]]
    assert pg.allreduce_calls == 8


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

    # Validate MPI participant invariants: duplicate tp_group ranks, non-member caller, and
    # mismatched tp_rank must be rejected by both _resolve_tp_collective_comm (zero Create_group)
    # and _get_mnnvl_workspace_comm.
    bad_parent = FullWorldMpiParent(4)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: bad_parent)

    bad_parent.set_rank(0)
    m_dup = SimpleNamespace(
        tp_size=2,
        tp_rank=0,
        tp_group=[0, 0],
        enable_attention_dp=False,
        is_multi_node=lambda: False,
    )
    assert dist_ops._resolve_tp_collective_comm(m_dup) == (None, False)
    with pytest.raises(RuntimeError, match="cannot form TP group"):
        dist_ops._get_mnnvl_workspace_comm(m_dup)

    bad_parent.set_rank(2)
    m_non_member = SimpleNamespace(
        tp_size=2,
        tp_rank=0,
        tp_group=[0, 1],
        enable_attention_dp=False,
        is_multi_node=lambda: False,
    )
    assert dist_ops._resolve_tp_collective_comm(m_non_member) == (None, False)
    with pytest.raises(RuntimeError, match="cannot form TP group"):
        dist_ops._get_mnnvl_workspace_comm(m_non_member)

    full2 = FullWorldMpiParent(2)
    full2.set_rank(0)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: full2)
    m_bad_tp_rank = SimpleNamespace(
        tp_size=2,
        tp_rank=1,
        local_rank=0,
        tp_group=[0, 1],
        enable_attention_dp=False,
        is_multi_node=lambda: False,
    )
    assert dist_ops._borrow_tp_collective_comm(m_bad_tp_rank) is None
    assert dist_ops._resolve_tp_collective_comm(m_bad_tp_rank) == (full2, False)
    assert full2.create_group_calls == 0
    assert bad_parent.create_group_calls == 0

    # Asymmetric mismatched tp_rank on full-world TP2: rank 0 has wrong tp_rank=1 while rank 1 is
    # valid (tp_rank=1). Both ranks agree on False on full2 with zero Create_group calls and no hang.
    m_valid_r1 = Mapping(world_size=2, rank=1, gpus_per_node=2, tp_size=2)
    asym_out = run_ranks(
        [
            lambda: (full2.set_rank(0), dist_ops.mcast_group_supported(m_bad_tp_rank, False))[1],
            lambda: (full2.set_rank(1), dist_ops.mcast_group_supported(m_valid_r1, False))[1],
        ],
        on_error=full2.abort,
    )
    assert asym_out == [False, False]
    assert full2.create_group_calls == 0
    assert full2.allreduce_calls == 2

    # World-4 mapping requesting TP group [2, 3] on a size-2 parent whose caller is rank 0 must
    # return False with zero parent collectives and zero subgroup creations (never falling back to
    # parent.allreduce by parent.Get_size() == tp_size alone).
    size2_parent = FullWorldMpiParent(2)
    size2_parent.set_rank(0)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: size2_parent)
    m_world4_other_stage = SimpleNamespace(
        world_size=4,
        rank=2,
        tp_size=2,
        tp_rank=0,
        local_rank=0,
        tp_group=[2, 3],
        enable_attention_dp=False,
        is_multi_node=lambda: False,
    )
    assert dist_ops.mcast_group_supported(m_world4_other_stage, False) is False
    assert size2_parent.create_group_calls == 0
    assert size2_parent.allreduce_calls == 0

    # Asymmetric mismatched tp_rank on sub-world TP2-in-world4 (PP2): ranks [0, 1] agree on False
    # via their TP-scoped subgroup without hanging or touching pipeline stage [2, 3].
    class _RankedSubWorldMpiParent(BoundedMpiParent):
        def __init__(self, world_size: int) -> None:
            super().__init__(world_size)
            self._rank_tls = threading.local()

        def set_rank(self, rank: int) -> None:
            self._rank_tls.rank = rank

        def Get_rank(self) -> int:  # noqa: N802
            return self._rank_tls.rank

    sub4 = _RankedSubWorldMpiParent(4)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: sub4)
    m_sub_bad_r0 = SimpleNamespace(
        tp_size=2,
        tp_rank=1,
        local_rank=0,
        tp_group=[0, 1],
        enable_attention_dp=False,
        is_multi_node=lambda: False,
    )
    m_sub_valid_r1 = Mapping(world_size=4, rank=1, gpus_per_node=4, tp_size=2, pp_size=2)
    sub_asym_out = run_ranks(
        [
            lambda: (sub4.set_rank(0), dist_ops.mcast_group_supported(m_sub_bad_r0, False))[1],
            lambda: (sub4.set_rank(1), dist_ops.mcast_group_supported(m_sub_valid_r1, False))[1],
        ],
        on_error=sub4.abort,
    )
    assert sub_asym_out == [False, False]
    assert sub4.created_groups == [(0, 1), (0, 1)]
    assert sub4.free_calls == 2

    # Direct _get_mnnvl_workspace_comm caller with shared valid tp_group=[0, 1] and rank 0
    # reporting mismatched tp_rank=1: both ranks coordinate on the TP-scoped comm, free it,
    # and raise RuntimeError without stranding the healthy peer in Create_group.
    ws2 = _RankedSubWorldMpiParent(2)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: ws2)
    _, ws_errs = run_ranks(
        [
            lambda: (ws2.set_rank(0), dist_ops._get_mnnvl_workspace_comm(m_bad_tp_rank))[1],
            lambda: (ws2.set_rank(1), dist_ops._get_mnnvl_workspace_comm(m_valid_r1))[1],
        ],
        on_error=ws2.abort,
        allow_errors=True,
    )
    assert all(isinstance(e, RuntimeError) and "TP rank mismatch" in str(e) for e in ws_errs)
    assert ws2.created_groups == [(0, 1), (0, 1)]
    assert ws2.free_calls == 2

    # If the rank-index validation allreduce itself raises, _get_mnnvl_workspace_comm must free
    # the newly created owned communicator on every participant before propagating the error.
    class _FailingAllreduceParent(_RankedSubWorldMpiParent):
        def Create_group(self, group):  # noqa: N802
            comm = super().Create_group(group)
            comm.allreduce = lambda value: (_ for _ in ()).throw(
                RuntimeError("MPI allreduce transport fault")
            )
            return comm

    ws2_err = _FailingAllreduceParent(2)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: ws2_err)
    m_valid_r0 = Mapping(world_size=2, rank=0, gpus_per_node=2, tp_size=2)
    _, ws_ar_errs = run_ranks(
        [
            lambda: (ws2_err.set_rank(0), dist_ops._get_mnnvl_workspace_comm(m_valid_r0))[1],
            lambda: (ws2_err.set_rank(1), dist_ops._get_mnnvl_workspace_comm(m_valid_r1))[1],
        ],
        on_error=ws2_err.abort,
        allow_errors=True,
    )
    assert all(
        isinstance(e, RuntimeError) and "MPI allreduce transport fault" in str(e)
        for e in ws_ar_errs
    )
    assert ws2_err.free_calls == 2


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


def test_sibling_kimi_helix16_mnnvl_serves_gates_multicast(monkeypatch):
    """Kimi-K3 helix16 mnnvl_serves delegates to MNNVLAllReduce.is_mnnvl and respects multicast."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.dspark import (
        worker as kimi_dspark_worker,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_spec import (
        vocab_parallel as kimi_vp,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1 import (
        modeling as kimi_h16,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.comm import (
        sm107_allreduce as kimi_sm107_ar,
    )
    from tensorrt_llm.functional import AllReduceStrategy

    parent16 = FullWorldMpiParent(16)
    monkeypatch.delenv("TLLM_TEST_MNNVL", raising=False)
    monkeypatch.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
    monkeypatch.setattr(dist_ops.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: parent16)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    tp16_maps = [Mapping(world_size=16, rank=r, gpus_per_node=4, tp_size=16) for r in range(16)]
    monkeypatch.setattr(
        dist_ops, "mcast_device_supported", lambda device_idx, use_fabric_handle=False: False
    )
    assert (
        run_ranks(
            [
                lambda r=r: (
                    parent16.set_rank(r),
                    kimi_h16.mnnvl_serves(tp16_maps[r], torch.bfloat16, AllReduceStrategy.AUTO),
                )[1]
                for r in range(16)
            ],
            on_error=parent16.abort,
        )
        == [False] * 16
    )

    monkeypatch.setattr(
        dist_ops, "mcast_device_supported", lambda device_idx, use_fabric_handle=False: True
    )
    assert (
        run_ranks(
            [
                lambda r=r: (
                    parent16.set_rank(r),
                    kimi_h16.mnnvl_serves(tp16_maps[r], torch.bfloat16, AllReduceStrategy.AUTO),
                )[1]
                for r in range(16)
            ],
            on_error=parent16.abort,
        )
        == [True] * 16
    )

    # All three Kimi-K3 _PairExchange paths (vocab_parallel, helix16, and the routed Helix8
    # DSpark worker's K3VocabParallelHead binding) fall back to NCCL when multicast is
    # unsupported or when an optional capability probe errors on one rank, while propagating
    # eligibility-vote collective transport aborts.
    def _run_on(parent: FullWorldMpiParent, maps: list[Mapping], fn, *, allow_errors: bool = False):
        return run_ranks(
            [
                lambda r=r, p=parent, ms=maps: (p.set_rank(r), fn(ms[r]))[1]
                for r in range(len(maps))
            ],
            on_error=parent.abort,
            allow_errors=allow_errors,
        )

    with monkeypatch.context() as mp_pair:
        mp_pair.setattr(dist_ops.MNNVLAllReduce, "__init__", lambda self, *a, **kw: None)
        helix8_ws_allocs: list[int] = []
        mp_pair.setattr(
            kimi_sm107_ar,
            "get_or_scale_allreduce_mnnvl_workspace",
            lambda m, dtype: (helix8_ws_allocs.append(m.rank), {"comm": None})[1],
        )
        mp_pair.setattr(kimi_sm107_ar, "get_allreduce_workspace", lambda *a, **kw: None)

        def _helix8_head_backend(m: Mapping) -> str:
            lm_head = SimpleNamespace(mapping=m, out_features=16384)
            head = kimi_dspark_worker.K3VocabParallelHead(lm_head, 16384 * m.tp_size)
            if head.exchange.backend == "nccl":
                assert head.exchange._mnnvl is None
            else:
                assert head.exchange._mnnvl is not None
                assert head.exchange._mnnvl.transport == "mnnvl"
            return head.exchange.backend

        for tp, gpn, get_backend in (
            (2, 1, lambda m: kimi_vp._PairExchange(m).backend),
            (2, 1, lambda m: kimi_h16._PairExchange(m).backend),
            (8, 4, _helix8_head_backend),
        ):
            parent_ex = FullWorldMpiParent(tp)
            mp_pair.setattr(dist_ops, "mpi_comm", lambda p=parent_ex: p)
            tp_maps = [
                Mapping(world_size=tp, rank=r, gpus_per_node=gpn, tp_size=tp) for r in range(tp)
            ]

            mp_pair.setattr(
                dist_ops,
                "mcast_device_supported",
                lambda device_idx, use_fabric_handle=False: False,
            )
            assert _run_on(parent_ex, tp_maps, get_backend) == ["nccl"] * tp

            mp_pair.setattr(
                dist_ops,
                "mcast_device_supported",
                lambda device_idx, use_fabric_handle=False, p=parent_ex: (
                    (_ for _ in ()).throw(RuntimeError("rank 0 CUDA query error"))
                    if p.Get_rank() == 0
                    else True
                ),
            )
            assert _run_on(parent_ex, tp_maps, get_backend) == ["nccl"] * tp

            mp_pair.setattr(
                dist_ops, "mcast_device_supported", lambda device_idx, use_fabric_handle=False: True
            )
            helix8_ws_allocs.clear()
            votes_before = parent_ex.allreduce_calls
            assert _run_on(parent_ex, tp_maps, get_backend) == ["mnnvl"] * tp
            if tp == 8:
                assert len(helix8_ws_allocs) == 8
                # Helix8 _PairExchange runs exactly one eligibility vote (not two), and a
                # constructor workspace-allocation error still falls back cleanly to NCCL.
                assert parent_ex.allreduce_calls == votes_before + tp
                with monkeypatch.context() as mp_alloc_fail:
                    mp_alloc_fail.setattr(
                        kimi_sm107_ar,
                        "get_or_scale_allreduce_mnnvl_workspace",
                        lambda m, dtype: (_ for _ in ()).throw(
                            RuntimeError("simulated MNNVL workspace alloc failure")
                        ),
                    )
                    assert _run_on(parent_ex, tp_maps, get_backend) == ["nccl"] * tp

            orig_allreduce = parent_ex.allreduce

            def _abort_r0(value: int, p=parent_ex, orig=orig_allreduce) -> int:
                if p.Get_rank() == 0:
                    p.abort()
                    raise RuntimeError("MPI transport failed")
                return orig(value)

            mp_pair.setattr(parent_ex, "allreduce", _abort_r0)
            _, transport_errs = _run_on(parent_ex, tp_maps, get_backend, allow_errors=True)
            assert isinstance(transport_errs[0], RuntimeError) and "MPI transport failed" in str(
                transport_errs[0]
            )
            assert all(isinstance(err, Exception) for err in transport_errs), transport_errs

    # Both Kimi-K3 model-side TpAllReduce constructors (Helix16 and shared sm107_allreduce)
    # fall back to non-MNNVL ("op") under AUTO on a rank-0 capability-probe error while
    # propagating explicit MNNVL probe errors and eligibility-vote transport aborts.
    for mod, tp, gpn in ((kimi_h16, 16, 4), (kimi_sm107_ar, 8, 4)):
        with monkeypatch.context() as mp_ar:
            parent_ar = FullWorldMpiParent(tp)
            mp_ar.setattr(dist_ops, "mpi_comm", lambda p=parent_ar: p)
            mp_ar.setattr(
                mod, "get_or_scale_allreduce_mnnvl_workspace", lambda *a, **kw: {"comm": parent_ar}
            )
            mp_ar.setattr(mod, "get_allreduce_workspace", lambda *a, **kw: None)
            ar_maps = [
                Mapping(world_size=tp, rank=r, gpus_per_node=gpn, tp_size=tp) for r in range(tp)
            ]

            mp_ar.setattr(
                dist_ops,
                "mcast_device_supported",
                lambda device_idx, use_fabric_handle=False, p=parent_ar: (
                    (_ for _ in ()).throw(RuntimeError("rank 0 CUDA query error"))
                    if p.Get_rank() == 0
                    else True
                ),
            )
            assert (
                _run_on(
                    parent_ar,
                    ar_maps,
                    lambda m, mod=mod: mod.TpAllReduce(
                        m, torch.bfloat16, AllReduceStrategy.AUTO
                    ).transport,
                )
                == ["op"] * tp
            )

            _, explicit_errs = _run_on(
                parent_ar,
                ar_maps,
                lambda m, mod=mod: mod.TpAllReduce(
                    m, torch.bfloat16, AllReduceStrategy.MNNVL
                ).transport,
                allow_errors=True,
            )
            assert isinstance(explicit_errs[0], RuntimeError) and "rank 0 CUDA query error" in str(
                explicit_errs[0]
            )
            assert all(
                isinstance(err, RuntimeError) and "another TP rank" in str(err)
                for err in explicit_errs[1:]
            ), explicit_errs

            mp_ar.setattr(
                dist_ops, "mcast_device_supported", lambda device_idx, use_fabric_handle=False: True
            )
            assert (
                _run_on(
                    parent_ar,
                    ar_maps,
                    lambda m, mod=mod: mod.TpAllReduce(
                        m, torch.bfloat16, AllReduceStrategy.AUTO
                    ).transport,
                )
                == ["mnnvl"] * tp
            )

            orig_ar = parent_ar.allreduce

            def _ar_abort_r0(value: int, p=parent_ar, orig=orig_ar) -> int:
                if p.Get_rank() == 0:
                    p.abort()
                    raise RuntimeError("MPI transport failed")
                return orig(value)

            mp_ar.setattr(parent_ar, "allreduce", _ar_abort_r0)
            _, ar_transport_errs = _run_on(
                parent_ar,
                ar_maps,
                lambda m, mod=mod: mod.TpAllReduce(
                    m, torch.bfloat16, AllReduceStrategy.AUTO
                ).transport,
                allow_errors=True,
            )
            assert isinstance(ar_transport_errs[0], RuntimeError) and "MPI transport failed" in str(
                ar_transport_errs[0]
            )
            assert all(isinstance(err, Exception) for err in ar_transport_errs), ar_transport_errs


def test_glm52_sm107_low_latency_gates_multicast_workspaces(monkeypatch):
    """GLM-5.2 sm107 low-latency preserves TP4 IPC decode while gating multicast workspaces."""
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__low_latency import (
        modeling as glm_ll,
    )

    monkeypatch.delenv("TLLM_TEST_MNNVL", raising=False)
    monkeypatch.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
    monkeypatch.setattr(dist_ops.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: SimpleNamespace())
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace())
    monkeypatch.setattr(glm_ll.DecodeTarget, "_check_attention", lambda self, layer: None)
    monkeypatch.setattr(glm_ll.DecodeTarget, "_check_shared_expert", lambda self, layer: None)

    fold_calls: list[int] = []
    logits_ws_calls: list[int] = []
    monkeypatch.setattr(
        glm_ll.DecodeTarget,
        "_fold_attention_weights",
        lambda self, layer: fold_calls.append(self.mapping.rank),
    )
    monkeypatch.setattr(
        glm_ll,
        "LamportExchangeWorkspace",
        lambda m, nbytes: (
            logits_ws_calls.append(m.rank),
            SimpleNamespace(comm_buffer=None, buffer_flags=None),
        )[1],
    )
    ipc_sentinel = SimpleNamespace(supported=lambda rows, finalize=False: True)
    monkeypatch.setattr(
        glm_ll.IpcCollectives, "bind", classmethod(lambda cls, *a, **kw: (ipc_sentinel, ""))
    )
    monkeypatch.setattr(glm_ll, "FullContextIndexer", lambda *a, **kw: SimpleNamespace())

    parent4 = FullWorldMpiParent(4)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: parent4)

    def _build_decode(rank: int, tp_size: int = 4, parent=parent4):
        parent.set_rank(rank)
        m = Mapping(world_size=tp_size, rank=rank, gpus_per_node=tp_size, tp_size=tp_size)
        mlp = glm_ll.GatedMLP.__new__(glm_ll.GatedMLP)
        mlp.gate_up_proj = SimpleNamespace(
            weight=SimpleNamespace(shape=(3072, glm_ll.DRAFT_HIDDEN_SIZE))
        )
        mlp.down_proj = SimpleNamespace(
            weight=SimpleNamespace(shape=(glm_ll.DRAFT_HIDDEN_SIZE, 1536))
        )
        layer = SimpleNamespace(
            layer_idx=0,
            mlp=mlp,
            mlp_tp_size=tp_size,
            disable_attn_allreduce=False,
            fusion_config=SimpleNamespace(PRE_MLP_FUSION=False, POST_MLP_FUSION=True),
            post_attention_layernorm=SimpleNamespace(nvfp4_scale=None),
            next_layer_layernorm=SimpleNamespace(),
            allreduce=SimpleNamespace(workspace=None),
            moe_allreduce=None,
        )
        core = SimpleNamespace(
            model_config=SimpleNamespace(
                mapping=m,
                pretrained_config=SimpleNamespace(
                    hidden_size=glm_ll.DRAFT_HIDDEN_SIZE,
                    index_topk=2048,
                    n_routed_experts=256,
                    first_k_dense_replace=0,
                    num_hidden_layers=1,
                    moe_layer_freq=1,
                ),
            ),
            layers=[layer],
            num_hidden_layers=1,
            _decode_context_capacity=1,
            embed_tokens=SimpleNamespace(weight=torch.zeros((1, 1))),
        )
        return glm_ll.DecodeTarget(core)

    # TP4 without multicast: folds weights and binds IPC decode, skips LamportExchangeWorkspace
    # and logits() returns None cleanly.
    monkeypatch.setattr(
        dist_ops, "mcast_device_supported", lambda device_idx, use_fabric_handle=False: False
    )
    tp4_decodes = run_ranks(
        [lambda r=r: _build_decode(r, 4, parent4) for r in range(4)],
        on_error=parent4.abort,
    )
    assert all(
        not d._logits_mc_supported and d._ipc is ipc_sentinel and d._logits_workspace is None
        for d in tp4_decodes
    )
    assert len(fold_calls) == 4
    assert logits_ws_calls == []
    lm_head = SimpleNamespace(
        weight=torch.zeros((8, 16), dtype=torch.bfloat16), num_embeddings=8 * 4
    )
    assert tp4_decodes[0].logits(lm_head, torch.zeros((1, 16), dtype=torch.bfloat16)) is None

    # Single-node TP4 with TRTLLM_FORCE_MNNVL_AR=1, multicast supported, and fabric unsupported
    # (or raising on fabric query): LamportExchangeWorkspace uses use_fabric_handle=is_multi_node()
    # (False), so DecodeTarget.__init__ must NOT query fabric and must construct _logits_workspace.
    monkeypatch.setenv("TRTLLM_FORCE_MNNVL_AR", "1")
    seen_fabric_flags: list[bool] = []

    def _probe_no_fabric(device_idx: int, use_fabric_handle: bool = False) -> bool:
        seen_fabric_flags.append(use_fabric_handle)
        if use_fabric_handle:
            raise RuntimeError("unexpected fabric query for single-node LamportExchangeWorkspace")
        return True

    monkeypatch.setattr(dist_ops, "mcast_device_supported", _probe_no_fabric)
    tp4_force_on = run_ranks(
        [lambda r=r: _build_decode(r, 4, parent4) for r in range(4)],
        on_error=parent4.abort,
    )
    assert all(
        d._logits_mc_supported and d._ipc is ipc_sentinel and d._logits_workspace is not None
        for d in tp4_force_on
    )
    assert seen_fabric_flags == [False] * 4
    assert len(logits_ws_calls) == 4

    # TP4 capable control (flag off): constructs _logits_workspace on all 4 ranks alongside IPC decode.
    monkeypatch.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
    logits_ws_calls.clear()
    monkeypatch.setattr(
        dist_ops, "mcast_device_supported", lambda device_idx, use_fabric_handle=False: True
    )
    tp4_capable = run_ranks(
        [lambda r=r: _build_decode(r, 4, parent4) for r in range(4)],
        on_error=parent4.abort,
    )
    assert all(
        d._logits_mc_supported and d._ipc is ipc_sentinel and d._logits_workspace is not None
        for d in tp4_capable
    )
    assert len(logits_ws_calls) == 4


def test_mistral_hist_topk_supported_agrees_when_rank0_lacks_optional_op(monkeypatch):
    """Mistral hist_topk_supported agrees across all TP ranks when rank 0 lacks optional native ops."""
    import importlib

    hist_mod = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.mistral_large4."
        "mistral_large_4_nvfp4__sm_107__tp.ops.dsa._hist_topk"
    )
    rank_tls = threading.local()
    parent = FullWorldMpiParent(8)
    _setup_mnnvl_env(monkeypatch, parent)

    def _run_all(gpus_per_node: int = 4) -> list[bool]:
        def _worker(rank: int) -> bool:
            rank_tls.rank = rank
            parent.set_rank(rank)
            return hist_mod.hist_topk_supported(
                Mapping(world_size=8, rank=rank, gpus_per_node=gpus_per_node, tp_size=8)
            )

        return run_ranks([lambda r=r: _worker(r) for r in range(8)], on_error=parent.abort)

    # Rank 0 missing ml4_dsa_hist_shard_meta must still participate in the vote (both NVLink off/on).
    for nvlink_ok in (False, True):
        monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda ok=nvlink_ok: ok))
        monkeypatch.setattr(dist_ops, "mcast_device_supported", lambda *a, **k: True)
        monkeypatch.setattr(
            hist_mod,
            "load_dsa_native_ops",
            lambda: SimpleNamespace(ml4_dsa_hist_topk=object())
            if rank_tls.rank == 0
            else SimpleNamespace(ml4_dsa_hist_topk=object(), ml4_dsa_hist_shard_meta=object()),
        )
        calls_before = parent.allreduce_calls
        assert _run_all() == [False] * 8
        assert parent.allreduce_calls == calls_before + 8

    # Rank 0 raising NoTarget from load_dsa_native_ops must also converge cleanly on False.
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    monkeypatch.setattr(
        hist_mod,
        "load_dsa_native_ops",
        lambda: (_ for _ in ()).throw(hist_mod.NoTarget("missing native op on rank 0"))
        if rank_tls.rank == 0
        else SimpleNamespace(ml4_dsa_hist_topk=object(), ml4_dsa_hist_shard_meta=object()),
    )
    calls_before = parent.allreduce_calls
    assert _run_all() == [False] * 8
    assert parent.allreduce_calls == calls_before + 8

    # Capable control: all 8 ranks have both ops and multi-node multicast -> True.
    monkeypatch.setattr(
        hist_mod,
        "load_dsa_native_ops",
        lambda: SimpleNamespace(ml4_dsa_hist_topk=object(), ml4_dsa_hist_shard_meta=object()),
    )
    assert _run_all() == [True] * 8

    # Single-node TP8 skips load_dsa_native_ops when local transport already rules ISS out (so a
    # broken optional DSO on rank 0 never aborts single-node startup), while split visibility still
    # participates in the single vote and converges on False without stranding peers.
    monkeypatch.delenv("TLLM_TEST_MNNVL", raising=False)
    native_lookups: list[int] = []

    def _broken_on_rank0():
        native_lookups.append(rank_tls.rank)
        if rank_tls.rank == 0:
            raise RuntimeError("optional histogram shared library failed to load")
        return SimpleNamespace(ml4_dsa_hist_topk=object(), ml4_dsa_hist_shard_meta=object())

    monkeypatch.setattr(hist_mod, "load_dsa_native_ops", _broken_on_rank0)
    calls_before = parent.allreduce_calls
    assert _run_all(gpus_per_node=8) == [False] * 8
    assert parent.allreduce_calls == calls_before + 8
    assert native_lookups == []
    monkeypatch.setattr(
        hist_mod,
        "load_dsa_native_ops",
        lambda: SimpleNamespace(ml4_dsa_hist_topk=object(), ml4_dsa_hist_shard_meta=object()),
    )
    split_out = run_ranks(
        [
            lambda r=r: (
                parent.set_rank(r),
                hist_mod.hist_topk_supported(
                    Mapping(world_size=8, rank=r, gpus_per_node=8 if r == 0 else 4, tp_size=8)
                ),
            )[1]
            for r in range(8)
        ],
        on_error=parent.abort,
    )
    assert split_out == [False] * 8
    assert parent.allreduce_calls == calls_before + 16

    # Mistral post_load_weights (through normal __init__) completes the ISS eligibility vote and
    # any collective histogram workspace allocation before rank-local compilation starts, so a
    # failure in build_kernels / build_lamport_workspace cannot strand peers in the histogram
    # vote or allocation, never leaks into module-level _WORKSPACES, defers rank 0's atexit
    # summary until rank 0's local initialization succeeds, borrows the full-world TP
    # communicator (or creates/releases an owned sub-world subgroup while MPI is unfinalized,
    # even if TLLM_DISABLE_MPI=1 is later set for Ray) without repeating the capture query,
    # allocates fresh workspaces on retry with clean teardown, and propagates a rank-0
    # NativeLoadError without entering allocation.
    import gc
    import weakref

    from tensorrt_llm._torch.modeling_v2._native import NativeLoadError
    from tensorrt_llm.mapping import MpiTopology

    mistral_mod = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.mistral_large4."
        "mistral_large_4_nvfp4__sm_107__tp.modeling"
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        mistral_mod._weights,
        "MODEL_WEIGHTS",
        SimpleNamespace(dims=lambda core: {}, declare=lambda dims: {}),
    )
    atexit_callbacks: list[object] = []
    monkeypatch.setattr(
        mistral_mod,
        "atexit",
        SimpleNamespace(register=lambda fn: atexit_callbacks.append(fn)),
    )
    mistral_cfg = SimpleNamespace(
        torch_dtype=torch.bfloat16,
        num_hidden_layers=1,
        hidden_size=6144,
        rms_norm_eps=1e-6,
        num_attention_heads=64,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        kv_lora_rank=512,
        nope_layer_flags=[False],
        indexer_nope_layer_flags=[False],
        kv_source_layers=[0],
        index_sharing=["full"],
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        indexer_norm_eps=1e-6,
        first_k_dense_replace=0,
        n_routed_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=2048,
        max_position_embeddings=524288,
    )

    def _fake_build_lamport(hidden, eps, max_num_tokens, tp_rank, tp_size, add_second_input=True):
        del hidden, eps, max_num_tokens, tp_size, add_second_input
        if tp_rank == 0:
            raise RuntimeError("late Lamport kernel compile failed")
        return SimpleNamespace()

    monkeypatch.setattr(mistral_mod, "build_lamport_workspace", _fake_build_lamport)
    monkeypatch.setattr(mistral_mod, "DecodeTarget", lambda core: object())
    monkeypatch.setattr(mistral_mod, "LowMDecodeTarget", lambda core, dec: object())

    def _make_mistral_core(rank: int, *, mpi_rank_offset: int = 0):
        mapping = (
            MpiTopology(
                world_size=8,
                rank=rank + mpi_rank_offset,
                gpus_per_node=4,
                tp_size=8,
                mpi_rank_offset=mpi_rank_offset,
            )
            if mpi_rank_offset
            else Mapping(world_size=8, rank=rank, gpus_per_node=4, tp_size=8)
        )
        return mistral_mod.MistralLarge4TpModelingV2(
            SimpleNamespace(
                mapping=mapping,
                pretrained_config=mistral_cfg,
                max_num_tokens=128,
                max_seq_len=524288,
                spec_config=None,
                quant_config=None,
                quant_config_dict=None,
                extra_attrs={},
            )
        )

    class _FakeHistMcastHandle:
        def get_uc_buffer(self, tp_rank, shape, dtype, offset):
            del tp_rank, offset
            return torch.empty(shape, dtype=dtype)

    orig_torch_zeros = torch.zeros

    def _cpu_safe_zeros(*args, **kwargs):
        dev = kwargs.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return orig_torch_zeros(*args, **kwargs)

    alloc_records: list[tuple[object, int]] = []

    def _fake_make_mcast_buf(comm, size_bytes, mapping, use_fabric_handle=False):
        del size_bytes, use_fabric_handle
        alloc_records.append((comm, mapping.tp_rank))
        return _FakeHistMcastHandle()

    monkeypatch.setattr(dist_ops, "_make_mnnvl_mcast_buffer", _fake_make_mcast_buf)
    monkeypatch.setattr(torch, "zeros", _cpu_safe_zeros)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    hist_mod._WORKSPACES.clear()
    attempt1_ws_refs: list[weakref.ref] = []
    for enabled in (False, True):
        reached_prefill: list[int] = []
        alloc_records.clear()
        atexit_callbacks.clear()

        monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
        monkeypatch.setattr(dist_ops, "mcast_device_supported", lambda *a, e=enabled, **k: e)
        monkeypatch.setattr(
            mistral_mod,
            "PrefillTarget",
            lambda core, arr=reached_prefill: (arr.append(core.tp_rank), object())[1],
        )

        def _run_post_load(rank: int):
            rank_tls.rank = rank
            parent.set_rank(rank)
            core = _make_mistral_core(rank)
            core.build_kernels = lambda dev: None
            core.post_load_weights()
            return core._hist_workspace

        vals, errs = run_ranks(
            [lambda r=r: _run_post_load(r) for r in range(8)],
            on_error=parent.abort,
            allow_errors=True,
        )
        assert isinstance(errs[0], RuntimeError) and "late Lamport kernel compile failed" in str(
            errs[0]
        )
        assert errs[1:] == [None] * 7
        assert [(ws is not None) for ws in vals[1:]] == [enabled] * 7
        if enabled:
            assert all(ws.comm is parent for ws in vals[1:])
            attempt1_ws_refs = [weakref.ref(ws) for ws in vals[1:]]
        assert sorted(reached_prefill) == list(range(1, 8))
        assert sorted(r for _, r in alloc_records) == (list(range(8)) if enabled else [])
        assert all(c is parent for c, _ in alloc_records)
        assert parent.create_group_calls == 0
        assert parent.free_calls == 0
        assert hist_mod._WORKSPACES == {}
        assert atexit_callbacks == []
        del vals, errs
        gc.collect()
        if enabled:
            assert all(ref() is None for ref in attempt1_ws_refs)

    # Rank-0 failure in build_kernels also leaves _WORKSPACES empty and registers no exit summary.
    with monkeypatch.context() as mp_kern:
        atexit_callbacks.clear()
        alloc_records.clear()
        mp_kern.setattr(mistral_mod, "build_lamport_workspace", lambda *a, **k: SimpleNamespace())
        mp_kern.setattr(mistral_mod, "PrefillTarget", lambda core: object())

        def _run_kern_fail(rank: int):
            rank_tls.rank = rank
            parent.set_rank(rank)
            core = _make_mistral_core(rank)
            core.build_kernels = (
                (lambda dev: (_ for _ in ()).throw(RuntimeError("rank 0 kernel compile failed")))
                if rank == 0
                else (lambda dev: None)
            )
            core.post_load_weights()
            return core._hist_workspace

        _, kern_errs = run_ranks(
            [lambda r=r: _run_kern_fail(r) for r in range(8)],
            on_error=parent.abort,
            allow_errors=True,
        )
        assert isinstance(kern_errs[0], RuntimeError) and "rank 0 kernel compile failed" in str(
            kern_errs[0]
        )
        assert kern_errs[1:] == [None] * 7
        assert sorted(r for _, r in alloc_records) == list(range(8))
        assert all(c is parent for c, _ in alloc_records)
        assert parent.create_group_calls == 0
        assert hist_mod._WORKSPACES == {}
        assert atexit_callbacks == []

    # Same-process retry with an equivalent Mapping and a new communicator exercises the real
    # factory without repeating is_current_stream_capturing(), allocates 8 fresh workspaces over
    # retry_parent with zero Create_group calls, registers the summary once, and releases cleanly.
    with monkeypatch.context() as mp_retry:
        atexit_callbacks.clear()
        alloc_records.clear()
        retry_parent = FullWorldMpiParent(8)
        r0_capture_calls = 0

        def _single_capture_check():
            nonlocal r0_capture_calls
            if retry_parent.Get_rank() == 0:
                r0_capture_calls += 1
                if r0_capture_calls > 1:
                    raise RuntimeError("redundant rank-0 capture query would strand peers")
            return False

        mp_retry.setattr(dist_ops, "mpi_comm", lambda: retry_parent)
        mp_retry.setattr(torch.cuda, "is_available", lambda: True)
        mp_retry.setattr(torch.cuda, "is_current_stream_capturing", _single_capture_check)
        mp_retry.setattr(mistral_mod, "build_lamport_workspace", lambda *a, **k: SimpleNamespace())
        mp_retry.setattr(mistral_mod, "PrefillTarget", lambda core: object())

        def _run_retry(rank: int):
            rank_tls.rank = rank
            retry_parent.set_rank(rank)
            core = _make_mistral_core(rank)
            core.build_kernels = lambda dev: None
            core.post_load_weights()
            return core

        retry_cores = run_ranks(
            [lambda r=r: _run_retry(r) for r in range(8)],
            on_error=retry_parent.abort,
        )
        retry_ws = [c._hist_workspace for c in retry_cores]
        assert r0_capture_calls == 1
        assert sorted(r for _, r in alloc_records) == list(range(8))
        assert all(c is retry_parent for c, _ in alloc_records)
        assert retry_parent.create_group_calls == 0
        assert retry_parent.free_calls == 0
        assert all(ws is not None and ws.comm is retry_parent for ws in retry_ws)
        assert hist_mod._WORKSPACES == {}
        assert len(atexit_callbacks) == 1
        ws_refs = [weakref.ref(ws) for ws in retry_ws]
        del retry_ws, retry_cores
        gc.collect()
        assert all(ref() is None for ref in ws_refs)
        assert retry_parent.free_calls == 0

    # Rank-0 NativeLoadError from load_dsa_native_ops() on an otherwise eligible multi-node TP8
    # deployment preserves NativeLoadError on rank 0, raises failed-vote RuntimeError on ranks 1-7,
    # and never enters histogram workspace allocation.
    with monkeypatch.context() as mp_native_err:
        atexit_callbacks.clear()
        alloc_records.clear()
        mp_native_err.setattr(
            hist_mod,
            "load_dsa_native_ops",
            lambda: (
                (_ for _ in ()).throw(
                    NativeLoadError("missing ml4_dsa_hist_topk schema in fake_ops.py")
                )
                if rank_tls.rank == 0
                else SimpleNamespace(ml4_dsa_hist_topk=object(), ml4_dsa_hist_shard_meta=object())
            ),
        )
        mp_native_err.setattr(
            mistral_mod, "build_lamport_workspace", lambda *a, **k: SimpleNamespace()
        )
        mp_native_err.setattr(mistral_mod, "PrefillTarget", lambda core: object())

        def _run_native_err(rank: int):
            rank_tls.rank = rank
            parent.set_rank(rank)
            core = _make_mistral_core(rank)
            core.build_kernels = lambda dev: None
            core.post_load_weights()
            return core._hist_workspace

        _, native_errs = run_ranks(
            [lambda r=r: _run_native_err(r) for r in range(8)],
            on_error=parent.abort,
            allow_errors=True,
        )
        assert isinstance(native_errs[0], NativeLoadError) and "fake_ops.py" in str(native_errs[0])
        assert all(
            isinstance(e, RuntimeError)
            and not isinstance(e, threading.BrokenBarrierError)
            and "hist_topk_supported" in str(e)
            for e in native_errs[1:]
        ), native_errs
        assert alloc_records == []
        assert parent.create_group_calls == 0
        assert hist_mod._WORKSPACES == {}
        assert atexit_callbacks == []

    # Sub-world TP8 (ranks 4..11 of a 12-rank MPI parent): allocates over exact subgroup ranks,
    # releases owned subgroup communicators on allocation failure, post-allocation init failure,
    # and live-MPI teardown (including after TLLM_DISABLE_MPI=1 selects Ray), allocates fresh
    # workspaces on retry, and skips Free() once MPI is finalized.
    with monkeypatch.context() as mp_sub:
        atexit_callbacks.clear()
        alloc_records.clear()
        sub_parent = BoundedMpiParent(12)
        mp_sub.setattr(sub_parent, "Get_rank", lambda: rank_tls.global_rank, raising=False)
        mp_sub.setattr(dist_ops, "mpi_comm", lambda: sub_parent)
        mp_sub.setattr(mistral_mod, "PrefillTarget", lambda core: object())

        def _run_sub(local_rank: int):
            rank_tls.rank = local_rank
            rank_tls.global_rank = 4 + local_rank
            core = _make_mistral_core(local_rank, mpi_rank_offset=4)
            core.build_kernels = lambda dev: None
            core.post_load_weights()
            return core

        # Attempt 0: workspace device-allocation failure on rank 0 releases all owned subgroups
        # before any finalizer is registered.
        with monkeypatch.context() as mp_alloc_fail:
            mp_alloc_fail.setattr(
                dist_ops,
                "_make_mnnvl_mcast_buffer",
                lambda comm, size_bytes, mapping, use_fabric_handle=False: (
                    (_ for _ in ()).throw(RuntimeError("simulated McastGPUBuffer alloc failure"))
                    if mapping.tp_rank == 0
                    else _FakeHistMcastHandle()
                ),
            )
            _, alloc_errs = run_ranks(
                [lambda r=r: _run_sub(r) for r in range(8)],
                on_error=sub_parent.abort,
                allow_errors=True,
            )
            assert all(
                isinstance(e, RuntimeError) and "workspace construction failed" in str(e)
                for e in alloc_errs
            ), alloc_errs
            assert hist_mod._WORKSPACES == {}
            assert atexit_callbacks == []
            assert set(sub_parent.created_groups) == {tuple(range(4, 12))}
            assert sub_parent.free_calls == len(sub_parent.created_groups)

        # Attempt 1: rank 0 fails in build_lamport_workspace after subgroup allocation.
        sub_vals1, sub_errs1 = run_ranks(
            [lambda r=r: _run_sub(r) for r in range(8)],
            on_error=sub_parent.abort,
            allow_errors=True,
        )
        assert isinstance(sub_errs1[0], RuntimeError) and "late Lamport" in str(sub_errs1[0])
        assert sub_errs1[1:] == [None] * 7
        assert hist_mod._WORKSPACES == {}
        assert atexit_callbacks == []
        sub_ws1_comm = sub_vals1[1]._hist_workspace.comm
        sub_ws1_refs = [weakref.ref(c._hist_workspace) for c in sub_vals1[1:]]
        del sub_vals1, sub_errs1
        gc.collect()
        assert all(ref() is None for ref in sub_ws1_refs)
        assert set(sub_parent.created_groups) == {tuple(range(4, 12))}
        assert sub_parent.free_calls == len(sub_parent.created_groups)

        # Attempt 2 (retry): all 8 ranks succeed with fresh workspaces; switching to Ray
        # (TLLM_DISABLE_MPI=1) while MPI is still live still releases all owned subgroups.
        alloc_records.clear()
        mp_sub.setattr(mistral_mod, "build_lamport_workspace", lambda *a, **k: SimpleNamespace())
        sub_cores2 = run_ranks(
            [lambda r=r: _run_sub(r) for r in range(8)],
            on_error=sub_parent.abort,
        )
        sub_ws2 = [c._hist_workspace for c in sub_cores2]
        assert sorted(r for _, r in alloc_records) == list(range(8))
        assert all(ws is not None and ws.comm is not sub_ws1_comm for ws in sub_ws2)
        assert len({ws.comm for ws in sub_ws2}) == 1
        assert hist_mod._WORKSPACES == {}
        assert len(atexit_callbacks) == 1
        sub_ws2_refs = [weakref.ref(ws) for ws in sub_ws2]
        with monkeypatch.context() as mp_ray:
            mp_ray.setenv("TLLM_DISABLE_MPI", "1")
            del sub_ws2, sub_cores2
            gc.collect()
        assert all(ref() is None for ref in sub_ws2_refs)
        assert set(sub_parent.created_groups) == {tuple(range(4, 12))}
        assert sub_parent.free_calls == len(sub_parent.created_groups)

        # Attempt 3: teardown after MPI_Finalize skips Free() instead of aborting.
        sub_cores3 = run_ranks(
            [lambda r=r: _run_sub(r) for r in range(8)],
            on_error=sub_parent.abort,
        )
        free_before_finalize = sub_parent.free_calls
        mp_sub.setattr(mistral_mod, "MPI", SimpleNamespace(Is_finalized=lambda: True))
        sub_ws3_refs = [weakref.ref(c._hist_workspace) for c in sub_cores3]
        del sub_cores3
        gc.collect()
        assert all(ref() is None for ref in sub_ws3_refs)
        assert sub_parent.free_calls == free_before_finalize
