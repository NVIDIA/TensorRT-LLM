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
"""Communicator selection for the MNNVL AllReduce workspace.

The MNNVL workspace needs a TP-wide host collective to exchange CUDA memory handles. Under MPI
that is a split of the session communicator; under Ray there is no MPI communicator and the TP
ProcessGroup takes its place. These tests pin that dispatch without needing GPUs or a real
multi-rank job -- calling into MPI under Ray silently produces a size-1 communicator, which used
to make the MNNVL workspace allocation fail and fall back to NCCL.
"""

import importlib
from unittest.mock import Mock

import pytest
import torch

import tensorrt_llm._utils as utils
from tensorrt_llm._torch.distributed import ops


class _FakeWork:
    def __init__(self):
        self.waits = 0

    def wait(self):
        self.waits += 1


class _FakeBackend:
    def __init__(self, group_size):
        self.group_size = group_size
        self.allreduces = 0
        self.work = _FakeWork()

    def allreduce(self, tensors):
        self.allreduces += 1
        # Stand in for the peers by having every rank report what this one did.
        for tensor in tensors:
            tensor.mul_(self.group_size)
        return self.work


class _FakeProcessGroup:
    """Records the backend lookups the workspace collectives make."""

    GROUP_SIZE = 4

    def __init__(self):
        self.backend = _FakeBackend(self.GROUP_SIZE)
        self.requested_devices = []

    def size(self):
        return self.GROUP_SIZE

    def _get_backend(self, device):
        self.requested_devices.append(device)
        return self.backend


class _FakeMapping:
    """Just enough of Mapping for the workspace helpers."""

    def __init__(self, tp_group_pg=None):
        self.tp_size = 4
        self.tp_rank = 1
        self.pp_rank = 0
        self.cp_size = 1
        self.cp_rank = 0
        self.local_rank = 3
        self.tp_group_pg = tp_group_pg
        self.multi_node = False

    @property
    def tp_group(self):
        return list(range(self.tp_size))

    def has_cp(self):
        return False

    def is_multi_node(self):
        return self.multi_node


@pytest.fixture
def ray_mode(monkeypatch):
    monkeypatch.setattr(ops, "mpi_disabled", lambda: True)


@pytest.fixture
def mpi_mode(monkeypatch):
    monkeypatch.setattr(ops, "mpi_disabled", lambda: False)


def test_workspace_comm_is_tp_process_group_under_ray(ray_mode, monkeypatch):
    pg = _FakeProcessGroup()

    def _no_mpi():
        pytest.fail("mpi_comm() must not be used when MPI is disabled")

    monkeypatch.setattr(ops, "mpi_comm", _no_mpi)

    assert ops._get_mnnvl_workspace_comm(_FakeMapping(pg)) is pg


def test_workspace_comm_rejects_missing_process_group(ray_mode):
    with pytest.raises(AssertionError):
        ops._get_mnnvl_workspace_comm(_FakeMapping(tp_group_pg=None))


def test_workspace_comm_splits_mpi_comm_by_tp_rank(mpi_mode, monkeypatch):
    recorded = {}

    class _FakeMpiGroup:
        def __init__(self, ranks=None):
            self.ranks = ranks
            self.freed = False

        def Incl(self, ranks):
            recorded["incl"] = list(ranks)
            return _FakeMpiGroup(list(ranks))

        def Free(self):
            self.freed = True

    class _FakeGroupComm:
        def __init__(self, size: int):
            self._size = size
            self.freed = False

        def Get_size(self):
            return self._size

        def allreduce(self, value):
            return int(value) * self._size

        def Free(self):
            self.freed = True

    created_comm = _FakeGroupComm(2)

    class _FakeMpiComm:
        def Get_size(self):
            return 4

        def Get_group(self):
            return _FakeMpiGroup()

        def Create_group(self, group):
            recorded["group"] = group.ranks
            return created_comm

        def Split(self, color, key):
            pytest.fail("parent-wide Split must not be used for TP workspace comm")

    monkeypatch.setattr(ops, "mpi_comm", lambda: _FakeMpiComm())

    mapping = _FakeMapping()
    assert ops._get_mnnvl_workspace_comm(mapping) is created_comm
    assert created_comm.freed is False
    assert recorded == {"incl": mapping.tp_group, "group": mapping.tp_group}


def test_convergence_uses_process_group_cpu_backend_under_ray(ray_mode, monkeypatch):
    """Convergence must reach the group's CPU backend without going through the dispatcher.

    torch.distributed's collectives are c10d operators that build their tensors with at::empty.
    Workspaces are set up while the model is still under MetaInitMode, which redirects that
    allocation to the meta device and then rejects the operator with MetaInitException.
    """
    monkeypatch.setattr(
        ops.torch.distributed,
        "all_reduce",
        lambda *args, **kwargs: pytest.fail(
            "workspace convergence must not use the dispatched torch.distributed.all_reduce"
        ),
    )

    pg = _FakeProcessGroup()
    assert ops._mnnvl_workspace_all_succeeded(pg, True)

    assert pg.requested_devices == [ops.torch.device("cpu")]
    assert pg.backend.allreduces == 1
    # The reduction is what fences the handle exchange, so it has to be waited on, not just issued.
    assert pg.backend.work.waits == 1


def test_convergence_reports_a_failed_rank_under_ray(ray_mode):
    """One rank failing has to be visible to all of them, not just to itself."""
    pg = _FakeProcessGroup()
    assert not ops._mnnvl_workspace_all_succeeded(pg, False)


def test_convergence_uses_mpi_comm_under_mpi(mpi_mode):
    class _FakeMpiComm:
        def __init__(self):
            self.reduced = []

        def allreduce(self, value):
            self.reduced.append(value)
            return value * 4

        def Get_size(self):
            return 4

    comm = _FakeMpiComm()
    assert ops._mnnvl_workspace_all_succeeded(comm, True)
    assert comm.reduced == [1]
    assert not ops._mnnvl_workspace_all_succeeded(comm, False)


def test_mcast_buffer_receives_process_group_under_ray(ray_mode, monkeypatch):
    pg = _FakeProcessGroup()
    captured = {}

    def _fake_buffer(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return "buffer"

    monkeypatch.setattr(ops, "McastGPUBuffer", _fake_buffer)
    monkeypatch.setattr(ops, "torch_pybind11_abi", lambda: "abi")
    monkeypatch.setattr(ops.torch.cuda, "current_device", lambda: 0)

    mapping = _FakeMapping(pg)
    assert ops._make_mnnvl_mcast_buffer(pg, 4096, mapping, True) == "buffer"

    assert captured["kwargs"]["process_group"] is pg
    assert captured["kwargs"]["pybind11_abi"] == "abi"
    # No MPI Fortran handle is passed on this path.
    assert captured["args"] == (4096, mapping.tp_size, mapping.tp_rank, 0, True)


def test_mcast_buffer_receives_fortran_handle_under_mpi(mpi_mode, monkeypatch):
    captured = {}

    def _fake_buffer(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return "buffer"

    class _FakeMpiComm:
        def py2f(self):
            return 42

    monkeypatch.setattr(ops, "McastGPUBuffer", _fake_buffer)

    mapping = _FakeMapping()
    ops._make_mnnvl_mcast_buffer(_FakeMpiComm(), 4096, mapping, True)

    assert captured["kwargs"] == {}
    assert captured["args"] == (
        4096,
        mapping.tp_size,
        mapping.tp_rank,
        mapping.local_rank,
        True,
        42,
    )


def test_device_index_prefers_current_device_under_ray(ray_mode, monkeypatch):
    # A Ray worker may run under a remapped CUDA_VISIBLE_DEVICES, so its device is not
    # necessarily rank % gpus_per_node.
    monkeypatch.setattr(ops.torch.cuda, "current_device", lambda: 0)
    assert ops._mnnvl_device_index(_FakeMapping()) == 0


def test_device_index_uses_local_rank_under_mpi(mpi_mode):
    mapping = _FakeMapping()
    assert ops._mnnvl_device_index(mapping) == mapping.local_rank


@pytest.fixture
def mnnvl_capable_hardware(monkeypatch):
    """Make every hardware-level precondition of is_mnnvl() pass."""
    import tensorrt_llm._torch.distributed.mnnvl_memory as mnnvl_utils

    monkeypatch.setattr(ops.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(mnnvl_utils.MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    monkeypatch.setattr(ops, "mcast_device_supported", lambda *args, **kwargs: True)
    monkeypatch.setattr(ops, "mpi_disabled", lambda: False)
    from test_common.rank_barrier import HomogeneousMpiParent

    monkeypatch.setattr(ops, "mpi_comm", lambda: HomogeneousMpiParent())
    monkeypatch.delenv("TLLM_TEST_MNNVL", raising=False)


def test_auto_does_not_pick_mnnvl_on_a_single_node(mnnvl_capable_hardware):
    import torch

    mapping = _FakeMapping()
    mapping.multi_node = False
    assert not ops.MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16)


def test_explicit_request_enables_mnnvl_on_a_single_node(mnnvl_capable_hardware):
    import torch

    mapping = _FakeMapping()
    mapping.multi_node = False
    assert ops.MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16, explicitly_requested=True)


def test_auto_picks_mnnvl_across_nodes(mnnvl_capable_hardware):
    import torch

    mapping = _FakeMapping()
    mapping.multi_node = True
    assert ops.MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16)


def test_explicit_request_still_respects_hardware(mnnvl_capable_hardware, monkeypatch):
    """An explicit request relaxes the single-node heuristic, not the dtype check."""
    import torch

    mapping = _FakeMapping()
    mapping.multi_node = True
    assert not ops.MNNVLAllReduce.is_mnnvl(mapping, torch.int8, explicitly_requested=True)


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("kind", ["mc_allreduce", "shard_accept", "sampled_accept"])
@pytest.mark.parametrize("setup_succeeds", [True, False])
def test_minimax_workspace_constructors_use_tp_process_group(
    ray_mode, monkeypatch, tp_size: int, kind: str, setup_succeeds: bool
) -> None:
    """Run the production constructors without MPI; only GPU allocation is substituted."""
    module = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3."
        f"minimax_m3_nvfp4__sm_103__tp{tp_size}.ops.m3_{kind}"
    )
    pg = _FakeProcessGroup()
    pg.GROUP_SIZE = tp_size
    pg.backend.group_size = tp_size if setup_succeeds else 0
    mapping = _FakeMapping(pg)
    mapping.tp_size = tp_size
    no_mpi = Mock(side_effect=AssertionError("MPI must not be used by Ray workers"))
    monkeypatch.setattr(ops, "mpi_comm", no_mpi)
    monkeypatch.setattr(utils, "mpi_comm", no_mpi)
    monkeypatch.setattr(utils, "mpi_disabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    synchronize = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)

    # CPU buffers exercise tensor initialization and constructor outputs without CUDA.
    uc = torch.empty(4096, dtype=torch.int32 if kind == "mc_allreduce" else torch.int64)
    mc = torch.empty_like(uc)
    handle = Mock(spec_set=["get_uc_buffer", "get_mc_buffer"])
    handle.get_uc_buffer.return_value = uc
    handle.get_mc_buffer.return_value = mc
    allocate = Mock(return_value=handle)
    monkeypatch.setattr(ops, "_make_mnnvl_mcast_buffer", allocate)
    if kind == "sampled_accept":
        # This host-only C++ op supplies a size; communicator selection stays real.
        monkeypatch.setattr(module, "_ws_words_op", lambda world: 4096)

    def create() -> object:
        if kind == "mc_allreduce":
            return module.McAllReduceWorkspace.create(mapping, hidden=6144)
        if kind == "shard_accept":
            return module.create_workspace(mapping, torch.device("cpu"), slot_rows=4)
        return module.SampledAcceptWorkspace.create(mapping, torch.device("cpu"))

    if not setup_succeeds:
        # A borrowed ProcessGroup has no MPI Free(); rejection must preserve the intended error.
        with pytest.raises(RuntimeError, match="outside CUDA-graph capture|creation failed"):
            create()
        allocate.assert_not_called()
        synchronize.assert_not_called()
    else:
        workspace = create()
        assert workspace.comm is pg
        assert workspace.rank == mapping.tp_rank
        if kind == "sampled_accept":
            assert workspace.world == tp_size
        else:
            assert workspace.world_size == tp_size
        assert workspace.handle is handle
        allocate.assert_called_once()
        assert allocate.call_args.args[0] is pg
        assert pg.backend.allreduces == 2
        synchronize.assert_called_once()
    no_mpi.assert_not_called()
    assert pg.requested_devices == [torch.device("cpu")] * pg.backend.allreduces


@pytest.mark.cpu_only
def test_allreduce_auto_falls_back_on_coordinated_mcast_probe_error(monkeypatch) -> None:
    """AllReduce(AUTO) falls back cleanly on all TP ranks when is_mnnvl() raises a probe error."""
    from test_common.rank_barrier import FullWorldMpiParent, run_ranks

    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm.functional import AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    parent = FullWorldMpiParent(2)
    monkeypatch.delenv("TLLM_TEST_MNNVL", raising=False)
    monkeypatch.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
    monkeypatch.setattr(ops.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    monkeypatch.setattr(ops, "mpi_disabled", lambda: False)
    monkeypatch.setattr(ops, "mpi_comm", lambda: parent)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    orig_get_allreduce_workspace = ops.get_allreduce_workspace
    monkeypatch.setattr(ops, "get_allreduce_workspace", lambda mapping: None)

    mnnvl_init_calls = []
    orig_mnnvl_init = ops.MNNVLAllReduce.__init__

    def _fake_mnnvl_init(self, mapping, dtype, **kwargs):
        torch.nn.Module.__init__(self)
        mnnvl_init_calls.append((mapping.tp_rank, dtype))

    monkeypatch.setattr(ops.MNNVLAllReduce, "__init__", _fake_mnnvl_init)
    assert orig_mnnvl_init is not None

    ranks = [Mapping(world_size=2, rank=r, gpus_per_node=1, tp_size=2) for r in (0, 1)]

    def _failing_probe(device_idx: int, use_fabric_handle: bool = False) -> bool:
        del device_idx, use_fabric_handle
        if parent.Get_rank() == 0:
            raise RuntimeError("CUDA Driver API error in cuDeviceGetAttribute: fault")
        return True

    monkeypatch.setattr(ops, "mcast_device_supported", _failing_probe, raising=False)

    def _build(r: int):
        parent.set_rank(r)
        return ops.AllReduce(ranks[r], strategy=AllReduceStrategy.AUTO, dtype=torch.bfloat16)

    ars = run_ranks([lambda r=r: _build(r) for r in (0, 1)], on_error=parent.abort)
    assert all(ar.mnnvl_allreduce is None for ar in ars)
    assert mnnvl_init_calls == []

    # Healthy probe control still constructs MNNVLAllReduce under AUTO.
    monkeypatch.setattr(
        ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: True,
        raising=False,
    )
    ars_ok = run_ranks([lambda r=r: _build(r) for r in (0, 1)], on_error=parent.abort)
    assert all(ar.mnnvl_allreduce is not None for ar in ars_ok)
    assert sorted(mnnvl_init_calls) == [(0, torch.bfloat16), (1, torch.bfloat16)]

    # Explicit MNNVL strategy still propagates coordinated device-probe errors.
    monkeypatch.setattr(ops, "mcast_device_supported", _failing_probe, raising=False)
    _, explicit_errs = run_ranks(
        [
            lambda r=r: (
                parent.set_rank(r),
                ops.AllReduce(ranks[r], strategy=AllReduceStrategy.MNNVL, dtype=torch.bfloat16),
            )[1]
            for r in (0, 1)
        ],
        on_error=parent.abort,
        allow_errors=True,
    )
    assert isinstance(explicit_errs[0], RuntimeError) and "cuDeviceGetAttribute: fault" in str(
        explicit_errs[0]
    )
    assert isinstance(explicit_errs[1], RuntimeError) and "another TP rank" in str(explicit_errs[1])

    # Vote transport error under AUTO must propagate rather than silently falling back on one rank.
    monkeypatch.setattr(
        ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: True,
        raising=False,
    )
    orig_allreduce = parent.allreduce

    def _transport_fail_r0(value: int) -> int:
        if parent.Get_rank() == 0:
            parent.abort()
            raise RuntimeError("MPI allreduce transport error")
        return orig_allreduce(value)

    monkeypatch.setattr(parent, "allreduce", _transport_fail_r0)
    _, transport_errs = run_ranks(
        [lambda r=r: _build(r) for r in (0, 1)],
        on_error=parent.abort,
        allow_errors=True,
    )
    assert isinstance(transport_errs[0], RuntimeError) and "transport error" in str(
        transport_errs[0]
    )
    assert all(isinstance(err, Exception) for err in transport_errs), transport_errs

    # Outside-capture precondition must still propagate under AUTO without calling the probe.
    capture_parent = FullWorldMpiParent(2)
    monkeypatch.setattr(ops, "mpi_comm", lambda: capture_parent)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        ops,
        "mcast_device_supported",
        lambda *a, **kw: pytest.fail("capability probe must not run during CUDA-graph capture"),
        raising=False,
    )
    _, capture_errs = run_ranks(
        [
            lambda r=r: (
                capture_parent.set_rank(r),
                ops.AllReduce(ranks[r], strategy=AllReduceStrategy.AUTO, dtype=torch.bfloat16),
            )[1]
            for r in (0, 1)
        ],
        on_error=capture_parent.abort,
        allow_errors=True,
    )
    assert all(
        isinstance(e, RuntimeError) and "outside CUDA-graph capture" in str(e) for e in capture_errs
    )

    # Simultaneous capture error on rank 0 and probe error on rank 1 under explicit MNNVL: each
    # rank preserves its own original exception rather than overwriting it with a generic message.
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: capture_parent.Get_rank() == 0,
    )
    monkeypatch.setattr(
        ops,
        "mcast_device_supported",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("rank1 driver query error")),
        raising=False,
    )
    _, dual_errs = run_ranks(
        [
            lambda r=r: (
                capture_parent.set_rank(r),
                ops.AllReduce(ranks[r], strategy=AllReduceStrategy.MNNVL, dtype=torch.bfloat16),
            )[1]
            for r in (0, 1)
        ],
        on_error=capture_parent.abort,
        allow_errors=True,
    )
    assert isinstance(dual_errs[0], RuntimeError) and "outside CUDA-graph capture" in str(
        dual_errs[0]
    )
    assert isinstance(dual_errs[1], RuntimeError) and "rank1 driver query error" in str(
        dual_errs[1]
    )

    # AUTO must NOT suppress a probe error when no TP agreement vote completes (singleton MPI).
    # Exercise the real get_allreduce_workspace path (with CPU tensor construction for 0-GPU hosts)
    # so the standalone inter-node TP2 layout reaches MNNVLAllReduce.is_mnnvl both on error and
    # on the healthy fallback control.
    from test_common.rank_barrier import BoundedMpiParent

    from tensorrt_llm._torch.distributed import allreduce_helper as ar_helper

    singleton = BoundedMpiParent(1)
    monkeypatch.setattr(ops, "mpi_comm", lambda: singleton)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with monkeypatch.context() as mp:
        mp.setattr(ops, "get_allreduce_workspace", orig_get_allreduce_workspace)
        mp.setattr(ops, "_allreduce_workspaces", {})
        mp.setattr(
            ar_helper.torch,
            "tensor",
            lambda data, dtype=None, device=None: torch.as_tensor(data, dtype=dtype),
        )
        mp.setattr(
            ops,
            "mcast_device_supported",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("singleton driver query error")),
            raising=False,
        )
        with pytest.raises(RuntimeError, match="singleton driver query error"):
            ops.AllReduce(ranks[0], strategy=AllReduceStrategy.AUTO, dtype=torch.bfloat16)

        mp.setattr(ops, "_allreduce_workspaces", {})
        mp.setattr(ops, "mcast_device_supported", lambda *a, **kw: False, raising=False)
        healthy_singleton = ops.AllReduce(
            ranks[0], strategy=AllReduceStrategy.AUTO, dtype=torch.bfloat16
        )
        assert healthy_singleton.mnnvl_allreduce is None

    # Uniform multi-node AllReduce(AUTO) participates on all 8 ranks (whether supports_mnnvl is
    # False or True), while single-node AllReduce(AUTO) makes zero collective votes.
    monkeypatch.setattr(ops, "mcast_device_supported", lambda *a, **kw: False, raising=False)
    monkeypatch.setattr(
        ops,
        "get_allreduce_workspace",
        lambda mapping: torch.zeros(1, dtype=torch.int64),
    )
    for supports_mnnvl, gpns, expected_calls in (
        (False, [4] * 8, 8),
        (False, [8] * 8, 0),
        (True, [4] * 8, 8),
        (True, [8] * 8, 0),
    ):
        monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda v=supports_mnnvl: v))
        tp8_parent = FullWorldMpiParent(8)
        monkeypatch.setattr(ops, "mpi_comm", lambda p=tp8_parent: p)
        tp8_maps = [
            Mapping(world_size=8, rank=r, gpus_per_node=gpns[r], tp_size=8) for r in range(8)
        ]
        tp8_ars = run_ranks(
            [
                lambda r=r: (
                    tp8_parent.set_rank(r),
                    ops.AllReduce(
                        tp8_maps[r], strategy=AllReduceStrategy.AUTO, dtype=torch.bfloat16
                    ),
                )[1]
                for r in range(8)
            ],
            on_error=tp8_parent.abort,
        )
        assert all(ar.mnnvl_allreduce is None for ar in tp8_ars)
        assert tp8_parent.allreduce_calls == expected_calls

    # Both mcast_group_supported and explicit MNNVLAllReduce.is_mnnvl reject asymmetric
    # TRTLLM_FORCE_MNNVL_AR handle modes (only rank 0 forces & supports fabric) while approving
    # uniform NVLS on single-node TP4.
    import threading

    rank_tls = threading.local()
    tp4_parent = FullWorldMpiParent(4)
    tp4_maps = [Mapping(world_size=4, rank=r, gpus_per_node=4, tp_size=4) for r in range(4)]
    with monkeypatch.context() as mp:
        mp.setattr(ops, "mpi_comm", lambda: tp4_parent)
        mp.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
        mp.setattr(ops, "use_mnnvl_fabric_handle", lambda m: rank_tls.rank == 0)
        mp.setattr(
            ops,
            "mcast_device_supported",
            lambda dev, use_fabric_handle=False: rank_tls.rank == 0 if use_fabric_handle else True,
        )
        assert (
            run_ranks(
                [
                    lambda r=r: (
                        setattr(rank_tls, "rank", r),
                        tp4_parent.set_rank(r),
                        ops.mcast_group_supported(tp4_maps[r]),
                    )[2]
                    for r in range(4)
                ],
                on_error=tp4_parent.abort,
            )
            == [False] * 4
        )
        assert (
            run_ranks(
                [
                    lambda r=r: (
                        setattr(rank_tls, "rank", r),
                        tp4_parent.set_rank(r),
                        ops.MNNVLAllReduce.is_mnnvl(
                            tp4_maps[r], torch.bfloat16, explicitly_requested=True
                        ),
                    )[2]
                    for r in range(4)
                ],
                on_error=tp4_parent.abort,
            )
            == [False] * 4
        )
        mp.setattr(ops, "use_mnnvl_fabric_handle", lambda m: False)
        assert (
            run_ranks(
                [
                    lambda r=r: (
                        setattr(rank_tls, "rank", r),
                        tp4_parent.set_rank(r),
                        ops.MNNVLAllReduce.is_mnnvl(
                            tp4_maps[r], torch.bfloat16, explicitly_requested=True
                        ),
                    )[2]
                    for r in range(4)
                ],
                on_error=tp4_parent.abort,
            )
            == [True] * 4
        )
