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
        self.tp_group_index = 0
        self.local_rank = 3
        self.tp_group_pg = tp_group_pg
        self.multi_node = False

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

    class _FakeMpiComm:
        def Split(self, color, key):
            recorded["color"] = color
            recorded["key"] = key
            return "split-comm"

    monkeypatch.setattr(ops, "mpi_comm", lambda: _FakeMpiComm())

    mapping = _FakeMapping()
    assert ops._get_mnnvl_workspace_comm(mapping) == "split-comm"
    # Ranks sharing a PP/CP slice land in the same group, ordered by TP rank.
    assert recorded == {"color": 0, "key": mapping.tp_rank}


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
def test_replica_workspace_uses_only_tp_members(mpi_mode, monkeypatch):
    parent = Mock()
    monkeypatch.setattr(ops, "mpi_comm", lambda: parent)
    mapping = Mock(moe_replica_size=3, tp_group=list(range(8, 16)))
    assert ops._get_mnnvl_workspace_comm(mapping) is parent.Create_group.return_value
    group = parent.Get_group.return_value
    group.Incl.assert_called_once_with(mapping.tp_group)
    parent.Split.assert_not_called()
    group.Free.assert_called_once()
    group.Incl.return_value.Free.assert_called_once()


@pytest.mark.cpu_only
def test_replica_markov_does_not_retry_private_allocation(monkeypatch):
    from tensorrt_llm._torch.speculative import dspark_markov_chain as markov

    allocate = Mock()
    monkeypatch.setattr(markov, "MarkovWorkspace", allocate)
    monkeypatch.setattr(markov, "_device_supported", lambda tp: True)
    monkeypatch.setattr("tensorrt_llm._ipc_utils.can_access_peer", lambda mapping: True)
    mapping = Mock(tp_size=8, enable_attention_dp=False, moe_replica_size=3)
    for _ in range(2):
        assert markov.allocate_markov_workspace(mapping) is None
    allocate.assert_not_called()
    mapping.moe_replica_size = 1
    assert markov.allocate_markov_workspace(mapping) is allocate.return_value
    allocate.assert_called_once_with(mapping)


@pytest.mark.cpu_only
def test_replica_boundary_warmup_order(monkeypatch):
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    workspace = mhc_lowm.ReplicaLamportWorkspace.__new__(mhc_lowm.ReplicaLamportWorkspace)
    workspace._mapping = Mock(moe_replica_size=3)
    workspace._boundaries = {}
    workspace.local = torch.empty(0)
    events = []
    kernels = {False: Mock(), True: Mock()}

    def compile_kernel(*args, early_clear, **kwargs):
        events.append(("compile", early_clear))
        return kernels[early_clear]

    def vote(status):
        assert status is None
        events.append("vote")
        return [None] * 24

    monkeypatch.setattr(Distributed, "get", staticmethod(lambda _: Mock(allgather=vote)))
    monkeypatch.setattr(mhc_lowm, "_compiled_allreduce_boundary", compile_kernel)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def lookup(rows, hint, early=False):
        return workspace.boundary(
            6, use_pdl=True, early_clear=early, moe=(rows, 6, torch.float32), l2_prefetch=hint
        )

    assert lookup(43, False) is kernels[False]
    # Only one TP8's allocation and hint changed. Its peers reuse the warm mode.
    assert lookup(96, True) is kernels[False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert lookup(128, False, True) is kernels[True]
    with pytest.raises(RuntimeError, match="eager warmup"):
        workspace.boundary(6, use_pdl=False, early_clear=False)
    assert events == [("compile", False), ("compile", True), "sync", "vote"]

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    dist = Mock()
    dist.allgather.return_value = [None] * 23 + ["compile failed"]
    monkeypatch.setattr(Distributed, "get", staticmethod(lambda _: dist))
    with pytest.raises(RuntimeError, match="rank 23"):
        workspace.boundary(6, use_pdl=False, early_clear=False)
    dist.allgather.return_value = [None] * 24
    assert workspace.boundary(6, use_pdl=False, early_clear=False) is kernels[False]
    assert dist.allgather.call_count == 2


@pytest.mark.cpu_only
def test_replica_multicast_is_counted_once():
    from tensorrt_llm._torch.memory.monitor.providers.comm import ReplicaMulticastProvider

    provider = ReplicaMulticastProvider(0)
    buf = torch.empty(3 * 8 * 6 * 5120, dtype=torch.bfloat16)
    provider.add(buf)
    alias = buf.view(-1)
    provider.add(alias)
    (entry,) = provider.collect()
    assert entry.size_bytes == 1474560
    del alias, buf
    assert not provider.collect()


@pytest.mark.cpu_only
@pytest.mark.parametrize("failed", ["transport", "lamport", "engram", None])
def test_replica_admission_precedes_multicast(monkeypatch, failed):
    from types import SimpleNamespace

    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__default.attention_tp import (
        core,
    )
    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    class Admitted(Exception):
        pass

    create = Mock(side_effect=Admitted)
    monkeypatch.setattr(core, "replica_lamport_workspace", create)
    for rank in range(24):
        mapping = SimpleNamespace(rank=rank, moe_replica_size=3)
        model = SimpleNamespace(
            mapping=mapping,
            model_config=SimpleNamespace(allreduce_strategy=None),
            _replica_tp_lamport=None,
            replica_workspace=None,
        )
        steps = iter(("transport", "lamport", "engram"))

        def vote(status, steps=steps, rank=rank):
            step = next(steps)
            failures = [
                ("unavailable" if step == failed and i // 8 == 1 else None) for i in range(24)
            ]
            assert (status is not None) == (failures[rank] is not None)
            return failures

        monkeypatch.setattr(
            Distributed, "get", staticmethod(lambda _: SimpleNamespace(allgather=vote))
        )
        middle = rank // 8 == 1
        monkeypatch.setattr(
            mhc_lowm,
            "validate_replica_transport",
            Mock(side_effect=ValueError if middle and failed == "transport" else None),
        )
        monkeypatch.setattr(
            core,
            "hc_lamport_workspace",
            Mock(return_value=None if middle and failed == "lamport" else object()),
        )
        monkeypatch.setattr(
            core,
            "ll_allgather_workspace",
            Mock(return_value=None if middle and failed == "engram" else object()),
        )
        with pytest.raises(
            RuntimeError if failed else Admitted, match="rank 8" if failed else None
        ):
            core.ModelingV2Core.post_load(model)
    assert create.call_count == (0 if failed else 24)


@pytest.mark.cpu_only
def test_replica_flashinfer_admission():
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import (
        _replica_flashinfer_policy,
    )

    auto = Mock(backend="auto", tune_mxfp8_backends=True)
    local = ((("auto", True, True),), True)
    fixed = ((("flashinfer", True, False),), True)
    votes = [local] * 8 + [fixed] * 8 + [local] * 8
    dist = Mock()
    dist.allgather.return_value = votes
    assert _replica_flashinfer_policy(dist, [auto], [auto], True) == ([auto], True)
    votes[8] = local
    with pytest.raises(RuntimeError, match="mandatory"):
        _replica_flashinfer_policy(dist, [auto], [auto], True)
    votes[8:16] = [(local[0], False)] * 8
    assert _replica_flashinfer_policy(dist, [auto], [auto], True) == ([], False)
    auto.disable_flashinfer_auto.assert_called_once()


@pytest.mark.cpu_only
def test_replica_projection_uses_operand_device_and_opt_out(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import sm103_support
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention import (
        csa2_o_projection as proj,
    )
    from tensorrt_llm._torch.modules import low_m_gemm

    a = torch.empty(1, 1024, 4096, device="meta")
    b = torch.empty(5120, 1024, device="meta")
    att = torch.empty(6, 4096, device="meta")
    scale = torch.empty(8, 32, device="meta")
    rope = torch.empty(1, 64, device="meta")
    gemm = Mock()
    monkeypatch.setattr(low_m_gemm, "fp8_grouped_lowm", gemm)
    monkeypatch.setattr(proj, "_lowm_fits", lambda *args: True)
    monkeypatch.setattr("tensorrt_llm._torch.flashinfer_utils.get_env_enable_pdl", lambda: True)
    supported = Mock(side_effect=lambda op, dev: not sm103_support.sm103_indexer_disabled())
    monkeypatch.setattr(sm103_support, "sm103_op_supported", supported)
    for enabled in (False, True):
        monkeypatch.setenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", "0" if enabled else "1")
        assert proj.can_fuse_o_b(Mock(mnnvl=True, nranks=8), 6, a, b) is enabled
        supported.assert_called_with("mhc_sm103_supported", b.device)
        proj.csa2_o_a_latent(att, None, rope, a, scale)
        assert gemm.call_args.kwargs.get("n_tiles", 1) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", ["refit", "disabled", "scale_failure", "cold"])
def test_replica_v1_admission_and_refit(monkeypatch, case):
    from types import SimpleNamespace

    from tensorrt_llm._torch import utils as torch_utils
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import sm103_support
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.models import modeling_deepseekv41 as v1
    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    monkeypatch.setattr(v1.DeepseekV4ForCausalLM, "post_load_weights", lambda self: None)
    monkeypatch.setattr(mhc_lowm, "validate_replica_transport", Mock())
    monkeypatch.setattr(mhc_lowm, "force_mhc_deterministic", lambda: False)
    monkeypatch.setattr(v1, "_shared_expert_takes_fp8_1x128", lambda mlp: False)
    monkeypatch.setattr(v1, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(sm103_support, "sm103_ob_supported", lambda device: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    refit = case == "refit"
    for rank in range(24):
        model = v1.DeepseekV41ForCausalLM.__new__(v1.DeepseekV41ForCausalLM)
        torch.nn.Module.__init__(model)
        model.model_config = Mock(mapping=Mock(rank=rank, moe_replica_size=3), moe_backend="TRTLLM")
        model.model_config.mapping.has_pp.return_value = False
        model.model_config.spec_config.max_draft_len = 5
        model.model = SimpleNamespace(disagg_context_only=False)
        workspace = object() if refit else None
        layer = Mock(hidden_size=5120, _replica_workspace=workspace, _v41_defer_post_mapping=True)
        layer.mlp.experts.backend.fc31_act_scale = None
        layer._mhc_fused_allreduce.return_value.mnnvl = True
        linear = SimpleNamespace(
            weight=torch.empty(5120, 1024, dtype=torch.float8_e4m3fn, device="meta"),
            weight_scale=torch.empty(5120 * 32, dtype=torch.uint8, device="meta"),
        )
        cache = address = None
        if refit:
            with torch.inference_mode():
                linear.weight_scale = torch.full((5120 * 32,), 7, dtype=torch.uint8)
                cache = torch.zeros((5120, 32), dtype=torch.uint8)
                address = cache.data_ptr()
                linear._lowm_scale_lin = cache
        layer.self_attn.o_b_proj = linear
        model._post_load_decoder_layers = lambda layer=layer: [layer]
        model._prepare_engram_ep2_p2p = Mock()
        model._prepare_engram_adp_exchange = Mock()
        model._prepare_engram_ll_allgather = Mock()
        disabled = case == "disabled" and rank // 8 == 1
        monkeypatch.setenv("TRTLLM_V41_MHC_DEFER", "0" if refit or disabled else "1")
        create = Mock(return_value=object())
        monkeypatch.setattr(v1, "ReplicaLamportWorkspace", create)
        converted = linear.weight_scale.view(5120, 32)
        if refit:
            converted = torch.full_like(converted, 11)
        convert = Mock(return_value=converted)
        if case == "scale_failure" and rank == 8:
            convert.side_effect = RuntimeError("O-B conversion failed")
        monkeypatch.setattr(torch_utils, "unswizzle_sf", convert)
        dist = Mock()
        prerequisites = [None] * 24
        scales = [None] * 24
        if case == "disabled":
            prerequisites[8:16] = ["disabled"] * 8
        if case == "scale_failure":
            scales[8] = "RuntimeError: O-B conversion failed"
        dist.allgather.side_effect = [[None] * 24, prerequisites, scales]
        monkeypatch.setattr(Distributed, "get", staticmethod(lambda _, dist=dist: dist))
        if case in ("disabled", "scale_failure"):
            with pytest.raises(RuntimeError, match="rank 8"):
                model.post_load_weights()
            local = dist.allgather.call_args.args[0]
            if case == "scale_failure":
                assert dist.allgather.call_count == 3
                assert local == scales[rank]
            else:
                assert (local is not None) == disabled
            create.assert_not_called()
            assert layer._replica_workspace is None
            model._prepare_engram_ll_allgather.assert_not_called()
        else:
            model.post_load_weights()
            model._prepare_engram_ll_allgather.assert_called_once()
            if refit:
                assert layer._replica_workspace is workspace and layer._v41_defer_post_mapping
                assert linear._lowm_scale_lin is cache and cache.data_ptr() == address
                assert torch.equal(cache, converted)
                convert.assert_called_once_with(linear.weight_scale, 5120, 1024, 32)
                if rank == 0:
                    for invalid in (cache.flatten(), cache.float(), cache.to("meta")):
                        linear._lowm_scale_lin = invalid
                        with pytest.raises(
                            ValueError, match="Replica O-B scale layout changed during refit"
                        ):
                            model.post_load_weights()
                dist.allgather.assert_not_called()
                create.assert_not_called()
            else:
                assert dist.allgather.call_count == 3
                create.assert_called_once_with(model.model_config.mapping)
                assert layer._replica_workspace is create.return_value
                assert linear._lowm_scale_lin.shape == (5120, 32)
        if refit or case == "disabled":
            layer._mhc_fused_allreduce.assert_not_called()
            if not refit:
                convert.assert_not_called()
        else:
            layer._mhc_fused_allreduce.assert_called_once()
            convert.assert_called_once_with(linear.weight_scale, 5120, 1024, 32)


@pytest.mark.cpu_only
@pytest.mark.parametrize("replicas", [1, 3])
def test_tp_comm_insufficient_mpi_ranks(mpi_mode, monkeypatch, replicas):
    from tensorrt_llm._torch.distributed import communicator
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(world_size=8 * replicas, tp_size=8, rank=0, moe_replica_size=replicas)
    available = 8 if replicas == 3 else 4
    monkeypatch.setattr(communicator, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(communicator, "mpi_world_size", lambda: available)
    monkeypatch.setattr(communicator, "mpi_comm", Mock())
    dist = communicator.MPIDist(mapping)
    with pytest.raises(RuntimeError) as exc:
        _ = dist.tp_comm
    suffix = " * moe_replica_size=3" if replicas == 3 else ""
    assert str(exc.value).strip() == (
        f"Mapping requires world_size={8 * replicas} (tp_size=8 * pp_size=1 * cp_size=1{suffix}), "
        f"but MPI world size is only {available}."
    )


@pytest.mark.cpu_only
def test_replica_borrows_active_tp_without_replacing_ordinary_split(mpi_mode, monkeypatch):
    from types import SimpleNamespace

    from tensorrt_llm._torch.distributed import communicator, ll_exchange
    from tensorrt_llm._torch.distributed import mnnvl_memory as mm
    from tensorrt_llm.mapping import Mapping

    cls = mm.TpMnnvlMemory
    ordinary = Mapping(world_size=24, tp_size=8, pp_size=3, rank=0)
    mapping = Mapping(world_size=24, tp_size=8, rank=0, moe_replica_size=3)
    parent = Mock()
    monkeypatch.setattr(mm, "mpi_disabled", lambda: False)
    monkeypatch.setattr(mm, "mpi_comm", lambda: parent)
    monkeypatch.setattr(communicator, "mpi_comm", lambda: parent)
    dist = communicator.MPIDist(mapping)
    monkeypatch.setattr(dist, "_validate_world_size", lambda: None)
    monkeypatch.setattr(communicator.Distributed, "get", staticmethod(lambda m: dist))
    monkeypatch.setattr(cls, "comm", None)
    monkeypatch.setattr(cls, "comm_signature", None)
    original = cls.get_comm(ordinary)
    borrowed = cls.get_comm(mapping)
    cache = ll_exchange._exchange_cache(mapping, ll_exchange._EXCHANGES)
    cache["declined"] = None
    assert cls.get_comm(ordinary) is original
    parent.Split.assert_called_once()
    assert cls.get_comm(mapping) is borrowed
    record = SimpleNamespace(
        borrowed_tp=True, pending_comm=Mock(), state=mm._MnnvlAllocationState.RESTORING
    )
    monkeypatch.setattr(cls, "allocated_map", {1: record})
    allocation = cls.__new__(cls)
    allocation.ptr = 1
    try:
        allocation._checkpoint_restore_complete()
    finally:
        del allocation.ptr
    assert cls.get_comm(ordinary) is original
    parent.Split.assert_called_once()
    parent = Mock()
    assert "declined" not in ll_exchange._exchange_cache(mapping, ll_exchange._EXCHANGES)
    assert cls.get_comm(mapping) is not borrowed
    parent.Get_group.return_value.Incl.assert_called_once_with(tuple(mapping.tp_group))
    parent.Split.assert_not_called()
    assert isinstance(borrowed, Mock)
    borrowed.Free.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("stage", ["device", "granularity", "reserve", "peer_reserve", "stalled"])
def test_replica_fabric_reservation_failure(monkeypatch, stage):
    from tensorrt_llm._torch.distributed import mnnvl_memory as mm

    cls = mm.TpMnnvlMemory
    mapping = Mock(moe_replica_size=3, rank=0)
    comm = Mock()
    comm.Get_rank.return_value = 0
    comm.Get_size.return_value = 8
    reports = []

    def gather(value):
        reports.append(value)
        if len(reports) == 1:
            return [value, *((r, None) for r in range(1, 8))]
        if len(reports) == 2:
            return [value] * 8
        return [value, "OOM" if stage == "peer_reserve" else None] + [None] * 6

    comm.allgather.side_effect = gather
    if stage == "stalled":
        request = comm.irecv.return_value
        request.test.side_effect = lambda: (request.Cancel.called, None)
        comm.isend.return_value.test.return_value = (True, None)
        monkeypatch.setattr(mm, "_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S", 0)
    else:
        comm.isend = comm.irecv = None
    monkeypatch.setattr(mm, "mpi_disabled", lambda: False)
    monkeypatch.setattr(cls, "get_comm", lambda m: comm)
    monkeypatch.setattr(mm.MnnvlMemory, "initialize", lambda: None)
    monkeypatch.setattr(mm.MnnvlMemory, "dev_id", 0)
    cuda = Mock()
    monkeypatch.setattr(mm, "cuda", cuda)
    monkeypatch.setattr(mm, "_check_cu_result", lambda x: x)
    cuda.cuCtxGetDevice.return_value = 1 if stage == "device" else 0
    cuda.cuMemAddressReserve.return_value = 8192
    if stage == "reserve":
        cuda.cuMemAddressReserve.side_effect = RuntimeError("OOM")
    granularity = Mock(return_value=4096)
    if stage == "granularity":
        granularity.side_effect = RuntimeError("granularity")
    monkeypatch.setattr(cls, "get_allocation_granularity", granularity)
    for name in (
        "current_start_address",
        "current_rank_stride",
        "current_mem_offset",
        "current_address_comm_size",
    ):
        monkeypatch.setattr(cls, name, 0)
    export = Mock()
    monkeypatch.setattr(cls, "_create_and_map_handles", export)
    error = TimeoutError if stage == "stalled" else RuntimeError
    with pytest.raises(error, match="device check|reservation"):
        cls.open_mnnvl_memory(mapping, 16)
    export.assert_not_called()
    assert cuda.cuMemAddressFree.call_count == int(stage in ("stalled", "peer_reserve"))
    assert cls.current_start_address == 0
    if stage == "stalled":
        assert len(reports) == 2
        assert request.Cancel.called
    else:
        assert len(reports) == (1 if stage == "device" else 3)


@pytest.mark.cpu_only
@pytest.mark.parametrize("ipc", [False, True])
@pytest.mark.parametrize("stage", ["allocate", "local_sync", "peer_sync", "other_group"])
def test_replica_peer_failure_reaches_tp_before_session(monkeypatch, ipc, stage):
    from unittest.mock import MagicMock

    from tensorrt_llm import _ipc_utils
    from tensorrt_llm._torch.distributed import mnnvl_memory as mm
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport

    mapping = Mock(moe_replica_size=3, tp_size=8, tp_rank=0, gpus_per_node=8)
    comm = Mock()
    runtime = Mock()
    runtime.cudaMalloc.return_value = (0, 4096)
    runtime.cudaIpcGetMemHandle.return_value = (0, 1)
    runtime.cudaIpcOpenMemHandle.return_value = (0, 8192)
    runtime.cudaMemset.return_value = (0,)
    monkeypatch.setattr(_ipc_utils, "cudart", runtime)
    monkeypatch.setattr(_ipc_utils, "_raise_if_error", lambda err: None)
    monkeypatch.setattr(_ipc_utils, "_ipc_mem_handle_to_bytes", lambda h: b"h")
    monkeypatch.setattr(_ipc_utils, "_ipc_mem_handle_from_bytes", lambda h: h)
    factory = MagicMock()
    factory.get_comm.return_value = comm
    if stage == "allocate":
        factory.side_effect = RuntimeError("allocation")
    monkeypatch.setattr(_ipc_utils, "IpcMemory", factory)
    monkeypatch.setattr(mm, "TpMnnvlMemory", factory)
    sync = Mock(side_effect=RuntimeError("sync") if stage == "local_sync" else None)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)

    votes = []

    def gather(status):
        votes.append("tp")
        if stage == "peer_sync" and sync.called:
            return [status] * 7 + [None if ipc else "sync"]
        return [status] * 8

    comm.tp_allgather.side_effect = comm.allgather.side_effect = gather
    session = Mock()
    session.tp_allgather.side_effect = gather

    def gather_session(status):
        votes.append("session")
        return [status] * 23 + ["sync" if stage == "other_group" else status]

    session.allgather.side_effect = gather_session
    monkeypatch.setattr(Distributed, "get", staticmethod(lambda m: session))
    transport = PeerTransport.IPC if ipc else PeerTransport.MNNVL
    with pytest.raises(RuntimeError, match="allocation|sync"):
        PeerBuffers.create(mapping, 128, transport)
    session.allgather.assert_called_once()
    # IPC votes once on handles. MNNVL votes after allocation and again after clearing.
    assert votes == ["tp"] * (1 if ipc or stage == "allocate" else 2) + ["session"]
    assert sync.call_count == int(stage != "allocate")
    if ipc:
        runtime.cudaIpcOpenMemHandle.assert_not_called()
    comm.barrier.assert_not_called()
    comm.tp_barrier.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("gpus_per_node", [4, 8])
def test_ordinary_split_after_replica_peer_selection(monkeypatch, gpus_per_node):
    """Replay each process's cache independently, including a fabric-only middle TP8."""
    from tensorrt_llm import _ipc_utils
    from tensorrt_llm._torch.distributed import communicator, mnnvl_memory
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport
    from tensorrt_llm.mapping import Mapping

    cls = mnnvl_memory.TpMnnvlMemory
    parent = Mock()
    runtime = Mock()
    monkeypatch.setattr(_ipc_utils, "cudart", runtime)
    monkeypatch.setattr(_ipc_utils, "_raise_if_error", lambda error: None)
    monkeypatch.setattr(ops.MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *args: True))
    monkeypatch.setattr(mnnvl_memory, "mpi_disabled", lambda: False)
    monkeypatch.setattr(mnnvl_memory, "mpi_comm", lambda: parent)
    monkeypatch.setattr(communicator, "mpi_comm", lambda: parent)
    monkeypatch.setattr(communicator.MPIDist, "_validate_world_size", lambda self: None)
    monkeypatch.setattr(communicator.Distributed, "get", staticmethod(communicator.MPIDist))
    monkeypatch.setattr(cls, "comm", None)
    monkeypatch.setattr(cls, "comm_signature", None)
    fabric_ranks = []
    for rank in range(24):
        cls.comm = cls.comm_signature = None
        kwargs = dict(world_size=24, tp_size=8, rank=rank, gpus_per_node=gpus_per_node)
        ordinary = Mapping(pp_size=3, **kwargs)
        replica = Mapping(moe_replica_size=3, **kwargs)
        first = cls.get_comm(ordinary)
        # With four GPUs per host, even the outer TP8s cross nodes.
        runtime.cudaDeviceCanAccessPeer.return_value = (0, int(replica.moe_replica_rank != 1))
        if PeerBuffers._group_transport(replica) == PeerTransport.MNNVL:
            fabric_ranks.append(rank)
            cls.get_comm(replica)
        assert cls.get_comm(ordinary) is first
    assert fabric_ranks == list(range(24) if gpus_per_node == 4 else range(8, 16))
    assert parent.Split.call_count == 24  # Only the initial ordinary lookup on each rank.
