# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe.interface import MoE
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    BaseMoeLoadBalancer,
    MoeLoadBalancer,
    MoeLoadBalancerIterContext,
    get_moe_load_balancer,
    maybe_create_moe_load_balancer,
)
from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb import PerLayerDynamicMoeLoadBalancer
from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb.planner import (
    RebalanceSlotSchedulerGroup,
)
from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb.registry import (
    PER_LAYER_DYNAMIC_PLANNERS,
)
from tensorrt_llm._torch.moe.kernels.megamoe_scheduler import CudaSchedulerConfig
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.context import enable_parent_moe_graph

pytestmark = pytest.mark.cpu_only


def test_k31_eplb_scheduler_expert_bound():
    args = dict(ep_size=16, extra_slots_per_rank=8, max_tokens_per_rank=8192, topk=16)
    config = CudaSchedulerConfig(logical_expert_count=1024, **args)
    assert config.home_experts_per_rank == 64
    assert config.local_physical_slot_count == 72
    with pytest.raises(ValueError, match="logical_expert_count"):
        CudaSchedulerConfig(logical_expert_count=1040, **args)
    # Plan and route-prefix broadcast fields stay bounded at 384 (not 1024).
    with pytest.raises(ValueError, match="384"):
        CudaSchedulerConfig(
            logical_expert_count=1024,
            ep_size=16,
            extra_slots_per_rank=25,
            max_tokens_per_rank=8192,
            topk=16,
        )


class _Config:
    helper_slot_mode: str
    mode = "per_layer_dynamic"
    num_slots = 24
    auxiliary_sms = 8

    def setup(self, ep_rank, ep_size):
        self.ep_rank = ep_rank
        self.ep_size = ep_size

    def validate_expert_capacity(self, num_experts):
        if self.num_slots <= num_experts:
            raise ValueError("num_slots must exceed num_experts")


class _StandardConfig:
    mode = "standard"
    layer_updates_per_iter = 0

    def setup(self, ep_rank, ep_size):
        raise AssertionError("unsupported standard EPLB must remain disabled")


class _Arena:
    home_experts = 4
    helper_slots = 2

    def __init__(self, bundle="bundle"):
        self.bundle = bundle
        self.flags = torch.empty(4, dtype=torch.uint64)
        self.generation = 0
        self.provider = SimpleNamespace(pool=None)

    def publish_ready_generation(self, generation):
        self.generation = generation

    def terminal_flags_tensor(self):
        return self.flags

    def assert_identity(self):
        pass


class _Backend:
    def __init__(self):
        self.tactic_autotune = False
        self.mapping = SimpleNamespace(local_rank=0)
        self.ep_process_group = object()
        self.max_tokens_per_rank_capacity = 256
        self.layer_idx = 9


class _Group:
    home_experts = 4
    helper_slots = 2

    def __init__(self):
        self.wait_calls = 0
        self.helper_wait_calls = []
        self.finish_calls = []
        self.events = []
        self.forget_calls = 0

    def plan(self, routes, *, defer_wait):
        assert defer_wait
        self.events.append("plan")
        return routes + 4, 7

    def plan_schedule(self, routes):
        self.events.append("schedule")
        return routes

    def plan_finish(self, part, *, defer_wait):
        assert defer_wait
        self.events.append("finish")
        return part + 4, 7

    def discard_plan(self, part):
        self.events.append("discard")

    def wait_for_routes(self):
        self.wait_calls += 1

    def wait_for_helper_weights(self, generation):
        self.helper_wait_calls.append(generation)

    def finish(self, completion_event=None):
        self.finish_calls.append(completion_event)

    def forget_helper_residency(self):
        self.forget_calls += 1

    def close(self):
        pass


def _manager():
    return PerLayerDynamicMoeLoadBalancer(
        ep_rank=0,
        ep_size=4,
        config=_Config(),
    )


def _allocate_arena(layer, monkeypatch, arena):
    """Allocate ``arena`` through the layer handle, as the quant method does."""
    from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb import arena as arena_module

    monkeypatch.setattr(layer.manager, "get_ep_comm", lambda process_group: object())
    monkeypatch.setattr(layer.manager, "create_arena_provider", lambda: object())
    monkeypatch.setattr(arena_module, "allocate_rebalance_arena", MagicMock(return_value=arena))
    return layer.allocate_arena(
        bundle=arena.bundle,
        ep_process_group=object(),
        mapping=object(),
        device=0,
        layer_idx=layer.layer_idx,
    )


def test_layer_capacity_uses_configured_compute_slots():
    manager = _manager()
    with pytest.raises(ValueError, match="configured local slot count"):
        manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=4)


def test_layer_produces_and_finishes_replica_plan():
    manager = _manager()
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    arena = _Arena()
    group = _Group()
    layer.bind_runtime(arena=arena, scheduler_group=group)

    logical = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    physical = layer.route(logical)
    plan = layer.require_replica_plan()

    torch.testing.assert_close(physical, logical + 4)
    assert plan.resident_experts_per_rank == 4
    assert plan.compute_slots_per_rank == 6
    assert plan.helper_slots_per_rank == 2
    assert plan.ready_generation == arena.generation == 7
    assert plan.ready_flags is arena.flags
    assert plan.reserved_sms == 8
    plan.wait_for_routes()
    assert group.wait_calls == 1
    plan.wait_for_helper_weights()
    assert group.helper_wait_calls == [7]

    layer.finish_replica_plan(plan)
    assert group.finish_calls == [None]
    assert layer.replica_plan is None


def test_post_moe_hook_releases_the_chunk_plan():
    manager = _manager()
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    group = _Group()
    layer.bind_runtime(arena=_Arena(), scheduler_group=group)

    layer.route(torch.tensor([[0, 1]], dtype=torch.int32))
    layer.start_set_cpu_stage()

    assert group.wait_calls == 1
    assert group.finish_calls == [None]
    assert layer.replica_plan is None


def test_overlap_fn_runs_between_schedule_and_plan_finish():
    manager = _manager()
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    arena = _Arena()
    group = _Group()
    layer.bind_runtime(arena=arena, scheduler_group=group)

    logical = torch.tensor([[0, 1]], dtype=torch.int32)
    physical = layer.route(logical, overlap_fn=lambda: group.events.append("overlap"))
    torch.testing.assert_close(physical, logical + 4)
    assert group.events == ["schedule", "overlap", "finish"]
    layer.finish_replica_plan()


def test_overlap_fn_failure_discards_generation_and_adds_context():
    manager = _manager()
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    group = _Group()
    layer.bind_runtime(arena=_Arena(), scheduler_group=group)

    def fail():
        raise RuntimeError("shared expert failed")

    with pytest.raises(RuntimeError, match="shared expert failed") as caught:
        layer.route(torch.tensor([[0, 1]], dtype=torch.int32), overlap_fn=fail)
    assert group.events == ["schedule", "discard"]
    assert "safely released" in caught.value.__notes__[0]
    assert layer.replica_plan is None


def test_load_balancer_overlap_is_consumed_once_and_always_cleared():
    calls = []

    class _Layer:
        produces_replica_plan = True

        def route(self, routes, offset_by_ep_rank, *, overlap_fn=None):
            calls.append(overlap_fn)
            return routes

    moe = SimpleNamespace(layer_load_balancer=_Layer(), _load_balancer_overlap_fn=None)
    routes = torch.tensor([[0, 1]], dtype=torch.int32)

    def overlap():
        pass

    with MoE.load_balancer_overlap(moe, overlap):
        MoE._load_balancer_route(moe, routes, False)
        MoE._load_balancer_route(moe, routes, False)
    assert calls == [overlap, None]
    assert moe._load_balancer_overlap_fn is None

    with pytest.raises(RuntimeError, match="routed path failed"):
        with MoE.load_balancer_overlap(moe, overlap):
            raise RuntimeError("routed path failed")
    assert moe._load_balancer_overlap_fn is None

    with pytest.raises(TypeError, match="overlap_fn must be callable"):
        with MoE.load_balancer_overlap(moe, None):
            pass
    assert MoE._load_balancer_uses_replica_plan(moe)


def test_load_balancer_overlap_opens_the_parent_moe_graph():
    events = []

    class _Layer:
        produces_replica_plan = True

        @contextmanager
        def use_parent_moe_graph(self):
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

    moe = SimpleNamespace(layer_load_balancer=_Layer(), _load_balancer_overlap_fn=None)

    with MoE.load_balancer_overlap(moe, lambda: None):
        events.append("eager")
    with enable_parent_moe_graph(), MoE.load_balancer_overlap(moe, lambda: None):
        events.append("graph")
    assert events == ["eager", "enter", "graph", "exit"]


def test_route_rejects_a_parent_graph_forward_outside_the_overlap_scope():
    manager = _manager()
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    group = _Group()
    layer.bind_runtime(arena=_Arena(), scheduler_group=group)

    with enable_parent_moe_graph(), pytest.raises(ValueError, match="load_balancer_overlap"):
        layer.route(torch.tensor([[0, 1]], dtype=torch.int32), True)
    assert group.events == []
    assert layer.replica_plan is None


def test_layer_disables_standard_host_migration_and_checks_geometry():
    manager = _manager()
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    assert not layer.is_dynamic_routing()
    assert not layer.need_load_shared_weights()
    assert layer.get_load_expert_ids() == [0, 1, 2, 3]
    assert layer.get_local_statistic_tensor() is None
    layer.set_initial_weight_assignments(range(16))
    with pytest.raises(ValueError, match="custom initial_global_assignments"):
        layer.set_initial_weight_assignments([0])
    with pytest.raises(ValueError, match="arena H/S geometry"):
        layer.bind_runtime(
            arena=SimpleNamespace(home_experts=5, helper_slots=1),
            scheduler_group=_Group(),
        )


def _patch_halo_q_builder(monkeypatch: pytest.MonkeyPatch, builder: MagicMock) -> None:
    """Replace HALO-Q's group builder in the registry that a new manager reads."""
    spec = dataclasses.replace(PER_LAYER_DYNAMIC_PLANNERS["halo_q"], build_group=builder)
    monkeypatch.setitem(PER_LAYER_DYNAMIC_PLANNERS, "halo_q", spec)


def test_bind_backend_is_idempotent_before_scheduler_construction(
    monkeypatch: pytest.MonkeyPatch,
):
    group = _Group()
    builder = MagicMock(return_value=group)
    _patch_halo_q_builder(monkeypatch, builder)

    manager = _manager()
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    arena = _Arena()
    assert _allocate_arena(layer, monkeypatch, arena) is arena
    backend = _Backend()

    layer.bind_backend(backend)
    layer.bind_backend(backend)

    # The group is built from the layer's geometry, the manager's resources and
    # the backend's public facts; layer_idx stays the backend's model index.
    builder.assert_called_once_with(
        arena=arena,
        manager=manager,
        mapping=backend.mapping,
        ep_process_group=backend.ep_process_group,
        home_experts=4,
        helper_slots=2,
        topk=2,
        max_tokens_per_rank=256,
        layer_idx=9,
    )
    assert layer._arena is arena
    assert layer._scheduler_group is group
    # The second bind, as a standard load makes, calls the group's residency reset.
    assert group.forget_calls == 1


def test_halo_q_group_declares_a_no_op_helper_residency_reset() -> None:
    """HALO-Q's group has the reset that the layer handle calls on a rebind, and it does nothing."""
    group = object.__new__(RebalanceSlotSchedulerGroup)
    assert group.forget_helper_residency() is None
    assert vars(group) == {}


def test_bind_backend_requires_the_layer_arena_and_rejects_another_backend(
    monkeypatch: pytest.MonkeyPatch,
):
    builder = MagicMock(return_value=_Group())
    _patch_halo_q_builder(monkeypatch, builder)

    manager = _manager()
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    backend = _Backend()
    with pytest.raises(RuntimeError, match="no live-weight arena"):
        layer.bind_backend(backend)

    arena = _Arena()
    _allocate_arena(layer, monkeypatch, arena)
    # The runtime binds only the arena this handle allocated.
    with pytest.raises(RuntimeError, match="did not allocate"):
        layer.bind_runtime(arena=_Arena(), scheduler_group=_Group())
    layer.bind_backend(backend)

    with pytest.raises(RuntimeError, match="different backend"):
        layer.bind_backend(_Backend())
    builder.assert_called_once()
    assert layer.live_weight_arena is arena


def test_iteration_context_reuses_common_lifecycle():
    manager = _manager()
    with manager:
        assert get_moe_load_balancer() is manager
        with MoeLoadBalancerIterContext(manager, True, True):
            assert manager.in_iter
        assert not manager.in_iter
        assert manager.iter_id == 1
    assert get_moe_load_balancer() is None


def test_iteration_context_releases_the_plan_of_a_failed_forward():
    manager = _manager()
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    group = _Group()
    layer.bind_runtime(arena=_Arena(), scheduler_group=group)

    with pytest.raises(RuntimeError, match="MoE kernel failed"):
        with MoeLoadBalancerIterContext(manager, True, True):
            layer.route(torch.tensor([[0, 1]], dtype=torch.int32))
            raise RuntimeError("MoE kernel failed")

    assert group.finish_calls == [None]
    assert layer.replica_plan is None
    assert not manager.in_iter
    assert manager.iter_id == 1


def test_model_owned_shutdown():
    manager = _manager()
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    arena = _Arena()
    pool = MagicMock()
    pool.close_collectively.return_value = True
    arena.provider.pool = pool
    manager._rebalance_shared_slot_pools[("test",)] = pool
    manager._rebalance_shared_slot_pool_order.append(pool)
    layer.bind_runtime(arena=arena, scheduler_group=_Group())

    assert manager.shutdown()
    pool.close_collectively.assert_called_once_with(local_safe=True)
    assert manager.is_shutdown


def test_ep_communicator_is_model_owned(monkeypatch):
    from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb import arena as arena_module

    creations = []

    class Comm:
        def __init__(self, process_group):
            self.process_group = process_group
            self.validations = []
            creations.append(self)

        def validate_geometry(self, *, expected_rank, expected_world):
            self.validations.append((expected_rank, expected_world))

    monkeypatch.setattr(arena_module, "_EpComm", Comm)
    manager = _manager()
    process_group = object()

    first = manager.get_ep_comm(process_group)
    second = manager.get_ep_comm(process_group)

    assert first is second
    assert len(creations) == 1
    assert first.validations == [(0, 4), (0, 4)]
    with pytest.raises(RuntimeError, match="cannot span EP ProcessGroups"):
        manager.get_ep_comm(object())


def test_layer_allocates_arena_from_model_owned_resources(monkeypatch):
    from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb import arena as arena_module

    manager = _manager()
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    order = []
    process_group, comm, provider, bundle, mapping = (object() for _ in range(5))
    arena = SimpleNamespace(bundle=bundle)

    def get_ep_comm(group):
        assert group is process_group
        order.append("ep_comm")
        return comm

    def create_arena_provider():
        order.append("provider")
        return provider

    monkeypatch.setattr(manager, "get_ep_comm", get_ep_comm)
    monkeypatch.setattr(manager, "create_arena_provider", create_arena_provider)
    allocate = MagicMock(return_value=arena)
    monkeypatch.setattr(arena_module, "allocate_rebalance_arena", allocate)
    kwargs = dict(ep_process_group=process_group, mapping=mapping, device=1, layer_idx=7)

    allocated = layer.allocate_arena(bundle=bundle, **kwargs)

    assert allocated is arena
    assert layer.live_weight_arena is arena
    assert order == ["ep_comm", "provider"]
    allocate.assert_called_once_with(
        home_experts=4,
        helper_slots=2,
        bundle=bundle,
        ep_comm=comm,
        mapping=mapping,
        provider=provider,
        device=1,
        layer_idx=7,
    )

    # Allocation happens once per layer; only the same plane spec gets the arena back.
    assert layer.allocate_arena(bundle=bundle, **kwargs) is arena
    with pytest.raises(RuntimeError, match="different live-weight plane spec"):
        layer.allocate_arena(bundle=object(), **kwargs)
    allocate.assert_called_once()
    assert order == ["ep_comm", "provider"]


@pytest.mark.parametrize(
    ("helper_slot_mode", "per_layer_sets"),
    [(None, False), ("per_layer_resident", True), ("shared_banks", False)],
)
def test_helper_slot_mode_selects_helper_residency(helper_slot_mode, per_layer_sets):
    config = _Config()
    if helper_slot_mode is not None:
        config.helper_slot_mode = helper_slot_mode
    manager = PerLayerDynamicMoeLoadBalancer(ep_rank=0, ep_size=4, config=config)

    assert manager.helper_residency is per_layer_sets
    provider = manager.create_arena_provider()
    assert provider._per_layer_helper_sets is per_layer_sets


def test_helper_slot_mode_rejects_unknown_mode():
    config = _Config()
    config.helper_slot_mode = "private"
    with pytest.raises(ValueError, match="helper_slot_mode"):
        PerLayerDynamicMoeLoadBalancer(ep_rank=0, ep_size=4, config=config)


def test_scheduler_spin_bound_follows_the_warmup_guard_until_shutdown(monkeypatch):
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.moe.fused_moe import moe_comm_timeout_guard

    guard = moe_comm_timeout_guard.MoECommTimeoutGuard(environ={}, is_capturing=lambda: False)
    monkeypatch.setattr(moe_comm_timeout_guard, "_DEFAULT_GUARD", guard)
    # The real AutoTuner reads the CUDA device name; this test runs without a GPU.
    tuner = SimpleNamespace(is_tuning_mode=False)
    monkeypatch.setattr(AutoTuner, "get", lambda: tuner)
    manager = _manager()

    bound = manager.get_scheduler_spin_bound()

    assert manager.get_scheduler_spin_bound() is bound
    assert bound.cycles() == 300 * 2_000_000_000
    tuner.is_tuning_mode = True
    assert bound.cycles() == 1800 * 2_000_000_000
    tuner.is_tuning_mode = False
    guard.set_warmup(True)
    assert bound.cycles() == 1800 * 2_000_000_000
    guard.set_warmup(False)
    assert bound.cycles() == 300 * 2_000_000_000
    assert manager.shutdown()
    guard.set_warmup(True)
    # A released bound no longer follows the guard.
    assert bound.cycles() == 300 * 2_000_000_000


def test_per_layer_dynamic_manager_shares_the_base_lifecycle_only():
    manager = _manager()
    assert isinstance(manager, BaseMoeLoadBalancer)
    assert not isinstance(manager, MoeLoadBalancer)
    assert manager.is_dynamic_routing()
    assert repr(manager) == (
        "PerLayerDynamicMoeLoadBalancer(ep_rank=0, ep_size=4, num_slots=24, auxiliary_sms=8, "
        "planner=halo_q)"
    )
    layer = manager.add_layer(expert_count=16, top_k=2, slot_count_per_rank=6)
    assert layer.produces_replica_plan


@pytest.mark.parametrize(
    "architecture",
    ["DeepseekV4ForCausalLM", "KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration"],
)
def test_factory_selects_per_layer_dynamic_manager(architecture):
    mapping = SimpleNamespace(
        moe_ep_rank=0,
        moe_ep_size=4,
        moe_tp_size=1,
        moe_cluster_size=1,
    )
    config = _Config()
    model_config = SimpleNamespace(
        mapping=mapping,
        pretrained_config=SimpleNamespace(architectures=[architecture]),
        moe_load_balancer=config,
    )

    with maybe_create_moe_load_balancer(model_config, mapping) as manager:
        assert isinstance(manager, PerLayerDynamicMoeLoadBalancer)
        assert config.ep_rank == 0
        assert config.ep_size == 4


@pytest.mark.parametrize(
    "architecture, ep_size, cluster_size, moe_tp_size, message",
    [
        ("UnsupportedForCausalLM", 4, 1, 1, "does not support model architecture"),
        ("DeepseekV4ForCausalLM", 1, 1, 1, "requires expert parallelism"),
        ("DeepseekV4ForCausalLM", 4, 2, 1, "incompatible with smart routing"),
        ("KimiK31ForConditionalGeneration", 4, 1, 2, "requires moe_tp_size 1"),
    ],
)
def test_per_layer_dynamic_factory_fails_fast_for_unsupported_topology(
    architecture, ep_size, cluster_size, moe_tp_size, message
):
    mapping = SimpleNamespace(
        moe_ep_rank=0,
        moe_ep_size=ep_size,
        moe_tp_size=moe_tp_size,
        moe_cluster_size=cluster_size,
    )
    model_config = SimpleNamespace(
        mapping=mapping,
        pretrained_config=SimpleNamespace(architectures=[architecture]),
        moe_load_balancer=_Config(),
    )

    with pytest.raises(ValueError, match=message):
        maybe_create_moe_load_balancer(model_config, mapping)


@pytest.mark.parametrize(
    "architecture, ep_size, cluster_size",
    [
        ("UnsupportedForCausalLM", 4, 1),
        ("DeepseekV4ForCausalLM", 1, 1),
        ("DeepseekV4ForCausalLM", 4, 2),
    ],
)
def test_standard_factory_keeps_unsupported_topology_disabled(architecture, ep_size, cluster_size):
    mapping = SimpleNamespace(
        moe_ep_rank=0,
        moe_ep_size=ep_size,
        moe_cluster_size=cluster_size,
    )
    model_config = SimpleNamespace(
        mapping=mapping,
        pretrained_config=SimpleNamespace(architectures=[architecture]),
        moe_load_balancer=_StandardConfig(),
    )

    with maybe_create_moe_load_balancer(model_config, mapping) as manager:
        assert manager is None


def test_k31_eligibility_scoped_to_per_layer_dynamic_and_moe_tp_unified():
    from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import moe_load_balancer_mode

    mapping_ep4 = SimpleNamespace(
        world_size=4, moe_ep_rank=0, moe_ep_size=4, moe_tp_size=1, moe_cluster_size=1
    )
    mapping_tp2 = SimpleNamespace(
        world_size=8, moe_ep_rank=0, moe_ep_size=4, moe_tp_size=2, moe_cluster_size=1
    )

    # Standard static/online stay disabled for KimiK31; warmup_placement raises ValueError.
    for updates in (0, 1):
        std_cfg = SimpleNamespace(
            mode="standard", layer_updates_per_iter=updates, warmup_placement=None
        )
        mc = SimpleNamespace(
            mapping=mapping_ep4,
            pretrained_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"]),
            moe_load_balancer=std_cfg,
        )
        assert moe_load_balancer_mode(mc, mapping_ep4) is None
        with maybe_create_moe_load_balancer(mc, mapping_ep4) as mgr:
            assert mgr is None

    warmup_cfg = SimpleNamespace(
        mode="standard", layer_updates_per_iter=0, warmup_placement=object()
    )
    mc_warmup = SimpleNamespace(
        mapping=mapping_ep4,
        pretrained_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"]),
        moe_load_balancer=warmup_cfg,
    )
    with pytest.raises(ValueError, match="warmup placement does not support model architecture"):
        maybe_create_moe_load_balancer(mc_warmup, mapping_ep4)

    # Resolver and factory agree on rejecting moe_tp_size != 1 under per_layer_dynamic.
    mc_tp2 = SimpleNamespace(
        mapping=mapping_tp2,
        pretrained_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"]),
        moe_load_balancer=_Config(),
    )
    assert moe_load_balancer_mode(mc_tp2, mapping_tp2) is None
    with pytest.raises(ValueError, match="requires moe_tp_size 1"):
        maybe_create_moe_load_balancer(mc_tp2, mapping_tp2)


def test_wait_for_helper_weights_uses_generation_for_halo_q_and_one_for_halo_r():
    from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb.planner import (
        RebalanceSlotSchedulerGroup,
    )

    for planner_name, expected_target in (("HALO-Q", 2), ("HALO-R", 1)):
        waits = []
        group = object.__new__(RebalanceSlotSchedulerGroup)
        group.is_capturing_parent_graph = False
        group._generation = 2
        group.planner_name = planner_name
        group._ready_wait_generation = 0
        group._closed = False
        group._route_wait_generation = 2
        group._execution_stream_handle = 12
        group._ready_flags_ptr = 1000
        group.ep_size = 2
        group._wait_value_geq = 0
        group._cuda_success = 0
        group._check_owner = lambda: None
        group._driver = SimpleNamespace(
            cuStreamWaitValue64=lambda s, ptr, val, mode: waits.append((s, ptr, val)) or (0,)
        )
        group.wait_for_helper_weights(2)
        assert waits == [(12, 1000, expected_target), (12, 1008, expected_target)]
        group.wait_for_helper_weights(2)
        assert len(waits) == 2


def test_live_weight_bundle_alignment_and_scalar_validation():
    from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb.live_planes import (
        bind_live_weight_planes,
        live_weight_bundle,
    )

    # 272-byte row: plane base is 256B-aligned while per-slot stride is 16B-aligned.
    w_272 = torch.zeros((4, 17, 16), dtype=torch.uint8)
    alpha_f32 = torch.zeros((4,), dtype=torch.float32)
    bundle = live_weight_bundle([("w", w_272), ("a", alpha_f32)], hidden=32, intermediate=16)
    assert bundle.planes[0].alignment == 256
    assert bundle.planes[0].storage.pointer_alignment == 16
    assert bundle.planes[0].nbytes == 272
    assert bundle.planes[1].alignment == 4
    assert bundle.planes[1].storage.pointer_alignment == 4

    # 1-byte and 2-byte scalar planes fail native TMA alignment and must be rejected.
    for bad_dtype in (torch.uint8, torch.float16):
        with pytest.raises(ValueError, match="multiple of 4 bytes"):
            live_weight_bundle(
                [("s", torch.zeros((4,), dtype=bad_dtype))], hidden=32, intermediate=16
            )

    with pytest.raises(ValueError, match="expected 4"):
        live_weight_bundle(
            [("w1", w_272), ("w2", torch.zeros((2, 16, 16), dtype=torch.uint8))],
            hidden=32,
            intermediate=16,
        )

    bad_mod = SimpleNamespace(
        layer_load_balancer=SimpleNamespace(resident_experts_per_rank=4),
        expert_size_per_partition=4,
        w=w_272,
    )
    with pytest.raises(TypeError, match="CUDA tensor"):
        bind_live_weight_planes(bad_mod, ["w"], hidden=32, intermediate=16)


def test_moe_ep_process_group_in_initialization(monkeypatch):
    from tensorrt_llm._torch.distributed import initialization as init_mod

    bootstrapped = []
    state = {"initialized": True}
    fake_dist = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: state["initialized"],
        get_world_size=lambda: 8,
        group=SimpleNamespace(WORLD="WORLD_PG"),
    )
    monkeypatch.setattr(init_mod, "dist", fake_dist)
    monkeypatch.setattr(
        init_mod,
        "ensure_cutedsl_torch_distributed",
        lambda ep_size: (bootstrapped.append(ep_size), state.__setitem__("initialized", True)),
    )

    # Already-initialized subgroup resolves directly without bootstrapping.
    sub = SimpleNamespace(world_size=8, moe_ep_size=4, moe_ep_group_pg="SUB_EP")
    assert init_mod.moe_ep_process_group(sub) == "SUB_EP"
    assert bootstrapped == []

    # Pure EP with moe_ep_group_pg=None falls back to WORLD.
    full_none = SimpleNamespace(world_size=8, moe_ep_size=8, moe_ep_group_pg=None)
    assert init_mod.moe_ep_process_group(full_none) == "WORLD_PG"

    # Strict EP subset without a subgroup raises clearly.
    bad_sub = SimpleNamespace(world_size=8, moe_ep_size=4, moe_ep_group_pg=None)
    with pytest.raises(RuntimeError, match="strict subset of the world"):
        init_mod.moe_ep_process_group(bad_sub)

    # Uninitialized MPI worker bootstraps via ensure_cutedsl_torch_distributed(moe_ep_size).
    state["initialized"] = False
    assert init_mod.moe_ep_process_group(full_none) == "WORLD_PG"
    assert bootstrapped == [8]


def test_pick_rendezvous_host_ignores_caret_exclusion_and_link_local(monkeypatch):
    from tensorrt_llm._torch.distributed import initialization as init_mod

    ifaddrs = {
        "lo": "127.0.0.1",
        "docker0": "172.17.0.1",
        "eth0": "10.0.0.42",
        "ll0": "169.254.1.2",
    }
    monkeypatch.setattr(init_mod, "_ipv4_of_interface", ifaddrs.get)
    monkeypatch.setattr(init_mod.socket, "gethostbyname", lambda _h: "10.0.0.99")
    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)

    # '^lo,docker0' is an exclusion list and must never select docker0.
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "^lo,docker0")
    assert init_mod._pick_rendezvous_host() == "10.0.0.99"

    # Link-local interfaces are skipped; explicit '=eth0' include is selected.
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "ll0,=eth0")
    assert init_mod._pick_rendezvous_host() == "10.0.0.42"


def test_communication_factory_disallows_deepep_under_per_layer_dynamic(monkeypatch):
    from tensorrt_llm._torch.moe.fused_moe.communication import communication_factory as cf
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(
        world_size=4,
        rank=0,
        tp_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    mc = SimpleNamespace(
        mapping=mapping,
        moe_load_balancer=_Config(),
        moe_config=SimpleNamespace(backend="CUTEDSL"),
        torch_dtype=torch.bfloat16,
        quant_config=None,
        max_num_tokens=1024,
        moe_max_num_tokens=1024,
        use_cuda_graph=False,
        use_low_precision_moe_combine=False,
        pretrained_config=SimpleNamespace(hidden_size=512),
    )

    for forced in ("DEEPEP", "DEEPEPLOWLATENCY"):
        monkeypatch.setenv("TRTLLM_FORCE_COMM_METHOD", forced)
        with pytest.raises(ValueError, match="does not support per-layer dynamic EPLB"):
            cf.CommunicationFactory.create_strategy(
                mc, num_experts=16, num_slots=24, top_k=2, expert_size_per_partition=4
            )

    # Auto selection skips DeepEP even when DeepEP reports platform support.
    monkeypatch.delenv("TRTLLM_FORCE_COMM_METHOD", raising=False)
    monkeypatch.setenv("TRTLLM_CAN_USE_DEEP_EP", "1")
    monkeypatch.setattr(cf.NVLinkOneSided, "is_platform_supported", classmethod(lambda cls: False))
    monkeypatch.setattr(cf.NVLinkTwoSided, "is_platform_supported", classmethod(lambda cls: False))
    monkeypatch.setattr(cf, "is_nccl_ep_installed", lambda: False)
    monkeypatch.setattr(cf.NcclEP, "is_platform_supported", classmethod(lambda cls: False))
    monkeypatch.setattr(cf.DeepEP, "is_platform_supported", classmethod(lambda cls: True))
    monkeypatch.setattr(cf.DeepEPLowLatency, "is_platform_supported", classmethod(lambda cls: True))
    monkeypatch.setattr(cf.AllGatherReduceScatter, "__init__", lambda self, *a, **kw: None)
    strategy = cf.CommunicationFactory.create_strategy(
        mc, num_experts=16, num_slots=24, top_k=2, expert_size_per_partition=4
    )
    assert isinstance(strategy, cf.AllGatherReduceScatter)
