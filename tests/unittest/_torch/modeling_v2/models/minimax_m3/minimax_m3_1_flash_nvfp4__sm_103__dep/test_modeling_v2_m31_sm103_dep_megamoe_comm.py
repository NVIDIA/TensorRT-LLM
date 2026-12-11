# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host-side choices of the MiniMax-M3.1 sm_103 DEP target's MegaMoE kernel, CPU only: which routers take the
one-handshake routing exchange (and which keep the stock protocol), the symmetric regions the exchange adds, the fc1
L2 prefetch spans, and the kernel-name suffix that keys the compiled kernel on them."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        limits,
        megamoe,
        megamoe_comm,
        megamoe_comm_plan,
        megamoe_kernel,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.token_comm import (  # noqa: E402
    TokenCommNonDeterministic,
    _MetadataPushRouter,
)

pytestmark = pytest.mark.cpu_only

# MiniMax-M3.1-Flash at DEP16: 128 routed experts (8 per rank), top-8, up to 176 tokens per rank.
DEP16 = dict(
    world_size=16,
    ranks_per_node=16,
    expert_count=128,
    expert_count_padded=128,
    router_data_cta_count=1,
    router_warps_per_cta=16,
    apply_topk_at_fc1=False,
    fc1_activation_per_token_scale=False,
    adaptive_route_experts=0,
)


def test_the_dep16_router_takes_the_one_handshake_exchange():
    assert megamoe_comm_plan.exchange_v2_decline(**DEP16) is None


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (dict(ranks_per_node=8), "more than one NVLink domain"),
        (dict(router_data_cta_count=2), "2 router data CTAs"),
        (dict(apply_topk_at_fc1=True), "applied at fc1"),
        (dict(fc1_activation_per_token_scale=True), "per-token scales"),
        (dict(adaptive_route_experts=128), "adaptive route"),
        (dict(world_size=2, ranks_per_node=2), "64 experts per rank"),
        (
            dict(world_size=2, ranks_per_node=2, expert_count=64, expert_count_padded=64),
            "helper table",
        ),
        (
            dict(world_size=32, ranks_per_node=32, expert_count=256, expert_count_padded=256),
            "world size 32",
        ),
        (dict(router_warps_per_cta=8), "world size 16"),
    ],
)
def test_other_routers_keep_the_stock_protocol(overrides, reason):
    decline = megamoe_comm_plan.exchange_v2_decline(**{**DEP16, **overrides})
    assert decline is not None and reason in decline


class _Workspace:
    def __init__(self):
        self.regions = {}

    def register(self, name, dtype, shape, **kwargs):
        self.regions[name] = (shape, kwargs.get("buffer_space"), kwargs.get("reset", "data"))


def _router(**overrides):
    router = object.__new__(_MetadataPushRouter)
    fields = dict(DEP16, max_tokens_per_rank=176, topk=8, worst_case_token_count=4096)
    fields.update(overrides)
    router.__dict__.update(fields)
    router.__dict__.pop("router_warps_per_cta")  # a class constant of the router
    return router


def _token_comm(router):
    token_comm = object.__new__(TokenCommNonDeterministic)
    token_comm._router = router
    return token_comm


def test_adopted_router_registers_the_inbox_regions_on_every_rank_alike():
    router = megamoe_comm.adopt_router(_token_comm(_router()))
    assert type(router) is megamoe_comm.DepMetadataPushRouter and router.exchange_v2
    workspace = _Workspace()
    router._register_router_workspace(workspace)
    regions = workspace.regions
    assert regions[router.v2_inbox_counts_region] == ((16 * 8,), "shared", "data")
    assert regions[router.v2_inbox_region] == ((16 * 176 * 8,), "shared", "data")
    # A tail-reset counter like the stock ready counters (the kernel's tail parity clears the next launch's copy).
    assert regions[router.v2_inbox_ready_region] == ((1,), "shared", "tail_reset")
    assert router.sizes_ready_region in regions and router.metadata_ready_region in regions


def test_an_ineligible_router_keeps_the_stock_regions():
    router = megamoe_comm.adopt_router(_token_comm(_router(apply_topk_at_fc1=True)))
    assert router is not None and not router.exchange_v2
    assert "applied at fc1" in router.exchange_v2_decline_reason
    workspace = _Workspace()
    router._register_router_workspace(workspace)
    assert router.v2_inbox_region not in workspace.regions


def test_other_components_keep_their_router():
    other = SimpleNamespace(_router=_router())
    assert megamoe_comm.adopt_router(other) is None
    assert type(other._router) is _MetadataPushRouter


def test_prefix_prefetch_spans_the_first_32_mib_and_the_matching_scales():
    # 8 local experts of intermediate_gateup 3072 x hidden 6144 (NVFP4): 9 MiB of weights each.
    plan = megamoe_comm_plan.l2_prefetch_plan(
        local_experts=8,
        intermediate_gateup=3072,
        hidden=6144,
        budget_bytes=megamoe_comm_plan.l2_prefetch_bytes(limits.MEGAMOE_L2_PREFETCH_MIB),
        mode=limits.MEGAMOE_L2_PREFETCH_MODE,
        chunk=megamoe_comm_plan.l2_prefetch_chunk(limits.MEGAMOE_L2_PREFETCH_CHUNK),
    )
    assert plan.groups == 1 and plan.weight_stride == 0 and plan.chunk == 65536
    assert plan.weight_chunks == (32 << 20) // 65536
    sf_total = 8 * 3072 * (6144 // 16)
    weight_total = 8 * 3072 * 6144 // 2
    assert plan.sf_chunks == sf_total * (32 << 20) // weight_total // 65536
    assert plan.items == plan.weight_chunks + plan.sf_chunks


def test_prefetch_never_exceeds_the_weights():
    plan = megamoe_comm_plan.l2_prefetch_plan(
        local_experts=1,
        intermediate_gateup=256,
        hidden=256,
        budget_bytes=32 << 20,
        mode="prefix",
        chunk=4096,
    )
    assert plan.weight_chunks * plan.chunk <= 256 * 256 // 2


def test_per_expert_prefetch_splits_the_budget():
    plan = megamoe_comm_plan.l2_prefetch_plan(
        local_experts=8,
        intermediate_gateup=3072,
        hidden=6144,
        budget_bytes=32 << 20,
        mode="perexpert",
        chunk=65536,
    )
    assert plan.groups == 8 and plan.weight_stride == 3072 * 6144 // 2
    assert plan.weight_chunks == (32 << 20) // 8 // 65536


@pytest.mark.parametrize("mode, chunk", [("suffix", 65536), ("prefix", 100)])
def test_prefetch_plan_rejects_unknown_modes_and_unaligned_chunks(mode, chunk):
    with pytest.raises(ValueError):
        megamoe_comm_plan.l2_prefetch_plan(
            local_experts=8,
            intermediate_gateup=3072,
            hidden=6144,
            budget_bytes=1 << 20,
            mode=mode,
            chunk=chunk,
        )


def test_kernel_name_keys_both_choices():
    on = megamoe_comm_plan.kernel_name_suffix(32 << 20, "prefix", 65536, True)
    assert on == f"_l2pf{32 << 20}_prefix_c65536_xchgv2"
    assert (
        megamoe_comm_plan.kernel_name_suffix(32 << 20, "prefix", 65536, False)
        == f"_l2pf{32 << 20}_prefix_c65536"
    )
    assert megamoe_comm_plan.kernel_name_suffix(0, "prefix", 65536, False) != on


def test_ladder_refuses_to_run_before_the_kernel_is_installed(monkeypatch):
    monkeypatch.setattr(megamoe_kernel, "kernel_class_installed", lambda: False)
    with pytest.raises(RuntimeError, match="install its MegaMoE kernel"):
        megamoe.apply_rungs([], limits.DepLimits(8, 7, 64, 64))


def test_kernel_class_install_is_idempotent_and_reversible(monkeypatch):
    from tensorrt_llm._torch.moe.kernels import megamoe_kernels

    stock = megamoe_kernels.BlackwellInferenceMegaMoE
    monkeypatch.setattr(megamoe_kernels, "BlackwellInferenceMegaMoE", stock)
    megamoe.install_kernel_class()
    megamoe.install_kernel_class()
    assert megamoe_kernels.BlackwellInferenceMegaMoE is megamoe_kernel.DepBlackwellMegaMoeKernel
    assert megamoe_kernel.kernel_class_installed()
