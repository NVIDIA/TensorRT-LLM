# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host-side decisions of the MiniMax-M3.1 sm_103 DEP ModelCore's MegaMoE kernel and backend, CPU only: which
routers take the one-handshake exchange at 16 and 32 ranks, how the receiver warps share the sources, the fc1 L2
prefetch span, the FC2 k-slices, the launch-bucket ladder, the reserved clusters and the expert placement."""

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.megamoe import (  # noqa: E501
        plan,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only

EXPERTS = 128
# The router pads the expert row to a multiple of 4 (`_MetadataPushRouter.expert_count_padded`).
EXPERTS_PADDED = 128


def _decline(world_size, **overrides):
    layout = dict(
        world_size=world_size,
        ranks_per_node=world_size,
        expert_count=EXPERTS,
        expert_count_padded=EXPERTS_PADDED,
        router_data_cta_count=1,
        router_warps_per_cta=plan.ROUTER_WARPS_PER_CTA,
        apply_topk_at_fc1=False,
        fc1_activation_per_token_scale=False,
        adaptive_route_experts=0,
    )
    layout.update(overrides)
    return plan.exchange_v2_decline(**layout)


@pytest.mark.parametrize("world_size", [16, 32])
def test_the_deployments_take_the_exchange(world_size):
    assert _decline(world_size) is None


@pytest.mark.parametrize(
    "world_size, overrides, reason",
    [
        (8, {}, "world size 8"),
        (16, dict(ranks_per_node=8), "more than one NVLink domain"),
        (16, dict(router_data_cta_count=2), "2 router data CTAs"),
        (16, dict(apply_topk_at_fc1=True), "applied at fc1"),
        (32, dict(fc1_activation_per_token_scale=True), "per-token scales"),
        (32, dict(adaptive_route_experts=EXPERTS), "adaptive route"),
        (16, dict(expert_count=1024, expert_count_padded=1024), "64 experts per rank"),
        (16, dict(expert_count_padded=20), "no 25-column row"),
    ],
    ids=[
        "world8",
        "two_domains",
        "two_data_ctas",
        "fc1_topk",
        "per_token_scale",
        "adaptive",
        "wide",
        "table",
    ],
)
def test_the_exchange_declines_layouts_it_cannot_hold(world_size, overrides, reason):
    assert reason in _decline(world_size, **overrides)


@pytest.mark.parametrize("world_size, rounds", [(16, 1), (32, 2)])
def test_every_source_has_one_receiver_warp_turn(world_size, rounds):
    assert plan.receiver_source_rounds(world_size) == rounds
    served = [
        plan.receiver_round_source(warp, turn)
        for turn in range(rounds)
        for warp in range(plan.ROUTER_WARPS_PER_CTA)
        if plan.receiver_round_source(warp, turn) < world_size
    ]
    assert sorted(served) == list(range(world_size))


@pytest.mark.parametrize("world_size", [16, 32])
def test_l2_prefetch_prefix_stays_within_the_local_fc1_weights(world_size):
    local_experts = EXPERTS // world_size
    gateup, hidden = 2 * 3072, 6144
    budget = plan.l2_prefetch_bytes(plan.L2_PREFETCH_MIB)
    chunk = plan.l2_prefetch_chunk(plan.L2_PREFETCH_CHUNK)
    prefetch = plan.l2_prefetch_plan(
        local_experts=local_experts,
        intermediate_gateup=gateup,
        hidden=hidden,
        budget_bytes=budget,
        mode=plan.L2_PREFETCH_MODE,
        chunk=chunk,
    )
    weight_bytes = local_experts * gateup * hidden // 2
    assert prefetch.groups == 1
    assert prefetch.weight_chunks * chunk <= min(budget, weight_bytes)
    assert prefetch.weight_chunks == min(budget, weight_bytes) // chunk
    assert prefetch.sf_chunks > 0
    assert prefetch.items == prefetch.weight_chunks + prefetch.sf_chunks


@pytest.mark.parametrize(
    "cap, rungs",
    [
        (201, (16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 201)),
        (2048, (16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 256, 1024, 2048)),
    ],
    ids=["dep16_bs24", "uncapped"],
)
def test_megamoe_rungs(cap, rungs):
    assert plan.megamoe_rungs(cap) == rungs


def test_reserved_clusters_round_up_and_keep_half_the_grid():
    assert plan.reserved_clusters(2, 74, 16) == 12
    assert plan.reserved_clusters(1, 148, 32) == 24
    assert plan.reserved_clusters(2, 20, 16) == 10
    assert plan.reserved_clusters(2, 74, 64) == 0


def test_the_16_rank_placement_is_a_permutation_per_moe_layer():
    for layer_idx in range(3, 60):
        order = plan.expert_placement(16, layer_idx, EXPERTS)
        assert order is not None and sorted(order) == list(range(EXPERTS))
        slots = plan.slot_of_expert(order)
        assert all(order[slots[expert]] == expert for expert in range(EXPERTS))


def test_dense_layers_and_32_ranks_keep_the_contiguous_placement():
    assert plan.expert_placement(16, 0, EXPERTS) is None
    assert plan.expert_placement(16, 2, EXPERTS) is None
    assert all(plan.expert_placement(32, layer_idx, EXPERTS) is None for layer_idx in range(60))


def test_kernel_names_differ_by_their_choices():
    names = {
        plan.kernel_name_suffix(
            exchange_v2=True,
            epoch_tail=True,
            fc2_kslice_count=kslices,
            l2_prefetch_bytes_=budget,
            l2_prefetch_mode="prefix",
            l2_prefetch_chunk_=65536,
            reserved_clusters_=reserved,
        )
        for kslices in (0, 12)
        for budget in (0, plan.l2_prefetch_bytes(48))
        for reserved in (0, 12)
    }
    assert len(names) == 8


# The decode tactic: 256x128x256 MMA tiles on CTA pairs, 2x1 clusters, 64-column FC1 epilogue tiles.
_KSLICE_TACTIC = dict(
    mma_tiler_mnk=(256, 128, 256), use_2cta_instrs=True, cluster_m=2, fc1_tile_columns=64
)


def test_fc2_kslices_of_the_decode_tactic():
    slices = plan.fc2_kslices(intermediate_gateup=6144, **_KSLICE_TACTIC)
    assert slices == plan.Fc2KSlices(count=12, tiles_per_slice=4, tiles_last_slice=4)
    # Together the slices count every FC1 tile of a token block: the stock whole-block threshold.
    assert (slices.count - 1) * slices.tiles_per_slice + slices.tiles_last_slice == 6144 // 128
    # 2 * 3200 gate/up columns: 3200 = 12 * 256 + 128, so the last k-tile reads two FC1 tiles.
    slices = plan.fc2_kslices(intermediate_gateup=6400, **_KSLICE_TACTIC)
    assert slices == plan.Fc2KSlices(count=13, tiles_per_slice=4, tiles_last_slice=2)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(fc1_tile_columns=128),  # the FC1 tile is not the epilogue's
        dict(mma_tiler_mnk=(256, 128, 96)),  # a k-tile that splits an FC1 tile
        dict(
            intermediate_gateup=6144 + 2 * 64
        ),  # an out-of-bound FC1 tile in the last cluster tile
        dict(intermediate_gateup=2 * 256 * 33),  # more k-tiles than warp lanes
    ],
)
def test_fc2_kslices_refuse_a_tactic_they_do_not_fit(overrides):
    layout = dict(intermediate_gateup=6144, **_KSLICE_TACTIC)
    layout.update(overrides)
    with pytest.raises(ValueError):
        plan.fc2_kslices(**layout)
