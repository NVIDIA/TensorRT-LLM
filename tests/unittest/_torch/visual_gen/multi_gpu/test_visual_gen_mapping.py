# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for VisualGenMapping — the unified multi-dimensional communicator mesh.

Single-GPU tests run without dist. Multi-GPU tests run on the NCCL rank pool.
"""

import os
from typing import Literal
from unittest.mock import Mock

os.environ["TLLM_DISABLE_MPI"] = "1"

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping

from ._worker_pool import run_distributed


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mpi_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)


# =============================================================================
# Helpers for multi-GPU tests
# =============================================================================


def _run_multi_gpu(world_size, test_fn):
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs, have {torch.cuda.device_count()}")
    run_distributed(world_size, test_fn, preload=("tensorrt_llm",))


# =============================================================================
# Single-GPU tests (no dist required)
# =============================================================================


@pytest.mark.cpu_only
class TestConstruction:
    @pytest.mark.parametrize("enabled", [False, True])
    def test_tp_control_group_precedes_vae_and_is_reused(
        self, monkeypatch: pytest.MonkeyPatch, enabled: bool
    ) -> None:
        group, control = object(), object()
        events = []
        monkeypatch.setattr(VisualGenMapping, "_tp_control_groups", {})
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(VisualGenMapping, "setup_communicators", lambda self: None)
        monkeypatch.setattr(VisualGenMapping, "build_mesh", lambda self: None)
        monkeypatch.setattr(VisualGenMapping, "tp_group_pg", property(lambda self: group))
        monkeypatch.setattr(dist, "get_process_group_ranks", lambda pg: [2, 3])

        def create(**kwargs):
            assert kwargs["ranks"] == [2, 3]
            assert kwargs["backend"] == "gloo"
            assert kwargs["use_local_synchronization"] is True
            events.append("control")
            return control

        def vae(self):
            assert self.tp_control_group is (control if enabled else None)
            events.append("vae")

        monkeypatch.setattr(dist, "new_group", create)
        monkeypatch.setattr(VisualGenMapping, "_build_vae_group", vae)
        for _ in range(2):
            mapping = VisualGenMapping(
                world_size=4,
                rank=2,
                cfg_size=2,
                tp_size=2,
                parallel_vae_size=4,
                enable_tp_control_group=enabled,
            )
            assert mapping.tp_control_group is (control if enabled else None)
        assert events == (["control", "vae", "vae"] if enabled else ["vae", "vae"])

    @pytest.mark.parametrize(
        "layout,gather,reduce_scatter,expected",
        [
            (None, "nccl", "nccl", False),
            ("token_sharded", "nccl", "nccl", False),
            ("token_sharded", "auto", "nccl", True),
            ("token_sharded", "copy_engine", "nccl", True),
            ("token_sharded", "nccl", "auto", True),
            ("token_sharded", "nccl", "copy_engine", True),
        ],
    )
    def test_loader_requests_control_group_only_for_ce(
        self,
        monkeypatch: pytest.MonkeyPatch,
        layout: Literal["replicated", "token_sharded"] | None,
        gather: Literal["nccl", "auto", "copy_engine"],
        reduce_scatter: Literal["nccl", "auto", "copy_engine"],
        expected: bool,
    ) -> None:
        from tensorrt_llm._torch.visual_gen import pipeline_loader
        from tensorrt_llm.visual_gen.args import ParallelConfig, VisualGenArgs

        loader = pipeline_loader.PipelineLoader(
            VisualGenArgs(
                model="dummy",
                parallel_config=ParallelConfig(
                    tp_size=2,
                    tp_layout=layout,
                    tp_gather_mode=gather,
                    tp_reduce_scatter_mode=reduce_scatter,
                ),
            )
        )
        mapping = Mock()
        monkeypatch.setattr(pipeline_loader, "VisualGenMapping", mapping)
        config = pipeline_loader.DiffusionPipelineConfig()
        loader._setup_visual_gen_mapping(config)
        assert mapping.call_args.kwargs["enable_tp_control_group"] is expected
        assert config.visual_gen_mapping is mapping.return_value

    def test_single_gpu_defaults(self):
        vgm = VisualGenMapping(world_size=1, rank=0)
        assert vgm.world_size == 1
        assert vgm.cfg_size == 1
        assert vgm.tp_size == 1
        assert vgm.cp_size == 1
        assert vgm.ulysses_size == 1
        assert vgm.parallel_vae_size == 1
        assert vgm.vae_ranks == [0]
        assert vgm.vae_group is None
        assert vgm.vae_adj_groups == []

    def test_stores_sizes(self):
        vgm = VisualGenMapping(
            world_size=8,
            rank=0,
            cfg_size=2,
            tp_size=2,
            ulysses_size=2,
        )
        assert vgm.cfg_size == 2
        assert vgm.tp_size == 2
        assert vgm.cp_size == 1
        assert vgm.ulysses_size == 2
        assert vgm.world_size == 8

    def test_stores_parallel_vae_ranks(self):
        vgm = VisualGenMapping(
            world_size=4,
            rank=0,
            ulysses_size=4,
            parallel_vae_size=2,
        )
        assert vgm.parallel_vae_size == 2
        assert vgm.vae_ranks == [0, 1]
        assert vgm.vae_group is None
        assert vgm.vae_adj_groups == []

    def test_stores_attn2d_sizes(self):
        vgm = VisualGenMapping(
            world_size=4,
            rank=0,
            attn2d_row_size=2,
            attn2d_col_size=2,
        )
        assert vgm.attn2d_row_size == 2
        assert vgm.attn2d_col_size == 2
        assert vgm.cp_size == 4

    def test_product_mismatch_raises(self):
        with pytest.raises(ValueError, match="!= world_size"):
            VisualGenMapping(world_size=4, rank=0, cfg_size=2, ulysses_size=3)

    def test_parallel_vae_size_cannot_exceed_world_size(self):
        with pytest.raises(ValueError, match="cannot exceed world_size"):
            VisualGenMapping(world_size=1, rank=0, parallel_vae_size=2)

    def test_internal_dim_order(self):
        vgm = VisualGenMapping(world_size=1, rank=0)
        assert vgm._dim_names == ("cfg", "tp", "cp", "ulysses")

    def test_attn2d_mesh_dim_names(self):
        """Attention2D uses cp_row / cp_col mesh dims (not a single cp dim)."""
        vgm = VisualGenMapping(
            world_size=4,
            rank=0,
            attn2d_row_size=2,
            attn2d_col_size=2,
        )
        assert vgm._dim_names == ("cfg", "tp", "cp_row", "cp_col", "ulysses")

    def test_ulysses_and_attn2d_constructible(self):
        """Attention2D + Ulysses is allowed when world_size matches the product."""
        vgm = VisualGenMapping(
            world_size=4,
            rank=0,
            ulysses_size=2,
            attn2d_row_size=2,
            attn2d_col_size=1,
        )
        assert vgm.cp_size == 2
        assert vgm.ulysses_size == 2
        assert vgm.seq_size == 4

    def test_tp_and_attn2d_constructible(self):
        """TP + Attention2D is allowed (mapping guard removed in commit 084755212d).

        Prior behavior raised NotImplementedError; ensure the mesh now composes.
        """
        vgm = VisualGenMapping(
            world_size=4,
            rank=0,
            tp_size=2,
            attn2d_row_size=2,
            attn2d_col_size=1,
        )
        assert vgm.tp_size == 2
        assert vgm.cp_size == 2
        assert vgm.attn2d_row_size == 2
        assert vgm.attn2d_col_size == 1

    def test_ring_and_attn2d_raises(self):
        """Combining ring and Attention2D raises ValueError (both shard the sequence axis)."""
        with pytest.raises(ValueError, match="mutually exclusive"):
            VisualGenMapping(
                world_size=8,
                rank=0,
                ring_size=2,
                attn2d_row_size=2,
                attn2d_col_size=2,
            )


@pytest.mark.cpu_only
class TestFlattenCfgRanks:
    """flatten_cfg_ranks is pure layout arithmetic: one rank list per combined
    coordinate of every non-(cfg, ulysses) mesh dim, cfg outermost / ulysses
    innermost within each list."""

    def test_cfg2_u4_is_one_world_list(self):
        vgm = VisualGenMapping(world_size=8, rank=0, cfg_size=2, ulysses_size=4)
        assert vgm.flatten_cfg_ranks() == [[0, 1, 2, 3, 4, 5, 6, 7]]

    def test_cfg2_cp2_u2_preserves_ring_fibers(self):
        vgm = VisualGenMapping(world_size=8, rank=0, cfg_size=2, ring_size=2, ulysses_size=2)
        lists = vgm.flatten_cfg_ranks()
        assert lists == [[0, 1, 4, 5], [2, 3, 6, 7]]
        # Every list holds a single cp coordinate, so stage-1 ring pairs
        # ({0,2},{1,3},{4,6},{5,7}) are never split across lists.
        for a, b in ((0, 2), (1, 3), (4, 6), (5, 7)):
            assert sum(a in grp for grp in lists) == 1
            assert not any(a in grp and b in grp for grp in lists)

    def test_cfg2_attn2d_2x2_u1(self):
        vgm = VisualGenMapping(
            world_size=8, rank=0, cfg_size=2, attn2d_row_size=2, attn2d_col_size=2
        )
        assert vgm.flatten_cfg_ranks() == [[0, 4], [1, 5], [2, 6], [3, 7]]


@pytest.mark.cpu_only
class TestSingleGPURanksAndGroups:
    def test_ranks_are_zero(self):
        vgm = VisualGenMapping(world_size=1, rank=0)
        assert vgm.cfg_rank == 0
        assert vgm.tp_rank == 0
        assert vgm.cp_rank == 0
        assert vgm.ulysses_rank == 0
        assert vgm.attn2d_mesh_rank == 0

    def test_attn2d_mesh_rank_aliases_cp_rank(self):
        vgm = VisualGenMapping(world_size=1, rank=0)
        assert vgm.attn2d_mesh_rank == vgm.cp_rank

    def test_is_cfg_conditional(self):
        vgm = VisualGenMapping(world_size=1, rank=0)
        assert vgm.is_cfg_conditional is True

    def test_groups_return_single_process_group(self):
        vgm = VisualGenMapping(world_size=1, rank=0)
        assert vgm.ulysses_group is not None
        assert vgm.cp_group is not None
        assert vgm.tp_group_pg is not None
        assert vgm.cfg_group is not None

    def test_attn2d_row_col_groups_none_without_attn2d(self):
        """Row/col groups are None when Attention2D is not active."""
        vgm = VisualGenMapping(world_size=1, rank=0)
        assert vgm.attn2d_row_group is None
        assert vgm.attn2d_col_group is None


@pytest.mark.cpu_only
class TestToLlmMapping:
    def test_single_gpu(self):
        vgm = VisualGenMapping(world_size=1, rank=0)
        m = vgm.to_llm_mapping()
        assert m.tp_size == 1
        assert m.world_size == 1

    def test_tp_size_propagated(self):
        vgm = VisualGenMapping(world_size=4, rank=0, tp_size=4)
        m = vgm.to_llm_mapping()
        assert m.tp_size == 4

    def test_mixed_parallelism(self):
        vgm = VisualGenMapping(
            world_size=8,
            rank=0,
            cfg_size=2,
            tp_size=2,
            ulysses_size=2,
        )
        m = vgm.to_llm_mapping()
        assert m.tp_size == 2
        assert m.world_size == 2


# =============================================================================
# Multi-GPU tests — validate actual DeviceMesh groups and ranks
# =============================================================================


def _logic_default_order_cfg2_ulysses2(rank, world_size):
    """Default order cfg-tp-cp-ulysses with cfg=2, ulysses=2 on 4 GPUs.

    Expected rank layout (outermost=cfg, innermost=ulysses):
        Rank 0: cfg=0, ulysses=0  (conditional, ulysses group 0)
        Rank 1: cfg=0, ulysses=1  (conditional, ulysses group 1)
        Rank 2: cfg=1, ulysses=0  (unconditional, ulysses group 0)
        Rank 3: cfg=1, ulysses=1  (unconditional, ulysses group 1)
    """
    from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl

    DeviceMeshTopologyImpl.device_mesh = None

    vgm = VisualGenMapping(
        world_size=world_size,
        rank=rank,
        cfg_size=2,
        ulysses_size=2,
    )

    assert vgm.cfg_rank == rank // 2
    assert vgm.ulysses_rank == rank % 2
    assert vgm.tp_rank == 0
    assert vgm.cp_rank == 0
    assert vgm.is_cfg_conditional == (rank < 2)

    assert vgm.cfg_group is not None
    assert vgm.ulysses_group is not None

    cfg_pg_size = dist.get_world_size(vgm.cfg_group)
    ulysses_pg_size = dist.get_world_size(vgm.ulysses_group)
    assert cfg_pg_size == 2
    assert ulysses_pg_size == 2

    m = vgm.to_llm_mapping()
    assert m.tp_size == 1


def _logic_allreduce_over_tp_group(rank, world_size):
    """Verify TP group works for collective ops (tp=2, ulysses=2 on 4 GPUs).

    Default order cfg-tp-cp-ulysses with cfg=1, tp=2, cp=1, ulysses=2:
        Rank 0: tp=0, ulysses=0
        Rank 1: tp=0, ulysses=1
        Rank 2: tp=1, ulysses=0
        Rank 3: tp=1, ulysses=1
    TP groups: {0, 2} and {1, 3}.
    """
    from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl

    DeviceMeshTopologyImpl.device_mesh = None

    vgm = VisualGenMapping(
        world_size=world_size,
        rank=rank,
        tp_size=2,
        ulysses_size=2,
    )

    device = torch.device(f"cuda:{rank}")

    # Each rank contributes 1.0; after all_reduce(sum) over tp_size=2, expect 2.0
    tensor = torch.ones(1, device=device)
    dist.all_reduce(tensor, group=vgm.tp_group_pg)
    assert tensor.item() == float(vgm.tp_size), (
        f"Rank {rank}: expected {vgm.tp_size}, got {tensor.item()}"
    )

    # Also verify ulysses group with the same pattern
    tensor2 = torch.ones(1, device=device)
    dist.all_reduce(tensor2, group=vgm.ulysses_group)
    assert tensor2.item() == float(vgm.ulysses_size), (
        f"Rank {rank}: expected {vgm.ulysses_size}, got {tensor2.item()}"
    )


def _logic_attn2d_mesh_rank_and_group(rank, world_size):
    """attn2d_mesh_rank aliases cp_rank and attn2d_mesh_group works for collectives (2x2 mesh).

    Mesh ``cfg-tp-cp_row-cp_col-ulysses`` with attn2d 2×2, cfg=1, tp=1, ulysses=1:
        Ranks 0..3: logical cp_rank 0..3 (row-major on ``cp_row`` × ``cp_col``)
    All 4 ranks are in a single CP group covering the full attn2d mesh.
    """
    from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl

    DeviceMeshTopologyImpl.device_mesh = None

    vgm = VisualGenMapping(
        world_size=world_size,
        rank=rank,
        attn2d_row_size=2,
        attn2d_col_size=2,
    )

    # attn2d_mesh_rank must equal cp_rank on every rank
    assert vgm.attn2d_mesh_rank == vgm.cp_rank, (
        f"Rank {rank}: attn2d_mesh_rank={vgm.attn2d_mesh_rank} != cp_rank={vgm.cp_rank}"
    )
    assert vgm.cp_rank == rank, f"Rank {rank}: expected cp_rank={rank}, got {vgm.cp_rank}"

    # attn2d_mesh_group must span all 4 ranks (full CP group)
    assert vgm.attn2d_mesh_group is not None
    cp_pg_size = dist.get_world_size(vgm.attn2d_mesh_group)
    assert cp_pg_size == 4, f"Rank {rank}: expected cp group size 4, got {cp_pg_size}"

    # Verify attn2d_mesh_group works for actual collective ops
    device = torch.device(f"cuda:{rank}")
    tensor = torch.ones(1, device=device)
    dist.all_reduce(tensor, group=vgm.attn2d_mesh_group)
    assert tensor.item() == float(world_size), (
        f"Rank {rank}: expected all_reduce sum {world_size}, got {tensor.item()}"
    )


def _logic_vae_group_and_adj_groups(rank, world_size):
    """VAE group uses the first N ranks and stores adjacent groups by pair index."""
    from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl

    DeviceMeshTopologyImpl.device_mesh = None

    vgm = VisualGenMapping(
        world_size=world_size,
        rank=rank,
        ulysses_size=world_size,
        parallel_vae_size=3,
    )

    assert vgm.vae_ranks == [0, 1, 2]
    if rank < 3:
        assert vgm.vae_group is not None
        assert dist.get_world_size(vgm.vae_group) == 3
        assert len(vgm.vae_adj_groups) == 2
        for i, adj_group in enumerate(vgm.vae_adj_groups):
            if rank in (i, i + 1):
                assert adj_group is not None
                assert dist.get_world_size(adj_group) == 2
            else:
                assert adj_group is None
    else:
        assert vgm.vae_group is None
        assert vgm.vae_adj_groups == []


def _logic_vae_group_full_world_cfg2_ulysses2(rank, world_size):
    """Regression: full-world VAE group works for cfg=2, ulysses=2."""
    from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl

    DeviceMeshTopologyImpl.device_mesh = None

    vgm = VisualGenMapping(
        world_size=world_size,
        rank=rank,
        cfg_size=2,
        ulysses_size=2,
        parallel_vae_size=4,
    )

    assert vgm.vae_ranks == [0, 1, 2, 3]
    assert vgm.vae_group is not None
    assert dist.get_world_size(vgm.vae_group) == 4
    assert len(vgm.vae_adj_groups) == 3

    for i, adj_group in enumerate(vgm.vae_adj_groups):
        if rank in (i, i + 1):
            assert adj_group is not None
            assert dist.get_world_size(adj_group) == 2
        else:
            assert adj_group is None

    device = torch.device(f"cuda:{rank}")
    tensor = torch.ones(1, device=device)
    dist.all_reduce(tensor, group=vgm.vae_group)
    assert tensor.item() == float(world_size), (
        f"Rank {rank}: expected all_reduce sum {world_size}, got {tensor.item()}"
    )


def _logic_vae_group_full_world_cfg2_tp2_copy_engine(rank: int, world_size: int) -> None:
    """CE host groups remain usable with unequal adjacent-VAE group memberships."""
    from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl
    from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
    from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
    from tensorrt_llm.visual_gen.args import ParallelConfig, VisualGenArgs

    DeviceMeshTopologyImpl.device_mesh = None
    loader = PipelineLoader(
        VisualGenArgs(
            model="dummy",
            parallel_config=ParallelConfig(
                cfg_size=2,
                tp_size=2,
                parallel_vae_size=4,
                tp_layout="token_sharded",
                tp_gather_mode="copy_engine",
            ),
        )
    )
    config = DiffusionPipelineConfig()
    control = None
    for _ in range(2):
        loader._setup_visual_gen_mapping(config)
        mapping = config.visual_gen_mapping
        assert mapping.tp_control_group is not None
        if control is not None:
            assert mapping.tp_control_group is control
        control = mapping.tp_control_group
        expected_ranks = [rank // 2 * 2, rank // 2 * 2 + 1]
        assert dist.get_process_group_ranks(control) == expected_ranks
        assert dist.get_backend(control) == "gloo"
        host_value = torch.tensor([rank + 1])
        dist.all_reduce(host_value, group=control)
        assert host_value.item() == sum(peer + 1 for peer in expected_ranks)

        device = torch.device(f"cuda:{rank}")
        value = torch.ones(1, device=device)
        dist.all_reduce(value, group=mapping.tp_group_pg)
        assert value.item() == 2
        assert mapping.vae_group is not None
        assert dist.get_process_group_ranks(mapping.vae_group) == list(range(world_size))
        value.fill_(1)
        dist.all_reduce(value, group=mapping.vae_group)
        assert value.item() == world_size
        assert len(mapping.vae_adj_groups) == 3
        for index, group in enumerate(mapping.vae_adj_groups):
            if rank in (index, index + 1):
                assert group is not None
                assert dist.get_process_group_ranks(group) == [index, index + 1]
                value.fill_(1)
                dist.all_reduce(value, group=group)
                assert value.item() == 2
            else:
                assert group is None
        dist.barrier()


def _logic_cfg2_ring2_ulysses2(rank, world_size):
    """Validate combined CFG+Ring+Ulysses topology on 8 GPUs.

    Layout (cfg-tp-cp-ulysses) with cfg=2, tp=1, cp(ring)=2, ulysses=2:
        rank = cfg * 4 + cp * 2 + ulysses
    """
    from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl

    DeviceMeshTopologyImpl.device_mesh = None
    VisualGenMapping.seq_mesh = None

    vgm = VisualGenMapping(
        world_size=world_size,
        rank=rank,
        cfg_size=2,
        ring_size=2,
        ulysses_size=2,
    )

    assert world_size == 8
    expected_cfg_rank = rank // 4
    expected_cp_rank = (rank // 2) % 2
    expected_ulysses_rank = rank % 2
    expected_seq_rank = expected_cp_rank * 2 + expected_ulysses_rank

    assert vgm.cfg_rank == expected_cfg_rank
    assert vgm.cp_rank == expected_cp_rank
    assert vgm.ring_rank == expected_cp_rank
    assert vgm.ulysses_rank == expected_ulysses_rank
    assert vgm.seq_rank == expected_seq_rank
    assert vgm.seq_size == 4

    assert vgm.cfg_group is not None
    assert vgm.cp_group is not None
    assert vgm.ring_group is not None
    assert vgm.ulysses_group is not None
    assert vgm.seq_group() is not None

    assert dist.get_world_size(vgm.cfg_group) == 2
    assert dist.get_world_size(vgm.cp_group) == 2
    assert dist.get_world_size(vgm.ring_group) == 2
    assert dist.get_world_size(vgm.ulysses_group) == 2
    assert dist.get_world_size(vgm.seq_group()) == 4

    device = torch.device(f"cuda:{rank}")
    one = torch.ones(1, device=device)

    x = one.clone()
    dist.all_reduce(x, group=vgm.cfg_group)
    assert x.item() == 2.0, f"Rank {rank}: cfg all_reduce expected 2, got {x.item()}"

    x = one.clone()
    dist.all_reduce(x, group=vgm.cp_group)
    assert x.item() == 2.0, f"Rank {rank}: cp all_reduce expected 2, got {x.item()}"

    x = one.clone()
    dist.all_reduce(x, group=vgm.ulysses_group)
    assert x.item() == 2.0, f"Rank {rank}: ulysses all_reduce expected 2, got {x.item()}"

    x = one.clone()
    dist.all_reduce(x, group=vgm.seq_group())
    assert x.item() == 4.0, f"Rank {rank}: seq all_reduce expected 4, got {x.item()}"


def _logic_attn2d_seq_rank_matches_global_rank(rank, world_size):
    """When cfg=tp=1, row-major mesh implies global rank == seq_rank (ordering invariant).

    Same invariant holds for multi-node jobs as long as global ranks are dense
    0..world_size-1 (standard torchrun / MPI).
    """
    from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl

    DeviceMeshTopologyImpl.device_mesh = None
    VisualGenMapping.seq_mesh = None

    vgm = VisualGenMapping(
        world_size=world_size,
        rank=rank,
        attn2d_row_size=2,
        attn2d_col_size=2,
        ulysses_size=2,
    )
    assert vgm.cfg_size == 1 and vgm.tp_size == 1
    assert vgm.seq_rank == rank, (
        f"Rank {rank}: expected seq_rank == global rank for cfg=tp=1, got seq_rank={vgm.seq_rank}"
    )

    device = torch.device(f"cuda:{rank}")
    tensor = torch.ones(1, device=device)
    dist.all_reduce(tensor, group=vgm.seq_group())
    assert tensor.item() == float(world_size), (
        f"Rank {rank}: seq_group all_reduce expected sum={world_size}"
    )


def _logic_tp2_attn2d_2x1_groups(rank, world_size):
    """Groups compose under tp=2 × attn2d(2×1) on 4 GPUs (guard removed).

    Mesh cfg-tp-cp_row-cp_col-ulysses with tp=2, attn2d_row=2, attn2d_col=1:
        tp_rank    = (rank // 2) % 2
        cp_rank    = rank % 2   (row-major over cp_row × cp_col)
    TP groups: {0,2} and {1,3}. attn2d_col groups: {0,1} and {2,3}.
    """
    from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl

    DeviceMeshTopologyImpl.device_mesh = None

    vgm = VisualGenMapping(
        world_size=world_size,
        rank=rank,
        tp_size=2,
        attn2d_row_size=2,
        attn2d_col_size=1,
    )

    assert vgm.tp_size == 2
    assert vgm.cp_size == 2
    assert vgm.tp_rank == (rank // 2) % 2
    assert vgm.cp_rank == rank % 2

    assert vgm.tp_group_pg is not None
    assert vgm.attn2d_row_group is not None
    assert vgm.attn2d_col_group is not None
    assert vgm.attn2d_mesh_group is not None
    assert dist.get_world_size(vgm.tp_group_pg) == 2
    assert dist.get_world_size(vgm.attn2d_row_group) == 1
    assert dist.get_world_size(vgm.attn2d_col_group) == 2
    assert dist.get_world_size(vgm.attn2d_mesh_group) == 2

    device = torch.device(f"cuda:{rank}")
    one = torch.ones(1, device=device)

    x = one.clone()
    dist.all_reduce(x, group=vgm.tp_group_pg)
    assert x.item() == 2.0, f"Rank {rank}: tp all_reduce expected 2, got {x.item()}"

    x = one.clone()
    dist.all_reduce(x, group=vgm.attn2d_col_group)
    assert x.item() == 2.0, f"Rank {rank}: attn2d_col all_reduce expected 2, got {x.item()}"


class TestMultiGPU:
    def test_default_order_cfg2_ulysses2(self):
        _run_multi_gpu(4, _logic_default_order_cfg2_ulysses2)

    def test_allreduce_over_tp_group(self):
        _run_multi_gpu(4, _logic_allreduce_over_tp_group)

    def test_attn2d_mesh_rank_and_group(self):
        """attn2d_mesh_rank aliases cp_rank and attn2d_mesh_group supports collectives."""
        _run_multi_gpu(4, _logic_attn2d_mesh_rank_and_group)

    def test_vae_group_and_adj_groups(self):
        _run_multi_gpu(4, _logic_vae_group_and_adj_groups)

    def test_vae_group_full_world_cfg2_ulysses2(self):
        _run_multi_gpu(4, _logic_vae_group_full_world_cfg2_ulysses2)

    def test_vae_group_full_world_cfg2_tp2_copy_engine(self) -> None:
        _run_multi_gpu(4, _logic_vae_group_full_world_cfg2_tp2_copy_engine)

    def test_cfg2_ring2_ulysses2(self):
        _run_multi_gpu(8, _logic_cfg2_ring2_ulysses2)

    def test_attn2d_ulysses_seq_rank_matches_global_rank(self):
        """Row-major mesh: seq_rank == global rank when cfg=tp=1 (8-way Attn2D+Ulysses)."""
        _run_multi_gpu(8, _logic_attn2d_seq_rank_matches_global_rank)

    def test_tp2_attn2d_2x1_groups(self):
        """TP + Attn2D groups coexist and support collectives on 4 GPUs."""
        _run_multi_gpu(4, _logic_tp2_attn2d_2x1_groups)
