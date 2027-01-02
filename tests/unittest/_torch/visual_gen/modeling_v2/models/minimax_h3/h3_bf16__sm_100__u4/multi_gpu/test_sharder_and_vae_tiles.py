# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from ..._multi_gpu_pool import run_sm100_ranks


def _check_u4_sequence_sharder_uneven_gather(rank: int, world_size: int) -> None:
    assert world_size == 4
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.components import (
        sequence_sharder as seq_sharder_mod,
    )

    vgm = VisualGenMapping(world_size=4, rank=rank, tp_size=1, ulysses_size=4)
    sharder = seq_sharder_mod.H3SequenceSharder(vgm, num_attention_heads=56)
    full_seq = torch.arange(1 * 23 * 8, device=device, dtype=torch.bfloat16).view(1, 23, 8)
    counts = (7, 6, 5, 5)
    r0 = sum(counts[:rank])
    gathered_seq = sharder.gather(
        full_seq[:, r0 : r0 + counts[rank]], dim=1, unpad_to=23, rank_rows=counts
    )
    torch.testing.assert_close(gathered_seq, full_seq, rtol=0, atol=0)
    dist.barrier()


def _check_u4_distributed_vae_tile_assignment(rank: int, world_size: int) -> None:
    assert world_size == 4
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.components.tiled_vae import (
        _assign_distributed_tiles,
        solve_minimax_tile_counts,
    )

    tile_counts = solve_minimax_tile_counts(12, [1.0, 1.05, 0.95, 1.0])
    assert sum(tile_counts) == 12
    assigned, _, _ = _assign_distributed_tiles(
        12, world_size, (max(tile_counts),), rank_counts=tile_counts
    )
    local_ids = torch.tensor(assigned[rank], dtype=torch.int64, device=device)
    gathered_ids: list[list[int]] = [[] for _ in range(world_size)]
    dist.all_gather_object(gathered_ids, local_ids.tolist(), group=dist.group.WORLD)
    assert sorted(tid for part in gathered_ids for tid in part) == list(range(12))
    dist.barrier()


@pytest.mark.no_xdist
def test_u4_sequence_sharder_uneven_gather() -> None:
    run_sm100_ranks(4, _check_u4_sequence_sharder_uneven_gather)


@pytest.mark.no_xdist
def test_u4_distributed_vae_tile_assignment() -> None:
    run_sm100_ranks(4, _check_u4_distributed_vae_tile_assignment)
