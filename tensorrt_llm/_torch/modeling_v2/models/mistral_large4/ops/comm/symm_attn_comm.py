# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpWrappers for TP4 symmetric-memory attention collectives (NVLink-5 SM103)."""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._symm_attn_comm import (
    SymmAttnCommWorkspace,
    build_symm_attn_comm_workspace,
)

__all__ = [
    "SymmAttnCommWorkspace",
    "build_symm_attn_comm_workspace",
    "symm_attn_allgather_u32",
    "symm_attn_a2a_q_to_64h",
    "symm_attn_a2a_o_from_64h",
]


class SymmAttnAllgatherU32(OpWrapper):
    """Symmetric-memory allgather of int32 `[rows // 4, K]` shards into `[rows, K]`."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP4 sharded indexer top-k allgather (decode batch 4)",
            spec=dict(world=4, shard_rows=4, cols=2048),
        ),
        Cell(
            why="TP4 sharded prefill indexer top-k allgather",
            spec=dict(world=4, shard_rows=128, cols=2048),
        ),
    )

    def __call__(
        self,
        src_shard: torch.Tensor,
        dst_full: torch.Tensor,
        workspace: SymmAttnCommWorkspace,
    ) -> torch.Tensor:
        return workspace.allgather_u32(src_shard, dst_full)

    def reference(
        self,
        shards: Sequence[torch.Tensor],
        dst_full: torch.Tensor,
        workspace: SymmAttnCommWorkspace,
    ) -> torch.Tensor:
        del dst_full, workspace
        return torch.cat(list(shards), dim=0)

    def is_valid(
        self,
        src_shard: torch.Tensor,
        dst_full: torch.Tensor,
        workspace: SymmAttnCommWorkspace,
    ) -> None:
        assert src_shard.dtype in (torch.int32, torch.uint32)
        assert dst_full.dtype == src_shard.dtype and dst_full.is_contiguous()
        assert dst_full.shape[0] == src_shard.shape[0] * workspace.world
        assert dst_full.shape[1:] == src_shard.shape[1:]
        assert workspace.can_fit_rows(dst_full.shape[0])


class SymmAttnA2aQTo64h(OpWrapper):
    """Symmetric-memory head<->sequence AllToAll: `[rows, 16, 576]` -> `[rows // 4, 64, 576]`."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="TP4 prefill 64-head Sparse MLA Q exchange", spec=dict(world=4, rows=256)),
        Cell(why="TP4 decode 64-head Sparse MLA Q exchange", spec=dict(world=4, rows=128)),
    )

    def __call__(
        self,
        q_16h: torch.Tensor,
        workspace: SymmAttnCommWorkspace,
        dst_64h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return workspace.a2a_q_to_64h(q_16h, dst_64h)

    def reference(
        self,
        q_shards: Sequence[torch.Tensor],
        workspace: SymmAttnCommWorkspace,
        dst_64h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del dst_64h
        rows, nh, d = q_shards[0].shape
        q_r = rows // workspace.world
        r = workspace.rank
        return torch.cat([q[r * q_r : (r + 1) * q_r] for q in q_shards], dim=1).reshape(
            q_r, nh * workspace.world, d
        )

    def is_valid(
        self,
        q_16h: torch.Tensor,
        workspace: SymmAttnCommWorkspace,
        dst_64h: Optional[torch.Tensor] = None,
    ) -> None:
        rows, nh, d = q_16h.shape
        assert q_16h.dtype == torch.bfloat16 and nh == 16 and d == 576
        assert workspace.can_fit_rows(rows)
        if dst_64h is not None:
            assert dst_64h.shape == (rows // workspace.world, 64, 576) and dst_64h.is_contiguous()


class SymmAttnA2aOFrom64h(OpWrapper):
    """Symmetric-memory reverse AllToAll: `[rows // 4, 64, 512]` -> `[rows, 16, 512]`."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="TP4 prefill 64-head Sparse MLA O gather", spec=dict(world=4, rows=256)),
        Cell(why="TP4 decode 64-head Sparse MLA O gather", spec=dict(world=4, rows=128)),
    )

    def __call__(
        self,
        o_64h: torch.Tensor,
        workspace: SymmAttnCommWorkspace,
        dst_16h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return workspace.a2a_o_from_64h(o_64h, dst_16h)

    def reference(
        self,
        o_shards: Sequence[torch.Tensor],
        workspace: SymmAttnCommWorkspace,
        dst_16h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del dst_16h
        q_r, nh, d = o_shards[0].shape
        h_local = nh // workspace.world
        r = workspace.rank
        return torch.cat(
            [o[:, r * h_local : (r + 1) * h_local, :] for o in o_shards], dim=0
        ).reshape(q_r * workspace.world, h_local, d)

    def is_valid(
        self,
        o_64h: torch.Tensor,
        workspace: SymmAttnCommWorkspace,
        dst_16h: Optional[torch.Tensor] = None,
    ) -> None:
        q_r, nh, d = o_64h.shape
        rows = q_r * workspace.world
        assert o_64h.dtype == torch.bfloat16 and nh == 64 and d == 512
        assert workspace.can_fit_rows(rows)
        if dst_16h is not None:
            assert dst_16h.shape == (rows, 16, 512) and dst_16h.is_contiguous()


symm_attn_allgather_u32 = SymmAttnAllgatherU32()
symm_attn_a2a_q_to_64h = SymmAttnA2aQTo64h()
symm_attn_a2a_o_from_64h = SymmAttnA2aOFrom64h()
