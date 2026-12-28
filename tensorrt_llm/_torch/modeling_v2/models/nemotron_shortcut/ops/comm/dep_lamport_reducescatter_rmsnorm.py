# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for uniform DEP Lamport ReduceScatter + RMSNorm (BF16 output)."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.dep_lamport import DepLamport
from ...kernels.comm.dep_lamport import dep_lamport_reducescatter_rmsnorm as _launch


class DepLamportReducescatterRmsnorm(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (
        Cell(why="single-token DEP decode RS+RMSNorm", spec=dict(rows=1, latent=128)),
        Cell(why="batched DEP decode RS+RMSNorm", spec=dict(rows=8, latent=256)),
    )

    def __call__(
        self,
        mixed: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        lam: DepLamport,
    ) -> torch.Tensor:
        return _launch(mixed, norm_weight, eps, lam)

    def reference(
        self,
        rank_partials: Sequence[torch.Tensor],
        norm_weight: torch.Tensor,
        eps: float,
        rank: int,
    ) -> torch.Tensor:
        """Sum every rank's slice for `rank` in ascending rank order and apply RMSNorm.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' tensors, so the reference takes per-rank partials and the target rank index.
        """
        world = len(rank_partials)
        rows = rank_partials[0].shape[0] // world
        s0, s1 = rank * rows, (rank + 1) * rows
        acc = torch.zeros_like(rank_partials[0][s0:s1])
        for p in rank_partials:
            acc = acc + p[s0:s1]
        x = acc.to(torch.bfloat16).float()
        inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
        normed = (x * inv).to(torch.bfloat16).float()
        return (normed * norm_weight.float()).to(torch.bfloat16)

    def is_valid(
        self,
        mixed: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        lam: DepLamport,
    ) -> None:
        assert mixed.is_cuda and mixed.ndim == 2 and mixed.dtype == torch.float32
        total_rows, lat = mixed.shape
        assert lat == lam.latent and lat % 64 == 0 and total_rows % lam.world == 0
        assert lam.fits_rows(total_rows // lam.world)
        assert norm_weight.dtype == torch.bfloat16 and norm_weight.shape == (lat,)
        assert eps > 0


dep_lamport_reducescatter_rmsnorm = DepLamportReducescatterRmsnorm()
