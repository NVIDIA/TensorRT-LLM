# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for ragged DEP Lamport ReduceScatter + RMSNorm (BF16 output)."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.dep_lamport import DepLamportRagged
from ...kernels.comm.dep_lamport import dep_lamport_reducescatter_ragged_rmsnorm as _launch


class DepLamportReducescatterRaggedRmsnorm(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (
        Cell(why="ragged DEP RS+RMSNorm", spec=dict(sizes=[3, 1], latent=128)),
        Cell(why="ragged DEP RS+RMSNorm empty rank", spec=dict(sizes=[4, 0], latent=128)),
    )
    note = (
        "Default `wire_bf16=False` transmits FP32 partials across all ranks. Opting into "
        "`wire_bf16=True` rounds remote peer partials to BF16 before summation, trading precision "
        "for 2x lower wire bandwidth; all ranks must pass the same `wire_bf16` value."
    )

    def __call__(
        self,
        mixed: torch.Tensor,
        sizes: list[int],
        norm_weight: torch.Tensor,
        eps: float,
        lam: DepLamportRagged,
        *,
        wire_bf16: bool = False,
    ) -> torch.Tensor:
        return _launch(mixed, sizes, norm_weight, eps, lam, wire_bf16=wire_bf16)

    def reference(
        self,
        rank_partials: Sequence[torch.Tensor],
        sizes: Sequence[int],
        norm_weight: torch.Tensor,
        eps: float,
        rank: int,
        *,
        wire_bf16: bool = False,
    ) -> torch.Tensor:
        """Sum every rank's ragged slice for `rank` in ascending rank order and apply RMSNorm.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' tensors, so the reference takes per-rank partials, `sizes`, and the target rank.
        """
        s0 = sum(sizes[:rank])
        s1 = s0 + sizes[rank]
        acc = torch.zeros_like(rank_partials[0][s0:s1])
        for q, p in enumerate(rank_partials):
            part = p[s0:s1]
            if wire_bf16 and q != rank:
                part = part.to(torch.bfloat16).float()
            acc = acc + part
        if s0 == s1:
            return torch.empty((0, norm_weight.shape[0]), dtype=torch.bfloat16, device=acc.device)
        x = acc.to(torch.bfloat16).float()
        inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
        normed = (x * inv).to(torch.bfloat16).float()
        return (normed * norm_weight.float()).to(torch.bfloat16)

    def is_valid(
        self,
        mixed: torch.Tensor,
        sizes: list[int],
        norm_weight: torch.Tensor,
        eps: float,
        lam: DepLamportRagged,
        *,
        wire_bf16: bool = False,
    ) -> None:
        del wire_bf16
        assert mixed.is_cuda and mixed.ndim == 2 and mixed.dtype == torch.float32
        assert lam.rs is not None and lam.fits_rs_sizes(sizes)
        assert mixed.shape == (sum(sizes), lam.latent) and lam.latent % 64 == 0
        assert norm_weight.dtype == torch.bfloat16 and norm_weight.shape == (lam.latent,)
        assert eps > 0


dep_lamport_reducescatter_ragged_rmsnorm = DepLamportReducescatterRaggedRmsnorm()
