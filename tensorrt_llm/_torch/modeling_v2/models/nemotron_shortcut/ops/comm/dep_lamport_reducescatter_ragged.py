# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for ragged DEP Lamport FP32 ReduceScatter."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.dep_lamport import DepLamportRagged
from ...kernels.comm.dep_lamport import dep_lamport_reducescatter_ragged as _launch


class DepLamportReducescatterRagged(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (
        Cell(why="ragged DEP RS", spec=dict(sizes=[3, 1], latent=128)),
        Cell(why="ragged DEP RS empty rank", spec=dict(sizes=[4, 0], latent=128)),
    )

    def __call__(
        self, mixed: torch.Tensor, sizes: list[int], lam: DepLamportRagged
    ) -> torch.Tensor:
        return _launch(mixed, sizes, lam)

    def reference(
        self, rank_partials: Sequence[torch.Tensor], sizes: Sequence[int], rank: int
    ) -> torch.Tensor:
        """Sum every rank's ragged slice for `rank` in ascending rank order.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' tensors, so the reference takes per-rank partials, `sizes`, and the target rank.
        """
        s0 = sum(sizes[:rank])
        s1 = s0 + sizes[rank]
        acc = torch.zeros_like(rank_partials[0][s0:s1])
        for p in rank_partials:
            acc = acc + p[s0:s1]
        return acc

    def is_valid(self, mixed: torch.Tensor, sizes: list[int], lam: DepLamportRagged) -> None:
        assert mixed.is_cuda and mixed.ndim == 2 and mixed.dtype == torch.float32
        assert lam.rs is not None and lam.fits_rs_sizes(sizes)
        assert mixed.shape == (sum(sizes), lam.latent)


dep_lamport_reducescatter_ragged = DepLamportReducescatterRagged()
