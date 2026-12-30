# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for uniform DEP Lamport packed BF16 AllGather."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.dep_lamport import DepLamport
from ...kernels.comm.dep_lamport import dep_lamport_allgather as _launch


class DepLamportAllgather(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (
        Cell(why="single-token DEP decode", spec=dict(rows=1, latent=128, topk=6)),
        Cell(why="batched DEP decode", spec=dict(rows=8, latent=256, topk=8)),
    )
    note = (
        "In-band sentinel `0xFFC08000` is escaped identically on local and peer stores to "
        "`0x7FC08000`, flipping only the sign bit of the NaN lane while preserving finite lanes."
    )

    def __call__(
        self,
        latent: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        lam: DepLamport,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch(latent, ids, weights, lam)

    def reference(
        self,
        latents: Sequence[torch.Tensor],
        ids_list: Sequence[torch.Tensor],
        weights_list: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate every rank's inputs in ascending rank order.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' tensors, so the reference takes per-rank sequences instead of one local shard.
        """
        return (
            torch.cat(list(latents), 0),
            torch.cat(list(ids_list), 0),
            torch.cat(list(weights_list), 0),
        )

    def is_valid(
        self,
        latent: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        lam: DepLamport,
    ) -> None:
        assert latent.is_cuda and latent.ndim == 2 and latent.dtype == torch.bfloat16
        rows, lat = latent.shape
        assert lat == lam.latent and lat % 2 == 0 and lam.fits_rows(rows)
        assert ids.dtype == torch.int32 and ids.shape == (rows, lam.topk)
        assert weights.dtype == torch.float32 and weights.shape == (rows, lam.topk)


dep_lamport_allgather = DepLamportAllgather()
