# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for ragged DEP Lamport packed BF16 AllGather."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.dep_lamport import DepLamportRagged
from ...kernels.comm.dep_lamport import dep_lamport_allgather_ragged as _launch


class DepLamportAllgatherRagged(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (
        Cell(why="ragged DEP decode", spec=dict(sizes=[2, 1], latent=128, topk=6)),
        Cell(why="ragged DEP with empty rank", spec=dict(sizes=[4, 0], latent=128, topk=6)),
    )

    def __call__(
        self,
        latent: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        sizes: list[int],
        lam: DepLamportRagged,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch(latent, ids, weights, sizes, lam)

    def reference(
        self,
        latents: Sequence[torch.Tensor],
        ids_list: Sequence[torch.Tensor],
        weights_list: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate every rank's ragged inputs in ascending rank order.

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
        sizes: list[int],
        lam: DepLamportRagged,
    ) -> None:
        assert latent.is_cuda and latent.ndim == 2 and latent.dtype == torch.bfloat16
        rows, lat = latent.shape
        assert lam.fits_sizes(sizes) and sizes[lam.rank] == rows
        assert lat == lam.latent and lat % 2 == 0
        assert (
            ids.dtype == torch.int32
            and ids.ndim == 2
            and ids.shape[0] == rows
            and ids.shape[1] == lam.topk
        )
        assert weights.dtype == torch.float32 and weights.shape == ids.shape


dep_lamport_allgather_ragged = DepLamportAllgatherRagged()
