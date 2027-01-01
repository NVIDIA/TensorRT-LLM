# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for ragged DEP Lamport fused NVFP4 quantize + AllGather."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ...kernels.comm.dep_lamport import _FALLBACK_FP4_C, SENTINEL_I32, DepLamportRagged
from ...kernels.comm.dep_lamport import dep_lamport_allgather_ragged_nvfp4 as _launch


class DepLamportAllgatherRaggedNvfp4(OpWrapper):
    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(why="ragged DEP NVFP4 AG", spec=dict(sizes=[3, 1], latent=128, topk=6)),
        Cell(why="ragged DEP NVFP4 AG empty rank", spec=dict(sizes=[4, 0], latent=128, topk=6)),
        Cell(
            why="Rubin self-clean gather with one empty peer",
            spec=dict(sizes=[4, 0], latent=256, topk=6),
        ),
        Cell(
            why="Rubin self-clean gather across an empty rank",
            spec=dict(sizes=[2, 0, 1, 2], latent=2048, topk=6),
        ),
    )
    note = (
        "All TP ranks and downstream consumers must share the identical calibrated `inv_scale_1` "
        "scalar. Returned block scales (`out_sf`) are flattened unpadded row-major "
        "`[total_rows, latent // 16]` E4M3 bytes (unlike fused RS+RMSNorm+NVFP4, which returns "
        "128x4 swizzled scales). In-band sentinel `0xFFC08000` in packed E2M1x8 is escaped "
        "identically on local and peer stores to `0xFFC00000`, flipping only one `-0.0` nibble to "
        "`+0.0` with zero decoded numerical error. Quantization uses `rcp.approx.ftz` to match "
        "native CUDA `fp4_quantize`, including extreme subnormal boundaries."
    )

    def __call__(
        self,
        latent: torch.Tensor,
        inv_scale_1: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        sizes: list[int],
        lam: DepLamportRagged,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch(latent, inv_scale_1, ids, weights, sizes, lam)

    def reference(
        self,
        latents: Sequence[torch.Tensor],
        inv_scale_1: torch.Tensor,
        ids_list: Sequence[torch.Tensor],
        weights_list: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize and concatenate every rank's ragged inputs in ascending rank order.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' tensors, so the reference takes per-rank sequences instead of one local shard.
        """
        cat_lat = torch.cat(list(latents), 0).contiguous()
        q, sf = fp4_quantize.reference(cat_lat, inv_scale_1, 16, False, False)
        q_i32 = q.contiguous().view(torch.int32)
        q_san = torch.where(q_i32 == SENTINEL_I32, int(_FALLBACK_FP4_C.value), q_i32).view(
            torch.uint8
        )
        return (
            q_san.view_as(q),
            sf.view(-1),
            torch.cat(list(ids_list), 0),
            torch.cat(list(weights_list), 0),
        )

    def is_valid(
        self,
        latent: torch.Tensor,
        inv_scale_1: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        sizes: list[int],
        lam: DepLamportRagged,
    ) -> None:
        assert latent.is_cuda and latent.ndim == 2 and latent.dtype == torch.bfloat16
        rows, lat = latent.shape
        assert lam.fits_sizes(sizes) and sizes[lam.rank] == rows
        assert lat == lam.latent and lat % 64 == 0
        assert inv_scale_1.dtype == torch.float32 and inv_scale_1.numel() == 1
        assert (
            ids.dtype == torch.int32
            and ids.ndim == 2
            and ids.shape[0] == rows
            and ids.shape[1] == lam.topk
            and lam.topk <= 32
        )
        assert weights.dtype == torch.float32 and weights.shape == ids.shape


dep_lamport_allgather_ragged_nvfp4 = DepLamportAllgatherRaggedNvfp4()
