# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for uniform DEP Lamport fused NVFP4 quantize + AllGather."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ...kernels.comm.dep_lamport import DepLamport
from ...kernels.comm.dep_lamport import dep_lamport_allgather_nvfp4 as _launch


class DepLamportAllgatherNvfp4(OpWrapper):
    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(why="single-token DEP decode NVFP4 AG", spec=dict(rows=1, latent=128, topk=6)),
        Cell(why="batched DEP decode NVFP4 AG", spec=dict(rows=8, latent=256, topk=8)),
    )
    note = (
        "In-band sentinel 0x7FC17FC1 in packed E2M1x8 is sanitized identically on local and peer "
        "stores to 0x7FC07FC0 (two +0.5 nibbles shifted to +0.0 at 2^-32 collision probability)."
    )

    def __call__(
        self,
        latent: torch.Tensor,
        inv_input_scale: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        lam: DepLamport,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch(latent, inv_input_scale, ids, weights, lam)

    def reference(
        self,
        latents: Sequence[torch.Tensor],
        inv_input_scale: torch.Tensor,
        ids_list: Sequence[torch.Tensor],
        weights_list: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cat_lat = torch.cat(list(latents), 0).contiguous()
        q, sf = fp4_quantize.reference(cat_lat, inv_input_scale, 16, False, False)
        return q, sf.view(-1), torch.cat(list(ids_list), 0), torch.cat(list(weights_list), 0)

    def is_valid(
        self,
        latent: torch.Tensor,
        inv_input_scale: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        lam: DepLamport,
    ) -> None:
        assert latent.is_cuda and latent.ndim == 2 and latent.dtype == torch.bfloat16
        rows, lat = latent.shape
        assert lat == lam.latent and lat % 64 == 0 and lam.fits_rows(rows)
        assert inv_input_scale.dtype == torch.float32 and inv_input_scale.numel() == 1
        assert ids.dtype == torch.int32 and ids.shape == (rows, lam.topk)
        assert weights.dtype == torch.float32 and weights.shape == (rows, lam.topk)


dep_lamport_allgather_nvfp4 = DepLamportAllgatherNvfp4()
