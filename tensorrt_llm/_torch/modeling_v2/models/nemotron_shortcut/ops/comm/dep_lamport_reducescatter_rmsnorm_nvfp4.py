# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for uniform DEP Lamport ReduceScatter + RMSNorm + NVFP4 quantization."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ...kernels.comm.dep_lamport import DepLamport
from ...kernels.comm.dep_lamport import dep_lamport_reducescatter_rmsnorm_nvfp4 as _launch
from .dep_lamport_reducescatter_rmsnorm import dep_lamport_reducescatter_rmsnorm


class DepLamportReducescatterRmsnormNvfp4(OpWrapper):
    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (Cell(why="batched DEP decode RS+RMSNorm+NVFP4", spec=dict(rows=4, latent=128)),)
    note = (
        "Returns 128x4 swizzled block scales. Quantization uses `rcp.approx.ftz` to match native "
        "CUDA `fp4_quantize`, including extreme subnormal boundaries."
    )

    def __call__(
        self,
        mixed: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        nvfp4_inv_scale: torch.Tensor,
        lam: DepLamport,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch(mixed, norm_weight, eps, nvfp4_inv_scale, lam)

    def reference(
        self,
        rank_partials: Sequence[torch.Tensor],
        norm_weight: torch.Tensor,
        eps: float,
        nvfp4_inv_scale: torch.Tensor,
        rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sum partials for `rank`, apply RMSNorm, and quantize to swizzled NVFP4.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' tensors, so the reference takes per-rank partials and the target rank index.
        """
        out_bf16 = dep_lamport_reducescatter_rmsnorm.reference(
            rank_partials, norm_weight, eps, rank
        )
        q, sf = fp4_quantize.reference(out_bf16.contiguous(), nvfp4_inv_scale, 16, False, True)
        return out_bf16, q, sf.view(-1)

    def is_valid(
        self,
        mixed: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        nvfp4_inv_scale: torch.Tensor,
        lam: DepLamport,
    ) -> None:
        dep_lamport_reducescatter_rmsnorm.is_valid(mixed, norm_weight, eps, lam)
        assert nvfp4_inv_scale.dtype == torch.float32 and nvfp4_inv_scale.numel() == 1


dep_lamport_reducescatter_rmsnorm_nvfp4 = DepLamportReducescatterRmsnormNvfp4()
