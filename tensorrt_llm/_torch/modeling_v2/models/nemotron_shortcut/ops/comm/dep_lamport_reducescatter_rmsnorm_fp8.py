# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for uniform DEP Lamport ReduceScatter + RMSNorm + FP8 quantization."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.dep_lamport import DepLamport
from ...kernels.comm.dep_lamport import dep_lamport_reducescatter_rmsnorm_fp8 as _launch
from .dep_lamport_reducescatter_rmsnorm import dep_lamport_reducescatter_rmsnorm


class DepLamportReducescatterRmsnormFp8(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (Cell(why="batched DEP decode RS+RMSNorm+FP8", spec=dict(rows=4, latent=128)),)

    note = (
        "All TP ranks and downstream consumers must pass the identical calibrated `fp8_scale`. "
        "Quantization multiplies by `1.0 / fp8_scale` to match native TRT-LLM static FP8 kernels."
    )

    def __call__(
        self,
        mixed: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        fp8_scale: torch.Tensor,
        lam: DepLamport,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch(mixed, norm_weight, eps, fp8_scale, lam)

    def reference(
        self,
        rank_partials: Sequence[torch.Tensor],
        norm_weight: torch.Tensor,
        eps: float,
        fp8_scale: torch.Tensor,
        rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sum partials for `rank`, apply RMSNorm, and quantize to FP8 E4M3.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' tensors, so the reference takes per-rank partials and the target rank index.
        """
        out_bf16 = dep_lamport_reducescatter_rmsnorm.reference(
            rank_partials, norm_weight, eps, rank
        )
        inv_scale = 1.0 / fp8_scale.float().reshape(())
        scaled = out_bf16.float() * inv_scale
        q = torch.where(scaled == scaled, scaled.clamp(-448.0, 448.0), scaled).to(
            torch.float8_e4m3fn
        )
        return out_bf16, q

    def is_valid(
        self,
        mixed: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        fp8_scale: torch.Tensor,
        lam: DepLamport,
    ) -> None:
        dep_lamport_reducescatter_rmsnorm.is_valid(mixed, norm_weight, eps, lam)
        assert fp8_scale.dtype == torch.float32 and fp8_scale.numel() == 1


dep_lamport_reducescatter_rmsnorm_fp8 = DepLamportReducescatterRmsnormFp8()
