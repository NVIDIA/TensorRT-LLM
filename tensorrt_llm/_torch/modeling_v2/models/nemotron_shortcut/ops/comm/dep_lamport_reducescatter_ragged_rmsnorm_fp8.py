# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for ragged DEP Lamport ReduceScatter + RMSNorm + FP8 quantization."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.comm.dep_lamport import DepLamportRagged
from ...kernels.comm.dep_lamport import dep_lamport_reducescatter_ragged_rmsnorm_fp8 as _launch
from .dep_lamport_reducescatter_ragged_rmsnorm import dep_lamport_reducescatter_ragged_rmsnorm


class DepLamportReducescatterRaggedRmsnormFp8(OpWrapper):
    ARCHS = frozenset(Arch)
    CELLS = (
        Cell(why="ragged DEP RS+RMSNorm+FP8", spec=dict(sizes=[3, 1], latent=128)),
        Cell(why="ragged DEP RS+RMSNorm+FP8 empty rank", spec=dict(sizes=[4, 0], latent=128)),
    )
    note = (
        "Default `wire_bf16=False` transmits FP32 partials across all ranks. Opting into "
        "`wire_bf16=True` rounds remote peer partials to BF16 before summation, trading precision "
        "for 2x lower wire bandwidth; all ranks must pass the same `wire_bf16` and calibrated "
        "`fp8_scale`. Quantization multiplies by `1.0 / fp8_scale` to match native TRT-LLM static "
        "FP8 kernels."
    )

    def __call__(
        self,
        mixed: torch.Tensor,
        sizes: list[int],
        norm_weight: torch.Tensor,
        eps: float,
        fp8_scale: torch.Tensor,
        lam: DepLamportRagged,
        *,
        wire_bf16: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _launch(mixed, sizes, norm_weight, eps, fp8_scale, lam, wire_bf16=wire_bf16)

    def reference(
        self,
        rank_partials: Sequence[torch.Tensor],
        sizes: Sequence[int],
        norm_weight: torch.Tensor,
        eps: float,
        fp8_scale: torch.Tensor,
        rank: int,
        *,
        wire_bf16: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sum ragged partials for `rank`, apply RMSNorm, and quantize to FP8 E4M3.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' tensors, so the reference takes per-rank partials, `sizes`, and the target rank.
        """
        out_bf16 = dep_lamport_reducescatter_ragged_rmsnorm.reference(
            rank_partials, sizes, norm_weight, eps, rank, wire_bf16=wire_bf16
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
        sizes: list[int],
        norm_weight: torch.Tensor,
        eps: float,
        fp8_scale: torch.Tensor,
        lam: DepLamportRagged,
        *,
        wire_bf16: bool = False,
    ) -> None:
        dep_lamport_reducescatter_ragged_rmsnorm.is_valid(
            mixed, sizes, norm_weight, eps, lam, wire_bf16=wire_bf16
        )
        assert fp8_scale.dtype == torch.float32 and fp8_scale.numel() == 1


dep_lamport_reducescatter_ragged_rmsnorm_fp8 = DepLamportReducescatterRaggedRmsnormFp8()
