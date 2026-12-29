# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for ragged DEP Lamport ReduceScatter + RMSNorm + NVFP4 quantization."""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ...kernels.comm.dep_lamport import DepLamportRagged
from ...kernels.comm.dep_lamport import dep_lamport_reducescatter_ragged_rmsnorm_nvfp4 as _launch
from .dep_lamport_reducescatter_ragged_rmsnorm import dep_lamport_reducescatter_ragged_rmsnorm


class DepLamportReducescatterRaggedRmsnormNvfp4(OpWrapper):
    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(why="ragged DEP RS+RMSNorm+NVFP4", spec=dict(sizes=[3, 1], latent=128)),
        Cell(why="ragged DEP RS+RMSNorm+NVFP4 empty rank", spec=dict(sizes=[4, 0], latent=128)),
    )
    note = (
        "Default `wire_bf16=False` transmits FP32 partials across all ranks. Opting into "
        "`wire_bf16=True` rounds remote peer partials to BF16 before summation, trading precision "
        "for 2x lower wire bandwidth; all ranks must pass the same `wire_bf16` value. Returns "
        "128x4 swizzled block scales and uses `rcp.approx.ftz` to match native CUDA `fp4_quantize`."
    )

    def __call__(
        self,
        mixed: torch.Tensor,
        sizes: list[int],
        norm_weight: torch.Tensor,
        eps: float,
        nvfp4_inv_scale: torch.Tensor,
        lam: DepLamportRagged,
        *,
        wire_bf16: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _launch(mixed, sizes, norm_weight, eps, nvfp4_inv_scale, lam, wire_bf16=wire_bf16)

    def reference(
        self,
        rank_partials: Sequence[torch.Tensor],
        sizes: Sequence[int],
        norm_weight: torch.Tensor,
        eps: float,
        nvfp4_inv_scale: torch.Tensor,
        rank: int,
        *,
        wire_bf16: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sum ragged partials for `rank`, apply RMSNorm, and quantize to swizzled NVFP4.

        Documented collective exception to mirroring `__call__`: this op's output depends on all
        ranks' tensors, so the reference takes per-rank partials, `sizes`, and the target rank.
        """
        out_bf16 = dep_lamport_reducescatter_ragged_rmsnorm.reference(
            rank_partials, sizes, norm_weight, eps, rank, wire_bf16=wire_bf16
        )
        if out_bf16.shape[0] == 0:
            return (
                out_bf16,
                torch.empty(
                    (0, norm_weight.shape[0] // 2), dtype=torch.uint8, device=out_bf16.device
                ),
                torch.empty((0,), dtype=torch.uint8, device=out_bf16.device),
            )
        q, sf = fp4_quantize.reference(out_bf16.contiguous(), nvfp4_inv_scale, 16, False, True)
        return out_bf16, q, sf.view(-1)

    def is_valid(
        self,
        mixed: torch.Tensor,
        sizes: list[int],
        norm_weight: torch.Tensor,
        eps: float,
        nvfp4_inv_scale: torch.Tensor,
        lam: DepLamportRagged,
        *,
        wire_bf16: bool = False,
    ) -> None:
        dep_lamport_reducescatter_ragged_rmsnorm.is_valid(
            mixed, sizes, norm_weight, eps, lam, wire_bf16=wire_bf16
        )
        assert nvfp4_inv_scale.dtype == torch.float32 and nvfp4_inv_scale.numel() == 1


dep_lamport_reducescatter_ragged_rmsnorm_nvfp4 = DepLamportReducescatterRaggedRmsnormNvfp4()
