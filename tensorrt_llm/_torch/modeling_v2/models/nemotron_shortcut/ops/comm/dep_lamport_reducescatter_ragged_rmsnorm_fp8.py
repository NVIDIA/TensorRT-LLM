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
    CELLS = (Cell(why="ragged DEP RS+RMSNorm+FP8", spec=dict(sizes=[3, 1], latent=128)),)

    def __call__(
        self,
        mixed: torch.Tensor,
        sizes: list[int],
        norm_weight: torch.Tensor,
        eps: float,
        fp8_scale: torch.Tensor,
        lam: DepLamportRagged,
        *,
        wire_bf16: bool | None = None,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_bf16 = dep_lamport_reducescatter_ragged_rmsnorm.reference(
            rank_partials, sizes, norm_weight, eps, rank
        )
        q = (out_bf16.float() / fp8_scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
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
        wire_bf16: bool | None = None,
    ) -> None:
        dep_lamport_reducescatter_ragged_rmsnorm.is_valid(
            mixed, sizes, norm_weight, eps, lam, wire_bf16=wire_bf16
        )
        assert fp8_scale.dtype == torch.float32 and fp8_scale.numel() == 1


dep_lamport_reducescatter_ragged_rmsnorm_fp8 = DepLamportReducescatterRaggedRmsnormFp8()
