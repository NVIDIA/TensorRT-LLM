# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM's fused top-k reduction, shared expert and residual adds, and RMSNorm."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class GlmTopkReduceAddRmsNorm(OpWrapper):
    """Consume an already weighted FC2 plane before the next launch reuses it."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (Cell(why="deferred top-k on GLM decode", spec=dict(rows=37, topk=8, hidden=6144)),)

    def __call__(
        self,
        plane: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        enable_pdl: bool,
    ) -> None:
        from ...kernels.moe.topk_reduce_add_rmsnorm import topk_reduce_add_rmsnorm

        topk_reduce_add_rmsnorm(plane, shared, residual, weight, eps, enable_pdl=enable_pdl)

    def is_valid(
        self,
        plane: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        enable_pdl: bool,
    ) -> None:
        rows, top_k, hidden = plane.shape
        assert rows > 0 and top_k > 0 and shared.shape == residual.shape == (rows, hidden)
        assert weight.shape == (hidden,)
        assert shared.data_ptr() != residual.data_ptr(), "shared and residual must not alias"
        for t in (plane, shared, residual, weight):
            assert t.device == plane.device and t.dtype == torch.bfloat16 and t.is_contiguous()
            assert t.data_ptr() % 16 == 0

    def reference(self, plane, shared, residual, weight, eps, *, enable_pdl) -> None:
        routed = plane[:, 0].float()
        for pick in range(1, plane.shape[1]):
            routed.add_(plane[:, pick])
        h = (shared + routed.bfloat16()).float() + residual.float()
        residual.copy_(h)
        shared.copy_(h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps) * weight.float())


glm_topk_reduce_add_rmsnorm = GlmTopkReduceAddRmsNorm()
