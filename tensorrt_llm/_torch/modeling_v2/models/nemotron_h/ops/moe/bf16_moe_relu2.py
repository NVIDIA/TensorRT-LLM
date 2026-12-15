# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUTLASS BF16 Relu2 expert contributions for the Ultra MTP layer."""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.utils import ActivationType


class Bf16MoeRelu2(OpWrapper):
    """Return the local EP window's weighted outputs in the latent space.

    The top-k IDs are global. The target performs the cross-rank reduction.
    Unlike the trunk, the draft uses BF16 weights and no quantization scales.
    """

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(why="first expert window, fused finalize", spec=dict(ep_rank=0, fused=True)),
        Cell(why="last expert window, ordered finalize", spec=dict(ep_rank=3, fused=False)),
    )

    def __call__(
        self,
        latent: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        expert_up: torch.Tensor,
        expert_down: torch.Tensor,
        ep_size: int,
        ep_rank: int,
        use_fused_finalize: bool,
    ) -> torch.Tensor:
        return torch.ops.trtllm.fused_moe(
            latent,
            topk_ids,
            topk_weights,
            expert_up,
            None,
            expert_down,
            None,
            torch.bfloat16,
            [],
            ep_size=ep_size,
            ep_rank=ep_rank,
            activation_type=ActivationType.Relu2,
            use_fused_finalize=use_fused_finalize,
        )[0]

    def reference(
        self,
        latent: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        expert_up: torch.Tensor,
        expert_down: torch.Tensor,
        ep_size: int,
        ep_rank: int,
        use_fused_finalize: bool,
    ) -> torch.Tensor:
        """Accumulate in FP32. The local weight count determines the window size."""
        start = ep_rank * expert_up.shape[0]
        local = topk_ids.long() - start
        result = torch.zeros_like(latent, dtype=torch.float32)
        with true_fp32_matmul():
            for expert in local[(local >= 0) & (local < expert_up.shape[0])].unique().tolist():
                rows, slots = torch.where(local == expert)
                up = F.linear(latent[rows].float(), expert_up[expert].float())
                down = F.linear(up.relu().square(), expert_down[expert].float())
                result[rows] += down * topk_weights[rows, slots, None].float()
        return result.bfloat16()

    def is_valid(
        self,
        latent: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        expert_up: torch.Tensor,
        expert_down: torch.Tensor,
        ep_size: int,
        ep_rank: int,
        use_fused_finalize: bool,
    ) -> None:
        """A global ID outside all EP windows would silently lose its contribution."""
        if not 0 <= ep_rank < ep_size:
            raise ValueError("Invalid BF16 draft expert rank")
        if ((topk_ids < 0) | (topk_ids >= ep_size * expert_up.shape[0])).any():
            raise ValueError("Draft router returned an expert outside all rank windows")


bf16_moe_relu2 = Bf16MoeRelu2()
