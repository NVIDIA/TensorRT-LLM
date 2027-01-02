# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Default MoE routing: softmax over all experts, then top-k selection."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class DefaultMoeRoutingOp(OpWrapper):
    """Softmax-then-top-k MoE routing. Returns `(topk_ids, topk_weights)` (ids first).

    Per token: `probs = softmax(router_logits)` in fp32 after ranking in `router_logits.dtype`;
    `ids` (`[T, topk]` int32) are the `topk` largest experts with ties broken toward the lower
    expert index; `weights` (`[T, topk]` in `output_dtype`, default fp32) are those un-renormalized
    softmax probabilities (so each row sums to `< 1` when `topk < num_experts`).

    Fusion boundary: routing only. The router GEMM and expert parallelism are the caller's.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode single token, 128 experts top-8, fp32 logits -> fp32 weights",
            spec=dict(
                tokens=1,
                num_experts=128,
                topk=8,
                logits_dtype=torch.float32,
                output_dtype=torch.float32,
                dist="randn",
            ),
        ),
        Cell(
            why="decode batch 32, 128 experts top-8, bf16 logits -> bf16 weights",
            spec=dict(
                tokens=32,
                num_experts=128,
                topk=8,
                logits_dtype=torch.bfloat16,
                output_dtype=torch.bfloat16,
                dist="randn",
            ),
        ),
        Cell(
            why="prefill 2048 tokens, 256 experts top-8, fp16 logits -> default fp32 weights",
            spec=dict(
                tokens=2048,
                num_experts=256,
                topk=8,
                logits_dtype=torch.float16,
                output_dtype=None,
                dist="randn",
            ),
        ),
        Cell(
            why="coarse integer logits (0..2): ties inside top-k break to lower expert index",
            spec=dict(
                tokens=64,
                num_experts=64,
                topk=4,
                logits_dtype=torch.float32,
                output_dtype=torch.float32,
                dist="coarse",
            ),
        ),
    )

    note = """
    Shares `invokeCustomMoeRouting<..., DoSoftmaxBeforeTopK=true>` with `renorm_moe_routing_op`.
    Preconditions enforced by the op: `router_logits` 2-D CUDA bf16/fp16/fp32;
    `output_dtype` fp32, bf16, or None (fp16 raises); `topk <= 16`; `num_experts <= 512`.

    Silent hazards guarded in `is_valid`:
    - non-contiguous `router_logits` (read from `data_ptr()` as dense `[T, E]`)
    - `topk > num_experts` (surplus slots duplicate expert 0)
    """

    def __call__(
        self,
        router_logits: torch.Tensor,
        topk: int,
        output_dtype: Optional[torch.dtype] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.default_moe_routing_op(router_logits, topk, output_dtype)

    def reference(
        self,
        router_logits: torch.Tensor,
        topk: int,
        output_dtype: Optional[torch.dtype] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stable descending sort in the logits' dtype for `ids`, fp32 softmax over all experts."""
        order = torch.sort(router_logits, dim=-1, descending=True, stable=True).indices[:, :topk]
        logits_f = router_logits.float()
        e = torch.exp(logits_f - logits_f.max(-1, keepdim=True).values)
        probs = e / e.sum(-1, keepdim=True)
        weights = torch.gather(probs, 1, order)
        return order.to(torch.int32), weights.to(output_dtype or torch.float32)

    def is_valid(
        self,
        router_logits: torch.Tensor,
        topk: int,
        output_dtype: Optional[torch.dtype] = None,
    ) -> None:
        assert router_logits.is_contiguous(), (
            "router_logits must be contiguous; a strided view is read as dense and silently gives wrong routing"
        )
        assert topk <= router_logits.shape[-1], (
            f"topk ({topk}) exceeds num_experts ({router_logits.shape[-1]}); surplus slots duplicate expert 0"
        )


default_moe_routing_op = DefaultMoeRoutingOp()
