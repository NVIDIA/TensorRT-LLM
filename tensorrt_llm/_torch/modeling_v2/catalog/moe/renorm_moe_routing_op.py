# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Renormalized MoE routing: top-k over raw router logits, then fp32 softmax over the k winners."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class RenormMoeRoutingOp(OpWrapper):
    """`norm_topk_prob=True` MoE routing. Returns `(topk_ids, topk_weights)` (ids first).

    Per token: `ids` (`[T, topk]` int32) are the `topk` largest `router_logits` ranked
    in the logits' own dtype with ties broken toward the lower expert index (stable
    descending sort); `weights` (`[T, topk]` in `output_dtype`, default fp32) are the
    fp32 softmax over those `topk` logits cast to `output_dtype`.

    Fusion boundary: routing only. The router GEMM and expert parallelism are the caller's.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode 1 token, 128 experts top-4, fp32 logits -> bf16 weights",
            spec=dict(
                tokens=1,
                num_experts=128,
                topk=4,
                logits_dtype=torch.float32,
                output_dtype=torch.bfloat16,
                dist="randn",
            ),
        ),
        Cell(
            why="prefill 2048 tokens, 512 experts top-10, bf16 logits -> bf16 weights (at 512 ceiling)",
            spec=dict(
                tokens=2048,
                num_experts=512,
                topk=10,
                logits_dtype=torch.bfloat16,
                output_dtype=torch.bfloat16,
                dist="randn",
            ),
        ),
        Cell(
            why="coarse integer logits (0..2): dense ties inside top-k break to lower index",
            spec=dict(
                tokens=256,
                num_experts=128,
                topk=4,
                logits_dtype=torch.float32,
                output_dtype=torch.bfloat16,
                dist="coarse",
            ),
        ),
        Cell(
            why="max topk ceiling (16) with default fp32 output dtype and fp16 logits",
            spec=dict(
                tokens=64,
                num_experts=64,
                topk=16,
                logits_dtype=torch.float16,
                output_dtype=None,
                dist="randn",
            ),
        ),
        Cell(
            why="past the 8192-block grid cap (32769 rows): warps loop across rows",
            spec=dict(
                tokens=32769,
                num_experts=128,
                topk=4,
                logits_dtype=torch.float32,
                output_dtype=torch.bfloat16,
                dist="randn",
            ),
        ),
    )

    note = """
    Preconditions enforced by the op: `router_logits` 2-D CUDA bf16/fp16/fp32;
    `output_dtype` fp32, bf16, or None (fp16 raises); `topk <= 16`; `num_experts <= 512`.

    Silent hazards guarded in `is_valid`:
    - non-contiguous `router_logits` (the kernel reads from `data_ptr()` as dense `[T, E]`)
    - `topk > num_experts` (surplus slots return duplicated expert 0 at weight 0)
    """

    def __call__(
        self,
        router_logits: torch.Tensor,
        topk: int,
        output_dtype: Optional[torch.dtype] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.renorm_moe_routing_op(router_logits, topk, output_dtype)

    def reference(
        self,
        router_logits: torch.Tensor,
        topk: int,
        output_dtype: Optional[torch.dtype] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stable descending sort in the logits' dtype, fp32 softmax over the k winners, then cast."""
        order = torch.sort(router_logits, dim=-1, descending=True, stable=True).indices[:, :topk]
        selected = torch.gather(router_logits, 1, order).float()
        e = torch.exp(selected - selected.max(-1, keepdim=True).values)
        weights = e / e.sum(-1, keepdim=True)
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


renorm_moe_routing_op = RenormMoeRoutingOp()
