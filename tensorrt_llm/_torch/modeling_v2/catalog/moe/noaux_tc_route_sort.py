# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused ungrouped noaux_tc top-16 routing + moe_sort (`trtllm::noaux_tc_route_sort`)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

_TOP_K = 16
_MAX_M = 256
_MAX_EXPERTS = 1024
_TILE = 128


class NoauxTcRouteSort(OpWrapper):
    """Fused single-group ``noaux_tc`` top-16 routing + ``moe_sort`` (128-row tiles).

    Returns ``(topk_ids, topk_weights, tile_idx_to_expert_idx, total_num_padded_tokens,
    expanded_idx_to_permuted_idx, permuted_idx_to_expanded_idx, num_tokens_per_expert,
    num_non_exiting_ctas)`` matching ``noaux_tc_op`` (1 group) followed by ``moe_sort`` at
    ``tile_tokens_dim=128``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode row, EP16 shard (56 of 896 experts)",
            spec=dict(m=1, experts=896, offset=0, local=56, scale=1.0),
        ),
        Cell(
            why="M=16 graph batch, middle EP shard",
            spec=dict(m=16, experts=896, offset=448, local=112, scale=2.5),
        ),
        Cell(
            why="M=64 decode batch, all 896 experts local",
            spec=dict(m=64, experts=896, offset=0, local=896, scale=1.0),
        ),
        Cell(
            why="M=256 upper limit of fused route+sort",
            spec=dict(m=256, experts=512, offset=128, local=128, scale=1.5),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.noaux_tc_route_sort`` (``kimi_k3_routing``). Fixed to ``top_k=16``
    and ``tile_tokens_dim=128``. Requires contiguous 16-byte-aligned FP32 ``logits [1..256, E]``
    with ``E % 128 == 0`` and ``E <= 1024``, contiguous FP32 ``e_score_correction_bias [E]``,
    and ``0 <= local_expert_offset``, ``local_expert_offset + local_num_experts <= E``.
    """

    def __call__(
        self,
        logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        local_expert_offset: int,
        local_num_experts: int,
    ) -> tuple[torch.Tensor, ...]:
        return torch.ops.trtllm.noaux_tc_route_sort(
            logits,
            e_score_correction_bias,
            routed_scaling_factor,
            local_expert_offset,
            local_num_experts,
        )

    def reference(
        self,
        logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        local_expert_offset: int,
        local_num_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(topk_ids, topk_weights)`` in ``noaux_tc_op`` arithmetic (ties -> lower expert id)."""
        del local_expert_offset, local_num_experts
        scores = 0.5 * torch.tanh(0.5 * logits.float()) + 0.5
        choice = scores + e_score_correction_bias.float()
        ids = torch.sort(choice, dim=-1, descending=True, stable=True).indices[:, :_TOP_K]
        weights = torch.gather(scores, 1, ids).double()
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * routed_scaling_factor
        return ids.to(torch.int32), weights.float()

    def is_valid(
        self,
        logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        local_expert_offset: int,
        local_num_experts: int,
    ) -> None:
        del routed_scaling_factor
        assert logits.dim() == 2 and e_score_correction_bias.dim() == 1
        m, e = logits.shape
        assert 0 < m <= _MAX_M, f"M must be in 1..{_MAX_M}, got {m}"
        assert 0 < e <= _MAX_EXPERTS and e % 128 == 0, (
            f"num_experts must be a multiple of 128 up to {_MAX_EXPERTS}, got {e}"
        )
        assert e_score_correction_bias.shape == (e,)
        assert 0 <= local_expert_offset and local_num_experts > 0
        assert local_expert_offset + local_num_experts <= e
        assert logits.dtype == torch.float32 and e_score_correction_bias.dtype == torch.float32, (
            "logits and e_score_correction_bias must be float32"
        )
        assert all(
            t.is_cuda and t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (logits, e_score_correction_bias)
        ), "logits and bias must be contiguous 16-byte-aligned CUDA FP32 tensors"


noaux_tc_route_sort = NoauxTcRouteSort()
