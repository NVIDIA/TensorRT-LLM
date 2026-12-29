# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 SM100/u4 fused QKV projection + QK RMSNorm + partial RoPE + P2P op wrappers."""

from __future__ import annotations

import torch

from ...ops.qkv_qk_rope_sm100 import (
    NUM_HEADS,
    Cell,
    H3Sm100QkvQkNormRopeP2PBase,
    h3_qkv_qk_norm_rope,
)
from ...ops.qkv_qk_rope_sm100 import H3Sm100QkvQkNormRope as H3QkvQkNormRope
from ..kernels.qkv_qk_rope_p2p_cute import (
    HEAD_DIM,
    SUPPORTED_WORLD_SIZES,
    WORLD_SIZE,
    qkv_qk_rope_p2p_cute,
    qkv_qk_rope_p2p_cute_available,
    qkv_qk_rope_p2p_split_cute,
    qkv_qk_rope_p2p_split_slot_cute,
)
from ..kernels.ulysses_p2p_scatter import unpack_split_qkv


class H3QkvQkNormRopeP2P(H3Sm100QkvQkNormRopeP2PBase):
    """Fused QKV BF16 projection + QK RMSNorm + partial RoPE + Ulysses-4/8 symm_mem P2P scatter."""

    SUPPORTED_WORLD_SIZES = frozenset(SUPPORTED_WORLD_SIZES)
    CELLS = (
        Cell(
            "Ulysses-4 sharded MiniMax-H3 DiT fused QKV + QK-Norm + RoPE + P2P scatter",
            dict(tokens=9440, world_size=4),
        ),
        Cell(
            "Ulysses-8 sharded MiniMax-H3 DiT fused QKV + QK-Norm + RoPE + P2P scatter",
            dict(tokens=4720, world_size=8),
        ),
    )

    def available(self) -> bool:
        return qkv_qk_rope_p2p_cute_available()

    def can_use(
        self,
        *,
        enabled: bool,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
        group_name: str | None,
        world_size: int = WORLD_SIZE,
    ) -> bool:
        return self._can_use_p2p(
            enabled=enabled,
            weight=weight,
            norm_q_weight=norm_q_weight,
            norm_k_weight=norm_k_weight,
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
            group_name=group_name,
            world_size=world_size,
        )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        group_name: str,
        heads_first: bool = True,
        world_size: int = WORLD_SIZE,
        local_heads: int = 0,
        o1: int = 0,
        o2: int = 0,
        o3: int = 0,
        s_total: int = 0,
        row_offset: int = -1,
    ) -> torch.Tensor:
        return qkv_qk_rope_p2p_cute(
            x,
            weight,
            norm_q_weight,
            norm_k_weight,
            cos,
            sin,
            group_name,
            heads_first,
            world_size,
            local_heads,
            o1,
            o2,
            o3,
            s_total,
            row_offset,
        )

    def forward_split(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        group_name: str,
        world_size: int = 4,
        tail_heads: int = 2,
        local_heads: int = 0,
        o1: int = 0,
        o2: int = 0,
        o3: int = 0,
        s_total: int = 0,
        row_offset: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused QKV+QK-Norm+RoPE+P2P scattering directly into contiguous ``(qkv0, qkv1)`` NHD chunks."""
        packed = qkv_qk_rope_p2p_split_cute(
            x,
            weight,
            norm_q_weight,
            norm_k_weight,
            cos,
            sin,
            group_name,
            world_size,
            tail_heads,
            local_heads,
            o1,
            o2,
            o3,
            s_total,
            row_offset,
        )
        eff_local_heads = local_heads if local_heads > 0 else NUM_HEADS // world_size
        eff_s_total = s_total if s_total > 0 else x.shape[0] * world_size
        return unpack_split_qkv(
            packed,
            1,
            eff_s_total,
            eff_local_heads - tail_heads,
            eff_local_heads,
            HEAD_DIM,
        )

    def forward_split_slot(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        group_name: str,
        world_size: int = 4,
        tail_heads: int = 2,
        local_heads: int = 0,
        o1: int = 0,
        o2: int = 0,
        o3: int = 0,
        layer_idx: int = -1,
    ) -> torch.Tensor:
        """Zero-guard split/frac QKV+QK-Norm+RoPE+P2P returning a constant ``(1,)`` uint8 token."""
        return qkv_qk_rope_p2p_split_slot_cute(
            x,
            weight,
            norm_q_weight,
            norm_k_weight,
            cos,
            sin,
            group_name,
            world_size,
            tail_heads,
            local_heads,
            o1,
            o2,
            o3,
            layer_idx,
        )

    def reference(
        self,
        per_rank_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        rank: int,
        heads_first: bool = True,
    ) -> torch.Tensor:
        return self._reference_p2p(
            per_rank_inputs, weight, norm_q_weight, norm_k_weight, rank, heads_first=heads_first
        )

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        group_name: str,
        heads_first: bool = True,
        world_size: int = WORLD_SIZE,
        local_heads: int = 0,
        o1: int = 0,
        o2: int = 0,
        o3: int = 0,
        s_total: int = 0,
        row_offset: int = -1,
    ) -> None:
        assert world_size in SUPPORTED_WORLD_SIZES
        self._validate_common_p2p(
            x, weight, norm_q_weight, norm_k_weight, cos, sin, group_name, heads_first
        )
        if local_heads > 0 or o1 > 0 or o2 > 0 or o3 > 0:
            assert world_size == 4 and 0 < o1 < o2 < o3 < NUM_HEADS
            assert local_heads in (o1, o2 - o1, o3 - o2, NUM_HEADS - o3)
        eff_s_total = s_total if s_total > 0 else x.shape[0] * world_size
        if row_offset >= 0:
            assert row_offset + x.shape[0] <= eff_s_total


h3_qkv_qk_norm_rope_p2p = H3QkvQkNormRopeP2P()

__all__ = [
    "H3QkvQkNormRope",
    "H3QkvQkNormRopeP2P",
    "h3_qkv_qk_norm_rope",
    "h3_qkv_qk_norm_rope_p2p",
]
