# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared SM100 BF16 QKV+QK-Norm+RoPE and Ulysses P2P op-wrapper base classes."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ..kernels.qkv_qk_rope_cute import (
    EPS,
    HEAD_DIM,
    K_DIM,
    N_QKV,
    NUM_HEADS,
    ROT,
    qkv_qk_rope_cute,
    qkv_qk_rope_cute_available,
)
from .qkv_qk_rope import H3QkvQkNormRope as _StockH3QkvQkNormRope
from .rope import apply_minimax_h3_rotary_emb


class H3Sm100QkvQkNormRope(_StockH3QkvQkNormRope):
    """SM100/SM103 fused QKV + per-head Q/K RMSNorm + partial RoPE wrapper."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    def __init__(
        self,
        *,
        available_fn: Callable[[], bool] | None = None,
        kernel_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        self._available_fn = available_fn
        self._kernel_fn = kernel_fn

    def available(self, device: torch.device | None = None) -> bool:
        if self._available_fn is not None:
            return self._available_fn()
        return qkv_qk_rope_cute_available(device)

    def supports_module(
        self,
        *,
        qkv_proj,
        norm_q,
        norm_k,
        local_num_heads: int,
        local_num_kv_heads: int,
        head_dim: int,
    ) -> bool:
        return (
            super().supports_module(
                qkv_proj=qkv_proj,
                norm_q=norm_q,
                norm_k=norm_k,
                local_num_heads=local_num_heads,
                local_num_kv_heads=local_num_kv_heads,
                head_dim=head_dim,
            )
            and tuple(norm_q.weight.shape) == (HEAD_DIM,)
            and tuple(norm_k.weight.shape) == (HEAD_DIM,)
        )

    def can_use(
        self,
        *,
        enabled: bool,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> bool:
        if tuple(norm_q_weight.shape) != (HEAD_DIM,) or tuple(norm_k_weight.shape) != (HEAD_DIM,):
            return False
        return super().can_use(
            enabled=enabled,
            weight=weight,
            norm_q_weight=norm_q_weight,
            norm_k_weight=norm_k_weight,
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
        )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fn = self._kernel_fn if self._kernel_fn is not None else qkv_qk_rope_cute
        return fn(x, weight, norm_q_weight, norm_k_weight, cos, sin)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> None:
        super().is_valid(x, weight, norm_q_weight, norm_k_weight, cos, sin)
        assert norm_q_weight.device == x.device and norm_k_weight.device == x.device
        assert cos.device == x.device and sin.device == x.device


class H3Sm100QkvQkNormRopeP2PBase(OpWrapper):
    """Shared validation and collective reference for SM100 Ulysses QKV+P2P scatter wrappers."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    SUPPORTED_WORLD_SIZES: frozenset[int] = frozenset({4, 8})

    def available(self) -> bool:
        raise NotImplementedError

    def supports_module(
        self,
        *,
        qkv_proj,
        norm_q,
        norm_k,
        local_num_heads: int,
        local_num_kv_heads: int,
        head_dim: int,
        ulysses_size: int,
        tp_size: int,
        group_name: str | None,
        inner_heads_first: bool,
        inner_supports_fused_qkv: bool,
        has_forward_from_qkv: bool,
    ) -> bool:
        del inner_heads_first
        if not self.available():
            return False
        return (
            ulysses_size in self.SUPPORTED_WORLD_SIZES
            and tp_size == 1
            and bool(group_name)
            and has_forward_from_qkv
            and not inner_supports_fused_qkv
            and h3_qkv_qk_norm_rope.supports_module(
                qkv_proj=qkv_proj,
                norm_q=norm_q,
                norm_k=norm_k,
                local_num_heads=local_num_heads,
                local_num_kv_heads=local_num_kv_heads,
                head_dim=head_dim,
            )
        )

    def _can_use_p2p(
        self,
        *,
        enabled: bool,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
        group_name: str | None,
        world_size: int,
    ) -> bool:
        if not group_name or world_size not in self.SUPPORTED_WORLD_SIZES:
            return False
        return h3_qkv_qk_norm_rope.can_use(
            enabled=enabled,
            weight=weight,
            norm_q_weight=norm_q_weight,
            norm_k_weight=norm_k_weight,
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
        )

    def _reference_p2p(
        self,
        per_rank_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        rank: int,
        heads_first: bool = True,
    ) -> torch.Tensor:
        world_size = len(per_rank_inputs)
        assert world_size in self.SUPPORTED_WORLD_SIZES
        heads_per_rank = NUM_HEADS // world_size
        hd = NUM_HEADS * HEAD_DIM
        h0 = rank * heads_per_rank
        h1 = h0 + heads_per_rank

        def _per_head_rms(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            tf = t.float()
            return tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()

        q_shards, k_shards, v_shards = [], [], []
        for x, cos, sin in per_rank_inputs:
            seq_len = x.shape[0]
            with true_fp32_matmul():
                qkv = F.linear(x.float(), weight.float()).to(torch.bfloat16)
            q_4d = qkv[:, :hd].view(1, seq_len, NUM_HEADS, HEAD_DIM)
            k_4d = qkv[:, hd : 2 * hd].view(1, seq_len, NUM_HEADS, HEAD_DIM)
            v_4d = qkv[:, 2 * hd :].view(1, seq_len, NUM_HEADS, HEAD_DIM)
            cos_f, sin_f = cos.float(), sin.float()
            q_4d = apply_minimax_h3_rotary_emb(_per_head_rms(q_4d, norm_q_weight), cos_f, sin_f).to(
                torch.bfloat16
            )
            k_4d = apply_minimax_h3_rotary_emb(_per_head_rms(k_4d, norm_k_weight), cos_f, sin_f).to(
                torch.bfloat16
            )
            q_shards.append(q_4d[:, :, h0:h1, :])
            k_shards.append(k_4d[:, :, h0:h1, :])
            v_shards.append(v_4d[:, :, h0:h1, :])

        q_cat = torch.cat(q_shards, dim=1)
        k_cat = torch.cat(k_shards, dim=1)
        v_cat = torch.cat(v_shards, dim=1)
        if heads_first:
            q_cat = q_cat.transpose(1, 2)
            k_cat = k_cat.transpose(1, 2)
            v_cat = v_cat.transpose(1, 2)
        return torch.stack((q_cat.contiguous(), k_cat.contiguous(), v_cat.contiguous()), dim=0)

    def _validate_common_p2p(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        group_name: str,
        heads_first: bool,
    ) -> None:
        assert isinstance(heads_first, bool)
        assert isinstance(group_name, str) and bool(group_name)
        h3_qkv_qk_norm_rope.is_valid(x, weight, norm_q_weight, norm_k_weight, cos, sin)


h3_qkv_qk_norm_rope = H3Sm100QkvQkNormRope()

__all__ = [
    "Arch",
    "Cell",
    "EPS",
    "HEAD_DIM",
    "K_DIM",
    "N_QKV",
    "NUM_HEADS",
    "ROT",
    "H3Sm100QkvQkNormRope",
    "H3Sm100QkvQkNormRopeP2PBase",
    "h3_qkv_qk_norm_rope",
]
