# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 fused QKV projection + QK RMSNorm + partial RoPE op wrapper."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.qkv_qk_rope_cute import (
    EPS,
    HEAD_DIM,
    K_DIM,
    N_QKV,
    NUM_HEADS,
    ROT,
    qkv_qk_rope_cute,
    qkv_qk_rope_cute_available,
)
from ...ops.rope import apply_minimax_h3_rotary_emb
from ..kernels.qkv_qk_rope_p2p_cute import (
    HEADS_PER_RANK,
    WORLD_SIZE,
    h3_ulysses_qkv_fmha_out_p2p,
    qkv_qk_rope_p2p_cute,
    qkv_qk_rope_p2p_cute_available,
)


class H3QkvQkNormRope(OpWrapper):
    """Fused QKV BF16 projection + per-head Q/K RMSNorm + partial RoPE for MiniMax-H3 DiT."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "MiniMax-H3 released DiT hidden/head layout with non-power-of-two token count",
            dict(tokens=257),
        ),
    )

    def available(self) -> bool:
        return qkv_qk_rope_cute_available()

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
        """Check load-invariant attention module preconditions once at load time."""
        if not self.available():
            return False
        has_bias = (
            qkv_proj.has_bias
            if hasattr(qkv_proj, "has_bias")
            else getattr(qkv_proj, "bias", None) is not None
        )
        shape = (
            (qkv_proj.out_features, qkv_proj.in_features)
            if hasattr(qkv_proj, "out_features") and hasattr(qkv_proj, "in_features")
            else tuple(qkv_proj.weight.shape)
        )
        return (
            not qkv_proj.has_any_quant
            and qkv_proj.tp_size == 1
            and not has_bias
            and qkv_proj.all_reduce is None
            and shape == (N_QKV, K_DIM)
            and norm_q.weight is not None
            and norm_k.weight is not None
            and tuple(norm_q.weight.shape) == (HEAD_DIM,)
            and tuple(norm_k.weight.shape) == (HEAD_DIM,)
            and local_num_heads == NUM_HEADS
            and local_num_kv_heads == NUM_HEADS
            and head_dim == HEAD_DIM
            and abs(float(norm_q.variance_epsilon) - EPS) <= 1e-12
            and abs(float(norm_k.variance_epsilon) - EPS) <= 1e-12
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
        """Check dynamic per-step tensor preconditions for the fused QKV epilogue."""
        if not enabled or rotary_emb is None:
            return False
        cos, sin = rotary_emb
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 3
            or hidden_states.shape[0] != 1
            or hidden_states.shape[2] != K_DIM
            or weight.dtype != torch.bfloat16
            or norm_q_weight.dtype != torch.bfloat16
            or norm_k_weight.dtype != torch.bfloat16
            or tuple(norm_q_weight.shape) != (HEAD_DIM,)
            or tuple(norm_k_weight.shape) != (HEAD_DIM,)
            or weight.device != hidden_states.device
            or norm_q_weight.device != hidden_states.device
            or norm_k_weight.device != hidden_states.device
            or cos.device != hidden_states.device
            or sin.device != hidden_states.device
            or cos.dtype not in (torch.float32, torch.bfloat16)
            or sin.dtype not in (torch.float32, torch.bfloat16)
            or cos.shape != (hidden_states.shape[1], ROT)
            or sin.shape != (hidden_states.shape[1], ROT)
        ):
            return False
        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (hidden_states, weight, norm_q_weight, norm_k_weight, cos, sin)
        ):
            return False
        return True

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return qkv_qk_rope_cute(x, weight, norm_q_weight, norm_k_weight, cos, sin)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = x.shape[0]
        with true_fp32_matmul():
            qkv = F.linear(x.float(), weight.float()).to(torch.bfloat16)
        hd = NUM_HEADS * HEAD_DIM
        q_2d, k_2d, v_2d = qkv[:, :hd], qkv[:, hd : 2 * hd], qkv[:, 2 * hd :]

        def _rms_fp32(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            tf = t.float()
            return tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()

        q_4d = q_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM)
        k_4d = k_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM)
        cos_f = cos.float()
        sin_f = sin.float()
        q = (
            apply_minimax_h3_rotary_emb(_rms_fp32(q_4d, norm_q_weight), cos_f, sin_f)
            .to(torch.bfloat16)
            .reshape(seq_len, hd)
        )
        k = (
            apply_minimax_h3_rotary_emb(_rms_fp32(k_4d, norm_k_weight), cos_f, sin_f)
            .to(torch.bfloat16)
            .reshape(seq_len, hd)
        )
        return q, k, v_2d.contiguous()

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> None:
        assert x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2 and x.shape[1] == K_DIM
        assert weight.device == x.device and weight.dtype == torch.bfloat16
        assert weight.shape == (N_QKV, K_DIM)
        assert (
            norm_q_weight.device == x.device
            and norm_q_weight.shape == (HEAD_DIM,)
            and norm_q_weight.dtype == torch.bfloat16
        )
        assert (
            norm_k_weight.device == x.device
            and norm_k_weight.shape == (HEAD_DIM,)
            and norm_k_weight.dtype == torch.bfloat16
        )
        assert cos.device == x.device and sin.device == x.device
        assert cos.shape == (x.shape[0], ROT) and sin.shape == (x.shape[0], ROT)
        assert cos.dtype in (torch.float32, torch.bfloat16) and sin.dtype in (
            torch.float32,
            torch.bfloat16,
        )


class H3QkvQkNormRopeP2P(OpWrapper):
    """Fused QKV BF16 projection + QK RMSNorm + partial RoPE + Ulysses-8 symm_mem P2P scatter."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Ulysses-8 sharded MiniMax-H3 DiT fused QKV + QK-Norm + RoPE + P2P scatter",
            dict(tokens=4720, world_size=WORLD_SIZE),
        ),
    )

    def available(self) -> bool:
        return qkv_qk_rope_p2p_cute_available()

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
        """Check load-invariant attention and Ulysses-8 preconditions once at load time."""
        return (
            self.available()
            and ulysses_size == WORLD_SIZE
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
    ) -> bool:
        """Check dynamic per-step tensor preconditions for fused QKV + QK-Norm + RoPE + P2P."""
        if (
            not group_name
            or norm_q_weight.shape != (HEAD_DIM,)
            or norm_k_weight.shape != (HEAD_DIM,)
        ):
            return False
        return h3_qkv_qk_norm_rope.can_use(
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
        group_name: str,
        heads_first: bool = True,
        row_offset: int = -1,
        s_total: int = -1,
        shard_rows_spec: str = "",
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
            row_offset,
            s_total,
            shard_rows_spec,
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
        """Collective reference: run QKV+QK-Norm+RoPE per rank and gather ``rank``'s heads."""
        assert len(per_rank_inputs) == WORLD_SIZE
        hd = NUM_HEADS * HEAD_DIM
        h0 = rank * HEADS_PER_RANK
        h1 = h0 + HEADS_PER_RANK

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
        row_offset: int = -1,
        s_total: int = -1,
        shard_rows_spec: str = "",
    ) -> None:
        assert isinstance(heads_first, bool)
        assert isinstance(group_name, str) and bool(group_name)
        assert isinstance(row_offset, int) and isinstance(s_total, int)
        assert isinstance(shard_rows_spec, str)
        assert x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2 and x.shape[1] == K_DIM
        assert weight.device == x.device and weight.dtype == torch.bfloat16
        assert weight.shape == (N_QKV, K_DIM)
        assert norm_q_weight.device == x.device and norm_q_weight.dtype == torch.bfloat16
        assert norm_k_weight.device == x.device and norm_k_weight.dtype == torch.bfloat16
        assert norm_q_weight.shape == (HEAD_DIM,) and norm_k_weight.shape == (HEAD_DIM,)
        assert cos.device == x.device and sin.device == x.device
        assert cos.shape == (x.shape[0], ROT) and sin.shape == (x.shape[0], ROT)
        assert cos.dtype in (torch.float32, torch.bfloat16) and sin.dtype in (
            torch.float32,
            torch.bfloat16,
        )


h3_qkv_qk_norm_rope = H3QkvQkNormRope()
h3_qkv_qk_norm_rope_p2p = H3QkvQkNormRopeP2P()

__all__ = [
    "H3QkvQkNormRope",
    "H3QkvQkNormRopeP2P",
    "h3_qkv_qk_norm_rope",
    "h3_qkv_qk_norm_rope_p2p",
    "h3_ulysses_qkv_fmha_out_p2p",
]
