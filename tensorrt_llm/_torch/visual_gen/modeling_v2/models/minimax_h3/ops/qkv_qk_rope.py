# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 fused QKV projection + QK RMSNorm + partial RoPE op wrapper."""

from __future__ import annotations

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
from .rope import apply_minimax_h3_rotary_emb


class H3QkvQkNormRope(OpWrapper):
    """Fused QKV BF16 projection + per-head Q/K RMSNorm + partial RoPE for MiniMax-H3 DiT."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            "MiniMax-H3 released DiT hidden/head layout with non-power-of-two token count",
            dict(tokens=257),
        ),
    )

    def available(self, device: torch.device | None = None) -> bool:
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
            or not self.available(hidden_states.device)
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 3
            or hidden_states.shape[0] != 1
            or hidden_states.shape[2] != K_DIM
            or weight.dtype != torch.bfloat16
            or norm_q_weight.dtype != torch.bfloat16
            or norm_k_weight.dtype != torch.bfloat16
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

        cos_f32 = cos.float()
        sin_f32 = sin.float()
        q = _rms_fp32(q_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM), norm_q_weight)
        k = _rms_fp32(k_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM), norm_k_weight)
        q = apply_minimax_h3_rotary_emb(q, cos_f32, sin_f32).reshape(seq_len, hd).to(torch.bfloat16)
        k = apply_minimax_h3_rotary_emb(k, cos_f32, sin_f32).reshape(seq_len, hd).to(torch.bfloat16)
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
        assert norm_q_weight.shape == (HEAD_DIM,) and norm_q_weight.dtype == torch.bfloat16
        assert norm_k_weight.shape == (HEAD_DIM,) and norm_k_weight.dtype == torch.bfloat16
        assert cos.shape == (x.shape[0], ROT) and sin.shape == (x.shape[0], ROT)
        assert cos.dtype in (torch.float32, torch.bfloat16) and sin.dtype in (
            torch.float32,
            torch.bfloat16,
        )


h3_qkv_qk_norm_rope = H3QkvQkNormRope()
