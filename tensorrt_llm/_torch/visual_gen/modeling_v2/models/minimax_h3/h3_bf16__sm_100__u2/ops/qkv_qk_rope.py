# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 SM100/u2 fused QKV projection + QK RMSNorm + partial RoPE op wrappers."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...ops.qkv_qk_rope_sm100 import H3Sm100QkvQkNormRope
from ...ops.rope import apply_minimax_h3_rotary_emb
from ..kernels.qkv_qk_rope_cute import (
    EPS,
    HALF_HEADS,
    HEAD_DIM,
    K_DIM,
    N_QKV,
    NUM_HEADS,
    ROT,
    qkv_qk_rope_cute,
    qkv_qk_rope_cute_available,
    qkv_qk_rope_u2_peer_first_available,
    qkv_qk_rope_u2_peer_first_norm_available,
)
from .ulysses_qkv import u2_qkv_qk_norm_rope_ce, u2_qkv_qk_norm_rope_ce_with_norm


class H3QkvQkNormRope(H3Sm100QkvQkNormRope):
    """SM100/u2 fused QKV+QK-Norm+RoPE wrapper bound to the u2 CuTe kernel."""

    def __init__(self) -> None:
        super().__init__(
            available_fn=qkv_qk_rope_cute_available,
            kernel_fn=qkv_qk_rope_cute,
        )


h3_qkv_qk_norm_rope = H3QkvQkNormRope()


class H3QkvQkNormRopeUlysses2Ce(OpWrapper):
    """Fused 2-rank Ulysses QKV+QK-Norm+RoPE writing directly into NHD recv buffers + CE push."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "MiniMax-H3 released DiT 2-rank Ulysses zero-layout QKV + CE exchange",
            dict(tokens=129),
        ),
    )

    def available(self) -> bool:
        return qkv_qk_rope_u2_peer_first_available()

    def available_with_norm(self) -> bool:
        return qkv_qk_rope_u2_peer_first_norm_available()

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
        return (
            self.available()
            and norm_q_weight.shape == (HEAD_DIM,)
            and norm_k_weight.shape == (HEAD_DIM,)
            and h3_qkv_qk_norm_rope.can_use(
                enabled=enabled,
                weight=weight,
                norm_q_weight=norm_q_weight,
                norm_k_weight=norm_k_weight,
                hidden_states=hidden_states,
                rotary_emb=rotary_emb,
            )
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
        *,
        overlap_qkv: bool = True,
        m0: int = -1,
        m1: int = -1,
        h0: int = HALF_HEADS,
        local_heads: int = HALF_HEADS,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_full = u2_qkv_qk_norm_rope_ce(
            x,
            weight,
            norm_q_weight,
            norm_k_weight,
            cos,
            sin,
            group_name,
            overlap_qkv,
            m0,
            m1,
            h0,
            local_heads,
        )
        return qkv_full[0:1], qkv_full[1:2], qkv_full[2:3]

    def forward_with_norm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        group_name: str,
        *,
        overlap_qkv: bool = True,
        valid_seq_len: int | None = None,
        m0: int = -1,
        m1: int = -1,
        h0: int = HALF_HEADS,
        local_heads: int = HALF_HEADS,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vlen = -1 if valid_seq_len is None else valid_seq_len
        qkv_full, qk_max = u2_qkv_qk_norm_rope_ce_with_norm(
            x,
            weight,
            norm_q_weight,
            norm_k_weight,
            cos,
            sin,
            group_name,
            overlap_qkv,
            vlen,
            m0,
            m1,
            h0,
            local_heads,
        )
        return qkv_full[0:1], qkv_full[1:2], qkv_full[2:3], qk_max

    def reference(
        self,
        per_rank_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-head FP32 QKV+QK-Norm+RoPE for all ranks and gather rank's head shard."""
        hd = NUM_HEADS * HEAD_DIM

        def _per_head_rms(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            tf = t.float()
            return (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(
                torch.bfloat16
            )

        per_rank_qkv = []
        for x, cos, sin in per_rank_inputs:
            seq_len = x.shape[0]
            with true_fp32_matmul():
                qkv = F.linear(x.float(), weight.float()).to(torch.bfloat16)
            q_4d = qkv[:, :hd].view(1, seq_len, NUM_HEADS, HEAD_DIM)
            k_4d = qkv[:, hd : 2 * hd].view(1, seq_len, NUM_HEADS, HEAD_DIM)
            v_4d = qkv[:, 2 * hd :].view(1, seq_len, NUM_HEADS, HEAD_DIM).contiguous()
            q = apply_minimax_h3_rotary_emb(_per_head_rms(q_4d, norm_q_weight), cos, sin)
            k = apply_minimax_h3_rotary_emb(_per_head_rms(k_4d, norm_k_weight), cos, sin)
            per_rank_qkv.append((q, k, v_4d))
        half = NUM_HEADS // 2
        q_out, k_out, v_out = (
            torch.cat(
                [qkv[i][:, :, rank * half : (rank + 1) * half, :] for qkv in per_rank_qkv],
                dim=1,
            )
            for i in range(3)
        )
        return q_out, k_out, v_out

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        group_name: str,
        *,
        overlap_qkv: bool = True,
        m0: int = -1,
        m1: int = -1,
        h0: int = HALF_HEADS,
        local_heads: int = HALF_HEADS,
    ) -> None:
        del overlap_qkv, m0, m1, h0, local_heads
        assert isinstance(group_name, str) and len(group_name) > 0
        assert x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2 and x.shape[1] == K_DIM
        assert weight.device == x.device and weight.dtype == torch.bfloat16
        assert weight.shape == (N_QKV, K_DIM)
        assert norm_q_weight.shape == (HEAD_DIM,) and norm_q_weight.dtype == torch.bfloat16
        assert norm_k_weight.shape == (HEAD_DIM,) and norm_k_weight.dtype == torch.bfloat16
        assert cos.shape == (x.shape[0], ROT) and sin.shape == (x.shape[0], ROT)


h3_qkv_qk_norm_rope_u2_ce = H3QkvQkNormRopeUlysses2Ce()
