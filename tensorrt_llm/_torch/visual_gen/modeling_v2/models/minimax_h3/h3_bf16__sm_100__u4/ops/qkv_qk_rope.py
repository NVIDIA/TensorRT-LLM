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
    SUPPORTED_WORLD_SIZES,
    WORLD_SIZE,
    qkv_qk_rope_p2p_cute,
    qkv_qk_rope_p2p_cute_available,
    qkv_qk_rope_p2p_frac_slot_cute,
    qkv_qk_rope_p2p_split_cute,
    qkv_qk_rope_p2p_split_slot_cute,
)
from ..kernels.ulysses_p2p_scatter import unpack_split_qkv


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
    """Fused QKV BF16 projection + QK RMSNorm + partial RoPE + Ulysses-4/8 symm_mem P2P scatter."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Ulysses-4 sharded MiniMax-H3 DiT fused QKV + QK-Norm + RoPE + P2P scatter",
            dict(tokens=9440, world_size=4),
        ),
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
        """Check load-invariant attention and Ulysses-4/8 preconditions once at load time."""
        return (
            self.available()
            and ulysses_size in SUPPORTED_WORLD_SIZES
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
        world_size: int = WORLD_SIZE,
    ) -> bool:
        """Check dynamic per-step tensor preconditions for fused QKV + QK-Norm + RoPE + P2P."""
        if (
            not group_name
            or world_size not in SUPPORTED_WORLD_SIZES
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

    def forward_frac_slot(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        group_name: str,
        *,
        o1: int,
        o2: int,
        o3: int,
        o4: int,
        h_int_local: int,
        h_int_max: int,
        local_head_offset: int,
        q1: int,
        q2: int,
        q3: int,
        q4: int,
        s_total: int = 0,
        row_offset: int = -1,
        layer_idx: int = -1,
    ) -> torch.Tensor:
        """Explicit fractional-Q QKV+QK-Norm+RoPE+P2P returning a ``(1,)`` uint8 slot token."""
        return qkv_qk_rope_p2p_frac_slot_cute(
            x,
            weight,
            norm_q_weight,
            norm_k_weight,
            cos,
            sin,
            group_name,
            o1,
            o2,
            o3,
            o4,
            h_int_local,
            h_int_max,
            local_head_offset,
            q1,
            q2,
            q3,
            q4,
            s_total,
            row_offset,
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
        """Collective reference: run QKV+QK-Norm+RoPE per rank and gather ``rank``'s heads."""
        world_size = len(per_rank_inputs)
        assert world_size in SUPPORTED_WORLD_SIZES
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
        assert isinstance(heads_first, bool)
        assert world_size in SUPPORTED_WORLD_SIZES
        assert isinstance(group_name, str) and bool(group_name)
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
        if local_heads > 0 or o1 > 0 or o2 > 0 or o3 > 0:
            assert world_size == 4 and 0 < o1 < o2 < o3 < NUM_HEADS
            assert local_heads in (o1, o2 - o1, o3 - o2, NUM_HEADS - o3)
        eff_s_total = s_total if s_total > 0 else x.shape[0] * world_size
        if row_offset >= 0:
            assert row_offset + x.shape[0] <= eff_s_total


h3_qkv_qk_norm_rope = H3QkvQkNormRope()
h3_qkv_qk_norm_rope_p2p = H3QkvQkNormRopeP2P()
