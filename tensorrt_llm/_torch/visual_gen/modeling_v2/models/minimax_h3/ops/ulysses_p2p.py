# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrappers for Ulysses-8 fused QKV+RoPE+P2P scatter and coalesced NHD out-scatter."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ..kernels.qkv_qk_rope_cute import EPS, HEAD_DIM, K_DIM, N_QKV, NUM_HEADS, ROT
from ..kernels.qkv_qk_rope_p2p_cute import (
    HEADS_PER_RANK,
    WORLD_SIZE,
    qkv_qk_rope_p2p_cute,
    qkv_qk_rope_p2p_cute_available,
)
from ..kernels.ulysses_p2p_scatter import (
    ULYSSES_P2P_HEAD_DIM,
    cleanup_ulysses_workspaces,
    register_ulysses_group,
)
from ..kernels.ulysses_p2p_scatter import h3_ulysses_p2p_out as _ulysses_p2p_out_kernel
from ..kernels.ulysses_p2p_scatter import h3_ulysses_p2p_qkv as _ulysses_p2p_qkv_kernel
from .qkv_qk_rope import h3_qkv_qk_norm_rope
from .rope import apply_minimax_h3_rotary_emb


def register_ulysses_p2p_group(group_name: str, group: dist.ProcessGroup) -> None:
    """Register a Ulysses ProcessGroup for symmetric-memory P2P scatter."""
    register_ulysses_group(group_name, group)


def cleanup_ulysses_p2p_workspaces(group_name: str | None = None) -> None:
    """Release cached symmetric-memory P2P workspaces (all groups when ``group_name`` is None)."""
    cleanup_ulysses_workspaces(group_name)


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
    ) -> torch.Tensor:
        return qkv_qk_rope_p2p_cute(
            x, weight, norm_q_weight, norm_k_weight, cos, sin, group_name, heads_first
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
    ) -> None:
        assert isinstance(heads_first, bool)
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


h3_qkv_qk_norm_rope_p2p = H3QkvQkNormRopeP2P()


class H3UlyssesP2PQkv(OpWrapper):
    """Symmetric-memory P2P scatter for Ulysses QKV head-to-sequence exchange.

    Replaces QKV packing, NCCL all-to-all, and post-unscatter with a single
    coalesced Triton peer-scatter and device barrier. Falls back inside the
    custom op to NCCL all-to-all if symmetric memory is unavailable.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="Ulysses-8 BF16 QKV P2P scatter into HND layout",
            spec=dict(heads=56, dim=ULYSSES_P2P_HEAD_DIM, world_size=8, heads_first=True),
        ),
        Cell(
            why="Ulysses-8 BF16 QKV P2P scatter into NHD layout",
            spec=dict(heads=56, dim=ULYSSES_P2P_HEAD_DIM, world_size=8, heads_first=False),
        ),
    )

    def can_use(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        group_name: str | None,
        world_size: int,
    ) -> bool:
        """Check dynamic preconditions for direct P2P QKV scatter."""
        if (
            world_size <= 1
            or not group_name
            or not q.is_cuda
            or k.device != q.device
            or v.device != q.device
            or q.dtype != torch.bfloat16
            or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16
            or q.ndim != 4
            or q.shape != k.shape
            or q.shape != v.shape
            or q.shape[2] % world_size != 0
            or q.shape[3] != ULYSSES_P2P_HEAD_DIM
        ):
            return False
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            return False
        return True

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        group_name: str,
        heads_first: bool,
        world_size: int,
    ) -> torch.Tensor:
        return _ulysses_p2p_qkv_kernel(q, k, v, group_name, heads_first, world_size)

    def reference(
        self,
        per_rank_qkv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        rank: int,
        heads_first: bool,
    ) -> torch.Tensor:
        """Collective reference: gather ``rank``'s heads across all ranks and stack ``[Q, K, V]``."""
        world_size = len(per_rank_qkv)

        def gather(index: int) -> torch.Tensor:
            shards = [qkv[index].chunk(world_size, dim=2)[rank] for qkv in per_rank_qkv]
            out = torch.cat(shards, dim=1)
            return out.transpose(1, 2).contiguous() if heads_first else out.contiguous()

        return torch.stack((gather(0), gather(1), gather(2)), dim=0)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        group_name: str,
        heads_first: bool,
        world_size: int,
    ) -> None:
        assert world_size >= 2 and isinstance(group_name, str) and bool(group_name)
        assert isinstance(heads_first, bool)
        assert q.is_cuda and q.device == k.device == v.device
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        assert q.shape[2] % world_size == 0 and q.shape[3] == ULYSSES_P2P_HEAD_DIM


class H3UlyssesP2POut(OpWrapper):
    """Symmetric-memory P2P scatter for Ulysses attention output exchange.

    Reads directly from maskless (possibly trailing-unpadded) SDPA output and
    scatters each rank's head shard with inline trailing zero-padding into
    every peer's contiguous ``[B, local_rows, full_heads, D]`` receive buffer.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="Ulysses-8 BF16 output P2P scatter with inline trailing zero-pad (HND)",
            spec=dict(
                local_heads=7,
                dim=ULYSSES_P2P_HEAD_DIM,
                world_size=8,
                heads_first=True,
                trimmed=True,
            ),
        ),
        Cell(
            why="Ulysses-8 BF16 output P2P scatter (NHD)",
            spec=dict(
                local_heads=7,
                dim=ULYSSES_P2P_HEAD_DIM,
                world_size=8,
                heads_first=False,
                trimmed=False,
            ),
        ),
    )

    def can_use(
        self,
        out: torch.Tensor,
        *,
        group_name: str | None,
        world_size: int,
    ) -> bool:
        """Check dynamic preconditions for direct P2P attention output scatter."""
        if (
            world_size <= 1
            or not group_name
            or not out.is_cuda
            or out.dtype != torch.bfloat16
            or out.ndim != 4
            or out.shape[3] != ULYSSES_P2P_HEAD_DIM
        ):
            return False
        if torch.is_grad_enabled() and out.requires_grad:
            return False
        return True

    def __call__(
        self,
        out: torch.Tensor,
        group_name: str,
        heads_first: bool,
        local_rows: int,
        world_size: int,
    ) -> torch.Tensor:
        return _ulysses_p2p_out_kernel(out, group_name, heads_first, local_rows, world_size)

    def reference(
        self,
        per_rank_out: list[torch.Tensor],
        rank: int,
        heads_first: bool,
        local_rows: int,
    ) -> torch.Tensor:
        """Collective reference: trailing-pad each rank's output, slice ``rank``'s rows, concat heads."""
        world_size = len(per_rank_out)
        seq = local_rows * world_size
        row_start = rank * local_rows
        row_end = row_start + local_rows
        shards = []
        for out in per_rank_out:
            if heads_first:
                s_in = out.shape[2]
                if s_in < seq:
                    out = F.pad(out, (0, 0, 0, seq - s_in))
                out = out.transpose(1, 2)
            else:
                s_in = out.shape[1]
                if s_in < seq:
                    out = F.pad(out, (0, 0, 0, 0, 0, seq - s_in))
            shards.append(out[:, row_start:row_end, :, :])
        return torch.cat(shards, dim=2).contiguous()

    def is_valid(
        self,
        out: torch.Tensor,
        group_name: str,
        heads_first: bool,
        local_rows: int,
        world_size: int,
    ) -> None:
        assert world_size >= 2 and local_rows >= 0
        assert isinstance(group_name, str) and bool(group_name)
        assert isinstance(heads_first, bool)
        assert out.is_cuda and out.dtype == torch.bfloat16 and out.ndim == 4
        assert out.shape[3] == ULYSSES_P2P_HEAD_DIM
        s_in = out.shape[2] if heads_first else out.shape[1]
        assert s_in <= local_rows * world_size


h3_ulysses_p2p_qkv = H3UlyssesP2PQkv()
h3_ulysses_p2p_out = H3UlyssesP2POut()
