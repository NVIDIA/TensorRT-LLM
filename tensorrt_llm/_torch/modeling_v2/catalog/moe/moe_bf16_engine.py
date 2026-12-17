# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent small-M BF16 route + FC1+SwiGLU+FC2 decode MoE engine (`moe_bf16_engine`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.kernels.blackwell.moe_bf16_engine import (
    KB,
    M_MAX,
    supports_local_experts,
    supports_routing,
)
from tensorrt_llm._torch.kernels.blackwell.moe_bf16_engine import (
    moe_bf16_engine as _moe_bf16_engine,
)

from .._op import Arch, Cell, OpWrapper


class MoeBf16Engine(OpWrapper):
    """Single-launch persistent BF16 Renormalize route + ``FC1 -> SwiGLU -> FC2`` MoE engine.

    Takes BF16 ``x [m, H]``, BF16 ``logits [m, E]``, and ``BlockMajorK`` BF16 weights
    ``w31 [L, H/64, 2I, 64]`` and ``w2 [L, I/64, H, 64]``; returns ``(out, wts, e2p)``
    matching ``bf16_moe_runner`` with ``do_finalize=False``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode token, 256 experts top-8, 64 local",
            spec=dict(m=1, num_experts=256, top_k=8, e_local=64),
        ),
        Cell(
            why="M=16 decode batch, 512 experts top-10, 128 local",
            spec=dict(m=16, num_experts=512, top_k=10, e_local=128),
        ),
        Cell(
            why="M=32 max fused-prologue batch, 512 experts top-10",
            spec=dict(m=32, num_experts=512, top_k=10, e_local=64),
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.kernels.blackwell.moe_bf16_engine.moe_bf16_engine``.
    Requires ``1 <= m <= M_MAX``, ``BlockMajorK`` BF16 weights (``K_block == 64``), 16-byte
    alignment on ``x`` and ``logits``, and supported ``(num_experts, top_k, e_local)``.
    """

    def __call__(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        w31: torch.Tensor,
        w2: torch.Tensor,
        h: torch.Tensor,
        out: torch.Tensor,
        wts: torch.Tensor,
        e2p: torch.Tensor,
        state: torch.Tensor,
        *,
        top_k: int,
        local_start: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _moe_bf16_engine(
            x,
            logits,
            w31,
            w2,
            h,
            out,
            wts,
            e2p,
            state,
            top_k=top_k,
            local_start=local_start,
        )

    def reference(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        w1_raw: torch.Tensor,
        w3_raw: torch.Tensor,
        w2_raw: torch.Tensor,
        e2p: torch.Tensor,
        top_k: int,
        local_start: int,
    ) -> torch.Tensor:
        """Documented mirroring exception: takes unshuffled ``w1_raw / w3_raw / w2_raw``."""
        m = x.shape[0]
        e_local = w1_raw.shape[0]
        # Stable descending sort matches the kernel's lowest-expert-index-wins tie-breaker.
        _, sorted_ids = torch.sort(logits.float(), dim=-1, descending=True, stable=True)
        top_ids = sorted_ids[:, :top_k]
        out = torch.zeros((m * top_k, x.shape[-1]), dtype=torch.bfloat16, device=x.device)
        for tok in range(m):
            for k_idx in range(top_k):
                exp = int(top_ids[tok, k_idx])
                if not (local_start <= exp < local_start + e_local):
                    continue
                p = int(e2p[tok, k_idx])
                lexp = exp - local_start
                g_out = x[tok].float() @ w1_raw[lexp].float().t()
                u_out = x[tok].float() @ w3_raw[lexp].float().t()
                inter = F.silu(g_out) * u_out
                out[p] = (inter @ w2_raw[lexp].float().t()).bfloat16()
        return out

    def is_valid(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        w31: torch.Tensor,
        w2: torch.Tensor,
        h: torch.Tensor,
        out: torch.Tensor,
        wts: torch.Tensor,
        e2p: torch.Tensor,
        state: torch.Tensor,
        *,
        top_k: int,
        local_start: int,
    ) -> None:
        del state, local_start
        assert w31.dim() == 4 and w2.dim() == 4
        e, hb, two_i, kb = w31.shape
        hidden, inter = hb * kb, two_i // 2
        m, num_experts = logits.shape
        assert kb == KB and tuple(w2.shape) == (e, inter // KB, hidden, KB), (
            "w31/w2 must be BlockMajorK BF16 tensors"
        )
        assert 1 <= m <= M_MAX, f"requires 1 <= m <= {M_MAX}, got {m}"
        assert supports_routing(num_experts, top_k) and supports_local_experts(num_experts, e), (
            f"unsupported routing/expert geometry: E={num_experts}, top_k={top_k}, e_local={e}"
        )
        assert x.dtype == logits.dtype == w31.dtype == w2.dtype == torch.bfloat16
        assert x.shape == (m, hidden) and x.stride(1) == 1 and (x.stride(0) * 2) % 16 == 0
        assert x.data_ptr() % 16 == 0 and logits.is_contiguous() and logits.data_ptr() % 16 == 0
        assert h.shape[0] >= m * top_k and h.shape[1] == inter and h.is_contiguous()
        assert out.shape[0] >= m * top_k and out.shape[1] == hidden and out.is_contiguous()
        assert wts.dtype == torch.bfloat16 and wts.numel() == m * top_k and wts.is_contiguous()
        assert e2p.dtype == torch.int32 and e2p.numel() == m * top_k and e2p.is_contiguous()


moe_bf16_engine = MoeBf16Engine()
