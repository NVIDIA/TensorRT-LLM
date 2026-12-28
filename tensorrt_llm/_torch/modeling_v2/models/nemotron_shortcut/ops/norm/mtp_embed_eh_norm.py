# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for fused MTP embedding lookup + dual branch RMSNorm (BF16 output)."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.dense.mtp_eh_norm import (
    QUANT_NONE,
    launch_mtp_embed_eh_norm,
    supports_mtp_embed_eh_norm,
)


def _mtp_embed_eh_norm_ref(
    input_ids: torch.Tensor,
    embed_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    enorm: torch.Tensor,
    hnorm: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    vocab = embed_tokens.shape[0]
    ids = input_ids.long()
    valid = (ids >= 0) & (ids < vocab)
    safe_ids = torch.where(valid, ids, torch.zeros_like(ids))
    e = F.embedding(safe_ids, embed_tokens)
    e = torch.where(valid.unsqueeze(-1), e, torch.zeros_like(e))
    e_f = e.float()
    e_n = (e_f * torch.rsqrt(e_f.square().mean(dim=-1, keepdim=True) + eps)).to(e.dtype) * enorm
    e_n = torch.where(valid.unsqueeze(-1), e_n, torch.zeros_like(e_n))
    h_f = hidden_states.float()
    h_n = (h_f * torch.rsqrt(h_f.square().mean(dim=-1, keepdim=True) + eps)).to(
        hidden_states.dtype
    ) * hnorm
    return torch.cat((e_n, h_n), dim=-1)


class MtpEmbedEhNorm(OpWrapper):
    """Compute ``concat(rmsnorm(embed[ids], enorm), rmsnorm(hidden, hnorm))`` in BF16."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="strided hidden rows with non-power-of-two width (H=1536, H_PAD=2048)",
            spec=dict(rows=17, vocab=256, h=1536, strided=True),
        ),
        Cell(
            why="contiguous single row with out-of-range token zeroing",
            spec=dict(rows=1, vocab=64, h=512, strided=False),
        ),
    )

    def __call__(
        self,
        input_ids: torch.Tensor,
        embed_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        enorm: torch.Tensor,
        hnorm: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        out_bf16, _, _ = launch_mtp_embed_eh_norm(
            input_ids, embed_tokens, hidden_states, enorm, hnorm, eps, quant=QUANT_NONE
        )
        return out_bf16

    def reference(
        self,
        input_ids: torch.Tensor,
        embed_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        enorm: torch.Tensor,
        hnorm: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """Compute exact PyTorch reference matching family branch BF16 rounding."""
        return _mtp_embed_eh_norm_ref(input_ids, embed_tokens, hidden_states, enorm, hnorm, eps)

    def is_valid(
        self,
        input_ids: torch.Tensor,
        embed_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        enorm: torch.Tensor,
        hnorm: torch.Tensor,
        eps: float,
    ) -> None:
        assert supports_mtp_embed_eh_norm(
            input_ids, embed_tokens, hidden_states, enorm, hnorm, quant=QUANT_NONE
        ), "unsupported mtp_embed_eh_norm inputs"
        assert eps >= 0.0, "eps must be non-negative"


mtp_embed_eh_norm = MtpEmbedEhNorm()

__all__ = ["MtpEmbedEhNorm", "mtp_embed_eh_norm", "supports_mtp_embed_eh_norm"]
