# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for fused MTP embed + dual RMSNorm with explicit NVFP4 output."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ...kernels.dense.mtp_eh_norm import (
    QUANT_NVFP4,
    launch_mtp_embed_eh_norm,
    supports_mtp_embed_eh_norm,
)
from .mtp_embed_eh_norm import _mtp_embed_eh_norm_ref


class MtpEmbedEhNormNvfp4(OpWrapper):
    """Compute BF16 MTP embed+eh_norm and return ``(out_bf16, out_q, out_sf)``.

    ``out_q`` holds packed E2M1 bytes of shape ``[rows, H]`` for width ``2 * H``.
    ``out_sf`` is 1-D uint8, 128x4-swizzled E4M3 block scales padded to a multiple of 128 rows.
    Pass ``global_scale`` (the inverse input scale multiplier, matching ``fp4_quantize``).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="strided hidden rows with 128-row scale padding and H=1536 (H != H_PAD)",
            spec=dict(rows=17, vocab=256, h=1536, strided=True),
        ),
        Cell(
            why="contiguous rows crossing the 128-row swizzle tile boundary (rows=129)",
            spec=dict(rows=129, vocab=128, h=1536, strided=False),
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
        global_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_bf16, out_q, out_sf = launch_mtp_embed_eh_norm(
            input_ids,
            embed_tokens,
            hidden_states,
            enorm,
            hnorm,
            eps,
            quant=QUANT_NVFP4,
            q_scale=global_scale,
        )
        assert out_q is not None and out_sf is not None
        return out_bf16, out_q, out_sf

    def reference(
        self,
        input_ids: torch.Tensor,
        embed_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        enorm: torch.Tensor,
        hnorm: torch.Tensor,
        eps: float,
        global_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute BF16 MTP embed+eh_norm and matching 128x4-swizzled NVFP4 quantization."""
        out_bf16 = _mtp_embed_eh_norm_ref(input_ids, embed_tokens, hidden_states, enorm, hnorm, eps)
        out_q, out_sf = fp4_quantize.reference(out_bf16, global_scale, 16)
        return out_bf16, out_q, out_sf

    def is_valid(
        self,
        input_ids: torch.Tensor,
        embed_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        enorm: torch.Tensor,
        hnorm: torch.Tensor,
        eps: float,
        global_scale: torch.Tensor,
    ) -> None:
        assert supports_mtp_embed_eh_norm(
            input_ids,
            embed_tokens,
            hidden_states,
            enorm,
            hnorm,
            quant=QUANT_NVFP4,
            q_scale=global_scale,
        ), "unsupported mtp_embed_eh_norm_nvfp4 inputs"
        assert eps >= 0.0, "eps must be non-negative"


mtp_embed_eh_norm_nvfp4 = MtpEmbedEhNormNvfp4()

__all__ = ["MtpEmbedEhNormNvfp4", "mtp_embed_eh_norm_nvfp4"]
