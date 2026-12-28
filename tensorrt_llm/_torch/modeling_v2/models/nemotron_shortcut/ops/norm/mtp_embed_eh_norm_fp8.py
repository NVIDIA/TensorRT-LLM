# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for fused MTP embed + dual RMSNorm with explicit static FP8 output."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.dense.mtp_eh_norm import (
    QUANT_FP8,
    launch_mtp_embed_eh_norm,
    supports_mtp_embed_eh_norm,
)
from .mtp_embed_eh_norm import _mtp_embed_eh_norm_ref


class MtpEmbedEhNormFp8(OpWrapper):
    """Compute BF16 MTP embed+eh_norm and return ``(out_bf16, out_fp8)``.

    ``out_fp8`` has shape ``[rows, 2 * H]`` in E4M3, quantized as ``clamp(out_bf16 / input_scale, -448, 448)``.
    Pass the checkpoint's FP8 ``input_scale`` divisor (not its reciprocal).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="strided hidden rows with non-power-of-two width (H=1536, FP8 output)",
            spec=dict(rows=17, vocab=256, h=1536, strided=True),
        ),
        Cell(
            why="contiguous multi-row batch with power-of-two width (H=512, FP8 output)",
            spec=dict(rows=129, vocab=128, h=512, strided=False),
        ),
        Cell(
            why="narrow non-multiple-of-64 width with minimum padding (H=7, H_PAD=16, FP8 output)",
            spec=dict(rows=5, vocab=32, h=7, strided=False),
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
        input_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_bf16, out_q, _ = launch_mtp_embed_eh_norm(
            input_ids,
            embed_tokens,
            hidden_states,
            enorm,
            hnorm,
            eps,
            quant=QUANT_FP8,
            q_scale=input_scale,
        )
        assert out_q is not None
        return out_bf16, out_q

    def reference(
        self,
        input_ids: torch.Tensor,
        embed_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        enorm: torch.Tensor,
        hnorm: torch.Tensor,
        eps: float,
        input_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute BF16 MTP embed+eh_norm and static E4M3 FP8 quantization."""
        out_bf16 = _mtp_embed_eh_norm_ref(input_ids, embed_tokens, hidden_states, enorm, hnorm, eps)
        inv_s = 1.0 / input_scale.float().reshape(())
        out_fp8 = torch.clamp(out_bf16.float() * inv_s, -448.0, 448.0).to(torch.float8_e4m3fn)
        return out_bf16, out_fp8

    def is_valid(
        self,
        input_ids: torch.Tensor,
        embed_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        enorm: torch.Tensor,
        hnorm: torch.Tensor,
        eps: float,
        input_scale: torch.Tensor,
    ) -> None:
        assert supports_mtp_embed_eh_norm(
            input_ids,
            embed_tokens,
            hidden_states,
            enorm,
            hnorm,
            quant=QUANT_FP8,
            q_scale=input_scale,
        ), "unsupported mtp_embed_eh_norm_fp8 inputs"
        assert eps >= 0.0, "eps must be non-negative"


mtp_embed_eh_norm_fp8 = MtpEmbedEhNormFp8()

__all__ = ["MtpEmbedEhNormFp8", "mtp_embed_eh_norm_fp8"]
