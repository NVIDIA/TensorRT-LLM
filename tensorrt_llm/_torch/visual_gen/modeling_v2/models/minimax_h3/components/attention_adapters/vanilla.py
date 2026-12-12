# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch SDPA attention adapter for MiniMax-H3 (no catalog entry)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import AttentionConfig

from .....catalog.attention import KeyPadding
from .base import H3AdapterBase
from .runtime import H3AttentionRuntime


class H3VanillaAttention(H3AdapterBase):
    """Unquantized PyTorch SDPA on HND tensors."""

    heads_first = True
    accepted_inputs = frozenset({"key_padding_mask"})
    padded_config_description = "VANILLA"

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return (
            attention_config.backend == "VANILLA"
            and getattr(attention_config, "quant_attention_config", None) is None
            and getattr(attention_config, "sparse_attention_config", None) is None
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        return KeyPadding.MASK

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
        runtime: H3AttentionRuntime | None = None,
    ) -> H3VanillaAttention:
        """Construct ``H3VanillaAttention`` from a model config."""
        del config, layer_idx, module_name, runtime
        return cls(num_heads=num_heads, head_dim=head_dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        seq_len_kv: int | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del batch_size, seq_len, seq_len_kv
        mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
