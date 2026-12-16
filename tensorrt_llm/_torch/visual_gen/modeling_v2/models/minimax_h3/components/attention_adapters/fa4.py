# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FlashAttention 4 adapter for MiniMax-H3 backed by ``catalog/attention/flash_attention_4.py``."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import AttentionConfig

from .....catalog.attention import KeyPadding
from .base import H3AdapterBase
from .runtime import H3AttentionRuntime


class H3FA4Attention(H3AdapterBase):
    """FlashAttention 4 adapter backed by ``flash_attention_4``."""

    accepted_inputs = frozenset({"key_padding_mask"})
    padded_config_description = "FA4"

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return (
            attention_config.backend == "FA4"
            and getattr(attention_config, "quant_attention_config", None) is None
            and getattr(attention_config, "sparse_attention_config", None) is None
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        return flash_attention_4.key_padding()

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
    ) -> H3FA4Attention:
        """Construct ``H3FA4Attention`` from a model config."""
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
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        lengths = (
            key_padding_mask.sum(dim=1).to(torch.int32) if key_padding_mask is not None else None
        )
        dtype = q.dtype
        if dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        output, _ = flash_attention_4(q, k, v, softmax_scale=self.scale, seqused_k=lengths)
        return output.to(dtype)
