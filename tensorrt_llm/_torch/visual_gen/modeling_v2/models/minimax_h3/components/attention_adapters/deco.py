# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeCo-Attention adapter for MiniMax-H3 backed by ``catalog/attention/deco_attention.py``."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.utils import Modality
from tensorrt_llm.visual_gen.args import AttentionConfig, DeCoQuantAttentionConfig

from .....catalog.attention import KeyPadding
from .base import H3AdapterBase
from .runtime import H3AttentionRuntime


class H3DeCoAttention(H3AdapterBase):
    """DeCo-Attention adapter backed by ``deco_attention``."""

    accepted_inputs = frozenset({"key_padding_mask", "token_tags"})
    padded_config_description = "CUTEDSL with deco_attention"

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return (
            attention_config.backend == "CUTEDSL"
            and isinstance(
                getattr(attention_config, "quant_attention_config", None), DeCoQuantAttentionConfig
            )
            and getattr(attention_config, "sparse_attention_config", None) is None
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.deco_attention import deco_attention

        return deco_attention.key_padding()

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
    ) -> H3DeCoAttention:
        """Construct ``H3DeCoAttention`` from a model config."""
        del layer_idx, module_name, runtime
        recipe = config.attention.quant_attention_config
        assert isinstance(recipe, DeCoQuantAttentionConfig)
        return cls(recipe, num_heads=num_heads, head_dim=head_dim)

    def __init__(self, recipe: DeCoQuantAttentionConfig, *, num_heads: int, head_dim: int) -> None:
        """Initialize DeCo-Attention after validating hardware kernel availability."""
        from .....catalog.attention.deco_attention import deco_unavailable_reason

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        reason = deco_unavailable_reason(recipe)
        if reason is not None:
            raise ValueError(reason)
        self.recipe = recipe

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
        token_tags: torch.Tensor | Modality | None = None,
    ) -> torch.Tensor:
        del batch_size, seq_len, seq_len_kv
        from .....catalog.attention.deco_attention import deco_attention

        return deco_attention(
            q,
            k,
            v,
            recipe=self.recipe,
            key_padding_mask=key_padding_mask,
            token_tags=token_tags,
        )


class H3DeCoUnquantizedAttention(H3AdapterBase):
    """Unquantized counterpart for DeCo layers and steps excluded via ``ignore`` / ``ignore_steps``.

    Uses CuTe FMHA on SM100/SM103/SM107 when unpadded, and delegates padded calls or GPUs without
    CuTe FMHA (such as SM120) to ``deco_attention_unquantized`` with identical prefix semantics.
    """

    accepted_inputs = frozenset({"key_padding_mask", "token_tags"})

    def __init__(self, *, num_heads: int, head_dim: int) -> None:
        """Initialize the unquantized DeCo fallback adapter.

        Args:
            num_heads: Local query head count.
            head_dim: Per-head channel width.
        """
        from .....catalog.attention.cute_fmha import is_cute_fmha_supported

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self._cute_fmha_supported = is_cute_fmha_supported()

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
        token_tags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del batch_size, seq_len, seq_len_kv, token_tags
        if key_padding_mask is None and q.is_cuda and self._cute_fmha_supported:
            from .cute_fmha import run_cute_fmha

            return run_cute_fmha(q, k, v, self.scale)
        from .....catalog.attention.deco_attention import deco_attention_unquantized

        return deco_attention_unquantized(q, k, v, key_padding_mask)
