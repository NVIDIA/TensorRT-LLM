# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapter protocol, registry and single-point config dispatch for MiniMax-H3 attention."""

from __future__ import annotations

from typing import Any, Protocol

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import AttentionConfig
from tensorrt_llm.visual_gen.sparse_attention import SolAttentionConfig

from .....catalog.attention import KeyPadding
from .adapters import (
    H3CudnnAttention,
    H3CuteFMHAAttention,
    H3DeCoAttention,
    H3FA4Attention,
    H3FlashInferAttention,
    H3SolAttention,
    H3VanillaAttention,
)
from .prims_dense import H3PrimsDenseAttention
from .prims_routed import H3PrimsRoutedAttention, H3TrtllmSolAttention
from .trtllm_context import H3TrtllmContextAttention

PADDED_ATTENTION = (
    "VANILLA, FA4, unquantized FLASHINFER, TRTLLM without a quantized recipe or skip-softmax, "
    "or CUTEDSL with deco_attention"
)


class H3AttentionAdapter(Protocol):
    """Contract shared by MiniMax-H3's per-backend attention adapters."""

    heads_first: bool
    takes_token_tags: bool

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool: ...

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding: ...

    def support_fused_qkv(self) -> bool: ...

    def forward(
        self,
        q: torch.Tensor,
        k: Any = None,
        v: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor: ...


class _H3LeafAttentionAdapter(H3AttentionAdapter, Protocol):
    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3AttentionAdapter: ...


H3AttentionAdapterClass = type[_H3LeafAttentionAdapter] | type[H3TrtllmSolAttention]


def h3_attention_classes() -> tuple[H3AttentionAdapterClass, ...]:
    """Return every H3 attention adapter class registered for config dispatch."""
    return (
        H3VanillaAttention,
        H3FA4Attention,
        H3FlashInferAttention,
        H3CudnnAttention,
        H3DeCoAttention,
        H3SolAttention,
        H3CuteFMHAAttention,
        H3TrtllmSolAttention,
        H3PrimsDenseAttention,
        H3PrimsRoutedAttention,
        H3TrtllmContextAttention,
    )


def resolve_h3_attention_cls(
    attention_config: AttentionConfig,
) -> H3AttentionAdapterClass | None:
    """Return the unique H3 attention adapter class claiming ``attention_config``, or None."""
    claimants = [cls for cls in h3_attention_classes() if cls.claims(attention_config)]
    if len(claimants) > 1:
        names = ", ".join(cls.__name__ for cls in claimants)
        raise RuntimeError(
            f"Multiple H3 attention adapters claimed backend={attention_config.backend!r}: {names}"
        )
    return claimants[0] if claimants else None


def key_padding(attention_config: AttentionConfig) -> KeyPadding:
    """The padded keys H3 attention excludes under ``attention_config``."""
    cls = resolve_h3_attention_cls(attention_config)
    return cls.key_padding(attention_config) if cls is not None else KeyPadding.NONE


def takes_token_tags(attention_config: AttentionConfig) -> bool:
    """Whether the H3 attention adapter for ``attention_config`` consumes packed ``token_tags``."""
    cls = resolve_h3_attention_cls(attention_config)
    return bool(cls is not None and cls.takes_token_tags)


def create_h3_attention(
    config: DiffusionModelConfig,
    *,
    num_heads: int,
    head_dim: int,
    layer_idx: int,
    module_name: str,
) -> H3AttentionAdapter:
    """Resolve and build the MiniMax-H3 attention adapter for ``config.attention``.

    Args:
        config: Model configuration carrying ``attention``, ``attention_metadata_state``,
            ``quant_config``, ``torch_dtype``, ``component_name`` and ``pretrained_config``.
        num_heads: Local query head count after TP and Ulysses partitioning.
        head_dim: Per-head channel width.
        layer_idx: Transformer block index.
        module_name: Layer path relative to the transformer component.
    """
    attention = config.attention
    recipe = attention.quant_attention_config
    if recipe is not None and (recipe.ignore or recipe.ignore_steps):
        raise NotImplementedError(
            "MiniMax-H3 does not yet support quant_attention_config.ignore or "
            "quant_attention_config.ignore_steps."
        )
    cls = resolve_h3_attention_cls(attention)
    if cls is None:
        sparse = attention.sparse_attention_config
        raise ValueError(
            f"Unsupported H3 attention configuration: backend={attention.backend!r}, "
            f"quant={type(recipe).__name__ if recipe is not None else None}, "
            f"sparse={sparse.algorithm if sparse is not None else None!r}"
        )
    if issubclass(cls, H3TrtllmSolAttention):
        sparse = attention.sparse_attention_config
        assert isinstance(sparse, SolAttentionConfig)
        needs_dense = sparse.disabled_until_timestep is not None or layer_idx in (
            sparse.dense_layers or ()
        )
        dense_child = None
        if needs_dense:
            dense_config = config.model_copy(
                deep=False,
                update={
                    "attention": attention.model_copy(update={"sparse_attention_config": None}),
                },
            )
            dense_child = create_h3_attention(
                dense_config,
                num_heads=num_heads,
                head_dim=head_dim,
                layer_idx=layer_idx,
                module_name=module_name,
            )
        return cls.build(
            config,
            num_heads=num_heads,
            head_dim=head_dim,
            layer_idx=layer_idx,
            module_name=module_name,
            dense_attention=dense_child,
        )
    return cls.build(
        config,
        num_heads=num_heads,
        head_dim=head_dim,
        layer_idx=layer_idx,
        module_name=module_name,
    )
