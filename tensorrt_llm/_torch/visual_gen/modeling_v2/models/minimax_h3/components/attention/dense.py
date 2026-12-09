# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard dense MiniMax-H3 attention adapters (VANILLA, FA4, FlashInfer, cuDNN)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import AttentionConfig, QuantAttentionConfig

from .....catalog.attention import KeyPadding


def _reject_routes(routes: object) -> None:
    if routes is not None:
        raise ValueError("This H3 attention adapter does not support block-sparse routes.")


class _H3DenseBase:
    """Shared layout and constructor defaults for standard dense attention adapters."""

    heads_first = False
    takes_token_tags = False

    def __init__(self, *, num_heads: int, head_dim: int) -> None:
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)

    def support_fused_qkv(self) -> bool:
        return False


class H3VanillaAttention(_H3DenseBase):
    """Unquantized PyTorch SDPA on HND tensors."""

    heads_first = True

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
    ) -> H3VanillaAttention:
        """Construct ``H3VanillaAttention`` from a model config."""
        del config, layer_idx, module_name
        return cls(num_heads=num_heads, head_dim=head_dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        routes: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        _reject_routes(routes)
        mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)


class H3FA4Attention(_H3DenseBase):
    """FlashAttention 4 adapter backed by ``flash_attention_4``."""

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
    ) -> H3FA4Attention:
        """Construct ``H3FA4Attention`` from a model config."""
        del config, layer_idx, module_name
        return cls(num_heads=num_heads, head_dim=head_dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        routes: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        _reject_routes(routes)
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        lengths = (
            key_padding_mask.sum(dim=1).to(torch.int32) if key_padding_mask is not None else None
        )
        dtype = q.dtype
        if dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        output, _ = flash_attention_4(q, k, v, softmax_scale=self.scale, seqused_k=lengths)
        return output.to(dtype)


class H3FlashInferAttention(_H3DenseBase):
    """FlashInfer prefill adapter backed by ``flashinfer_prefill``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        recipe = getattr(attention_config, "quant_attention_config", None)
        return (
            attention_config.backend == "FLASHINFER"
            and getattr(attention_config, "sparse_attention_config", None) is None
            and (recipe is None or isinstance(recipe, QuantAttentionConfig))
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        from .....catalog.attention.flashinfer_prefill import flashinfer_prefill

        recipe = getattr(attention_config, "quant_attention_config", None)
        return flashinfer_prefill.key_padding(
            qk_dtype=recipe.qk_dtype if recipe is not None else None,
            v_dtype=recipe.v_dtype if recipe is not None else None,
        )

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3FlashInferAttention:
        """Construct ``H3FlashInferAttention`` from a model config."""
        del layer_idx, module_name
        return cls(config, num_heads=num_heads, head_dim=head_dim)

    def __init__(self, config: DiffusionModelConfig, *, num_heads: int, head_dim: int) -> None:
        """Initialize FlashInfer prefill attention and its shared plan cache."""
        from .....catalog.attention.flashinfer_prefill import FlashInferPrefillRunner

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        if config.attention_metadata_state is None:
            raise ValueError("FLASHINFER requires shared attention metadata state.")
        self.recipe = config.attention.quant_attention_config
        self.runner = FlashInferPrefillRunner(
            num_heads=num_heads,
            head_dim=head_dim,
            plan_cache=config.attention_metadata_state,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        routes: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        _reject_routes(routes)
        from .....catalog.attention.flashinfer_prefill import flashinfer_prefill

        output, _ = flashinfer_prefill(
            q,
            k,
            v,
            runner=self.runner,
            qk_dtype=self.recipe.qk_dtype if self.recipe is not None else None,
            v_dtype=self.recipe.v_dtype if self.recipe is not None else None,
            key_padding_mask=key_padding_mask,
        )
        return output


class H3CudnnAttention(_H3DenseBase):
    """cuDNN dense SDPA adapter backed by ``cudnn_sdpa``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        recipe = getattr(attention_config, "quant_attention_config", None)
        return (
            attention_config.backend == "CUDNN"
            and getattr(attention_config, "sparse_attention_config", None) is None
            and (recipe is None or isinstance(recipe, QuantAttentionConfig))
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.cudnn_sdpa import cudnn_sdpa

        return cudnn_sdpa.key_padding()

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3CudnnAttention:
        """Construct ``H3CudnnAttention`` from a model config."""
        del layer_idx, module_name
        return cls(config, num_heads=num_heads, head_dim=head_dim)

    def __init__(self, config: DiffusionModelConfig, *, num_heads: int, head_dim: int) -> None:
        """Initialize cuDNN dense SDPA attention and its model-scoped graph cache."""
        from .....catalog.attention.cudnn_sdpa import CudnnSdpaRunner

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.recipe = config.attention.quant_attention_config
        if config.attention_metadata_state is None:
            config.attention_metadata_state = {}
        self.runner = CudnnSdpaRunner(
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=(
                config.torch_dtype
                if config.torch_dtype in (torch.float16, torch.bfloat16)
                else torch.bfloat16
            ),
            sm_scale=self.scale,
            qk_dtype=self.recipe.qk_dtype if self.recipe else None,
            v_dtype=self.recipe.v_dtype if self.recipe else None,
            graphs=config.attention_metadata_state.setdefault("h3_cudnn_graphs", {}),
            scales=config.attention_metadata_state.setdefault("h3_cudnn_softmax_scales", {}),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        routes: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        _reject_routes(routes)
        if key_padding_mask is not None:
            raise NotImplementedError("CUDNN requires an unpadded H3 sequence")
        from .....catalog.attention.cudnn_sdpa import cudnn_sdpa

        return cudnn_sdpa(q, k, v, runner=self.runner)
