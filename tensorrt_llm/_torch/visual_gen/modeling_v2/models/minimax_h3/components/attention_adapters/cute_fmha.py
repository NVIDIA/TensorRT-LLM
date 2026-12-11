# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL FMHA adapter for MiniMax-H3 backed by ``catalog/attention/cute_fmha.py``."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import AttentionConfig, QuantAttentionConfig
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig

from .....catalog.attention import KeyPadding
from .base import H3AdapterBase
from .runtime import H3AttentionRuntime
from .skip_softmax_threshold import (
    H3SkipSoftmax,
    resolve_skip_softmax_params,
    resolve_skip_softmax_threshold_scale_factor,
)


def run_cute_fmha(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    *,
    recipe: QuantAttentionConfig | None = None,
    threshold: float | None = None,
) -> torch.Tensor:
    """Run ``cute_fmha`` on ``[B, S, H, D]`` tensors and restore the input dtype.

    Args:
        q, k, v: Query, key, and value tensors of shape ``[B, S, H, D]``; inputs outside
            ``float16``/``bfloat16`` are cast to ``bfloat16`` for the kernel call.
        scale: Softmax scale factor passed as ``sm_scale``.
        recipe: Optional quantization configuration supplying ``qk_dtype`` and
            ``v_scale_granularity``.
        threshold: Optional skip-softmax threshold scale factor.

    Returns:
        Attention output tensor with the same shape and dtype as ``q``.
    """
    from .....catalog.attention.cute_fmha import cute_fmha

    dtype = q.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    out, _ = cute_fmha(
        q,
        k,
        v,
        sm_scale=scale,
        qk_dtype=recipe.qk_dtype if recipe else None,
        v_scale_granularity=recipe.v_scale_granularity if recipe else None,
        skip_softmax_threshold_scale_factor=threshold,
    )
    return out.to(dtype)


class H3CuteFMHAAttention(H3AdapterBase):
    """CuTe DSL dense, quantized, and skip-softmax FMHA adapter backed by ``cute_fmha``."""

    accepted_inputs = frozenset({"timestep"})

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        if attention_config.backend != "CUTEDSL":
            return False
        sparse = getattr(attention_config, "sparse_attention_config", None)
        if sparse is not None and not isinstance(sparse, SkipSoftmaxAttentionConfig):
            return False
        recipe = getattr(attention_config, "quant_attention_config", None)
        return recipe is None or isinstance(recipe, QuantAttentionConfig)

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.cute_fmha import cute_fmha

        return cute_fmha.key_padding()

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
    ) -> H3CuteFMHAAttention:
        """Construct ``H3CuteFMHAAttention`` from a model config."""
        del layer_idx, runtime
        recipe = config.attention.quant_attention_config
        assert recipe is None or isinstance(recipe, QuantAttentionConfig)
        return cls(
            recipe,
            num_heads=num_heads,
            head_dim=head_dim,
            sparse_params=resolve_skip_softmax_params(config, module_name=module_name),
        )

    def __init__(
        self,
        recipe: QuantAttentionConfig | None,
        *,
        num_heads: int,
        head_dim: int,
        sparse_params: H3SkipSoftmax | None = None,
    ) -> None:
        """Initialize CuTe DSL FMHA with an optional quantization recipe and skip-softmax schedule."""
        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.recipe = recipe
        self.sparse_params = sparse_params
        self.accepted_inputs = frozenset({"timestep"}) if sparse_params is not None else frozenset()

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
        timestep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del batch_size, seq_len, seq_len_kv
        if key_padding_mask is not None:
            raise NotImplementedError("CUTEDSL requires an unpadded H3 sequence")
        threshold = (
            resolve_skip_softmax_threshold_scale_factor(None, self.sparse_params, timestep)
            if self.sparse_params is not None
            else None
        )
        return run_cute_fmha(q, k, v, self.scale, recipe=self.recipe, threshold=threshold)
