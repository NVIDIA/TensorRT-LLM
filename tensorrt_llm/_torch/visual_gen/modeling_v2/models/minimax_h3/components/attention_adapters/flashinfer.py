# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FlashInfer prefill adapter for MiniMax-H3 backed by ``catalog/attention/flashinfer_prefill.py``."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import AttentionConfig, QuantAttentionConfig

from .....catalog.attention import KeyPadding
from .base import H3AdapterBase
from .prims_dense import _BoundedPlanDict
from .runtime import H3AttentionRuntime

MAX_FLASHINFER_PLANS = 16


class _FlashInferStateDict(dict):
    """State mapping whose ``v2_flashinfer_plans`` sub-cache is bounded LRU."""

    def __init__(self, max_plans: int) -> None:
        super().__init__()
        self._max_plans = max_plans

    def setdefault(self, key, default=None):
        if key == "v2_flashinfer_plans" and key not in self:
            bounded = _BoundedPlanDict(self._max_plans)
            if isinstance(default, dict):
                for k, v in default.items():
                    bounded[k] = v
            self[key] = bounded
            return bounded
        return super().setdefault(key, default)


class H3FlashInferCache:
    """Shared bounded-LRU FlashInfer prefill plan and workspace cache on ``H3AttentionRuntime``."""

    def __init__(self, *, max_plans: int = MAX_FLASHINFER_PLANS) -> None:
        if max_plans < 1:
            raise ValueError(f"max_plans must be >= 1, got {max_plans}.")
        self.max_plans = max_plans
        self.state: dict[str, dict[tuple[object, ...], object]] = _FlashInferStateDict(max_plans)

    def cleanup(self) -> None:
        """Clear cached FlashInfer plans and workspace buffers."""
        self.state.clear()


class H3FlashInferAttention(H3AdapterBase):
    """FlashInfer prefill adapter backed by ``flashinfer_prefill``."""

    accepted_inputs = frozenset({"key_padding_mask"})
    padded_config_description = "unquantized FLASHINFER"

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
        runtime: H3AttentionRuntime | None = None,
    ) -> H3FlashInferAttention:
        """Construct ``H3FlashInferAttention`` from a model config."""
        del layer_idx, module_name
        return cls(config, num_heads=num_heads, head_dim=head_dim, runtime=runtime)

    def __init__(
        self,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        runtime: H3AttentionRuntime | None = None,
    ) -> None:
        """Initialize FlashInfer prefill attention and its shared FlashInfer state."""
        from .....catalog.attention.flashinfer_prefill import FlashInferPrefillRunner

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.recipe = config.attention.quant_attention_config
        self.runtime = runtime if runtime is not None else H3AttentionRuntime()
        self.cache = self.runtime.get_resource(H3FlashInferCache)
        self.accepted_inputs = (
            frozenset({"key_padding_mask"})
            if self.key_padding(config.attention) is not KeyPadding.NONE
            else frozenset()
        )
        self.runner = FlashInferPrefillRunner(
            num_heads=num_heads,
            head_dim=head_dim,
            plan_cache=self.cache.state,
        )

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
