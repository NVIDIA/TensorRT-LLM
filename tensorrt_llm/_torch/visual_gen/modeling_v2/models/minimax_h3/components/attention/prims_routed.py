# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Block-sparse, V-smoothed Sage, and SOL TRTLLM attention adapters for H3."""

from __future__ import annotations

import math
from typing import Any

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    BaseQuantAttentionConfig,
    QuantAttentionConfig,
    SageQuantAttentionConfig,
    VCQuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import (
    SkipSoftmaxAttentionConfig,
    SolAttentionConfig,
    VideoSparseAttentionConfig,
)

from .....catalog.attention import KeyPadding
from .....catalog.attention.prims_routed_attention import (
    PrimsRoutes,
    PrimsSageQuantization,
    prims_routed_attention,
    supports_dense_sage_profile,
)
from .fmha_registry import H3FmhaRegistry
from .skip_softmax_threshold import (
    H3SkipSoftmax,
    dense_prefix,
    normalize_sol_params,
    resolve_skip_softmax_params,
    resolve_skip_softmax_threshold_scale_factor,
)
from .trtllm_common import (
    H3TrtllmAttentionBase,
    require_separate_qkv,
    trim_host_prefix,
    validate_trtllm_self_attention,
)


class H3PrimsRoutedAttention(H3TrtllmAttentionBase):
    """Explicit block-sparse routes (VSA) and V-smoothed Sage via ``prims_routed_attention``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        if attention_config.backend != "TRTLLM":
            return False
        sparse = getattr(attention_config, "sparse_attention_config", None)
        recipe = getattr(attention_config, "quant_attention_config", None)
        if isinstance(sparse, VideoSparseAttentionConfig):
            return recipe is None or isinstance(
                recipe, (QuantAttentionConfig, SageQuantAttentionConfig)
            )
        if sparse is not None and not isinstance(sparse, SkipSoftmaxAttentionConfig):
            return False
        return isinstance(recipe, SageQuantAttentionConfig) and recipe.smooth_v

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        return KeyPadding.NONE

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3PrimsRoutedAttention:
        """Construct ``H3PrimsRoutedAttention`` from a model config."""
        return cls(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            recipe=config.attention.quant_attention_config,
            attention_metadata_state=config.attention_metadata_state,
            sparse_params=resolve_skip_softmax_params(config, module_name=module_name),
        )

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        attention_metadata_state: dict,
        recipe: BaseQuantAttentionConfig | None = None,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
        sparse_params: H3SkipSoftmax | None = None,
    ) -> None:
        """Initialize routed PrimTS block-sparse or V-smoothed Sage attention.

        Args:
            num_heads: Local query head count.
            head_dim: Per-head channel width.
            attention_metadata_state: Model-scoped mutable cache holding block-sparse plans.
            recipe: Optional per-tensor FP8 or Sage quantization configuration.
            layer_idx: Transformer block index.
            num_kv_heads: Local KV head count, defaulting to ``num_heads``.
            sparse_params: Optional resolved per-layer skip-softmax schedule.
        """
        super().__init__(
            num_heads=num_heads,
            head_dim=head_dim,
            attention_metadata_state=attention_metadata_state,
            layer_idx=layer_idx,
            num_kv_heads=num_kv_heads,
        )
        self.fmha = H3FmhaRegistry()
        self.recipe = recipe
        self.sparse = sparse_params
        self.skip_softmax = isinstance(sparse_params, H3SkipSoftmax)
        if isinstance(recipe, QuantAttentionConfig) and not self.fmha.has("prims_ts_block_sparse"):
            raise RuntimeError(
                "The per-tensor FP8 routed recipe requires an available PrimTS block-sparse "
                "provider (TLLM_FMHA_LIBS=+prims_ts_block_sparse)."
            )

    @torch.compiler.disable
    def _run_routed(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        routes: PrimsRoutes | None,
        *,
        skip_threshold_active: bool,
    ) -> torch.Tensor:
        recipe = self.recipe
        if routes is not None:
            if not self.fmha.has("prims_ts_block_sparse"):
                raise RuntimeError(
                    "H3 sparse attention requires an available PrimTS block-sparse FMHA library."
                )
            if isinstance(recipe, VCQuantAttentionConfig):
                raise ValueError("VC-Attention requires a dense attention plan.")
            return self._block_sparse(q, k, v, routes)
        if isinstance(recipe, SageQuantAttentionConfig) and recipe.smooth_v:
            if not skip_threshold_active and self.fmha.has("prims_ts_block_sparse"):
                out = self._block_sparse(q, k, v, None)
                if out is not None:
                    return out
            raise RuntimeError(
                "SageAttention V smoothing needs the PrimTS FMHA library "
                "(TLLM_FMHA_LIBS=+prims_ts_block_sparse), which is not enabled or does not "
                "support this request."
            )
        raise RuntimeError(
            "H3 block-sparse attention requires explicit routes or Sage V smoothing."
        )

    def _block_sparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        routes: PrimsRoutes | None,
    ) -> torch.Tensor | None:
        recipe = self.recipe
        quantization = None
        if isinstance(recipe, SageQuantAttentionConfig):
            quantization = PrimsSageQuantization(
                qk_dtype=torch.int8 if recipe.qk_dtype == "int8" else torch.float8_e4m3fn,
                q_block_size=recipe.q_block_size,
                k_block_size=recipe.k_block_size,
                smooth_k=recipe.smooth_k,
                smooth_v=recipe.smooth_v,
            )
        if routes is None and not supports_dense_sage_profile(q, k, quantization):
            return None
        return prims_routed_attention(
            q,
            k,
            v,
            plans=self.metadata_state.setdefault("h3_block_sparse_plans", {}),
            quantization=quantization,
            **(routes or {}),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        *,
        batch_size: int,
        seq_len: int,
        seq_len_kv: int | None = None,
        valid_seq_len: int | None = None,
        discard_padded_queries: bool = False,
        key_padding_mask: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        routes: PrimsRoutes | None = None,
        attention_mask: str = "full",
        **kwargs: object,
    ) -> torch.Tensor:
        del batch_size, kwargs
        validate_trtllm_self_attention(
            seq_len=seq_len,
            seq_len_kv=seq_len_kv,
            attention_mask=attention_mask,
            discard_padded_queries=discard_padded_queries,
            valid_seq_len=valid_seq_len,
            key_padding_mask=key_padding_mask,
            allow_padding=False,
            routes=routes,
            allow_routes=True,
        )
        q, k, v = require_separate_qkv(q, k, v)
        skip_threshold_active = (
            resolve_skip_softmax_threshold_scale_factor(None, self.sparse, timestep) is not None
            if self.skip_softmax
            else False
        )
        return self._run_routed(
            q, k, v, routes, skip_threshold_active=skip_threshold_active
        ).flatten(2)


class H3TrtllmSolAttention(H3TrtllmAttentionBase):
    """SOL sparse attention composing a dense TRTLLM adapter with ``H3PrimsRoutedAttention``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        if attention_config.backend != "TRTLLM":
            return False
        if not isinstance(
            getattr(attention_config, "sparse_attention_config", None), SolAttentionConfig
        ):
            return False
        recipe = getattr(attention_config, "quant_attention_config", None)
        return recipe is None or isinstance(
            recipe, (QuantAttentionConfig, SageQuantAttentionConfig)
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        """Unquantized TRTLLM SOL trims to one host prefix per batch before dispatching its
        dense or routed child, while the underlying catalog ops declare ``KeyPadding.NONE``."""
        if getattr(attention_config, "quant_attention_config", None) is not None:
            return KeyPadding.NONE
        return KeyPadding.PREFIX

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
        dense_attention: Any = None,
    ) -> H3TrtllmSolAttention:
        """Construct ``H3TrtllmSolAttention`` with an optional dense TRTLLM delegate."""
        del module_name
        sparse = config.attention.sparse_attention_config
        assert isinstance(sparse, SolAttentionConfig)
        return cls(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            attention_config=config.attention,
            attention_metadata_state=config.attention_metadata_state,
            sparse_params=normalize_sol_params(sparse),
            dense_attention=dense_attention,
        )

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        attention_metadata_state: dict,
        sparse_params: SolAttentionConfig,
        dense_attention: Any = None,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
        attention_config: AttentionConfig | None = None,
    ) -> None:
        """Initialize SOL sparse attention over a routed PrimTS child and optional dense delegate.

        Args:
            num_heads: Local query head count.
            head_dim: Per-head channel width.
            attention_metadata_state: Model-scoped mutable cache shared with child adapters.
            sparse_params: Normalized SOL configuration.
            dense_attention: TRTLLM adapter used on ``dense_layers`` and dense-prefix steps, or
                ``None`` when neither is active for this layer.
            layer_idx: Transformer block index.
            num_kv_heads: Local KV head count, defaulting to ``num_heads``.
            attention_config: Optional attention config supplying an optional quantization recipe.
        """
        super().__init__(
            num_heads=num_heads,
            head_dim=head_dim,
            attention_metadata_state=attention_metadata_state,
            layer_idx=layer_idx,
            num_kv_heads=num_kv_heads,
        )
        self.sparse = sparse_params
        self.recipe = attention_config.quant_attention_config if attention_config else None
        dense_only = layer_idx in (sparse_params.dense_layers or ())
        needs_dense = sparse_params.disabled_until_timestep is not None or dense_only
        if needs_dense and dense_attention is None:
            raise ValueError(
                "H3TrtllmSolAttention requires dense_attention when disabled_until_timestep or "
                "dense_layers includes this layer."
            )
        self._dense = dense_attention
        self._routed = (
            None
            if dense_only
            else H3PrimsRoutedAttention(
                layer_idx=layer_idx,
                num_heads=num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=head_dim,
                recipe=self.recipe,
                attention_metadata_state=attention_metadata_state,
            )
        )

    @torch.compiler.disable
    def _sol_routes(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, timestep: object
    ) -> PrimsRoutes | None:
        from .....catalog.attention.sol_predictor import SOL_BLOCK_SIZE, sol_predictor

        if self.layer_idx in (self.sparse.dense_layers or ()):
            return None
        if dense_prefix(timestep, self.sparse.disabled_until_timestep):
            return None
        bits, keys, values = sol_predictor(
            q,
            k,
            v,
            tau=self.sparse.tau,
            sm_scale=1.0 / math.sqrt(self.head_dim),
            thresh_type=self.sparse.thresh_type,
        )
        return PrimsRoutes(
            q_block_size=SOL_BLOCK_SIZE,
            kv_block_size=SOL_BLOCK_SIZE,
            exact_block_bits=bits,
            k_summary=keys,
            v_summary=values,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        *,
        batch_size: int,
        seq_len: int,
        seq_len_kv: int | None = None,
        valid_seq_len: int | None = None,
        discard_padded_queries: bool = False,
        key_padding_mask: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        routes: object = None,
        attention_mask: str = "full",
        **kwargs: object,
    ) -> torch.Tensor:
        del kwargs
        allow_padding = self.recipe is None
        validate_trtllm_self_attention(
            seq_len=seq_len,
            seq_len_kv=seq_len_kv,
            attention_mask=attention_mask,
            discard_padded_queries=discard_padded_queries,
            valid_seq_len=valid_seq_len,
            key_padding_mask=key_padding_mask,
            allow_padding=allow_padding,
            routes=routes,
            allow_routes=False,
        )
        if (
            allow_padding
            and discard_padded_queries
            and (valid_seq_len is not None or key_padding_mask is not None)
        ):
            trimmed = trim_host_prefix(
                q,
                k,
                v,
                batch_size=batch_size,
                seq_len=seq_len,
                valid_seq_len=valid_seq_len,
                out_dim=self.num_heads * self.head_dim,
                run_trimmed=lambda qt, kt, vt, length: self.forward(
                    qt, kt, vt, batch_size=batch_size, seq_len=length, timestep=timestep
                ),
            )
            if trimmed is not None:
                return trimmed
        q, k, v = require_separate_qkv(q, k, v)
        sol_routes = self._sol_routes(q, k, v, timestep)
        if sol_routes is not None:
            if self._routed is None:
                raise RuntimeError("TRTLLM SOL routed delegate was not built for this layer.")
            return self._routed._run_routed(
                q, k, v, sol_routes, skip_threshold_active=False
            ).flatten(2)
        if self._dense is None:
            raise RuntimeError("TRTLLM SOL dense fallback was not built for this layer.")
        return self._dense.forward(q, k, v, batch_size=batch_size, seq_len=seq_len)
