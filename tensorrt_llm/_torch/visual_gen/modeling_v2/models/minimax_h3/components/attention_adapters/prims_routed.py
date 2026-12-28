# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Routed PrimTS attention adapter backed by ``catalog/attention/prims_routed_attention.py``."""

from __future__ import annotations

import math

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
from ...ops.vsa import H3VSARoutes
from .fmha_registry import H3FmhaRegistry
from .prims_dense import _BoundedPlanDict
from .runtime import H3AttentionRuntime
from .skip_softmax_threshold import (
    H3SkipSoftmax,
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


def _vsa_routes_to_prims(routes: H3VSARoutes, *, batch: int, heads: int) -> PrimsRoutes:
    selected = routes.selected
    metadata = routes.metadata
    ntiles = metadata.sizes.numel()
    prefix = metadata.prefix_tiles
    mask = torch.zeros(
        (batch, heads, ntiles, ntiles), device=selected.device, dtype=torch.bool
    ).scatter_(-1, selected, True)
    mask[..., :prefix] = True
    mask[:, :, :prefix, :] = True
    counts = mask.sum(-1, dtype=torch.int32)
    ends = counts.flatten().cumsum(0, dtype=torch.int32).view(batch, heads, -1)
    starts = ends - counts
    indptr = torch.cat((starts, ends[..., -1:]), dim=-1).contiguous()
    indices = mask.nonzero()[:, -1].to(torch.int32).contiguous()
    return PrimsRoutes(
        q_block_size=64,
        kv_block_size=64,
        max_blocks_per_row=ntiles,
        block_indptr=indptr,
        block_indices=indices,
        kv_valid_bits=metadata.valid_bits[None].expand(batch, -1).contiguous(),
    )


MAX_PRIMS_ROUTED_PLANS = 16


class H3PrimsRoutedPlanCache:
    """Shared bounded-LRU PrimTS block-sparse plan cache registered on ``H3AttentionRuntime``."""

    def __init__(self, *, max_plans: int = MAX_PRIMS_ROUTED_PLANS) -> None:
        if max_plans < 1:
            raise ValueError(f"max_plans must be >= 1, got {max_plans}.")
        self.max_plans = max_plans
        self.plans: dict[tuple[object, ...], object] = _BoundedPlanDict(max_plans)

    def cleanup(self) -> None:
        """Clear cached PrimTS block-sparse plans."""
        self.plans.clear()


class H3PrimsRoutedAttention(H3TrtllmAttentionBase):
    """Block-sparse (VSA / SOL) and V-smoothed Sage adapter via ``prims_routed_attention``."""

    accepted_inputs = frozenset({"routes", "timestep", "valid_seq_len", "discard_padded_queries"})
    padded_config_description = "unquantized TRTLLM SOL"

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        if attention_config.backend != "TRTLLM":
            return False
        sparse = getattr(attention_config, "sparse_attention_config", None)
        recipe = getattr(attention_config, "quant_attention_config", None)
        if isinstance(sparse, (VideoSparseAttentionConfig, SolAttentionConfig)):
            return recipe is None or isinstance(
                recipe, (QuantAttentionConfig, SageQuantAttentionConfig)
            )
        if sparse is not None and not isinstance(sparse, SkipSoftmaxAttentionConfig):
            return False
        return isinstance(recipe, SageQuantAttentionConfig) and recipe.smooth_v

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        """Unquantized TRTLLM SOL trims to one host prefix per batch while the underlying catalog
        ops declare ``KeyPadding.NONE``."""
        if (
            isinstance(
                getattr(attention_config, "sparse_attention_config", None), SolAttentionConfig
            )
            and getattr(attention_config, "quant_attention_config", None) is None
        ):
            return KeyPadding.PREFIX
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
        runtime: H3AttentionRuntime | None = None,
    ) -> H3PrimsRoutedAttention:
        """Construct ``H3PrimsRoutedAttention`` from a model config."""
        sparse = config.attention.sparse_attention_config
        sol_params = (
            normalize_sol_params(sparse) if isinstance(sparse, SolAttentionConfig) else None
        )
        return cls(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            recipe=config.attention.quant_attention_config,
            runtime=runtime,
            sparse_params=resolve_skip_softmax_params(config, module_name=module_name),
            sol_params=sol_params,
        )

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        runtime: H3AttentionRuntime | None = None,
        recipe: BaseQuantAttentionConfig | None = None,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
        sparse_params: H3SkipSoftmax | None = None,
        sol_params: SolAttentionConfig | None = None,
    ) -> None:
        """Initialize routed PrimTS block-sparse, SOL, or V-smoothed Sage attention.

        Args:
            num_heads: Local query head count.
            head_dim: Per-head channel width.
            runtime: Shared ``H3AttentionRuntime`` holding block-sparse plans.
            recipe: Optional per-tensor FP8 or Sage quantization configuration.
            layer_idx: Transformer block index.
            num_kv_heads: Local KV head count, defaulting to ``num_heads``.
            sparse_params: Optional resolved per-layer skip-softmax schedule.
            sol_params: Optional normalized SOL predictor parameters.
        """
        super().__init__(
            num_heads=num_heads,
            head_dim=head_dim,
            runtime=runtime,
            layer_idx=layer_idx,
            num_kv_heads=num_kv_heads,
        )
        self.fmha = H3FmhaRegistry()
        self.plan_cache = self.runtime.get_resource(H3PrimsRoutedPlanCache)
        self.recipe = recipe
        self.sparse = sparse_params
        self.sol_params = sol_params
        self.skip_softmax = isinstance(sparse_params, H3SkipSoftmax)
        if isinstance(recipe, QuantAttentionConfig) and not self.fmha.has("prims_ts_block_sparse"):
            raise RuntimeError(
                "The per-tensor FP8 routed recipe requires an available PrimTS block-sparse "
                "provider (TLLM_FMHA_LIBS=+prims_ts_block_sparse)."
            )
        inputs: set[str] = set()
        if sol_params is not None:
            if recipe is None:
                inputs.update(("valid_seq_len", "discard_padded_queries"))
        else:
            inputs.add("routes")
            if self.skip_softmax:
                inputs.add("timestep")
        self.accepted_inputs = frozenset(inputs)

    @torch.compiler.disable
    def _predict_sol_routes(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> PrimsRoutes:
        from .....catalog.attention.sol_predictor import SOL_BLOCK_SIZE, sol_predictor

        assert self.sol_params is not None
        bits, keys, values = sol_predictor(
            q,
            k,
            v,
            tau=self.sol_params.tau,
            sm_scale=1.0 / math.sqrt(self.head_dim),
            thresh_type=self.sol_params.thresh_type,
        )
        return PrimsRoutes(
            q_block_size=SOL_BLOCK_SIZE,
            kv_block_size=SOL_BLOCK_SIZE,
            exact_block_bits=bits,
            k_summary=keys,
            v_summary=values,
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
            plans=self.plan_cache.plans,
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
        timestep: torch.Tensor | None = None,
        routes: PrimsRoutes | H3VSARoutes | None = None,
        attention_mask: str = "full",
    ) -> torch.Tensor:
        allow_padding = self.sol_params is not None and self.recipe is None
        validate_trtllm_self_attention(
            seq_len=seq_len,
            seq_len_kv=seq_len_kv,
            attention_mask=attention_mask,
            discard_padded_queries=discard_padded_queries,
            valid_seq_len=valid_seq_len,
            allow_padding=allow_padding,
        )
        if allow_padding and discard_padded_queries and valid_seq_len is not None:
            trimmed = trim_host_prefix(
                q,
                k,
                v,
                batch_size=batch_size,
                seq_len=seq_len,
                valid_seq_len=valid_seq_len,
                out_dim=self.num_heads * self.head_dim,
                run_trimmed=lambda qt, kt, vt, length: self.forward(
                    qt, kt, vt, batch_size=batch_size, seq_len=length
                ),
            )
            if trimmed is not None:
                return trimmed
        q, k, v = require_separate_qkv(q, k, v)
        if self.sol_params is not None:
            if routes is not None:
                raise ValueError("SOL mode generates its own routes and does not accept routes=.")
            sol_routes = self._predict_sol_routes(q, k, v)
            return self._run_routed(q, k, v, sol_routes, skip_threshold_active=False).flatten(2)
        prims_routes: PrimsRoutes | None = (
            _vsa_routes_to_prims(routes, batch=batch_size, heads=self.num_heads)
            if isinstance(routes, H3VSARoutes)
            else routes
        )
        skip_threshold_active = (
            resolve_skip_softmax_threshold_scale_factor(None, self.sparse, timestep) is not None
            if self.skip_softmax
            else False
        )
        return self._run_routed(
            q, k, v, prims_routes, skip_threshold_active=skip_threshold_active
        ).flatten(2)
