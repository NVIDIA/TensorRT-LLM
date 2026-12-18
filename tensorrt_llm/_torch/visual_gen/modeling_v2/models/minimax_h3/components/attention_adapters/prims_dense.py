# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense PrimTS FP8 and VC-Attention adapter backed by ``catalog/attention/prims_dense_attention.py``."""

from __future__ import annotations

import math

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    QuantAttentionConfig,
    VCQuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig

from .....catalog.attention import KeyPadding
from .....catalog.attention.prims_dense_attention import prims_dense_attention, vc_token_permutation
from .fmha_registry import H3FmhaRegistry
from .runtime import H3AttentionRuntime
from .skip_softmax_threshold import H3SkipSoftmax, resolve_skip_softmax_params
from .trtllm_common import (
    H3TrtllmAttentionBase,
    require_separate_qkv,
    validate_trtllm_self_attention,
)

_VC_SMOOTH_FRACTION = 0.25
_VC_REFRESH_INTERVAL = 4


class PrimTSValueGrouping:
    """Token permutation and centroids held across denoising steps."""

    def __init__(self) -> None:
        self.permutation: torch.Tensor | None = None
        self.centroids: torch.Tensor | None = None

    def refresh(self, v: torch.Tensor, *, cold: bool) -> None:
        perm, centroids = vc_token_permutation(v, init_centroids=None if cold else self.centroids)
        if self.permutation is None or self.centroids is None:
            self.permutation = perm.to(torch.int32)
            self.centroids = centroids
        else:
            # CUDA graph replay reads the same permutation and centroid buffers.
            self.permutation.copy_(perm.to(torch.int32))
            self.centroids.copy_(centroids)


class H3PrimsDensePlanCache:
    """Shared PrimTS dense plan cache registered on ``H3AttentionRuntime``."""

    def __init__(self) -> None:
        self.plans: dict[tuple[object, ...], object] = {}

    def cleanup(self) -> None:
        """Clear cached PrimTS dense plans."""
        self.plans.clear()


class H3PrimsDenseAttention(H3TrtllmAttentionBase):
    """Per-tensor FP8 and VC-Attention backed by ``prims_dense_attention``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        if attention_config.backend != "TRTLLM":
            return False
        sparse = getattr(attention_config, "sparse_attention_config", None)
        if sparse is not None and not isinstance(sparse, SkipSoftmaxAttentionConfig):
            return False
        return isinstance(
            getattr(attention_config, "quant_attention_config", None),
            (VCQuantAttentionConfig, QuantAttentionConfig),
        )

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
        runtime: H3AttentionRuntime | None = None,
    ) -> H3PrimsDenseAttention:
        """Construct ``H3PrimsDenseAttention`` from a model config."""
        recipe = config.attention.quant_attention_config
        assert isinstance(recipe, (QuantAttentionConfig, VCQuantAttentionConfig))
        return cls(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            recipe=recipe,
            runtime=runtime,
            attention_metadata_state=config.attention_metadata_state,
            sparse_params=resolve_skip_softmax_params(config, module_name=module_name),
        )

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        recipe: QuantAttentionConfig | VCQuantAttentionConfig,
        runtime: H3AttentionRuntime | None = None,
        attention_metadata_state: dict | None = None,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
        sparse_params: H3SkipSoftmax | None = None,
    ) -> None:
        """Initialize dense PrimTS per-tensor FP8 or VC-Attention.

        Args:
            num_heads: Local query head count.
            head_dim: Per-head channel width.
            recipe: Per-tensor FP8 or VC quantization configuration.
            runtime: Shared ``H3AttentionRuntime`` holding dense plans and ``denoise_step``.
            attention_metadata_state: Optional metadata dict used as a read-only ``denoise_step``
                fallback when ``runtime.denoise_step`` is ``None``.
            layer_idx: Transformer block index.
            num_kv_heads: Local KV head count, defaulting to ``num_heads``.
            sparse_params: Optional resolved skip-softmax schedule; rejected because dense PrimTS
                does not support skip-softmax.
        """
        super().__init__(
            num_heads=num_heads,
            head_dim=head_dim,
            runtime=runtime,
            attention_metadata_state=attention_metadata_state,
            layer_idx=layer_idx,
            num_kv_heads=num_kv_heads,
        )
        self.fmha = H3FmhaRegistry()
        self.recipe = recipe
        if sparse_params is not None:
            label = "VC" if isinstance(recipe, VCQuantAttentionConfig) else "Per-tensor FP8"
            raise ValueError(f"{label} PrimTS attention does not support skip-softmax.")
        if not self.fmha.prims_ts_explicitly_enabled or not self.fmha.has("prims_ts"):
            label = (
                "VC attention"
                if isinstance(recipe, VCQuantAttentionConfig)
                else "The per-tensor FP8 recipe"
            )
            raise RuntimeError(
                f"{label} requires an available dense PrimTS provider. "
                "Set TLLM_FMHA_ENABLE_PRIMS_TS_EXTRA=1. Check that the FMHA list includes prims_ts."
            )
        self.plan_cache = self.runtime.get_resource(H3PrimsDensePlanCache)
        self.dense_plans = self.plan_cache.plans
        self.vc_shape: tuple[int, ...] | None = None
        self.vc_grouping: PrimTSValueGrouping | None = None
        self.vc_step: int | None = None
        self.vc_last_step: int | None = None
        self.vc_needs_cold_start = False

    @torch.compiler.disable
    def _run_dense(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        recipe = self.recipe
        vc: dict[str, object] = {}
        if isinstance(recipe, VCQuantAttentionConfig):
            if recipe.repair_budget:
                vc["vc_repair_budget"] = recipe.repair_budget
            else:
                if self.vc_grouping is None or self.vc_shape != k.shape:
                    self.vc_grouping = PrimTSValueGrouping()
                    self.vc_shape = k.shape
                    self.vc_step = None
                    self.vc_last_step = None
                    self.vc_needs_cold_start = False
                step = self.runtime.denoise_step
                if step is None and self.metadata_state is not None:
                    step = self.metadata_state.get("denoise_step")
                if step is not None:
                    if self.vc_last_step is not None and step[0] < self.vc_last_step:
                        self.vc_needs_cold_start = True
                    self.vc_last_step = step[0]
                smooth = step is None or step[0] < math.ceil(_VC_SMOOTH_FRACTION * step[1])
                cold = self.vc_grouping.permutation is None or (
                    step is not None and (step[0] == 0 or self.vc_needs_cold_start)
                )
                refresh = cold or (
                    step is not None
                    and step[0] % _VC_REFRESH_INTERVAL == 0
                    and step[0] != self.vc_step
                )
                if smooth and refresh:
                    self.vc_grouping.refresh(v, cold=cold)
                    self.vc_step = None if step is None else step[0]
                    self.vc_needs_cold_start = False
                perm = (
                    self.vc_grouping.permutation if smooth or not self.vc_needs_cold_start else None
                )
                if perm is None:
                    perm = torch.arange(k.size(1), dtype=torch.int32, device=k.device)
                    perm = perm.view(1, 1, -1).expand(k.size(0), k.size(2), -1).contiguous()
                vc.update(vc_permutation=perm, vc_demean=smooth)
        return prims_dense_attention(
            q, k, v, plans=self.dense_plans, quantize_qk=recipe.qk_dtype == "fp8", **vc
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
        attention_mask: str = "full",
    ) -> torch.Tensor:
        del batch_size
        validate_trtllm_self_attention(
            seq_len=seq_len,
            seq_len_kv=seq_len_kv,
            attention_mask=attention_mask,
            allow_padding=False,
        )
        q, k, v = require_separate_qkv(q, k, v)
        return self._run_dense(q, k, v).flatten(2)
