# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense PrimTS FP8 and VC-Attention adapter backed by ``catalog/attention/prims_dense_attention.py``."""

from __future__ import annotations

import math
from collections import OrderedDict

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
from .base import H3StepContext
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


def vc_smooth_phase(denoise_step: tuple[int, int] | None) -> int | None:
    """Return the V-Smooth phase for ``denoise_step`` used to key CUDA graphs.

    Returns ``3`` for a cold start (step 0), ``2`` for a periodic warm refresh, ``1`` to
    keep the existing permutation with value smoothing, ``0`` outside the smoothing window,
    or ``None`` when no denoising step is active.
    """
    if denoise_step is None:
        return None
    step, num_steps = denoise_step
    if step >= math.ceil(_VC_SMOOTH_FRACTION * num_steps):
        return 0
    if step == 0:
        return 3
    return 2 if step % _VC_REFRESH_INTERVAL == 0 else 1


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


MAX_PRIMS_DENSE_PLANS = 16


class _BoundedPlanDict(OrderedDict):
    """OrderedDict with bounded LRU eviction when new keys are inserted."""

    def __init__(self, max_entries: int) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}.")
        super().__init__()
        self.max_entries = max_entries

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def get(self, key, default=None):
        if key in self:
            self.move_to_end(key)
            return super().__getitem__(key)
        return default

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.max_entries:
            self.popitem(last=False)


class H3PrimsDensePlanCache:
    """Shared bounded-LRU PrimTS dense plan cache registered on ``H3AttentionRuntime``."""

    def __init__(self, *, max_plans: int = MAX_PRIMS_DENSE_PLANS) -> None:
        if max_plans < 1:
            raise ValueError(f"max_plans must be >= 1, got {max_plans}.")
        self.max_plans = max_plans
        self.plans: dict[tuple[object, ...], object] = _BoundedPlanDict(max_plans)

    def cleanup(self) -> None:
        """Clear cached PrimTS dense plans."""
        self.plans.clear()


class H3PrimsDenseAttention(H3TrtllmAttentionBase):
    """Per-tensor FP8 and VC-Attention backed by ``prims_dense_attention``."""

    accepted_inputs = frozenset({"step_context"})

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
            sparse_params=resolve_skip_softmax_params(config, module_name=module_name),
        )

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        recipe: QuantAttentionConfig | VCQuantAttentionConfig,
        runtime: H3AttentionRuntime | None = None,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
        sparse_params: H3SkipSoftmax | None = None,
    ) -> None:
        """Initialize dense PrimTS per-tensor FP8 or VC-Attention.

        Args:
            num_heads: Local query head count.
            head_dim: Per-head channel width.
            recipe: Per-tensor FP8 or VC quantization configuration.
            runtime: Shared ``H3AttentionRuntime`` holding dense PrimTS plan caches.
            layer_idx: Transformer block index.
            num_kv_heads: Local KV head count, defaulting to ``num_heads``.
            sparse_params: Optional resolved skip-softmax schedule; rejected because dense PrimTS
                does not support skip-softmax.
        """
        super().__init__(
            num_heads=num_heads,
            head_dim=head_dim,
            runtime=runtime,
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
                f"{label} requires an available dense PrimTS provider (TLLM_FMHA_LIBS=+prims_ts)."
            )
        self.accepted_inputs = (
            frozenset({"step_context"})
            if isinstance(recipe, VCQuantAttentionConfig) and not recipe.repair_budget
            else frozenset()
        )
        self.plan_cache = self.runtime.get_resource(H3PrimsDensePlanCache)
        self.dense_plans = self.plan_cache.plans
        self.vc_shape: tuple[int, ...] | None = None
        self.vc_grouping: PrimTSValueGrouping | None = None
        self.vc_step: int | None = None
        self.vc_last_step: int | None = None
        self.vc_needs_cold_start = False

    @torch.compiler.disable
    def _run_dense(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        step_context: H3StepContext | None = None,
    ) -> torch.Tensor:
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
                step = step_context.denoise_step if step_context is not None else None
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
        step_context: H3StepContext | None = None,
    ) -> torch.Tensor:
        del batch_size
        validate_trtllm_self_attention(
            seq_len=seq_len,
            seq_len_kv=seq_len_kv,
            attention_mask=attention_mask,
            allow_padding=False,
        )
        q, k, v = require_separate_qkv(q, k, v)
        return self._run_dense(q, k, v, step_context=step_context).flatten(2)
