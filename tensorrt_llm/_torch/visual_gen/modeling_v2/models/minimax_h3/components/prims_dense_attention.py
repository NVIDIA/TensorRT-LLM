# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense PrimTS FP8 and VC-Attention adapter for H3."""

from __future__ import annotations

import math

import torch

from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    QuantAttentionConfig,
    VCQuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig, SolAttentionConfig

from ....catalog.attention import KeyPadding
from ....catalog.attention.prims_dense_attention import prims_dense_attention, vc_token_permutation
from .fmha_registry import H3FmhaRegistry
from .skip_softmax_threshold import H3SkipSoftmax
from .trtllm_context_attention import _compact, resolve_skip_softmax_params

_VC_SMOOTH_FRACTION = 0.25
_VC_REFRESH_INTERVAL = 4


class PrimTSValueGrouping:
    """Token permutation and centroids held across denoising steps."""

    def __init__(self):
        self.permutation = None
        self.centroids = None

    def refresh(self, v: torch.Tensor, *, cold: bool) -> None:
        perm, centroids = vc_token_permutation(v, init_centroids=None if cold else self.centroids)
        if self.permutation is None:
            self.permutation = perm.to(torch.int32)
            self.centroids = centroids
        else:
            # CUDA graph replay reads the same permutation and centroid buffers.
            self.permutation.copy_(perm.to(torch.int32))
            self.centroids.copy_(centroids)


class H3PrimsDenseAttention:
    """Per-tensor FP8 and VC-Attention backed by ``prims_dense_attention``."""

    heads_first = False
    takes_token_tags = False

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        if attention_config.backend != "TRTLLM":
            return False
        if isinstance(
            getattr(attention_config, "sparse_attention_config", None), SolAttentionConfig
        ):
            return False
        recipe = getattr(attention_config, "quant_attention_config", None)
        return isinstance(recipe, (VCQuantAttentionConfig, QuantAttentionConfig))

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        return KeyPadding.NONE

    @staticmethod
    def support_fused_qkv() -> bool:
        return False

    @classmethod
    def build(cls, config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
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
        recipe: QuantAttentionConfig | VCQuantAttentionConfig,
        attention_metadata_state: dict,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
        sparse_params: H3SkipSoftmax | SkipSoftmaxAttentionConfig | None = None,
    ) -> None:
        if attention_metadata_state is None:
            raise ValueError("TRTLLM attention requires model-scoped attention metadata state.")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx
        self.recipe = recipe
        self.metadata_state = attention_metadata_state
        self.skip_softmax = isinstance(sparse_params, (H3SkipSoftmax, SkipSoftmaxAttentionConfig))
        self.fmha = H3FmhaRegistry()
        if isinstance(recipe, VCQuantAttentionConfig) and not self.fmha.has("prims_ts"):
            raise RuntimeError(
                "VC attention requires an available dense PrimTS provider (TLLM_FMHA_LIBS=+prims_ts)."
            )
        if isinstance(recipe, QuantAttentionConfig) and not (
            self.fmha.has("prims_ts") or self.fmha.has("prims_ts_block_sparse")
        ):
            raise RuntimeError(
                "The per-tensor FP8 recipe requires an available PrimTS provider (TLLM_FMHA_LIBS=+prims_ts)."
            )
        self.dense_plans: dict = {}
        self.vc_shape = None
        self.vc_grouping: PrimTSValueGrouping | None = None
        self.vc_step: int | None = None
        self.vc_last_step: int | None = None
        self.vc_needs_cold_start = False

    @torch.compiler.disable
    def _run_dense(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if not self.fmha.dense_explicitly_enabled or not self.fmha.has("prims_ts"):
            raise RuntimeError(
                "The per-tensor FP8 recipe requires an available dense PrimTS provider (TLLM_FMHA_LIBS=+prims_ts)."
            )
        if self.skip_softmax:
            raise ValueError("Per-tensor and VC PrimTS attention require dense attention.")
        recipe = self.recipe
        vc = {}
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
        valid_seq_len: int | None = None,
        discard_padded_queries: bool = False,
        key_padding_mask: torch.Tensor | None = None,
        attention_mask: str = "full",
        **kwargs,
    ) -> torch.Tensor:
        del batch_size, kwargs
        if seq_len_kv not in (None, seq_len) or attention_mask != "full":
            raise ValueError("H3 TRTLLM attention requires full self-attention.")
        if discard_padded_queries and (valid_seq_len is not None or key_padding_mask is not None):
            raise ValueError(
                "TRTLLM padding requires dense self-attention with discarded padded queries."
            )
        if k is None or v is None:
            raise ValueError("Quantized and sparse H3 attention require separate Q, K and V.")
        q, k, v = _compact(q, k, v)
        return self._run_dense(q, k, v).flatten(2)
