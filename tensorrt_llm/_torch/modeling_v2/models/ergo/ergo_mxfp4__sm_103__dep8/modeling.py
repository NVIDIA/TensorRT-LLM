# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo DEP8 prefill on two GB300 trays. Mixed steps retain their generation suffix."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig

from ..core import (
    _MOE_MAX_ROWS,
    ErgoModel,
    PagedModel,
    PlainDecodeTarget,
    PlainPrefillTarget,
    StagedDecoder,
    StagedPrefillTarget,
    prepare_expert_exchange,
)
from ..core import StagedDecodeTarget as DecodeTarget

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata

    from ..kernels.collective_residual_plan import CollectiveResidualPlan


class PrefillTarget(StagedPrefillTarget):
    """Overlap local experts with the gather when the full prefill batch fills a tile."""

    overlap = True
    _group_context_qk = True
    _bind_context_batch = True
    _use_prefill_experts = True

    def _overlap_shared(
        self,
        num_tokens: int,
        dp_sizes: list[int] | None,
        captured: bool,
        collective: CollectiveResidualPlan | None,
    ) -> bool:
        rows = sum(dp_sizes) if dp_sizes is not None else num_tokens * self._expert_ranks
        return not captured and num_tokens > 0 and rows >= _MOE_MAX_ROWS


class ModelingV2ErgoDep8(ErgoModel):
    """Aggregate DEP8 keeps native attention for both types of step."""

    step_targets = (PlainPrefillTarget, PlainDecodeTarget)


class ContextDecoder(StagedDecoder):
    """Both step targets use the same EP group, including ranks with a single dummy row."""

    def post_load_weights(self) -> None:
        super().post_load_weights()
        d = self.dims
        enabled = (
            get_env_enable_pdl()
            and self.model_config.max_num_tokens is not None
            and 4096 <= self.model_config.max_num_tokens <= 8192
            and d.dtype == torch.bfloat16
            and (d.hidden, d.inter, d.top_k, d.local_experts, d.num_experts)
            == (8192, 4096, 8, 32, 256)
        )
        self.comm = prepare_expert_exchange(self, enabled, _MOE_MAX_ROWS // 8)

    def _context_exchange_chunks(
        self, md: AttentionMetadata, rows: int, sizes: list[int] | None
    ) -> list[list[int]] | None:
        # Keep the larger all-gather allocation in the group-wide KV memory estimate.
        if getattr(md.kv_cache_manager, "is_estimating_kv_cache", False):
            return None
        # The receiver reserves one slot per source for each row on the busiest rank.
        # Use the gathered path when fewer than five ranks' worth of slots are active.
        counts = sizes if sizes is not None else [rows] * 8
        total, peak = sum(counts), max(counts)
        if min(counts) <= 0 or peak > 8192 or total < max(2 * _MOE_MAX_ROWS, 5 * peak):
            return None
        width = _MOE_MAX_ROWS // 8
        return [[max(0, min(width, n - start)) for n in counts] for start in range(0, peak, width)]


class ModelingV2ErgoPagedAttentionDP(PagedModel):
    """Share global heads and protect reusable prefixes on the context worker."""

    step_targets = (PrefillTarget, DecodeTarget)
    runtime_hooks = replace(
        PagedModel.runtime_hooks, prefer_cached_prefix=True, retain_prefix_windows=True
    )

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> StagedDecoder:
        return ContextDecoder(
            model_config, step_targets=cls.step_targets, mixed_global=True, share_heads=True
        )
