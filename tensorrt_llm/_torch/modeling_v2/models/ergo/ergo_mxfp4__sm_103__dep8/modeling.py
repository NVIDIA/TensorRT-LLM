# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo DEP8 prefill on two GB300 trays. Mixed steps retain their generation suffix."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from tensorrt_llm._torch.model_config import ModelConfig

from ..core import (
    _MOE_MAX_ROWS,
    ErgoModel,
    PagedModel,
    PlainDecodeTarget,
    PlainPrefillTarget,
    StagedDecoder,
    StagedPrefillTarget,
)
from ..core import StagedDecodeTarget as DecodeTarget

if TYPE_CHECKING:
    from ..kernels.collective_residual_plan import CollectiveResidualPlan


class PrefillTarget(StagedPrefillTarget):
    """Overlap local experts with the gather when the full prefill batch fills a tile."""

    overlap = True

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


class ModelingV2ErgoPagedAttentionDP(PagedModel):
    """Share global heads and protect reusable prefixes on the context worker."""

    step_targets = (PrefillTarget, DecodeTarget)
    runtime_hooks = replace(
        PagedModel.runtime_hooks, prefer_cached_prefix=True, retain_prefix_windows=True
    )

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> StagedDecoder:
        return StagedDecoder(
            model_config, step_targets=cls.step_targets, mixed_global=True, share_heads=True
        )
