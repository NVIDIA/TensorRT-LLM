# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo DEP8 prefill on two GB300 trays. Mixed steps retain their generation suffix."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.pyexecutor.forward_progress import LayerProgress

from ..cache_manager import ErgoKVCacheManager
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
from ..ops.moe.context_experts import ContextExperts
from ..ops.moe.expert_placement import ExpertPlacement

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManagerConfig

    from ..kernels.collective_residual_plan import CollectiveResidualPlan


# FlashInfer exchange width when native context experts are unavailable.
_EXCHANGE_ROWS = ContextExperts.fallback_rows
# Largest context step per rank: two launches of the native exchange.
_MAX_CONTEXT_ROWS = 2 * ContextExperts.max_num_tokens_per_rank
# The GPU work of decoder layers 0 to 2 covers the host's finish of the in-flight batch.
_LATE_FINISH_LAYER = 2
# The host fetches, schedules and prepares the next batch in the last 80 ms of the forward.
_LATE_SCHEDULE_LEAD_MS = 80.0
# Decoder layers before the last one that are marked; the last 16 cover the lead.
_LATE_MARK_OFFSETS = (1, 2, 3, 4, 6, 8, 12, 16)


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

    def __init__(self, model_config: ModelConfig, **kwargs) -> None:
        super().__init__(model_config, **kwargs)
        # Both targets report: a rank with only a dummy row runs the decode target.
        self.layer_progress = LayerProgress(
            _LATE_FINISH_LAYER, _LATE_SCHEDULE_LEAD_MS, _LATE_MARK_OFFSETS
        )

    def prepare_targets(self) -> None:
        super().prepare_targets()
        d = self.dims
        enabled = (
            get_env_enable_pdl()
            and self.model_config.max_num_tokens is not None
            and 4096 <= self.model_config.max_num_tokens <= _MAX_CONTEXT_ROWS
            and d.dtype == torch.bfloat16
            and (d.hidden, d.inter, d.top_k, d.local_experts, d.num_experts)
            == (8192, 4096, 8, 32, 256)
        )
        self.comm = prepare_expert_exchange(self, enabled, _EXCHANGE_ROWS)
        self._context_experts = (
            ContextExperts.prepare(self.model_config.mapping, self._context_expert_layout)
            if self.comm is not None
            else None
        )
        if self._context_experts is not None and self._prefill is not None:
            # The native exchange moves experts between ranks to follow the routed load.
            self._expert_placement = ExpertPlacement(
                self._context_experts,
                {i: L.owner for i, L in enumerate(self._prefill._layers) if L.owner is not None},
                _MAX_CONTEXT_ROWS,
            )

    def _context_expert_layout(self) -> tuple[list[int], Callable] | None:
        """Check the fixed layout on the same NVLink domain as the existing exchange."""
        from . import native_ops

        mapping = self.model_config.mapping
        d = self.dims
        device = self.w["final_norm"].device
        if (
            native_ops is None
            or self._prefill is None
            or not self.attention_dp
            or not ContextExperts.max_num_tokens_per_rank
            <= self.model_config.max_num_tokens
            <= _MAX_CONTEXT_ROWS
            or d.expert_offset != self.rank * 32
            or d.replica_offset is not None
            or d.shared_local != 8192
        ):
            return None
        # The packed-norm kernel that also runs the BF16 shared expert as tasks of its launch.
        layout = native_ops.shared_context_expert_layout()
        if not ContextExperts.eligible(
            mapping, device, self._prefill._layers, self.checkpoint.rms_norm_eps, layout
        ):
            return None
        return layout, native_ops.shared_context_experts

    def _context_exchange(
        self, md: TrtllmAttentionMetadata, rows: int, sizes: list[int] | None
    ) -> tuple[ContextExperts | None, list[list[int]] | None]:
        # Idle ranks supply one physical dummy row. Both step targets use the same
        # transport for sizing and serving once all ranks have accepted the layout.
        plan = self._context_experts
        if plan is not None and not md.is_cuda_graph and md.kv_cache_manager is not None:
            counts = sizes if sizes is not None else [rows] * plan.ep_size
            if len(counts) == plan.ep_size and min(counts) > 0 and max(counts) <= _MAX_CONTEXT_ROWS:
                # A busiest rank above one launch splits every rank's rows over two launches.
                return plan, plan.rounds(counts)
        return None, self._context_exchange_chunks(rows, sizes)

    def _context_exchange_chunks(
        self, rows: int, sizes: list[int] | None
    ) -> list[list[int]] | None:
        # The receiver reserves one slot per source for each row on the busiest rank.
        # Use the gathered path when fewer than five ranks' worth of slots are active.
        counts = sizes if sizes is not None else [rows] * 8
        total, peak = sum(counts), max(counts)
        if min(counts) <= 0 or peak > 8192 or total < max(2 * _MOE_MAX_ROWS, 5 * peak):
            return None
        width = _EXCHANGE_ROWS
        return [[max(0, min(width, n - start)) for n in counts] for start in range(0, peak, width)]


class _ContextCacheManager(ErgoKVCacheManager):
    """Reuse host slots between large prefix transfers on DEP8 context workers."""

    def _build_cache_config(self, config: KVCacheManagerConfig) -> KVCacheManagerConfig:
        config._batch_host_restores = True
        return config


class ModelingV2ErgoPagedAttentionDP(PagedModel):
    """Share global heads and protect reusable prefixes on the context worker."""

    step_targets = (PrefillTarget, DecodeTarget)
    runtime_hooks = replace(
        PagedModel.runtime_hooks,
        prefer_cached_prefix=True,
        lend_prefix_wait_budget=True,
        retain_prefix_windows=True,
        pin_fork_windows=True,
        kv_fabric_write=True,
        kv_cache_manager_cls=_ContextCacheManager,
    )

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        # The overlap loop schedules late and finishes the in-flight batch in the next forward.
        self.runtime_hooks = replace(
            self.runtime_hooks, late_context_schedule=self.model.layer_progress
        )
        # The SM103 paged attention path accepts 32-token pages with a 512-token window.
        if self.model.window == 512:
            self.runtime_hooks = replace(self.runtime_hooks, block_aligned_context_chunks=True)
        # Each context-only request sends a drafted first block for the generation worker to verify.
        if self.spec_worker is not None:
            self.spec_worker.enable_context_blocks()

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> StagedDecoder:
        return ContextDecoder(
            model_config, step_targets=cls.step_targets, mixed_global=True, share_heads=True
        )
