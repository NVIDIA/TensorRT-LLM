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

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManagerConfig

    from ..kernels.collective_residual_plan import CollectiveResidualPlan


# FlashInfer exchange width when native context experts are unavailable.
_EXCHANGE_ROWS = 4096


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
        self.comm = prepare_expert_exchange(self, enabled, _EXCHANGE_ROWS)
        self._context_experts = (
            ContextExperts.prepare(self.model_config.mapping, self._context_expert_layout)
            if self.comm is not None
            else None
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
            or self.model_config.max_num_tokens != 8192
            or (mapping.world_size, mapping.tp_size, mapping.moe_ep_size, mapping.moe_tp_size)
            != (8, 8, 8, 1)
            or mapping.gpus_per_node != 4
            or d.expert_offset != self.rank * 32
            or d.replica_offset is not None
            or device.index != torch.cuda.current_device()
            or not 0 < self.checkpoint.rms_norm_eps < float("inf")
        ):
            return None
        shapes = ((32, 4096, 4096), (32, 4096, 256), (32, 8192, 2048), (32, 8192, 128), (32, 8192))
        for layer in self._prefill._layers:
            if layer.router is None:
                continue
            if layer.owner is None:
                return None
            for i, (tensor, shape) in enumerate(zip(layer.owner, shapes, strict=True)):
                if (
                    tensor.device != device
                    or tensor.shape != shape
                    or tensor.dtype != (torch.float32 if i == 4 else torch.uint8)
                    or not tensor.is_contiguous()
                    or tensor.data_ptr() % 128
                ):
                    return None
        layout = native_ops.context_expert_layout()
        if not layout:
            return None
        # Keep headroom for a full fallback tile until every peer accepts the layout.
        scratch = _EXCHANGE_ROWS * mapping.moe_ep_size * d.top_k * d.hidden * 2
        if torch.cuda.mem_get_info(device)[0] < layout[0] + scratch:
            return None
        return layout, native_ops.context_experts

    def _context_exchange(
        self, md: TrtllmAttentionMetadata, rows: int, sizes: list[int] | None
    ) -> tuple[ContextExperts | None, list[list[int]] | None]:
        # Idle ranks supply one physical dummy row. Both step targets use the same
        # transport for sizing and serving once all ranks have accepted the layout.
        plan = self._context_experts
        if plan is not None and not md.is_cuda_graph and md.kv_cache_manager is not None:
            counts = sizes if sizes is not None else [rows] * plan.ep_size
            if (
                len(counts) == plan.ep_size
                and min(counts) > 0
                and max(counts) <= plan.max_num_tokens_per_rank
            ):
                return plan, [counts]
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
        kv_fabric_write=True,
        kv_cache_manager_cls=_ContextCacheManager,
    )

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        # The SM103 paged attention path accepts 32-token pages with a 512-token window.
        if self.model.window == 512:
            self.runtime_hooks = replace(self.runtime_hooks, block_aligned_context_chunks=True)

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> StagedDecoder:
        return ContextDecoder(
            model_config, step_targets=cls.step_targets, mixed_global=True, share_heads=True
        )
