# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo DEP16 generation and verification on four GB300 trays."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

from ..core import (
    ErgoDecoder,
    ErgoModel,
    LayerWeights,
    PagedModel,
    PlainDecodeTarget,
    PlainPrefillTarget,
    StagedDecoder,
    StagedDecodeTarget,
    prepare_expert_exchange,
)
from ..core import StagedPrefillTarget as PrefillTarget
from ..kernels.paged_verify_launch import QUERY_ROWS
from ..ops.attention.ergo_sliding_attention import SlidingAttention
from ..ops.moe.ergo_mxfp4_experts import DEP16_NARROW_TILE_BLOCKS, ergo_mxfp4_experts

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

    from ..kernels.collective_residual_plan import CollectiveResidualPlan
    from ..paged_attention import PagedGlobalAttention


class DecodeTarget(StagedDecodeTarget):
    """Overlap the shared expert with a uniform captured generation batch."""

    overlap = True
    _verify_sms = 0
    _verify_rows = range(QUERY_ROWS, 12 * QUERY_ROWS + 1, QUERY_ROWS)

    def __init__(
        self,
        core: ErgoDecoder,
        layers: list[LayerWeights],
        tp_sum: Callable,
        *,
        pages: PagedGlobalAttention | None = None,
    ) -> None:
        super().__init__(core, layers, tp_sum, pages=pages)
        self._sliding: dict[int, SlidingAttention] = {}
        d = core.dims
        if self._shared_stream is None or not core.attention_dp:
            return
        enabled = (
            self._enable_pdl
            and d.dtype == torch.bfloat16
            and (d.hidden, d.inter, d.top_k, d.local_experts, d.num_experts)
            == (8192, 4096, 8, 16, 256)
        )
        plan = None
        error = None
        if enabled:
            # Every rank must reach the setup vote even if the DSL import or compilation fails.
            try:
                from cutlass.base_dsl.common import DSLBaseError
            except (ImportError, OSError, RuntimeError) as exc:
                error = exc
            else:
                try:
                    from ..kernels.routed_experts import DecodeExpertPlan

                    plan = DecodeExpertPlan.build(
                        core.w["final_norm"].device, d.local_experts, enable_pdl=self._enable_pdl
                    )
                except (
                    DSLBaseError,
                    ImportError,
                    OSError,
                    RuntimeError,
                    MemoryError,
                    ValueError,
                ) as exc:
                    error = exc
        core.comm = prepare_expert_exchange(
            core, plan is not None, self._verify_rows[-1], plan_error=error
        )
        if plan is not None:
            self._verify_sms = plan.num_sms
            self._dp_verify_experts = functools.partial(
                ergo_mxfp4_experts, decode_plan=plan, dep16_verify=True, exchange=core.comm
            )

        if (
            enabled
            and core.window == 512
            and (d.heads_q, d.heads_kv, core.checkpoint.head_dim) == (64, 8, 128)
        ):
            device = core.w["final_norm"].device
            self._sliding = {
                s: SlidingAttention(device, self._enable_pdl, kv_heads=8, splits=s) for s in (5, 6)
            }

    def _step_attention(self, md: TrtllmAttentionMetadata) -> tuple[Callable, Callable]:
        global_attention, local = super()._step_attention(md)
        if (
            self._sliding
            and md.is_cuda_graph
            and not md.num_contexts
            and not md.is_spec_dec_tree
            and 5 <= md.num_seqs <= 7
            and md.num_tokens == md.num_seqs * QUERY_ROWS
        ):
            # One cluster per KV head. The smaller batch leaves room for another split.
            plan = self._sliding[6 if md.num_seqs == 5 else 5]
            local = plan.bind(
                md.kv_cache_manager,
                md.kv_cache_block_offsets,
                md.kv_lens_cuda_runtime[: md.num_seqs],
            )
        return global_attention, local

    def _expert_join_sms(self, rows: int, captured: bool, dp_sizes: list[int] | None) -> int:
        # Stage MXFP8 for the large expert tile only when this rank dispatches its own rows.
        if (
            rows > DEP16_NARROW_TILE_BLOCKS * QUERY_ROWS
            and self.core.comm is not None
            and self._dp_verify_experts is not None
            and self._shared_stream is not None
            and self._overlap_shared(rows, dp_sizes, captured, None)
        ):
            return self._verify_sms
        return 0

    def _overlap_shared(
        self,
        num_tokens: int,
        dp_sizes: list[int] | None,
        captured: bool,
        collective: CollectiveResidualPlan | None,
    ) -> bool:
        return captured and dp_sizes is None and num_tokens in self._verify_rows


class ModelingV2ErgoDep16(ErgoModel):
    """Aggregate DEP16 keeps native attention for both types of step."""

    step_targets = (PlainPrefillTarget, PlainDecodeTarget)


class ModelingV2ErgoPagedAttentionDP(PagedModel):
    """Use compact prefill scratch for generation and allow larger direct requests."""

    step_targets = (PrefillTarget, DecodeTarget)

    def post_load_weights(self) -> None:
        super().post_load_weights()
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

        mapping = self.model.model_config.mapping
        # All ranks must enter the same setup collectives, including ranks with no live requests.
        ready = (
            self.spec_worker is not None
            and self.draft_model is not None
            and not torch.are_deterministic_algorithms_enabled()
            and os.environ.get("FORCE_DETERMINISTIC") != "1"
        )
        spec = self.spec_config
        sample = (
            spec is not None
            and spec.use_rejection_sampling
            and spec.rejection_sample_method == "block"
            and spec.advanced_sampling_mode is AdvancedSamplingMode.FULL
            and self.spec_worker is not None
            and self.draft_model is not None
            and self.spec_worker.can_bind_ancestral_sampler(self.draft_model)
        )
        votes = MnnvlMemory.get_comm(mapping).allgather((ready, sample))
        if not all(available for available, _ in votes):
            return
        assert self.spec_worker is not None and self.draft_model is not None
        if self.model.comm is not None:
            from ..speculative.ergo_draft_projections import prepare_draft_mlp
            from ..speculative.ll_logits_ag import bind_dep16_logits

            self.spec_worker.block_mlp = prepare_draft_mlp(self.draft_model, mapping)
            bind_dep16_logits(self)
        if all(eligible for _, eligible in votes):
            self.spec_worker.enable_fused_ancestral_sampling(self.draft_model)

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> StagedDecoder:
        return StagedDecoder(
            model_config, step_targets=cls.step_targets, mixed_global=True, generation_only=True
        )
