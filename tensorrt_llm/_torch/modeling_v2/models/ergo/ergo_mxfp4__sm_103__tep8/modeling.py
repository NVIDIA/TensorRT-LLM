# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo TEP8 aggregate and paged generation targets on two GB300 trays."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

from ..core import (
    BreakableModel,
    ErgoDecoder,
    ErgoModel,
    LayerWeights,
    MixedGlobalModel,
    PagedTarget,
    PagedTPModel,
    PlainDecodeTarget,
    PlainPrefillTarget,
    StagedDecodeTarget,
    StagedPrefillTarget,
)
from ..kernels.paged_verify_launch import QUERY_ROWS
from ..ops.attention.ergo_sliding_attention import SlidingAttention, ergo_sliding_attention
from ..ops.moe.ergo_replica_slots import BALANCED_ROWS

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig

    from ..kernels.collective_residual_plan import CollectiveResidualPlan


class ModelingV2ErgoTep8(ErgoModel):
    """TEP8 with native attention on both trays."""

    step_targets = (PlainPrefillTarget, PlainDecodeTarget)


class ModelingV2ErgoBreakablePrefill(BreakableModel):
    """Run attention outside prefill graph replay with BF16 KV."""

    step_targets = (StagedPrefillTarget, StagedDecodeTarget)


class MixedPrefillTarget(StagedPrefillTarget):
    """Use the persistent expert join for large aggregate prefills."""

    _use_prefill_experts = True


class ModelingV2ErgoMixedGlobalKV(MixedGlobalModel):
    """Stage E4M3 global histories for aggregate DSpark."""

    step_targets = (MixedPrefillTarget, StagedDecodeTarget)


class PrefillTarget(PagedTarget):
    """Serve mixed inputs and run sizing steps on the generation worker."""

    _decode = False
    _use_prefill_experts = True


class DecodeTarget(PagedTarget):
    """Overlap the shared expert on short steps and combine its projection with routing on wider steps."""

    _decode = True
    _use_row_join = True
    _verify_rows = range(QUERY_ROWS, 10 * QUERY_ROWS + 1, QUERY_ROWS)
    _pdl_join_rows = range(5 * QUERY_ROWS, 8 * QUERY_ROWS, QUERY_ROWS)
    _balance_rows = BALANCED_ROWS

    def __init__(
        self,
        core: ErgoDecoder,
        layers: list[LayerWeights],
        tp_sum: Callable,
        *,
        bind_attention: Callable,
    ) -> None:
        super().__init__(core, layers, tp_sum, bind_attention=bind_attention)
        self._sliding: dict[int, SlidingAttention] = {}
        if self._collective is not None:
            self._prepare_projections(core, layers)

    def _prepare_projections(self, core: ErgoDecoder, layers: list[LayerWeights]) -> None:
        """Choose the same router accumulation order and expert assignment on all ranks."""
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

        config = core.model_config
        mapping = config.mapping
        comm = MnnvlMemory.get_comm(mapping)
        ready = False
        try:
            device = core.w["final_norm"].device
            self._shared_stream = torch.cuda.Stream(device=device)
            # Build the slot router under the same all-rank vote as the wide projections.
            if (
                self._collective is not None
                and self._collective.local_experts > core.dims.local_experts
            ):
                self._prepare_short_replicas(device)
            capacity = config.max_batch_size
            graph_pdl = self._enable_pdl and config.use_cuda_graph
            if (
                graph_pdl
                and (capacity is None or capacity >= 5)
                and core.window == 512
                and (core.dims.heads_q, core.dims.heads_kv, core.checkpoint.head_dim) == (8, 1, 128)
            ):
                plan = SlidingAttention(device, self._enable_pdl, heads_per_kv=8)
                self._sliding = dict.fromkeys(range(5, 11), plan)
            if graph_pdl and (capacity is None or capacity * QUERY_ROWS >= self._balance_rows[0]):
                from ..kernels.small_projection import SharedProjectionPlan

                self._shared_projection = SharedProjectionPlan.build(device, layers)
                d = core.dims
                if (
                    d.replica_offset is not None
                    and comm.Get_size() == mapping.moe_ep_size == 8
                    and comm.Get_rank() == mapping.moe_ep_rank == mapping.tp_rank
                    and d.expert_offset == 32 * mapping.moe_ep_rank
                    and d.replica_offset == 32 * ((mapping.moe_ep_rank - 1) % 8)
                    and d.local_slots == 64
                    and all(
                        layer.slots is not None and all(t.shape[0] == 64 for t in layer.slots)
                        for layer in layers
                        if layer.router is not None
                    )
                ):
                    from ..kernels.replica_router import BalancedSlotPlan
                    from ..kernels.routed_experts import DecodeExpertPlan

                    self._balance_plan = (
                        BalancedSlotPlan.build(device),
                        DecodeExpertPlan.build(
                            device,
                            d.local_slots,
                            enable_pdl=True,
                            balanced_rows=self._balance_rows[-1],
                        ),
                    )
            ready = True
        finally:
            # A rank that failed during import, allocation or compilation must notify its peers.
            votes = comm.allgather(
                (ready, self._shared_projection is not None, self._balance_plan is not None)
            )
        if not all(ok for ok, _, _ in votes):
            raise RuntimeError("Could not prepare TEP8 decode plans on all ranks")
        if not all(joint for _, joint, _ in votes):
            self._shared_projection = None
        if not all(balance for _, _, balance in votes):
            self._balance_plan = None

    def _step_attention(
        self, md: TrtllmAttentionMetadata, write_floors: tuple[int, ...] | None = None
    ) -> tuple[Callable, Callable]:
        global_attention, local = super()._step_attention(md, write_floors)
        return global_attention, ergo_sliding_attention.bind_verify(self._sliding, md, local)

    def _expert_join_sms(self, rows: int, captured: bool, dp_sizes: list[int] | None) -> int:
        # The static replica plan can reuse the normalized MXFP8 rows on both expert tiles.
        if (
            captured
            and self._enable_pdl
            and self._decode_expert_plan is not None
            and (rows > 64 or (self._balance_plan is not None and rows in self._balance_rows))
            and rows in self._verify_rows
        ):
            return self._decode_expert_plan.num_sms
        return 0

    def _overlap_shared(
        self,
        num_tokens: int,
        dp_sizes: list[int] | None,
        captured: bool,
        collective: CollectiveResidualPlan | None,
    ) -> bool:
        return captured and num_tokens in self._verify_rows


class ModelingV2ErgoMxfp4Sm103Paged(PagedTPModel):
    step_targets = (PrefillTarget, DecodeTarget)

    def _build_dspark(self, model_config: ModelConfig, spec_config: DSparkDecodingConfig) -> None:
        super()._build_dspark(model_config, spec_config)
        from tensorrt_llm._torch.distributed.mnnvl_memory import TpMnnvlMemory

        mapping = model_config.mapping
        if mapping.tp_size != 8 or mapping.enable_attention_dp:
            return
        worker, draft = self.spec_worker, self.draft_model
        full = spec_config.advanced_sampling_mode is AdvancedSamplingMode.FULL
        # The FC split introduces a collective. Every rank must commit the same layout.
        comm = TpMnnvlMemory.get_comm(mapping)
        ready = None
        try:
            ready = (
                worker is not None
                and draft is not None
                and full
                and spec_config.max_draft_len == QUERY_ROWS - 1
                and worker.prepare_tp8_draft(draft)
            )
        finally:
            votes = comm.allgather(ready)
        if None in votes:
            raise RuntimeError("A peer failed to prepare the TEP8 draft model")
        if all(votes):
            assert worker is not None and draft is not None
            worker.bind_tp_draft(draft)
        elif ready:
            assert worker is not None and draft is not None
            worker.enable_fused_ar_norm(draft, False)
        if self.spec_worker is not None and full:
            # The exchange covers sampled draft blocks. Single-token and fallback
            # steps still sample independently on each rank.
            self.spec_worker.enable_tp_sample_sync()

    def post_load_weights(self) -> None:
        super().post_load_weights()
        from tensorrt_llm._torch.distributed.mnnvl_memory import TpMnnvlMemory

        mapping = self.model.model_config.mapping
        if mapping.tp_size != 8 or mapping.world_size != 8 or mapping.enable_attention_dp:
            return
        spec = self.spec_config
        eligible = (
            self.spec_worker is not None
            and self.draft_model is not None
            and spec is not None
            and spec.use_rejection_sampling
            and spec.rejection_sample_method == "block"
            and spec.advanced_sampling_mode is AdvancedSamplingMode.FULL
            and not torch.are_deterministic_algorithms_enabled()
            and os.environ.get("FORCE_DETERMINISTIC") != "1"
            and self.spec_worker.can_bind_ancestral_sampler(self.draft_model)
        )
        if all(TpMnnvlMemory.get_comm(mapping).allgather(eligible)):
            assert self.spec_worker is not None and self.draft_model is not None
            self.spec_worker.enable_fused_ancestral_sampling(self.draft_model)
