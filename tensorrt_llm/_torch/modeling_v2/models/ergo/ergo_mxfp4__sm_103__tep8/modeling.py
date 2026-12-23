# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo TEP8 aggregate and paged generation targets on two GB300 trays."""

from __future__ import annotations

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
from ..ops.moe.ergo_replica_slots import BALANCED_ROWS

if TYPE_CHECKING:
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
    _verify_rows = range(QUERY_ROWS, 10 * QUERY_ROWS + 1, QUERY_ROWS)
    _pdl_join_rows = _verify_rows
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
        if self._collective is not None and self._replica_plan is None:
            from ..kernels.small_projection import SharedProjectionPlan

            device = core.w["final_norm"].device
            self._shared_stream = torch.cuda.Stream(device=device)
            self._shared_projection = SharedProjectionPlan.build(
                device, core.model_config.mapping, layers, self._enable_pdl
            )
            self._prepare_balance(core, layers)

    def _prepare_balance(self, core: ErgoDecoder, layers: list[LayerWeights]) -> None:
        """Use owner-only collectives for short batches, even when replicas are present."""
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

        d = core.dims
        mapping = core.model_config.mapping
        comm = MnnvlMemory.get_comm(mapping)
        enabled = d.replica_offset is not None and self._enable_pdl
        valid = (
            comm.Get_size() == mapping.moe_ep_size == 8
            and comm.Get_rank() == mapping.moe_ep_rank == mapping.tp_rank
            and d.expert_offset == 32 * mapping.moe_ep_rank
            and d.replica_offset == 32 * ((mapping.moe_ep_rank - 1) % 8)
            and d.local_slots == 64
            and all(
                layer.slots is not None and all(t.shape[0] == 64 for t in layer.slots)
                for layer in layers
                if layer.router is not None
            )
        )
        # A local fallback could duplicate or drop routes. Vote before capture.
        if not all(comm.allgather(enabled and valid)):
            return
        plans = None
        try:
            from ..kernels.replica_router import BalancedSlotPlan
            from ..kernels.routed_experts import DecodeExpertPlan

            device = core.w["final_norm"].device
            plans = (
                BalancedSlotPlan.build(device),
                DecodeExpertPlan.build(device, d.local_slots, enable_pdl=True),
            )
        finally:
            # A rank that failed to compile must still notify its peers.
            ready = all(comm.allgather(plans is not None))
        if not ready:
            raise RuntimeError("Could not prepare TEP8 replica routing on all ranks")
        self._balance_plan = plans

    def _expert_join_sms(self, rows: int, captured: bool, dp_sizes: list[int] | None) -> int:
        # Above the 64-row tile, pass the normalized MXFP8 rows directly to the experts.
        if (
            captured
            and self._enable_pdl
            and self._decode_expert_plan is not None
            and rows > 64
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
        mapping = model_config.mapping
        if (
            self.spec_worker is not None
            and mapping.tp_size == 8
            and not mapping.enable_attention_dp
            and spec_config.advanced_sampling_mode is AdvancedSamplingMode.FULL
        ):
            # The exchange covers sampled draft blocks. Single-token and fallback
            # steps still sample independently on each rank.
            self.spec_worker.enable_tp_sample_sync()
