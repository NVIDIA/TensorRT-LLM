# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo TEP8 aggregate and paged generation targets on two GB300 trays."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from functools import partial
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
from ..ops.gemm.ergo_decode_projection import ergo_decode_projection
from ..ops.moe.ergo_replica_slots import BALANCED_ROWS

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig

    from ..kernels.collective_residual_plan import CollectiveResidualPlan


# Verification steps of up to 16 requests (144 rows) take the tuned decode plans.
_MAX_VERIFY = 16
# The fused sliding kernel holds one SM per CTA, so its clusters fit one wave up to ten requests.
_MAX_FUSED_SLIDING = 10
# At five to ten requests, the joint projection's CTAs that fit beside the whole-row attention join
# stage their weights under the join. They do not wait for room for the whole grid.
_LOOSE_JOINT_ROWS = range(5 * QUERY_ROWS, 10 * QUERY_ROWS + 1, QUERY_ROWS)


def _verify_requests(capacity: int | None) -> int:
    """Requests of the largest verification step the decode plans cover: ten, or the worker's
    capacity up to `_MAX_VERIFY`."""
    return max(10, min(_MAX_VERIFY, capacity or 10))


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
    """Route from the joint shared and router projection. Steps that use the replica router
    overlap the shared expert on a side stream instead."""

    _decode = True
    _use_row_join = True
    _online_replicas = True
    _fold_short_joins = True
    _pdl_short_joins = True
    _early_shared_joins = True
    _fold_preload = True
    _oneshot_routed = True
    # The cooperative joint and QKV projections of two to four requests need the full carveout.
    # An SM takes their CTAs beside a short join's CTAs only if the join uses the same carveout.
    _join_carveout = 100
    # The whole-row joins' spare CTAs bring the next QKV, joint and shared-down weights into L2.
    _row_prefetch = True
    _pdl_qk_norm = True
    # The global verify's KV append launch also normalizes q and k: one launch less per layer.
    _fold_global_qk_norm = True
    _pdl_join_rows = range(5 * QUERY_ROWS, 8 * QUERY_ROWS, QUERY_ROWS)
    # Up to three requests the expert units are few and unequal, so CTAs claim them dynamically.
    _short_expert_rows = 3 * QUERY_ROWS

    def __init__(
        self,
        core: ErgoDecoder,
        layers: list[LayerWeights],
        tp_sum: Callable,
        *,
        bind_attention: Callable,
    ) -> None:
        last = QUERY_ROWS * _verify_requests(core.model_config.max_batch_size)
        # The uniform verification paths serve every verification step, and balanced slots and
        # online replicas those from five requests up.
        self._verify_rows = range(QUERY_ROWS, last + 1, QUERY_ROWS)
        self._balance_rows = range(BALANCED_ROWS.start, last + 1, QUERY_ROWS)
        super().__init__(core, layers, tp_sum, bind_attention=bind_attention)
        if self._build_collective is not None:
            # Whole-row joins up to the largest verification step.
            self._build_collective = partial(self._build_collective, row_tokens=last)
        self._sliding: dict[int, SlidingAttention] = {}

    def prepare_communication(self) -> None:
        super().prepare_communication()
        if self._collective is not None:
            self._prepare_projections(self.core, self._layers)
            # Joins read shared rows before the PDL wait only where the main stream made them.
            joint = () if self._shared_projection is None else self._shared_projection.route_rows
            self._collective = self._collective.with_early_rows(
                n
                for n in range(1, self._collective.max_tokens + 1)
                if n in joint or not self._overlap_shared(n, None, True, self._collective)
            )
        elif self.core.dims.online_replicas:
            raise ValueError("Online expert replicas require the TEP8 collective joins")

    def _prepare_projections(self, core: ErgoDecoder, layers: list[LayerWeights]) -> None:
        """Choose the same router accumulation order and expert assignment on all ranks."""
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

        config = core.model_config
        mapping = config.mapping
        comm = MnnvlMemory.get_comm(mapping)
        d = core.dims
        device = core.w["final_norm"].device
        ready = False
        try:
            self._shared_stream = torch.cuda.Stream(device=device)
            # Build the slot router under the same all-rank vote as the wide projections.
            if self._collective is not None and self._collective.local_experts > d.local_experts:
                self._prepare_short_replicas(device)
            if d.online_replicas and self._replica_plan is None:
                raise ValueError("Online expert replicas require the TEP8 replica router")
            capacity = config.max_batch_size
            verify = _verify_requests(capacity)
            graph_pdl = self._enable_pdl and config.use_cuda_graph
            if (
                graph_pdl
                and core.window == 512
                and (d.heads_q, d.heads_kv, core.checkpoint.head_dim) == (8, 1, 128)
            ):
                plan = SlidingAttention(device, self._enable_pdl, heads_per_kv=8)
                self._sliding = dict.fromkeys(range(1, verify + 1), plan)
                if self._fuse_local_rope:
                    # The kernel applies the local q/k norm and RoPE to the raw rows itself.
                    fused = SlidingAttention(device, self._enable_pdl, heads_per_kv=8, fused=True)
                    self._sliding.update(dict.fromkeys(range(1, _MAX_FUSED_SLIDING + 1), fused))
                # A verification step passes the raw rows exactly when it binds a fused plan.
                self._fused_sliding_rows = frozenset(
                    QUERY_ROWS * n for n, p in self._sliding.items() if p.fused
                )
            # Compile verification steps up to the worker's batch capacity.
            last = QUERY_ROWS * (verify if capacity is None else min(verify, capacity))
            if self._replica_plan is not None and not d.online_replicas:
                # Static replicas keep the replica router below five requests.
                first = self._balance_rows[0]
            else:
                # Steps below five requests also route jointly. Online replicas then hand
                # replicated experts over.
                first = QUERY_ROWS
            if d.online_replicas:
                from ..kernels.replica_router import BalancedSlotPlan

                self._short_balance = BalancedSlotPlan.build(device, dynamic=True)
            route_rows = range(first, last + 1, QUERY_ROWS)
            # Steps of two to four requests also project QKV, and steps from two requests up the
            # attention output.
            qkv_rows = range(2 * QUERY_ROWS, min(4 * QUERY_ROWS, last) + 1, QUERY_ROWS)
            output_rows = range(2 * QUERY_ROWS, last + 1, QUERY_ROWS)
            if graph_pdl and (route_rows or output_rows):
                from ..kernels.small_projection import SharedProjectionPlan

                # At two to four requests the joint and QKV grids fit beside the short joins' CTAs.
                self._shared_projection = SharedProjectionPlan.build(
                    device,
                    layers,
                    route_rows,
                    qkv_rows,
                    output_rows,
                    fit_rows=qkv_rows,
                    loose_rows=_LOOSE_JOINT_ROWS,
                )
            if graph_pdl and (capacity is None or capacity * QUERY_ROWS >= self._balance_rows[0]):
                if (
                    d.replica_offset is not None
                    and comm.Get_size() == mapping.moe_ep_size == 8
                    and comm.Get_rank() == mapping.moe_ep_rank == mapping.tp_rank
                    and d.expert_offset == 32 * mapping.moe_ep_rank
                    and d.replica_offset == 32 * ((mapping.moe_ep_rank - 1) % 8)
                    and 32 < d.local_slots <= 64
                    and all(
                        layer.slots is not None
                        and all(t.shape[0] == d.local_slots for t in layer.slots)
                        for layer in layers
                        if layer.router is not None
                    )
                ):
                    from ..kernels.replica_router import BalancedSlotPlan
                    from ..kernels.routed_experts import DecodeExpertPlan

                    self._balance_plan = (
                        BalancedSlotPlan.build(device, dynamic=d.online_replicas),
                        DecodeExpertPlan.build(
                            device,
                            d.local_slots,
                            enable_pdl=True,
                            balanced_rows=self._balance_rows[-1],
                            preload_ids=self._preload_expert_ids,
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
        if d.online_replicas:
            from ..ops.moe.online_replicas import OnlineReplicas

            # All ranks allocate the replicas' staging buffer together, after the vote.
            self._replicas = OnlineReplicas(
                layers, mapping, d.local_slots - d.local_experts, device
            )

    def _project(
        self, x: torch.Tensor, weight: torch.Tensor, name: str, captured: bool, pdl: bool
    ) -> torch.Tensor:
        return ergo_decode_projection(x, weight, name, self._shared_projection, captured, pdl)

    def _step_attention(self, md: TrtllmAttentionMetadata) -> tuple[Callable, Callable]:
        global_attention, local = super()._step_attention(md)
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
    # Between decode replays: the overlap loop's stream work on the forward's stream, the
    # executor's timing events on side streams, and page-table copies bounded to their live
    # columns. None of them changes what a forward computes.
    runtime_hooks = replace(
        PagedTPModel.runtime_hooks,
        loop_on_execution_stream=True,
        iteration_timing_one_event=True,
        perf_metrics_timing_side_stream=True,
        limit_per_layer_block_offsets=True,
    )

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
            worker.enable_tp8_draft_glue(draft)
            worker.enable_batched_draft_inputs(draft)
            # A generation-only step verifies its hidden states in place.
            self.runtime_hooks = replace(self.runtime_hooks, skip_verify_row_gather=True)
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

        replicas = self.model.online_replicas
        if replicas is not None:
            # The executor loop moves the online replicas between steps.
            self.runtime_hooks = replace(self.runtime_hooks, executor_events=replicas)
        mapping = self.model.model_config.mapping
        if mapping.tp_size != 8 or mapping.world_size != 8 or mapping.enable_attention_dp:
            return
        eligible = (
            not torch.are_deterministic_algorithms_enabled()
            and os.environ.get("FORCE_DETERMINISTIC") != "1"
            and self._can_bind_ancestral_sampler()
        )
        if not all(TpMnnvlMemory.get_comm(mapping).allgather(eligible)):
            return
        assert self.spec_worker is not None and self.draft_model is not None
        ancestral = self.spec_worker.enable_fused_ancestral_sampling(self.draft_model)
        config = self.model.model_config
        # Routing records whether the deployment lets temperature-only steps run on vocabulary shards.
        if self.spec_worker.enable_sharded_sampling(
            self.draft_model,
            config.max_batch_size or 0,
            ancestral
            and config.extra_attrs.get("ergo_sharded_sampling") is True
            and self.spec_config.enable_penalty,
        ):
            self.spec_worker.enable_sharded_side_work()
