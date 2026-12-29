# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo TEP16 aggregate DSpark and single-request generation worker on four GB300 trays."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

from ..core import (
    ErgoDecoder,
    ErgoModel,
    LayerWeights,
    MixedGlobalModel,
    PagedModel,
    StagedDecoder,
    StagedDecodeTarget,
    StagedPrefillTarget,
)
from ..kernels.paged_verify_launch import QUERY_ROWS
from ..ops.attention.ergo_qkv import QkvProjectionPlan, ergo_qkv
from ..ops.attention.ergo_sliding_attention import SlidingAttention
from ..ops.gemm.ergo_decode_projection import DecodeProjectionPlan
from ..ops.moe.ergo_router import ergo_verify_logits
from ..prefill_attention import LayerAttention

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig

    from ..kernels.collective_residual_plan import CollectiveResidualPlan
    from ..paged_attention import PagedGlobalAttention


class PrefillTarget(StagedPrefillTarget):
    """Run the single-request expert plan when the deployment fixes the batch at one."""

    _single_request_prefill = True

    def _prepare_prefill_experts(self, device: torch.device) -> None:
        core = self.core
        mapping = core.model_config.mapping
        d = core.dims
        self._tp16_prefill = (
            not core.attention_dp
            and device.type == "cuda"
            and mapping.tp_size == mapping.world_size == 16
            and mapping.gpus_per_node == 4
            and core.model_config.max_batch_size == 1
            and d.dtype == torch.bfloat16
            and (d.hidden, d.inter, d.top_k, d.local_experts, d.num_experts)
            == (8192, 4096, 8, 16, 256)
        )
        if self._tp16_prefill:
            from ..kernels.routed_experts import DecodeExpertPlan

            self._decode_expert_plan = DecodeExpertPlan.build(
                device, d.local_experts, prefill=True, enable_pdl=self._enable_pdl
            )


class DecodeTarget(StagedDecodeTarget):
    """Fuse the verification projections with normalized QKV and the paged KV append."""

    _online_replicas = True
    # A verification block's expert units are few and unequal, so CTAs claim them dynamically.
    _short_expert_rows = QUERY_ROWS

    def __init__(
        self,
        core: ErgoDecoder,
        layers: list[LayerWeights],
        tp_sum: Callable,
        *,
        pages: PagedGlobalAttention | None,
    ) -> None:
        super().__init__(core, layers, tp_sum, pages=pages)
        d = core.dims
        if (
            self._decode_expert_plan is not None
            and d.num_experts == 256
            and d.dtype == torch.bfloat16
        ):
            from ..kernels.router_projection import RouterProjectionPlan

            device = core.w["final_norm"].device
            self._router_logits = functools.partial(
                ergo_verify_logits, RouterProjectionPlan(device, self._enable_pdl)
            )
            self._shared_stream = torch.cuda.Stream(device=device)
        self._qkv_plan = None
        self._sliding = None
        device = core.w["final_norm"].device
        if (
            pages is not None
            and self._fuse_local_rope
            and device.type == "cuda"
            and core.model_config.mapping.tp_size == 16
            and core.model_config.max_batch_size == 1
            and core.window == 512
        ):
            cfg = core.checkpoint
            self._projections = DecodeProjectionPlan(device, self._enable_pdl)
            self._router_stream = torch.cuda.Stream(device=device)
            self._qkv_plan = QkvProjectionPlan(
                device, eps=cfg.rms_norm_eps, theta=core.theta, enable_pdl=self._enable_pdl
            )
            self._sliding = SlidingAttention(device, self._enable_pdl)

    def prepare_communication(self) -> None:
        super().prepare_communication()
        core = self.core
        d = core.dims
        if not d.online_replicas:
            return
        if self._router_plan is None or not self._router_plan.dynamic:
            raise ValueError("Online expert replicas require the TEP16 replica router")
        from ..ops.moe.online_replicas import OnlineReplicas

        # All ranks allocate the replicas' staging buffer together, after the collective joins.
        self._replicas = OnlineReplicas(
            self._layers,
            core.model_config.mapping,
            d.local_slots - d.local_experts,
            core.w["final_norm"].device,
        )

    def _overlap_shared(
        self,
        num_tokens: int,
        dp_sizes: list[int] | None,
        captured: bool,
        collective: CollectiveResidualPlan | None,
    ) -> bool:
        return collective is not None and num_tokens == QUERY_ROWS

    def _projected_attention(
        self, md: TrtllmAttentionMetadata, x: torch.Tensor, positions: torch.Tensor
    ) -> LayerAttention | None:
        """Bind one verification block to the live page views used by this capture."""
        plan, pages, sliding = self._qkv_plan, self._pages, self._sliding
        if (
            plan is None
            or pages is None
            or sliding is None
            or not md.is_cuda_graph
            or md.num_contexts
            or md.num_seqs != 1
            or md.num_tokens != QUERY_ROWS
            or positions.dtype != torch.int32
            or positions.device != x.device
            or positions.shape != (QUERY_ROWS,)
            or not positions.is_contiguous()
            or not all(plan.supports(x, layer.qkv) for layer in self._layers)
        ):
            return None
        self._check_step_contract(md)
        step = pages.prepare(md)
        attend_local = sliding.bind(step.manager, step.tables, step.lengths)

        def attend(rows: torch.Tensor, out: torch.Tensor, i: int) -> torch.Tensor:
            layer = self._layers[i]
            operands = (rows, layer.qkv, self._qk_weight[i], plan)
            if layer.is_local:
                qkv = ergo_qkv(*operands, positions=positions)
                return attend_local(q=qkv, output=out, local_layer_idx=i)
            pool, index = step.pools[i]
            qkv = ergo_qkv(
                *operands,
                pool=pool,
                table=step.tables[index, :1],
                lengths=step.lengths,
                width=QUERY_ROWS,
            )
            # The projection already appended both global K and V to these pages.
            pages.attend(step, qkv, out, i, QUERY_ROWS, skip_append=True)
            return out

        return attend


class _SingleRequestDraft(ErgoModel):
    """Bind the single-request TP16 drafter, verifier and logits gather."""

    _tp16_draft = False
    # A generation worker has no other path for the drafter's paged context and block writes.
    _requires_ergo_draft = False

    def _build_dspark(self, model_config: ModelConfig, spec_config: DSparkDecodingConfig) -> None:
        super()._build_dspark(model_config, spec_config)
        mapping = model_config.mapping
        if (
            self.spec_worker is not None
            and model_config.max_batch_size == 1
            and mapping.tp_size == 16
            and not mapping.enable_attention_dp
            and spec_config.max_draft_len == QUERY_ROWS - 1
        ):
            self._tp16_draft = True
            self.runtime_hooks = replace(
                self.runtime_hooks, skip_verify_row_gather=True, limit_per_layer_block_offsets=True
            )
            # Routing checks the drafter's config.json; only load sees the backend AUTO resolves to.
            if (
                not self.spec_worker.enable_ergo_draft(self.draft_model)
                and self._requires_ergo_draft
            ):
                raise ValueError(
                    "The TP16 generation worker requires the Ergo DSpark drafter: five BF16 "
                    "Qwen3 layers of width 8192 with TRTLLM attention"
                )
            if spec_config.enable_penalty:
                self.spec_worker.enable_fused_logit_edits()
            if (
                spec_config.use_rejection_sampling
                and spec_config.rejection_sample_method == "block"
            ):
                self.spec_worker.enable_fused_block_verify()
                if (
                    spec_config.enable_penalty
                    and spec_config.advanced_sampling_mode is AdvancedSamplingMode.FULL
                ):
                    self.spec_worker.enable_linear_rejection_sampling()

    def post_load_weights(self) -> None:
        super().post_load_weights()
        replicas = self.model.online_replicas
        if replicas is not None:
            # The executor loop moves the online replicas between steps.
            self.runtime_hooks = replace(self.runtime_hooks, executor_events=replicas)
        if self.spec_worker is None or self.spec_config is None or not self._tp16_draft:
            return
        from tensorrt_llm._torch.distributed.mnnvl_memory import TpMnnvlMemory

        from ..speculative.ll_logits_ag import bind_tp16_logits_gather

        spec = self.spec_config
        if spec.enable_penalty:
            bind_tp16_logits_gather(self)
        comm = TpMnnvlMemory.get_comm(self.model.model_config.mapping)
        if all(comm.allgather(self._can_bind_ancestral_sampler())):
            self.spec_worker.enable_fused_ancestral_sampling(self.draft_model)


class ModelingV2ErgoMixedGlobalKV(_SingleRequestDraft, MixedGlobalModel):
    """Four-tray DSpark with a sharded vocabulary projection and a replicated KV head."""

    step_targets = (PrefillTarget, DecodeTarget)


class ModelingV2ErgoMxfp4Sm103Paged(_SingleRequestDraft, PagedModel):
    """Single-request TP16 generation worker over transferred E4M3 global and BF16 window KV."""

    step_targets = (PrefillTarget, DecodeTarget)
    _requires_ergo_draft = True

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> StagedDecoder:
        return StagedDecoder(
            model_config, step_targets=cls.step_targets, mixed_global=True, generation_only=True
        )
