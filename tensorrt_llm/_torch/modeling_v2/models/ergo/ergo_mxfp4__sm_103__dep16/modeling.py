# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo DEP16 generation and verification on four GB300 trays."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode
from tensorrt_llm.logger import logger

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
from ..ops.attention.ergo_sliding_attention import SlidingAttention, ergo_sliding_attention
from ..ops.moe.ergo_mxfp4_experts import DEP16_MAX_VERIFY_BATCH, ergo_mxfp4_experts
from ..ops.residual.ergo_gated_residual import VerifyResidualPlan

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

    from ..kernels.collective_residual_plan import CollectiveResidualPlan
    from ..paged_attention import PagedGlobalAttention


class DecodeTarget(StagedDecodeTarget):
    """Overlap the shared expert with a uniform captured generation batch."""

    overlap = True
    _verify_sms = 0
    _verify_batch_limit = 12
    _verify_rows = range(QUERY_ROWS, _verify_batch_limit * QUERY_ROWS + 1, QUERY_ROWS)
    _exchange_rows = _verify_rows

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
        # Size the exchange for the padded graph, including all source ranks.
        rows = self._verify_rows
        batch = core.model_config.max_batch_size
        group = core._shared_group
        if (
            group is not None
            and len(group) == 2
            and batch is not None
            and self._verify_batch_limit < batch <= DEP16_MAX_VERIFY_BATCH
        ):
            rows = range(QUERY_ROWS, batch * QUERY_ROWS + 1, QUERY_ROWS)
        core.comm = prepare_expert_exchange(core, plan is not None, rows[-1], plan_error=error)
        if core.comm is not None:
            self._exchange_rows = rows
        if plan is not None:
            self._verify_sms = plan.num_sms
            self._dp_verify_experts = functools.partial(
                ergo_mxfp4_experts, decode_plan=plan, dep16_verify=True, exchange=core.comm
            )
            device = core.w["final_norm"].device
            if (
                self._enable_pdl
                and core.comm is not None
                and group is not None
                and len(group) == 2
                and device.type == "cuda"
                and torch.cuda.get_device_capability(device) == (10, 3)
            ):
                try:
                    self._verify_residual = VerifyResidualPlan(device)
                except (
                    DSLBaseError,
                    ImportError,
                    OSError,
                    RuntimeError,
                    MemoryError,
                    ValueError,
                ) as exc:
                    logger.warning(f"Using the Triton verification join: {exc}")

        if (
            enabled
            and core.window == 512
            and (d.heads_q, d.heads_kv, core.checkpoint.head_dim) == (64, 8, 128)
        ):
            device = core.w["final_norm"].device
            plans = {
                s: SlidingAttention(device, self._enable_pdl, kv_heads=8, splits=s)
                for s in (2, 5, 6)
            }
            # Larger batches need fewer CTAs per head to share a wave on SM103.
            self._sliding = {
                batch: plans[6 if batch <= 5 else 5 if batch <= 7 else 2] for batch in range(2, 10)
            }

    def _step_attention(self, md: TrtllmAttentionMetadata) -> tuple[Callable, Callable]:
        global_attention, local = super()._step_attention(md)
        return global_attention, ergo_sliding_attention.bind_verify(self._sliding, md, local)

    def _expert_join_sms(self, rows: int, captured: bool, dp_sizes: list[int] | None) -> int:
        # Paired shared experts can hide the input quantization at six requests.
        minimum = 6 if self.core._shared_group is not None else 7
        if (
            rows >= minimum * QUERY_ROWS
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
        return captured and dp_sizes is None and num_tokens in self._exchange_rows


class ModelingV2ErgoDep16(ErgoModel):
    """Aggregate DEP16 keeps native attention for both types of step."""

    step_targets = (PlainPrefillTarget, PlainDecodeTarget)


def _shared_expert_group(config: ModelConfig) -> list[int] | None:
    """Use a fixed shared-expert partition for the lifetime of the generation worker."""
    mapping = config.mapping
    if (
        not mapping.enable_attention_dp
        or mapping.world_size != 16
        or mapping.tp_size != 16
        or mapping.gpus_per_node != 4
        or mpi_disabled()
    ):
        return None
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import nvlink_domain_error

    comm = MnnvlMemory.get_comm(mapping)
    enabled = (
        comm.Get_size() == 16
        and comm.Get_rank() == mapping.rank == mapping.tp_rank
        and get_env_enable_pdl()
        and config.use_cuda_graph
        and config.moe_load_balancer is None
        and config.pretrained_config is not None
        and config.pretrained_config.shared_intermediate_size == 8192
        and not os.environ.get("TRTLLM_FORCE_COMM_METHOD")
        and not torch.are_deterministic_algorithms_enabled()
        and os.environ.get("FORCE_DETERMINISTIC") != "1"
        and os.environ.get("TLLM_FAULT_TOLERANCE_MODE") != "1"
    )
    if not all(comm.allgather(enabled)) or nvlink_domain_error(comm)[0] is not None:
        return None
    first = mapping.rank // 2 * 2
    return list(range(first, first + 2))


class ModelingV2ErgoPagedAttentionDP(PagedModel):
    """Reserve global KV staging at load for the longest context the worker admits."""

    step_targets = (PrefillTarget, DecodeTarget)
    runtime_hooks = replace(PagedModel.runtime_hooks, kv_fabric_write=True)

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
            from ..speculative.ergo_ctxkv import decode_table
            from ..speculative.ergo_draft_projections import prepare_draft_mlp
            from ..speculative.ll_logits_ag import bind_dep16_logits

            self.draft_model._dflash_decode_table = decode_table
            self.spec_worker.block_mlp = prepare_draft_mlp(self.draft_model, mapping)
            bind_dep16_logits(self)
        if all(eligible for _, eligible in votes):
            self.spec_worker.enable_fused_ancestral_sampling(self.draft_model)

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> StagedDecoder:
        return StagedDecoder(
            model_config,
            step_targets=cls.step_targets,
            mixed_global=True,
            generation_only=True,
            shared_group=_shared_expert_group(model_config),
        )
