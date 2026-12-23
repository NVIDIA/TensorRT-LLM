# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo DEP16 generation and verification on four GB300 trays."""

from __future__ import annotations

import functools
import os
import platform
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.model_config import ModelConfig

from ..core import (
    ErgoDecoder,
    ErgoModel,
    LayerWeights,
    PagedModel,
    PlainDecodeTarget,
    PlainPrefillTarget,
    StagedDecoder,
    StagedDecodeTarget,
)
from ..core import StagedPrefillTarget as PrefillTarget
from ..kernels.paged_verify_launch import QUERY_ROWS
from ..ops.moe.ergo_mxfp4_experts import ergo_mxfp4_experts

if TYPE_CHECKING:
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided

    from ..kernels.collective_residual_plan import CollectiveResidualPlan
    from ..paged_attention import PagedGlobalAttention


def _verify_exchange(
    core: ErgoDecoder, enabled: bool, max_rows: int, plan_error: Exception | None
) -> NVLinkOneSided | None:
    """Select the same transport on each rank before the first capture."""
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import nvlink_domain_error
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import (
        SYNC_PROTOCOL_ENV,
        NVLinkOneSided,
    )

    config = core.model_config
    mapping = config.mapping
    comm = MnnvlMemory.get_comm(mapping)
    supported = (
        enabled
        and config.use_cuda_graph
        and platform.machine().lower() == "aarch64"
        and comm.Get_size() == mapping.moe_ep_size == 16
        and comm.Get_rank() == mapping.moe_ep_rank == mapping.tp_rank == mapping.rank
        and config.moe_tactic is None
        and not config.use_low_precision_moe_combine
        and os.environ.get("TLLM_FAULT_TOLERANCE_MODE") != "1"
        and not any(
            config.extra_attrs.get(k) is not None
            for k in ("wide_ep_ft_ep_group_health", "ep_group_health")
        )
        and os.environ.get("TRTLLM_FORCE_COMM_METHOD", "NVLINK_ONE_SIDED").upper()
        == "NVLINK_ONE_SIDED"
        and os.environ.get(SYNC_PROTOCOL_ENV, "auto").lower() in ("auto", "sentinel")
        and not os.environ.get("TRTLLM_NVLINK_ONE_SIDED_A2A_WORKSPACE_MB")
        and torch.ops.trtllm.moe_a2a_sentinel_available()
    )
    votes = comm.allgather((plan_error is None, supported))
    if not all(ok for ok, _ in votes):
        raise RuntimeError("Could not prepare DEP16 expert plans on all ranks") from plan_error
    if not all(ready for _, ready in votes):
        return None
    reason, _ = nvlink_domain_error(comm)
    if reason is not None:
        return None
    d = core.dims
    exchange = NVLinkOneSided(
        mapping,
        num_slots=d.num_experts,
        top_k=d.top_k,
        max_num_tokens_per_rank=max_rows,
        hidden_size=d.hidden,
        dtype=d.dtype,
        sentinel_payload_format="MXFP8",
    )
    if not all(comm.allgather(exchange.sentinel_max_tokens >= max_rows)):
        exchange.destroy()
        return None
    return exchange


class DecodeTarget(StagedDecodeTarget):
    """Overlap the shared expert with a uniform captured generation batch."""

    overlap = True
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
        core.comm = _verify_exchange(core, plan is not None, self._verify_rows[-1], error)
        if plan is not None:
            self._dp_verify_experts = functools.partial(
                ergo_mxfp4_experts, decode_plan=plan, dep16_verify=True, exchange=core.comm
            )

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

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> StagedDecoder:
        return StagedDecoder(
            model_config, step_targets=cls.step_targets, mixed_global=True, generation_only=True
        )
