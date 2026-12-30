# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention-DP generation worker of the DEP16 and DEP32 ModelCores: its decode target, decoder and
admission."""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.logger import logger

from .cache_manager import ErgoKVCacheManager
from .core import (
    ErgoDecoder,
    ExpertStep,
    LayerWeights,
    PagedModel,
    StagedDecoder,
    StagedDecodeTarget,
    prepare_expert_exchange,
)
from .kernels.paged_verify_launch import QUERY_ROWS
from .ops.attention.ergo_fmha_sliding import FmhaSlidingAttention
from .ops.attention.ergo_sliding_attention import SlidingAttention, ergo_sliding_attention
from .ops.comm.ergo_pair_exchange import ergo_pair_exchange
from .ops.gemm.ergo_band_projection import BandProjection, ergo_band_projection
from .ops.moe.context_experts import DecodeExperts
from .ops.moe.decode_placement import DecodePlacement
from .ops.moe.ergo_mxfp4_experts import DEP16_MAX_VERIFY_BATCH, ergo_mxfp4_experts
from .ops.moe.ergo_paired_decode_experts import ergo_paired_decode_experts
from .ops.moe.ergo_router import DOT_ROWS, ergo_router
from .ops.residual.ergo_gated_residual import VerifyResidualPlan, ergo_feed_forward_join

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata

    from .kernels.collective_residual_plan import CollectiveResidualPlan
    from .kernels.routed_experts import DecodeExpertPlan
    from .paged_attention import PagedGlobalAttention

# Local layers of ten or more requests per rank attend on the trtllm-gen FMHA; the split kernel wins below.
_FMHA_SLIDING_MIN_REQUESTS = 10
# From nine requests per rank, band kernels project QKV and the attention output faster than cuBLAS.
_BAND_PROJECTION_MIN_REQUESTS = 9


class GenerationDecodeTarget(StagedDecodeTarget):
    """Run the shared expert with the expert launch of a uniform captured generation batch."""

    # The attention-DP ranks of the worker and the plan of their fused expert workspace.
    ranks = 16
    expert_plan: type[DecodeExperts] = DecodeExperts
    # The plan of the launch with replica slots, which the online placement fills; None without one.
    replica_plan: type[DecodeExperts] | None = None
    overlap = True
    _verify_sms = 0
    _verify_expert_plan: DecodeExpertPlan | None = None
    _verify_batch_limit = 12
    _verify_rows = range(QUERY_ROWS, _verify_batch_limit * QUERY_ROWS + 1, QUERY_ROWS)

    def __init__(
        self,
        core: ErgoDecoder,
        layers: list[LayerWeights],
        tp_sum: Callable,
        *,
        pages: PagedGlobalAttention | None = None,
    ) -> None:
        super().__init__(core, layers, tp_sum, pages=pages)
        self._sliding: dict[int, SlidingAttention | FmhaSlidingAttention] = {}
        self._band: dict[tuple[int, str], BandProjection] = {}
        # Uniform verify steps append their global K/V in the launch of the q/k norm.
        self._fold_verify_qk_norm = pages is not None
        d = core.dims
        if self._shared_stream is None or not core.attention_dp:
            return
        enabled = (
            self._enable_pdl
            and d.dtype == torch.bfloat16
            and (d.hidden, d.inter, d.top_k, d.local_experts, d.num_experts)
            == (8192, 4096, 8, 256 // self.ranks, 256)
        )
        if enabled:
            from .kernels.routed_experts import DecodeExpertPlan

            self._verify_expert_plan = DecodeExpertPlan.build(
                core.w["final_norm"].device, d.local_experts, enable_pdl=self._enable_pdl
            )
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
            fmha = FmhaSlidingAttention(device, self._enable_pdl)
            batches = range(_FMHA_SLIDING_MIN_REQUESTS, DEP16_MAX_VERIFY_BATCH + 1)
            self._sliding.update(dict.fromkeys(batches, fmha))
            # The append launch of the native FMHA path normalizes and rotates the raw local rows.
            self._fused_sliding_rows = frozenset(QUERY_ROWS * n for n in batches)

            from .kernels.band_projection import MAX_ROWS

            head_dim = core.checkpoint.head_dim
            shapes = (
                ("qkv", d.hidden, (d.heads_q + 2 * d.heads_kv) * head_dim),
                ("o", d.heads_q * head_dim, d.hidden),
            )
            first = _BAND_PROJECTION_MIN_REQUESTS * QUERY_ROWS
            self._band = {
                (rows, name): BandProjection(device, rows, k, n, self._enable_pdl)
                for rows in range(first, MAX_ROWS + 1, QUERY_ROWS)
                for name, k, n in shapes
            }

    def _project(
        self, x: torch.Tensor, weight: torch.Tensor, name: str, captured: bool, pdl: bool
    ) -> torch.Tensor:
        return ergo_band_projection(x, weight, name, self._band, captured, pdl)

    def prepare_communication(self) -> None:
        core = self.core
        core._decode_experts = None
        if self._shared_stream is None or not core.attention_dp:
            return
        plan = self._verify_expert_plan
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
        core.comm = prepare_expert_exchange(core, plan is not None, rows[-1])
        if core.comm is None and (plan is not None or self.replica_plan is not None):
            needs = (
                "one NVLink domain of aarch64 hosts, its sentinel kernel, TRTLLM_FORCE_COMM_METHOD "
                "unset or NVLINK_ONE_SIDED, TRTLLM_NVLINK_ONE_SIDED_A2A_SENTINEL_MAX_TOKENS unset or "
                f"at least {rows[-1]}, and the same settings on every rank"
            )
            if self.replica_plan is not None:
                raise RuntimeError(
                    f"Ergo DEP{self.ranks} generation requires the NVLink one-sided expert "
                    f"exchange: {needs}"
                )
            if core.model_config.mapping.rank == 0:
                logger.warning(
                    f"Ergo DEP{self.ranks} generation uses the standard expert exchange; the NVLink "
                    f"one-sided exchange needs {needs}"
                )
        if core.comm is not None:
            self._verify_rows = rows
            # All ranks capture the same batches. Only eligible graphs need the extra workspace.
            if any(
                batch_size * QUERY_ROWS in self.expert_plan.verify_rows
                for batch_size in core.model_config.cuda_graph_batch_sizes
            ):
                core._decode_experts = self._prepare_decode_experts()
        if plan is not None:
            self._verify_sms = plan.num_sms
            self._dp_verify_experts = functools.partial(
                ergo_mxfp4_experts, decode_plan=plan, dep16_verify=True, exchange=core.comm
            )
            from cutlass.base_dsl.common import DSLBaseError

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

    @staticmethod
    def _native_ops() -> Any:
        """The ModelCore's native decode expert ops, or None without its library."""
        raise NotImplementedError

    def _prepare_decode_experts(self) -> DecodeExperts | None:
        """The launch with replica slots for a target that has them, else the plain launch.
        Collective: every rank takes the same plan or none; a target with replica slots raises."""
        core = self.core
        mapping = core.model_config.mapping
        replica = self.replica_plan
        if replica is None:
            return self.expert_plan.prepare(
                mapping, functools.partial(self._decode_expert_layout, self.expert_plan)
            )
        plan = (
            replica.prepare(mapping, functools.partial(self._decode_expert_layout, replica))
            if core.dims.decode_replicas == replica.replicas
            else None
        )
        if plan is None:
            raise RuntimeError(
                f"Ergo DEP{self.ranks} decode experts: not every rank can run the launch with "
                "replica slots, which needs the native CUDA allocator, the paired shared expert "
                "and the replica weight layout on every rank"
            )
        if mapping.rank == 0:
            logger.info(
                f"Ergo DEP{self.ranks} decode experts: {replica.replicas} replica slot(s) per "
                "rank, which the online placement fills with copies of hot experts"
            )
        return plan

    def _paired_launch(self, replicas: bool) -> tuple[Callable[[], list[int]], Callable] | None:
        """The layout probe and the launch of the paired expert kernel, with or without replica
        slots, or None without the native library."""
        native_ops = self._native_ops()
        if native_ops is None:
            return None
        if replicas:
            return (
                native_ops.paired_replica_decode_expert_layout,
                native_ops.paired_replica_decode_experts,
            )
        return native_ops.paired_decode_expert_layout, native_ops.paired_decode_experts

    def _decode_expert_layout(self, plan: type[DecodeExperts]) -> tuple[list[int], Callable] | None:
        """Check the optional kernel and the paired exchange before allocating either. The kernel
        also runs this rank's half of the paired shared expert and returns the partner's rows."""
        core = self.core
        d = core.dims
        device = core.w["final_norm"].device
        first = core.rank // 2 * 2
        launch = self._paired_launch(plan.replicas > 0)
        if (
            launch is None
            # Validated on the native allocator only: a side stream reads the step's rows.
            or torch.cuda.memory.get_allocator_backend() != "native"
            or core._shared_group != [first, first + 1]
            or d.expert_offset != core.rank * (256 // self.ranks)
            or d.replica_offset is not None
        ):
            return None
        # The kernel takes each routed layer's [out, in] BF16 halves as wide as a routed expert.
        shapes = ((d.inter, d.hidden), (d.hidden, d.inter))
        if not all(
            L.shared_up is not None
            and L.shared_down is not None
            and all(
                half.dtype == torch.bfloat16 and half.is_contiguous() and half.shape == shape
                for half, shape in zip((L.shared_up.t(), L.shared_down.t()), shapes, strict=True)
            )
            for L in self._layers
            if L.router is not None
        ):
            return None
        probe, run = launch
        layout = probe()
        if not plan.eligible(
            core.model_config.mapping, device, self._layers, core.checkpoint.rms_norm_eps, layout
        ):
            return None
        return layout, run

    def _bind_expert_step(
        self,
        rows: int,
        spec_metadata: DFlashSpecMetadata | None,
        padding: tuple[torch.Tensor, int] | None,
    ) -> ExpertStep | None:
        plan = self.core._decode_experts
        if plan is None or rows not in plan.verify_rows or spec_metadata is None:
            return None
        # Compare the counts every rank received, including generation padding.
        # Equal token counts alone could also describe a mixed batch on another rank.
        batch = [rows // QUERY_ROWS] * plan.ep_size
        if (
            spec_metadata.all_rank_num_seqs != batch
            or spec_metadata.all_rank_num_gens != batch
            or spec_metadata.all_rank_draft_lens != [QUERY_ROWS - 1] * plan.ep_size
            or spec_metadata.is_ragged_verify
            or spec_metadata.is_spec_dec_tree
            or spec_metadata.is_spec_dec_dynamic_tree
        ):
            return None
        inputs = plan.inputs(rows)
        return ExpertStep(
            inputs, functools.partial(self._paired_feed_forward, plan, inputs, padding)
        )

    def _paired_feed_forward(
        self,
        plan: DecodeExperts,
        inputs: tuple[torch.Tensor, torch.Tensor],
        padding: tuple[torch.Tensor, int] | None,
        layer: LayerWeights,
        x: torch.Tensor,
        h: torch.Tensor,
        next_norm: torch.Tensor,
        layer_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather the pair's rows beside the router. One expert launch runs this rank's half of the
        paired shared expert over them, sends the partner its rows and skips padding routes."""
        core, side = self.core, self._shared_stream
        assert side is not None and layer.owner is not None
        assert layer.shared_up is not None and layer.shared_down is not None
        assert (
            layer.router is not None
            and layer.router_bias is not None
            and layer.shared_norm is not None
        )
        main = torch.cuda.current_stream(x.device)
        index, rows = plan.ep_rank % 2, x.size(0)
        pair = plan.pair
        mine = slice(index * rows, (index + 1) * rows)
        # Protect the rows during eager warmup. The captured graph owns its buffers.
        if not (torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
            x.record_stream(side)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            # Both ranks' rows land in each rank's workspace in rank order.
            gathered = pair.rows[: 2 * rows]
            ergo_pair_exchange(
                x,
                x,
                gathered[mine],
                pair.peer_rows[mine],
                pair.counters,
                pair.peer_counters,
                plan.timeout.timeout_ns,
            )

        cfg, d = core.checkpoint, core.dims
        logits = self._router_logits(x, layer.router, DOT_ROWS)
        placement = core._decode_placement
        ids, weights = ergo_router(
            logits,
            layer.router_bias,
            d.top_k,
            cfg.moe_routed_scaling_factor,
            routes=(plan.ids[:rows], plan.weights[:rows]),
            padding=padding,
            placement=None if placement is None else placement.launch_rows(layer_index),
            holder=plan.ep_rank,
        )
        # The pair exchange waits for the partner, so it must not run beside the cooperative grid.
        main.wait_stream(side)
        expert = plan.experts(layer)
        routed, shared = ergo_paired_decode_experts(
            inputs,
            ids,
            weights,
            expert.fc1_w,
            expert.fc1_s,
            expert.fc2_w,
            expert.fc2_s,
            expert.norm,
            cfg.rms_norm_eps,
            gathered,
            layer.shared_up.t(),
            layer.shared_down.t(),
            exchange=plan,
        )
        return ergo_feed_forward_join(
            routed,
            shared,
            layer.shared_norm,
            h,
            layer.post_ffn_norm,
            layer.ffn_branch,
            layer.ffn_residual,
            next_norm,
            cfg.rms_norm_eps,
        )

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
        return captured and dp_sizes is None and num_tokens in self._verify_rows


def _shared_expert_group(config: ModelConfig, ranks: int) -> list[int] | None:
    """Use a fixed shared-expert partition for the lifetime of the `ranks`-rank generation worker."""
    mapping = config.mapping
    if (
        not mapping.enable_attention_dp
        or mapping.world_size != ranks
        or mapping.tp_size != ranks
        or mapping.gpus_per_node != 4
        or mpi_disabled()
    ):
        return None
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import nvlink_domain_error

    comm = MnnvlMemory.get_comm(mapping)
    enabled = (
        comm.Get_size() == ranks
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


# One padded decode row costs the step as much as this many global KV tokens on the heaviest rank.
_ROW_TOKENS = 131_072  # 128K


def _place_by_step_cost(
    candidate_tokens: list[int],
    rank_tokens: list[int],
    rank_num_requests: list[int],
    max_requests_per_rank: int,
    max_new_requests: int,
) -> list[tuple[int, int]]:
    """Admit the queue head up to the free slots, placing each request (largest first) where
    ``_ROW_TOKENS * max(requests) + max(tokens)`` rises least; ties keep both terms level."""
    requests = list(rank_num_requests)
    tokens = list(rank_tokens)
    free_slots = sum(max(0, max_requests_per_rank - n) for n in requests)
    budget = min(max_new_requests, free_slots, len(candidate_tokens))
    plan: list[tuple[int, int]] = []
    for idx in sorted(range(max(0, budget)), key=lambda i: (-candidate_tokens[i], i)):
        size = candidate_tokens[idx]
        top_requests, top_tokens = max(requests), max(tokens)
        _, _, rank = min(
            (
                _ROW_TOKENS * max(0, requests[r] + 1 - top_requests)
                + max(0, tokens[r] + size - top_tokens),
                _ROW_TOKENS * _ROW_TOKENS * requests[r] + size * tokens[r],
                r,
            )
            for r in range(len(requests))
            if requests[r] < max_requests_per_rank
        )
        plan.append((idx, rank))
        requests[rank] += 1
        tokens[rank] += size
    return plan


@dataclass(frozen=True)
class _GenerationAdmission:
    """Place admissions by step cost and keep space for output growth in the full-attention pool."""

    capacity: int = 0
    max_seq_len: int = 0
    lead: int = 0
    block: int = 0

    def bind_completion_budget(
        self, cache: object, dist: Distributed
    ) -> _GenerationAdmission | None:
        """Use the smallest full-attention pool reported by any rank."""
        local = _GenerationAdmission(capacity=-1)
        try:
            local = self._local_limit(cache)
        finally:
            # Report local failures before propagating the original exception.
            limits = dist.tp_allgather_int64(
                [local.capacity, local.max_seq_len, local.lead, local.block], prefer_cpu=True
            ).tolist()
        failed = [i for i, row in enumerate(limits) if row[0] < 0]
        if failed:
            raise RuntimeError(f"Cannot determine generation KV capacity on ranks {failed}")
        if any(not row[0] or row[1:] != limits[0][1:] for row in limits):
            # The KV-estimation cache reports no capacity; the final cache manager logs instead.
            estimating = isinstance(cache, ErgoKVCacheManager) and cache.is_estimating_kv_cache
            if dist.tp_rank == 0 and not estimating:
                reason = (
                    "KV eviction is enabled. Set kv_cache_config.host_cache_size: 0 and "
                    "disable lower cache tiers"
                    if isinstance(cache, ErgoKVCacheManager) and cache.can_evict
                    else "the ranks need compatible fixed GPU pools with block reuse disabled "
                    "and enough space for a maximum-length request"
                )
                logger.warning_once(
                    f"Ergo DEP{dist.tp_size} is using prompt-only KV admission because {reason}.",
                    key="ergo.dp_generation.prompt_only_admission",
                )
            return None
        return replace(local, capacity=min(row[0] for row in limits))

    def _local_limit(self, cache: object) -> _GenerationAdmission:
        if not isinstance(cache, ErgoKVCacheManager) or cache.is_estimating_kv_cache:
            return self
        if (
            cache.enable_block_reuse
            or cache.can_evict
            or cache.enable_kv_pool_rebalance
            or cache.max_beam_width != 1
            or cache.num_locality_domains != 1
        ):
            return self
        # The full-attention layers must use one dedicated physical GPU pool.
        groups = {
            cache.layer_to_pool_mapping_dict.get(i)
            for i, page in enumerate(cache._e4m3_attention_pages)
            if page is not None
        }
        if len(groups) != 1:
            return self
        group = groups.pop()
        if group is None:
            return self
        ids = cache.impl.get_life_cycle_pool_group_indices()
        pool = ids[group]
        if ids.count(pool) != 1:
            return self
        # Available slots exclude permanent pages. Keep utilization low enough for KV resume.
        stats = cache.impl.get_storage_statistics()[pool]
        total = int(stats.total)
        resume_util = cache.kv_cache_manager_py_config.max_util_for_resume
        resume_slots = total - math.floor(resume_util * total)
        padding = (cache.max_batch_size + 1) * cache._adp_dummy_completion_blocks()
        block = cache.tokens_per_block
        capacity = (int(stats.available) - resume_slots - padding) * block
        # A receiving request carries placeholder drafts. Overlap can issue another step before rewind.
        lead = cache._generation_kv_capacity_headroom + cache.max_total_draft_tokens
        if not cache._disable_overlap_scheduler:
            lead += QUERY_ROWS
        if capacity < cache.max_seq_len + lead:
            return self
        return _GenerationAdmission(capacity, cache.max_seq_len, lead, block)

    def request_tokens(self, prompt: int, output: int) -> int:
        """Round each request independently. Requests cannot share partial tail pages."""
        end = min(self.max_seq_len, prompt + max(0, output))
        return ((end + self.lead + self.block - 1) // self.block) * self.block

    def window(self, max_new_requests: int, free_slots: int) -> int:
        from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import KV_BALANCE_WINDOW

        return max(KV_BALANCE_WINDOW, min(max_new_requests, free_slots))

    def plan(
        self,
        *,
        candidate_tokens: list[int],
        candidate_forced: list[bool],
        rank_tokens: list[int],
        rank_num_requests: list[int],
        max_requests_per_rank: int,
        max_new_requests: int,
        candidate_groups: list[int],
    ) -> list[tuple[int, int]]:
        """Keep the step-cost plan if it fits, else place by load; a blocked group holds later ones.
        The step-cost plan admits in queue order, so it needs no groups or forced flags."""
        selected = _place_by_step_cost(
            candidate_tokens,
            rank_tokens,
            rank_num_requests,
            max_requests_per_rank,
            max_new_requests,
        )
        loads = rank_tokens.copy()
        for idx, rank in selected:
            loads[rank] += candidate_tokens[idx]
        if not selected or max(loads) <= self.capacity:
            return selected

        # Reconsider the same queue window. A blocked group keeps priority over later groups.
        loads = rank_tokens.copy()
        counts = rank_num_requests.copy()
        # All ranks pad to the largest batch. Keep the engine's count cap when a rank has room.
        count_cap = max(max(counts), math.ceil((sum(counts) + len(selected)) / len(counts)))
        result: list[tuple[int, int]] = []
        blocked = None
        order = sorted(
            range(len(candidate_tokens)),
            key=lambda i: (candidate_groups[i], not candidate_forced[i]),
        )
        for idx in order:
            if len(result) == len(selected) or (
                blocked is not None and candidate_groups[idx] != blocked
            ):
                break
            tokens = candidate_tokens[idx]
            valid = [
                r
                for r, n in enumerate(counts)
                if n < max_requests_per_rank and loads[r] + tokens <= self.capacity
            ]
            if not valid:
                if candidate_forced[idx]:
                    break
                blocked = candidate_groups[idx]
                continue
            rank = min(
                valid, key=lambda r: (max(0, counts[r] + 1 - count_cap), loads[r], counts[r], r)
            )
            loads[rank] += tokens
            counts[rank] += 1
            result.append((idx, rank))
        return result


class GenerationDecoder(StagedDecoder):
    """Both step targets route to the slots of a placement that follows the expert load."""

    def prepare_targets(self) -> None:
        super().prepare_targets()
        plan = self._decode_experts
        # The overlap loop moves the experts; every rank has the workspace or none has.
        if (
            plan is not None
            and self._decode is not None
            and self.model_config.extra_attrs.get("ergo_overlap_scheduler") is True
        ):
            self._decode_placement = DecodePlacement(
                plan,
                {
                    i: plan.experts(L)
                    for i, L in enumerate(self._decode._layers)
                    if L.owner is not None
                },
            )
        if plan is not None and plan.replicas and self._decode_placement is None:
            raise RuntimeError(
                "Replica slots need the online placement, which maps routes onto them"
            )


class GenerationWorker(PagedModel):
    """Reserve global KV staging at load for the longest context the worker admits."""

    runtime_hooks = replace(
        PagedModel.runtime_hooks,
        kv_fabric_write=True,
        kv_balanced_admission_planner=_GenerationAdmission(),
        kv_balanced_benchmark_fill=True,
    )

    def post_load_weights(self) -> None:
        super().post_load_weights()
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

        placement = self.model.decode_placement
        if placement is not None:
            # The executor loop moves the routed experts between steps.
            self.runtime_hooks = replace(self.runtime_hooks, executor_events=placement)
        mapping = self.model.model_config.mapping
        # All ranks must enter the same setup collectives, including ranks with no live requests.
        ready = (
            self.spec_worker is not None
            and self.draft_model is not None
            and not torch.are_deterministic_algorithms_enabled()
            and os.environ.get("FORCE_DETERMINISTIC") != "1"
        )
        sample = ready and self._can_bind_ancestral_sampler()
        votes = MnnvlMemory.get_comm(mapping).allgather((ready, sample))
        if not all(available for available, _ in votes):
            return
        assert self.spec_worker is not None and self.draft_model is not None
        self.spec_worker.enable_batched_draft_inputs(self.draft_model)
        processor = None
        if self.model.comm is not None:
            from .ops.spec.ergo_draft_decode_table import DraftDecodeTable
            from .speculative.ergo_draft_projections import prepare_draft_mlp
            from .speculative.ll_logits_ag import bind_attention_dp_logits

            self.spec_worker.enable_decode_table(self.draft_model, DraftDecodeTable())
            self.spec_worker.block_mlp = prepare_draft_mlp(self.draft_model, mapping)
            processor = bind_attention_dp_logits(self)
            if processor is not None:
                self.spec_worker.enable_early_context(processor)
        markov = all(eligible for _, eligible in votes) and (
            self.spec_worker.enable_fused_ancestral_sampling(self.draft_model)
        )
        if processor is not None:
            config = self.model.model_config
            # Every rank has the same kind of processor, so every rank takes part in the vote.
            # Routing records whether the deployment lets temperature-only steps run on shards.
            self.spec_worker.enable_tray_sampling(
                self.draft_model,
                processor,
                markov
                and processor.uses_peer_memory
                and config.use_cuda_graph
                and config.extra_attrs.get("ergo_sharded_sampling") is True,
            )

    @property
    def spec_shard_max_bad_words(self) -> int | None:
        """Bad words a temperature-only request may carry (the engine's sampling vote)."""
        return None if self.spec_worker is None else self.spec_worker.shard_max_bad_words

    def prepare_disagg_generation_request(self, request: LlmRequest) -> None:
        """A received request's first proposals are point masses in its owner row, not in the
        tray's store."""
        if self.spec_worker is not None and request.py_seq_slot is not None:
            self.spec_worker.release_tray_slot(request.py_seq_slot)

    @classmethod
    def _build_decoder(cls, model_config: ModelConfig) -> GenerationDecoder:
        decode = cls.step_targets[1]
        assert issubclass(decode, GenerationDecodeTarget)
        group = _shared_expert_group(model_config, decode.ranks)
        # Replica slots run in the paired launch of captured batches, and the placement of the
        # overlap loop fills them. Every rank decides alike; the ranks vote on the launch later.
        replica = decode.replica_plan
        if replica is not None and group is None:
            raise RuntimeError(
                f"Ergo DEP{decode.ranks} generation requires the paired shared expert on every rank: "
                f"one MNNVL communicator of {decode.ranks} attention-DP ranks in one NVLink domain, "
                "PDL, CUDA graphs, shared_intermediate_size 8192, no MoE load balancer and no "
                "forced communication method, deterministic or fault-tolerance mode"
            )
        replicas = (
            replica.replicas
            if replica is not None
            and group is not None
            and model_config.extra_attrs.get("ergo_overlap_scheduler") is True
            and any(
                batch * QUERY_ROWS in replica.verify_rows
                for batch in model_config.cuda_graph_batch_sizes
            )
            else 0
        )
        return GenerationDecoder(
            model_config,
            step_targets=cls.step_targets,
            mixed_global=True,
            generation_only=True,
            shared_group=group,
            decode_replicas=replicas,
        )
