# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Routed experts for the GLM-5.2 high-throughput decoder and its MTP layer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import nn

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.distributed import AllReduce
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog.moe.megamoe_cutedsl_nvfp4 import megamoe_cutedsl_nvfp4
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoeBuffers,
    MegaMoECuteDslWeightView,
    MegaMoeLaunchBucket,
    MegaMoeProblem,
)
from tensorrt_llm._torch.moe.core.mega_moe.workspace import SymmWorkspace, plan_fused_comm
from tensorrt_llm._torch.moe.expert_statistic import ExpertStatistic
from tensorrt_llm._torch.moe.fused_moe.communication import (
    AllGatherReduceScatter,
    Communication,
    CommunicationFactory,
    DeepEPLowLatency,
    NcclEP,
    NVLinkOneSided,
)
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import pad_up
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.tools.layer_wise_benchmarks import get_calibrator
from tensorrt_llm.tools.layer_wise_benchmarks.calibrator import Mode

from ._mtp_config import cutlass_rows_per_rank, megamoe_combine_format, plan_external_comm_dp_chunks
from .kernels.moe.constants import GEN_TOKEN_BUCKETS
from .ops.moe.cutlass_bf16 import cutlass_bf16_moe
from .ops.moe.route_quant_nvfp4 import glm_route_quant_nvfp4
from .weights import ExpertWeights, GlmCutlassBf16WeightLoader, GlmMegaMoENvfp4WeightLoader


@dataclass(frozen=True)
class Glm52Routing:
    layer_idx: int
    num_experts: int
    top_k: int
    n_group: int
    topk_group: int
    routed_scaling_factor: float

    def route(self, logits: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Record logical picks before calibration can replace the dispatched ids."""
        if logits.shape[0]:
            scores, ids = noaux_tc_op(
                logits.contiguous(),
                bias.contiguous(),
                self.n_group,
                self.topk_group,
                self.top_k,
                self.routed_scaling_factor,
            )
        else:
            ids = logits.new_empty((0, self.top_k), dtype=torch.int32)
            scores = logits.new_empty((0, self.top_k))
        ExpertStatistic.set_layer(self.layer_idx)
        ExpertStatistic.maybe_add_info(self.num_experts, ids)
        ids = get_calibrator().maybe_collect_or_replay_slots(self.num_experts, ids)
        return ids, scores


def _profiling_fence(mapping: Mapping) -> AllReduce | None:
    # Off by default. Enable to bracket each chunk in a profile, including on empty ranks.
    if os.environ.get("TRTLLM_ENABLE_DUMMY_ALLREDUCE", "0") == "1":
        return AllReduce(mapping=mapping, strategy=AllReduceStrategy.NCCL, dtype=torch.bfloat16)
    return None


def _checked_local_rows(rows: int, counts: list[int], rank: int) -> int:
    local = counts[0] if len(counts) == 1 else counts[rank]
    if min(counts) < 0 or local > rows:
        raise ValueError(f"Invalid token counts {counts} for rank {rank} with {rows} rows")
    return local


# The fused producer writes only the live prefix. Routes of different lengths
# must never share a tail, even across eager forwards and CUDA graph replays.
_DIRECT_STAGE_TOPK_SLOTS: dict[
    tuple[torch.device, int, int, bool], tuple[torch.Tensor, torch.Tensor]
] = {}


def _direct_routes(
    bucket: MegaMoeLaunchBucket, rows: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    capacity = bucket.kernel.capacity
    top_k = bucket.kernel.problem.top_k
    device = bucket.bufs.activation.device
    key = (device, capacity, top_k, torch.is_inference_mode_enabled())
    slots = _DIRECT_STAGE_TOPK_SLOTS.get(key)
    if slots is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        # Four rows of 32-bit entries keep each slot 16-byte aligned for any top_k.
        shape = (capacity + 1, pad_up(capacity, 4), top_k)
        slots = (
            torch.full(shape, -1, dtype=torch.int32, device=device)[:, :capacity],
            torch.zeros(shape, dtype=torch.float32, device=device)[:, :capacity],
        )
        _DIRECT_STAGE_TOPK_SLOTS[key] = slots
    return slots[0][rows], slots[1][rows]


class Glm52MegaMoENvfp4Experts(nn.Module):
    """NVFP4 experts with dispatch and combine inside the MegaMoE kernel."""

    mega_fc1_weight: nn.Parameter
    mega_fc1_weight_sf: nn.Parameter
    mega_fc2_weight: nn.Parameter
    mega_fc2_weight_sf: nn.Parameter
    fc31_alpha: nn.Parameter
    fc2_alpha: nn.Parameter
    fc1_norm_const: nn.Parameter
    fc31_input_scale: nn.Parameter
    fc2_input_scale: nn.Parameter
    fc31_act_scale: nn.Parameter | None
    weight_view: MegaMoECuteDslWeightView

    def __init__(
        self,
        model_config: ModelConfig,
        routing: Glm52Routing,
        *,
        hidden_size: int,
        intermediate_size: int,
    ) -> None:
        super().__init__()
        self.routing = routing
        self.mapping = model_config.mapping
        self.moe_max_num_tokens = model_config.moe_max_num_tokens
        self._capacity = min(self.moe_max_num_tokens, model_config.max_num_tokens)
        self._weight_loader = GlmMegaMoENvfp4WeightLoader(
            hidden=hidden_size,
            intermediate=intermediate_size,
            num_experts=routing.num_experts,
            ep_size=self.mapping.moe_ep_size,
            ep_rank=self.mapping.moe_ep_rank,
        )
        self._weight_loader.register(self)
        self._problem = MegaMoeProblem(
            world_size=self.mapping.moe_ep_size,
            local_rank=self.mapping.moe_ep_rank,
            top_k=routing.top_k,
            hidden=hidden_size,
            intermediate=intermediate_size,
            local_experts=self._weight_loader.local_expert_count,
            apply_topk_in_fc1=True,
            combine_format=megamoe_combine_format(self._capacity),
        )
        # Prime all buckets during tuning by default. Disable to measure cold launches.
        self._prime_ladder = os.environ.get("MEGAMOE_PRIME_LADDER", "1") == "1"
        self.dummy_all_reduce = _profiling_fence(self.mapping)
        self.workspace: SymmWorkspace | None = None
        if not model_config.skip_create_weights_in_init:
            self.create_weights()

    def create_weights(self) -> None:
        """Rendezvous outside meta initialization when the loader defers weight creation."""
        if self.workspace is None:
            from .ops.moe.megamoe_runner import bind_glm_kernel

            self.workspace = SymmWorkspace(
                self.mapping,
                problem=self._problem,
                max_num_tokens=self._capacity,
                sm=107,
                bind_kernel=bind_glm_kernel,
            )

    def load_weights(self, weights: ExpertWeights) -> None:
        self._weight_loader.load(self, weights)

    def cache_derived_state(self) -> None:
        # A GMS reader can materialize the parameters without the normal create pass.
        self.create_weights()
        self._weight_loader.bind(self)

    def post_load_weights(self) -> None:
        self.cache_derived_state()

    def pre_reload_weights(self) -> None:
        raise NotImplementedError("GLM MegaMoE only supports full initial weight loading")

    def local_rows(self, rows: int, counts: list[int] | None) -> int:
        if self.workspace is None:
            raise RuntimeError("GLM MegaMoE must create its workspace before forward")
        if not counts:
            return rows
        if len(counts) not in (1, self.mapping.moe_ep_size):
            raise ValueError(
                f"Expected a local token count or one per EP rank ({self.mapping.moe_ep_size}), "
                f"got {len(counts)}"
            )
        return _checked_local_rows(rows, counts, self.mapping.moe_ep_rank)

    def _chunk(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        bias: torch.Tensor,
        bucket: MegaMoeLaunchBucket,
        defer_topk_reduce: bool,
    ) -> torch.Tensor:
        """The bucket is common to all ranks; how we fill its inputs is rank-local."""
        if self.dummy_all_reduce is not None:
            self.dummy_all_reduce(x.new_zeros((4,), dtype=torch.float32))
        n = x.shape[0]
        kernel, bufs = bucket.kernel, bucket.bufs
        routes = None
        if (
            n > 0
            and (kernel.capacity <= 64 or kernel.capacity in GEN_TOKEN_BUCKETS)
            and kernel.properties.supports_direct_inputs
            and not kernel.properties.masks_invalid_routes
            and bufs.activation_sf.shape[1] == x.shape[1] // 16
            and self.routing.n_group == self.routing.topk_group == 1
            and logits.shape == (n, 256)
            and logits.dtype == bias.dtype == torch.float32
            and x.is_contiguous()
            and logits.is_contiguous()
            and bias.is_contiguous()
            and self.fc31_act_scale is None
            and not ExpertStatistic.should_record()
            and get_calibrator().mode is Mode.NONE
        ):
            routes = _direct_routes(bucket, n)

        word = None
        if routes is not None:
            ids, scores = routes

            def fused_stage(
                rows: torch.Tensor, scale: torch.Tensor, inputs: MegaMoeBuffers
            ) -> None:
                glm_route_quant_nvfp4(
                    logits,
                    bias,
                    rows,
                    scale,
                    self.routing.routed_scaling_factor,
                    inputs.topk_weights[:n],
                    inputs.topk_idx_local[:n],
                    inputs.activation[:n],
                    inputs.activation_sf[:n],
                )

        else:
            fused_stage = None
            ids, scores = self.routing.route(logits, bias)
            if self.fc31_act_scale is not None:
                x = x * self.fc31_act_scale
            if kernel.properties.masks_invalid_routes:
                word = live_rows.current_word(x.device)

        output = megamoe_cutedsl_nvfp4(
            bucket=bucket,
            x=x,
            x_sf=None,
            topk_idx=ids,
            topk_weights=scores,
            weight_view=self.weight_view,
            num_tokens=n,
            apply_topk_in_fc1=True,
            input_scale=self.fc31_input_scale,
            fused_stage=fused_stage,
            defer_topk_reduce=defer_topk_reduce,
            live_row_word=word,
        )
        if self.dummy_all_reduce is not None:
            self.dummy_all_reduce(x.new_zeros((4,), dtype=torch.float32))
        return output

    def forward(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        router_bias: torch.Tensor,
        all_rank_num_tokens: list[int] | None,
        allow_deferred_topk: bool,
    ) -> tuple[torch.Tensor, bool]:
        """Return the routed output and whether its top-k contributions still need reduction."""
        workspace = self.workspace
        assert workspace is not None
        chunks = plan_fused_comm(
            x.shape[0],
            all_rank_num_tokens,
            ep_size=self.mapping.moe_ep_size,
            ep_rank=self.mapping.moe_ep_rank,
            max_tokens=self.moe_max_num_tokens,
        )
        launches = tuple((c, workspace.select_bucket(c.max_rank_tokens)) for c in chunks)
        if self._prime_ladder and AutoTuner.get().is_tuning_mode:
            workspace.prime(launches[0][1], self.weight_view)
        if len(launches) == 1:
            _, bucket = launches[0]
            deferred = (
                allow_deferred_topk and x.shape[0] > 0 and bucket.kernel.deferred_offset is not None
            )
            return self._chunk(x, router_logits, router_bias, bucket, deferred), deferred

        result = torch.empty_like(x)
        with live_rows.part_of_the_forward():
            for chunk, bucket in launches:
                rows = slice(chunk.offset, chunk.offset + chunk.local_tokens)
                output = self._chunk(x[rows], router_logits[rows], router_bias, bucket, False)
                # The next launch can write this same bucket's combine region.
                result[rows].copy_(output)
        return result, False


class Glm52CutlassBf16Experts(nn.Module):
    """BF16 MTP experts with explicit EP dispatch and combine."""

    w3_w1_weight: nn.Parameter
    w2_weight: nn.Parameter

    def __init__(
        self,
        model_config: ModelConfig,
        routing: Glm52Routing,
        *,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantConfig,
    ) -> None:
        super().__init__()
        self.routing = routing
        self.mapping = model_config.mapping
        self._capacity = cutlass_rows_per_rank(model_config)
        self.moe_max_num_tokens = model_config.moe_max_num_tokens
        self._weight_loader = GlmCutlassBf16WeightLoader(
            hidden=hidden_size,
            intermediate=intermediate_size,
            num_experts=routing.num_experts,
            ep_size=self.mapping.moe_ep_size,
            ep_rank=self.mapping.moe_ep_rank,
        )
        self._weight_loader.register(self)
        requested = getattr(model_config.spec_config, "moe_backend", None)
        if (requested or model_config.moe_backend) == "MEGAMOE_CUTEDSL":
            logger.warning_once(
                f"GLM MTP layer {routing.layer_idx} has BF16 experts. MEGAMOE_CUTEDSL requires "
                "NVFP4, so only this layer will use CUTLASS.",
                key="glm52_bf16_mtp_cutlass",
            )
        # NcclEP returns its entire receive buffer even for a one-token step.
        # Size it for one chunk of BF16 rows, not the decoder's packed FP4 batch.
        self._comm_config = model_config.copy_with(
            quant_config=quant_config,
            moe_backend="CUTLASS",
            moe_tactic=None,
            max_num_tokens=self._capacity,
        )
        self._use_fused_finalize = (
            not model_config.moe_disable_finalize_fusion and model_config.lora_config is None
        )
        # CUTLASS stops profiling once each expert sees 16K tokens.
        self._tune_max_num_tokens = min(
            self.moe_max_num_tokens,
            16384 * routing.num_experts // routing.top_k,
            model_config.max_num_tokens * self.mapping.dp_size,
        )
        self.dummy_all_reduce = _profiling_fence(self.mapping)
        self.comm: Communication | None = None
        if not model_config.skip_create_weights_in_init:
            self.create_weights()

    def create_weights(self) -> None:
        if self.comm is not None:
            return
        is_oss = getattr(torch.ops.trtllm, "is_oss_cutlass_moe", None)
        self.comm = CommunicationFactory.create_strategy(
            model_config=self._comm_config,
            num_experts=self.routing.num_experts,
            num_slots=self.routing.num_experts,
            top_k=self.routing.top_k,
            expert_size_per_partition=self.routing.num_experts // self.mapping.moe_ep_size,
            hidden_size=self.w2_weight.shape[1],
            payload_in_workspace=True,
            allow_alltoall=is_oss is None or is_oss(),
        )
        if self.comm is None:
            raise RuntimeError("GLM BF16 MTP requires EP dispatch and combine")
        if not isinstance(self.comm, AllGatherReduceScatter):
            # Keep the primary workspace alive for previously captured graphs.
            self._gather = AllGatherReduceScatter(self.mapping)

    def load_weights(self, weights: ExpertWeights) -> None:
        self._weight_loader.load(self, weights)

    def cache_derived_state(self) -> None:
        self.create_weights()

    def _agree_on_release(self, state: tuple[int, ...]) -> bool:
        # The trunk uses WORLD == EP. A failed worker may never reach this hook.
        # Use Gloo when available, including the MPI and Ray launchers.
        world = dist.group.WORLD
        if world is None or world.size() != self.mapping.moe_ep_size:
            raise RuntimeError("GLM MTP transport release needs the original EP group")
        timeout = timedelta(seconds=60)
        use_gloo = "cpu:gloo" in dist.get_backend_config(world).split(",")
        device = torch.device("cpu") if use_gloo else self.w2_weight.device
        vote = torch.tensor(state, dtype=torch.int64, device=device)
        votes = [torch.empty_like(vote) for _ in range(self.mapping.moe_ep_size)]
        work = dist.all_gather(votes, vote, async_op=True)
        if work is None or not work.wait(timeout=timeout):
            raise TimeoutError("GLM MTP transport release timed out")
        if use_gloo:
            # A late peer can complete a Gloo gather after another worker timed out.
            # The mixed CUDA/CPU group dispatches this barrier to Gloo.
            world.monitored_barrier(timeout=timeout)
        return all(torch.equal(peer, vote) for peer in votes)

    def shutdown(self, local_safe: bool) -> None:
        """Retire the draft transport after every worker has released its graphs."""
        comm = self.comm
        if not isinstance(comm, NcclEP):
            return
        try:
            if not local_safe:
                raise RuntimeError("GLM MTP cannot release its transport before worker shutdown")
            # Only the last reference releases the shared context collectively.
            state = comm.release_state()
            owner = (
                self.routing.layer_idx,
                self._capacity,
                state.has_handle,
                state.pending_comm,
                state.references if state.references is not None else -1,
            )
            if not self._agree_on_release(owner):
                raise RuntimeError(f"GLM MTP transport ownership differs across ranks: {owner}")
            if state.references == 0:
                raise RuntimeError("GLM MTP lost its NCCL EP context reference")
            error = None
            try:
                self.destroy()
            except Exception as exc:
                # A local failure must still participate in the peers' completion check.
                error = exc
            if not self._agree_on_release((error is None,)) or error is not None:
                raise RuntimeError(
                    "GLM MTP transport release failed. Restart the worker."
                ) from error
        except Exception:
            comm.block_reuse()
            raise

    def destroy(self) -> None:
        """Release the draft transport on already coordinated EP ranks."""
        if self.comm is not None:
            if self.comm.destroy() is False:
                raise RuntimeError("GLM MTP transport cleanup failed")
            self.comm = None

    def local_rows(self, rows: int, counts: list[int] | None) -> int:
        if self.comm is None:
            raise RuntimeError("GLM BF16 MTP must create its EP communication before forward")
        if counts is None or len(counts) != self.mapping.moe_ep_size:
            raise ValueError("GLM BF16 MTP requires one token count per EP rank")
        return _checked_local_rows(rows, counts, self.mapping.moe_ep_rank)

    def _chunk(
        self,
        comm: Communication,
        x: torch.Tensor,
        logits: torch.Tensor,
        bias: torch.Tensor,
        counts: list[int],
    ) -> torch.Tensor:
        ids, scores = self.routing.route(logits, bias)
        # All peers must enter dispatch with a nonempty input. The placeholder
        # is not a logical row, so never capture, calibrate or return it.
        rows = x.shape[0]
        if not rows:
            x = x.new_zeros((1, x.shape[1]))
            ids = torch.arange(self.routing.top_k, device=x.device, dtype=torch.int32)[None, :]
            scores = logits.new_zeros((1, self.routing.top_k))
        if self.dummy_all_reduce is not None:
            self.dummy_all_reduce(x.new_zeros((4,), dtype=torch.float32))
        comm.prepare_dispatch(ids, counts)
        received, _, ids, scores = comm.dispatch(x, None, ids, scores, counts, use_dp_padding=False)
        assert scores is not None
        out = None
        if isinstance(comm, NVLinkOneSided):
            out = comm.get_combine_payload_tensor_in_workspace(max(counts), x.shape[1], x.dtype)
        partial = cutlass_bf16_moe(
            received,
            ids,
            scores,
            self.w3_w1_weight,
            self.w2_weight,
            ep_size=self.mapping.moe_ep_size,
            ep_rank=self.mapping.moe_ep_rank,
            use_fused_finalize=self._use_fused_finalize,
            tune_max_num_tokens=self._tune_max_num_tokens,
            tuner_num_tokens=None if isinstance(comm, AllGatherReduceScatter) else sum(counts),
            top_k=self.routing.top_k,
            out=out,
        )
        if self.dummy_all_reduce is not None:
            self.dummy_all_reduce(x.new_zeros((4,), dtype=torch.float32))
        combined = comm.combine(partial, all_rank_max_num_tokens=max(counts))
        return combined if rows else combined[:0]

    def forward(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        router_bias: torch.Tensor,
        all_rank_num_tokens: list[int] | None,
        allow_deferred_topk: bool,
    ) -> tuple[torch.Tensor, bool]:
        """CUTLASS and EP combine always finish the reduction before returning."""
        counts = all_rank_num_tokens
        assert counts is not None
        steps = plan_external_comm_dp_chunks(counts, self.mapping.moe_ep_rank, self._capacity)
        if not steps:
            return x, False
        comm = self.comm
        assert comm is not None
        # DeepEP LL expands the single chunk it supports into one row per
        # expert per source token, not one row per rank per source token.
        if not comm.is_workload_feasible(counts, len(steps)) or (
            isinstance(comm, DeepEPLowLatency)
            and self.routing.num_experts * max(counts) > self.moe_max_num_tokens
        ):
            logger.warning_once(
                f"{type(comm).__name__} cannot dispatch this GLM MTP batch "
                f"({len(steps)} chunks, up to {max(counts)} tokens per rank, "
                f"moe_max_num_tokens={self.moe_max_num_tokens}); using AllGatherReduceScatter",
                key="glm52_mtp_gather_fallback",
            )
            comm = self._gather
        if len(steps) == 1:
            _, dispatch_counts = steps[0]
            return self._chunk(comm, x, router_logits, router_bias, dispatch_counts), False

        result = torch.empty_like(x)
        with live_rows.part_of_the_forward():
            for rows, dispatch_counts in steps:
                output = self._chunk(
                    comm, x[rows], router_logits[rows], router_bias, dispatch_counts
                )
                result[rows].copy_(output)
        return result, False
