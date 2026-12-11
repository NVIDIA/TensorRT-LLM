# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-handshake routing exchange of this target's MegaMoE router.

The stock NVLink-domain router (`_MetadataPushRouter`) exchanges routes in two handshakes: every rank broadcasts its
per-expert counts, waits for every peer's (sizes_ready), sorts its routes, builds push tables from the size matrix and
pushes each record into its owner's pool, then signals metadata_ready. `DepMetadataPushRouter` replaces that, where
its layout allows (`megamoe_comm_plan.exchange_v2_decline`), with one handshake:

* Sender (router CTA 0): the histogram and per-expert prefix as the stock data CTA, then each route goes from
  registers straight into its owner's inbox slot for this source, at the position the counting sort would give it
  (prefix[expert] - prefix[owner's first expert] + within-expert index), together with this source's per-expert
  counts for that owner. One system fence, then one flag per peer (the owner's v2_inbox_ready).
* Receiver (router CTA 1): waits until every source's flag is in, then lays out its pool exactly as the two-handshake
  protocol does (expert-major, each expert padded to the token block, sources in ring order starting at this rank,
  each source's routes in its own order), writes its expert sizes and pool bases, raises sizes_ready, copies the
  inbox records into the pool and raises metadata_ready to the targets the fused kernel waits for.

The fused kernel therefore reads the same sizes, pool bases and pool records. The inbox slots are fixed per source,
so no size round trip, sort, push table or second fence is needed. The ready counter is a shared tail-reset region
like the stock ready counters, so the kernel's tail reset (or its tail parity) clears it between launches; a source
adds into a peer's counter of the next launch only after that peer's drain arrival, which follows its wait.
"""

from __future__ import annotations

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.token_comm import (
    TokenCommNonDeterministic,
    _MetadataPushRouter,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.token_protocol import (
    TokenSrcMetadata,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.device_workspace import DeviceWorkspace
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.dsl_helpers import (
    smem_exclusive_prefix,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.ptx_helpers import (
    nanosleep,
    red_add_relaxed_sys_s32,
    stg_b64,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.utils import ceil_div

from .megamoe_comm_plan import exchange_v2_decline


class DepMetadataPushRouter(_MetadataPushRouter):
    """`_MetadataPushRouter` with the one-handshake exchange where `exchange_v2` is set (module docstring); the
    inherited two-handshake protocol otherwise."""

    v2_inbox_counts_region = "nvlink.token_comm.v2_inbox_counts"
    v2_inbox_region = "nvlink.token_comm.v2_inbox"
    v2_inbox_ready_region = "nvlink.token_comm.v2_inbox_ready"

    exchange_v2: bool = False
    exchange_v2_decline_reason: Optional[str] = None

    def adopt_exchange_v2(self) -> bool:
        """Decide, from this router's layout, whether it runs the one-handshake exchange; returns the decision.

        Every input is rank-identical, so every rank takes the same protocol and registers the same symmetric
        regions."""
        self.exchange_v2_decline_reason = exchange_v2_decline(
            world_size=self.world_size,
            ranks_per_node=self.ranks_per_node,
            expert_count=self.expert_count,
            expert_count_padded=self.expert_count_padded,
            router_data_cta_count=self.router_data_cta_count,
            router_warps_per_cta=self.router_warps_per_cta,
            apply_topk_at_fc1=self.apply_topk_at_fc1,
            fc1_activation_per_token_scale=self.fc1_activation_per_token_scale,
            adaptive_route_experts=self.adaptive_route_experts,
        )
        self.exchange_v2 = self.exchange_v2_decline_reason is None
        return self.exchange_v2

    def _register_router_workspace(self, workspace: DeviceWorkspace) -> None:
        _MetadataPushRouter._register_router_workspace(self, workspace)
        if not self.exchange_v2:
            return
        maximum_routed_tokens = self.max_tokens_per_rank * self.topk
        workspace.register(
            self.v2_inbox_counts_region,
            cutlass.Int64,
            (self.world_size * self.experts_per_rank,),
            buffer_space="shared",
            byte_alignment=16,
        )
        workspace.register(
            self.v2_inbox_region,
            cutlass.Int64,
            (self.world_size * maximum_routed_tokens,),
            buffer_space="shared",
            byte_alignment=16,
        )
        workspace.register(
            self.v2_inbox_ready_region,
            cutlass.Int32,
            (1,),
            buffer_space="shared",
            reset="tail_reset",
        )

    def _router_single_cta(
        self, topk_indices: cute.Tensor, topk_scores: Optional[cute.Tensor], smem_base: cute.Pointer
    ) -> None:
        if not self.exchange_v2:
            _MetadataPushRouter._router_single_cta(self, topk_indices, topk_scores, smem_base)
            return
        self._router_exchange_v2(topk_indices, topk_scores, smem_base)

    def _router_push_metadata(self, smem_base: cute.Pointer) -> None:
        # The receiver lays out the pool itself; there is nothing to push.
        if not self.exchange_v2:
            _MetadataPushRouter._router_push_metadata(self, smem_base)

    @cute.jit
    def _router_exchange_v2(
        self, topk_indices: cute.Tensor, topk_scores: Optional[cute.Tensor], smem_base: cute.Pointer
    ) -> None:
        if self._router_linear_cta_idx == Int32(0):
            self._router_v2_sender(topk_indices, topk_scores, smem_base)
        elif self._router_linear_cta_idx == Int32(1):
            self._router_v2_receiver(smem_base)

    @cute.jit
    def _router_v2_sender(
        self, topk_indices: cute.Tensor, topk_scores: Optional[cute.Tensor], smem_base: cute.Pointer
    ) -> None:
        """Every route from registers into its owner's inbox slot for this source, this source's per-expert counts
        for each owner, one system fence and one flag per owner."""
        block_thread_count = self.router_warps_per_cta * 32
        experts = self.experts_per_rank
        slot = self.max_tokens_per_rank * self.topk
        histogram = self._router_smem_workspace.tensor(self.router_data_histogram_region, smem_base)
        prefix = self._router_smem_workspace.tensor(self.router_data_prefix_region, smem_base)
        warp_totals = self._router_smem_workspace.tensor(
            self.router_data_warp_totals_region, smem_base
        )

        zero_round_count = ceil_div(self.expert_count_with_trash, block_thread_count)
        for zero_round in cutlass.range_constexpr(zero_round_count):
            expert = Int32(zero_round * block_thread_count) + self._router_thread_idx
            if expert < Int32(self.expert_count_with_trash):
                histogram[expert] = Int32(0)

        expert_registers, _ = self._load_router_inputs(topk_indices, topk_scores)
        cute.arch.sync_threads()
        within_expert_indices = self._build_histogram(expert_registers, histogram)
        smem_exclusive_prefix(
            cute.make_tensor(histogram.iterator, cute.make_layout((self.expert_count_padded,))),
            cute.make_tensor(prefix.iterator, cute.make_layout((self.expert_count_padded,))),
            warp_totals,
            block_thread_count,
            self._router_thread_idx,
            self._router_lane_idx,
            self._router_warp_idx,
        )
        cute.arch.sync_threads()

        counts_address = self._device_workspace.ptr(self.v2_inbox_counts_region).toint()
        inbox_address = self._device_workspace.ptr(self.v2_inbox_region).toint()
        local_rank = Int32(self._router_local_rank)
        destination_round_count = ceil_div(self.world_size, self.router_warps_per_cta)
        for destination_round in cutlass.range_constexpr(destination_round_count):
            destination_rank = self._router_warp_idx + Int32(
                destination_round * self.router_warps_per_cta
            )
            if destination_rank < Int32(self.world_size):
                if self._router_lane_idx < Int32(experts):
                    stg_b64(
                        counts_address
                        + self._peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
                        + Int64(local_rank * Int32(experts) + self._router_lane_idx) * Int64(8),
                        Int64(histogram[destination_rank * Int32(experts) + self._router_lane_idx]),
                    )
        register_count = cute.size(expert_registers)
        for register_idx in cutlass.range_constexpr(register_count):
            expert = expert_registers[register_idx]
            if expert < Int32(self.expert_count):
                token_idx, topk_slot = self._router_value_coordinate(
                    register_idx, topk_indices.dtype
                )
                destination_rank = expert // Int32(experts)
                position = (
                    prefix[expert]
                    - prefix[destination_rank * Int32(experts)]
                    + within_expert_indices[register_idx]
                )
                metadata = TokenSrcMetadata(
                    src_rank=local_rank, src_token=token_idx, src_topk=topk_slot
                )
                stg_b64(
                    inbox_address
                    + self._peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
                    + Int64(local_rank * Int32(slot) + position) * Int64(TokenSrcMetadata.nbytes),
                    metadata.pack(),
                )
        cute.arch.sync_threads()
        if self._router_thread_idx == Int32(0):
            cute.arch.fence_acq_rel_sys()
        cute.arch.sync_threads()
        ready_address = self._device_workspace.ptr(self.v2_inbox_ready_region).toint()
        ready_round_count = ceil_div(self.world_size, block_thread_count)
        for ready_round in cutlass.range_constexpr(ready_round_count):
            destination_rank = Int32(ready_round * block_thread_count) + self._router_thread_idx
            if destination_rank < Int32(self.world_size):
                red_add_relaxed_sys_s32(
                    self._peer_rank_ptr_mapper.map(ready_address, destination_rank, Int64(0)),
                    Int32(1),
                )
        cute.arch.sync_threads()

    @cute.jit
    def _router_v2_receiver(self, smem_base: cute.Pointer) -> None:
        """Wait for every source's flag, lay the pool out as the two-handshake protocol does, publish the sizes, copy
        the inbox records into the pool and publish the metadata."""
        block_thread_count = self.router_warps_per_cta * 32
        experts = self.experts_per_rank
        slot = self.max_tokens_per_rank * self.topk
        preload = min(4, ceil_div(slot, 32))
        local_rank = Int32(self._router_local_rank)
        warp_idx = self._router_warp_idx
        lane_idx = self._router_lane_idx
        # table[s, e]: count; [s, E + e]: ring offset in the expert; [s, 2E + e]: offset in the source slot;
        # [s, 3E]: the source's total.
        table = self._router_smem_workspace.tensor(self.router_helper_size_matrix_region, smem_base)
        totals = self._router_smem_workspace.tensor(self.router_helper_totals_region, smem_base)
        pool_base = self._router_smem_workspace.tensor(self.router_helper_prefix_region, smem_base)

        inbox_ready = self._device_workspace.ptr(self.v2_inbox_ready_region)
        if self._router_thread_idx == Int32(0):
            while cute.arch.load(inbox_ready, Int32, sem="acquire", scope="sys") != Int32(
                self.world_size
            ):
                nanosleep(64)
        cute.arch.sync_threads()

        # One load round: every count, and the first 32 * preload records of every source slot (a warp per source).
        counts = self._device_workspace.ptr(self.v2_inbox_counts_region)
        count_round_count = ceil_div(self.world_size * experts, block_thread_count)
        for count_round in cutlass.range_constexpr(count_round_count):
            flat = Int32(count_round * block_thread_count) + self._router_thread_idx
            if flat < Int32(self.world_size * experts):
                table[flat // Int32(experts), flat % Int32(experts)] = Int32(
                    cute.arch.load(counts + flat, cutlass.Int64)
                )
        inbox = self._device_workspace.ptr(self.v2_inbox_region)
        values = cute.make_rmem_tensor((preload,), cutlass.Int64)
        if warp_idx < Int32(self.world_size):
            for k in cutlass.range_constexpr(preload):
                if cutlass.const_expr((k + 1) * 32 <= slot):
                    values[k] = cute.arch.load(
                        inbox + (warp_idx * Int32(slot) + Int32(k * 32) + lane_idx), cutlass.Int64
                    )
                else:
                    if Int32(k * 32) + lane_idx < Int32(slot):
                        values[k] = cute.arch.load(
                            inbox + (warp_idx * Int32(slot) + Int32(k * 32) + lane_idx),
                            cutlass.Int64,
                        )
        cute.arch.sync_threads()

        if warp_idx == Int32(0):
            # Per expert: each source's offset inside the expert (ring order from this rank), and the expert total.
            if lane_idx < Int32(experts):
                running = Int32(0)
                for ring_position in cutlass.range_constexpr(self.world_size):
                    source_rank = (local_rank + Int32(ring_position)) % Int32(self.world_size)
                    table[source_rank, Int32(experts) + lane_idx] = running
                    running = running + table[source_rank, lane_idx]
                totals[lane_idx] = running
        elif warp_idx == Int32(1):
            # Per source: each expert's offset inside the source's slot (the sender's expert order), and its total.
            if lane_idx < Int32(self.world_size):
                accumulated = Int32(0)
                for expert in cutlass.range_constexpr(experts):
                    table[lane_idx, Int32(2 * experts + expert)] = accumulated
                    accumulated = accumulated + table[lane_idx, Int32(expert)]
                table[lane_idx, Int32(3 * experts)] = accumulated
        cute.arch.sync_threads()

        sizes = self._device_workspace.tensor(self.sizes_region)
        pool_expert_base = self._device_workspace.tensor(self.pool_expert_base_region)
        if self._router_thread_idx == Int32(0):
            base = Int32(0)
            for expert in cutlass.range_constexpr(experts):
                pool_base[expert] = base
                pool_expert_base[expert] = base
                expert_total = totals[expert]
                sizes[local_rank * Int32(experts) + Int32(expert)] = expert_total
                base = base + (
                    (expert_total + Int32(self.token_padding_block - 1))
                    // Int32(self.token_padding_block)
                ) * Int32(self.token_padding_block)
            # The sizes land before the pool, as in the two-handshake protocol.
            cute.arch.fence_acq_rel_gpu()
            cute.arch.atomic_add(
                self._device_workspace.ptr(self.sizes_ready_region),
                Int32(self.ranks_per_node),
                sem="release",
                scope="gpu",
            )
        cute.arch.sync_threads()

        pool_address = self._device_workspace.ptr(self.token_src_metadata_region).toint()
        if warp_idx < Int32(self.world_size):
            source_total = table[warp_idx, Int32(3 * experts)]
            for k in cutlass.range_constexpr(preload):
                route = Int32(k * 32) + lane_idx
                if route < source_total:
                    expert = Int32(0)
                    for probe in cutlass.range_constexpr(1, experts):
                        if table[warp_idx, Int32(2 * experts + probe)] <= route:
                            expert = Int32(probe)
                    destination = (
                        pool_base[expert]
                        + table[warp_idx, Int32(experts) + expert]
                        + route
                        - table[warp_idx, Int32(2 * experts) + expert]
                    )
                    stg_b64(
                        pool_address + Int64(destination) * Int64(TokenSrcMetadata.nbytes),
                        values[k],
                    )
            rest_begin = Int32(preload * 32)
            if source_total > rest_begin:
                rest_round_count = (source_total - rest_begin + Int32(31)) // Int32(32)
                for rest_round in cutlass.range(rest_round_count, unroll=1):
                    route = rest_begin + Int32(rest_round) * Int32(32) + lane_idx
                    if route < source_total:
                        value = cute.arch.load(
                            inbox + (warp_idx * Int32(slot) + route), cutlass.Int64
                        )
                        expert = Int32(0)
                        for probe in cutlass.range_constexpr(1, experts):
                            if table[warp_idx, Int32(2 * experts + probe)] <= route:
                                expert = Int32(probe)
                        destination = (
                            pool_base[expert]
                            + table[warp_idx, Int32(experts) + expert]
                            + route
                            - table[warp_idx, Int32(2 * experts) + expert]
                        )
                        stg_b64(
                            pool_address + Int64(destination) * Int64(TokenSrcMetadata.nbytes),
                            value,
                        )
        cute.arch.sync_threads()
        if self._router_thread_idx == Int32(0):
            cute.arch.fence_acq_rel_gpu()
            cute.arch.atomic_add(
                self._device_workspace.ptr(self.metadata_ready_region),
                Int32(self.metadata_ready_target),
                sem="release",
                scope="gpu",
            )
        cute.arch.sync_threads()


def adopt_router(token_comm) -> Optional[DepMetadataPushRouter]:
    """Run `token_comm`'s router as `DepMetadataPushRouter` (the same object, its class swapped) and decide its
    protocol; call before the router registers its workspace. Returns the router, or None for a component whose
    router is not the stock NVLink-domain one (the one-round, dedup and internode routers keep theirs)."""
    if type(token_comm) is not TokenCommNonDeterministic:
        return None
    router = token_comm._router
    if type(router) is _MetadataPushRouter:
        router.__class__ = DepMetadataPushRouter
    if type(router) is not DepMetadataPushRouter:
        return None
    router.adopt_exchange_v2()
    return router
