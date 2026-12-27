# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This ModelCore's MegaMoE token communication: the one-handshake low-latency routing exchange and the epoch tail.

Routing exchange (`DepMetadataPushRouter`, where its layout allows: `plan.exchange_v2_decline`). The stock
NVLink-domain router exchanges routes in two handshakes: every rank broadcasts its per-expert counts, waits for every
peer's, sorts its routes, builds push tables and pushes each record into its owner's pool, then raises metadata_ready.
Here one handshake replaces it:

* Sender (router CTA 0): the histogram and per-expert prefix as the stock data CTA, then each route goes from registers
  straight into its owner's inbox slot for this source, at the position the counting sort would give it
  (prefix[expert] - prefix[owner's first expert] + within-expert index), together with this source's per-expert counts
  for that owner. Every inbox word carries a valid bit (`plan.EXCHANGE_LL_VALID`), so the sender needs no fence and
  no flag.
* Receiver (router CTA 1): polls every count word until its valid bit is set, lays out its pool exactly as the
  two-handshake protocol does (expert-major, each expert padded to the token block, sources in ring order starting at
  this rank, each source's routes in its own order), polls and copies the inbox records into the pool, clears every
  word it consumed, and raises sizes_ready and metadata_ready together under one fence. A warp serves each source; above
  `router_warps_per_cta` sources each warp serves its sources in turn.

The fused kernel reads the same sizes, pool bases and pool records. A source writes the next launch's words only after
this launch's top-k reduce has seen every rank's epoch arrival (below), which this rank sends after its receiver
cleared the words, so the inbox reads empty at every launch and a word is valid exactly when it is this launch's.

The router kernel launches as a programmatic dependent of the kernel before it (the routing producer) and waits on it
before anything else, so its launch and rasterization overlap that kernel's tail; it lets the fused kernel launch only
after that wait.

Epoch tail (`DepTokenComm.run_epoch_tail`). The fused kernel ends without the NVLink drain barrier. Once every warp of
its cluster is done, each CTA counts itself on a rank-local counter and leaves. The CTA that counts last zeroes the
shared tail-reset space (written only by this rank's own receiver under the exchange above), raises this rank's arrival
target by the world size, and sends one arrival (a system fence, then one relaxed system-scope add per rank) into every
rank's arrival word, itself included; it then zeroes the local tail-reset space. Every reader of the pre-reduced plane
(the standalone top-k reduce, or the layer's deferred reduce) first waits, once per CTA, until its rank's arrivals reach
the target (`wait_epoch_arrivals`), so it reads the plane only after every peer has pushed its rows. A rank reaches
its next launch only after that reduce, so after every peer finished this launch. Both words are monotonic (compared as
a wrapping difference) and live in the shared workspace's zeroed prefix. The reduce order is unchanged.
"""

from __future__ import annotations

import types
from typing import Optional

import cuda.bindings.driver as cuda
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
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.iket_compat import iket
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.ptx_helpers import (
    nanosleep,
    red_add_relaxed_sys_s32,
    stg_b64,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.utils import ceil_div

from .plan import EXCHANGE_LL_VALID, exchange_v2_decline
from .ptx import ld_relaxed_sys_b64, stg_relaxed_sys_b64


@cute.jit
def wait_epoch_arrivals(arrival: cute.Pointer, thread_idx: Int32, sleep_ns: int = 20) -> None:
    """Block the CTA until `arrival[0] - arrival[1] >= 0` (a wrapping difference): every rank's arrivals have caught
    up with the target this rank's MegaMoE kernels raised. One thread polls with system-scope acquire loads; the CTA
    barrier then orders every thread's later reads after the arrivals. Call it after any grid-dependency wait: the
    target is written by an earlier kernel of the stream."""
    if thread_idx == Int32(0):
        target = cute.arch.load(arrival + 1, Int32, sem="relaxed", scope="gpu")
        while cute.arch.load(arrival, Int32, sem="acquire", scope="sys") - target < Int32(0):
            nanosleep(sleep_ns)
    cute.arch.sync_threads()


def _subclass_kernel(base_kernel):
    """A `@cute.kernel` of its own over the undecorated function behind `base_kernel`: same body, separate name
    options, so a subclass can name its launches without renaming the base class's kernel."""
    base = base_kernel.__wrapped__
    func = types.FunctionType(
        getattr(base, "_original_code", base.__code__),
        base.__globals__,
        base.__name__,
        base.__defaults__,
        base.__closure__,
    )
    func.__kwdefaults__ = base.__kwdefaults__
    func.__annotations__ = dict(base.__annotations__)
    func.__qualname__ = base.__qualname__
    func.__module__ = base.__module__
    func.__doc__ = base.__doc__
    return cute.kernel(func)


class DepMetadataPushRouter(_MetadataPushRouter):
    """`_MetadataPushRouter` with the one-handshake low-latency exchange and the programmatic-dependent launch where
    `exchange_v2` is set (module docstring); the inherited protocol otherwise."""

    # The stock router kernel body, which calls the overridden methods below; launched under this class's name.
    _router_kernel = _subclass_kernel(_MetadataPushRouter._router_kernel)

    v2_inbox_counts_region = "nvlink.token_comm.v2_inbox_counts"
    v2_inbox_region = "nvlink.token_comm.v2_inbox"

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
        # Peers write both; the receiver clears every word it consumed, so they read empty at every launch.
        workspace.register(
            self.v2_inbox_counts_region,
            cutlass.Int64,
            (self.world_size * self.experts_per_rank,),
            buffer_space="shared",
            byte_alignment=16,
            reset="zero_on_first_allocate",
        )
        workspace.register(
            self.v2_inbox_region,
            cutlass.Int64,
            (self.world_size * maximum_routed_tokens,),
            buffer_space="shared",
            byte_alignment=16,
            reset="zero_on_first_allocate",
        )

    def _prepare_router_gin_resources(self, gin_dev_comm, gin_window, shared_window_offset) -> None:
        # The kernel's first statement: under the exchange the router launched as a programmatic dependent waits here
        # for the kernel before it (the routes and every input of the fused kernel are complete after the wait), before
        # it lets the fused kernel launch.
        _MetadataPushRouter._prepare_router_gin_resources(
            self, gin_dev_comm, gin_window, shared_window_offset
        )
        if cutlass.const_expr(self.exchange_v2):
            cute.arch.griddepcontrol_wait()

    @cute.jit
    def launch_router(
        self,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        device_workspace: DeviceWorkspace,
        stream: cuda.CUstream,
        gin_dev_comm=None,
        gin_window=None,
        gin_shared_window_offset=None,
        activation: Optional[cute.Tensor] = None,
        activation_sf: Optional[cute.Tensor] = None,
        activation_scales: Optional[cute.Tensor] = None,
        adaptive_route: Optional[tuple] = None,
        tmp_buffer: Optional[cute.Pointer] = None,
    ) -> None:
        """The inherited launch; under the exchange as a programmatic dependent of the kernel before it."""
        if cutlass.const_expr(not self.exchange_v2):
            _MetadataPushRouter.launch_router(
                self,
                topk_indices,
                topk_scores,
                local_rank,
                local_workspace,
                shared_workspace,
                peer_rank_ptr_mapper_host,
                device_workspace,
                stream,
                gin_dev_comm,
                gin_window,
                gin_shared_window_offset,
                activation,
                activation_sf,
                activation_scales,
                adaptive_route,
                tmp_buffer,
            )
        else:
            # adaptive_route_experts, activation scales and GIN resources are declined by the exchange (plan), so
            # the kernel arguments they would carry are all None here.
            peer_rank_ptr_mapper = peer_rank_ptr_mapper_host.make_device_object()
            self._router_kernel(
                topk_indices,
                topk_scores,
                activation_scales,
                local_rank,
                local_workspace,
                shared_workspace,
                peer_rank_ptr_mapper,
                device_workspace,
                gin_dev_comm,
                gin_window,
                gin_shared_window_offset,
                activation,
                activation_sf,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                tmp_buffer,
            ).launch(
                grid=[self.router_grid_cta_count, 1, 1],
                block=[self.router_warps_per_cta * 32, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
                use_pdl=True,
            )

    @cute.jit
    def _router_single_cta(
        self, topk_indices: cute.Tensor, topk_scores: Optional[cute.Tensor], smem_base: cute.Pointer
    ) -> None:
        if cutlass.const_expr(not self.exchange_v2):
            _MetadataPushRouter._router_single_cta(self, topk_indices, topk_scores, smem_base)
        else:
            if self._router_linear_cta_idx == Int32(0):
                self._router_v2_sender(topk_indices, smem_base)
            elif self._router_linear_cta_idx == Int32(1):
                self._router_v2_receiver(smem_base)

    @cute.jit
    def _router_push_metadata(self, smem_base: cute.Pointer) -> None:
        # Under the exchange the receiver lays out its pool itself; there is nothing to push.
        if cutlass.const_expr(not self.exchange_v2):
            _MetadataPushRouter._router_push_metadata(self, smem_base)

    @cute.jit
    def _router_v2_sender(self, topk_indices: cute.Tensor, smem_base: cute.Pointer) -> None:
        """Every route from registers into its owner's inbox slot for this source, and this source's per-expert counts
        for each owner; every word with its valid bit, no fence and no flag."""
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

        iket.range_push("router.v2_histogram")
        expert_registers, _ = self._load_router_inputs(topk_indices, None)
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
        iket.range_pop()

        iket.range_push("router.v2_send")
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
                    count_address = (
                        counts_address
                        + self._peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
                        + Int64(local_rank * Int32(experts) + self._router_lane_idx) * Int64(8)
                    )
                    count = Int64(
                        histogram[destination_rank * Int32(experts) + self._router_lane_idx]
                    )
                    stg_relaxed_sys_b64(count_address, count | Int64(EXCHANGE_LL_VALID))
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
                route_address = (
                    inbox_address
                    + self._peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
                    + Int64(local_rank * Int32(slot) + position) * Int64(TokenSrcMetadata.nbytes)
                )
                stg_relaxed_sys_b64(route_address, metadata.pack() | Int64(EXCHANGE_LL_VALID))
        iket.range_pop()

    def _v2_round_source(self, warp_idx: Int32, source_round: int) -> Int32:
        """The source rank a receiver warp serves in `source_round` (trace time): the warp itself in round 0, then
        one `router_warps_per_cta` stride per further round (`plan.receiver_round_source`)."""
        if source_round == 0:
            return warp_idx
        return warp_idx + Int32(source_round * self.router_warps_per_cta)

    @cute.jit
    def _router_v2_receiver(self, smem_base: cute.Pointer) -> None:
        """Poll every count word, lay the pool out as the two-handshake protocol does, poll and copy the inbox records
        into the pool, clear every consumed word, and raise sizes_ready and metadata_ready under one fence."""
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

        iket.range_push("router.v2_receive_counts")
        counts_address = self._device_workspace.ptr(self.v2_inbox_counts_region).toint()
        count_round_count = ceil_div(self.world_size * experts, block_thread_count)
        for count_round in cutlass.range_constexpr(count_round_count):
            flat = Int32(count_round * block_thread_count) + self._router_thread_idx
            if flat < Int32(self.world_size * experts):
                # Wait for this launch's word, then leave the word empty for the next one.
                count_address = counts_address + Int64(flat) * Int64(8)
                count_word = ld_relaxed_sys_b64(count_address)
                while count_word >= Int64(0):
                    count_word = ld_relaxed_sys_b64(count_address)
                stg_b64(count_address, Int64(0))
                table[flat // Int32(experts), flat % Int32(experts)] = Int32(
                    count_word & Int64(0x7FFFFFFF)
                )
        # The first 32 * preload records of every source slot, read speculatively: a word read before it landed is
        # polled again below.
        inbox_address = self._device_workspace.ptr(self.v2_inbox_region).toint()
        source_round_count = ceil_div(self.world_size, self.router_warps_per_cta)
        values = cute.make_rmem_tensor((source_round_count * preload,), cutlass.Int64)
        for source_round in cutlass.range_constexpr(source_round_count):
            round_source = self._v2_round_source(warp_idx, source_round)
            if round_source < Int32(self.world_size):
                for k in cutlass.range_constexpr(preload):
                    if cutlass.const_expr((k + 1) * 32 <= slot):
                        values[source_round * preload + k] = ld_relaxed_sys_b64(
                            inbox_address
                            + Int64(round_source * Int32(slot) + Int32(k * 32) + lane_idx)
                            * Int64(8)
                        )
                    else:
                        if Int32(k * 32) + lane_idx < Int32(slot):
                            values[source_round * preload + k] = ld_relaxed_sys_b64(
                                inbox_address
                                + Int64(round_source * Int32(slot) + Int32(k * 32) + lane_idx)
                                * Int64(8)
                            )
        cute.arch.sync_threads()
        iket.range_pop()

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
        cute.arch.sync_threads()

        iket.range_push("router.v2_receive_routes")
        pool_address = self._device_workspace.ptr(self.token_src_metadata_region).toint()
        for source_round in cutlass.range_constexpr(source_round_count):
            round_source = self._v2_round_source(warp_idx, source_round)
            if round_source < Int32(self.world_size):
                source_total = table[round_source, Int32(3 * experts)]
                for k in cutlass.range_constexpr(preload):
                    route = Int32(k * 32) + lane_idx
                    if route < source_total:
                        route_address = inbox_address + Int64(
                            round_source * Int32(slot) + route
                        ) * Int64(8)
                        value = values[source_round * preload + k]
                        while value >= Int64(0):
                            value = ld_relaxed_sys_b64(route_address)
                        stg_b64(route_address, Int64(0))
                        values[source_round * preload + k] = value & Int64(~EXCHANGE_LL_VALID)
                        expert = Int32(0)
                        for probe in cutlass.range_constexpr(1, experts):
                            if table[round_source, Int32(2 * experts + probe)] <= route:
                                expert = Int32(probe)
                        destination = (
                            pool_base[expert]
                            + table[round_source, Int32(experts) + expert]
                            + route
                            - table[round_source, Int32(2 * experts) + expert]
                        )
                        stg_b64(
                            pool_address + Int64(destination) * Int64(TokenSrcMetadata.nbytes),
                            values[source_round * preload + k],
                        )
                rest_begin = Int32(preload * 32)
                if source_total > rest_begin:
                    rest_round_count = (source_total - rest_begin + Int32(31)) // Int32(32)
                    for rest_round in cutlass.range(rest_round_count, unroll=1):
                        route = rest_begin + Int32(rest_round) * Int32(32) + lane_idx
                        if route < source_total:
                            route_address = inbox_address + Int64(
                                round_source * Int32(slot) + route
                            ) * Int64(8)
                            value = ld_relaxed_sys_b64(route_address)
                            while value >= Int64(0):
                                value = ld_relaxed_sys_b64(route_address)
                            stg_b64(route_address, Int64(0))
                            value = value & Int64(~EXCHANGE_LL_VALID)
                            expert = Int32(0)
                            for probe in cutlass.range_constexpr(1, experts):
                                if table[round_source, Int32(2 * experts + probe)] <= route:
                                    expert = Int32(probe)
                            destination = (
                                pool_base[expert]
                                + table[round_source, Int32(experts) + expert]
                                + route
                                - table[round_source, Int32(2 * experts) + expert]
                            )
                            stg_b64(
                                pool_address + Int64(destination) * Int64(TokenSrcMetadata.nbytes),
                                value,
                            )
        cute.arch.sync_threads()
        iket.range_pop()
        if self._router_thread_idx == Int32(0):
            # Sizes and pool under the one fence.
            cute.arch.fence_acq_rel_gpu()
            cute.arch.atomic_add(
                self._device_workspace.ptr(self.sizes_ready_region),
                Int32(self.ranks_per_node),
                sem="release",
                scope="gpu",
            )
            cute.arch.atomic_add(
                self._device_workspace.ptr(self.metadata_ready_region),
                Int32(self.metadata_ready_target),
                sem="release",
                scope="gpu",
            )
        cute.arch.sync_threads()


DepMetadataPushRouter._router_kernel.set_name_prefix(
    DepMetadataPushRouter.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class DepTokenComm(TokenCommNonDeterministic):
    """`TokenCommNonDeterministic` whose launches end with the epoch tail where `epoch_tail` is set (module
    docstring)."""

    epoch_cta_count_region = "nvlink.token_comm.epoch_cta_count"
    epoch_arrival_region = "nvlink.token_comm.epoch_arrival"
    # The MegaMoE kernel's FC1-done counters, one per (token block, FC2 k-tile) (`fc12.DepFc12Extension`). The
    # kernel sets the count before its workspace is built; they are registered here, with this component's regions,
    # because the stock workspace build gives the kernel no other point to add a region.
    fc1_kslice_done_counter_region = "blackwell.mega_moe.fc1_kslice_done_counter"
    fc1_kslice_done_counter_count: int = 0

    epoch_tail: bool = False
    epoch_tail_decline_reason: Optional[str] = None

    def adopt_epoch_tail(self, exchange_v2: bool) -> bool:
        """Decide whether this component ends with the epoch tail; returns the decision. It needs the exchange above
        (no peer writes this rank's shared tail-reset space) and a separate BF16 top-k reduce (the reader that waits
        for the arrivals). The workspace's tail parity is off with it: the last CTA zeroes the tail-reset space
        itself."""
        if not exchange_v2:
            self.epoch_tail_decline_reason = "the routing exchange is the two-handshake protocol"
        elif self.reduce_topk_in_kernel:
            self.epoch_tail_decline_reason = "the top-k reduce runs in the kernel"
        elif self.combine_format.is_quantized:
            self.epoch_tail_decline_reason = "the combine is quantized"
        else:
            self.epoch_tail_decline_reason = None
        self.epoch_tail = self.epoch_tail_decline_reason is None
        if self.epoch_tail:
            self.tail_parity = False
            self.use_local_tail_parity = False
        return self.epoch_tail

    def _register_main_workspace(self, workspace: DeviceWorkspace) -> None:
        TokenCommNonDeterministic._register_main_workspace(self, workspace)
        if self.fc1_kslice_done_counter_count:
            workspace.register(
                self.fc1_kslice_done_counter_region,
                cutlass.Int32,
                (self.fc1_kslice_done_counter_count,),
                buffer_space="local",
                byte_alignment=16,
                reset="tail_reset",
            )
        if not self.epoch_tail:
            return
        workspace.register(
            self.epoch_cta_count_region,
            cutlass.Int32,
            (1,),
            buffer_space="local",
            reset="tail_reset",
        )
        # [0]: arrivals (every rank adds one per launch), [1]: target (this rank adds the world size per launch).
        workspace.register(
            self.epoch_arrival_region,
            cutlass.Int32,
            (2,),
            buffer_space="shared",
            reset="zero_on_first_allocate",
        )

    @cute.jit
    def run_epoch_tail(self, lane_idx: Int32) -> None:
        """Run by one warp of every CTA between its arrive on the end-of-kernel cluster barrier and the wait, after
        the finalize barrier that orders the CTA's stores and pulls before it. Counts the CTA; the last CTA of the grid
        zeroes the shared tail space, sends one arrival to every rank and zeroes the local tail space. The counting
        lane loads this rank's arrival target before its count, so the last CTA raises it without a dependent load
        after the count: only the last CTA of a launch on this rank writes the target, and the previous launch
        completed before this one, so the early load reads the same value as a late one."""
        iket.range_push("tail.epoch")
        arrival = self._device_workspace.ptr(self.epoch_arrival_region)
        counted = Int32(0)
        preloaded_target = Int32(0)
        if lane_idx == Int32(0):
            preloaded_target = cute.arch.load(arrival + 1, Int32, sem="relaxed", scope="gpu")
            # acq_rel: releases this CTA's work (ordered before it by the cluster barrier) and, in the last CTA,
            # acquires every other CTA's.
            counted = cute.arch.atomic_add(
                self._device_workspace.ptr(self.epoch_cta_count_region),
                Int32(1),
                sem="acq_rel",
                scope="gpu",
            )
        counted = cute.arch.shuffle_sync(counted, Int32(0))
        if counted == Int32(self.promised_launchable_sm_count - 1):
            cute.arch.sync_warp()
            self._device_workspace.reset_tail_space("shared", lane_idx, 32)
            if lane_idx == Int32(0):
                cute.arch.store(
                    arrival + 1,
                    preloaded_target + Int32(self.world_size),
                    sem="relaxed",
                    scope="gpu",
                )
            cute.arch.sync_warp()
            # As the drain barrier's signal: a system fence, then relaxed system-scope adds.
            cute.arch.fence_acq_rel_sys()
            cute.arch.sync_warp()
            arrival_address = arrival.toint()
            rank_round_count = ceil_div(self.world_size, 32)
            for rank_round in cutlass.range_constexpr(rank_round_count):
                destination_rank = Int32(rank_round * 32) + lane_idx
                if destination_rank < Int32(self.world_size):
                    red_add_relaxed_sys_s32(
                        self._token_comm_args.peer_rank_ptr_mapper.map(
                            arrival_address, destination_rank, Int64(0)
                        ),
                        Int32(1),
                    )
            self._device_workspace.reset_tail_space("local", lane_idx, 32)
        iket.range_pop()


def adopt_components(token_comm) -> Optional[DepTokenComm]:
    """Run `token_comm` as `DepTokenComm` and its router as `DepMetadataPushRouter` (the same objects, their
    classes swapped), and decide the exchange and the epoch tail; call before either registers its workspace. Returns
    the component, or None for a component that is not the stock NVLink-domain one (the one-round, dedup and internode
    components keep theirs)."""
    if type(token_comm) is not TokenCommNonDeterministic:
        return None
    router = token_comm._router
    if type(router) is not _MetadataPushRouter:
        return None
    router.__class__ = DepMetadataPushRouter
    token_comm.__class__ = DepTokenComm
    exchange_v2 = router.adopt_exchange_v2()
    token_comm.adopt_epoch_tail(exchange_v2)
    return token_comm
