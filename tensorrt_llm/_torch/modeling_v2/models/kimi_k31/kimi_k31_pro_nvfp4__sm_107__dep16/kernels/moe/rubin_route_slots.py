# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 dep16 routing that writes slot ids: the family's multi-CTA top-16 (``K3RouteWideKernel``, ``256 < M``)
whose picks go through a layer's adaptive EPLB route table and are counted into its statistics, once per pick.

Under adaptive EPLB the MegaMoE launch otherwise takes expert ids and its generation-phase token comm maps them:
each of its exchange CTAs (one per peer) and its pushers map the whole top-k plane, and the exchange, which needs no
routing without a balancer, waits for that map. Mapping here, where each pick is produced, leaves the token comm
the slot ids it reads without a balancer (the kernel without the adaptive route), as DeepSeek-V4's fused
route+quant does for its static placements. The map and the count are the dispatch routers' (``AdaptiveRouteMixin``:
the copy of a pick of expert ``e`` in token row ``t`` on EP rank ``r`` is chosen by the point
``e * K_EXPERT + r * K_RANK + t * K_TOKEN``; the picks of the rows below the live-row word's count are counted while
the recording flag is set; CTA 0 adds the forward on its first call), so slots and statistics equal the router's.

The cluster kernel (``M <= 256``) has no slot map: those launches keep the router's map.
"""

from __future__ import annotations

import functools
import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Int32, Int64

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.adaptive_route import (
    AdaptiveRouteMixin,
)

from ....kernels.moe.rubin_fused_router import (
    NUM_EXPERTS,
    TOP_K,
    _st_global_b32,
    _st_global_f32,
    _sts_v4_f32,
)
from ....kernels.moe.rubin_route_tail import (
    _CAND_BYTES,
    _WIDE_BIAS_WORDS,
    MAX_M,
    WIDE_MAX_M,
    K3RouteWideKernel,
    _griddepcontrol_launch_dependents,
    _griddepcontrol_wait,
    _ld_nc_v4_f32,
)


class K3RouteWideAdaptiveKernel(AdaptiveRouteMixin, K3RouteWideKernel):
    """:class:`K3RouteWideKernel` that writes SLOT ids: every pick of expert ``e`` in token row ``t`` goes through
    the layer's adaptive EPLB route table (``AdaptiveRouteMixin._adaptive_pick``: copy chosen by the point
    ``e * K_EXPERT + ep_rank * K_RANK + t * K_TOKEN``, the dispatch routers' rule) and, while recording, is
    counted into the layer's statistics row; CTA 0 adds the forward on the forward's first call.

    The same map and count as the generation-phase token comm's adaptive route (``token_comm_gen_specialized``
    ``_routed_slot``), done once per pick here instead of in each of the token comm's exchange CTAs, so the
    MegaMoE launch that follows takes slot ids and runs its kernel without the adaptive route (no routing
    dependency before its exchange). The weights are written as by the base kernel.

    Args:
        num_slots: Slots of the layer (all ranks), the range of the slot ids written.
    """

    def __init__(self, num_slots: int):
        super().__init__()
        self.adaptive_route_experts = NUM_EXPERTS
        self.expert_count = int(num_slots)
        self.adaptive_stages_shares = False

    @cute.jit
    def __call__(
        self,
        m: Int32,
        logits_addr: Int64,
        bias_addr: Int64,
        ids_addr: Int64,
        vals_addr: Int64,
        scale_bits: Int64,
        tables: Int64,
        stats: Int64,
        forwards: Int64,
        stats_enabled: Int64,
        live_word: Int64,
        stats_tokens: Int32,
        stats_first: Int32,
        ep_rank: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            scratch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.topk_words], 16]

        self.shared_storage = SharedStorage

        num_ctas = (m + (self.tokens - 1)) // self.tokens
        self.kernel(
            m,
            logits_addr,
            bias_addr,
            ids_addr,
            vals_addr,
            scale_bits,
            tables,
            stats,
            forwards,
            stats_enabled,
            live_word,
            stats_tokens,
            stats_first,
            ep_rank,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        m: Int32,
        logits_addr: Int64,
        bias_addr: Int64,
        ids_addr: Int64,
        vals_addr: Int64,
        scale_bits: Int64,
        tables: Int64,
        stats: Int64,
        forwards: Int64,
        stats_enabled: Int64,
        live_word: Int64,
        stats_tokens: Int32,
        stats_first: Int32,
        ep_rank: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        bias_smem = storage.scratch.data_ptr().toint()
        cand_all = bias_smem + _WIDE_BIAS_WORDS * 4
        top_all = cand_all + self.cand_words * 4
        xchg_all = top_all + self.teams * TOP_K * 8
        team = warp // self.team_warps
        team_warp = warp - team * self.team_warps
        cand_smem = cand_all + team * (self.team_warps * self.region_slots * _CAND_BYTES)
        top_smem = top_all + team * (TOP_K * 8)
        xchg_smem = xchg_all + team * 64

        t_begin = cta * self.tokens
        t_end = t_begin + self.tokens
        if t_end > m:
            t_end = m

        for e4 in cutlass.range(tidx, NUM_EXPERTS // 4, self.threads, unroll=1):
            v = _ld_nc_v4_f32(bias_addr + Int64(e4 * 16))
            _sts_v4_f32(bias_smem + e4 * 16, v[0], v[1], v[2], v[3])
        _griddepcontrol_wait()
        cute.arch.barrier()
        # After the wait: the live-row word and the recording flag are read as the previous grids left them.
        adaptive = (tables, stats, forwards, stats_enabled, live_word, stats_tokens, stats_first)
        counted_rows = self._adaptive_counted_rows(adaptive, cta, tidx)

        for token in cutlass.range(t_begin + team, t_end, self.teams, unroll=1):
            expert, weight = self.select_token(
                token,
                team,
                team_warp,
                lane,
                logits_addr,
                bias_smem,
                scale_bits,
                cand_smem,
                top_smem,
                xchg_smem,
            )
            if team_warp == 0:
                if lane < TOP_K:
                    out = (token * TOP_K + lane) * 4
                    slot = self._adaptive_pick(adaptive, counted_rows, expert, token, ep_rank)
                    _st_global_b32(ids_addr + Int64(out), slot)
                    _st_global_f32(vals_addr + Int64(out), weight)
        _griddepcontrol_launch_dependents()


@functools.cache
def _compiled_wide_adaptive(num_slots: int):
    dummy = Int64(1 << 20)
    return cute.compile(
        K3RouteWideAdaptiveKernel(num_slots),
        Int32(MAX_M + 1),
        *([dummy] * 4),
        Int64(0),
        *([dummy] * 5),
        Int32(0),
        Int32(0),
        Int32(0),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def run_k3_route_wide_adaptive(
    logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    routed_scaling_factor: float,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    route,
) -> None:
    """:func:`run_k3_route_wide` whose ``topk_ids`` receive SLOT ids through the adaptive EPLB route of
    ``route`` (``adaptive_eplb.RouteSlotMap``: tables, stats, forwards, stats_enabled, live_word, stats_tokens,
    stats_first, ep_rank, num_slots), which also counts the picks of the live rows into the layer's
    statistics while recording (inputs are not re-validated; ``256 < M`` is the caller's: smaller launches
    take the cluster kernel, which has no slot map)."""
    m = logits.shape[0]
    if not MAX_M < m <= WIDE_MAX_M:
        raise ValueError(
            f"num_tokens={m} must be in ({MAX_M}, {WIDE_MAX_M}] for the slot-mapping launch"
        )
    scale_bits = struct.unpack("<q", struct.pack("<d", float(routed_scaling_factor)))[0]
    _compiled_wide_adaptive(int(route.num_slots))(
        Int32(m),
        Int64(logits.data_ptr()),
        Int64(e_score_correction_bias.data_ptr()),
        Int64(topk_ids.data_ptr()),
        Int64(topk_weights.data_ptr()),
        Int64(scale_bits),
        Int64(route.tables.data_ptr()),
        Int64(route.stats.data_ptr()),
        Int64(route.forwards.data_ptr()),
        Int64(route.stats_enabled.data_ptr()),
        Int64(route.live_word.data_ptr()),
        Int32(route.stats_tokens),
        Int32(1 if route.stats_first else 0),
        Int32(route.ep_rank),
        cuda.CUstream(torch.cuda.current_stream(logits.device).cuda_stream),
    )


__all__ = ["K3RouteWideAdaptiveKernel", "run_k3_route_wide_adaptive"]
