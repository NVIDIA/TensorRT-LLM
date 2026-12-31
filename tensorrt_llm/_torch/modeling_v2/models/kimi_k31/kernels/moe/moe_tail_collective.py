# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Vendored from vLLM (Apache-2.0), with TensorRT-LLM changes:
# https://github.com/vllm-project/vllm/blob/8c1557a79c539ffe82d004d2a0c8d7b5e71159ce/vllm/models/kimi_k3/nvidia/ops/cute_dsl/latent_moe_tail/allreduce_rmsnorm_reduce_scatter_early_exit.py
# Specialized from FlashInfer's oneshotAllreduceFusionKernel.
# FlashInfer source (Apache-2.0; upstream notice: Copyright (c) 2022-2024, NVIDIA CORPORATION.):
# https://github.com/flashinfer-ai/flashinfer/blob/4eece64428d2f15b3357c9a9add1b851c83185b2/include/flashinfer/comm/trtllm_mnnvl_allreduce.cuh

"""Routed AllReduce/RMSNorm with CTA-specialized ReduceScatter early exit."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, vector
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm.lamport_ar import (
    mbarrier_test_wait_acquire_cluster,
)

from .moe_tail_mnnvl_norm import MnnvlNormPlan, butterfly_padded, row_square_sum, square_sum_slot
from .moe_tail_primitives import (
    NUM_LAMPORT_BUFFERS,
    PACKED_BYTES,
    VEC_BF16,
    UnfinalizedRoutedOutput,
    bf16x8_to_packed_u32x4,
    finalize_prerouted_top16_bf16,
    finalize_top16_bf16,
    fragment_is_dirty,
    load_global_u32x4,
    load_shared_f32x2,
    load_shared_f32x4,
    map_shared_to_peer,
    packed_u32x4_to_bf16x8,
    sanitize_negative_zero,
    stmc_bf16x8,
    store_global_u32x4,
    store_lamport_sentinel_128,
    store_shared_cluster_f32,
    to_cute,
    to_cute_dynamic_m,
    warp_sum_specialized,
)
from .moe_tail_routed_output import PreroutedFC2Output

_SEVEN_CTA_MAX_M = 4
#: Opt-out environment toggle for releasing dependent grids immediately after ``griddepcontrol.wait``
#: in the one-shot collective (default enabled).
_ENV_MOE_TAIL_EARLY_PDL = "TRTLLM_K31_MOE_TAIL_EARLY_PDL"


def moe_tail_early_pdl_enabled() -> bool:
    """Whether the one-shot tail collective releases dependent grids right after griddepcontrol.wait."""
    return os.environ.get(_ENV_MOE_TAIL_EARLY_PDL, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


@dsl_user_op
def _mbar_init(addr: Int32, count: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        f"mbarrier.init.shared::cta.b64 [$0], {count};",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_expect_tx(addr: Int32, nbytes: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], {nbytes};",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_async_f32_cluster(
    local_addr: Int32, peer: Int32, local_mbar: Int32, val: Float32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(local_addr).ir_value(loc=loc, ip=ip),
            Int32(peer).ir_value(loc=loc, ip=ip),
            Int32(local_mbar).ir_value(loc=loc, ip=ip),
            Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "{\n.reg .b32 ra, rm;\nmapa.shared::cluster.u32 ra, $0, $1;\n"
        "mapa.shared::cluster.u32 rm, $2, $1;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], $3, [rm];\n}",
        "r,r,r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_v4_u32_addr(addr: Int64, *, loc=None, ip=None):
    """Side-effecting 16-byte global load (prevents hoisting/sinking across griddepcontrol.wait)."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_v4_u32_ssa(addr: Int64, *, loc=None, ip=None):
    """Side-effecting 16-byte global load as a 4-word Uint32 TensorSSA (for preloading gamma)."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    packed = vector.from_elements(
        ir.VectorType.get([4], T.i32(), loc=loc),
        [llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip) for i in range(4)],
        loc=loc,
        ip=ip,
    )
    return cute.TensorSSA(packed, 4, Uint32)


@dsl_user_op
def _atom_add_acq_rel_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    """GPU-scoped acquire-release atomic add returning the previous counter value."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_v4_u32_addr(
    addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
            v2.ir_value(loc=loc, ip=ip),
            v3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _rank_sum_lowreg(accum: cute.Tensor, rank_words: cute.Tensor, tp_size: int, chunk: int) -> None:
    """Bit-identical to ``moe_tail_mnnvl_norm.rank_sum``, unpacking one rank at a time."""
    for base in cutlass.range_constexpr(0, tp_size, chunk):
        part = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
        for element in cutlass.range_constexpr(VEC_BF16):
            part[element] = Float32(0.0)
        for rk in cutlass.range_constexpr(base, min(base + chunk, tp_size)):
            vals = packed_u32x4_to_bf16x8(rank_words[rk, None].load()).to(Float32)
            for element in cutlass.range_constexpr(VEC_BF16):
                part[element] = part[element] + vals[element]
        if cutlass.const_expr(base == 0):
            for element in cutlass.range_constexpr(VEC_BF16):
                accum[element] = part[element]
        else:
            for element in cutlass.range_constexpr(VEC_BF16):
                accum[element] = accum[element] + part[element]


def _mapping(
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
) -> tuple[int, int, int]:
    shard_dim = hidden_dim // tp_size
    cluster_ctas = latent_dim // shard_dim
    threads = shard_dim // VEC_BF16
    # A routed CTA covers whole shards and at least two warps of 8-element vectors
    # (TP16: 448-column shards, two per CTA; TP32: 224-column shards, four per CTA),
    # matching the 4-CTA x 112-thread MNNVL RMSNorm geometry and keeping cluster width <= 4.
    while threads < 64 and cluster_ctas % 2 == 0:
        cluster_ctas //= 2
        threads *= 2
    return shard_dim, cluster_ctas, threads


def validate_shape(*, tp_size: int, latent_dim: int, hidden_dim: int) -> None:
    """Validate constraints imposed by the fused collective mapping."""
    if tp_size <= 0 or latent_dim <= 0 or hidden_dim <= 0:
        raise ValueError("collective dimensions must be positive")
    if hidden_dim % tp_size:
        raise ValueError("hidden_dim must be divisible by tp_size")
    shard, cluster, threads = _mapping(tp_size, latent_dim, hidden_dim)
    if shard % VEC_BF16:
        raise ValueError("hidden_dim / tp_size must be divisible by 8")
    if latent_dim % (cluster * threads * VEC_BF16) or latent_dim % shard:
        raise ValueError("latent_dim must be an integer multiple of shard_dim")
    if cluster > 16 or cluster & (cluster - 1):
        raise ValueError("collective cluster width must be a power of two <= 16")
    if tp_size % cluster:
        raise ValueError("tp_size must be divisible by collective cluster width")
    if not 32 <= threads <= 1024:
        raise ValueError("collective threads per CTA must be in [32, 1024]")
    if threads < cluster:
        raise ValueError("collective threads must cover every cluster CTA")


_BOTH_ROLES = 0
_ROUTED_ONLY = 1
_SHARED_ONLY = 2
_PREROUTED_VERIFY = 3
_PREROUTED_BOTH = 4


def _supports_prerouted_verify(tp_size: int, hidden_dim: int, plan: MnnvlNormPlan | None) -> bool:
    return (
        tp_size in (8, 16)
        and hidden_dim == 7168
        and plan is not None
        and plan.dim == 3584
        and plan.oneshot_max_rows >= 8
        and plan.oneshot_rank_chunk == 8
        and len(plan.geometries) == 1
        and plan.geometries[0][0] >= (24 if tp_size == 8 else 8)
        and plan.geometries[0][1:] == (112, 4)
        and (tp_size == 16 or plan.twoshot_rank_chunk == 8)
        and moe_tail_early_pdl_enabled()
    )


def _use_prerouted_verify(
    source: UnfinalizedRoutedOutput | torch.Tensor,
    shared_rows: int,
    tp_size: int,
    hidden_dim: int,
    plan: MnnvlNormPlan | None,
) -> bool:
    """Only a marked FC2 output can supply the row map and weights before the grid wait."""
    return (
        isinstance(source, PreroutedFC2Output)
        and (shared_rows in (24, 30) if tp_size == 8 else shared_rows == 8)
        and source.expanded_idx_to_permuted_idx.shape == (shared_rows, 16)
        and source.expert_weights.shape == (shared_rows, 16)
        and plan is not None
        and _supports_prerouted_verify(tp_size, hidden_dim, plan)
        and shared_rows <= plan.geometries[0][0]
    )


@cute.jit
def _load_top16_routes(indices: cute.Tensor, weights: cute.Tensor, token: Int32):
    idx = Int64((indices.iterator + Int64(token) * 16).toint())
    wt = Int64((weights.iterator + Int64(token) * 16).toint())
    return (
        _ld_v4_u32_ssa(idx),
        _ld_v4_u32_ssa(idx + Int64(16)),
        _ld_v4_u32_ssa(idx + Int64(32)),
        _ld_v4_u32_ssa(idx + Int64(48)),
        _ld_v4_u32_ssa(wt),
        _ld_v4_u32_ssa(wt + Int64(16)),
    )


class AllReduceRMSNormWithReduceScatterEarlyExit:
    """One routed role plus one compact ReduceScatter role."""

    def __init__(
        self,
        *,
        rank: int,
        tp_size: int,
        latent_dim: int,
        hidden_dim: int,
        max_m: int,
        top_k: int = 0,
        norm_plan: MnnvlNormPlan | None = None,
        early_pdl: bool = True,
        role_mode: int = _BOTH_ROLES,
    ):
        validate_shape(
            tp_size=tp_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
        )
        if not 0 <= rank < tp_size:
            raise ValueError(f"rank must be in [0,{tp_size}), got {rank}")
        if top_k not in (0, 16) or (top_k and latent_dim != 3584):
            raise ValueError("the top-k finalize sums 16 routes of a 3584-wide latent")
        self.rank = rank
        self.tp_size = tp_size
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.early_pdl = bool(early_pdl)
        self.shard_dim, mapped_cluster, mapped_threads = _mapping(tp_size, latent_dim, hidden_dim)
        # Match the two-CTA MNNVL reduction above the four-CTA row limit.
        # Each CTA then covers four complete 448-element shared shards.
        if (
            (tp_size, latent_dim, hidden_dim) == (16, 3584, 7168)
            and norm_plan is not None
            and norm_plan.geometries[0][1:] == (224, 2)
        ):
            mapped_cluster, mapped_threads = 2, 224
        seven_cta_geometry = max_m <= _SEVEN_CTA_MAX_M and (
            (tp_size, latent_dim, hidden_dim) == (8, 3584, 7168)
        )
        self.seven_cta_geometry = seven_cta_geometry
        self.single_token_geometry = seven_cta_geometry and max_m == 1
        if seven_cta_geometry:
            self.cluster_ctas = 7
            self.threads = 64
        else:
            self.cluster_ctas = mapped_cluster
            self.threads = mapped_threads
        self.shard_vectors = self.shard_dim // VEC_BF16
        self.shared_subgroups = (
            self.threads // self.shard_vectors
            if self.threads >= self.shard_vectors and self.threads % self.shard_vectors == 0
            else 1
        )
        self.shared_roles = 1
        self.shared_destination_stride = (
            self.shared_roles * self.cluster_ctas * self.shared_subgroups
        )
        self.shared_destinations_per_cta = (
            self.tp_size + self.shared_destination_stride - 1
        ) // self.shared_destination_stride
        self.role_mode = role_mode
        self.prerouted_verify = role_mode in (_PREROUTED_VERIFY, _PREROUTED_BOTH)
        self.roles = (
            1 + self.shared_roles
            if role_mode in (_BOTH_ROLES, _PREROUTED_BOTH)
            else self.shared_roles
            if role_mode == _SHARED_ONLY
            else 1
        )
        self.warps = (self.threads + 31) // 32
        self.last_warp_lanes = self.threads - (self.warps - 1) * 32
        self.last_warp_mask = (1 << self.last_warp_lanes) - 1
        # One token per CTA: the routed role releases the dependent grid after the publish loop
        # (its last read of the caller's inputs) and the reduce takes the published fragment from
        # registers.
        self.token_ctas = max_m
        self.top_k = top_k
        # With a plan, the routed rank sum and RMSNorm reproduce the MNNVL all-reduce RMSNorm
        # fusion bit for bit (see ``mnnvl_norm``): one MNNVL row layout must cover 1..max_m.
        self.norm_plan = norm_plan
        self.norm_matches_cluster = False
        if norm_plan is not None:
            if len(norm_plan.geometries) != 1:
                raise ValueError("the MNNVL norm numerics need one row layout")
            _, self.norm_block, self.norm_cluster = norm_plan.geometries[0]
            self.norm_slots = norm_plan.slots
            self.norm_pad_lanes = (-self.norm_block) % 32
            # When the routed cluster geometry matches the MNNVL row layout and the partial last
            # warp is a power of two (e.g. 112 threads x 4 CTAs), each CTA reduces its own warps
            # locally and broadcasts one FP32 CTA sum per peer instead of staging every thread sum.
            self.norm_matches_cluster = (
                self.threads == self.norm_block
                and self.cluster_ctas == self.norm_cluster
                and (self.last_warp_lanes & (self.last_warp_lanes - 1)) == 0
            )

    @cute.jit
    def __call__(
        self,
        latent_source: cute.Tensor,
        gamma: cute.Tensor,
        latent_output: cute.Tensor,
        routed_workspace: cute.Tensor,
        latent_flags: cute.Tensor,
        latent_multicast_ptr: Int64,
        shared_source: cute.Tensor,
        shared_output: cute.Tensor,
        shared_workspace: cute.Tensor,
        shared_flags: cute.Tensor,
        shared_peer_ptrs: cute.Tensor,
        m: Int32,
        epsilon: Float32,
        stream: cuda.CUstream,
        expert_weights: cute.Tensor,
        expanded_idx_to_permuted_idx: cute.Tensor,
    ):
        grid_x = cutlass.min(m, Int32(self.token_ctas))
        if cutlass.const_expr(self.norm_matches_cluster):
            # 16B-aligned per-CTA + local warp sums, followed by two 8B mbarriers.
            smem_bytes = ((2 * self.cluster_ctas + self.warps) * 4 + 15) // 16 * 16 + 16
        elif cutlass.const_expr(self.norm_plan is not None):
            smem_bytes = (2 * self.norm_slots + 2) * 4
        else:
            smem_bytes = (2 * self.cluster_ctas * self.warps) * 4
        self.kernel(
            latent_source,
            gamma,
            latent_output,
            routed_workspace,
            latent_flags,
            latent_multicast_ptr,
            shared_source,
            shared_output,
            shared_workspace,
            shared_flags,
            shared_peer_ptrs,
            m,
            epsilon,
            expert_weights,
            expanded_idx_to_permuted_idx,
        ).launch(
            grid=(grid_x, self.cluster_ctas, self.roles),
            block=(self.threads, 1, 1),
            cluster=(1, self.cluster_ctas, 1),
            smem=smem_bytes,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        latent_source: cute.Tensor,
        gamma: cute.Tensor,
        latent_output: cute.Tensor,
        routed_workspace: cute.Tensor,
        latent_flags: cute.Tensor,
        latent_multicast_ptr: Int64,
        shared_source: cute.Tensor,
        shared_output: cute.Tensor,
        shared_workspace: cute.Tensor,
        shared_flags: cute.Tensor,
        shared_peer_ptrs: cute.Tensor,
        m: Int32,
        epsilon: Float32,
        expert_weights: cute.Tensor,
        expanded_idx_to_permuted_idx: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        token_cta, cta_y, role = cute.arch.block_idx()
        cluster_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())

        if cutlass.const_expr(self.role_mode == _SHARED_ONLY):
            role = role + Int32(1)
        elif cutlass.const_expr(self.role_mode == _PREROUTED_VERIFY):
            role = Int32(0)
        if role == 0:
            self._routed_role(
                latent_source,
                gamma,
                latent_output,
                routed_workspace,
                latent_flags,
                latent_multicast_ptr,
                m,
                epsilon,
                token_cta,
                cta_y,
                cluster_rank,
                tidx,
                expert_weights,
                expanded_idx_to_permuted_idx,
            )
        else:
            self._shared_role(
                shared_source,
                shared_output,
                shared_workspace,
                shared_flags,
                shared_peer_ptrs,
                m,
                token_cta,
                role,
                cluster_rank,
                tidx,
            )

    @cute.jit
    def _routed_fragment(
        self,
        latent_source: cute.Tensor,
        token: Int32,
        packed_idx: Int32,
        expert_weights: cute.Tensor,
        expanded_idx_to_permuted_idx: cute.Tensor,
    ):
        """This rank's sanitized 8-wide BF16 fragment of the routed latent row."""
        local_packed = None
        if cutlass.const_expr(self.top_k > 0):
            gemm2_vector = cute.make_ptr(
                BFloat16,
                (latent_source.iterator + Int64(packed_idx) * VEC_BF16).llvm_ptr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            route_indices = cute.make_ptr(
                Int32,
                (expanded_idx_to_permuted_idx.iterator + Int64(token) * self.top_k).llvm_ptr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            route_weights = cute.make_ptr(
                BFloat16,
                (expert_weights.iterator + Int64(token) * self.top_k).llvm_ptr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            local_packed = sanitize_negative_zero(
                finalize_top16_bf16(gemm2_vector, route_indices, route_weights)
            )
        else:
            local_ptr = cute.make_ptr(
                BFloat16,
                (
                    latent_source.iterator
                    + Int64(token) * self.latent_dim
                    + Int64(packed_idx) * VEC_BF16
                ).llvm_ptr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            local_packed = sanitize_negative_zero(load_global_u32x4(local_ptr, volatile=False))
        return local_packed

    @cute.jit
    def _publish_routed(
        self,
        local_packed,
        owned_words,
        latent_multicast_ptr,
        current_index,
        bytes_per_buffer,
        token,
        packed_idx,
    ):
        for word in cutlass.range_constexpr(4):
            owned_words[word] = local_packed[word]
        multicast_offset = (
            Int64(current_index) * Int64(bytes_per_buffer)
            + (
                (Int64(token) * self.tp_size + self.rank) * self.latent_dim
                + Int64(packed_idx) * VEC_BF16
            )
            * 2
        )
        stmc_bf16x8(latent_multicast_ptr + multicast_offset, local_packed)

    @cute.jit
    def _routed_role(
        self,
        latent_source: cute.Tensor,
        gamma: cute.Tensor,
        latent_output: cute.Tensor,
        routed_workspace: cute.Tensor,
        latent_flags: cute.Tensor,
        latent_multicast_ptr: Int64,
        m: Int32,
        epsilon: Float32,
        token_cta: Int32,
        cta_y: Int32,
        cluster_rank: Int32,
        tidx: Int32,
        expert_weights: cute.Tensor,
        expanded_idx_to_permuted_idx: cute.Tensor,
    ):
        """Routed one-shot AllReduce + RMSNorm.

        Each CTA owns one token: it publishes its fragment, keeps it in registers
        for the reduce and releases the dependent grid before waiting for the
        other ranks. The flags are read once; the flip waits until every routed
        CTA has read them.
        """
        packed_idx = cluster_rank * self.threads + tidx
        smem = cutlass.utils.SmemAllocator()
        mbar_smem = None
        if cutlass.const_expr(self.norm_matches_cluster):
            # Double-buffered per-CTA sums [0 .. 2*cluster_ctas), then local warp sums,
            # followed by two mbarriers for 1-way st.async cluster RMSNorm.
            cluster_sums = smem.allocate_tensor(
                Float32,
                cute.make_layout((2 * self.cluster_ctas + self.warps,)),
                byte_alignment=16,
            )
            mbar_smem = smem.allocate_tensor(
                cutlass.Int64, cute.make_layout((2,)), byte_alignment=16
            )
            if tidx == Int32(0):
                _mbar_init(mbar_smem.iterator.toint(), 1)
                _mbar_expect_tx(mbar_smem.iterator.toint(), self.cluster_ctas * 4)
                _mbar_init((mbar_smem.iterator + 1).toint(), 1)
                _mbar_expect_tx((mbar_smem.iterator + 1).toint(), self.cluster_ctas * 4)
            prims.fence_mbarrier_init()
        elif cutlass.const_expr(self.norm_plan is not None):
            # Both halves' staged thread sums, then each half's row sum (shared by a partial warp).
            cluster_sums = smem.allocate_tensor(
                Float32, cute.make_layout((2 * self.norm_slots + 2,)), byte_alignment=16
            )
            # Lanes past the MNNVL layout's partial last warp count as zero; no CTA stages there.
            if cutlass.const_expr(self.norm_pad_lanes > 0):
                warps = (self.norm_block + 31) // 32
                pads = 2 * self.norm_cluster * self.norm_pad_lanes
                pad = tidx
                while pad < pads:
                    cta = (pad // self.norm_pad_lanes) % self.norm_cluster
                    half = pad // (self.norm_cluster * self.norm_pad_lanes)
                    cluster_sums[
                        half * self.norm_slots
                        + (cta * warps + warps - 1) * 32
                        + (32 - self.norm_pad_lanes)
                        + pad % self.norm_pad_lanes
                    ] = Float32(0.0)
                    pad = pad + self.threads
        else:
            cluster_sums = smem.allocate_tensor(
                Float32,
                cute.make_layout((2 * self.cluster_ctas * self.warps,)),
                byte_alignment=16,
            )
        if cutlass.const_expr(not self.prerouted_verify):
            # DSM stores require all peer CTAs to be resident.
            cute.arch.cluster_arrive_relaxed()
        gamma_addr = Int64((gamma.iterator + Int64(packed_idx) * VEC_BF16).toint())
        gamma_values = packed_u32x4_to_bf16x8(_ld_v4_u32_ssa(gamma_addr))
        if cutlass.const_expr(self.prerouted_verify):
            # FC1 waits for the front before it releases FC2. Only the permuted rows depend on FC2.
            if cutlass.const_expr(self.role_mode == _PREROUTED_VERIFY):
                m = Int32(8)
            routes = _load_top16_routes(expanded_idx_to_permuted_idx, expert_weights, token_cta)
        else:
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.early_pdl):
                cute.arch.griddepcontrol_launch_dependents()

        f0 = _ld_v4_u32_addr(Int64(latent_flags.iterator.toint()))
        current_index, dirty_index, bytes_per_buffer, dirty_num_stages = f0[0], f0[1], f0[2], f0[3]
        if cutlass.const_expr(self.prerouted_verify):
            bytes_to_clear = _ld_v4_u32_addr(Int64((latent_flags.iterator + 4).toint()))[0]
        else:
            bytes_to_clear = cute.arch.load((latent_flags.iterator + 4).llvm_ptr, Uint32)
        current_elements = Int64(current_index) * (Int64(bytes_per_buffer) // Int64(2))
        dirty_elements = Int64(dirty_index) * (Int64(bytes_per_buffer) // Int64(2))

        owned_words = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        if cutlass.const_expr(self.prerouted_verify):
            # Release all flag reads to this token's cluster leader before the buffer rotates.
            cute.arch.cluster_arrive()
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            base = Int64((latent_source.iterator + Int64(packed_idx) * VEC_BF16).toint())
            local_packed = sanitize_negative_zero(finalize_prerouted_top16_bf16(base, routes))
            self._publish_routed(
                local_packed,
                owned_words,
                latent_multicast_ptr,
                current_index,
                bytes_per_buffer,
                token_cta,
                packed_idx,
            )
        else:
            for token in cutlass.range(token_cta, m, self.token_ctas, unroll=1):
                local_packed = self._routed_fragment(
                    latent_source, token, packed_idx, expert_weights, expanded_idx_to_permuted_idx
                )
                self._publish_routed(
                    local_packed,
                    owned_words,
                    latent_multicast_ptr,
                    current_index,
                    bytes_per_buffer,
                    token,
                    packed_idx,
                )
            if cutlass.const_expr(not self.early_pdl):
                cute.arch.griddepcontrol_launch_dependents()

        if cutlass.const_expr(not self.single_token_geometry):
            if cutlass.const_expr(self.prerouted_verify):
                cute.arch.cluster_wait()
                leader = (cluster_rank == 0) & (tidx == 0)
                target = m
            else:
                cute.arch.barrier()
                leader = (token_cta < m) & (tidx == 0)
                target = cutlass.min(m, Int32(self.token_ctas)) * Int32(self.cluster_ctas)
            if leader:
                access_counter = latent_flags.iterator + 8
                old_arr = _atom_add_acq_rel_gpu_u32(Int64(access_counter.toint()), Uint32(1))
                if old_arr + Uint32(1) == Uint32(target):
                    next_index = (current_index + Uint32(1)) % Uint32(NUM_LAMPORT_BUFFERS)
                    actual_bytes = Uint32(m) * Uint32(self.tp_size * self.latent_dim * 2)
                    base_a = Int64(latent_flags.iterator.toint())
                    _st_v4_u32_addr(base_a, next_index, current_index, bytes_per_buffer, Uint32(1))
                    _st_v4_u32_addr(
                        base_a + Int64(16), actual_bytes, Uint32(0), Uint32(0), Uint32(0)
                    )
                    cute.arch.store(access_counter.llvm_ptr, Uint32(0))

        lane = cute.arch.lane_idx()
        warp_idx = cute.arch.warp_idx()

        if cutlass.const_expr(not self.prerouted_verify):
            cute.arch.cluster_wait()

        # ---- reduce: wait for every rank's fragment, sum, RMSNorm ----
        token = token_cta
        parity = Int32(0)
        mbar_phase = Int32(0)
        # The verification grid has one routed cluster per token.
        has_token = (
            cutlass.Boolean(True) if cutlass.const_expr(self.prerouted_verify) else token < m
        )
        while has_token:
            element_offset = Int64(token) * self.latent_dim + Int64(packed_idx) * VEC_BF16
            global_tid = (Int64(token) * self.cluster_ctas + Int64(cta_y)) * self.threads + Int64(
                tidx
            )
            total_threads = Int64(m) * self.cluster_ctas * self.threads
            clear_fragments = (Int64(bytes_to_clear) + PACKED_BYTES - 1) // PACKED_BYTES
            clear_idx = global_tid
            if dirty_num_stages > Uint32(0):
                while clear_idx < clear_fragments:
                    clear_ptr = cute.make_ptr(
                        BFloat16,
                        (
                            routed_workspace.iterator + dirty_elements + clear_idx * VEC_BF16
                        ).llvm_ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    store_lamport_sentinel_128(clear_ptr)
                    clear_idx = clear_idx + total_threads

            rank_words = cute.make_rmem_tensor(
                cute.make_layout((self.tp_size, 4), stride=(4, 1)), Uint32
            )
            # The fragment this CTA published, kept in registers (the grid has been released).
            for word in cutlass.range_constexpr(4):
                rank_words[self.rank, word] = owned_words[word]
            valid = False
            while not valid:
                valid = True
                for source_rank in cutlass.range_constexpr(self.tp_size):
                    if cutlass.const_expr(source_rank != self.rank):
                        remote_element = current_elements + (
                            (Int64(token) * self.tp_size + source_rank) * self.latent_dim
                            + Int64(packed_idx) * VEC_BF16
                        )
                        remote_ptr = cute.make_ptr(
                            BFloat16,
                            (routed_workspace.iterator + remote_element).llvm_ptr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        remote = load_global_u32x4(remote_ptr, volatile=True)
                        for word in cutlass.range_constexpr(4):
                            rank_words[source_rank, word] = remote[word]
                        valid = valid & (not fragment_is_dirty(remote))

            accum = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
            if cutlass.const_expr(self.norm_plan is not None):
                plan = self.norm_plan
                if cutlass.const_expr(plan.oneshot_rank_chunk == plan.twoshot_rank_chunk):
                    _rank_sum_lowreg(accum, rank_words, self.tp_size, plan.oneshot_rank_chunk)
                elif m <= Int32(plan.oneshot_max_rows):
                    _rank_sum_lowreg(accum, rank_words, self.tp_size, plan.oneshot_rank_chunk)
                else:
                    _rank_sum_lowreg(accum, rank_words, self.tp_size, plan.twoshot_rank_chunk)
            else:
                for element in cutlass.range_constexpr(VEC_BF16):
                    accum[element] = Float32(0.0)
                for source_rank in cutlass.range_constexpr(self.tp_size):
                    values = packed_u32x4_to_bf16x8(rank_words[source_rank, None].load()).to(
                        Float32
                    )
                    for element in cutlass.range_constexpr(VEC_BF16):
                        accum[element] = accum[element] + values[element]

            norm_input_bf16 = accum.load().to(BFloat16)
            norm_input = norm_input_bf16.to(Float32)
            # As FlashInfer: BF16 * BF16 first, then the rounded square promoted to FP32.
            norm_square = (norm_input_bf16 * norm_input_bf16).to(Float32)
            if cutlass.const_expr(self.norm_matches_cluster):
                # Bit-exact MNNVL reduction: reduce locally per warp (a power-of-2 partial last
                # warp needs only active steps < last_warp_lanes since zero-padded lanes are an
                # exact additive identity on non-negative squares), fold warps via the padded
                # butterfly, broadcast one CTA sum per peer via 1-way st.async + mbarrier.test_wait,
                # and sum CTAs in cluster order.
                thread_sum = Float32(0.0)
                for element in cutlass.range_constexpr(VEC_BF16):
                    thread_sum = thread_sum + norm_square[element]
                warp_sum = thread_sum
                if warp_idx == Int32(self.warps - 1) and cutlass.const_expr(
                    self.last_warp_lanes < 32
                ):
                    for step in cutlass.range_constexpr(16, 0, -1):
                        if cutlass.const_expr(
                            step in (16, 8, 4, 2, 1) and step < self.last_warp_lanes
                        ):
                            warp_sum = warp_sum + cute.arch.shuffle_sync_bfly(
                                warp_sum,
                                offset=step,
                                mask=self.last_warp_mask,
                                mask_and_clamp=31,
                            )
                else:
                    for step in cutlass.range_constexpr(16, 0, -1):
                        if cutlass.const_expr(step in (16, 8, 4, 2, 1)):
                            warp_sum = warp_sum + cute.arch.shuffle_sync_bfly(
                                warp_sum,
                                offset=step,
                                mask=-1,
                                mask_and_clamp=31,
                            )
                if lane == Int32(0):
                    cluster_sums[2 * self.cluster_ctas + warp_idx] = warp_sum
                cute.arch.barrier()
                parity_offset = parity * Int32(self.cluster_ctas)
                mbar_addr = (mbar_smem.iterator + parity).toint()
                if warp_idx == Int32(0) and lane < Int32(self.cluster_ctas):
                    cta_sum = butterfly_padded(
                        [cluster_sums[2 * self.cluster_ctas + w] for w in range(self.warps)]
                    )
                    local_slot = (cluster_sums.iterator + parity_offset + cluster_rank).toint()
                    _st_async_f32_cluster(local_slot, lane, mbar_addr, cta_sum)
                while mbarrier_test_wait_acquire_cluster(mbar_addr, mbar_phase) == Int32(0):
                    pass
                if cutlass.const_expr(self.cluster_ctas == 4):
                    sum0, sum1, sum2, sum3 = load_shared_f32x4(
                        cluster_sums.iterator + parity_offset
                    )
                    full_sum = ((sum0 + sum1) + sum2) + sum3
                elif cutlass.const_expr(self.cluster_ctas == 2):
                    sum0, sum1 = load_shared_f32x2(cluster_sums.iterator + parity_offset)
                    full_sum = sum0 + sum1
                else:
                    full_sum = cluster_sums[parity_offset]
                    for peer in cutlass.range_constexpr(1, self.cluster_ctas):
                        full_sum = full_sum + cluster_sums[parity_offset + peer]
            elif cutlass.const_expr(self.norm_plan is not None):
                # Stage the thread's square sum at its MNNVL (CTA, warp, lane) slot in every CTA of
                # the cluster, then each warp reduces the row in the MNNVL kernel's order.
                thread_sum = Float32(0.0)
                for element in cutlass.range_constexpr(VEC_BF16):
                    thread_sum = thread_sum + norm_square[element]
                parity_offset = parity * Int32(self.norm_slots)
                local_slot = cluster_sums.iterator + (
                    parity_offset + square_sum_slot(packed_idx, self.norm_block, self.norm_cluster)
                )
                for peer in cutlass.range_constexpr(self.cluster_ctas):
                    store_shared_cluster_f32(
                        map_shared_to_peer(local_slot, Int32(peer)), thread_sum
                    )
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                if cutlass.const_expr(self.threads % 32 == 0):
                    full_sum = row_square_sum(
                        cluster_sums, parity_offset, lane, self.norm_block, self.norm_cluster
                    )
                else:
                    # The 32-lane butterflies need a whole warp: warp 0 reduces, the CTA reads.
                    if warp_idx == 0:
                        total = row_square_sum(
                            cluster_sums, parity_offset, lane, self.norm_block, self.norm_cluster
                        )
                        if lane == 0:
                            cluster_sums[2 * self.norm_slots + parity] = total
                    cute.arch.barrier()
                    full_sum = cluster_sums[2 * self.norm_slots + parity]
            else:
                thread_sum = norm_square.reduce(
                    cute.ReductionOp.ADD,
                    init_val=Float32(0.0),
                    reduction_profile=0,
                )
                warp_sum = warp_sum_specialized(
                    thread_sum,
                    warp_idx,
                    lane,
                    self.warps,
                    self.last_warp_lanes,
                    self.last_warp_mask,
                )
                # Alternate DSM slots between tokens so a peer may start writing
                # the next token's partials before this CTA read the current ones.
                parity_offset = parity * Int32(self.cluster_ctas * self.warps)
                if lane < self.cluster_ctas:
                    local_slot = (
                        cluster_sums.iterator + parity_offset + cluster_rank * self.warps + warp_idx
                    )
                    remote_slot = map_shared_to_peer(local_slot, lane)
                    store_shared_cluster_f32(remote_slot, warp_sum)
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()

                full_sum = Float32(0.0)
                for peer in cutlass.range_constexpr(self.cluster_ctas):
                    peer_slot = cluster_sums.iterator + parity_offset + peer * self.warps
                    if cutlass.const_expr(self.warps == 4):
                        sum0, sum1, sum2, sum3 = load_shared_f32x4(peer_slot)
                        full_sum = full_sum + sum0 + sum1 + sum2 + sum3
                    elif cutlass.const_expr(self.warps == 2):
                        sum0, sum1 = load_shared_f32x2(peer_slot)
                        full_sum = full_sum + sum0 + sum1
                    else:
                        for peer_warp in cutlass.range_constexpr(self.warps):
                            full_sum = (
                                full_sum
                                + cluster_sums[parity_offset + peer * self.warps + peer_warp]
                            )
            inv_rms = cute.math.rsqrt(full_sum / Float32(self.latent_dim) + epsilon, fastmath=True)
            if cutlass.const_expr(self.norm_plan is None):
                result = (norm_input * inv_rms * gamma_values.to(Float32)).to(BFloat16)
            else:
                # One-shot rows: (x * rstd) * w; two-shot rows: (w * x) * rstd.
                normalized = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), BFloat16)
                if m <= Int32(self.norm_plan.oneshot_max_rows):
                    normalized.store((norm_input * inv_rms * gamma_values.to(Float32)).to(BFloat16))
                else:
                    normalized.store((gamma_values.to(Float32) * norm_input * inv_rms).to(BFloat16))
                result = normalized.load()
            store_global_u32x4(
                Int64((latent_output.iterator + element_offset).toint()),
                bf16x8_to_packed_u32x4(result),
                volatile=False,
            )
            token = token + self.token_ctas
            has_token = (
                cutlass.Boolean(False) if cutlass.const_expr(self.prerouted_verify) else token < m
            )
            if cutlass.const_expr(self.norm_matches_cluster):
                if has_token:
                    next_parity = parity ^ Int32(1)
                    if next_parity == Int32(0):
                        mbar_phase = mbar_phase ^ Int32(1)
                        if tidx == Int32(0):
                            _mbar_expect_tx((mbar_smem.iterator + 0).toint(), self.cluster_ctas * 4)
                            _mbar_expect_tx((mbar_smem.iterator + 1).toint(), self.cluster_ctas * 4)
                        cute.arch.cluster_arrive()
                        cute.arch.cluster_wait()
                    parity = next_parity
            else:
                parity = parity ^ Int32(1)

        # Single-token geometry has no access_counter wait and synchronizes all 7 cluster CTAs
        # inside the reduce loop above before flipping the flags.
        if cutlass.const_expr(self.single_token_geometry):
            if token_cta == 0 and cta_y == 0 and tidx == 0:
                access_counter = latent_flags.iterator + 8
                next_index = (current_index + Uint32(1)) % Uint32(NUM_LAMPORT_BUFFERS)
                actual_bytes = Uint32(m) * Uint32(self.tp_size * self.latent_dim * 2)
                base_a = Int64(latent_flags.iterator.toint())
                _st_v4_u32_addr(base_a, next_index, current_index, bytes_per_buffer, Uint32(1))
                _st_v4_u32_addr(base_a + Int64(16), actual_bytes, Uint32(0), Uint32(0), Uint32(0))
                cute.arch.store(access_counter.llvm_ptr, Uint32(0))

    @cute.jit
    def _shared_role(
        self,
        shared_source: cute.Tensor,
        shared_output: cute.Tensor,
        shared_workspace: cute.Tensor,
        shared_flags: cute.Tensor,
        shared_peer_ptrs: cute.Tensor,
        m: Int32,
        token_cta: Int32,
        role: Int32,
        cluster_rank: Int32,
        tidx: Int32,
    ):
        """Shared-expert one-shot ReduceScatter (push each destination's
        slice, then reduce the slices pushed to this rank); same
        publish-all-then-reduce schedule and flag protocol as the routed role."""
        shared_group = role - 1
        if cutlass.const_expr(self.shared_subgroups > 1):
            subgroup = tidx // Int32(self.shard_vectors)
            vector_in_shard = tidx - subgroup * Int32(self.shard_vectors)
            destination = (shared_group * self.cluster_ctas + cluster_rank) * Int32(
                self.shared_subgroups
            ) + subgroup
        else:
            destination = shared_group * self.cluster_ctas + cluster_rank
            vector_in_shard = tidx
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.early_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        f0 = _ld_v4_u32_addr(Int64(shared_flags.iterator.toint()))
        current_index, dirty_index, bytes_per_buffer, dirty_num_stages = f0[0], f0[1], f0[2], f0[3]
        bytes_to_clear = cute.arch.load((shared_flags.iterator + 4).llvm_ptr, Uint32)
        current_elements = Int64(current_index) * (Int64(bytes_per_buffer) // Int64(2))
        dirty_elements = Int64(dirty_index) * (Int64(bytes_per_buffer) // Int64(2))

        token = token_cta
        while token < m:
            for destination_round in cutlass.range_constexpr(self.shared_destinations_per_cta):
                round_destination = destination + Int32(
                    destination_round * self.shared_destination_stride
                )
                if round_destination < Int32(self.tp_size):
                    peer_base = cute.arch.load(
                        (shared_peer_ptrs.iterator + round_destination).llvm_ptr,
                        Int64,
                    )
                    if cutlass.const_expr(self.shared_subgroups > 1):
                        source_element = (
                            Int64(token) * self.hidden_dim
                            + Int64(round_destination) * self.shard_dim
                            + Int64(vector_in_shard) * VEC_BF16
                        )
                        source_ptr = cute.make_ptr(
                            BFloat16,
                            (shared_source.iterator + source_element).llvm_ptr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        local_packed = sanitize_negative_zero(
                            load_global_u32x4(source_ptr, volatile=False)
                        )
                        destination_element = current_elements + (
                            (Int64(token) * self.tp_size + self.rank) * self.shard_dim
                            + Int64(vector_in_shard) * VEC_BF16
                        )
                        store_global_u32x4(
                            peer_base + destination_element * 2,
                            local_packed,
                            volatile=False,
                        )
                    else:
                        vector = tidx
                        while vector < self.shard_vectors:
                            source_element = (
                                Int64(token) * self.hidden_dim
                                + Int64(round_destination) * self.shard_dim
                                + Int64(vector) * VEC_BF16
                            )
                            source_ptr = cute.make_ptr(
                                BFloat16,
                                (shared_source.iterator + source_element).llvm_ptr,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            )
                            local_packed = sanitize_negative_zero(
                                load_global_u32x4(source_ptr, volatile=False)
                            )
                            destination_element = current_elements + (
                                (Int64(token) * self.tp_size + self.rank) * self.shard_dim
                                + Int64(vector) * VEC_BF16
                            )
                            store_global_u32x4(
                                peer_base + destination_element * 2,
                                local_packed,
                                volatile=False,
                            )
                            vector = vector + self.threads
            token = token + self.token_ctas
        if cutlass.const_expr(not self.early_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        # As in the routed role: every warp has read the flags before thread 0 counts the CTA; the
        # last arriving CTA flips the shared flags directly without a spin-wait tail.
        cute.arch.barrier()
        if token_cta < m and tidx == 0:
            access_counter = shared_flags.iterator + 8
            target = (
                cutlass.min(m, Int32(self.token_ctas))
                * Int32(self.cluster_ctas)
                * Int32(self.shared_roles)
            )
            old_arr = _atom_add_acq_rel_gpu_u32(Int64(access_counter.toint()), Uint32(1))
            if old_arr + Uint32(1) == Uint32(target):
                next_index = (current_index + Uint32(1)) % Uint32(NUM_LAMPORT_BUFFERS)
                actual_bytes = Uint32(m) * Uint32(self.tp_size * self.shard_dim * 2)
                base_a = Int64(shared_flags.iterator.toint())
                _st_v4_u32_addr(base_a, next_index, current_index, bytes_per_buffer, Uint32(1))
                _st_v4_u32_addr(base_a + Int64(16), actual_bytes, Uint32(0), Uint32(0), Uint32(0))
                cute.arch.store(access_counter.llvm_ptr, Uint32(0))

        token = token_cta
        while token < m:
            total_threads = Int64(m) * self.shared_roles * self.cluster_ctas * self.threads
            clear_fragments = (Int64(bytes_to_clear) + PACKED_BYTES - 1) // PACKED_BYTES
            global_tid = (
                (Int64(token) * self.shared_roles + Int64(shared_group)) * self.cluster_ctas
                + Int64(cluster_rank)
            ) * self.threads + Int64(tidx)
            clear_idx = global_tid
            if dirty_num_stages > Uint32(0):
                while clear_idx < clear_fragments:
                    clear_ptr = cute.make_ptr(
                        BFloat16,
                        (
                            shared_workspace.iterator + dirty_elements + clear_idx * VEC_BF16
                        ).llvm_ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    store_lamport_sentinel_128(clear_ptr)
                    clear_idx = clear_idx + total_threads

            for destination_round in cutlass.range_constexpr(self.shared_destinations_per_cta):
                round_destination = destination + Int32(
                    destination_round * self.shared_destination_stride
                )
                if round_destination == self.rank:
                    if cutlass.const_expr(self.shared_subgroups > 1):
                        rank_words = cute.make_rmem_tensor(
                            cute.make_layout((self.tp_size, 4), stride=(4, 1)),
                            Uint32,
                        )
                        valid = False
                        while not valid:
                            valid = True
                            for source_rank in cutlass.range_constexpr(self.tp_size):
                                remote_element = current_elements + (
                                    (Int64(token) * self.tp_size + source_rank) * self.shard_dim
                                    + Int64(vector_in_shard) * VEC_BF16
                                )
                                remote_ptr = cute.make_ptr(
                                    BFloat16,
                                    (shared_workspace.iterator + remote_element).llvm_ptr,
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                )
                                remote = load_global_u32x4(remote_ptr, volatile=True)
                                for word in cutlass.range_constexpr(4):
                                    rank_words[source_rank, word] = remote[word]
                                valid = valid & (not fragment_is_dirty(remote))

                        accum = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
                        for element in cutlass.range_constexpr(VEC_BF16):
                            accum[element] = Float32(0.0)
                        for source_rank in cutlass.range_constexpr(self.tp_size):
                            values = packed_u32x4_to_bf16x8(
                                rank_words[source_rank, None].load()
                            ).to(Float32)
                            for element in cutlass.range_constexpr(VEC_BF16):
                                accum[element] = accum[element] + values[element]
                        result = accum.load().to(BFloat16)
                        output_element = (
                            Int64(token) * self.hidden_dim
                            + self.rank * self.shard_dim
                            + Int64(vector_in_shard) * VEC_BF16
                        )
                        store_global_u32x4(
                            Int64((shared_output.iterator + output_element).toint()),
                            bf16x8_to_packed_u32x4(result),
                            volatile=False,
                        )
                    else:
                        vector = tidx
                        while vector < self.shard_vectors:
                            rank_words = cute.make_rmem_tensor(
                                cute.make_layout((self.tp_size, 4), stride=(4, 1)),
                                Uint32,
                            )
                            valid = False
                            while not valid:
                                valid = True
                                for source_rank in cutlass.range_constexpr(self.tp_size):
                                    remote_element = current_elements + (
                                        (Int64(token) * self.tp_size + source_rank) * self.shard_dim
                                        + Int64(vector) * VEC_BF16
                                    )
                                    remote_ptr = cute.make_ptr(
                                        BFloat16,
                                        (shared_workspace.iterator + remote_element).llvm_ptr,
                                        cute.AddressSpace.gmem,
                                        assumed_align=16,
                                    )
                                    remote = load_global_u32x4(remote_ptr, volatile=True)
                                    for word in cutlass.range_constexpr(4):
                                        rank_words[source_rank, word] = remote[word]
                                    valid = valid & (not fragment_is_dirty(remote))

                            accum = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
                            for element in cutlass.range_constexpr(VEC_BF16):
                                accum[element] = Float32(0.0)
                            for source_rank in cutlass.range_constexpr(self.tp_size):
                                values = packed_u32x4_to_bf16x8(
                                    rank_words[source_rank, None].load()
                                ).to(Float32)
                                for element in cutlass.range_constexpr(VEC_BF16):
                                    accum[element] = accum[element] + values[element]
                            result = accum.load().to(BFloat16)
                            output_element = (
                                Int64(token) * self.hidden_dim
                                + self.rank * self.shard_dim
                                + Int64(vector) * VEC_BF16
                            )
                            store_global_u32x4(
                                Int64((shared_output.iterator + output_element).toint()),
                                bf16x8_to_packed_u32x4(result),
                                volatile=False,
                            )
                            vector = vector + self.threads
            token = token + self.token_ctas


AllReduceRMSNormWithReduceScatterEarlyExit.kernel.set_name_prefix(
    AllReduceRMSNormWithReduceScatterEarlyExit.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


_COMPILED: dict[tuple[object, ...], Any] = {}


def _routed_workspace_cute(workspace: torch.Tensor):
    return to_cute(workspace.view(torch.bfloat16), 16)


def _compile_key(
    rank: int,
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    *,
    top_k: int,
    norm_plan: MnnvlNormPlan | None = None,
    early_pdl: bool = True,
    role_mode: int = _BOTH_ROLES,
):
    return (
        torch.accelerator.current_device_index(),
        rank,
        tp_size,
        latent_dim,
        hidden_dim,
        max_m,
        top_k,
        norm_plan,
        bool(early_pdl),
        role_mode,
    )


def _runtime_args(
    latent_source: torch.Tensor,
    gamma: torch.Tensor,
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    routed_multicast_ptr: int,
    shared_source: torch.Tensor,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
    rms_eps: float,
    *,
    expert_weights: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
):
    return (
        to_cute_dynamic_m(latent_source, mode=0, assumed_align=16),
        to_cute(gamma, 16),
        to_cute(latent_output, 16),
        _routed_workspace_cute(routed_workspace),
        to_cute(routed_flags, 16),
        Int64(routed_multicast_ptr),
        to_cute_dynamic_m(shared_source, mode=0, assumed_align=16),
        to_cute(shared_output, 16),
        to_cute(shared_workspace, 16),
        to_cute(shared_flags, 16),
        to_cute(shared_peer_ptrs, 16),
        Int32(shared_source.shape[0]),
        Float32(rms_eps),
        cuda.CUstream(torch.cuda.current_stream(latent_source.device).cuda_stream),
        to_cute_dynamic_m(expert_weights, mode=0, assumed_align=16),
        to_cute_dynamic_m(expanded_idx_to_permuted_idx, mode=0, assumed_align=16),
    )


def compile_kernel(
    *,
    rank: int,
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    routed_multicast_ptr: int,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
    rms_eps: float,
    top_k: int = 0,
    norm_plan: MnnvlNormPlan | None = None,
    early_pdl: bool | None = None,
    role_mode: int = _BOTH_ROLES,
) -> None:
    """Compile the rank/M specialization without retaining caller tensors."""
    eff_early_pdl = moe_tail_early_pdl_enabled() if early_pdl is None else bool(early_pdl)
    key = _compile_key(
        rank,
        tp_size,
        latent_dim,
        hidden_dim,
        max_m,
        top_k=top_k,
        norm_plan=norm_plan,
        early_pdl=eff_early_pdl,
        role_mode=role_mode,
    )
    if key in _COMPILED:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"MoE tail collective kernel {key!r} must be precompiled before CUDA-graph capture"
        )
    device = latent_output.device
    latent_rows = max_m * max(top_k, 1)
    latent = torch.empty((latent_rows, latent_dim), dtype=torch.bfloat16, device=device)
    expert_weights = torch.empty((max_m, max(top_k, 1)), dtype=torch.bfloat16, device=device)
    expanded_idx = torch.empty((max_m, max(top_k, 1)), dtype=torch.int32, device=device)
    gamma = torch.empty((latent_dim,), dtype=torch.bfloat16, device=device)
    shared = torch.empty((max_m, hidden_dim), dtype=torch.bfloat16, device=device)
    kernel = AllReduceRMSNormWithReduceScatterEarlyExit(
        rank=rank,
        tp_size=tp_size,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        max_m=max_m,
        top_k=top_k,
        norm_plan=norm_plan,
        early_pdl=eff_early_pdl,
        role_mode=role_mode,
    )
    _COMPILED[key] = cute.compile(
        kernel,
        *_runtime_args(
            latent,
            gamma,
            latent_output,
            routed_workspace,
            routed_flags,
            routed_multicast_ptr,
            shared,
            shared_output,
            shared_workspace,
            shared_flags,
            shared_peer_ptrs,
            rms_eps,
            expert_weights=expert_weights,
            expanded_idx_to_permuted_idx=expanded_idx,
        ),
    )


def launch(
    latent_source: torch.Tensor,
    gamma: torch.Tensor,
    latent_output: torch.Tensor,
    routed_workspace: torch.Tensor,
    routed_flags: torch.Tensor,
    routed_multicast_ptr: int,
    shared_source: torch.Tensor,
    shared_output: torch.Tensor,
    shared_workspace: torch.Tensor,
    shared_flags: torch.Tensor,
    shared_peer_ptrs: torch.Tensor,
    rms_eps: float,
    *,
    rank: int,
    tp_size: int,
    latent_dim: int,
    hidden_dim: int,
    max_m: int,
    expert_weights: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    top_k: int = 0,
    norm_plan: MnnvlNormPlan | None = None,
    early_pdl: bool | None = None,
    role_mode: int = _BOTH_ROLES,
) -> None:
    eff_early_pdl = moe_tail_early_pdl_enabled() if early_pdl is None else bool(early_pdl)
    compile_kernel(
        rank=rank,
        tp_size=tp_size,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        max_m=max_m,
        latent_output=latent_output,
        routed_workspace=routed_workspace,
        routed_flags=routed_flags,
        routed_multicast_ptr=routed_multicast_ptr,
        shared_output=shared_output,
        shared_workspace=shared_workspace,
        shared_flags=shared_flags,
        shared_peer_ptrs=shared_peer_ptrs,
        rms_eps=rms_eps,
        top_k=top_k,
        norm_plan=norm_plan,
        early_pdl=eff_early_pdl,
        role_mode=role_mode,
    )
    _COMPILED[
        _compile_key(
            rank,
            tp_size,
            latent_dim,
            hidden_dim,
            max_m,
            top_k=top_k,
            norm_plan=norm_plan,
            early_pdl=eff_early_pdl,
            role_mode=role_mode,
        )
    ](
        *_runtime_args(
            latent_source,
            gamma,
            latent_output,
            routed_workspace,
            routed_flags,
            routed_multicast_ptr,
            shared_source,
            shared_output,
            shared_workspace,
            shared_flags,
            shared_peer_ptrs,
            rms_eps,
            expert_weights=expert_weights,
            expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
        )
    )


class CollectiveKernel:
    """Launch the routed AllReduce/RMSNorm plus shared ReduceScatter.

    The symmetric workspaces are owned by the caller: ``routed_workspace`` and
    ``shared_workspace`` are this rank's unicast views, ``routed_multicast_ptr``
    is the multicast address of the routed region and ``shared_peer_ptrs``
    holds every rank's unicast address of the shared region. The caller must
    initialize the Lamport sentinels and flags (see ``init_routed_protocol``
    and ``init_shared_protocol``) and fence all ranks before the first launch.
    """

    def __init__(
        self,
        *,
        rank: int,
        tp_size: int,
        latent_dim: int,
        hidden_dim: int,
        max_m: int,
        rms_eps: float,
        routed_workspace: torch.Tensor,
        routed_flags: torch.Tensor,
        routed_multicast_ptr: int,
        shared_workspace: torch.Tensor,
        shared_flags: torch.Tensor,
        shared_peer_ptrs: torch.Tensor,
        top_k: int = 0,
        output_rows: int = 0,
        norm_plan: MnnvlNormPlan | None = None,
    ) -> None:
        """``output_rows`` (default ``max_m``) sizes the latent / shared output
        buffers, so a consumer compiled for more rows can read them. With ``norm_plan`` the
        routed sum and RMSNorm reproduce the MNNVL all-reduce RMSNorm fusion's numerics."""
        validate_shape(
            tp_size=tp_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
        )
        self.rank = rank
        self.tp_size = tp_size
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.shard_dim = hidden_dim // tp_size
        self.max_m = max_m
        self.rms_eps = float(rms_eps)
        self.top_k = top_k
        # The workspace spans the whole batch range. Each compiled collective
        # must keep the rank sum and square-sum order for its own row range.
        self._norm_layouts: dict[int, MnnvlNormPlan] = {}
        if norm_plan is not None and len(norm_plan.geometries) > 1:
            self._norm_layouts = {
                geometry[0]: replace(norm_plan, geometries=(geometry,))
                for geometry in norm_plan.geometries
            }
        self.norm_plan = next(iter(self._norm_layouts.values()), norm_plan)
        device = routed_workspace.device

        self._dummy_expert_weights = torch.empty(
            (max_m, max(top_k, 1)), dtype=torch.bfloat16, device=device
        )
        self._dummy_expanded_idx = torch.empty(
            (max_m, max(top_k, 1)), dtype=torch.int32, device=device
        )
        self._seven_cta_max_m = (
            min(max_m, _SEVEN_CTA_MAX_M)
            if (tp_size, latent_dim, hidden_dim) == (8, 3584, 7168)
            and top_k == 16
            and torch.cuda.get_device_capability(device)[0] == 10
            else 0
        )
        self._routed_workspace = routed_workspace
        self._routed_flags = routed_flags
        self._routed_multicast_ptr = int(routed_multicast_ptr)
        self._shared_workspace = shared_workspace
        self._shared_flags = shared_flags
        self._shared_peer_ptrs = shared_peer_ptrs

        rows = max(output_rows, max_m)
        self._latent_output = torch.empty((rows, latent_dim), dtype=torch.bfloat16, device=device)
        self._shared_output = torch.empty((rows, hidden_dim), dtype=torch.bfloat16, device=device)
        shard_start = rank * self.shard_dim
        self._shared_shard = self._shared_output[:, shard_start : shard_start + self.shard_dim]

        specializations = list(self._norm_layouts) or [max_m]
        if self._seven_cta_max_m:
            specializations += [1, self._seven_cta_max_m]
        for compile_max_m in specializations:
            self._compile(compile_max_m)
        if tp_size == 16 and max_m >= 8:
            # Precompile the TP16 verification split-role kernels under the tail's all-rank
            # init check so CUDA-graph capture never compiles mid-capture.
            split_max_m = specializations[0]
            if not top_k:
                self._compile(split_max_m, role_mode=_SHARED_ONLY)
            self._compile(split_max_m, role_mode=_ROUTED_ONLY)
        # The FC2 marker is emitted only during capture. Compile its consumer in advance.
        if (
            top_k == 16
            and max_m >= 8
            and _supports_prerouted_verify(tp_size, hidden_dim, self.norm_plan)
        ):
            mode = _PREROUTED_BOTH if tp_size == 8 else _PREROUTED_VERIFY
            self._compile(specializations[0], role_mode=mode)

    @staticmethod
    def routed_bytes_per_buffer(*, max_m: int, tp_size: int, latent_dim: int) -> int:
        return max_m * tp_size * latent_dim * 2

    @staticmethod
    def shared_bytes_per_buffer(*, max_m: int, tp_size: int, hidden_dim: int) -> int:
        return max_m * hidden_dim * 2

    @staticmethod
    def init_routed_protocol(
        routed_workspace: torch.Tensor, routed_flags: torch.Tensor, bytes_per_buffer: int
    ) -> None:
        """Fill the routed Lamport buffers with the empty marker and reset the flags."""
        routed_workspace.view(torch.int32).fill_(-0x80000000)
        routed_flags.copy_(
            torch.tensor(
                [0, 2, bytes_per_buffer, 0, 0, 0, 0, 0, 0],
                dtype=torch.uint32,
                device=routed_flags.device,
            )
        )

    @staticmethod
    def init_shared_protocol(
        shared_workspace: torch.Tensor, shared_flags: torch.Tensor, bytes_per_buffer: int
    ) -> None:
        """Fill the shared Lamport buffers with the empty marker and reset the flags."""
        shared_workspace.view(torch.int32).fill_(-0x80000000)
        shared_flags.zero_()
        shared_flags[1] = 1
        shared_flags[2] = bytes_per_buffer

    def _compile(self, max_m: int, *, role_mode: int = _BOTH_ROLES) -> None:
        compile_kernel(
            rank=self.rank,
            tp_size=self.tp_size,
            latent_dim=self.latent_dim,
            hidden_dim=self.hidden_dim,
            max_m=max_m,
            latent_output=self._latent_output,
            routed_workspace=self._routed_workspace,
            routed_flags=self._routed_flags,
            routed_multicast_ptr=self._routed_multicast_ptr,
            shared_output=self._shared_output,
            shared_workspace=self._shared_workspace,
            shared_flags=self._shared_flags,
            shared_peer_ptrs=self._shared_peer_ptrs,
            rms_eps=self.rms_eps,
            top_k=self.top_k,
            norm_plan=self._norm_layouts.get(max_m, self.norm_plan),
            role_mode=role_mode,
        )

    def reduce_shared(self, shared_source: torch.Tensor) -> None:
        """Reduce the shared rows on their producer stream, using only the shared protocol."""
        if self.top_k:
            raise ValueError("The shared-only call takes the plain collective")
        latent = self._latent_output[: shared_source.shape[0]]
        self(latent, shared_source, latent[0], role_mode=_SHARED_ONLY)

    def routed_after_shared(
        self, routed_source, shared_source: torch.Tensor, gamma: torch.Tensor
    ) -> torch.Tensor:
        """Reduce and normalize only the routed rows after the streams have joined."""
        mode = _ROUTED_ONLY
        if self.tp_size == 16 and _use_prerouted_verify(
            routed_source, shared_source.shape[0], self.tp_size, self.hidden_dim, self.norm_plan
        ):
            mode = _PREROUTED_VERIFY
        latent, _ = self(routed_source, shared_source, gamma, role_mode=mode)
        return latent

    def __call__(
        self,
        latent_source: torch.Tensor | UnfinalizedRoutedOutput,
        shared_source: torch.Tensor,
        gamma: torch.Tensor,
        *,
        role_mode: int = _BOTH_ROLES,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(latent [M, latent_dim], shared_shard [max_m, shard_dim])``.

        ``shared_shard`` is a strided view (row stride ``hidden_dim``) of a
        persistent buffer; only its first M rows are written.
        """
        if isinstance(latent_source, UnfinalizedRoutedOutput):
            if self.top_k <= 0:
                raise ValueError("collective was not configured for top-k finalize")
            gemm2_permuted = latent_source.gemm2_permuted
            expert_weights = latent_source.expert_weights
            expanded_idx = latent_source.expanded_idx_to_permuted_idx
            m = expanded_idx.shape[0]
        else:
            if self.top_k > 0:
                raise ValueError("top-k collective requires an unfinalized output")
            m = latent_source.shape[0]
            gemm2_permuted = latent_source
            expert_weights = self._dummy_expert_weights
            expanded_idx = self._dummy_expanded_idx
        if not 1 <= m <= self.max_m:
            raise ValueError(f"runtime M={m} must be in [1, {self.max_m}]")

        if (
            self.tp_size == 8
            and role_mode == _BOTH_ROLES
            and _use_prerouted_verify(
                latent_source, shared_source.shape[0], self.tp_size, self.hidden_dim, self.norm_plan
            )
        ):
            role_mode = _PREROUTED_BOTH

        launch_max_m = self.max_m
        if self._norm_layouts:
            launch_max_m = next(limit for limit in self._norm_layouts if m <= limit)
        elif self._seven_cta_max_m and m <= self._seven_cta_max_m:
            launch_max_m = 1 if m == 1 else self._seven_cta_max_m
        launch(
            gemm2_permuted,
            gamma,
            self._latent_output,
            self._routed_workspace,
            self._routed_flags,
            self._routed_multicast_ptr,
            shared_source,
            self._shared_output,
            self._shared_workspace,
            self._shared_flags,
            self._shared_peer_ptrs,
            self.rms_eps,
            rank=self.rank,
            tp_size=self.tp_size,
            latent_dim=self.latent_dim,
            hidden_dim=self.hidden_dim,
            max_m=launch_max_m,
            top_k=self.top_k,
            expert_weights=expert_weights,
            expanded_idx_to_permuted_idx=expanded_idx,
            norm_plan=self._norm_layouts.get(launch_max_m, self.norm_plan),
            role_mode=role_mode,
        )
        return self._latent_output[:m], self._shared_shard
