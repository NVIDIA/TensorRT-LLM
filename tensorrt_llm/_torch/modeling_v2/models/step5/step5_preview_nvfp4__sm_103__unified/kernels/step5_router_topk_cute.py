# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 CuTe DSL Fused Decode MoE Router GEMM + Step-5 ``noaux_tc`` Top-K.

Fuses:
  1. BF16 -> FP32 Router GEMM (``logits = x @ W_router.T``, ``[B, 4096] @ [352, 4096].T``)
     via SM103 warp MMA (``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``) with
     ``swap_ab=True`` (``BM=8``) and optional CTA-cluster DSMEM split-K reduction
     (``ksplit in {1, 2, 4, 8}``);
  2. Exact Step-5 ``noaux_tc`` routing math (``n_group=1``, ungrouped):
     ``score = 0.5 * tanh(0.5 * logit) + 0.5``, ``choice = score + router_bias``,
     descending Top-K with deterministic tie-break toward smaller expert ID;
  3. Two-stage register-resident Top-K in a single kernel launch with FP64 weight
     renormalization ``s * scale / (sum(s) + 1e-20)`` -> ``(topk_ids int32, topk_weights bf16/fp32)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

from .step5_elementwise_cute import _dev_anchor

CHUNK = 64  # K elements per lane quad (16 BF16 elements per lane)
N_TILE = 8
MAX_ROUTER_CUTE_ROWS = 64


def _asm(res, operands, text, constraints, loc, ip, side_effects: bool = False):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _struct(n: int, ty):
    return llvm.StructType.get_literal([ty] * n)


def _unpack(res, n: int, cls, ty, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ldg_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side_effects=True,
    )
    return _unpack(res, 4, Uint32, T.i32(), loc, ip)


@dsl_user_op
def _ldg_v4_cs_u32(addr: Int64, *, loc=None, ip=None):
    """Streaming (evict-first) 128-bit load for router weights."""
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side_effects=True,
    )
    return _unpack(res, 4, Uint32, T.i32(), loc, ip)


@dsl_user_op
def _ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(addr, loc, ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _ldg_u64_gpu(addr: Int64, *, loc=None, ip=None) -> Uint64:
    return Uint64(
        _asm(
            T.i64(),
            [_v(addr, loc, ip)],
            "ld.relaxed.gpu.global.u64 $0, [$1];",
            "=l,l",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _ldg_f32_gpu(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(addr, loc, ip)],
            "ld.relaxed.gpu.global.f32 $0, [$1];",
            "=f,l",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _stg_u64_gpu(addr: Int64, val: Uint64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.relaxed.gpu.global.u64 [$0], $1;",
        "l,l",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _stg_f32_gpu(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.relaxed.gpu.global.f32 [$0], $1;",
        "l,f",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _stg_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _stg_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _stg_bf16_from_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }",
        "l,f",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _mma_bf16_m16n8k16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    out = _asm(
        _struct(4, T.f32()),
        [_v(Uint32(x), loc, ip) for x in (a0, a1, a2, a3, b0, b1)]
        + [_v(Float32(x), loc, ip) for x in (c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
        side_effects=False,
    )
    return _unpack(out, 4, Float32, T.f32(), loc, ip)


@dsl_user_op
def _mapa_shared_cluster(smem_ptr, peer_rank, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [smem_ptr.toint(loc=loc, ip=ip).ir_value(), _v(Int32(peer_rank), loc, ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _ld_shared_cluster_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(addr, loc, ip)],
            "ld.shared::cluster.f32 $0, [$1];",
            "=f,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _tanh_approx_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(x, loc, ip)], "tanh.approx.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _f32_to_u32(x: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(_asm(T.i32(), [_v(x, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc, ip))


@dsl_user_op
def _u32_to_f32(x: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(x, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip))


@dsl_user_op
def _redux_max_u32(x: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [_v(x, loc, ip)],
            "redux.sync.max.u32 $0, $1, 0xffffffff;",
            "=r,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _redux_or_u32(x: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [_v(x, loc, ip)],
            "redux.sync.or.b32 $0, $1, 0xffffffff;",
            "=r,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _atom_acq_rel_gpu_add_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(addr, loc, ip), _v(val, loc, ip)],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _st_relaxed_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.relaxed.gpu.global.s32 [$0], $1;",
        "l,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _pack_score_index(score: Float32, expert_idx: Int32, *, loc=None, ip=None) -> Uint64:
    """Pack ``(score, 65535 - expert_idx)`` into a monotonic 64-bit unsigned ordering key."""
    return Uint64(
        _asm(
            T.i64(),
            [_v(score, loc, ip), _v(expert_idx, loc, ip)],
            "{\n"
            ".reg .b32 b, m, ord, inv;\n"
            ".reg .pred p;\n"
            "mov.b32 b, $1;\n"
            "and.b32 m, b, 0x80000000;\n"
            "setp.ne.u32 p, m, 0;\n"
            "selp.b32 m, 0xFFFFFFFF, 0x80000000, p;\n"
            "xor.b32 ord, b, m;\n"
            "sub.u32 inv, 65535, $2;\n"
            "mov.b64 $0, {inv, ord};\n"
            "}\n",
            "=l,f,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _fp64_route_weight(
    s: Float32, red_norm: Float32, scale: Float32, *, loc=None, ip=None
) -> Float32:
    """Compute ``float(double(s) * double(scale) / (double(red_norm) + 1e-20))``."""
    return Float32(
        _asm(
            T.f32(),
            [_v(s, loc, ip), _v(red_norm, loc, ip), _v(scale, loc, ip)],
            "{\n"
            ".reg .f64 ds, dS, dc, num, den, q;\n"
            "cvt.f64.f32 ds, $1;\n"
            "cvt.f64.f32 dS, $2;\n"
            "cvt.f64.f32 dc, $3;\n"
            "mul.rn.f64 num, ds, dc;\n"
            "add.rn.f64 den, dS, 0d3BC79CA10C924223;\n"
            "div.rn.f64 q, num, den;\n"
            "cvt.rn.f32.f64 $0, q;\n"
            "}\n",
            "=f,f,f,f",
            loc,
            ip,
            side_effects=False,
        )
    )


@cute.jit
def _warp_sum_f32(x: Float32) -> Float32:
    x = x + cute.arch.shuffle_sync_bfly(x, 16)
    x = x + cute.arch.shuffle_sync_bfly(x, 8)
    x = x + cute.arch.shuffle_sync_bfly(x, 4)
    x = x + cute.arch.shuffle_sync_bfly(x, 2)
    x = x + cute.arch.shuffle_sync_bfly(x, 1)
    return x


class Step5RouterTopkCute:
    """Single-launch SM103 CuTe DSL Fused Router GEMM + Step-5 ``noaux_tc`` Top-K kernel."""

    def __init__(
        self,
        *,
        num_experts: int = 352,
        k_extent: int = 4096,
        top_k: int = 8,
        k_warps: int = 8,
        ksplit: int = 8,
        swap_ab: bool = True,
        experts_per_group: int = 32,
        row_tiles: int = 1,
        out_bf16: bool = True,
    ) -> None:
        if experts_per_group not in (16, 32):
            raise ValueError(f"experts_per_group={experts_per_group} must be 16 or 32")
        if num_experts % experts_per_group != 0:
            raise ValueError(f"num_experts={num_experts} must be a multiple of {experts_per_group}")
        if ksplit not in (1, 2, 4, 8):
            raise ValueError(f"ksplit={ksplit} must be 1, 2, 4 or 8")
        if k_extent % (CHUNK * k_warps * ksplit) != 0:
            raise ValueError(
                f"k_extent={k_extent} must be a multiple of {CHUNK * k_warps * ksplit}"
            )
        if swap_ab and row_tiles != 1:
            raise ValueError("row_tiles must be 1 when swap_ab=True")
        if row_tiles not in (1, 2):
            raise ValueError("row_tiles must be 1 or 2")
        if not 1 <= top_k <= experts_per_group:
            raise ValueError(f"top_k={top_k} must be in [1, {experts_per_group}]")

        self.num_experts = num_experts
        self.experts_per_group = experts_per_group
        self.n_tiles = experts_per_group // N_TILE  # 2 or 4
        self.num_e_groups = num_experts // experts_per_group  # 22 or 11
        self.k_extent = k_extent
        self.top_k = top_k
        self.k_warps = k_warps
        self.ksplit = ksplit
        self.swap_ab = bool(swap_ab)
        self.row_tiles = row_tiles
        self.bm = 8 if swap_ab else (16 * row_tiles)
        self.chunks_per_warp = k_extent // (CHUNK * k_warps * ksplit)
        self.out_bf16 = bool(out_bf16)
        self.num_cands = self.num_e_groups * top_k
        self.slots_per_lane = (self.num_cands + 31) // 32

    @cute.jit
    def __call__(
        self,
        _anchor: cute.Tensor,
        x_ptr: Int64,
        w_ptr: Int64,
        bias_ptr: Int64,
        cand_keys_ptr: Int64,
        cand_raws_ptr: Int64,
        counters_ptr: Int64,
        out_ids_ptr: Int64,
        out_wts_ptr: Int64,
        num_rows: Int32,
        m_tiles: Int32,
        routed_scale: Float32,
        stream: cuda_drv.CUstream,
    ) -> None:
        smem_stride = self.experts_per_group + 1
        smem_bytes = (self.k_warps + (1 if self.ksplit > 1 else 0)) * self.bm * smem_stride * 4 + 64
        grid = [self.num_e_groups * self.ksplit, m_tiles, 1]
        kern = self.kernel(
            x_ptr,
            w_ptr,
            bias_ptr,
            cand_keys_ptr,
            cand_raws_ptr,
            counters_ptr,
            out_ids_ptr,
            out_wts_ptr,
            num_rows,
            routed_scale,
        )
        if const_expr(self.ksplit > 1):
            kern.launch(
                grid=grid,
                block=[32 * self.k_warps, 1, 1],
                cluster=[self.ksplit, 1, 1],
                smem=smem_bytes,
                stream=stream,
            )
        else:
            kern.launch(
                grid=grid,
                block=[32 * self.k_warps, 1, 1],
                smem=smem_bytes,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        x_ptr: Int64,
        w_ptr: Int64,
        bias_ptr: Int64,
        cand_keys_ptr: Int64,
        cand_raws_ptr: Int64,
        counters_ptr: Int64,
        out_ids_ptr: Int64,
        out_wts_ptr: Int64,
        num_rows: Int32,
        routed_scale: Float32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        warp = tidx >> 5
        lane = tidx & 31
        r = lane >> 2
        q = lane & 3

        e_group = bidx // Int32(self.ksplit) if const_expr(self.ksplit > 1) else bidx
        kslice = bidx % Int32(self.ksplit) if const_expr(self.ksplit > 1) else Int32(0)
        m_tile = bidy

        bm: cutlass.Constexpr = self.bm
        epg: cutlass.Constexpr = self.experts_per_group
        n_tiles: cutlass.Constexpr = self.n_tiles
        n_pairs: cutlass.Constexpr = n_tiles // 2
        row_tiles: cutlass.Constexpr = self.row_tiles
        k_warps: cutlass.Constexpr = self.k_warps
        chunks: cutlass.Constexpr = self.chunks_per_warp
        k_extent: cutlass.Constexpr = self.k_extent
        top_k: cutlass.Constexpr = self.top_k
        num_e_groups: cutlass.Constexpr = self.num_e_groups
        num_cands: cutlass.Constexpr = self.num_cands
        slots_per_lane: cutlass.Constexpr = self.slots_per_lane
        smem_stride: cutlass.Constexpr = epg + 1

        smem = SmemAllocator()
        red = smem.allocate_tensor(
            Float32,
            cute.make_layout((k_warps, bm, epg), stride=(bm * smem_stride, smem_stride, 1)),
            byte_alignment=16,
        )
        part = red
        if const_expr(self.ksplit > 1):
            part = smem.allocate_tensor(
                Float32,
                cute.make_layout((bm, epg), stride=(smem_stride, 1)),
                byte_alignment=16,
            )
        s_flag = smem.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=16)

        e0 = e_group * Int32(epg)
        row_base = m_tile * Int32(bm)
        rem_rows = num_rows - row_base
        valid_rows = cutlass.min(Int32(bm), rem_rows)
        last_valid_row = num_rows - Int32(1)
        k_warp0 = (kslice * Int32(k_warps) + warp) * Int32(chunks * CHUNK)

        w_base0 = w_ptr + Int64(e0 + r) * Int64(k_extent * 2)
        w_base1 = w_ptr + Int64(e0 + Int32(N_TILE) + r) * Int64(k_extent * 2)
        w_base2 = w_ptr + Int64(e0 + Int32(2 * N_TILE) + r) * Int64(k_extent * 2)
        w_base3 = w_ptr + Int64(e0 + Int32(3 * N_TILE) + r) * Int64(k_extent * 2)

        # 1. Streaming BF16 Warp MMA Mainloop
        if const_expr(self.swap_ab):
            acc = cute.make_rmem_tensor(cute.make_layout((n_pairs, 4), stride=(4, 1)), Float32)
            acc.fill(Float32(0.0))
            act_row = cutlass.min(row_base + r, last_valid_row)
            act_row_base = x_ptr + Int64(act_row) * Int64(k_extent * 2)
            for c in cutlass.range_constexpr(chunks):
                k0 = k_warp0 + Int32(c * CHUNK) + Int32(16) * q
                off = Int64(k0) * Int64(2)
                a0, a1, a2, a3 = _ldg_v4_u32(act_row_base + off)
                a4, a5, a6, a7 = _ldg_v4_u32(act_row_base + off + Int64(16))

                w00, w01, w02, w03 = _ldg_v4_cs_u32(w_base0 + off)
                w04, w05, w06, w07 = _ldg_v4_cs_u32(w_base0 + off + Int64(16))
                w10, w11, w12, w13 = _ldg_v4_cs_u32(w_base1 + off)
                w14, w15, w16, w17 = _ldg_v4_cs_u32(w_base1 + off + Int64(16))
                c0, c1, c2, c3 = acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3]
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(w00, w10, w01, w11, a0, a1, c0, c1, c2, c3)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(w02, w12, w03, w13, a2, a3, c0, c1, c2, c3)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(w04, w14, w05, w15, a4, a5, c0, c1, c2, c3)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(w06, w16, w07, w17, a6, a7, c0, c1, c2, c3)
                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = c0, c1, c2, c3

                if const_expr(n_pairs == 2):
                    w20, w21, w22, w23 = _ldg_v4_cs_u32(w_base2 + off)
                    w24, w25, w26, w27 = _ldg_v4_cs_u32(w_base2 + off + Int64(16))
                    w30, w31, w32, w33 = _ldg_v4_cs_u32(w_base3 + off)
                    w34, w35, w36, w37 = _ldg_v4_cs_u32(w_base3 + off + Int64(16))
                    c0, c1, c2, c3 = acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3]
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(w20, w30, w21, w31, a0, a1, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(w22, w32, w23, w33, a2, a3, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(w24, w34, w25, w35, a4, a5, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(w26, w36, w27, w37, a6, a7, c0, c1, c2, c3)
                    acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = c0, c1, c2, c3

            for pair in cutlass.range_constexpr(n_pairs):
                col = Int32(16 * pair) + r
                red[warp, Int32(2) * q, col] = acc[pair, 0]
                red[warp, Int32(2) * q + Int32(1), col] = acc[pair, 1]
                red[warp, Int32(2) * q, col + Int32(N_TILE)] = acc[pair, 2]
                red[warp, Int32(2) * q + Int32(1), col + Int32(N_TILE)] = acc[pair, 3]
        else:
            acc = cute.make_rmem_tensor(
                cute.make_layout((row_tiles, n_tiles, 4), stride=(n_tiles * 4, 4, 1)), Float32
            )
            acc.fill(Float32(0.0))
            row0_lo = cutlass.min(row_base + r, last_valid_row)
            row0_hi = cutlass.min(row_base + r + Int32(8), last_valid_row)
            lo0_base = x_ptr + Int64(row0_lo) * Int64(k_extent * 2)
            hi0_base = x_ptr + Int64(row0_hi) * Int64(k_extent * 2)
            lo1_base = lo0_base
            hi1_base = hi0_base
            if const_expr(row_tiles == 2):
                row1_lo = cutlass.min(row_base + Int32(16) + r, last_valid_row)
                row1_hi = cutlass.min(row_base + Int32(24) + r, last_valid_row)
                lo1_base = x_ptr + Int64(row1_lo) * Int64(k_extent * 2)
                hi1_base = x_ptr + Int64(row1_hi) * Int64(k_extent * 2)

            for c in cutlass.range_constexpr(chunks):
                k0 = k_warp0 + Int32(c * CHUNK) + Int32(16) * q
                off = Int64(k0) * Int64(2)
                al0, al1, al2, al3 = _ldg_v4_u32(lo0_base + off)
                al4, al5, al6, al7 = _ldg_v4_u32(lo0_base + off + Int64(16))
                ah0, ah1, ah2, ah3 = _ldg_v4_u32(hi0_base + off)
                ah4, ah5, ah6, ah7 = _ldg_v4_u32(hi0_base + off + Int64(16))

                bl0, bl1, bl2, bl3 = al0, al1, al2, al3
                bl4, bl5, bl6, bl7 = al4, al5, al6, al7
                bh0, bh1, bh2, bh3 = ah0, ah1, ah2, ah3
                bh4, bh5, bh6, bh7 = ah4, ah5, ah6, ah7
                if const_expr(row_tiles == 2):
                    bl0, bl1, bl2, bl3 = _ldg_v4_u32(lo1_base + off)
                    bl4, bl5, bl6, bl7 = _ldg_v4_u32(lo1_base + off + Int64(16))
                    bh0, bh1, bh2, bh3 = _ldg_v4_u32(hi1_base + off)
                    bh4, bh5, bh6, bh7 = _ldg_v4_u32(hi1_base + off + Int64(16))

                for nt in cutlass.range_constexpr(n_tiles):
                    wb = w_base0
                    if const_expr(nt == 1):
                        wb = w_base1
                    elif const_expr(nt == 2):
                        wb = w_base2
                    elif const_expr(nt == 3):
                        wb = w_base3
                    v0, v1, v2, v3 = _ldg_v4_cs_u32(wb + off)
                    v4, v5, v6, v7 = _ldg_v4_cs_u32(wb + off + Int64(16))

                    c0, c1, c2, c3 = acc[0, nt, 0], acc[0, nt, 1], acc[0, nt, 2], acc[0, nt, 3]
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(al0, ah0, al1, ah1, v0, v1, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(al2, ah2, al3, ah3, v2, v3, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(al4, ah4, al5, ah5, v4, v5, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(al6, ah6, al7, ah7, v6, v7, c0, c1, c2, c3)
                    acc[0, nt, 0], acc[0, nt, 1], acc[0, nt, 2], acc[0, nt, 3] = c0, c1, c2, c3

                    if const_expr(row_tiles == 2):
                        d0, d1, d2, d3 = (
                            acc[1, nt, 0],
                            acc[1, nt, 1],
                            acc[1, nt, 2],
                            acc[1, nt, 3],
                        )
                        d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                            bl0, bh0, bl1, bh1, v0, v1, d0, d1, d2, d3
                        )
                        d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                            bl2, bh2, bl3, bh3, v2, v3, d0, d1, d2, d3
                        )
                        d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                            bl4, bh4, bl5, bh5, v4, v5, d0, d1, d2, d3
                        )
                        d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                            bl6, bh6, bl7, bh7, v6, v7, d0, d1, d2, d3
                        )
                        acc[1, nt, 0], acc[1, nt, 1], acc[1, nt, 2], acc[1, nt, 3] = (
                            d0,
                            d1,
                            d2,
                            d3,
                        )

            for rt in cutlass.range_constexpr(row_tiles):
                r_off = Int32(16 * rt)
                for nt in cutlass.range_constexpr(n_tiles):
                    col = Int32(N_TILE * nt) + Int32(2) * q
                    red[warp, r_off + r, col] = acc[rt, nt, 0]
                    red[warp, r_off + r, col + Int32(1)] = acc[rt, nt, 1]
                    red[warp, r_off + r + Int32(8), col] = acc[rt, nt, 2]
                    red[warp, r_off + r + Int32(8), col + Int32(1)] = acc[rt, nt, 3]

        cute.arch.sync_threads()

        # 2. K-Warp Reduction (+ Optional Cluster DSMEM Reduction to Rank 0)
        if const_expr(self.ksplit > 1):
            for idx in cutlass.range(tidx, bm * epg, 32 * k_warps):
                t_row = idx // Int32(epg)
                t_col = idx % Int32(epg)
                if t_row < valid_rows:
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(k_warps):
                        tot = tot + red[w, t_row, t_col]
                    part[t_row, t_col] = tot
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if kslice == Int32(0):
                for idx in cutlass.range(tidx, bm * epg, 32 * k_warps):
                    t_row = idx // Int32(epg)
                    t_col = idx % Int32(epg)
                    if t_row < valid_rows:
                        offset = (t_row * Int32(smem_stride) + t_col) * Int32(4)
                        tot = Float32(0.0)
                        for p in cutlass.range_constexpr(self.ksplit):
                            tot = tot + _ld_shared_cluster_f32(
                                _mapa_shared_cluster(part.iterator, p) + offset
                            )
                        red[0, t_row, t_col] = tot
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            for idx in cutlass.range(tidx, bm * epg, 32 * k_warps):
                t_row = idx // Int32(epg)
                t_col = idx % Int32(epg)
                if t_row < valid_rows:
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(k_warps):
                        tot = tot + red[w, t_row, t_col]
                    red[0, t_row, t_col] = tot
            cute.arch.sync_threads()

        # 3. Stage-1 Local Top-K (epg experts -> top_k) + Last-Cluster Stage-2
        if kslice == Int32(0):
            if const_expr(self.ksplit > 1):
                cute.arch.sync_threads()

            expert_id = e0 + lane
            b_val = Float32(0.0)
            if const_expr(epg == 32):
                b_val = _ldg_f32(bias_ptr + Int64(expert_id) * Int64(4))
            else:
                if lane < Int32(epg):
                    b_val = _ldg_f32(bias_ptr + Int64(expert_id) * Int64(4))

            row_passes: cutlass.Constexpr = (bm + k_warps - 1) // k_warps
            for r_pass in cutlass.range_constexpr(row_passes):
                t_loc = warp + Int32(r_pass * k_warps)
                if t_loc < valid_rows:
                    raw = Float32(0.0)
                    key = Uint64(0)
                    if const_expr(epg == 32):
                        logit = red[0, t_loc, lane]
                        raw = Float32(0.5) * _tanh_approx_f32(Float32(0.5) * logit) + Float32(0.5)
                        key = _pack_score_index(raw + b_val, expert_id)
                    else:
                        if lane < Int32(epg):
                            logit = red[0, t_loc, lane]
                            raw = Float32(0.5) * _tanh_approx_f32(Float32(0.5) * logit) + Float32(
                                0.5
                            )
                            key = _pack_score_index(raw + b_val, expert_id)

                    my_win_key = Uint64(0)
                    my_win_raw = Float32(0.0)
                    for kk in cutlass.range_constexpr(top_k):
                        hi = Uint32(key >> Uint64(32))
                        max_hi = _redux_max_u32(hi)
                        lo_cand = Uint32(0)
                        if hi == max_hi:
                            lo_cand = Uint32(key & Uint64(0xFFFF))
                        max_lo = _redux_max_u32(lo_cand)
                        win_key = (Uint64(max_hi) << Uint64(32)) | Uint64(max_lo)
                        raw_bits = Uint32(0)
                        if hi == max_hi:
                            if lo_cand == max_lo:
                                raw_bits = _f32_to_u32(raw)
                                key = Uint64(0)
                        win_raw = _u32_to_f32(_redux_or_u32(raw_bits))
                        if lane == Int32(kk):
                            my_win_key = win_key
                            my_win_raw = win_raw

                    if lane < Int32(top_k):
                        tok = row_base + t_loc
                        cand_idx = (
                            Int64(tok) * Int64(num_cands)
                            + Int64(e_group) * Int64(top_k)
                            + Int64(lane)
                        )
                        _stg_u64_gpu(cand_keys_ptr + cand_idx * Int64(8), my_win_key)
                        _stg_f32_gpu(cand_raws_ptr + cand_idx * Int64(4), my_win_raw)

            cute.arch.sync_threads()
            if tidx == Int32(0):
                ctr_addr = counters_ptr + Int64(m_tile) * Int64(4)
                old = _atom_acq_rel_gpu_add_i32(ctr_addr, Int32(1))
                is_last = Int32(0)
                if old == Int32(num_e_groups - 1):
                    is_last = Int32(1)
                    _st_relaxed_gpu_i32(ctr_addr, Int32(0))
                s_flag[0] = is_last
            cute.arch.sync_threads()

            # Stage-2 Global Top-K across all num_e_groups * top_k candidates (L2-resident)
            if s_flag[0] == Int32(1):
                c_keys = cute.make_rmem_tensor(cute.make_layout((slots_per_lane,)), Uint64)
                c_raws = cute.make_rmem_tensor(cute.make_layout((slots_per_lane,)), Float32)

                for r_pass in cutlass.range_constexpr(row_passes):
                    t_loc = warp + Int32(r_pass * k_warps)
                    if t_loc < valid_rows:
                        tok = row_base + t_loc
                        tok_cand_base = Int64(tok) * Int64(num_cands)
                        for s_idx in cutlass.range_constexpr(slots_per_lane):
                            cidx = Int32(s_idx * 32) + lane
                            if cidx < Int32(num_cands):
                                c_keys[s_idx] = _ldg_u64_gpu(
                                    cand_keys_ptr + (tok_cand_base + Int64(cidx)) * Int64(8)
                                )
                                c_raws[s_idx] = _ldg_f32_gpu(
                                    cand_raws_ptr + (tok_cand_base + Int64(cidx)) * Int64(4)
                                )
                            else:
                                c_keys[s_idx] = Uint64(0)
                                c_raws[s_idx] = Float32(0.0)

                        my_final_id = Int32(0)
                        my_final_raw = Float32(0.0)
                        for kk in cutlass.range_constexpr(top_k):
                            best_k = c_keys[0]
                            best_r = c_raws[0]
                            for s_idx in cutlass.range_constexpr(1, slots_per_lane):
                                if c_keys[s_idx] > best_k:
                                    best_k = c_keys[s_idx]
                                    best_r = c_raws[s_idx]
                            hi = Uint32(best_k >> Uint64(32))
                            max_hi = _redux_max_u32(hi)
                            lo_cand = Uint32(0)
                            if hi == max_hi:
                                lo_cand = Uint32(best_k & Uint64(0xFFFF))
                            max_lo = _redux_max_u32(lo_cand)
                            win_key = (Uint64(max_hi) << Uint64(32)) | Uint64(max_lo)
                            raw_bits = Uint32(0)
                            if best_k == win_key:
                                raw_bits = _f32_to_u32(best_r)
                            win_raw = _u32_to_f32(_redux_or_u32(raw_bits))
                            for s_idx in cutlass.range_constexpr(slots_per_lane):
                                if c_keys[s_idx] == win_key:
                                    c_keys[s_idx] = Uint64(0)
                            if lane == Int32(kk):
                                my_final_id = Int32(65535) - Int32(max_lo)
                                my_final_raw = win_raw

                        norm_in = Float32(0.0)
                        if lane < Int32(top_k):
                            norm_in = my_final_raw
                        red_norm = _warp_sum_f32(norm_in)
                        if lane < Int32(top_k):
                            w_f32 = _fp64_route_weight(my_final_raw, red_norm, routed_scale)
                            out_idx = Int64(tok) * Int64(top_k) + Int64(lane)
                            _stg_i32(out_ids_ptr + out_idx * Int64(4), my_final_id)
                            if const_expr(self.out_bf16):
                                _stg_bf16_from_f32(out_wts_ptr + out_idx * Int64(2), w_f32)
                            else:
                                _stg_f32(out_wts_ptr + out_idx * Int64(4), w_f32)


Step5RouterTopkCute.kernel.set_name_prefix(
    Step5RouterTopkCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

# Tactic tuple: (k_warps, ksplit, swap_ab, experts_per_group, row_tiles)
RouterTactic = tuple[int, int, bool, int, int]


def default_router_tactic(num_rows: int, k_extent: int = 4096) -> RouterTactic:
    """Return ``(k_warps, ksplit, swap_ab, experts_per_group, row_tiles)`` tuned on GB300 SM103."""
    if num_rows <= 8:
        return (8, 8, True, 32, 1)
    if num_rows <= 16:
        return (16, 4, True, 32, 1)
    if num_rows <= 32:
        return (16, 2, True, 32, 1)
    if num_rows <= 128:
        return (16, 1, True, 32, 1)
    return (8, 1, False, 32, 1)


@dataclass
class Step5RouterTopkRuntime:
    device: torch.device
    num_experts: int
    k_extent: int
    max_tokens: int
    max_top_k: int
    cand_keys: torch.Tensor
    cand_raws: torch.Tensor
    counters: torch.Tensor
    cache: dict
    v2: Any = None

    @classmethod
    def create(
        cls,
        device: torch.device,
        num_experts: int = 352,
        k_extent: int = 4096,
        max_tokens: int = MAX_ROUTER_CUTE_ROWS,
        max_top_k: int = 10,
    ) -> "Step5RouterTopkRuntime":
        max_e_groups = num_experts // 16
        max_cands = max_e_groups * max_top_k
        cand_keys = torch.empty((max_tokens, max_cands), dtype=torch.uint64, device=device)
        cand_raws = torch.empty((max_tokens, max_cands), dtype=torch.float32, device=device)
        counters = torch.zeros(((max_tokens + 7) // 8,), dtype=torch.int32, device=device)
        v2 = None
        if num_experts == 352 and k_extent == 4096:
            from .step5_router_v2_cute import Step5RouterV2Runtime

            v2 = Step5RouterV2Runtime.create(
                device=device,
                num_experts=num_experts,
                k_extent=k_extent,
                max_tokens=max_tokens,
            )
        return cls(
            device=device,
            num_experts=num_experts,
            k_extent=k_extent,
            max_tokens=max_tokens,
            max_top_k=max_top_k,
            cand_keys=cand_keys,
            cand_raws=cand_raws,
            counters=counters,
            cache={},
            v2=v2,
        )

    def workspace_bytes(self) -> int:
        extra = (
            self.v2.logits.numel() * self.v2.logits.element_size()
            + self.v2.counter.numel() * self.v2.counter.element_size()
            if self.v2 is not None
            else 0
        )
        return (
            self.cand_keys.numel() * self.cand_keys.element_size()
            + self.cand_raws.numel() * self.cand_raws.element_size()
            + self.counters.numel() * self.counters.element_size()
            + extra
        )

    def warmup(self, top_k: int = 8, out_bf16_modes: tuple[bool, ...] = (True, False)) -> None:
        """Pre-compile all decode tactics (B <= 64) eagerly outside CUDA graph capture."""
        if self.v2 is not None and top_k == 8:
            for max_m in (1, 4, 8):
                self.v2._compile_gemv_pdl(max_m, 1, 16)
            self.v2._compile_mma_pdl(16, 16)
            for out_bf16 in out_bf16_modes:
                self.v2._compile_topk1(top_k, out_bf16)
            if any(out_bf16_modes):
                self.v2._compile_topk1(top_k, True, accurate_tanh=True)
        for b in (1, 16, 32, 64):
            if b > self.max_tokens:
                continue
            k_warps, ksplit, swap_ab, epg, row_tiles = default_router_tactic(b, self.k_extent)
            for out_bf16 in out_bf16_modes:
                self._get_compiled(top_k, k_warps, ksplit, swap_ab, epg, row_tiles, out_bf16)

    def _get_compiled(
        self,
        top_k: int,
        k_warps: int,
        ksplit: int,
        swap_ab: bool,
        experts_per_group: int,
        row_tiles: int,
        out_bf16: bool,
    ):
        key = (top_k, k_warps, ksplit, swap_ab, experts_per_group, row_tiles, out_bf16)
        fn = self.cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"Warm up Step5RouterTopkCute{key} before CUDA graph capture")
            kern = Step5RouterTopkCute(
                num_experts=self.num_experts,
                k_extent=self.k_extent,
                top_k=top_k,
                k_warps=k_warps,
                ksplit=ksplit,
                swap_ab=swap_ab,
                experts_per_group=experts_per_group,
                row_tiles=row_tiles,
                out_bf16=out_bf16,
            )
            anchor = _dev_anchor(self.device)
            fn = cute.compile(
                kern,
                from_dlpack(anchor, assumed_align=4),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(1),
                Int32(1),
                Float32(3.0),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            self.cache[key] = fn
        return fn

    def __call__(
        self,
        x_bf16: torch.Tensor,
        w_bf16: torch.Tensor,
        bias_fp32: torch.Tensor,
        *,
        top_k: int = 8,
        routed_scaling_factor: float = 3.0,
        out_bf16: bool = True,
        tactic: Optional[RouterTactic] = None,
        out_ids: Optional[torch.Tensor] = None,
        out_wts: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not x_bf16.is_contiguous():
            x_bf16 = x_bf16.contiguous()
        num_rows, k = x_bf16.shape
        assert k == self.k_extent, f"Expected K={self.k_extent}, got {k}"
        assert w_bf16.shape == (self.num_experts, self.k_extent)
        assert bias_fp32.shape == (self.num_experts,)
        assert 1 <= num_rows <= self.max_tokens and 1 <= top_k <= self.max_top_k

        if tactic is None and self.v2 is not None and top_k == 8:
            use_mma = num_rows > 8
            return self.v2.run_pdl2(
                x_bf16,
                w_bf16,
                bias_fp32,
                top_k=top_k,
                routed_scaling_factor=routed_scaling_factor,
                out_bf16=out_bf16,
                epg=16 if use_mma else 1,
                k_warps=16,
                use_mma=use_mma,
                out_ids=out_ids,
                out_wts=out_wts,
            )

        if tactic is None:
            k_warps, ksplit, swap_ab, epg, row_tiles = default_router_tactic(
                num_rows, self.k_extent
            )
        else:
            k_warps, ksplit, swap_ab, epg, row_tiles = tactic

        bm = 8 if swap_ab else (16 * row_tiles)
        m_tiles = (num_rows + bm - 1) // bm

        if out_ids is None:
            out_ids = torch.empty((num_rows, top_k), dtype=torch.int32, device=self.device)
        if out_wts is None:
            wt_dtype = torch.bfloat16 if out_bf16 else torch.float32
            out_wts = torch.empty((num_rows, top_k), dtype=wt_dtype, device=self.device)

        fn = self._get_compiled(top_k, k_warps, ksplit, swap_ab, epg, row_tiles, out_bf16)
        fn(
            _dev_anchor(self.device),
            x_bf16.data_ptr(),
            w_bf16.data_ptr(),
            bias_fp32.data_ptr(),
            self.cand_keys.data_ptr(),
            self.cand_raws.data_ptr(),
            self.counters.data_ptr(),
            out_ids.data_ptr(),
            out_wts.data_ptr(),
            num_rows,
            m_tiles,
            float(routed_scaling_factor),
        )
        return out_ids, out_wts
