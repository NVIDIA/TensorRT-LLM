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
"""The DSpark drafter's q | k | v projection with the q / k RMSNorm + NeoX RoPE + paged K / V append in its epilogue.

One launch of an MXFP8 decode GEMV on tcgen05, `qkv[M, N] = x[M, K] @ W[N, K]^T` for a bf16 `x` of at most 8
rows quantized to MXFP8 in the kernel (as `torch.ops.trtllm.mxfp8_quantize(x, True)` does) and an MXFP8 weight
(E4M3 rows, 128x4-swizzled UE8M0 scales). The weight is the MMA's A operand (128 output features per CTA, staged in
TMEM), the activation is B (8 token columns), fp32 accumulation in TMEM. A cluster of 4 CTAs shares one 128-row
weight tile (one head); rank r streams the contiguous k-tiles [r * T, (r + 1) * T) through a RING-stage ring and owns
head dims [32 r, 32 r + 32): the other ranks st.async their fp32 partials of those rows into its shared memory, and the
owner adds the 4 partials in rank order and stores the bf16 row. This is the arithmetic of the targets' plain split-4
MXFP8 GEMV (the same quantization, MMA order and rank-order sum), so `qkv` is that GEMV's output bit for bit.

From the bf16 rows, in the same launch, the owners of a q or k head run the per-head RMSNorm and the NeoX RoPE over the
leading 64 dims exactly as ops/dspark/dspark_qk_norm_rope does (and so the stock flashinfer RMSNorm + RoPE): the 8 dims
of each lane group summed in order from 0, then adjacent groups, then the 4 ranks' sums as (r0 + r1) + (r2 + r3)
after one cluster exchange of the 32-dim partials; ranks 0 / 1 also exchange their rows, the rotation partners of
each other's dims. They write q / k, and (`append`) the k rows and the v heads' rows into the layer's paged HND cache
[pages, 2, NKV, PS, 128] where flashinfer's append_paged_kv_cache would: page kv_indices[kv_indptr[b] + pos // PS],
slot pos % PS, with b = batch_indices[row] and pos = positions[row].

Warps: 0 weight TMA, 1 grid wait and dependent release, 2 TMEM allocation + scale copies + MMA, 3 idle, 4-7 the
activation quantization, then the epilogue (warp 4 + i reads TMEM lanes 32 i .. 32 i + 31).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cutlass import dsl_user_op
from cutlass.experimental import primitives as prims

SPLIT = 4  # capacity: fixed: the cluster size (one 32-dim slice of a 128-dim head per rank)
HEAD_DIM = 128  # capacity: fixed: one head per 128-row weight tile
ROTARY_DIM = 64  # capacity: fixed: the NeoX rotary dims (ranks 0 / 1)
CTA_M = 128  # capacity: fixed: a kernel tile constant (weight rows per CTA = the MMA's M)
MMA_N = 8  # capacity: fixed: token columns
CTA_K = 128  # capacity: fixed: a kernel tile constant (one k-tile: 128 E4M3 bytes per row = one 128-byte swizzle row)
MMA_INST_K = 32
# 4 MMAs per k-tile, one per scale byte of the atom.
K_BLOCKS = CTA_K // MMA_INST_K  # capacity: fixed: a kernel tile constant
THREADS = 256
SF_ATOM_BYTES = 512
SF_ATOM_U16 = SF_ATOM_BYTES // 2
SF_COLS = 4  # TMEM columns of one scale atom
W_TILE_BYTES = CTA_M * CTA_K
EVICT_FIRST = 0x12F0000000000000
A_COLS_PER_MMA = MMA_INST_K // 4  # TMEM columns of one 128 x K32 E4M3 granule of A
ACC_COLS = 16  # TMEM columns of the accumulator (MMA_N used)

a_dtype = cutlass.Float8E4M3FN
b_dtype = cutlass.Float8E4M3FN


def num_k_tiles(k_in: int) -> int:
    return k_in // CTA_K


def a_col0(my_tiles: int) -> int:
    # [acc | SFA per k-tile | one SFB slot (reused in issue order) | A: 32 columns (128 x 128 E4M3) per k-tile]
    return (ACC_COLS + (my_tiles + 1) * SF_COLS + 31) // 32 * 32


def tmem_cols(my_tiles: int) -> int:
    need = a_col0(my_tiles) + my_tiles * K_BLOCKS * A_COLS_PER_MMA
    cols = 32
    while cols < need:
        cols *= 2
    return cols


def smem_bytes(ring: int, my_tiles: int) -> int:
    """Shared memory of one CTA (the weight ring, the quantized activation, the partial mailbox, barriers)."""
    return (
        ring * (W_TILE_BYTES + SF_ATOM_BYTES)
        + my_tiles * (MMA_N * CTA_K + SF_ATOM_BYTES)
        + SPLIT * (CTA_M // SPLIT) * (MMA_N + 4) * 4
        + 4 * 8 * 4
        + 32 * 8 * 4
        + 1024
    )


@dsl_user_op
def _mapa_u32(smem_ptr, peer, *, loc=None, ip=None):
    """The shared::cluster address of this CTA's shared-memory location in cluster CTA `peer`."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(), [smem_ptr.toint(loc=loc, ip=ip).ir_value(), cutlass.Int32(peer).ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", has_side_effects=False,
            is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


@dsl_user_op
def _st_async_v4(dst, w0, w1, w2, w3, mbar, *, loc=None, ip=None):
    """st.async of four int32 words to a shared::cluster address, completing `mbar` there by 16 bytes."""
    from cutlass._mlir.dialects import llvm as _llvm

    _llvm.inline_asm(
        None,
        [cutlass.Int32(dst).ir_value(loc=loc, ip=ip), cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
         cutlass.Int32(w1).ir_value(loc=loc, ip=ip), cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
         cutlass.Int32(w3).ir_value(loc=loc, ip=ip), cutlass.Int32(mbar).ir_value(loc=loc, ip=ip)],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [$0], {$1, $2, $3, $4}, [$5];", "r,r,r,r,r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _ld_shared_v4_f32(smem_ptr, *, loc=None, ip=None):
    """ld.shared.v4.f32 of four fp32 at a 16-byte-aligned shared-memory pointer."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.f32()] * 4), [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", has_side_effects=True,
        is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip
    return [
        cutlass.Float32(_llvm.extractvalue(_T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def _test_wait_cluster(mbar, parity, *, loc=None, ip=None):
    """mbarrier.test_wait.parity.acquire.cluster on a barrier of this CTA completed by other CTAs' st.async."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    done = cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(), [mbar.toint(loc=loc, ip=ip).ir_value(), cutlass.Int32(parity).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\tmbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2;\n\t"
            "selp.u32 $0, 1, 0, p;\n\t}", "=r,r,r,~{memory}", has_side_effects=True,
            is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip
    return done != cutlass.Int32(0)


@dsl_user_op
def _absmax(acc, v, *, loc=None, ip=None):
    """max(acc, |v|)."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Float32(
        _llvm.inline_asm(
            _T.f32(), [cutlass.Float32(acc).ir_value(loc=loc, ip=ip), cutlass.Float32(v).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .f32 a;\n\tabs.f32 a, $2;\n\tmax.f32 $0, $1, a;\n\t}", "=f,f,f", has_side_effects=False,
            is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


@dsl_user_op
def _rcp_approx_ftz(x, *, loc=None, ip=None):
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Float32(
        _llvm.inline_asm(
            _T.f32(), [cutlass.Float32(x).ir_value(loc=loc, ip=ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f",
            has_side_effects=False, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


@dsl_user_op
def _e4m3x4(v0, v1, v2, v3, *, loc=None, ip=None):
    """Four f32 to E4M3 (RN, satfinite), packed little-endian into one int32 word (v0 in the low byte)."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(), [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
            "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f",
            has_side_effects=False, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


@dsl_user_op
def _ld_global_s32(addr, *, loc=None, ip=None):
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)], "ld.global.s32 $0, [$1];", "=r,l",
            has_side_effects=True, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


@dsl_user_op
def _ld_global_f32(addr, *, loc=None, ip=None):
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Float32(
        _llvm.inline_asm(
            _T.f32(), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)], "ld.global.f32 $0, [$1];", "=f,l",
            has_side_effects=True, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


@dsl_user_op
def _bf16_bits(x, *, loc=None, ip=None):
    """bf16(x) (RN) as the fp32 bit pattern of the rounded value."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(), [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h, z;\n\tcvt.rn.bf16.f32 h, $1;\n\tmov.b16 z, 0;\n\tmov.b32 $0, {z, h};\n\t}", "=r,f",
            has_side_effects=False, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


def _bf16_round(x):
    return _bf16_bits(x).bitcast(cutlass.Float32)


@dsl_user_op
def _f32_asm(op, *args, loc=None, ip=None):
    """One rounded fp32 PTX op (`add.rn`, `mul.rn`, `fma.rn`, `rsqrt.approx.ftz`, `neg`) on fp32 operands:
    explicit, so nothing is contracted or reordered."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    regs = ", ".join(f"${i + 1}" for i in range(len(args)))
    return cutlass.Float32(
        _llvm.inline_asm(
            _T.f32(), [cutlass.Float32(a).ir_value(loc=loc, ip=ip) for a in args], f"{op}.f32 $0, {regs};",
            "=f" + ",f" * len(args), has_side_effects=False, is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


@dsl_user_op
def _st_global_b16(addr, value, *, loc=None, ip=None):
    """st.global.b16 of the low 16 bits of an int32 word."""
    from cutlass._mlir.dialects import llvm as _llvm

    _llvm.inline_asm(
        None, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(value).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.b16 [$0], h;\n\t}", "l,r", has_side_effects=True,
        is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _ld_global_u16(addr, *, loc=None, ip=None):
    """ld.global.u16 zero-extended into an int32 word."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h;\n\tld.global.u16 h, [$1];\n\tcvt.u32.u16 $0, h;\n\t}", "=r,l",
            has_side_effects=True, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


def _bf16_hi_f32(bits16):
    """The fp32 value of a bf16 given as the low 16 bits of an int32."""
    return (bits16 << cutlass.Int32(16)).bitcast(cutlass.Float32)


@cute.kernel
def m31_mx_gemv_qk_norm_rope_kernel(
    tma_desc_w: cutlass.GridConstant[cuda.TensorMap],  # W [N, K] E4M3 as bytes, box 128 x 128
    tma_desc_wsf: cutlass.GridConstant[
        cuda.TensorMap
    ],  # W scale atoms [N / 128 * K / 128, 256] u16
    y: cutlass.Array,  # qkv out [M * N] bf16, token-major
    x_words: cutlass.Array,  # the bf16 activation [M, K] as int32 words
    num_tokens: cutlass.Int32,
    n_out: cutlass.Constexpr[int],
    k_in: cutlass.Constexpr[int],
    ring: cutlass.Constexpr[int],
    q_out: cutlass.Int64,  # bf16 [M, hq * 128]
    k_out: cutlass.Int64,  # bf16 [M, hkv * 128]
    cache: cutlass.Int64,  # bf16 paged cache [pages, 2, hkv, page_size, 128] (append)
    batch_indices: cutlass.Int64,  # int32 [M] (append)
    append_positions: cutlass.Int64,  # int32 [M] (append)
    kv_indices: cutlass.Int64,  # int32 page ids (append)
    kv_indptr: cutlass.Int64,  # int32 [batch + 1] (append)
    positions: cutlass.Int64,  # int32 [M] RoPE positions
    cos_sin: cutlass.Int64,  # fp32 [positions, 64] cos | sin rows
    q_weight: cutlass.Int64,  # bf16 [128]
    k_weight: cutlass.Int64,  # bf16 [128]
    cos_sin_stride: cutlass.Int64,  # floats between cos | sin rows
    page_stride: cutlass.Int64,  # elements between cache pages
    page_size: cutlass.Int32,
    hq: cutlass.Int32,
    hkv: cutlass.Int32,
    append: cutlass.Int32,  # 0: no cache writes (the four index tables are then read but unused)
    eps: cutlass.Float32,
):
    k_tiles = num_k_tiles(k_in)
    x_tile_bytes = MMA_N * CTA_K
    my_tiles = k_tiles // SPLIT
    rows_per_rank = CTA_M // SPLIT
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    warp_id = cute.arch.warp_idx()
    rank = cute.arch.block_idx_in_cluster()
    tma_ptr_w = tma_desc_w.get_ptr()
    tma_ptr_wsf = tma_desc_wsf.get_ptr()
    n_tile = bx // cutlass.Int32(SPLIT)
    m_offset = n_tile * cutlass.Int32(CTA_M)

    smem_a = cutlass.Array(
        cutlass.Uint8, ring * W_TILE_BYTES, space=cutlass.AddressSpace.smem, alignment=1024
    )
    smem_b = cutlass.Array(
        cutlass.Uint8, my_tiles * x_tile_bytes, space=cutlass.AddressSpace.smem, alignment=1024
    )
    smem_sfa = cutlass.Array(
        cutlass.Uint8, ring * SF_ATOM_BYTES, space=cutlass.AddressSpace.smem, alignment=128
    )
    smem_sfb = cutlass.Array(
        cutlass.Uint8, my_tiles * SF_ATOM_BYTES, space=cutlass.AddressSpace.smem, alignment=128
    )
    w_full = cutlass.Array(cutlass.Int64, ring, space=cutlass.AddressSpace.smem, alignment=8)
    mma_done = cutlass.Array(cutlass.Int64, ring, space=cutlass.AddressSpace.smem, alignment=8)
    act_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    acc_done = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    reduce_ready = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)
    # Partials of the rows this rank owns: [source rank][row][token] fp32 (its own slot stays unused). Rows are padded
    # to MMA_N + 4 words: the owner's 16-byte row reads (lane = row) then hit all 32 banks once per 8 lanes.
    mb_stride = MMA_N + 4
    mailbox = cutlass.Array(
        cutlass.Float32,
        SPLIT * rows_per_rank * mb_stride,
        space=cutlass.AddressSpace.smem,
        alignment=16,
    )
    # The 4 ranks' 32-dim sums of squares by [rank][token], and the rotation partner rank's bf16 rows (as fp32) by
    # [lane][token]; both completed on epi_full by the peers' st.async.
    epi_p = cutlass.Array(cutlass.Float32, 4 * 8, space=cutlass.AddressSpace.smem, alignment=16)
    epi_x = cutlass.Array(cutlass.Float32, 32 * 8, space=cutlass.AddressSpace.smem, alignment=16)
    epi_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)

    if warp_id == 0:
        prims.prefetch_tensormap(tma_ptr_w)
        prims.prefetch_tensormap(tma_ptr_wsf)
        if prims.elect_sync():
            for s in cutlass.range_constexpr(ring):
                prims.mbarrier_init(w_full.subview(s), 1)
                prims.mbarrier_init(mma_done.subview(s), 1)
            prims.mbarrier_init(act_full, 1)
            prims.mbarrier_init(acc_done, 1)
            # Completed by the peers' st.async bytes; this CTA's own arrival carries the expected count.
            prims.mbarrier_init(reduce_ready, 1)
            prims.mbarrier_arrive_expect_tx(reduce_ready, (SPLIT - 1) * rows_per_rank * MMA_N * 4)
            # A q / k head (n_tile < hq + hkv): the 4 ranks' 8 sums (32 B each), and on ranks 0 / 1 the partner's
            # 32 rows x 8 tokens of fp32 (1 KB). A v head exchanges nothing.
            prims.mbarrier_init(epi_full, 1)
            if n_tile < hq + hkv:
                if rank < cutlass.Int32(2):
                    prims.mbarrier_arrive_expect_tx(epi_full, 4 * 8 * 4 + 32 * 8 * 4)
                else:
                    prims.mbarrier_arrive_expect_tx(epi_full, 4 * 8 * 4)
    if warp_id == 2:
        prims.tcgen05_alloc(tmem_ptr_i32, tmem_cols(my_tiles))
        prims.tcgen05_relinquish_alloc_permit()
    prims.fence_mbarrier_init()
    prims.barrier_cluster_arrive_relaxed()
    prims.barrier_cluster_wait()
    prims.barrier_cta_sync(0)

    if warp_id == 0:
        if prims.elect_sync():
            for i in cutlass.range_constexpr(ring, my_tiles):
                k_global = rank * cutlass.Int32(my_tiles) + cutlass.Int32(i)
                prims.cp_async_bulk_tensor_prefetch(
                    tma_ptr_w, [k_global * cutlass.Int32(CTA_K), m_offset], []
                )
            if cutlass.const_expr((n_out // CTA_M) * SPLIT >= 80):
                # Wide grids launch in part only after the predecessor frees its SMs, which loses their pre-wait
                # weight prefetch: the CTAs of the first half also stage their partner's (bx + grid / 2) weights into
                # L2.
                if bx < cutlass.Int32((n_out // CTA_M) * SPLIT // 2):
                    pb = bx + cutlass.Int32((n_out // CTA_M) * SPLIT // 2)
                    p_rank = pb % cutlass.Int32(SPLIT)
                    p_m_offset = (pb // cutlass.Int32(SPLIT)) * cutlass.Int32(CTA_M)
                    for i in cutlass.range_constexpr(my_tiles):
                        p_k = p_rank * cutlass.Int32(my_tiles) + cutlass.Int32(i)
                        prims.cp_async_bulk_tensor_prefetch(
                            tma_ptr_w, [p_k * cutlass.Int32(CTA_K), p_m_offset], []
                        )
            for i in cutlass.range_constexpr(my_tiles):
                stage = i % ring
                if cutlass.const_expr(i >= ring):
                    while not cute.arch.mbarrier_try_wait(
                        mma_done.subview(stage).data_ptr(), (i // ring - 1) % 2
                    ):
                        pass
                k_global = rank * cutlass.Int32(my_tiles) + cutlass.Int32(i)
                prims.mbarrier_arrive_expect_tx(w_full.subview(stage), W_TILE_BYTES + SF_ATOM_BYTES)
                prims.cp_async_bulk_tensor_shared_cta_global(
                    smem_a.subview(stage * W_TILE_BYTES),
                    tma_ptr_w,
                    (k_global * cutlass.Int32(CTA_K), m_offset),
                    w_full.subview(stage),
                    l2_cache_hint=EVICT_FIRST,
                )
                prims.cp_async_bulk_tensor_shared_cta_global(
                    smem_sfa.subview(stage * SF_ATOM_BYTES),
                    tma_ptr_wsf,
                    (cutlass.Int32(0), n_tile * cutlass.Int32(k_tiles) + k_global),
                    w_full.subview(stage),
                    l2_cache_hint=EVICT_FIRST,
                )
    elif warp_id == 1:
        prims.griddepcontrol(prims.GridDepAction.WAIT)
        # Dependents launch once this grid's own dependency is satisfied (not at entry): consumers that read step
        # metadata or caches before their own grid wait rely on every grid ahead of them having passed its wait.
        prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)
    elif warp_id == 2:
        tmem_raw = tmem_ptr_i32.load()
        idesc = prims.Tcgen05MxInstrDesc.build(
            a_dtype=a_dtype, b_dtype=b_dtype, scale_format=1, n_dim=MMA_N, m_dim=CTA_M
        )
        # A is staged in TMEM: before the grid wait, each weight k-tile and its scale atom are copied into TMEM as
        # they land (copies of a stage refilled later commit to its mma_done). Once the activation lands, its scale
        # atoms are copied and the MMAs read A from TMEM.
        base_row = tmem_raw >> 16
        base_col = tmem_raw & 0xFFFF
        sfa_col0 = base_col + ACC_COLS
        sfb_col0 = sfa_col0 + my_tiles * SF_COLS
        a_base = tmem_raw + cutlass.Int32(a_col0(my_tiles))
        s2t_shape, s2t_multicast = prims.S2TCopyMode.S2T_32x128b_WARPX4
        for i in cutlass.range_constexpr(my_tiles):
            stage = i % ring
            while not cute.arch.mbarrier_try_wait(
                w_full.subview(stage).data_ptr(), (i // ring) % 2
            ):
                pass
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            desc_a = prims.Tcgen05SmemDesc.build(
                smem_a.subview(stage * W_TILE_BYTES), leading_byte_offset=16, stride_byte_offset=1024,
                base_offset=0, layout=2,
            )  # fmt: skip
            desc_sfa = prims.Tcgen05SmemDesc.build(
                smem_sfa.subview(stage * SF_ATOM_BYTES), leading_byte_offset=16, stride_byte_offset=128,
                base_offset=0, layout=0,
            )  # fmt: skip
            if prims.elect_sync():
                for kb in cutlass.range_constexpr(K_BLOCKS):
                    prims.tcgen05_cp(
                        prims.Tcgen05CpShape.SHAPE_128X256B,
                        cutlass.inttoptr(
                            a_base + cutlass.Int32((i * K_BLOCKS + kb) * A_COLS_PER_MMA),
                            6,
                            cutlass.Int32,
                        ),
                        desc_a + ((MMA_INST_K >> 4) * kb),
                        group=prims.CTAGroup.CTA_1,
                    )
                prims.tcgen05_cp(
                    s2t_shape,
                    cutlass.inttoptr((base_row << 16) | (sfa_col0 + i * SF_COLS), 6, cutlass.Int32),
                    desc_sfa, multicast=s2t_multicast,
                )  # fmt: skip
                if cutlass.const_expr(i + ring < my_tiles):
                    prims.tcgen05_commit(mma_done.subview(stage))
        # Completed by a thread's arrive, so poll with test_wait: a suspended try_wait wakes late on those.
        while not cute.arch.mbarrier_test_wait(act_full.data_ptr(), 0):
            pass
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        if prims.elect_sync():
            for i in cutlass.range_constexpr(my_tiles):
                desc_sfb = prims.Tcgen05SmemDesc.build(
                    smem_sfb.subview(i * SF_ATOM_BYTES), leading_byte_offset=16, stride_byte_offset=128,
                    base_offset=0, layout=0,
                )  # fmt: skip
                desc_b = prims.Tcgen05SmemDesc.build(
                    smem_b.subview(i * x_tile_bytes), leading_byte_offset=16, stride_byte_offset=1024,
                    base_offset=0, layout=2,
                )  # fmt: skip
                sfa_tmem = cutlass.inttoptr(
                    (base_row << 16) | (sfa_col0 + i * SF_COLS), 6, cutlass.Int32
                )
                sfb_tmem = cutlass.inttoptr((base_row << 16) | sfb_col0, 6, cutlass.Int32)
                prims.tcgen05_cp(s2t_shape, sfb_tmem, desc_sfb, multicast=s2t_multicast)
                for kb in cutlass.range_constexpr(K_BLOCKS):
                    prims.tcgen05_mma_block_scale(
                        prims.MMABlockScaleKind.MXF8F6F4, prims.CTAGroup.CTA_1,
                        cutlass.inttoptr(tmem_raw, 6, cutlass.Float32),
                        cutlass.inttoptr(
                            a_base + cutlass.Int32((i * K_BLOCKS + kb) * A_COLS_PER_MMA), 6, cutlass.Int32
                        ),
                        desc_b + ((MMA_INST_K >> 4) * kb), idesc.set_sf_ids(a_sf_id=kb, b_sf_id=kb),
                        i > 0 or kb > 0,
                        sfa_tmem, sfb_tmem,
                    )  # fmt: skip
        if prims.elect_sync():
            prims.tcgen05_commit(acc_done)
    elif warp_id >= 4:
        lane = tx % 32
        row = (warp_id % 4) * 32 + lane
        # The epilogue's global loads, issued by every epilogue warp right after its grid wait so they land under the
        # quantization and the MMA, branch-free (every address valid: rows past num_tokens read the last row; the op
        # points unused tables at zeros): the norm weights of dim d (as owner) and of its rotation partner, each
        # token's position and cos / sin of lane, and its cache page and slot.
        prims.griddepcontrol(prims.GridDepAction.WAIT)
        qk_d = rank * cutlass.Int32(32) + lane
        qk_isq = n_tile < hq
        qk_wb = cutlass.select_(qk_isq, q_weight, k_weight)
        qk_wd = _bf16_hi_f32(_ld_global_u16(qk_wb + cutlass.Int64(qk_d) * cutlass.Int64(2)))
        qk_wp = _bf16_hi_f32(
            _ld_global_u16(qk_wb + cutlass.Int64(qk_d ^ cutlass.Int32(32)) * cutlass.Int64(2))
        )
        qk_te = [
            cutlass.Int64(cutlass.select_(cutlass.Int32(t) < num_tokens, cutlass.Int32(t), num_tokens - 1))
            * cutlass.Int64(4)
            for t in range(MMA_N)
        ]  # fmt: skip
        qk_pos = [_ld_global_s32(positions + qk_te[t]) for t in range(MMA_N)]
        qk_ab = [_ld_global_s32(batch_indices + qk_te[t]) for t in range(MMA_N)]
        qk_ap = [_ld_global_s32(append_positions + qk_te[t]) for t in range(MMA_N)]
        qk_csa = [
            cos_sin
            + (cutlass.Int64(qk_pos[t]) * cos_sin_stride + cutlass.Int64(lane)) * cutlass.Int64(4)
            for t in range(MMA_N)
        ]
        qk_c = [_ld_global_f32(qk_csa[t]) for t in range(MMA_N)]
        qk_sn = [_ld_global_f32(qk_csa[t] + cutlass.Int64(32 * 4)) for t in range(MMA_N)]
        qk_pb = [
            _ld_global_s32(kv_indptr + cutlass.Int64(qk_ab[t]) * cutlass.Int64(4))
            for t in range(MMA_N)
        ]
        qk_page = [
            _ld_global_s32(
                kv_indices + cutlass.Int64(qk_pb[t] + qk_ap[t] // page_size) * cutlass.Int64(4)
            )
            for t in range(MMA_N)
        ]
        # Element offset of row d of this tile's head (k: plane 0, v: plane 1) at each token's slot.
        qk_dst = [
            cutlass.Int64(qk_page[t]) * page_stride
            + cutlass.Int64(((n_tile - hq) * page_size + qk_ap[t] % page_size) * cutlass.Int32(128) + qk_d)
            for t in range(MMA_N)
        ]  # fmt: skip
        # The bf16 activation of this CTA's k-tiles to MXFP8 in shared memory, as torch.ops.trtllm.mxfp8_quantize(x,
        # True) does (UE8M0 = round-up(qz_amax * rcp(448)), E4M3 RN-satfinite): one 32-element block (token qz_t,
        # k-tile qz_i, block qz_kb) per thread and round, the E4M3 bytes into the 128-byte-swizzled B tile, the
        # qz_scale byte into the tile's qz_scale atom.
        qz_tid = tx - cutlass.Int32(128)
        qz_b_words = cutlass.Array(smem_b.data_ptr(0), shape=(my_tiles * x_tile_bytes // 4,), dtype=cutlass.Int32,
                                   alignment=16)  # fmt: skip
        qz_items = my_tiles * K_BLOCKS * MMA_N
        qz_rounds = (qz_items + 127) // 128
        # A group's loads first (clamped to a valid row), then its math: one L2 round trip per group of QZ_GROUP
        # rounds instead of one per round, without holding every round's data in registers.
        QZ_GROUP = qz_rounds if qz_rounds <= 8 else 4
        qz_loaded = []
        for qz_r in cutlass.range_constexpr(qz_rounds):
            qz_item = qz_tid + cutlass.Int32(qz_r * 128)
            qz_t = qz_item % cutlass.Int32(MMA_N)
            qz_kb = (qz_item // cutlass.Int32(MMA_N)) % cutlass.Int32(K_BLOCKS)
            qz_i = qz_item // cutlass.Int32(MMA_N * K_BLOCKS)
            if cutlass.const_expr(qz_r * 128 + 127 >= qz_items):
                qz_i = cutlass.select_(qz_item < cutlass.Int32(qz_items), qz_i, cutlass.Int32(0))
            qz_k_global = rank * cutlass.Int32(my_tiles) + qz_i
            qz_t_ld = cutlass.select_(qz_t < num_tokens, qz_t, cutlass.Int32(0))
            qz_x_base = (
                qz_t_ld * cutlass.Int32(k_in // 2)
                + qz_k_global * cutlass.Int32(CTA_K // 2)
                + qz_kb * cutlass.Int32(MMA_INST_K // 2)
            )
            qz_vecs = [
                x_words.load(idx=qz_x_base + cutlass.Int32(qz_v * 4), vector_size=4, alignment=16)
                for qz_v in range(4)
            ]
            qz_loaded.append((qz_item, qz_t, qz_kb, qz_i, qz_vecs))
            if cutlass.const_expr((qz_r + 1) % QZ_GROUP == 0 or qz_r + 1 == qz_rounds):
                for qz_g in cutlass.range_constexpr(len(qz_loaded)):
                    qz_item, qz_t, qz_kb, qz_i, qz_vecs = qz_loaded[qz_g]
                    qz_vals = []
                    qz_amax = cutlass.Float32(0.0)
                    for qz_v in cutlass.range_constexpr(4):
                        for qz_e4 in cutlass.range_constexpr(4):
                            qz_word = cutlass.Int32(qz_vecs[qz_v][qz_e4])
                            qz_lo = (qz_word << cutlass.Int32(16)).bitcast(cutlass.Float32)
                            qz_hi = (qz_word & cutlass.Int32(-65536)).bitcast(cutlass.Float32)
                            qz_vals.append(qz_lo)
                            qz_vals.append(qz_hi)
                            qz_amax = _absmax(_absmax(qz_amax, qz_lo), qz_hi)
                    qz_bits = (qz_amax * _rcp_approx_ftz(cutlass.Float32(448.0))).bitcast(
                        cutlass.Int32
                    )
                    qz_e = ((qz_bits >> cutlass.Int32(23)) & cutlass.Int32(0xFF)) + cutlass.select_(
                        (qz_bits & cutlass.Int32(0x7FFFFF)) != cutlass.Int32(0),
                        cutlass.Int32(1),
                        cutlass.Int32(0),
                    )
                    qz_e = cutlass.select_(qz_e > cutlass.Int32(254), cutlass.Int32(254), qz_e)
                    qz_scale = ((cutlass.Int32(254) - qz_e) << cutlass.Int32(23)).bitcast(
                        cutlass.Float32
                    )
                    qz_scale = cutlass.select_(
                        qz_amax != cutlass.Float32(0.0), qz_scale, cutlass.Float32(0.0)
                    )
                    qz_q = [_e4m3x4(qz_vals[4 * qz_j] * qz_scale, qz_vals[4 * qz_j + 1] * qz_scale,
                                    qz_vals[4 * qz_j + 2] * qz_scale, qz_vals[4 * qz_j + 3] * qz_scale)
                            for qz_j in range(8)]  # fmt: skip
                    if qz_item < cutlass.Int32(qz_items):
                        if qz_t < num_tokens:
                            qz_row_w = qz_i * cutlass.Int32(
                                x_tile_bytes // 4
                            ) + qz_t * cutlass.Int32(CTA_K // 4)
                            qz_c0 = qz_kb * cutlass.Int32(2)
                            qz_b_words.store(
                                (qz_q[0], qz_q[1], qz_q[2], qz_q[3]),
                                idx=qz_row_w
                                + (qz_c0 ^ (qz_t & cutlass.Int32(7))) * cutlass.Int32(4),
                                alignment=16,
                            )
                            qz_b_words.store(
                                (qz_q[4], qz_q[5], qz_q[6], qz_q[7]),
                                idx=qz_row_w
                                + ((qz_c0 + cutlass.Int32(1)) ^ (qz_t & cutlass.Int32(7)))
                                * cutlass.Int32(4),
                                alignment=16,
                            )
                            smem_sfb.store(
                                cutlass.Uint8(qz_e),
                                idx=qz_i * cutlass.Int32(SF_ATOM_BYTES)
                                + (qz_t % cutlass.Int32(32)) * cutlass.Int32(16)
                                + (qz_t // cutlass.Int32(32)) * cutlass.Int32(4)
                                + qz_kb,
                            )
                qz_loaded = []
        # Generic-proxy stores made visible to the MMA's async-proxy reads, then one arrival for all.
        prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)
        prims.barrier_cta_sync(2, thread_count=128)
        if qz_tid == cutlass.Int32(0):
            prims.mbarrier_arrive(act_full)
        while not cute.arch.mbarrier_test_wait(acc_done.data_ptr(), 0):
            pass
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        piece = prims.tcgen05_ld(
            "32x32b", cutlass.inttoptr(tmem_ptr_i32.load(), 6, cutlass.Float32), num=MMA_N
        )
        prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
        acc = [cutlass.Float32(piece[t]) for t in range(MMA_N)]
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        n = m_offset + row
        owner = row // cutlass.Int32(rows_per_rank)
        local = row % cutlass.Int32(rows_per_rank)
        if owner != rank:
            base = (rank * cutlass.Int32(rows_per_rank) + local) * cutlass.Int32(mb_stride)
            dst = _mapa_u32(mailbox.subview(base).data_ptr(), owner)
            mb = _mapa_u32(reduce_ready.data_ptr(), owner)
            words = [cutlass.Float32(acc[t]).bitcast(cutlass.Int32) for t in range(MMA_N)]
            for g in cutlass.range_constexpr(MMA_N // 4):
                _st_async_v4(
                    dst + cutlass.Int32(16 * g), words[4 * g], words[4 * g + 1], words[4 * g + 2],
                    words[4 * g + 3], mb,
                )  # fmt: skip
        else:
            while not _test_wait_cluster(reduce_ready.data_ptr(), 0):
                pass
            totals = []
            for g in cutlass.range_constexpr(MMA_N // 4):
                sums = [cutlass.Float32(0.0)] * 4
                for q in cutlass.range_constexpr(SPLIT):
                    parts = _ld_shared_v4_f32(
                        mailbox.subview(
                            (cutlass.Int32(q * rows_per_rank) + local) * cutlass.Int32(mb_stride)
                            + cutlass.Int32(4 * g)
                        ).data_ptr()
                    )
                    sums = [sums[j] + cutlass.select_(rank == cutlass.Int32(q), cutlass.Float32(acc[4 * g + j]),
                                                      parts[j]) for j in range(4)]  # fmt: skip
                for j in cutlass.range_constexpr(4):
                    totals.append(sums[j])
                    if cutlass.Int32(4 * g + j) < num_tokens:
                        y.store(
                            cutlass.BFloat16(sums[j]), idx=cutlass.Int32((4 * g + j) * n_out) + n
                        )
            qk_x = [_bf16_round(totals[t]) for t in range(MMA_N)]
            if n_tile < hq + hkv:
                # Sums of squares in ops/dspark/dspark_qk_norm_rope's order: the 8 dims of group lane // 8 in dim
                # order from 0.0, then adjacent groups, then pairs of those: this rank's 32 dims.
                qk_g0 = lane - lane % cutlass.Int32(8)
                qk_s = []
                for t in cutlass.range_constexpr(MMA_N):
                    qk_sq = _f32_asm("mul.rn", qk_x[t], qk_x[t])
                    qk_a = cutlass.Float32(0.0)
                    for qk_j in cutlass.range_constexpr(8):
                        qk_a = _f32_asm(
                            "add.rn",
                            qk_a,
                            cute.arch.shuffle_sync(qk_sq, qk_g0 + cutlass.Int32(qk_j)),
                        )
                    qk_a = _f32_asm("add.rn", qk_a, cute.arch.shuffle_sync_bfly(qk_a, offset=8))
                    qk_a = _f32_asm("add.rn", qk_a, cute.arch.shuffle_sync_bfly(qk_a, offset=16))
                    qk_s.append(qk_a)
                # Lane e < 8 sends tokens 4 (e / 4) .. + 3 of the sums to cluster rank e % 4; ranks 0 / 1 send their
                # rows (the rotation partners of each other's dims) to each other.
                if lane < cutlass.Int32(8):
                    qk_hi = lane >= cutlass.Int32(4)
                    qk_peer = lane % cutlass.Int32(4)
                    qk_w = [
                        cutlass.Float32(cutlass.select_(qk_hi, qk_s[4 + c], qk_s[c])).bitcast(
                            cutlass.Int32
                        )
                        for c in range(4)
                    ]
                    _st_async_v4(
                        _mapa_u32(
                            epi_p.subview(
                                rank * cutlass.Int32(8) + cutlass.select_(qk_hi, cutlass.Int32(4), cutlass.Int32(0))
                            ).data_ptr(),
                            qk_peer,
                        ),
                        qk_w[0], qk_w[1], qk_w[2], qk_w[3],
                        _mapa_u32(epi_full.data_ptr(), qk_peer),
                    )  # fmt: skip
                if rank < cutlass.Int32(2):
                    qk_partner = cutlass.Int32(1) - rank
                    for qk_h in cutlass.range_constexpr(2):
                        _st_async_v4(
                            _mapa_u32(
                                epi_x.subview(lane * cutlass.Int32(8) + cutlass.Int32(4 * qk_h)).data_ptr(),
                                qk_partner,
                            ),
                            qk_x[4 * qk_h].bitcast(cutlass.Int32), qk_x[4 * qk_h + 1].bitcast(cutlass.Int32),
                            qk_x[4 * qk_h + 2].bitcast(cutlass.Int32), qk_x[4 * qk_h + 3].bitcast(cutlass.Int32),
                            _mapa_u32(epi_full.data_ptr(), qk_partner),
                        )  # fmt: skip
                qk_ob = cutlass.select_(
                    qk_isq,
                    q_out + cutlass.Int64(n_tile * cutlass.Int32(256)),
                    k_out + cutlass.Int64((n_tile - hq) * cutlass.Int32(256)),
                )
                qk_ts = cutlass.select_(
                    qk_isq,
                    cutlass.Int64(hq * cutlass.Int32(256)),
                    cutlass.Int64(hkv * cutlass.Int32(256)),
                )
                while not _test_wait_cluster(epi_full.data_ptr(), 0):
                    pass
                for t in cutlass.range_constexpr(MMA_N):
                    qk_tot = _f32_asm(
                        "add.rn",
                        _f32_asm("add.rn", epi_p.load(idx=t), epi_p.load(idx=8 + t)),
                        _f32_asm("add.rn", epi_p.load(idx=16 + t), epi_p.load(idx=24 + t)),
                    )
                    qk_r = _f32_asm(
                        "rsqrt.approx.ftz",
                        _f32_asm(
                            "add.rn", _f32_asm("mul.rn", qk_tot, cutlass.Float32(1.0 / 128.0)), eps
                        ),
                    )
                    qk_y = _bf16_round(_f32_asm("mul.rn", _f32_asm("mul.rn", qk_x[t], qk_r), qk_wd))
                    # RoPE on dims < 64 (ranks 0 / 1): the partner's normed bf16 from its raw row.
                    qk_yp = _bf16_round(
                        _f32_asm(
                            "mul.rn",
                            _f32_asm(
                                "mul.rn",
                                epi_x.load(idx=lane * cutlass.Int32(8) + cutlass.Int32(t)),
                                qk_r,
                            ),
                            qk_wp,
                        )
                    )
                    # Rank 0: fma(x1, cos, (0 - x2) * sin); rank 1: fma(x2, cos, x1 * sin). The unary minus of
                    # ops/dspark/dspark_qk_norm_rope is 0 - x.
                    qk_o0 = _f32_asm(
                        "fma.rn", qk_y, qk_c[t],
                        _f32_asm("mul.rn", _f32_asm("sub.rn", cutlass.Float32(0.0), qk_yp), qk_sn[t]),
                    )  # fmt: skip
                    qk_o1 = _f32_asm("fma.rn", qk_y, qk_c[t], _f32_asm("mul.rn", qk_yp, qk_sn[t]))
                    qk_o = cutlass.Float32(
                        cutlass.select_(
                            rank == cutlass.Int32(0),
                            _bf16_round(qk_o0),
                            cutlass.select_(rank == cutlass.Int32(1), _bf16_round(qk_o1), qk_y),
                        )
                    )
                    qk_bits = qk_o.bitcast(cutlass.Int32) >> cutlass.Int32(16)
                    if cutlass.Int32(t) < num_tokens:
                        _st_global_b16(
                            qk_ob
                            + cutlass.Int64(t) * qk_ts
                            + cutlass.Int64(qk_d) * cutlass.Int64(2),
                            qk_bits,
                        )
                        if n_tile >= hq:
                            if append != cutlass.Int32(0):
                                _st_global_b16(cache + qk_dst[t] * cutlass.Int64(2), qk_bits)
            else:
                # A v head: its rows into the cache's V plane (the bits the stored qkv holds).
                if append != cutlass.Int32(0):
                    if n_tile < hq + hkv + hkv:
                        for t in cutlass.range_constexpr(MMA_N):
                            if cutlass.Int32(t) < num_tokens:
                                _st_global_b16(
                                    cache + qk_dst[t] * cutlass.Int64(2),
                                    qk_x[t].bitcast(cutlass.Int32) >> cutlass.Int32(16),
                                )
        prims.barrier_cta_sync(1, thread_count=128)
        if warp_id == 4:
            prims.tcgen05_dealloc(
                cutlass.inttoptr(tmem_ptr_i32.load(), 6, cutlass.Int32), tmem_cols(my_tiles)
            )


def _bytes_map(t, cols, rows, box_rows, swizzle):
    return cuda.create_tensor_map_tiled(
        global_address=t.iterator.toint(),
        dtype=cutlass.Uint8,
        global_dims=[cols, rows],
        global_strides=[cols // 16],
        box_dims=[CTA_K, box_rows],
        swizzle=swizzle,
    )


def _atom_map(t, atoms):
    return cuda.create_tensor_map_tiled(
        global_address=t.iterator.toint(),
        dtype=cutlass.Uint16,
        global_dims=[SF_ATOM_U16, atoms],
        global_strides=[SF_ATOM_BYTES // 16],
        box_dims=[SF_ATOM_U16, 1],
        swizzle=cuda.TensorMapSwizzle.none,
    )


@cute.jit
def m31_mx_gemv_qk_norm_rope(
    w: cute.Tensor,  # [N, K] E4M3 as uint8, K contiguous
    wsf: cute.Tensor,  # weight scales, 128x4-swizzled, as uint8
    y: cute.Tensor,  # qkv out [M * N] bf16
    x_words: cute.Tensor,  # bf16 x [M, K] as int32 words
    num_tokens: cutlass.Int32,
    n_out: cutlass.Constexpr[int],
    k_in: cutlass.Constexpr[int],
    ring: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
    q_out: cutlass.Int64,
    k_out: cutlass.Int64,
    cache: cutlass.Int64,
    batch_indices: cutlass.Int64,
    append_positions: cutlass.Int64,
    kv_indices: cutlass.Int64,
    kv_indptr: cutlass.Int64,
    positions: cutlass.Int64,
    cos_sin: cutlass.Int64,
    q_weight: cutlass.Int64,
    k_weight: cutlass.Int64,
    cos_sin_stride: cutlass.Int64,
    page_stride: cutlass.Int64,
    page_size: cutlass.Int32,
    hq: cutlass.Int32,
    hkv: cutlass.Int32,
    append: cutlass.Int32,
    eps: cutlass.Float32,
) -> None:
    tma_desc_w = _bytes_map(w, k_in, n_out, CTA_M, cuda.TensorMapSwizzle.s128b)
    tma_desc_wsf = _atom_map(wsf, (n_out // CTA_M) * num_k_tiles(k_in))
    m31_mx_gemv_qk_norm_rope_kernel(
        tma_desc_w, tma_desc_wsf, y, x_words, num_tokens, n_out, k_in, ring, q_out, k_out, cache, batch_indices,
        append_positions, kv_indices, kv_indptr, positions, cos_sin, q_weight, k_weight, cos_sin_stride, page_stride,
        page_size, hq, hkv, append, eps,
    ).launch(
        grid=((n_out // CTA_M) * SPLIT, 1, 1),
        block=(THREADS, 1, 1),
        cluster=(SPLIT, 1, 1),
        stream=stream,
        use_pdl=True,
    )  # fmt: skip
