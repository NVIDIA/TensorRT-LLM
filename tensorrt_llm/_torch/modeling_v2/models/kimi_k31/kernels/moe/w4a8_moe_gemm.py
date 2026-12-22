# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 routed experts: W4A8 grouped GEMMs in CuTe DSL (SM100 family).

MXFP4 expert weights (E2M1 x UE8M0 per 32) times MXFP8 activations (E4M3 x UE8M0 per 32) in one
``tcgen05.mma.kind::mxf8f6f4`` per 32-deep K step, FP32 accumulation in tensor memory. The weights
are the MMA's A operand (128 output rows per tile), the tokens its B operand (``n_tile`` = 8..64
token rows per tile), so a decode step with one or two rows per expert streams every weight byte
once and wastes no MMA rows on padding tokens.

FC1 and FC2, one GEMM per launch (one class):

* FC1: ``acc = W13[e] @ x[rows of the tile]^T`` over K = 3584, then the SiTU gate
  ``beta * tanh(lin / beta) * alpha * tanh(gate / alpha) * sigmoid(gate)`` of each (linear, gate)
  row pair and the MXFP8 requantization of the 64 outputs of the 128-row tile (two 32-blocks, the
  ``mxfp8_quantize`` arithmetic), stored as permuted rows ``h [perm rows, inter]`` (E4M3) +
  ``h_sf [perm rows, inter / 32]`` (linear UE8M0).
* FC2: ``acc = W2[e] @ h[rows of the tile]^T`` over K = inter, stored as BF16
  permuted rows ``y [perm rows, 3584]`` (the expert outputs before the top-k weighted sum).

The weight tensors are the engine TRTLLM-Gen MXFP4 runner's own (``w3_w1_weight`` [E, 2 * inter,
3584 / 2], ``w2_weight`` [E, 3584, inter / 2], their 128x4-interleaved scales), read in place: their
rows are permuted (gated-act interleave + 32-row shuffle for FC1, 32-row shuffle for FC2), which
only changes which accumulator lane holds which output row; the epilogues undo it.

Routing comes as the TRTLLM-Gen runner's pre-routed layout (what the MoE front / route tail
write): tiles of ``n_tile`` permuted rows, ``tile_expert[t]`` (local expert),
``tile_limit[t]`` (exclusive permuted-row end), ``p2t[p]`` (token of permuted row ``p``) and
``num_tiles[0]``. Work unit = (tile, 128-row weight m-tile); FC1 deals units round-robin over
one CTA per SM, while FC2 with ``TRTLLM_K31_W4A8_FAST_FC2`` enabled (default ``"1"``) partitions
units contiguously per CTA so each CTA stays on 1-2 experts, decouples stationary ``sB/sSFB``
and TMEM ``tCtSFB`` across m-tiles at ``n_tile <= 16, kt <= 2``, and runs a zero-SMEM,
zero-barrier warp-local 32-row shuffle BF16 epilogue at ``n_tile <= 32`` (``num_tiles`` read on
the device, so the launch is CUDA-graph safe; see :class:`W4A8MoeKernel`).

Warp roles (224 threads): warps 0-3 epilogue (one TMEM lane each), warp 4 MMA + TMEM allocation,
warp 5 weight TMA (U4 -> U8 unpack into shared memory, as the f8f6f4 MMA reads 4-bit operands),
warp 6 token gather (cp.async of the tile's rows and their scales, the scales into the MMA's
32x4x4 scale-factor atom). All mbarrier waits use tight ``mbarrier.test_wait`` loops.

For low-M tiles (``n_tile <= 8``) when ``TRTLLM_K31_W4A8_PDL_CORESIDENT`` is enabled (default
``"1"``), FC1 caps pipeline depth to 6 stages and FC2 to 6 stages (B-stationary) or 5 stages
(ring), and both request a 100% (``228 KiB``) shared-memory carveout so FC1 and FC2 co-reside
1-for-1 per SM under PDL (``early_release`` + ``early_weights``).
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda_exp
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack, make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

#: Weight rows per MMA (UMMA M).
MMA_M = 128
#: K extent of one pipeline stage: four 32-deep MMAs; 128 bytes per row of either operand.
KBLK = 128
SF_VEC = 32
#: Bytes of one stage of scale factors (one 32x4x4 atom: 128 rows x 4 scales).
SF_STAGE_BYTES = 512
HIDDEN = 3584
#: Token tiles (UMMA N) supported.
SUPPORTED_N_TILES = (8, 16, 32, 64, 128)

_EPI_WARPS = 4
_MMA_WARP = 4
_TMA_WARP = 5
#: First token-gather warp; a tile of ``n_tile`` rows has ``max(1, n_tile // 32)`` of them (32 rows each).
_GATHER_WARP = 6
#: Named barrier of the epilogue warps.
_EPI_BAR = 1
#: L2 eviction hints for streamed expert weights (CacheHintSm90::EVICT_FIRST / EVICT_NORMAL).
_EVICT_FIRST = 0x12F0000000000000
_EVICT_NORMAL = 0x1000000000000000
#: Floats per token row of the FC1 epilogue's staging buffer: accumulator row r sits at r + 8 (r // 32), and
#: the odd pitch puts a warp's two token rows on opposite bank parities, so the SiTU job reads are
#: conflict-free (pitch 132 without the shift reads 4-way conflicted).
_EPI_ROW = 153
#: Accumulator columns (tokens) the epilogue loads and processes at a time.
_EPI_CHUNK = 32
#: Opt-out environment flag capping low-M FC1/FC2 SMEM and locking the 228 KiB carveout for
#: 1:1 FC1<->FC2 PDL SM co-residency.
ENV_W4A8_PDL_CORESIDENT = "TRTLLM_K31_W4A8_PDL_CORESIDENT"
#: Opt-out environment flag enabling contiguous FC2 chunks, B-stationary ``sB/sSFB`` reuse, and the
#: zero-SMEM warp-shuffle FC2 epilogue.
ENV_W4A8_FAST_FC2 = "TRTLLM_K31_W4A8_FAST_FC2"
#: Opt-out environment flag enabling persistent hybrid Stream-K FC1 for low-M token tiles.
ENV_W4A8_FC1_STREAMK = "TRTLLM_K31_W4A8_FC1_STREAMK"
#: Opt-out environment flag enabling asymmetric 228 KiB FC1/FC2 PDL co-residency with late-TMA
#: release and compile-time ``const_grid`` on contiguous FC2.
ENV_W4A8_PDL_LATETMA = "TRTLLM_K31_W4A8_PDL_LATETMA"
#: Opt-out environment flag enabling packed UINT8 TMA + zero-ALU ``b4x16_p64`` staging warps
#: (lean FC2 ``box={96,128}`` / ``KBLK=256`` FC1, ``cp.async.ca.L2::128B``, 128 B warp-shuffle FC1
#: epilogue, and double-buffered ``sB`` in B-stationary FC2).
ENV_W4A8_PACKED_TMA = "TRTLLM_K31_W4A8_PACKED_TMA"
#: Opt-out environment flag enabling zero-staging hardware 16U4_ALIGN16B dual-TMA (+32B overlapped
#: SW128 descriptors) for dense 96 B/row w2 FC2 on valid_inter=192.
ENV_W4A8_DUAL_TMA = "TRTLLM_K31_W4A8_DUAL_TMA"
#: Opt-out environment flag controlling in-kernel next-layer L2 weight prefetch inside FC2's weight
#: producer warp (MiB to prefetch; 0 disables).
ENV_W4A8_L2_PREFETCH_MB = "TRTLLM_K31_W4A8_L2_PREFETCH_MB"
#: Default MiB of next-layer attention weights prefetched into L2 by FC2.
_DEFAULT_L2_PREFETCH_MB = 10
#: Chunk size in bytes for ``cp.async.bulk.prefetch.L2.global`` inside FC2.
_PREFETCH_CHUNK_BYTES = 16384
_PREFETCH_CHUNK_SHIFT = _PREFETCH_CHUNK_BYTES.bit_length() - 1
#: Maximum token tile width for persistent Stream-K FC1 (single epilogue chunk ``n_chunks == 1``).
_FC1_STREAMK_MAX_N_TILE = 16
#: Tail-wave remainder unit limit below which single-full-wave FC1 activates Stream-K instead of
#: relying on wave-2 HBM saturation and FC1->FC2 PDL early-weights overlap.
_FC1_STREAMK_TAIL_REM_MAX = 48
#: Maximum token tile width and tile bound for asymmetric 228 KiB FC1/FC2 PDL co-residency.
_PDL_LATETMA_MAX_N_TILE = 8
_PDL_LATETMA_MAX_TILES = 256
#: Stage caps, FC2 grid multiplier (CTAs/SM), and remaining FC1 TMA K-tiles for asymmetric 228 KiB
#: PDL co-residency: 1 FC1 CTA (168 KiB) + 1 FC2 CTA (54-55 KiB) + 2 KiB reserved <= 228 KiB, and
#: 4 FC2 CTAs/SM (220-224 KiB <= 228 KiB) once FC1 exits.
_PDL_LATETMA_FC1_STAGES = 9
_PDL_LATETMA_FC2_STAGES = 3
_PDL_LATETMA_FC2_GRID_MULT = 4
_PDL_LATETMA_TMA_REL_REM = 8
#: Maximum token tile width for which FC1 + FC2 share 228 KiB SMEM under PDL without locking out
#: unfolded shared-expert CTAs (at M<=8, TP16 shared expert is folded into moe_front).
_PDL_CORESIDENT_MAX_N_TILE = 8
#: Pipeline stage caps for low-M (``n_tile <= 8``) FC1 and FC2 so both fit in 228 KiB SMEM.
_PDL_FC1_MAX_STAGES = 6
_PDL_FC2_MAX_STAGES = 5
_PDL_FC2_BSTAT_MAX_STAGES = 6
#: Maximum token tile width and K-tile count for decoupled B-stationary FC2 (``sB[kt]+sSFB[kt]``
#: and TMEM-resident ``tCtSFB[kt]``).
_FAST_FC2_BSTAT_MAX_N_TILE = 16
_FAST_FC2_BSTAT_MAX_KT = 2
#: Maximum token tile width for the zero-SMEM warp-shuffle FC2 epilogue.
_FAST_FC2_SHFL_MAX_N_TILE = 32
#: Preferred shared-memory carveout (100% -> 228 KiB on SM103) for low-M FC1/FC2 PDL co-residency.
_PDL_CARVEOUT_PERCENT = 100
_MBAR_WAIT_LABEL_ID = [0]


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i32(v, loc, ip):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _i64(v, loc, ip):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _f32(v, loc, ip):
    return Float32(v).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _cp_async_16(dst, src, *, loc=None, ip=None):
    _asm(None, [_i32(dst, loc, ip), _i64(src, loc, ip)], "cp.async.cg.shared.global [$0], [$1], 16;", "r,l",
         loc=loc, ip=ip)  # fmt: skip


@dsl_user_op
def _cp_async_4(dst, src, *, loc=None, ip=None):
    _asm(None, [_i32(dst, loc, ip), _i64(src, loc, ip)], "cp.async.ca.shared.global [$0], [$1], 4;", "r,l",
         loc=loc, ip=ip)  # fmt: skip


@dsl_user_op
def _cp_async_16_ca_l2(dst, src, *, loc=None, ip=None):
    _asm(None, [_i32(dst, loc, ip), _i64(src, loc, ip)],
         "cp.async.ca.shared.global.L2::128B [$0], [$1], 16;", "r,l", loc=loc, ip=ip)  # fmt: skip


@dsl_user_op
def _cp_async_4_ca_l2(dst, src, *, loc=None, ip=None):
    _asm(None, [_i32(dst, loc, ip), _i64(src, loc, ip)],
         "cp.async.ca.shared.global.L2::128B [$0], [$1], 4;", "r,l", loc=loc, ip=ip)  # fmt: skip


@dsl_user_op
def _shfl_idx_i32(v, src_lane, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i32(v, loc, ip), _i32(src_lane, loc, ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sts_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [
            _i32(addr, loc, ip),
            _i32(a, loc, ip),
            _i32(b, loc, ip),
            _i32(c, loc, ip),
            _i32(d, loc, ip),
        ],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_v2(addr, a, b, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)],
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_bulk_1d_evict(
    dst_smem, src_gmem, nbytes, mbar_smem, cache_hint, *, loc=None, ip=None
):
    _asm(
        None,
        [
            _i32(dst_smem, loc, ip),
            _i64(src_gmem, loc, ip),
            _i32(nbytes, loc, ip),
            _i32(mbar_smem, loc, ip),
            _i64(cache_hint, loc, ip),
        ],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1], $2, [$3], $4;",
        "r,l,r,r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_l2(addr, nbytes, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(nbytes, loc, ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tma_load_2d_ptr(dst_smem, desc_ptr, c0, c1, mbar_smem, cache_hint, *, loc=None, ip=None):
    _asm(
        None,
        [
            _i32(dst_smem, loc, ip),
            _i64(desc_ptr, loc, ip),
            _i32(c0, loc, ip),
            _i32(c1, loc, ip),
            _i32(mbar_smem, loc, ip),
            _i64(cache_hint, loc, ip),
        ],
        (
            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes."
            "L2::cache_hint [$0], [$1, {$2, $3}], [$4], $5;"
        ),
        "r,l,r,r,r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _shfl_xor_f32(v, mask, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_f32(v, loc, ip), _i32(mask, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_i32(v, mask, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i32(v, loc, ip), _i32(mask, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _tanh_approx(x, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_f32(x, loc, ip)], "tanh.approx.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def _ex2_approx(x, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_f32(x, loc, ip)], "ex2.approx.ftz.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def _rcp_approx(x, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_f32(x, loc, ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def _mxfp8_scale(amax, rcp448, *, loc=None, ip=None):
    """``(ue8m0 byte, 1 / scale)`` of a 32-block with absolute maximum ``amax``: ``mxfp8_quantize``'s
    arithmetic (scale = ``amax * rcp.approx(448)`` rounded up to a power of two; 0 for an all-zero block)."""
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [_f32(amax, loc, ip), _f32(rcp448, loc, ip)],
        "{\n"
        ".reg .f32 sf;\n.reg .b16 e;\n.reg .b32 eb, sb;\n.reg .pred pz, pe0, pe254;\n"
        "mul.rn.f32 sf, $2, $3;\n"
        "cvt.rp.satfinite.ue8m0x2.f32 e, sf, sf;\n"
        "cvt.u32.u16 eb, e;\n"
        "and.b32 eb, eb, 255;\n"
        "setp.eq.f32 pz, $2, 0f00000000;\n"
        "setp.eq.u32 pe0, eb, 0;\n"
        "setp.eq.u32 pe254, eb, 254;\n"
        "sub.u32 sb, 254, eb;\n"
        "shl.b32 sb, sb, 23;\n"
        "selp.b32 sb, 0x00400000, sb, pe254;\n"
        "selp.b32 sb, 0x3F800000, sb, pe0;\n"
        "selp.b32 sb, 0, sb, pz;\n"
        "mov.b32 $0, eb;\n"
        "mov.b32 $1, sb;\n"
        "}",
        "=r,=f,f,f",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _e4m3x4(a, b, c, d, *, loc=None, ip=None):
    """Four FP32 values as E4M3 (round to nearest even, saturating), ``a`` in the low byte."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(a, loc, ip), _f32(b, loc, ip), _f32(c, loc, ip), _f32(d, loc, ip)],
            "{\n.reg .b16 lo, hi;\n"
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
            "mov.b32 $0, {lo, hi};\n}",
            "=r,f,f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2(a, b, *, loc=None, ip=None):
    """Two FP32 values as BF16 (round to nearest even), ``a`` in the low half."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_b32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_u8(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_f32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _f32(v, loc, ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_i32(addr, loc, ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _sts_b16(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(v, loc, ip)],
        "{\n.reg .b16 t;\ncvt.u16.u32 t, $1;\nst.shared.b16 [$0], t;\n}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i32(addr, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _stg_v2(addr, a, b, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [
            _i64(addr, loc, ip),
            _i32(a, loc, ip),
            _i32(b, loc, ip),
            _i32(c, loc, ip),
            _i32(d, loc, ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_relaxed_f32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _f32(v, loc, ip)],
        "st.relaxed.gpu.global.f32 [$0], $1;",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_relaxed_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip)],
            "ld.relaxed.gpu.global.f32 $0, [$1];",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_release_gpu_u32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(val, loc, ip)],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _wait_flag_eq_and_zero_u32(addr, expected, *, loc=None, ip=None):
    """Spin on ``ld.acquire.gpu.global.u32`` until ``*addr == expected``, then reset ``*addr = 0``."""
    _MBAR_WAIT_LABEL_ID[0] += 1
    label = f"W4A8_SK_WAIT_{_MBAR_WAIT_LABEL_ID[0]}"
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(expected, loc, ip)],
        "{\n\t.reg .u32 v;\n\t.reg .pred p;\n\t"
        f"{label}:\n\t"
        "ld.acquire.gpu.global.u32 v, [$0];\n\t"
        "setp.ne.u32 p, v, $1;\n\t"
        f"@p bra {label};\n\t"
        "mov.u32 v, 0;\n\t"
        "st.relaxed.gpu.global.u32 [$0], v;\n\t}",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_test_wait_cta(mbar_ptr, phase, *, loc=None, ip=None):
    """Spin on ``mbarrier.test_wait`` (CTA acquire) until ``mbar_ptr`` completes ``phase``."""
    _MBAR_WAIT_LABEL_ID[0] += 1
    label = f"W4A8_CTA_WAIT_{_MBAR_WAIT_LABEL_ID[0]}"
    _asm(
        None,
        [_i32(mbar_ptr.toint(loc=loc, ip=ip), loc, ip), _i32(phase, loc, ip)],
        "{\n\t.reg .pred p;\n\t"
        f"{label}:\n\t"
        "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [$0], $1;\n\t"
        f"@!p bra {label};\n\t}}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_try_wait_cta(mbar_ptr, phase, *, loc=None, ip=None):
    """Hardware-sleep ``mbarrier.try_wait`` (CTA acquire) until ``mbar_ptr`` completes ``phase``."""
    _MBAR_WAIT_LABEL_ID[0] += 1
    label = f"W4A8_CTA_TRYWAIT_{_MBAR_WAIT_LABEL_ID[0]}"
    _asm(
        None,
        [_i32(mbar_ptr.toint(loc=loc, ip=ip), loc, ip), _i32(phase, loc, ip)],
        "{\n\t.reg .pred p;\n\t"
        f"{label}:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [$0], $1, 10000000;\n\t"
        f"@!p bra {label};\n\t}}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_sleep_wait_cta(mbar_ptr, phase, *, loc=None, ip=None):
    """Backoff ``mbarrier.test_wait`` + ``nanosleep.u32 32`` (zero SMEM spin flooding)."""
    _MBAR_WAIT_LABEL_ID[0] += 1
    label = f"W4A8_CTA_SLPWAIT_{_MBAR_WAIT_LABEL_ID[0]}"
    done = f"W4A8_CTA_SLPDONE_{_MBAR_WAIT_LABEL_ID[0]}"
    _asm(
        None,
        [_i32(mbar_ptr.toint(loc=loc, ip=ip), loc, ip), _i32(phase, loc, ip)],
        "{\n\t.reg .pred p;\n\t"
        f"{label}:\n\t"
        "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [$0], $1;\n\t"
        f"@p bra {done};\n\t"
        "nanosleep.u32 32;\n\t"
        f"bra {label};\n\t"
        f"{done}:\n\t}}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync(bar_id, nthreads, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(bar_id, loc, ip), _i32(nthreads, loc, ip)],
        "bar.sync $0, $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _griddepcontrol_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


def _smem_capacity() -> int:
    major, minor = torch.cuda.get_device_capability()
    return utils.get_smem_capacity_in_bytes(f"sm_{major}{minor}")


def w4a8_pdl_coresident_enabled() -> bool:
    """Whether ``TRTLLM_K31_W4A8_PDL_CORESIDENT`` caps low-M stages for 1:1 FC1/FC2 PDL SM co-residency.

    Defaults to off because GB300 cold-HBM benchmarks (Job 994208) show uncapped S=12/13 stages
    save -0.342 ms/92L at M=8 and -0.464 ms/92L at M=16 over S=6/6 carveout=100.
    """
    val = os.environ.get(ENV_W4A8_PDL_CORESIDENT, "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def w4a8_fast_fc2_enabled() -> bool:
    """Whether ``TRTLLM_K31_W4A8_FAST_FC2`` enables contiguous B-stationary FC2 and warp-shuffle epilogue."""
    val = os.environ.get(ENV_W4A8_FAST_FC2, "1").strip().lower()
    return val in ("1", "true", "yes", "on")


def w4a8_fc1_streamk_enabled() -> bool:
    """Whether ``TRTLLM_K31_W4A8_FC1_STREAMK`` enables persistent hybrid Stream-K FC1."""
    val = os.environ.get(ENV_W4A8_FC1_STREAMK, "1").strip().lower()
    return val in ("1", "true", "yes", "on")


def w4a8_pdl_latetma_enabled() -> bool:
    """Whether ``TRTLLM_K31_W4A8_PDL_LATETMA`` enables asymmetric 228 KiB FC1/FC2 PDL co-residency
    with late-TMA release and compile-time ``const_grid`` on contiguous FC2."""
    val = os.environ.get(ENV_W4A8_PDL_LATETMA, "1").strip().lower()
    return val in ("1", "true", "yes", "on")


def w4a8_packed_tma_enabled() -> bool:
    """Whether ``TRTLLM_K31_W4A8_PACKED_TMA`` enables packed UINT8 TMA + zero-ALU ``b4x16_p64``
    staging warps, ``cp.async.ca.L2::128B``, 128 B warp-shuffle FC1 epilogue, and double-buffered
    ``sB`` in B-stationary FC2."""
    val = os.environ.get(ENV_W4A8_PACKED_TMA, "1").strip().lower()
    return val in ("1", "true", "yes", "on")


def w4a8_dual_tma_enabled() -> bool:
    """Whether ``TRTLLM_K31_W4A8_DUAL_TMA`` enables zero-staging hardware ``16U4_ALIGN16B``
    overlapped dual-TMA for dense 96 B/row ``w2`` FC2 (``valid_inter == 192``)."""
    val = os.environ.get(ENV_W4A8_DUAL_TMA, "1").strip().lower()
    return val in ("1", "true", "yes", "on")


def w4a8_l2_prefetch_mb() -> int:
    """MiB of next-layer attention weights to prefetch into L2 from FC2's weight producer warp
    (``TRTLLM_K31_W4A8_L2_PREFETCH_MB``, 0 disables)."""
    raw = os.environ.get(ENV_W4A8_L2_PREFETCH_MB, str(_DEFAULT_L2_PREFETCH_MB)).strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def w4a8_l2_prefetch_bytes() -> int:
    """Byte cap of next-layer attention weights to prefetch into L2 from FC2 (0 disables)."""
    return w4a8_l2_prefetch_mb() * 1024 * 1024


def _launch_supports_carveout() -> bool:
    """Whether this CuTe DSL version's ``LaunchConfig`` accepts ``preferred_smem_carveout``."""
    try:
        from cutlass.base_dsl.dsl import BaseDSL

        return "preferred_smem_carveout" in BaseDSL.LaunchConfig.__dataclass_fields__
    except (ImportError, AttributeError):
        return False


_SUPPORTS_LAUNCH_CARVEOUT = _launch_supports_carveout()


def _set_cu_kernel_carveout(kernel, carveout: int, device) -> bool:
    """Apply ``CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT`` to one ``CUkernel``."""
    attr = getattr(
        getattr(cuda, "CUfunction_attribute", None),
        "CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT",
        None,
    )
    if attr is None:
        return False
    if hasattr(cuda, "cuKernelSetAttribute"):
        (err,) = cuda.cuKernelSetAttribute(attr, int(carveout), kernel, device)
        if err == cuda.CUresult.CUDA_SUCCESS:
            return True
    if hasattr(cuda, "cuKernelGetFunction") and hasattr(cuda, "cuFuncSetAttribute"):
        err, fn = cuda.cuKernelGetFunction(kernel)
        if err == cuda.CUresult.CUDA_SUCCESS:
            (err,) = cuda.cuFuncSetAttribute(fn, attr, int(carveout))
            if err == cuda.CUresult.CUDA_SUCCESS:
                return True
    return False


def _apply_smem_carveout(compiled, carveout: Optional[int]) -> int:
    """Set ``CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT`` on every kernel in ``compiled``.

    Runs once immediately after ``cute.compile(...)`` (never during CUDA graph capture) so SM103
    low-M FC1 and FC2 share the 228 KiB SMEM tier and co-reside 1-for-1 per SM under PDL.
    Returns the number of kernels updated, or 0 if no live CUDA runtime handle is available.
    """
    if carveout is None or not torch.cuda.is_available():
        return 0
    if torch.cuda.is_current_stream_capturing():
        return 0
    try:
        err, device = cuda.cuCtxGetDevice()
        if err != cuda.CUresult.CUDA_SUCCESS:
            device = cuda.CUdevice(torch.cuda.current_device())
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return 0
    updated = 0
    libraries = []
    if hasattr(compiled, "library"):
        try:
            lib_val = compiled.library
            if lib_val is not None:
                libraries.append(lib_val)
        except (AttributeError, RuntimeError):
            pass
    if not libraries:
        jit_module = getattr(compiled, "jit_module", None)
        if jit_module is None and hasattr(compiled, "to"):
            try:
                compiled.to()
                jit_module = getattr(compiled, "jit_module", None)
            except RuntimeError:
                jit_module = None
        if jit_module is not None:
            cuda_libs = getattr(jit_module, "cuda_library", None) or ()
            libraries.extend(cuda_libs)
            if not libraries:
                for mod in getattr(jit_module, "cuda_modules", None) or ():
                    kern = getattr(mod, "cuda_kernel", None)
                    if kern is None:
                        continue
                    try:
                        if _set_cu_kernel_carveout(kern, int(carveout), device):
                            updated += 1
                    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                        continue
                return updated
    if not (
        hasattr(cuda, "CUlibrary")
        and hasattr(cuda, "cuLibraryGetKernelCount")
        and hasattr(cuda, "cuLibraryEnumerateKernels")
    ):
        return updated
    for raw_lib in libraries:
        try:
            lib = cuda.CUlibrary(int(raw_lib))
            err, count = cuda.cuLibraryGetKernelCount(lib)
            if err != cuda.CUresult.CUDA_SUCCESS or count <= 0:
                continue
            err, kernels = cuda.cuLibraryEnumerateKernels(count, lib)
            if err != cuda.CUresult.CUDA_SUCCESS:
                continue
            for kern in kernels:
                if _set_cu_kernel_carveout(kern, int(carveout), device):
                    updated += 1
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            continue
    return updated


#: int32 words of the workspace header per unit / tile (see :func:`workspace_bytes`).
def workspace_layout(
    max_tiles: int,
    inter: int,
    hidden: int,
    n_tile: int,
    grid: int,
    valid_inter: Optional[int] = None,
):
    """Byte offsets of the launch workspace: FC1 / FC2 per-unit tail counters, per-tile FC1-done and
    FC2-done counters, then the stream-K partial accumulators ``[2][grid][n_tile * 128]`` FP32. All
    counters are zero between launches (every launch re-arms the ones it used)."""
    v_inter = inter if valid_inter is None else int(valid_inter)
    u1 = max_tiles * (2 * v_inter // MMA_M)
    u2 = max_tiles * (hidden // MMA_M)
    off_f2 = 4 * u1
    off_ready = off_f2 + 4 * u2
    off_done2 = off_ready + 4 * max_tiles
    off_parts = (off_done2 + 4 * max_tiles + 127) // 128 * 128
    total = off_parts + 2 * grid * n_tile * MMA_M * 4
    return dict(
        off_f2=off_f2, off_ready=off_ready, off_done2=off_done2, off_parts=off_parts, bytes=total
    )


class W4A8MoeKernel:
    """The K3.1 routed experts' W4A8 GEMMs (see the module docstring): FC1 (SiTU + MXFP8 requant
    epilogue) or FC2 (BF16 epilogue).

    Schedule: a launch is ``tiles * m-tiles`` units, unit ``u = tile * m-tiles + m-tile``; CTA ``b`` of
    ``G`` takes units ``b, b + G, ...``, each over all its k-tiles.

    Args:
        n_tile: token rows per tile (UMMA N), one of :data:`SUPPORTED_N_TILES`.
        inter: intermediate rows per expert on this rank (FC1 has 2 * inter weight rows).
        hidden: the latent width (FC1 K, FC2 rows), 3584.
        fc1: FC1 (True) or FC2 (False).
        gate_cap / linear_cap: the SiTU soft caps (alpha, beta).
        early_weights: FC2: read the routing and start streaming the first weights before the grid
            dependency (the routing was written before the previous launch's dependency resolved, so
            it is complete once this grid runs).
        early_release: (a launch that waits at its start, without ``early_weights``) release the
            dependents right after the grid dependency instead of at the end, so that an
            early-weights FC2 behind it streams its weights while this grid runs (every grid before
            this one has completed by then; the dependent's own wait still covers this grid).
        valid_inter: unpadded intermediate width within ``inter`` (must satisfy
            ``0 < valid_inter <= inter``, ``(2 * valid_inter) % MMA_M == 0``, and
            ``valid_inter % 64 == 0``). When smaller than ``inter``, FC1 skips zero-padded trailing
            m-tiles and FC2 skips zero-padded trailing K blocks (executing only ``tail_kp`` MMAs on
            the final K-tile when ``valid_inter % KBLK != 0``).
        pdl_coresident: cap low-M (``n_tile <= 8``) FC1/FC2 stages and request the 228 KiB SMEM
            carveout for 1:1 FC1/FC2 PDL co-residency (default: ``w4a8_pdl_coresident_enabled()``).
        smem_capacity: per-CTA dynamic SMEM capacity in bytes (default: active CUDA device's).
        fast_fc2: enable contiguous FC2 CTA chunks, decoupled B-stationary ``sB/sSFB`` reuse at
            ``n_tile <= 16, kt <= 2``, and the zero-SMEM warp-shuffle FC2 epilogue at
            ``n_tile <= 32`` (default: ``w4a8_fast_fc2_enabled()``).
    """

    def __init__(
        self,
        n_tile: int,
        inter: int,
        hidden: int = HIDDEN,
        fc1: bool = True,
        gate_cap: float = 4.0,
        linear_cap: float = 25.0,
        early_weights: bool = False,
        max_stages: int = 16,
        early_release: bool = False,
        valid_inter: Optional[int] = None,
        pdl_coresident: Optional[bool] = None,
        smem_capacity: Optional[int] = None,
        fast_fc2: Optional[bool] = None,
        streamk_fc1: Optional[bool] = None,
        const_grid: int = 0,
        tma_release_rem: int = -1,
        smem_carveout: Optional[int] = None,
        packed_tma: Optional[bool] = None,
        a_mma_stages: int = 2,
        pack_swizzle_128b: bool = False,
        pack_l2_promo: Optional[int] = None,
        double_buf_b: bool = True,
        fc1_epi_shfl: Optional[bool] = None,
        w_stride_bytes: Optional[int] = None,
        stg_warps: int = 4,
        wait_mode: int = 0,
        rank3_fast: bool = False,
        dual_tma: bool = False,
        dual_tma_ev0_normal: bool = False,
        prefetch_tail_ctas: int = 152,
    ):
        v_inter = inter if valid_inter is None else int(valid_inter)
        assert n_tile in SUPPORTED_N_TILES, n_tile
        assert (
            (2 * inter) % MMA_M == 0
            and hidden % MMA_M == 0
            and inter % KBLK == 0
            and hidden % KBLK == 0
            and 0 < v_inter <= inter
            and (2 * v_inter) % MMA_M == 0
            and v_inter % 64 == 0
        )
        self.n_tile = n_tile
        self.inter = inter
        self.valid_inter = v_inter
        self.hidden = hidden
        self.fc1 = fc1
        self.gate_cap = float(gate_cap)
        self.linear_cap = float(linear_cap)
        self.early_weights = early_weights and not fc1
        self.early_release = early_release and not self.early_weights
        self.tma_release_rem = int(tma_release_rem) if (fc1 and self.early_release) else -1
        coresident = (
            w4a8_pdl_coresident_enabled() if pdl_coresident is None else bool(pdl_coresident)
        )
        self.pdl_coresident = coresident and n_tile <= _PDL_CORESIDENT_MAX_N_TILE
        self.preferred_smem_carveout = (
            int(smem_carveout)
            if smem_carveout is not None
            else (_PDL_CARVEOUT_PERCENT if self.pdl_coresident else None)
        )
        self.kblk = KBLK
        self.wait_mode = int(wait_mode)
        self.rank3_fast = bool(rank3_fast)
        self.prefetch_tail_ctas = 0 if fc1 else max(1, int(prefetch_tail_ctas))
        self.mt = (2 * v_inter if fc1 else hidden) // MMA_M
        self.kt_128 = (hidden if fc1 else (v_inter + KBLK - 1)) // KBLK
        fast_fc2_on = w4a8_fast_fc2_enabled() if fast_fc2 is None else bool(fast_fc2)
        self.fast_fc2 = fast_fc2_on and not fc1
        self.contiguous_fc2 = self.fast_fc2
        self.fc2_warp_shfl = self.fast_fc2 and n_tile <= _FAST_FC2_SHFL_MAX_N_TILE
        self.dual_tma = (
            bool(dual_tma)
            and not fc1
            and v_inter == 192
            and self.fast_fc2
            and n_tile <= _FAST_FC2_BSTAT_MAX_N_TILE
        )
        packed_on = w4a8_packed_tma_enabled() if packed_tma is None else bool(packed_tma)
        self.packed_tma = (
            (not self.dual_tma)
            and packed_on
            and (
                (hidden % 256 == 0)
                if fc1
                else (v_inter == 192 or (v_inter >= 256 and v_inter % 128 == 0))
            )
        )
        sk_on = w4a8_fc1_streamk_enabled() if streamk_fc1 is None else bool(streamk_fc1)
        self.const_grid = int(const_grid) if (self.fc1 or self.contiguous_fc2) else 0
        self.mma_tiler = (MMA_M, n_tile, KBLK)
        self.sf_mma_tiler = (MMA_M, n_tile, KBLK)
        self.h_stride = v_inter
        # Pad h_sf row stride to a multiple of 4 bytes so 4-byte cp.async loads stay aligned and in bounds.
        self.h_sf_stride = ((v_inter // SF_VEC) + 3) // 4 * 4
        self.b_stage_bytes = n_tile * self.kblk
        self.gather_warps = max(1, n_tile // 32)
        self.epi_n = min(n_tile, _EPI_CHUNK)
        cap = _smem_capacity() if smem_capacity is None else int(smem_capacity)

        if self.dual_tma:
            self.w_stride_bytes = 96
            self.valid_bytes = 96
            self.sf_atoms_per_mt = inter // KBLK
            self.dual_tma_ev0_normal = bool(dual_tma_ev0_normal)
            self.pack_row_bytes = 0
            self.pack_stage_bytes = 0
            self.pack_swizzle_128b = False
            self.pack_l2_promo = 0
            self.a_mma_stages = 0
            self.tail_sub = 0
            self.tail_k = 64
            self.tail_chunks = 4
            self.tail_kp = 2
            self.kt = 2
            self.b_stationary = True
            self.b_buf_slots = 2 if bool(double_buf_b) else 1
            self.compact_sfb = False
            self.fc1_epi_shfl = False
            self.streamk_fc1 = False
            self.stg_warps = 0
            self.stg_warp = -1
            self.threads = 32 * (_GATHER_WARP + self.gather_warps)
            self.epi_floats = 0
            self.b_stages = self.b_buf_slots * 2
            # 1-slot sSFB (2 atoms = 1024 B) synchronized via sfb_empty when b_buf_slots == 2.
            self.sfb_stages = 2
            stage = MMA_M * KBLK + SF_STAGE_BYTES
            b_fixed = self.b_stages * self.b_stage_bytes + self.sfb_stages * SF_STAGE_BYTES
            hdr = 256
            self.num_stages = max(2, min(max_stages, (cap - hdr - b_fixed) // stage))
            raw_smem = self.num_stages * stage + b_fixed + hdr
            self.smem_bytes = (raw_smem + 1023) // 1024 * 1024
            self.acc_cols = 2 * n_tile
            # Packed 4-col TMEM SF: acc_cols + 16 (SFA0 at +0, SFA1 at +4) + 8 (SFB0 at +16, SFB1 at +20).
            cols = self.acc_cols + 24
            self.tmem_cols = 32
            while self.tmem_cols < cols:
                self.tmem_cols *= 2
            return

        self.dual_tma_ev0_normal = False

        if self.packed_tma:
            self.w_stride_bytes = (
                int(w_stride_bytes)
                if w_stride_bytes is not None
                else ((hidden if fc1 else inter) // 2)
            )
            self.valid_bytes = (hidden if fc1 else v_inter) // 2
            assert self.w_stride_bytes % 16 == 0 and self.w_stride_bytes >= self.valid_bytes
            self.sf_atoms_per_mt = (hidden if fc1 else inter) // KBLK
            if not fc1 and v_inter == 192:
                self.pack_row_bytes = 96
                self.kt = 1
                self.tail_k = 64
                self.tail_chunks = 4
                self.tail_kp = 2
                self.tail_sub = 0
            else:
                self.pack_row_bytes = 128
                self.kt = ((hidden if fc1 else v_inter) + 255) // 256
                self.tail_k = 0
                self.tail_chunks = 0
                self.tail_kp = 0
                self.tail_sub = 1 if (not fc1 and (v_inter % 256) == 128) else 0
            self.pack_stage_bytes = MMA_M * self.pack_row_bytes
            self.pack_swizzle_128b = bool(pack_swizzle_128b) and self.pack_row_bytes == 128
            self.pack_l2_promo = (
                (0 if self.valid_bytes < self.w_stride_bytes else 128)
                if pack_l2_promo is None
                else int(pack_l2_promo)
            )
            self.a_mma_stages = int(a_mma_stages)
            assert self.a_mma_stages in (1, 2, 3, 4), self.a_mma_stages
            self.b_stationary = (
                self.fast_fc2 and n_tile <= _FAST_FC2_BSTAT_MAX_N_TILE and self.kt_128 <= 3
            )
            self.b_buf_slots = 2 if (self.b_stationary and bool(double_buf_b)) else 1
            self.compact_sfb = self.b_stationary and self.b_buf_slots == 1 and self.kt_128 == 2
            self.sfb_stages = (
                1
                if self.compact_sfb
                else (self.b_buf_slots * self.kt_128 if self.b_stationary else 0)
            )
            self.fc1_epi_shfl = (True if fc1_epi_shfl is None else bool(fc1_epi_shfl)) and fc1
            self.streamk_fc1 = (
                sk_on
                and fc1
                and n_tile <= _FC1_STREAMK_MAX_N_TILE
                and self.kt > 1
                and self.tail_k == 0
            )
            self.stg_warps = int(stg_warps)
            assert self.stg_warps in (2, 4), self.stg_warps
            self.stg_warp = _GATHER_WARP + self.gather_warps
            self.threads = 32 * (self.stg_warp + self.stg_warps)
            if fc1:
                self.epi_floats = (4 * self.epi_n) if self.fc1_epi_shfl else (self.epi_n * _EPI_ROW)
            elif self.fc2_warp_shfl:
                self.epi_floats = 0
            else:
                self.epi_floats = self.epi_n * MMA_M // 2
            a_mma_bytes = self.a_mma_stages * (MMA_M * KBLK)
            if self.b_stationary:
                stage = self.pack_stage_bytes + 2 * SF_STAGE_BYTES
                b_fixed = (
                    self.b_buf_slots * self.kt_128 * self.b_stage_bytes
                    + self.sfb_stages * SF_STAGE_BYTES
                )
            else:
                stage = (
                    self.pack_stage_bytes
                    + 2 * (self.b_stage_bytes + SF_STAGE_BYTES)
                    + 2 * SF_STAGE_BYTES
                )
                b_fixed = 0
            bar_bytes = 256
            reserve = a_mma_bytes + b_fixed + self.epi_floats * 4 + bar_bytes
            stage_cap = max_stages
            if self.pdl_coresident:
                pdl_cap = (
                    _PDL_FC1_MAX_STAGES
                    if fc1
                    else (_PDL_FC2_BSTAT_MAX_STAGES if self.b_stationary else _PDL_FC2_MAX_STAGES)
                )
                stage_cap = min(stage_cap, pdl_cap)
            self.num_stages = max(2, min(stage_cap, (cap - reserve) // stage))
            self.b_stages = (
                self.b_buf_slots * self.kt_128 if self.b_stationary else self.num_stages * 2
            )
            if not self.b_stationary:
                self.sfb_stages = self.num_stages * 2
            raw_smem = (
                a_mma_bytes + b_fixed + self.num_stages * stage + self.epi_floats * 4 + bar_bytes
            )
            self.smem_bytes = (raw_smem + 1023) // 1024 * 1024
        else:
            self.w_stride_bytes = (hidden if fc1 else inter) // 2
            self.valid_bytes = (hidden if fc1 else v_inter) // 2
            self.sf_atoms_per_mt = (hidden if fc1 else inter) // KBLK
            self.pack_row_bytes = 0
            self.pack_stage_bytes = 0
            self.pack_swizzle_128b = False
            self.pack_l2_promo = 0
            self.a_mma_stages = 0
            self.tail_sub = 0
            self.tail_k = 0 if fc1 else (v_inter % KBLK)
            self.tail_chunks = self.tail_k // 16
            self.tail_kp = self.tail_k // 32
            self.kt = self.kt_128
            self.b_stationary = (
                self.fast_fc2
                and n_tile <= _FAST_FC2_BSTAT_MAX_N_TILE
                and self.kt <= _FAST_FC2_BSTAT_MAX_KT
            )
            self.b_buf_slots = (
                2 if (self.rank3_fast and self.b_stationary and bool(double_buf_b)) else 1
            )
            self.compact_sfb = False
            self.fc1_epi_shfl = bool(fc1_epi_shfl) and fc1
            self.streamk_fc1 = (
                sk_on
                and fc1
                and n_tile <= _FC1_STREAMK_MAX_N_TILE
                and self.kt > 1
                and self.tail_k == 0
            )
            self.stg_warps = 0
            self.stg_warp = -1
            self.threads = 32 * (_GATHER_WARP + self.gather_warps)
            if self.b_stationary:
                stage = MMA_M * self.kblk + SF_STAGE_BYTES
                b_fixed = self.b_buf_slots * self.kt * (self.b_stage_bytes + SF_STAGE_BYTES)
            else:
                stage = MMA_M * self.kblk + self.b_stage_bytes + 2 * SF_STAGE_BYTES
                b_fixed = 0
            if fc1:
                self.epi_floats = (4 * self.epi_n) if self.fc1_epi_shfl else (self.epi_n * _EPI_ROW)
            elif self.fc2_warp_shfl:
                self.epi_floats = 0
            else:
                self.epi_floats = self.epi_n * MMA_M // 2
            hdr = 256 if self.rank3_fast else 1024
            reserve = (1024 if self.rank3_fast else 4096) + b_fixed + self.epi_floats * 4
            stage_cap = max_stages
            if self.pdl_coresident:
                pdl_cap = (
                    _PDL_FC1_MAX_STAGES
                    if fc1
                    else (_PDL_FC2_BSTAT_MAX_STAGES if self.b_stationary else _PDL_FC2_MAX_STAGES)
                )
                stage_cap = min(stage_cap, pdl_cap)
            self.num_stages = max(2, min(stage_cap, (cap - reserve) // stage))
            self.b_stages = self.b_buf_slots * self.kt if self.b_stationary else self.num_stages
            self.sfb_stages = self.b_stages
            raw_smem = hdr + self.num_stages * stage + b_fixed + self.epi_floats * 4
            self.smem_bytes = (raw_smem + 1023) // 1024 * 1024
        sfb_tmem_slots = self.kt_128 if self.b_stationary else 1
        cols = 2 * n_tile + 16 + 16 * sfb_tmem_slots
        self.tmem_cols = 32
        while self.tmem_cols < cols:
            self.tmem_cols *= 2
        self.acc_cols = 2 * n_tile

    # ------------------------------------------------------------------ host
    def _a_tensors(self, tiled_mma, a_layout, sfa_layout, cl, w_ptr, w_sf_ptr, m, k, num_experts):
        a = cute.make_tensor(w_ptr, cute.make_ordered_layout((m, k, num_experts), order=(1, 0, 2)))
        sfa = cute.make_tensor(w_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a.shape, SF_VEC))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_one, self.mma_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int8
        )
        tma_sfa, tSFA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, sfa, sfa_one, self.sf_mma_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int16
        )
        return tma_a, tA, tma_sfa, tSFA

    def _make_shared_storage(self, a_layout, b_layout, sfa_layout, sfb_layout):
        S = self.num_stages
        a_sz = cute.cosize(a_layout.outer)
        b_sz = cute.cosize(b_layout.outer)
        sfa_sz = cute.cosize(sfa_layout)
        sfb_sz = cute.cosize(sfb_layout)
        if self.dual_tma:
            fields = {
                "sA": cute.struct.Align[cute.struct.MemRange[cutlass.Int8, a_sz], 1024],
                "sB": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, b_sz], 1024],
                "sSFA": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E8M0FNU, sfa_sz], 128],
                "sSFB": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E8M0FNU, sfb_sz], 128],
                "full": cute.struct.MemRange[cutlass.Int64, S],
                "empty": cute.struct.MemRange[cutlass.Int64, S],
                "b_full": cute.struct.MemRange[cutlass.Int64, self.b_buf_slots],
                "b_empty": cute.struct.MemRange[cutlass.Int64, self.b_buf_slots],
                "sfb_empty": cute.struct.MemRange[cutlass.Int64, 1],
                "acc_full": cute.struct.MemRange[cutlass.Int64, 2],
                "acc_empty": cute.struct.MemRange[cutlass.Int64, 2],
                "tmem_ready": cutlass.Int64,
                "tmem_free": cutlass.Int64,
                "tmem_holding_buf": cutlass.Int32,
            }
            return cute.struct(type("SharedStorageDualTma", (), {"__annotations__": fields}))
        if self.packed_tma:
            # Place 1024B-aligned buffers first to avoid barrier-header alignment padding waste.
            fields = {
                "sA_mma": cute.struct.Align[cute.struct.MemRange[cutlass.Int8, a_sz], 1024],
                "sB": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, b_sz], 1024],
                "sA_pack": cute.struct.Align[
                    cute.struct.MemRange[cutlass.Int8, S * self.pack_stage_bytes], 1024
                ],
                "sSFA": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E8M0FNU, sfa_sz], 128],
                "sSFB": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E8M0FNU, sfb_sz], 128],
            }
            if self.epi_floats > 0:
                fields["sEpi"] = cute.struct.Align[
                    cute.struct.MemRange[Float32, self.epi_floats], 16
                ]
            fields["pack_full"] = cute.struct.MemRange[cutlass.Int64, S]
            fields["empty"] = cute.struct.MemRange[cutlass.Int64, S]
            fields["mma_full"] = cute.struct.MemRange[cutlass.Int64, self.a_mma_stages]
            fields["mma_empty"] = cute.struct.MemRange[cutlass.Int64, self.a_mma_stages]
            if self.b_stationary:
                fields["b_full"] = cute.struct.MemRange[cutlass.Int64, self.b_buf_slots]
                fields["b_empty"] = cute.struct.MemRange[cutlass.Int64, self.b_buf_slots]
            else:
                fields["b_full"] = cute.struct.MemRange[cutlass.Int64, S]
            fields.update(
                {
                    "acc_full": cute.struct.MemRange[cutlass.Int64, 2],
                    "acc_empty": cute.struct.MemRange[cutlass.Int64, 2],
                    "tmem_ready": cutlass.Int64,
                    "tmem_free": cutlass.Int64,
                    "tmem_holding_buf": cutlass.Int32,
                }
            )
            return cute.struct(type("SharedStoragePacked", (), {"__annotations__": fields}))
        if self.rank3_fast:
            fields = {
                "sA": cute.struct.Align[cute.struct.MemRange[cutlass.Int8, a_sz], 1024],
                "sB": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, b_sz], 1024],
                "sSFA": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E8M0FNU, sfa_sz], 128],
                "sSFB": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E8M0FNU, sfb_sz], 128],
            }
            if self.epi_floats > 0:
                fields["sEpi"] = cute.struct.Align[
                    cute.struct.MemRange[Float32, self.epi_floats], 16
                ]
            fields["full"] = cute.struct.MemRange[cutlass.Int64, S]
            fields["empty"] = cute.struct.MemRange[cutlass.Int64, S]
            if self.b_stationary:
                fields["b_full"] = cute.struct.MemRange[cutlass.Int64, self.b_buf_slots]
                fields["b_empty"] = cute.struct.MemRange[cutlass.Int64, self.b_buf_slots]
            fields.update(
                {
                    "acc_full": cute.struct.MemRange[cutlass.Int64, 2],
                    "acc_empty": cute.struct.MemRange[cutlass.Int64, 2],
                    "tmem_ready": cutlass.Int64,
                    "tmem_free": cutlass.Int64,
                    "tmem_holding_buf": cutlass.Int32,
                }
            )
            return cute.struct(type("SharedStorageR3", (), {"__annotations__": fields}))
        fields = {
            "full": cute.struct.MemRange[cutlass.Int64, S],
            "empty": cute.struct.MemRange[cutlass.Int64, S],
        }
        if self.b_stationary:
            fields["b_full"] = cute.struct.MemRange[cutlass.Int64, 1]
            fields["b_empty"] = cute.struct.MemRange[cutlass.Int64, 1]
        fields.update(
            {
                "acc_full": cute.struct.MemRange[cutlass.Int64, 2],
                "acc_empty": cute.struct.MemRange[cutlass.Int64, 2],
                "tmem_ready": cutlass.Int64,
                "tmem_free": cutlass.Int64,
                "tmem_holding_buf": cutlass.Int32,
                "sA": cute.struct.Align[cute.struct.MemRange[cutlass.Int8, a_sz], 1024],
                "sB": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, b_sz], 1024],
                "sSFA": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E8M0FNU, sfa_sz], 128],
                "sSFB": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E8M0FNU, sfb_sz], 128],
            }
        )
        if self.epi_floats > 0:
            fields["sEpi"] = cute.struct.Align[cute.struct.MemRange[Float32, self.epi_floats], 16]
        return cute.struct(type("SharedStorage", (), {"__annotations__": fields}))

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        w_sf_ptr: cute.Pointer,
        w_addr: Int64,
        w_sf_addr: Int64,
        num_experts: Int32,
        x_addr: Int64,
        x_sf_addr: Int64,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        ws_flag_addr: Int64,
        ws_parts_addr: Int64,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        p2t: cute.Tensor,
        num_tiles: cute.Tensor,
        grid_ctas: Int32,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
        stream: cuda.CUstream,
    ):
        S = self.num_stages
        B_S = self.b_stages
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler[:2],
        )
        if cutlass.const_expr(self.dual_tma):
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.Int8, S)
            b_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, B_S
            )
            sfa_layout = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.sf_mma_tiler, SF_VEC, S
            )
            sfb_layout = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.sf_mma_tiler, SF_VEC, self.sfb_stages
            )
            tma_d0 = cuda_exp.create_tensor_map_tiled(
                global_address=w_addr,
                dtype=cutlass.Float4E2M1FNx2,
                tma_format=cuda_exp.TensorMapDataFormat.B4X16_P64,
                global_dims=[128, Int64(num_experts) * Int64(self.hidden)],
                global_strides=[96 // 16],
                box_dims=[128, MMA_M],
                swizzle=cuda_exp.TensorMapSwizzle.s128b,
                l2_promotion=cuda_exp.TensorMapL2Promotion.l2_128b,
            )
            tma_d1 = cuda_exp.create_tensor_map_tiled(
                global_address=w_addr + Int64(32),
                dtype=cutlass.Float4E2M1FNx2,
                tma_format=cuda_exp.TensorMapDataFormat.B4X16_P64,
                global_dims=[128, Int64(num_experts) * Int64(self.hidden)],
                global_strides=[96 // 16],
                box_dims=[128, MMA_M],
                swizzle=cuda_exp.TensorMapSwizzle.s128b,
                l2_promotion=cuda_exp.TensorMapL2Promotion.none,
            )
            self.shared_storage = self._make_shared_storage(
                a_layout, b_layout, sfa_layout, sfb_layout
            )
            kernel_call = self.kernel_dual_tma(
                tiled_mma,
                tma_d0,
                tma_d1,
                w_sf_addr,
                h_addr,
                h_sf_addr,
                y_addr,
                ws_flag_addr,
                ws_parts_addr,
                tile_expert,
                tile_limit,
                p2t,
                num_tiles,
                prefetch_ptr,
                prefetch_bytes,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
            )
        elif cutlass.const_expr(self.packed_tma):
            a_layout = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, cutlass.Int8, self.a_mma_stages
            )
            b_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, B_S
            )
            sfa_layout = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.sf_mma_tiler, SF_VEC, S * 2
            )
            sfb_layout = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.sf_mma_tiler, SF_VEC, self.sfb_stages
            )
            sw_enum = (
                cuda_exp.TensorMapSwizzle.s128b
                if self.pack_swizzle_128b
                else cuda_exp.TensorMapSwizzle.none
            )
            if cutlass.const_expr(self.pack_l2_promo == 0):
                l2_enum = cuda_exp.TensorMapL2Promotion.none
            elif cutlass.const_expr(self.pack_l2_promo == 256):
                l2_enum = cuda_exp.TensorMapL2Promotion.l2_256b
            else:
                l2_enum = cuda_exp.TensorMapL2Promotion.l2_128b
            m_full = 2 * self.inter if self.fc1 else self.hidden
            tma_pack = cuda_exp.create_tensor_map_tiled(
                global_address=w_addr,
                dtype=cutlass.Uint8,
                global_dims=[self.valid_bytes, Int64(num_experts) * Int64(m_full)],
                global_strides=[self.w_stride_bytes // 16],
                box_dims=[self.pack_row_bytes, MMA_M],
                swizzle=sw_enum,
                l2_promotion=l2_enum,
            )
            self.shared_storage = self._make_shared_storage(
                a_layout, b_layout, sfa_layout, sfb_layout
            )
            kernel_call = self.kernel_packed(
                tiled_mma,
                tma_pack,
                w_sf_addr,
                x_addr,
                x_sf_addr,
                h_addr,
                h_sf_addr,
                y_addr,
                ws_flag_addr,
                ws_parts_addr,
                tile_expert,
                tile_limit,
                p2t,
                num_tiles,
                prefetch_ptr,
                prefetch_bytes,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
            )
        else:
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.Int8, S)
            b_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, B_S
            )
            sfa_layout = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.sf_mma_tiler, SF_VEC, S
            )
            sfb_layout = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.sf_mma_tiler, SF_VEC, B_S
            )
            cl = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
            tma_a, tA, tma_sfa, tSFA = self._a_tensors(
                tiled_mma, a_layout, sfa_layout, cl, w_ptr, w_sf_ptr,
                2 * self.inter if self.fc1 else self.hidden, self.hidden if self.fc1 else self.inter, num_experts,
            )  # fmt: skip
            a_one = cute.slice_(a_layout, (None, None, None, 0))
            sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
            self.tx_bytes_a = cute.size_in_bytes(cutlass.Float4E2M1FN, a_one)
            self.tx_bytes_sfa = cute.size_in_bytes(cutlass.Float8E8M0FNU, sfa_one)
            self.tx_bytes = self.tx_bytes_a + self.tx_bytes_sfa
            self.shared_storage = self._make_shared_storage(
                a_layout, b_layout, sfa_layout, sfb_layout
            )
            kernel_call = self.kernel(
                tiled_mma,
                tma_a,
                tA,
                tma_sfa,
                tSFA,
                x_addr,
                x_sf_addr,
                h_addr,
                h_sf_addr,
                y_addr,
                ws_flag_addr,
                ws_parts_addr,
                tile_expert,
                tile_limit,
                p2t,
                num_tiles,
                prefetch_ptr,
                prefetch_bytes,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
                cl,
            )
        if cutlass.const_expr(
            _SUPPORTS_LAUNCH_CARVEOUT and self.preferred_smem_carveout is not None
        ):
            kernel_call.launch(
                grid=(grid_ctas, 1, 1),
                block=[self.threads, 1, 1],
                cluster=(1, 1, 1),
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=True,
                preferred_smem_carveout=self.preferred_smem_carveout,
            )
        else:
            kernel_call.launch(
                grid=(grid_ctas, 1, 1),
                block=[self.threads, 1, 1],
                cluster=(1, 1, 1),
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=True,
            )

    # ------------------------------------------------------------------ device (L2 prefetch)
    @cute.jit
    def _prefetch_l2_fc2(
        self,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
        bid: Int32,
        nctas: Int32,
    ):
        """Prefetch ``prefetch_bytes`` of the next layer's weight into L2 from the tail SM-wave of
        FC2 weight-producer CTAs."""
        workers = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
        tail_w = cutlass.min(workers, Int32(self.prefetch_tail_ctas))
        start_cta = workers - tail_w
        if bid >= start_cta:
            n_chunks = (prefetch_bytes + Int32(_PREFETCH_CHUNK_BYTES - 1)) >> Int32(
                _PREFETCH_CHUNK_SHIFT
            )
            idx = bid - start_cta
            while idx < n_chunks:
                off = idx << Int32(_PREFETCH_CHUNK_SHIFT)
                sz = (
                    cutlass.min(prefetch_bytes - off, Int32(_PREFETCH_CHUNK_BYTES)) >> Int32(4)
                ) << Int32(4)
                if sz > Int32(0):
                    with cute.arch.elect_one():
                        _prefetch_l2(prefetch_ptr + Int64(off), sz)
                idx = idx + tail_w

    # ------------------------------------------------------------------ device (zero-staging dual_tma FC2)
    @cute.kernel
    def kernel_dual_tma(
        self,
        tiled_mma: cute.TiledMma,
        tma_d0: cutlass.GridConstant[cuda_exp.TensorMap],
        tma_d1: cutlass.GridConstant[cuda_exp.TensorMap],
        w_sf_addr: Int64,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        ws_flag_addr: Int64,
        ws_parts_addr: Int64,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        p2t: cute.Tensor,
        num_tiles: cute.Tensor,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
    ):
        S = self.num_stages
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid_, _, _ = cute.arch.block_idx()
        nctas_, _, _ = cute.arch.grid_dim()
        bid = Int32(bid_)
        nctas = Int32(nctas_)

        st = utils.SmemAllocator().allocate(self.shared_storage)
        p0 = tma_d0.get_ptr()
        p1 = tma_d1.get_ptr()
        if warp == _TMA_WARP:
            prims.prefetch_tensormap(p0)
            prims.prefetch_tensormap(p1)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(st.full.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(self.b_buf_slots):
                    cute.arch.mbarrier_init(st.b_full.data_ptr() + i, 32 * self.gather_warps)
                    cute.arch.mbarrier_init(st.b_empty.data_ptr() + i, 1)
                cute.arch.mbarrier_init(st.sfb_empty.data_ptr(), 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(st.acc_full.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(st.acc_empty.data_ptr() + i, _EPI_WARPS)
                cute.arch.mbarrier_init(st.tmem_ready, 1)
                cute.arch.mbarrier_init(st.tmem_free, _EPI_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if warp == _MMA_WARP:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holding_buf)
            cute.arch.relinquish_tmem_alloc_permit()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(st.tmem_ready)
        if cutlass.const_expr(not self.early_weights):
            _griddepcontrol_wait()
        nt = Int32(num_tiles[0])
        if warp == _TMA_WARP:
            self._produce_weights_dual_tma(
                st,
                p0.toint(),
                p1.toint(),
                w_sf_addr,
                tile_expert,
                nt,
                bid,
                nctas,
                prefetch_ptr,
                prefetch_bytes,
            )
        elif warp >= _GATHER_WARP:
            self._produce_tokens_dual_tma(
                st, h_addr, h_sf_addr, tile_limit, p2t, nt, bid, nctas, warp - _GATHER_WARP
            )
        elif warp == _MMA_WARP:
            self._mma_dual_tma(
                st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt, bid, nctas
            )
        elif warp < _EPI_WARPS:
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            self._epilogue(
                st,
                tiled_mma,
                tile_limit,
                h_addr,
                h_sf_addr,
                y_addr,
                ws_flag_addr,
                ws_parts_addr,
                nt,
                bid,
                nctas,
                tidx,
            )
        _griddepcontrol_launch_dependents()

    @cute.jit
    def _produce_weights_dual_tma(
        self,
        st,
        p0: Int64,
        p1: Int64,
        w_sf_addr: Int64,
        tile_expert,
        nt: Int32,
        bid: Int32,
        nctas: Int32,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
    ):
        S = self.num_stages
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        sa_base = st.sA.data_ptr().toint()
        sfa_base = st.sSFA.data_ptr().toint()
        sf_mt_stride = self.sf_atoms_per_mt * SF_STAGE_BYTES
        ev0 = (
            Int64(_EVICT_NORMAL)
            if cutlass.const_expr(self.dual_tma_ev0_normal)
            else Int64(_EVICT_FIRST)
        )
        ev1 = Int64(_EVICT_FIRST)
        u, u_end = self._cta_chunk(nt, bid, nctas)
        if u < u_end:
            c, mi = self._unit(u)
            e = Int32(tile_expert[c])
            s = Int32(0)
            empty_phase = Int32(1)
            while u < u_end:
                row = e * Int32(self.hidden) + mi * Int32(MMA_M)
                sf_addr = w_sf_addr + (Int64(e) * Int64(self.mt) + Int64(mi)) * Int64(sf_mt_stride)
                self._wait_mbar(empty + s, empty_phase, False)
                mbar0 = full + s
                mbar0_i = mbar0.toint()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar0, 8192 + 512)
                    _tma_load_2d_ptr(sa_base + s * Int32(16384), p0, Int32(0), row, mbar0_i, ev0)
                    _cp_async_bulk_1d_evict(
                        sfa_base + s * Int32(512),
                        sf_addr,
                        Int32(512),
                        mbar0_i,
                        Int64(_EVICT_FIRST),
                    )
                s = s + Int32(1)
                if s == Int32(S):
                    s = Int32(0)
                    empty_phase = empty_phase ^ Int32(1)
                self._wait_mbar(empty + s, empty_phase, False)
                mbar1 = full + s
                mbar1_i = mbar1.toint()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar1, 8192 + 512)
                    _tma_load_2d_ptr(sa_base + s * Int32(16384), p1, Int32(0), row, mbar1_i, ev1)
                    _cp_async_bulk_1d_evict(
                        sfa_base + s * Int32(512),
                        sf_addr + Int64(512),
                        Int32(512),
                        mbar1_i,
                        Int64(_EVICT_FIRST),
                    )
                s = s + Int32(1)
                if s == Int32(S):
                    s = Int32(0)
                    empty_phase = empty_phase ^ Int32(1)
                u = u + Int32(1)
                mi = mi + Int32(1)
                if mi == Int32(self.mt):
                    mi = Int32(0)
                    c = c + Int32(1)
                    if u < u_end:
                        e = Int32(tile_expert[c])
        if (prefetch_ptr != Int64(0)) & (prefetch_bytes > Int32(0)):
            _griddepcontrol_launch_dependents()
            self._prefetch_l2_fc2(prefetch_ptr, prefetch_bytes, bid, nctas)

    @cute.jit
    def _produce_tokens_dual_tma(
        self,
        st,
        h_addr: Int64,
        h_sf_addr: Int64,
        tile_limit,
        p2t,
        nt: Int32,
        bid: Int32,
        nctas: Int32,
        gw: Int32,
    ):
        """B-stationary FC2 gather for +32B overlapped dual-TMA: places k=0..127 at ch=0..7 of slot 0
        and k=128..191 at ch=4..7 of slot 1 (matching tma_d1's kp=2..3), plus 1-slot sSFB (2 atoms)."""
        n_tile = self.n_tile
        rows_w = min(32, n_tile)
        cpr = self.kblk // 16
        cpl = rows_w * cpr // 32
        b_full, b_empty = st.b_full.data_ptr(), st.b_empty.data_ptr()
        sfb_empty = st.sfb_empty.data_ptr()
        lane = cute.arch.lane_idx()
        sb_base = st.sB.data_ptr().toint()
        sfb_base = st.sSFB.data_ptr().toint()
        src = cute.make_rmem_tensor((cpl,), Int64)
        ok = cute.make_rmem_tensor((cpl,), cutlass.Boolean)
        r_first = gw * 32
        row_bytes = self.h_stride
        sf_row_bytes = self.h_sf_stride
        u_start, u_end = self._cta_chunk(nt, bid, nctas)
        c = Int32(0)
        c_last = Int32(-1)
        sf_src = Int64(0)
        sf_ok = cutlass.Boolean(False)
        if u_start < u_end:
            c = u_start // self.mt
            c_last = (u_end - 1) // self.mt
            sf_src, sf_ok = self._token_sources_shfl(
                c,
                h_addr,
                h_sf_addr,
                row_bytes,
                sf_row_bytes,
                tile_limit,
                p2t,
                lane,
                r_first,
                src,
                ok,
            )
        if cutlass.const_expr(self.early_weights):
            _griddepcontrol_wait()
        bs = Int32(0)
        b_empty_phase = Int32(1)
        sfb_empty_phase = Int32(1)
        while c <= c_last:
            self._wait_mbar(b_empty + bs, b_empty_phase, False)
            b_slot0 = bs * Int32(2)
            b_stage0 = sb_base + b_slot0 * Int32(self.b_stage_bytes)
            b_stage1 = b_stage0 + Int32(self.b_stage_bytes)
            for i in cutlass.range_constexpr(cpl):
                idx = lane + 32 * i
                n = r_first + idx // cpr
                ch = idx % cpr
                if ok[i]:
                    dst0 = b_stage0 + (n // 8) * 1024 + (n % 8) * 128 + ((ch ^ (n % 8)) * 16)
                    _cp_async_16_ca_l2(dst0, src[i])
                    if ch < 4:
                        ch_hi = ch + 4
                        dst1 = b_stage1 + (n // 8) * 1024 + (n % 8) * 128 + ((ch_hi ^ (n % 8)) * 16)
                        _cp_async_16_ca_l2(dst1, src[i] + Int64(KBLK))
            if cutlass.const_expr(self.b_buf_slots == 2):
                self._wait_mbar(sfb_empty, sfb_empty_phase, False)
            if sf_ok:
                n = r_first + lane
                dst_sf0 = sfb_base + (n % 32) * 16 + (n // 32) * 4
                _cp_async_4_ca_l2(dst_sf0, sf_src)
                _cp_async_4_ca_l2(dst_sf0 + Int32(SF_STAGE_BYTES), sf_src + Int64(KBLK // SF_VEC))
            cute.arch.cp_async_mbarrier_arrive_noinc(b_full + bs)
            if cutlass.const_expr(self.b_buf_slots == 2):
                sfb_empty_phase = sfb_empty_phase ^ Int32(1)
                bs = bs ^ Int32(1)
                if bs == Int32(0):
                    b_empty_phase = b_empty_phase ^ Int32(1)
            else:
                b_empty_phase = b_empty_phase ^ Int32(1)
            c = c + Int32(1)
            if c <= c_last:
                sf_src, sf_ok = self._token_sources_shfl(
                    c,
                    h_addr,
                    h_sf_addr,
                    row_bytes,
                    sf_row_bytes,
                    tile_limit,
                    p2t,
                    lane,
                    r_first,
                    src,
                    ok,
                )

    @cute.jit
    def _mma_dual_tma(
        self,
        st,
        tiled_mma,
        a_layout,
        b_layout,
        sfa_layout,
        sfb_layout,
        nt: Int32,
        bid: Int32,
        nctas: Int32,
    ):
        S = self.num_stages
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        b_full, b_empty = st.b_full.data_ptr(), st.b_empty.data_ptr()
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_base = cute.make_tensor(
            acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        )
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        sfb_one = cute.slice_(sfb_layout, (None, None, None, 0))
        sfa_tmem_lay = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma, self.sf_mma_tiler, SF_VEC, sfa_one
        )
        sfb_tmem_lay = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma, self.sf_mma_tiler, SF_VEC, sfb_one
        )
        sSFA = st.sSFA.get_tensor(sfa_layout)
        sSFB = st.sSFB.get_tensor(sfb_layout)
        tCtSFA0 = cute.make_tensor(
            cute.recast_ptr(acc_ptr + self.acc_cols, dtype=cutlass.Float8E8M0FNU), sfa_tmem_lay
        )
        tCtSFA1 = cute.make_tensor(
            cute.recast_ptr(acc_ptr + self.acc_cols + 4, dtype=cutlass.Float8E8M0FNU), sfa_tmem_lay
        )
        s2t_sfa0, tCsSFA0, tCtSFA0_s2t = _s2t_copy_and_partition(sSFA, tCtSFA0)
        s2t_sfa1, tCsSFA1, tCtSFA1_s2t = _s2t_copy_and_partition(sSFA, tCtSFA1)
        tCtSFB0 = cute.make_tensor(
            cute.recast_ptr(acc_ptr + self.acc_cols + 16, dtype=cutlass.Float8E8M0FNU), sfb_tmem_lay
        )
        tCtSFB1 = cute.make_tensor(
            cute.recast_ptr(acc_ptr + self.acc_cols + 20, dtype=cutlass.Float8E8M0FNU), sfb_tmem_lay
        )
        s2t_sfb0, tCsSFB0, tCtSFB0_s2t = _s2t_copy_and_partition(sSFB, tCtSFB0)
        s2t_sfb1, tCsSFB1, tCtSFB1_s2t = _s2t_copy_and_partition(sSFB, tCtSFB1)

        tCrA = tiled_mma.make_fragment_A(st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner))
        tCrB = tiled_mma.make_fragment_B(st.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner))

        if cutlass.const_expr(self.early_weights):
            _griddepcontrol_wait()
        u, u_end = self._cta_chunk(nt, bid, nctas)
        s = Int32(0)
        full_phase = Int32(0)
        bs = Int32(0)
        b_full_phase = Int32(0)
        a = Int32(0)
        acc_empty_phase = Int32(1)
        if u < u_end:
            c, mi = self._unit(u)
            last_c = Int32(-1)
            while u < u_end:
                if c != last_c:
                    self._wait_mbar(b_full + bs, b_full_phase, False)
                    with cute.arch.elect_one():
                        cute.arch.fence_proxy("async.shared", space="cta")
                    cute.copy(s2t_sfb0, tCsSFB0[(None, None, None, None, Int32(0))], tCtSFB0_s2t)
                    cute.copy(s2t_sfb1, tCsSFB1[(None, None, None, None, Int32(1))], tCtSFB1_s2t)
                    if cutlass.const_expr(self.b_buf_slots == 2):
                        with cute.arch.elect_one():
                            tcgen05.commit(st.sfb_empty.data_ptr())
                    last_c = c
                self._wait_mbar(acc_empty + a, acc_empty_phase, False)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                tAcc = tAcc_base[(None, None, None, a)]
                b_slot0 = bs * Int32(2)
                b_slot1 = b_slot0 + Int32(1)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                self._wait_mbar(full + s, full_phase, False)
                cute.copy(s2t_sfa0, tCsSFA0[(None, None, None, None, s)], tCtSFA0_s2t)
                for kp in cutlass.range_constexpr(4):
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA0[(None, None, kp)].iterator)
                    tiled_mma.set(tcgen05.Field.SFB, tCtSFB0[(None, None, kp)].iterator)
                    cute.gemm(
                        tiled_mma,
                        tAcc[(None, 0, 0)],
                        tCrA[(None, 0, kp, s)],
                        tCrB[(None, 0, kp, b_slot0)],
                        tAcc[(None, 0, 0)],
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty + s)
                s = s + Int32(1)
                if s == Int32(S):
                    s = Int32(0)
                    full_phase = full_phase ^ Int32(1)
                self._wait_mbar(full + s, full_phase, False)
                cute.copy(s2t_sfa1, tCsSFA1[(None, None, None, None, s)], tCtSFA1_s2t)
                for kp in cutlass.range_constexpr(2):
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA1[(None, None, kp)].iterator)
                    tiled_mma.set(tcgen05.Field.SFB, tCtSFB1[(None, None, kp)].iterator)
                    cute.gemm(
                        tiled_mma,
                        tAcc[(None, 0, 0)],
                        tCrA[(None, 0, kp + 2, s)],
                        tCrB[(None, 0, kp + 2, b_slot1)],
                        tAcc[(None, 0, 0)],
                    )
                with cute.arch.elect_one():
                    tcgen05.commit(empty + s)
                s = s + Int32(1)
                if s == Int32(S):
                    s = Int32(0)
                    full_phase = full_phase ^ Int32(1)
                u = u + Int32(1)
                mi = mi + Int32(1)
                if mi == Int32(self.mt):
                    mi = Int32(0)
                    c = c + Int32(1)
                    if u < u_end:
                        with cute.arch.elect_one():
                            tcgen05.commit(b_empty + bs)
                        if cutlass.const_expr(self.b_buf_slots == 2):
                            bs = bs ^ Int32(1)
                            if bs == Int32(0):
                                b_full_phase = b_full_phase ^ Int32(1)
                        else:
                            b_full_phase = b_full_phase ^ Int32(1)
                with cute.arch.elect_one():
                    tcgen05.commit(acc_full + a)
                a = a ^ Int32(1)
                if a == Int32(0):
                    acc_empty_phase = acc_empty_phase ^ Int32(1)
        self._wait_mbar(st.tmem_free, Int32(0), False)
        cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)

    # ------------------------------------------------------------------ device
    @cute.kernel
    def kernel_packed(
        self,
        tiled_mma: cute.TiledMma,
        tma_pack: cutlass.GridConstant[cuda_exp.TensorMap],
        w_sf_addr: Int64,
        x_addr: Int64,
        x_sf_addr: Int64,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        ws_flag_addr: Int64,
        ws_parts_addr: Int64,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        p2t: cute.Tensor,
        num_tiles: cute.Tensor,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
    ):
        S = self.num_stages
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid_, _, _ = cute.arch.block_idx()
        nctas_, _, _ = cute.arch.grid_dim()
        bid = Int32(bid_)
        nctas = Int32(nctas_)

        st = utils.SmemAllocator().allocate(self.shared_storage)
        tma_pack_ptr = tma_pack.get_ptr()
        if warp == _TMA_WARP:
            prims.prefetch_tensormap(tma_pack_ptr)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(st.pack_full.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(self.a_mma_stages):
                    cute.arch.mbarrier_init(st.mma_full.data_ptr() + i, self.stg_warps)
                    cute.arch.mbarrier_init(st.mma_empty.data_ptr() + i, 1)
                if cutlass.const_expr(self.b_stationary):
                    for i in cutlass.range_constexpr(self.b_buf_slots):
                        cute.arch.mbarrier_init(st.b_full.data_ptr() + i, 32 * self.gather_warps)
                        cute.arch.mbarrier_init(st.b_empty.data_ptr() + i, 1)
                else:
                    for i in cutlass.range_constexpr(S):
                        cute.arch.mbarrier_init(st.b_full.data_ptr() + i, 32 * self.gather_warps)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(st.acc_full.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(st.acc_empty.data_ptr() + i, _EPI_WARPS)
                cute.arch.mbarrier_init(st.tmem_ready, 1)
                cute.arch.mbarrier_init(st.tmem_free, _EPI_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if warp == _MMA_WARP:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holding_buf)
            cute.arch.relinquish_tmem_alloc_permit()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(st.tmem_ready)
        if cutlass.const_expr(not self.early_weights):
            _griddepcontrol_wait()
            if cutlass.const_expr(self.early_release and self.tma_release_rem < 0):
                _griddepcontrol_launch_dependents()
        nt = Int32(num_tiles[0])
        if warp == _TMA_WARP:
            self._produce_weights_packed(
                st, tma_pack_ptr.toint(), w_sf_addr, tile_expert, nt, bid, nctas
            )
            if cutlass.const_expr(not self.fc1):
                if (prefetch_ptr != Int64(0)) & (prefetch_bytes > Int32(0)):
                    _griddepcontrol_launch_dependents()
                    self._prefetch_l2_fc2(prefetch_ptr, prefetch_bytes, bid, nctas)
        elif warp >= self.stg_warp:
            self._stage_weights_packed(st, nt, bid, nctas, warp - self.stg_warp)
        elif warp >= _GATHER_WARP:
            if cutlass.const_expr(self.b_stationary):
                self._produce_tokens_bstat_packed(
                    st, h_addr, h_sf_addr, tile_limit, p2t, nt, bid, nctas, warp - _GATHER_WARP
                )
            else:
                self._produce_tokens_packed(
                    st,
                    x_addr,
                    x_sf_addr,
                    h_addr,
                    h_sf_addr,
                    tile_limit,
                    p2t,
                    nt,
                    bid,
                    nctas,
                    warp - _GATHER_WARP,
                )
        elif warp == _MMA_WARP:
            self._mma_packed(
                st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt, bid, nctas
            )
        elif warp < _EPI_WARPS:
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            self._epilogue(
                st,
                tiled_mma,
                tile_limit,
                h_addr,
                h_sf_addr,
                y_addr,
                ws_flag_addr,
                ws_parts_addr,
                nt,
                bid,
                nctas,
                tidx,
            )
        if cutlass.const_expr(not self.early_release):
            _griddepcontrol_launch_dependents()

    @cute.jit
    def _issue_packed_stage(
        self,
        pack_base: Int32,
        sfa_base: Int32,
        tma_pack_ptr: Int64,
        w_sf_addr: Int64,
        pack_full,
        s: Int32,
        e: Int32,
        mi: Int32,
        kk: Int32,
        sf_bytes: cutlass.Constexpr[int],
    ):
        m_full = 2 * self.inter if self.fc1 else self.hidden
        mt_full = m_full // MMA_M
        sf_mt_stride = self.sf_atoms_per_mt * SF_STAGE_BYTES
        row = e * Int32(m_full) + mi * Int32(MMA_M)
        col = kk * Int32(self.pack_row_bytes)
        sf_addr = (
            w_sf_addr
            + (Int64(e) * Int64(mt_full) + Int64(mi)) * Int64(sf_mt_stride)
            + Int64(kk) * Int64(2 * SF_STAGE_BYTES)
        )
        mbar = pack_full + s
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, self.pack_stage_bytes + sf_bytes)
            _tma_load_2d_ptr(
                pack_base + s * Int32(self.pack_stage_bytes),
                tma_pack_ptr,
                col,
                row,
                mbar.toint(),
                Int64(_EVICT_FIRST),
            )
            _cp_async_bulk_1d_evict(
                sfa_base + s * Int32(2 * SF_STAGE_BYTES),
                sf_addr,
                Int32(sf_bytes),
                mbar.toint(),
                Int64(_EVICT_FIRST),
            )

    @cute.jit
    def _produce_weights_packed(
        self,
        st,
        tma_pack_ptr: Int64,
        w_sf_addr: Int64,
        tile_expert,
        nt: Int32,
        bid: Int32,
        nctas: Int32,
    ):
        S = self.num_stages
        pack_full, empty = st.pack_full.data_ptr(), st.empty.data_ptr()
        pack_base = st.sA_pack.data_ptr().toint()
        sfa_base = st.sSFA.data_ptr().toint()
        s = Int32(0)
        empty_phase = Int32(1)
        if cutlass.const_expr(self.contiguous_fc2):
            u, u_end = self._cta_chunk(nt, bid, nctas)
            if u < u_end:
                c, mi = self._unit(u)
                e = Int32(tile_expert[c])
                while u < u_end:
                    if cutlass.const_expr(self.tail_sub == 0):
                        for kk in cutlass.range(0, self.kt, 1, unroll=1):
                            _mbarrier_test_wait_cta(empty + s, empty_phase)
                            self._issue_packed_stage(
                                pack_base, sfa_base, tma_pack_ptr, w_sf_addr,
                                pack_full, s, e, mi, kk, 2 * SF_STAGE_BYTES,
                            )  # fmt: skip
                            s = s + 1
                            if s == S:
                                s = Int32(0)
                                empty_phase = empty_phase ^ 1
                    else:
                        for kk in cutlass.range(0, self.kt - 1, 1, unroll=1):
                            _mbarrier_test_wait_cta(empty + s, empty_phase)
                            self._issue_packed_stage(
                                pack_base, sfa_base, tma_pack_ptr, w_sf_addr,
                                pack_full, s, e, mi, kk, 2 * SF_STAGE_BYTES,
                            )  # fmt: skip
                            s = s + 1
                            if s == S:
                                s = Int32(0)
                                empty_phase = empty_phase ^ 1
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        self._issue_packed_stage(
                            pack_base, sfa_base, tma_pack_ptr, w_sf_addr,
                            pack_full, s, e, mi, Int32(self.kt - 1), SF_STAGE_BYTES,
                        )  # fmt: skip
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                    u = u + 1
                    mi = mi + 1
                    if mi == self.mt:
                        mi = Int32(0)
                        c = c + 1
                        if u < u_end:
                            e = Int32(tile_expert[c])
        elif cutlass.const_expr(self.streamk_fc1):
            k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
            k_rem = k_end - k_begin
            end_u = nt * self.mt
            u_sk = k_begin // self.kt
            k0_sk = k_begin - u_sk * self.kt
            u_dp = sk_units + bid
            g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
            k_left = Int32(0)
            released = Int32(0)
            if cutlass.const_expr(self.tma_release_rem >= 0):
                dp_cnt = cutlass.select_(
                    u_dp < end_u, (end_u - u_dp + g_step - Int32(1)) // g_step, Int32(0)
                )
                k_left = k_rem + dp_cnt * Int32(self.kt)
                if k_left <= Int32(self.tma_release_rem):
                    _griddepcontrol_launch_dependents()
                    released = Int32(1)
            last_c = Int32(-1)
            e = Int32(0)
            while (k_rem > 0) | (u_dp < end_u):
                u = Int32(0)
                k0 = Int32(0)
                k1 = Int32(self.kt)
                if k_rem > 0:
                    u = u_sk
                    k0 = k0_sk
                    k_cnt = cutlass.min(k_rem, self.kt - k0)
                    k1 = k0 + k_cnt
                    k_rem = k_rem - k_cnt
                    k0_sk = Int32(0)
                    u_sk = u_sk + 1
                else:
                    u = u_dp
                    u_dp = u_dp + g_step
                c, mi = self._unit(u)
                if c != last_c:
                    e = Int32(tile_expert[c])
                    last_c = c
                for kk in cutlass.range(k0, k1, 1, unroll=1):
                    _mbarrier_test_wait_cta(empty + s, empty_phase)
                    self._issue_packed_stage(
                        pack_base, sfa_base, tma_pack_ptr, w_sf_addr,
                        pack_full, s, e, mi, kk, 2 * SF_STAGE_BYTES,
                    )  # fmt: skip
                    s = s + 1
                    if s == S:
                        s = Int32(0)
                        empty_phase = empty_phase ^ 1
                    if cutlass.const_expr(self.tma_release_rem >= 0):
                        k_left = k_left - Int32(1)
                        if (released == Int32(0)) & (k_left <= Int32(self.tma_release_rem)):
                            _griddepcontrol_launch_dependents()
                            released = Int32(1)
        else:
            u = bid
            end = nt * self.mt
            g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
            k_left = Int32(0)
            released = Int32(0)
            if cutlass.const_expr(self.tma_release_rem >= 0):
                dp_cnt = cutlass.select_(u < end, (end - u + g_step - Int32(1)) // g_step, Int32(0))
                k_left = dp_cnt * Int32(self.kt)
                if k_left <= Int32(self.tma_release_rem):
                    _griddepcontrol_launch_dependents()
                    released = Int32(1)
            if u < end:
                step_c = g_step // self.mt
                step_mi = g_step - step_c * self.mt
                last_tile = cute.size(tile_expert) - 1
                c, mi = self._unit(u)
                e_next = Int32(tile_expert[cutlass.min(c, last_tile)])
                while u < end:
                    e = e_next
                    if cutlass.const_expr(self.tail_sub == 0):
                        for kk in cutlass.range(0, self.kt, 1, unroll=1):
                            _mbarrier_test_wait_cta(empty + s, empty_phase)
                            self._issue_packed_stage(
                                pack_base, sfa_base, tma_pack_ptr, w_sf_addr,
                                pack_full, s, e, mi, kk, 2 * SF_STAGE_BYTES,
                            )  # fmt: skip
                            s = s + 1
                            if s == S:
                                s = Int32(0)
                                empty_phase = empty_phase ^ 1
                            if cutlass.const_expr(self.tma_release_rem >= 0):
                                k_left = k_left - Int32(1)
                                if (released == Int32(0)) & (k_left <= Int32(self.tma_release_rem)):
                                    _griddepcontrol_launch_dependents()
                                    released = Int32(1)
                    else:
                        for kk in cutlass.range(0, self.kt - 1, 1, unroll=1):
                            _mbarrier_test_wait_cta(empty + s, empty_phase)
                            self._issue_packed_stage(
                                pack_base, sfa_base, tma_pack_ptr, w_sf_addr,
                                pack_full, s, e, mi, kk, 2 * SF_STAGE_BYTES,
                            )  # fmt: skip
                            s = s + 1
                            if s == S:
                                s = Int32(0)
                                empty_phase = empty_phase ^ 1
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        self._issue_packed_stage(
                            pack_base, sfa_base, tma_pack_ptr, w_sf_addr,
                            pack_full, s, e, mi, Int32(self.kt - 1), SF_STAGE_BYTES,
                        )  # fmt: skip
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                    u = u + g_step
                    c = c + step_c
                    mi = mi + step_mi
                    if mi >= self.mt:
                        mi = mi - self.mt
                        c = c + 1
                    e_next = Int32(tile_expert[cutlass.min(c, last_tile)])

    @cute.jit
    def _unpack_subblock_packed(
        self,
        pack_slot: Int32,
        mma_slot: Int32,
        rg_base: Int32,
        l8: Int32,
        hi4: Int32,
        sub: cutlass.Constexpr[int],
    ):
        """Zero-ALU batched ``LDS.128 -> STS.64`` unpack of one 128-row sub-block into ``SW128`` ``b4x16_p64``.

        ``tcgen05.mma.kind::mxf8f6f4`` ignores padding bytes ``[8..15]`` of each 16 B ``b4x16_p64``
        chunk, so 64-bit ``st.shared.v2.b32`` halves SMEM write traffic while batched ``ld.shared.v4``
        loads hide SMEM load latency across 2 or 4 staging warps.
        """
        rg_per_pass = self.stg_warps * 4
        passes = 16 // rg_per_pass
        if cutlass.const_expr(self.pack_row_bytes == 96):
            if cutlass.const_expr(sub == 0):
                q0 = hi4
                q1 = Int32(1) - hi4
                q2 = Int32(2) + hi4
                q3 = Int32(3) - hi4
                c0a = ((q0 * Int32(2)) ^ l8) << Int32(4)
                c0b = ((q0 * Int32(2) + Int32(1)) ^ l8) << Int32(4)
                c1a = ((q1 * Int32(2)) ^ l8) << Int32(4)
                c1b = ((q1 * Int32(2) + Int32(1)) ^ l8) << Int32(4)
                c2a = ((q2 * Int32(2)) ^ l8) << Int32(4)
                c2b = ((q2 * Int32(2) + Int32(1)) ^ l8) << Int32(4)
                c3a = ((q3 * Int32(2)) ^ l8) << Int32(4)
                c3b = ((q3 * Int32(2) + Int32(1)) ^ l8) << Int32(4)
                for p_step in cutlass.range_constexpr(passes):
                    rg = rg_base + Int32(p_step * rg_per_pass)
                    r = rg * Int32(8) + l8
                    rp = pack_slot + r * Int32(96)
                    rm = mma_slot + rg * Int32(1024) + l8 * Int32(128)
                    a0, a1, a2, a3 = _lds_v4(rp + q0 * Int32(16))
                    b0, b1, b2, b3 = _lds_v4(rp + q1 * Int32(16))
                    c0, c1, c2, c3 = _lds_v4(rp + q2 * Int32(16))
                    d0, d1, d2, d3 = _lds_v4(rp + q3 * Int32(16))
                    _sts_v2(rm + c0a, a0, a1)
                    _sts_v2(rm + c0b, a2, a3)
                    _sts_v2(rm + c1a, b0, b1)
                    _sts_v2(rm + c1b, b2, b3)
                    _sts_v2(rm + c2a, c0, c1)
                    _sts_v2(rm + c2b, c2, c3)
                    _sts_v2(rm + c3a, d0, d1)
                    _sts_v2(rm + c3b, d2, d3)
            else:
                q4 = Int32(4) + hi4
                q5 = Int32(5) - hi4
                c4a = ((hi4 * Int32(2)) ^ l8) << Int32(4)
                c4b = ((hi4 * Int32(2) + Int32(1)) ^ l8) << Int32(4)
                c5a = (((Int32(1) - hi4) * Int32(2)) ^ l8) << Int32(4)
                c5b = (((Int32(1) - hi4) * Int32(2) + Int32(1)) ^ l8) << Int32(4)
                if cutlass.const_expr(passes == 2):
                    rg0 = rg_base
                    rg1 = rg_base + Int32(rg_per_pass)
                    rp0 = pack_slot + (rg0 * Int32(8) + l8) * Int32(96)
                    rp1 = pack_slot + (rg1 * Int32(8) + l8) * Int32(96)
                    rm0 = mma_slot + rg0 * Int32(1024) + l8 * Int32(128)
                    rm1 = mma_slot + rg1 * Int32(1024) + l8 * Int32(128)
                    a0, a1, a2, a3 = _lds_v4(rp0 + q4 * Int32(16))
                    b0, b1, b2, b3 = _lds_v4(rp0 + q5 * Int32(16))
                    c0, c1, c2, c3 = _lds_v4(rp1 + q4 * Int32(16))
                    d0, d1, d2, d3 = _lds_v4(rp1 + q5 * Int32(16))
                    _sts_v2(rm0 + c4a, a0, a1)
                    _sts_v2(rm0 + c4b, a2, a3)
                    _sts_v2(rm0 + c5a, b0, b1)
                    _sts_v2(rm0 + c5b, b2, b3)
                    _sts_v2(rm1 + c4a, c0, c1)
                    _sts_v2(rm1 + c4b, c2, c3)
                    _sts_v2(rm1 + c5a, d0, d1)
                    _sts_v2(rm1 + c5b, d2, d3)
                else:
                    rg = rg_base
                    rp = pack_slot + (rg * Int32(8) + l8) * Int32(96)
                    rm = mma_slot + rg * Int32(1024) + l8 * Int32(128)
                    a0, a1, a2, a3 = _lds_v4(rp + q4 * Int32(16))
                    b0, b1, b2, b3 = _lds_v4(rp + q5 * Int32(16))
                    _sts_v2(rm + c4a, a0, a1)
                    _sts_v2(rm + c4b, a2, a3)
                    _sts_v2(rm + c5a, b0, b1)
                    _sts_v2(rm + c5b, b2, b3)
        elif cutlass.const_expr(self.pack_swizzle_128b):
            q_base = 4 * sub
            s0 = (Int32(q_base + 0) ^ l8) << Int32(4)
            s1 = (Int32(q_base + 1) ^ l8) << Int32(4)
            s2 = (Int32(q_base + 2) ^ l8) << Int32(4)
            s3 = (Int32(q_base + 3) ^ l8) << Int32(4)
            d0a = (Int32(0) ^ l8) << Int32(4)
            d0b = (Int32(1) ^ l8) << Int32(4)
            d1a = (Int32(2) ^ l8) << Int32(4)
            d1b = (Int32(3) ^ l8) << Int32(4)
            d2a = (Int32(4) ^ l8) << Int32(4)
            d2b = (Int32(5) ^ l8) << Int32(4)
            d3a = (Int32(6) ^ l8) << Int32(4)
            d3b = (Int32(7) ^ l8) << Int32(4)
            for p_step in cutlass.range_constexpr(passes):
                rg = rg_base + Int32(p_step * rg_per_pass)
                off_row = rg * Int32(1024) + l8 * Int32(128)
                rp = pack_slot + off_row
                rm = mma_slot + off_row
                a0, a1, a2, a3 = _lds_v4(rp + s0)
                b0, b1, b2, b3 = _lds_v4(rp + s1)
                c0, c1, c2, c3 = _lds_v4(rp + s2)
                d0, d1, d2, d3 = _lds_v4(rp + s3)
                _sts_v2(rm + d0a, a0, a1)
                _sts_v2(rm + d0b, a2, a3)
                _sts_v2(rm + d1a, b0, b1)
                _sts_v2(rm + d1b, b2, b3)
                _sts_v2(rm + d2a, c0, c1)
                _sts_v2(rm + d2b, c2, c3)
                _sts_v2(rm + d3a, d0, d1)
                _sts_v2(rm + d3b, d2, d3)
        else:
            q_base = 4 * sub
            q0 = (Int32(0) ^ l8) & Int32(3)
            q1 = (Int32(1) ^ l8) & Int32(3)
            q2 = (Int32(2) ^ l8) & Int32(3)
            q3 = (Int32(3) ^ l8) & Int32(3)
            d0a = ((q0 * Int32(2)) ^ l8) << Int32(4)
            d0b = ((q0 * Int32(2) + Int32(1)) ^ l8) << Int32(4)
            d1a = ((q1 * Int32(2)) ^ l8) << Int32(4)
            d1b = ((q1 * Int32(2) + Int32(1)) ^ l8) << Int32(4)
            d2a = ((q2 * Int32(2)) ^ l8) << Int32(4)
            d2b = ((q2 * Int32(2) + Int32(1)) ^ l8) << Int32(4)
            d3a = ((q3 * Int32(2)) ^ l8) << Int32(4)
            d3b = ((q3 * Int32(2) + Int32(1)) ^ l8) << Int32(4)
            for p_step in cutlass.range_constexpr(passes):
                rg = rg_base + Int32(p_step * rg_per_pass)
                off_row = rg * Int32(1024) + l8 * Int32(128)
                rp = pack_slot + off_row
                rm = mma_slot + off_row
                a0, a1, a2, a3 = _lds_v4(rp + (Int32(q_base) + q0) * Int32(16))
                b0, b1, b2, b3 = _lds_v4(rp + (Int32(q_base) + q1) * Int32(16))
                c0, c1, c2, c3 = _lds_v4(rp + (Int32(q_base) + q2) * Int32(16))
                d0, d1, d2, d3 = _lds_v4(rp + (Int32(q_base) + q3) * Int32(16))
                _sts_v2(rm + d0a, a0, a1)
                _sts_v2(rm + d0b, a2, a3)
                _sts_v2(rm + d1a, b0, b1)
                _sts_v2(rm + d1b, b2, b3)
                _sts_v2(rm + d2a, c0, c1)
                _sts_v2(rm + d2b, c2, c3)
                _sts_v2(rm + d3a, d0, d1)
                _sts_v2(rm + d3b, d2, d3)

    @cute.jit
    def _wait_mbar(self, mbar_ptr, phase: Int32, is_multi: cutlass.Constexpr[bool] = False):
        if cutlass.const_expr(self.wait_mode == 1 or (self.wait_mode == 3 and is_multi)):
            _mbarrier_try_wait_cta(mbar_ptr, phase)
        elif cutlass.const_expr(self.wait_mode == 2 or (self.wait_mode == 4 and is_multi)):
            _mbarrier_sleep_wait_cta(mbar_ptr, phase)
        else:
            _mbarrier_test_wait_cta(mbar_ptr, phase)

    @cute.jit
    def _adv_m(self, m: Int32, phase: Int32):
        M_A = self.a_mma_stages
        if cutlass.const_expr(M_A == 1):
            return Int32(0), phase ^ Int32(1)
        elif cutlass.const_expr(M_A == 2):
            m2 = m ^ Int32(1)
            ph2 = cutlass.select_(m2 == Int32(0), phase ^ Int32(1), phase)
            return m2, ph2
        else:
            m2 = m + Int32(1)
            wrap = m2 == Int32(M_A)
            return cutlass.select_(wrap, Int32(0), m2), cutlass.select_(
                wrap, phase ^ Int32(1), phase
            )

    @cute.jit
    def _stage_weights_packed(self, st, nt: Int32, bid: Int32, nctas: Int32, sw: Int32):
        """Lightweight staging warps: unpack linear packed ``sA_pack`` into ``SW128`` ``sA_mma``."""
        S = self.num_stages
        pack_full = st.pack_full.data_ptr()
        mma_full, mma_empty = st.mma_full.data_ptr(), st.mma_empty.data_ptr()
        pack_base = st.sA_pack.data_ptr().toint()
        mma_base = st.sA_mma.data_ptr().toint()
        lane = cute.arch.lane_idx()
        l8 = lane & Int32(7)
        rg_base = sw * Int32(4) + (lane >> Int32(3))
        hi4 = l8 >> Int32(2)
        s = Int32(0)
        pack_full_phase = Int32(0)
        m = Int32(0)
        mma_empty_phase = Int32(1)
        g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
        if cutlass.const_expr(self.tail_sub == 0):
            k_total = Int32(0)
            if cutlass.const_expr(self.contiguous_fc2):
                u_start, u_end = self._cta_chunk(nt, bid, nctas)
                k_total = (u_end - u_start) * Int32(self.kt)
            elif cutlass.const_expr(self.streamk_fc1):
                k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
                end_u = nt * self.mt
                u_dp = sk_units + bid
                dp_cnt = cutlass.select_(
                    u_dp < end_u, (end_u - u_dp + g_step - Int32(1)) // g_step, Int32(0)
                )
                k_total = (k_end - k_begin) + dp_cnt * Int32(self.kt)
            else:
                end = nt * self.mt
                dp_cnt = cutlass.select_(
                    bid < end, (end - bid + g_step - Int32(1)) // g_step, Int32(0)
                )
                k_total = dp_cnt * Int32(self.kt)
            for _ in cutlass.range(0, k_total, 1, unroll=1):
                self._wait_mbar(pack_full + s, pack_full_phase, True)
                pack_slot = pack_base + s * Int32(self.pack_stage_bytes)
                self._wait_mbar(mma_empty + m, mma_empty_phase, True)
                self._unpack_subblock_packed(
                    pack_slot, mma_base + m * Int32(16384), rg_base, l8, hi4, 0
                )
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(mma_full + m)
                m, mma_empty_phase = self._adv_m(m, mma_empty_phase)
                self._wait_mbar(mma_empty + m, mma_empty_phase, True)
                self._unpack_subblock_packed(
                    pack_slot, mma_base + m * Int32(16384), rg_base, l8, hi4, 1
                )
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(mma_full + m)
                m, mma_empty_phase = self._adv_m(m, mma_empty_phase)
                s = s + 1
                if s == S:
                    s = Int32(0)
                    pack_full_phase = pack_full_phase ^ 1
        else:
            u_cnt = Int32(0)
            if cutlass.const_expr(self.contiguous_fc2):
                u_start, u_end = self._cta_chunk(nt, bid, nctas)
                u_cnt = u_end - u_start
            else:
                end = nt * self.mt
                u_cnt = cutlass.select_(
                    bid < end, (end - bid + g_step - Int32(1)) // g_step, Int32(0)
                )
            for _ in cutlass.range(0, u_cnt, 1, unroll=1):
                for _kk in cutlass.range(0, self.kt - 1, 1, unroll=1):
                    self._wait_mbar(pack_full + s, pack_full_phase, True)
                    pack_slot = pack_base + s * Int32(self.pack_stage_bytes)
                    self._wait_mbar(mma_empty + m, mma_empty_phase, True)
                    self._unpack_subblock_packed(
                        pack_slot, mma_base + m * Int32(16384), rg_base, l8, hi4, 0
                    )
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mma_full + m)
                    m, mma_empty_phase = self._adv_m(m, mma_empty_phase)
                    self._wait_mbar(mma_empty + m, mma_empty_phase, True)
                    self._unpack_subblock_packed(
                        pack_slot, mma_base + m * Int32(16384), rg_base, l8, hi4, 1
                    )
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mma_full + m)
                    m, mma_empty_phase = self._adv_m(m, mma_empty_phase)
                    s = s + 1
                    if s == S:
                        s = Int32(0)
                        pack_full_phase = pack_full_phase ^ 1
                self._wait_mbar(pack_full + s, pack_full_phase, True)
                pack_slot = pack_base + s * Int32(self.pack_stage_bytes)
                self._wait_mbar(mma_empty + m, mma_empty_phase, True)
                self._unpack_subblock_packed(
                    pack_slot, mma_base + m * Int32(16384), rg_base, l8, hi4, 0
                )
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(mma_full + m)
                m, mma_empty_phase = self._adv_m(m, mma_empty_phase)
                s = s + 1
                if s == S:
                    s = Int32(0)
                    pack_full_phase = pack_full_phase ^ 1

    @cute.jit
    def _token_sources_shfl(self, c: Int32, base: Int64, sf_base: Int64, row_bytes: cutlass.Constexpr,
                            sf_row_bytes: cutlass.Constexpr, tile_limit, p2t, lane: Int32, r_first: Int32,
                            src, ok):  # fmt: skip
        """Coalesced single-load ``p2t`` broadcast via ``shfl.sync.idx.b32``."""
        n_tile = self.n_tile
        rows_w = min(32, n_tile)
        cpr = self.kblk // 16
        cpl = rows_w * cpr // 32
        row0 = c * n_tile
        lim = Int32(tile_limit[c])
        p_lane = row0 + r_first + lane
        if cutlass.const_expr(self.fc1):
            tok_lane = Int32(p2t[cutlass.min(p_lane, row0 + n_tile - 1)])
            sf_src = sf_base + Int64(tok_lane) * sf_row_bytes
            for i in cutlass.range_constexpr(cpl):
                idx = lane + 32 * i
                r_loc = idx // cpr
                tok = _shfl_idx_i32(tok_lane, Int32(r_loc))
                src[i] = base + Int64(tok) * row_bytes + Int64((idx % cpr) * 16)
                ok[i] = row0 + r_first + r_loc < lim
        else:
            sf_src = sf_base + Int64(p_lane) * sf_row_bytes
            for i in cutlass.range_constexpr(cpl):
                idx = lane + 32 * i
                r_loc = idx // cpr
                p = row0 + r_first + r_loc
                src[i] = base + Int64(p) * row_bytes + Int64((idx % cpr) * 16)
                ok[i] = p < lim
        sf_ok = (lane < rows_w) & (p_lane < lim)
        return sf_src, sf_ok

    @cute.jit
    def _produce_tokens_bstat_packed(self, st, h_addr: Int64, h_sf_addr: Int64, tile_limit, p2t,
                                     nt: Int32, bid: Int32, nctas: Int32, gw: Int32):  # fmt: skip
        """Double-buffered B-stationary FC2 token gather using ``cp.async.ca.shared.global.L2::128B``."""
        n_tile = self.n_tile
        rows_w = min(32, n_tile)
        cpr = self.kblk // 16
        cpl = rows_w * cpr // 32
        b_full, b_empty = st.b_full.data_ptr(), st.b_empty.data_ptr()
        lane = cute.arch.lane_idx()
        sb_base = st.sB.data_ptr().toint()
        sfb_base = st.sSFB.data_ptr().toint()
        src = cute.make_rmem_tensor((cpl,), Int64)
        ok = cute.make_rmem_tensor((cpl,), cutlass.Boolean)
        r_first = gw * 32
        row_bytes = self.h_stride
        sf_row_bytes = self.h_sf_stride
        u_start, u_end = self._cta_chunk(nt, bid, nctas)
        c = Int32(0)
        c_last = Int32(-1)
        sf_src = Int64(0)
        sf_ok = cutlass.Boolean(False)
        if u_start < u_end:
            c = u_start // self.mt
            c_last = (u_end - 1) // self.mt
            sf_src, sf_ok = self._token_sources_shfl(
                c, h_addr, h_sf_addr, row_bytes, sf_row_bytes, tile_limit, p2t,
                lane, r_first, src, ok,
            )  # fmt: skip
        if cutlass.const_expr(self.early_weights):
            _griddepcontrol_wait()
        bs = Int32(0)
        b_empty_phase = Int32(1)
        while c <= c_last:
            self._wait_mbar(b_empty + bs, b_empty_phase, False)
            if cutlass.const_expr(self.compact_sfb):
                for kk in cutlass.range_constexpr(self.kt_128):
                    b_stage = sb_base + Int32(kk) * Int32(self.b_stage_bytes)
                    if cutlass.const_expr(self.tail_k > 0 and kk == self.kt_128 - 1):
                        for i in cutlass.range_constexpr(cpl):
                            idx = lane + 32 * i
                            ch = idx % cpr
                            if ok[i] & (ch < self.tail_chunks):
                                n = r_first + idx // cpr
                                dst = (
                                    b_stage
                                    + (n // 8) * 1024
                                    + (n % 8) * 128
                                    + ((ch ^ (n % 8)) * 16)
                                )
                                _cp_async_16_ca_l2(dst, src[i] + Int64(kk * KBLK))
                    else:
                        for i in cutlass.range_constexpr(cpl):
                            if ok[i]:
                                idx = lane + 32 * i
                                n = r_first + idx // cpr
                                ch = idx % cpr
                                dst = (
                                    b_stage
                                    + (n // 8) * 1024
                                    + (n % 8) * 128
                                    + ((ch ^ (n % 8)) * 16)
                                )
                                _cp_async_16_ca_l2(dst, src[i] + Int64(kk * KBLK))
                if sf_ok:
                    n = r_first + lane
                    dst = sfb_base + (n % 32) * 16 + (n // 32) * 4
                    _cp_async_4_ca_l2(dst, sf_src)
                cute.arch.cp_async_mbarrier_arrive_noinc(b_full)
                b_empty_phase = b_empty_phase ^ Int32(1)
                self._wait_mbar(b_empty, b_empty_phase, False)
                if sf_ok:
                    n = r_first + lane
                    dst = sfb_base + (n % 32) * 16 + (n // 32) * 4
                    _cp_async_4_ca_l2(dst, sf_src + Int64(KBLK // SF_VEC))
                cute.arch.cp_async_mbarrier_arrive_noinc(b_full)
                b_empty_phase = b_empty_phase ^ Int32(1)
            else:
                for kk in cutlass.range_constexpr(self.kt_128):
                    b_slot = bs * Int32(self.kt_128) + Int32(kk)
                    b_stage = sb_base + b_slot * Int32(self.b_stage_bytes)
                    if cutlass.const_expr(self.tail_k > 0 and kk == self.kt_128 - 1):
                        for i in cutlass.range_constexpr(cpl):
                            idx = lane + 32 * i
                            ch = idx % cpr
                            if ok[i] & (ch < self.tail_chunks):
                                n = r_first + idx // cpr
                                dst = (
                                    b_stage
                                    + (n // 8) * 1024
                                    + (n % 8) * 128
                                    + ((ch ^ (n % 8)) * 16)
                                )
                                _cp_async_16_ca_l2(dst, src[i] + Int64(kk * KBLK))
                    else:
                        for i in cutlass.range_constexpr(cpl):
                            if ok[i]:
                                idx = lane + 32 * i
                                n = r_first + idx // cpr
                                ch = idx % cpr
                                dst = (
                                    b_stage
                                    + (n // 8) * 1024
                                    + (n % 8) * 128
                                    + ((ch ^ (n % 8)) * 16)
                                )
                                _cp_async_16_ca_l2(dst, src[i] + Int64(kk * KBLK))
                    if sf_ok:
                        n = r_first + lane
                        dst = (
                            sfb_base
                            + b_slot * Int32(SF_STAGE_BYTES)
                            + (n % 32) * 16
                            + (n // 32) * 4
                        )
                        _cp_async_4_ca_l2(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
                cute.arch.cp_async_mbarrier_arrive_noinc(b_full + bs)
                if cutlass.const_expr(self.b_buf_slots == 2):
                    bs = bs ^ Int32(1)
                    if bs == Int32(0):
                        b_empty_phase = b_empty_phase ^ Int32(1)
                else:
                    b_empty_phase = b_empty_phase ^ Int32(1)
            c = c + 1
            if c <= c_last:
                sf_src, sf_ok = self._token_sources_shfl(
                    c, h_addr, h_sf_addr, row_bytes, sf_row_bytes, tile_limit, p2t,
                    lane, r_first, src, ok,
                )  # fmt: skip

    @cute.jit
    def _gather_subblock_ca(
        self,
        sb_base: Int32,
        sfb_base: Int32,
        slot_128: Int32,
        kk_128: Int32,
        lane: Int32,
        r_first: Int32,
        src,
        ok,
        sf_src: Int64,
        sf_ok: cutlass.Boolean,
        is_tail: cutlass.Constexpr[bool],
    ):
        rows_w = min(32, self.n_tile)
        cpr = self.kblk // 16
        cpl = rows_w * cpr // 32
        b_stage = sb_base + slot_128 * Int32(self.b_stage_bytes)
        if cutlass.const_expr(is_tail):
            for i in cutlass.range_constexpr(cpl):
                idx = lane + 32 * i
                ch = idx % cpr
                if ok[i] & (ch < self.tail_chunks):
                    n = r_first + idx // cpr
                    dst = b_stage + (n // 8) * 1024 + (n % 8) * 128 + ((ch ^ (n % 8)) * 16)
                    _cp_async_16_ca_l2(dst, src[i] + Int64(kk_128) * Int64(KBLK))
        else:
            for i in cutlass.range_constexpr(cpl):
                if ok[i]:
                    idx = lane + 32 * i
                    n = r_first + idx // cpr
                    ch = idx % cpr
                    dst = b_stage + (n // 8) * 1024 + (n % 8) * 128 + ((ch ^ (n % 8)) * 16)
                    _cp_async_16_ca_l2(dst, src[i] + Int64(kk_128) * Int64(KBLK))
        if sf_ok:
            n = r_first + lane
            dst = sfb_base + slot_128 * Int32(SF_STAGE_BYTES) + (n % 32) * 16 + (n // 32) * 4
            _cp_async_4_ca_l2(dst, sf_src + Int64(kk_128) * Int64(KBLK // SF_VEC))

    @cute.jit
    def _produce_tokens_packed(self, st, x_addr: Int64, x_sf_addr: Int64, h_addr: Int64, h_sf_addr: Int64,
                               tile_limit, p2t, nt: Int32, bid: Int32, nctas: Int32, gw: Int32):  # fmt: skip
        """Ring token gather for packed ``KBLK=256`` stages (2x128 sub-blocks/stage) with ``cp.async.ca.L2::128B``."""
        S = self.num_stages
        n_tile = self.n_tile
        rows_w = min(32, n_tile)
        cpr = self.kblk // 16
        cpl = rows_w * cpr // 32
        b_full, empty = st.b_full.data_ptr(), st.empty.data_ptr()
        lane = cute.arch.lane_idx()
        sb_base = st.sB.data_ptr().toint()
        sfb_base = st.sSFB.data_ptr().toint()
        src = cute.make_rmem_tensor((cpl,), Int64)
        ok = cute.make_rmem_tensor((cpl,), cutlass.Boolean)
        r_first = gw * 32
        base_addr = x_addr if self.fc1 else h_addr
        sf_base = x_sf_addr if self.fc1 else h_sf_addr
        row_bytes = self.hidden if self.fc1 else self.h_stride
        sf_row_bytes = self.hidden // SF_VEC if self.fc1 else self.h_sf_stride
        g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
        s = Int32(0)
        empty_phase = Int32(1)
        if cutlass.const_expr(self.contiguous_fc2):
            u, u_end = self._cta_chunk(nt, bid, nctas)
            c = Int32(0)
            mi = Int32(0)
            sf_src = Int64(0)
            sf_ok = cutlass.Boolean(False)
            if u < u_end:
                c, mi = self._unit(u)
                sf_src, sf_ok = self._token_sources_shfl(
                    c, base_addr, sf_base, row_bytes, sf_row_bytes, tile_limit, p2t,
                    lane, r_first, src, ok,
                )  # fmt: skip
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            while u < u_end:
                if cutlass.const_expr(self.tail_sub == 0):
                    for kk in cutlass.range(0, self.kt, 1, unroll=1):
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        self._gather_subblock_ca(
                            sb_base,
                            sfb_base,
                            Int32(2) * s,
                            Int32(2) * kk,
                            lane,
                            r_first,
                            src,
                            ok,
                            sf_src,
                            sf_ok,
                            False,
                        )
                        self._gather_subblock_ca(
                            sb_base,
                            sfb_base,
                            Int32(2) * s + Int32(1),
                            Int32(2) * kk + Int32(1),
                            lane,
                            r_first,
                            src,
                            ok,
                            sf_src,
                            sf_ok,
                            self.tail_k > 0,
                        )
                        cute.arch.cp_async_mbarrier_arrive_noinc(b_full + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                else:
                    for kk in cutlass.range(0, self.kt - 1, 1, unroll=1):
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        self._gather_subblock_ca(
                            sb_base,
                            sfb_base,
                            Int32(2) * s,
                            Int32(2) * kk,
                            lane,
                            r_first,
                            src,
                            ok,
                            sf_src,
                            sf_ok,
                            False,
                        )
                        self._gather_subblock_ca(
                            sb_base,
                            sfb_base,
                            Int32(2) * s + Int32(1),
                            Int32(2) * kk + Int32(1),
                            lane,
                            r_first,
                            src,
                            ok,
                            sf_src,
                            sf_ok,
                            False,
                        )
                        cute.arch.cp_async_mbarrier_arrive_noinc(b_full + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                    _mbarrier_test_wait_cta(empty + s, empty_phase)
                    self._gather_subblock_ca(
                        sb_base,
                        sfb_base,
                        Int32(2) * s,
                        Int32(2 * (self.kt - 1)),
                        lane,
                        r_first,
                        src,
                        ok,
                        sf_src,
                        sf_ok,
                        False,
                    )
                    cute.arch.cp_async_mbarrier_arrive_noinc(b_full + s)
                    s = s + 1
                    if s == S:
                        s = Int32(0)
                        empty_phase = empty_phase ^ 1
                u = u + 1
                mi = mi + 1
                if mi == self.mt:
                    mi = Int32(0)
                    c = c + 1
                    if u < u_end:
                        sf_src, sf_ok = self._token_sources_shfl(
                            c, base_addr, sf_base, row_bytes, sf_row_bytes, tile_limit, p2t,
                            lane, r_first, src, ok,
                        )  # fmt: skip
        elif cutlass.const_expr(self.streamk_fc1):
            k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
            k_rem = k_end - k_begin
            end_u = nt * self.mt
            u_sk = k_begin // self.kt
            k0_sk = k_begin - u_sk * self.kt
            u_dp = sk_units + bid
            last_c = Int32(-1)
            sf_src = Int64(0)
            sf_ok = cutlass.Boolean(False)
            while (k_rem > 0) | (u_dp < end_u):
                u = Int32(0)
                k0 = Int32(0)
                k1 = Int32(self.kt)
                if k_rem > 0:
                    u = u_sk
                    k0 = k0_sk
                    k_cnt = cutlass.min(k_rem, self.kt - k0)
                    k1 = k0 + k_cnt
                    k_rem = k_rem - k_cnt
                    k0_sk = Int32(0)
                    u_sk = u_sk + 1
                else:
                    u = u_dp
                    u_dp = u_dp + g_step
                c = u // self.mt
                if c != last_c:
                    sf_src, sf_ok = self._token_sources_shfl(
                        c, base_addr, sf_base, row_bytes, sf_row_bytes, tile_limit, p2t,
                        lane, r_first, src, ok,
                    )  # fmt: skip
                    last_c = c
                for kk in cutlass.range(k0, k1, 1, unroll=1):
                    _mbarrier_test_wait_cta(empty + s, empty_phase)
                    self._gather_subblock_ca(
                        sb_base,
                        sfb_base,
                        Int32(2) * s,
                        Int32(2) * kk,
                        lane,
                        r_first,
                        src,
                        ok,
                        sf_src,
                        sf_ok,
                        False,
                    )
                    self._gather_subblock_ca(
                        sb_base,
                        sfb_base,
                        Int32(2) * s + Int32(1),
                        Int32(2) * kk + Int32(1),
                        lane,
                        r_first,
                        src,
                        ok,
                        sf_src,
                        sf_ok,
                        False,
                    )
                    cute.arch.cp_async_mbarrier_arrive_noinc(b_full + s)
                    s = s + 1
                    if s == S:
                        s = Int32(0)
                        empty_phase = empty_phase ^ 1
        else:
            u = bid
            end = nt * self.mt
            step_c = g_step // self.mt
            step_mi = g_step - step_c * self.mt
            c = Int32(0)
            mi = Int32(0)
            sf_src = Int64(0)
            sf_ok = cutlass.Boolean(False)
            if u < end:
                c, mi = self._unit(u)
                sf_src, sf_ok = self._token_sources_shfl(
                    c, base_addr, sf_base, row_bytes, sf_row_bytes, tile_limit, p2t,
                    lane, r_first, src, ok,
                )  # fmt: skip
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            while u < end:
                if cutlass.const_expr(self.tail_sub == 0):
                    for kk in cutlass.range(0, self.kt, 1, unroll=1):
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        self._gather_subblock_ca(
                            sb_base,
                            sfb_base,
                            Int32(2) * s,
                            Int32(2) * kk,
                            lane,
                            r_first,
                            src,
                            ok,
                            sf_src,
                            sf_ok,
                            False,
                        )
                        self._gather_subblock_ca(
                            sb_base,
                            sfb_base,
                            Int32(2) * s + Int32(1),
                            Int32(2) * kk + Int32(1),
                            lane,
                            r_first,
                            src,
                            ok,
                            sf_src,
                            sf_ok,
                            self.tail_k > 0,
                        )
                        cute.arch.cp_async_mbarrier_arrive_noinc(b_full + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                else:
                    for kk in cutlass.range(0, self.kt - 1, 1, unroll=1):
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        self._gather_subblock_ca(
                            sb_base,
                            sfb_base,
                            Int32(2) * s,
                            Int32(2) * kk,
                            lane,
                            r_first,
                            src,
                            ok,
                            sf_src,
                            sf_ok,
                            False,
                        )
                        self._gather_subblock_ca(
                            sb_base,
                            sfb_base,
                            Int32(2) * s + Int32(1),
                            Int32(2) * kk + Int32(1),
                            lane,
                            r_first,
                            src,
                            ok,
                            sf_src,
                            sf_ok,
                            False,
                        )
                        cute.arch.cp_async_mbarrier_arrive_noinc(b_full + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                    _mbarrier_test_wait_cta(empty + s, empty_phase)
                    self._gather_subblock_ca(
                        sb_base,
                        sfb_base,
                        Int32(2) * s,
                        Int32(2 * (self.kt - 1)),
                        lane,
                        r_first,
                        src,
                        ok,
                        sf_src,
                        sf_ok,
                        False,
                    )
                    cute.arch.cp_async_mbarrier_arrive_noinc(b_full + s)
                    s = s + 1
                    if s == S:
                        s = Int32(0)
                        empty_phase = empty_phase ^ 1
                u = u + g_step
                c = c + step_c
                mi = mi + step_mi
                if mi >= self.mt:
                    mi = mi - self.mt
                    c = c + 1
                if u < end:
                    sf_src, sf_ok = self._token_sources_shfl(
                        c, base_addr, sf_base, row_bytes, sf_row_bytes, tile_limit, p2t,
                        lane, r_first, src, ok,
                    )  # fmt: skip

    @cute.jit
    def _mma_packed(self, st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt: Int32,
                    bid: Int32, nctas: Int32):  # fmt: skip
        S = self.num_stages
        empty = st.empty.data_ptr()
        mma_full, mma_empty = st.mma_full.data_ptr(), st.mma_empty.data_ptr()
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_base = cute.make_tensor(
            acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        )
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        sfb_one = cute.slice_(sfb_layout, (None, None, None, 0))
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(acc_ptr + self.acc_cols, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfa(tiled_mma, self.sf_mma_tiler, SF_VEC, sfa_one),
        )
        s2t_sfa, tCsSFA, tCtSFA_s2t = _s2t_copy_and_partition(
            st.sSFA.get_tensor(sfa_layout), tCtSFA
        )
        tCrA = tiled_mma.make_fragment_A(
            st.sA_mma.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        )
        tCrB = tiled_mma.make_fragment_B(st.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner))
        nkp = cute.size(tCrA, mode=[2])
        g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas

        if cutlass.const_expr(self.b_stationary):
            b_full, b_empty = st.b_full.data_ptr(), st.b_empty.data_ptr()
            sfb_tmem_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.sf_mma_tiler, SF_VEC, sfb_one
            )
            sSFB = st.sSFB.get_tensor(sfb_layout)
            tCtSFB_list = []
            s2t_sfb_list = []
            for kk in cutlass.range_constexpr(self.kt_128):
                t_sfb_init = cute.make_tensor(
                    cute.recast_ptr(
                        acc_ptr + self.acc_cols + 16 + kk * 16, dtype=cutlass.Float8E8M0FNU
                    ),
                    sfb_tmem_layout,
                )
                tCtSFB_list.append(t_sfb_init)
                s2t_sfb_list.append(_s2t_copy_and_partition(sSFB, t_sfb_init))
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            u, u_end = self._cta_chunk(nt, bid, nctas)
            s = Int32(0)
            m = Int32(0)
            mma_full_phase = Int32(0)
            bs = Int32(0)
            b_full_phase = Int32(0)
            a = Int32(0)
            acc_empty_phase = Int32(1)
            if u < u_end:
                c, mi = self._unit(u)
                last_c = Int32(-1)
                while u < u_end:
                    if c != last_c:
                        if cutlass.const_expr(self.compact_sfb):
                            self._wait_mbar(b_full, b_full_phase, False)
                            b_full_phase = b_full_phase ^ Int32(1)
                            with cute.arch.elect_one():
                                cute.arch.fence_proxy("async.shared", space="cta")
                            cute.copy(
                                s2t_sfb_list[0][0],
                                s2t_sfb_list[0][1][(None, None, None, None, Int32(0))],
                                s2t_sfb_list[0][2],
                            )
                            with cute.arch.elect_one():
                                tcgen05.commit(b_empty)
                            self._wait_mbar(b_full, b_full_phase, False)
                            b_full_phase = b_full_phase ^ Int32(1)
                            with cute.arch.elect_one():
                                cute.arch.fence_proxy("async.shared", space="cta")
                            cute.copy(
                                s2t_sfb_list[1][0],
                                s2t_sfb_list[1][1][(None, None, None, None, Int32(0))],
                                s2t_sfb_list[1][2],
                            )
                        else:
                            self._wait_mbar(b_full + bs, b_full_phase, False)
                            with cute.arch.elect_one():
                                cute.arch.fence_proxy("async.shared", space="cta")
                            for kk_128 in cutlass.range_constexpr(self.kt_128):
                                cute.copy(
                                    s2t_sfb_list[kk_128][0],
                                    s2t_sfb_list[kk_128][1][
                                        (
                                            None,
                                            None,
                                            None,
                                            None,
                                            bs * Int32(self.kt_128) + Int32(kk_128),
                                        )
                                    ],
                                    s2t_sfb_list[kk_128][2],
                                )
                        last_c = c
                    self._wait_mbar(acc_empty + a, acc_empty_phase, False)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    tAcc = tAcc_base[(None, None, None, a)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kk in cutlass.range_constexpr(self.kt):
                        if cutlass.const_expr(kk > 0):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        # Sub-block 0 (kk_128 = 2 * kk)
                        self._wait_mbar(mma_full + m, mma_full_phase, False)
                        with cute.arch.elect_one():
                            cute.arch.fence_proxy("async.shared", space="cta")
                        cute.copy(
                            s2t_sfa, tCsSFA[(None, None, None, None, Int32(2) * s)], tCtSFA_s2t
                        )
                        b_idx0 = bs * Int32(self.kt_128) + Int32(2 * kk)
                        for kp in cutlass.range_constexpr(nkp):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(
                                tcgen05.Field.SFB, tCtSFB_list[2 * kk][(None, None, kp)].iterator
                            )
                            cute.gemm(
                                tiled_mma,
                                tAcc[(None, 0, 0)],
                                tCrA[(None, 0, kp, m)],
                                tCrB[(None, 0, kp, b_idx0)],
                                tAcc[(None, 0, 0)],
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(mma_empty + m)
                        m, mma_full_phase = self._adv_m(m, mma_full_phase)
                        # Sub-block 1 (kk_128 = 2 * kk + 1) unless tail_sub == 1 on final kk
                        if cutlass.const_expr(not (self.tail_sub == 1 and kk == self.kt - 1)):
                            self._wait_mbar(mma_full + m, mma_full_phase, False)
                            with cute.arch.elect_one():
                                cute.arch.fence_proxy("async.shared", space="cta")
                            cute.copy(
                                s2t_sfa,
                                tCsSFA[(None, None, None, None, Int32(2) * s + Int32(1))],
                                tCtSFA_s2t,
                            )
                            b_idx1 = bs * Int32(self.kt_128) + Int32(2 * kk + 1)
                            for kp in cutlass.range_constexpr(
                                self.tail_kp if (self.tail_k > 0 and kk == self.kt - 1) else nkp
                            ):
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                                tiled_mma.set(
                                    tcgen05.Field.SFB,
                                    tCtSFB_list[2 * kk + 1][(None, None, kp)].iterator,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    tAcc[(None, 0, 0)],
                                    tCrA[(None, 0, kp, m)],
                                    tCrB[(None, 0, kp, b_idx1)],
                                    tAcc[(None, 0, 0)],
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(mma_empty + m)
                            m, mma_full_phase = self._adv_m(m, mma_full_phase)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                    u = u + 1
                    mi = mi + 1
                    if mi == self.mt:
                        mi = Int32(0)
                        c = c + 1
                        if u < u_end:
                            with cute.arch.elect_one():
                                tcgen05.commit(b_empty + bs)
                            if cutlass.const_expr(self.b_buf_slots == 2):
                                bs = bs ^ Int32(1)
                                if bs == Int32(0):
                                    b_full_phase = b_full_phase ^ Int32(1)
                            elif cutlass.const_expr(not self.compact_sfb):
                                b_full_phase = b_full_phase ^ Int32(1)
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + a)
                    a = a ^ 1
                    if a == 0:
                        acc_empty_phase = acc_empty_phase ^ 1
        else:
            b_full = st.b_full.data_ptr()
            tCtSFB = cute.make_tensor(
                cute.recast_ptr(acc_ptr + self.acc_cols + 16, dtype=cutlass.Float8E8M0FNU),
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma, self.sf_mma_tiler, SF_VEC, sfb_one
                ),
            )
            s2t_sfb, tCsSFB, tCtSFB_s2t = _s2t_copy_and_partition(
                st.sSFB.get_tensor(sfb_layout), tCtSFB
            )
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            s = Int32(0)
            b_full_phase = Int32(0)
            m = Int32(0)
            mma_full_phase = Int32(0)
            a = Int32(0)
            acc_empty_phase = Int32(1)
            if cutlass.const_expr(self.streamk_fc1):
                k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
                k_rem = k_end - k_begin
                end_u = nt * self.mt
                u_sk = k_begin // self.kt
                k0_sk = k_begin - u_sk * self.kt
                u_dp = sk_units + bid
                while (k_rem > 0) | (u_dp < end_u):
                    k_cnt = Int32(self.kt)
                    if k_rem > 0:
                        k_cnt = cutlass.min(k_rem, self.kt - k0_sk)
                        k_rem = k_rem - k_cnt
                        k0_sk = Int32(0)
                    else:
                        u_dp = u_dp + g_step
                    self._wait_mbar(acc_empty + a, acc_empty_phase, False)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    tAcc = tAcc_base[(None, None, None, a)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _kk in cutlass.range(0, k_cnt, 1, unroll=1):
                        self._wait_mbar(b_full + s, b_full_phase, False)
                        # Sub-block 0
                        self._wait_mbar(mma_full + m, mma_full_phase, False)
                        with cute.arch.elect_one():
                            cute.arch.fence_proxy("async.shared", space="cta")
                        cute.copy(
                            s2t_sfa, tCsSFA[(None, None, None, None, Int32(2) * s)], tCtSFA_s2t
                        )
                        cute.copy(
                            s2t_sfb, tCsSFB[(None, None, None, None, Int32(2) * s)], tCtSFB_s2t
                        )
                        for kp in cutlass.range_constexpr(nkp):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                            cute.gemm(
                                tiled_mma,
                                tAcc[(None, 0, 0)],
                                tCrA[(None, 0, kp, m)],
                                tCrB[(None, 0, kp, Int32(2) * s)],
                                tAcc[(None, 0, 0)],
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(mma_empty + m)
                        m, mma_full_phase = self._adv_m(m, mma_full_phase)
                        # Sub-block 1
                        self._wait_mbar(mma_full + m, mma_full_phase, False)
                        with cute.arch.elect_one():
                            cute.arch.fence_proxy("async.shared", space="cta")
                        cute.copy(
                            s2t_sfa,
                            tCsSFA[(None, None, None, None, Int32(2) * s + Int32(1))],
                            tCtSFA_s2t,
                        )
                        cute.copy(
                            s2t_sfb,
                            tCsSFB[(None, None, None, None, Int32(2) * s + Int32(1))],
                            tCtSFB_s2t,
                        )
                        for kp in cutlass.range_constexpr(nkp):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                            cute.gemm(
                                tiled_mma,
                                tAcc[(None, 0, 0)],
                                tCrA[(None, 0, kp, m)],
                                tCrB[(None, 0, kp, Int32(2) * s + Int32(1))],
                                tAcc[(None, 0, 0)],
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(mma_empty + m)
                        m, mma_full_phase = self._adv_m(m, mma_full_phase)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            b_full_phase = b_full_phase ^ 1
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + a)
                    a = a ^ 1
                    if a == 0:
                        acc_empty_phase = acc_empty_phase ^ 1
            else:
                if cutlass.const_expr(self.contiguous_fc2):
                    u, u_end = self._cta_chunk(nt, bid, nctas)
                    u_step = Int32(1)
                else:
                    u = bid
                    u_end = nt * self.mt
                    u_step = g_step
                while u < u_end:
                    self._wait_mbar(acc_empty + a, acc_empty_phase, False)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    tAcc = tAcc_base[(None, None, None, a)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    if cutlass.const_expr(self.tail_sub == 0):
                        for _kk in cutlass.range(0, self.kt, 1, unroll=1):
                            self._wait_mbar(b_full + s, b_full_phase, False)
                            self._wait_mbar(mma_full + m, mma_full_phase, False)
                            with cute.arch.elect_one():
                                cute.arch.fence_proxy("async.shared", space="cta")
                            cute.copy(
                                s2t_sfa, tCsSFA[(None, None, None, None, Int32(2) * s)], tCtSFA_s2t
                            )
                            cute.copy(
                                s2t_sfb, tCsSFB[(None, None, None, None, Int32(2) * s)], tCtSFB_s2t
                            )
                            for kp in cutlass.range_constexpr(nkp):
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                                cute.gemm(
                                    tiled_mma,
                                    tAcc[(None, 0, 0)],
                                    tCrA[(None, 0, kp, m)],
                                    tCrB[(None, 0, kp, Int32(2) * s)],
                                    tAcc[(None, 0, 0)],
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(mma_empty + m)
                            m, mma_full_phase = self._adv_m(m, mma_full_phase)
                            self._wait_mbar(mma_full + m, mma_full_phase, False)
                            with cute.arch.elect_one():
                                cute.arch.fence_proxy("async.shared", space="cta")
                            cute.copy(
                                s2t_sfa,
                                tCsSFA[(None, None, None, None, Int32(2) * s + Int32(1))],
                                tCtSFA_s2t,
                            )
                            cute.copy(
                                s2t_sfb,
                                tCsSFB[(None, None, None, None, Int32(2) * s + Int32(1))],
                                tCtSFB_s2t,
                            )
                            for kp in cutlass.range_constexpr(
                                self.tail_kp if self.tail_k > 0 else nkp
                            ):
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                                cute.gemm(
                                    tiled_mma,
                                    tAcc[(None, 0, 0)],
                                    tCrA[(None, 0, kp, m)],
                                    tCrB[(None, 0, kp, Int32(2) * s + Int32(1))],
                                    tAcc[(None, 0, 0)],
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(mma_empty + m)
                            m, mma_full_phase = self._adv_m(m, mma_full_phase)
                            with cute.arch.elect_one():
                                tcgen05.commit(empty + s)
                            s = s + 1
                            if s == S:
                                s = Int32(0)
                                b_full_phase = b_full_phase ^ 1
                    else:
                        for _kk in cutlass.range(0, self.kt - 1, 1, unroll=1):
                            self._wait_mbar(b_full + s, b_full_phase, False)
                            self._wait_mbar(mma_full + m, mma_full_phase, False)
                            with cute.arch.elect_one():
                                cute.arch.fence_proxy("async.shared", space="cta")
                            cute.copy(
                                s2t_sfa, tCsSFA[(None, None, None, None, Int32(2) * s)], tCtSFA_s2t
                            )
                            cute.copy(
                                s2t_sfb, tCsSFB[(None, None, None, None, Int32(2) * s)], tCtSFB_s2t
                            )
                            for kp in cutlass.range_constexpr(nkp):
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                                cute.gemm(
                                    tiled_mma,
                                    tAcc[(None, 0, 0)],
                                    tCrA[(None, 0, kp, m)],
                                    tCrB[(None, 0, kp, Int32(2) * s)],
                                    tAcc[(None, 0, 0)],
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(mma_empty + m)
                            m, mma_full_phase = self._adv_m(m, mma_full_phase)
                            self._wait_mbar(mma_full + m, mma_full_phase, False)
                            with cute.arch.elect_one():
                                cute.arch.fence_proxy("async.shared", space="cta")
                            cute.copy(
                                s2t_sfa,
                                tCsSFA[(None, None, None, None, Int32(2) * s + Int32(1))],
                                tCtSFA_s2t,
                            )
                            cute.copy(
                                s2t_sfb,
                                tCsSFB[(None, None, None, None, Int32(2) * s + Int32(1))],
                                tCtSFB_s2t,
                            )
                            for kp in cutlass.range_constexpr(nkp):
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                                cute.gemm(
                                    tiled_mma,
                                    tAcc[(None, 0, 0)],
                                    tCrA[(None, 0, kp, m)],
                                    tCrB[(None, 0, kp, Int32(2) * s + Int32(1))],
                                    tAcc[(None, 0, 0)],
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(mma_empty + m)
                            m, mma_full_phase = self._adv_m(m, mma_full_phase)
                            with cute.arch.elect_one():
                                tcgen05.commit(empty + s)
                            s = s + 1
                            if s == S:
                                s = Int32(0)
                                b_full_phase = b_full_phase ^ 1
                        if cutlass.const_expr(self.kt > 1):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        self._wait_mbar(b_full + s, b_full_phase, False)
                        self._wait_mbar(mma_full + m, mma_full_phase, False)
                        with cute.arch.elect_one():
                            cute.arch.fence_proxy("async.shared", space="cta")
                        cute.copy(
                            s2t_sfa, tCsSFA[(None, None, None, None, Int32(2) * s)], tCtSFA_s2t
                        )
                        cute.copy(
                            s2t_sfb, tCsSFB[(None, None, None, None, Int32(2) * s)], tCtSFB_s2t
                        )
                        for kp in cutlass.range_constexpr(nkp):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                            cute.gemm(
                                tiled_mma,
                                tAcc[(None, 0, 0)],
                                tCrA[(None, 0, kp, m)],
                                tCrB[(None, 0, kp, Int32(2) * s)],
                                tAcc[(None, 0, 0)],
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(mma_empty + m)
                        m, mma_full_phase = self._adv_m(m, mma_full_phase)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            b_full_phase = b_full_phase ^ 1
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + a)
                    a = a ^ 1
                    if a == 0:
                        acc_empty_phase = acc_empty_phase ^ 1
                    u = u + u_step
        _mbarrier_test_wait_cta(st.tmem_free, Int32(0))
        cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_sfa: cute.CopyAtom,
        mSFA: cute.Tensor,
        x_addr: Int64,
        x_sf_addr: Int64,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        ws_flag_addr: Int64,
        ws_parts_addr: Int64,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        p2t: cute.Tensor,
        num_tiles: cute.Tensor,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        cl: cute.Layout,
    ):
        S = self.num_stages
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid_, _, _ = cute.arch.block_idx()
        nctas_, _, _ = cute.arch.grid_dim()
        bid = Int32(bid_)
        nctas = Int32(nctas_)

        st = utils.SmemAllocator().allocate(self.shared_storage)
        if warp == _TMA_WARP:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_sfa)
            with cute.arch.elect_one():
                if cutlass.const_expr(self.b_stationary):
                    for i in cutlass.range_constexpr(S):
                        cute.arch.mbarrier_init(st.full.data_ptr() + i, 1)
                        cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                    for i in cutlass.range_constexpr(self.b_buf_slots):
                        cute.arch.mbarrier_init(st.b_full.data_ptr() + i, 32 * self.gather_warps)
                        cute.arch.mbarrier_init(st.b_empty.data_ptr() + i, 1)
                else:
                    for i in cutlass.range_constexpr(S):
                        # the weight TMA's expect-tx arrival + one cp.async arrival per token-gather lane
                        cute.arch.mbarrier_init(st.full.data_ptr() + i, 1 + 32 * self.gather_warps)
                        cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(st.acc_full.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(st.acc_empty.data_ptr() + i, _EPI_WARPS)
                cute.arch.mbarrier_init(st.tmem_ready, 1)
                cute.arch.mbarrier_init(st.tmem_free, _EPI_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if warp == _MMA_WARP:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holding_buf)
            cute.arch.relinquish_tmem_alloc_permit()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(st.tmem_ready)
        if cutlass.const_expr(not self.early_weights):
            _griddepcontrol_wait()
            if cutlass.const_expr(self.early_release and self.tma_release_rem < 0):
                _griddepcontrol_launch_dependents()
        nt = Int32(num_tiles[0])
        if warp == _TMA_WARP:
            self._produce_weights(
                st,
                tiled_mma,
                tma_a,
                mA,
                tma_sfa,
                mSFA,
                a_layout,
                sfa_layout,
                cl,
                tile_expert,
                nt,
                bid,
                nctas,
                prefetch_ptr,
                prefetch_bytes,
            )
        elif warp >= _GATHER_WARP:
            # an early-weights FC2 waits for the FC1 grid inside, after setting up its first tile's rows
            if cutlass.const_expr(self.b_stationary):
                self._produce_tokens_bstat(st, h_addr, h_sf_addr, tile_limit, p2t, nt, bid, nctas,
                                           warp - _GATHER_WARP)  # fmt: skip
            else:
                self._produce_tokens(st, x_addr, x_sf_addr, h_addr, h_sf_addr, tile_limit, p2t, nt, bid, nctas,
                                     warp - _GATHER_WARP)  # fmt: skip
        elif warp == _MMA_WARP:
            self._mma(st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt, bid, nctas)
        elif warp < _EPI_WARPS:
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            self._epilogue(
                st,
                tiled_mma,
                tile_limit,
                h_addr,
                h_sf_addr,
                y_addr,
                ws_flag_addr,
                ws_parts_addr,
                nt,
                bid,
                nctas,
                tidx,
            )
        if cutlass.const_expr(not self.early_release):
            _griddepcontrol_launch_dependents()

    @cute.jit
    def _unit(self, u: Int32):
        """``(tile, m-index)`` of unit ``u`` (units in tile-major order)."""
        c = u // self.mt
        return c, u - c * self.mt

    @cute.jit
    def _cta_chunk(self, nt: Int32, bid: Int32, nctas: Int32):
        """Contiguous ``[u_start, u_end)`` unit range assigned to CTA ``bid`` of ``nctas``."""
        total = nt * self.mt
        if cutlass.const_expr(self.const_grid > 0):
            G = self.const_grid
            base = total // G
            rem = total - base * G
        else:
            base = total // nctas
            rem = total - base * nctas
        u_start = bid * base + cutlass.min(bid, rem)
        u_end = (bid + 1) * base + cutlass.min(bid + 1, rem)
        return u_start, u_end

    @cute.jit
    def _cta_k_slice(self, nt: Int32, bid: Int32, nctas: Int32):
        """Hybrid Stream-K-first / round-robin data-parallel-last partition for CTA ``bid``.

        Uses compile-time ``const_grid`` when set so grid divisions fold to multiplies. Every split
        unit spans at most two consecutive CTAs (``bid`` owner, ``bid + 1`` tail contributor).
        """
        total_u = nt * self.mt
        if cutlass.const_expr(self.const_grid > 0):
            G = self.const_grid
            full_waves = total_u // G
            rem_u = total_u - full_waves * G
            sk_units = Int32(0)
            if rem_u > 0:
                if full_waves >= 2:
                    sk_units = G + rem_u
                elif full_waves == 1:
                    if rem_u < _FC1_STREAMK_TAIL_REM_MAX:
                        sk_units = total_u
            k_sk = sk_units * self.kt
            base = k_sk // G
            rem = k_sk - base * G
        else:
            full_waves = total_u // nctas
            rem_u = total_u - full_waves * nctas
            sk_units = Int32(0)
            if rem_u > 0:
                if full_waves >= 2:
                    sk_units = nctas + rem_u
                elif full_waves == 1:
                    if rem_u < _FC1_STREAMK_TAIL_REM_MAX:
                        sk_units = total_u
            k_sk = sk_units * self.kt
            base = k_sk // nctas
            rem = k_sk - base * nctas
        k_begin = bid * base + cutlass.min(bid, rem)
        k_end = (bid + 1) * base + cutlass.min(bid + 1, rem)
        return k_begin, k_end, sk_units

    # ------------------------------------------------------------------ weight producer
    @cute.jit
    def _a_partition(self, st, tiled_mma, tma_a, mA, tma_sfa, mSFA, a_layout, sfa_layout, cl):
        sA = st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sSFA = st.sSFA.get_tensor(sfa_layout)
        thr_mma = tiled_mma.get_slice(0)
        tiler = cute.slice_(self.mma_tiler, (None, 0, None))
        sf_tiler = cute.slice_(self.sf_mma_tiler, (None, 0, None))
        tCgA = thr_mma.partition_A(cute.local_tile(mA, tiler, (None, None, None)))
        tCgSFA = thr_mma.partition_A(cute.local_tile(mSFA, sf_tiler, (None, None, None)))
        a_cta = cute.make_layout(cute.slice_(cl, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_a, 0, a_cta, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_sfa, 0, a_cta, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3)
        )
        return tAsA, tAgA, cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)

    @cute.jit
    def _produce_weights(
        self,
        st,
        tiled_mma,
        tma_a,
        mA,
        tma_sfa,
        mSFA,
        a_layout,
        sfa_layout,
        cl,
        tile_expert,
        nt: Int32,
        bid: Int32,
        nctas: Int32,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
    ):
        S = self.num_stages
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        tAsA, tAgA, tAsSFA, tAgSFA = self._a_partition(
            st, tiled_mma, tma_a, mA, tma_sfa, mSFA, a_layout, sfa_layout, cl
        )
        s = Int32(0)
        empty_phase = Int32(1)
        if cutlass.const_expr(self.contiguous_fc2):
            u, u_end = self._cta_chunk(nt, bid, nctas)
            if u < u_end:
                c, mi = self._unit(u)
                e = Int32(tile_expert[c])
                while u < u_end:
                    for kk in cutlass.range(0, self.kt, 1, unroll=1):
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.tx_bytes)
                        cute.copy(
                            tma_a,
                            tAgA[(None, mi, kk, e)],
                            tAsA[(None, s)],
                            tma_bar_ptr=full + s,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, mi, kk, e)],
                            tAsSFA[(None, s)],
                            tma_bar_ptr=full + s,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                    u = u + 1
                    mi = mi + 1
                    if mi == self.mt:
                        mi = Int32(0)
                        c = c + 1
                        if u < u_end:
                            e = Int32(tile_expert[c])
            if (prefetch_ptr != Int64(0)) & (prefetch_bytes > Int32(0)):
                _griddepcontrol_launch_dependents()
                self._prefetch_l2_fc2(prefetch_ptr, prefetch_bytes, bid, nctas)
        elif cutlass.const_expr(self.streamk_fc1):
            k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
            k_rem = k_end - k_begin
            end_u = nt * self.mt
            u_sk = k_begin // self.kt
            k0_sk = k_begin - u_sk * self.kt
            u_dp = sk_units + bid
            g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
            k_left = Int32(0)
            released = Int32(0)
            if cutlass.const_expr(self.tma_release_rem >= 0):
                dp_cnt = cutlass.select_(
                    u_dp < end_u, (end_u - u_dp + g_step - Int32(1)) // g_step, Int32(0)
                )
                k_left = k_rem + dp_cnt * Int32(self.kt)
                if k_left <= Int32(self.tma_release_rem):
                    _griddepcontrol_launch_dependents()
                    released = Int32(1)
            last_c = Int32(-1)
            e = Int32(0)
            while (k_rem > 0) | (u_dp < end_u):
                u = Int32(0)
                k0 = Int32(0)
                k1 = Int32(self.kt)
                if k_rem > 0:
                    u = u_sk
                    k0 = k0_sk
                    k_cnt = cutlass.min(k_rem, self.kt - k0)
                    k1 = k0 + k_cnt
                    k_rem = k_rem - k_cnt
                    k0_sk = Int32(0)
                    u_sk = u_sk + 1
                else:
                    u = u_dp
                    u_dp = u_dp + g_step
                c, mi = self._unit(u)
                if c != last_c:
                    e = Int32(tile_expert[c])
                    last_c = c
                for kk in cutlass.range(k0, k1, 1, unroll=1):
                    _mbarrier_test_wait_cta(empty + s, empty_phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.tx_bytes)
                    cute.copy(
                        tma_a,
                        tAgA[(None, mi, kk, e)],
                        tAsA[(None, s)],
                        tma_bar_ptr=full + s,
                        cache_policy=Int64(_EVICT_FIRST),
                    )
                    cute.copy(
                        tma_sfa,
                        tAgSFA[(None, mi, kk, e)],
                        tAsSFA[(None, s)],
                        tma_bar_ptr=full + s,
                        cache_policy=Int64(_EVICT_FIRST),
                    )
                    s = s + 1
                    if s == S:
                        s = Int32(0)
                        empty_phase = empty_phase ^ 1
                    if cutlass.const_expr(self.tma_release_rem >= 0):
                        k_left = k_left - Int32(1)
                        if (released == Int32(0)) & (k_left <= Int32(self.tma_release_rem)):
                            _griddepcontrol_launch_dependents()
                            released = Int32(1)
        else:
            u = bid
            end = nt * self.mt
            g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
            k_left = Int32(0)
            released = Int32(0)
            if cutlass.const_expr(self.tma_release_rem >= 0):
                dp_cnt = cutlass.select_(u < end, (end - u + g_step - Int32(1)) // g_step, Int32(0))
                k_left = dp_cnt * Int32(self.kt)
                if k_left <= Int32(self.tma_release_rem):
                    _griddepcontrol_launch_dependents()
                    released = Int32(1)
            if u < end:
                step_c = g_step // self.mt
                step_mi = g_step - step_c * self.mt
                last_tile = cute.size(tile_expert) - 1
                c, mi = self._unit(u)
                e_next = Int32(tile_expert[cutlass.min(c, last_tile)])
                while u < end:
                    e = e_next
                    for kk in cutlass.range(0, self.kt, 1, unroll=1):
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.tx_bytes)
                        cute.copy(
                            tma_a,
                            tAgA[(None, mi, kk, e)],
                            tAsA[(None, s)],
                            tma_bar_ptr=full + s,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, mi, kk, e)],
                            tAsSFA[(None, s)],
                            tma_bar_ptr=full + s,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                        if cutlass.const_expr(self.tma_release_rem >= 0):
                            k_left = k_left - Int32(1)
                            if (released == Int32(0)) & (k_left <= Int32(self.tma_release_rem)):
                                _griddepcontrol_launch_dependents()
                                released = Int32(1)
                    u = u + g_step
                    c = c + step_c
                    mi = mi + step_mi
                    if mi >= self.mt:
                        mi = mi - self.mt
                        c = c + 1
                    e_next = Int32(tile_expert[cutlass.min(c, last_tile)])
            if cutlass.const_expr(not self.fc1):
                if (prefetch_ptr != Int64(0)) & (prefetch_bytes > Int32(0)):
                    _griddepcontrol_launch_dependents()
                    self._prefetch_l2_fc2(prefetch_ptr, prefetch_bytes, bid, nctas)

    # ------------------------------------------------------------------ token gather
    @cute.jit
    def _produce_tokens_bstat(self, st, h_addr: Int64, h_sf_addr: Int64, tile_limit, p2t, nt: Int32,
                              bid: Int32, nctas: Int32, gw: Int32):  # fmt: skip
        """B-stationary FC2 token gather: load all ``kt`` K-blocks of each unique expert tile in
        this CTA's contiguous chunk once into decoupled ``sB[kt]`` + ``sSFB[kt]``."""
        n_tile = self.n_tile
        rows_w = min(32, n_tile)
        cpr = self.kblk // 16
        cpl = rows_w * cpr // 32
        b_full, b_empty = st.b_full.data_ptr(), st.b_empty.data_ptr()
        lane = cute.arch.lane_idx()
        sb_base = st.sB.data_ptr().toint()
        sfb_base = st.sSFB.data_ptr().toint()
        src = cute.make_rmem_tensor((cpl,), Int64)
        ok = cute.make_rmem_tensor((cpl,), cutlass.Boolean)
        r_first = gw * 32
        row_bytes = self.h_stride
        sf_row_bytes = self.h_sf_stride
        u_start, u_end = self._cta_chunk(nt, bid, nctas)
        c = Int32(0)
        c_last = Int32(-1)
        sf_src = Int64(0)
        sf_ok = cutlass.Boolean(False)
        if u_start < u_end:
            c = u_start // self.mt
            c_last = (u_end - 1) // self.mt
            sf_src, sf_ok = self._token_sources(
                c, h_addr, h_sf_addr, row_bytes, sf_row_bytes, tile_limit, p2t,
                lane, r_first, src, ok,
            )  # fmt: skip
        if cutlass.const_expr(self.early_weights):
            _griddepcontrol_wait()
        bs = Int32(0)
        b_empty_phase = Int32(1)
        while c <= c_last:
            self._wait_mbar(b_empty + bs, b_empty_phase, False)
            for kk in cutlass.range_constexpr(self.kt):
                b_slot = bs * Int32(self.kt) + Int32(kk)
                b_stage = sb_base + b_slot * Int32(self.b_stage_bytes)
                if cutlass.const_expr(self.tail_k > 0 and kk == self.kt - 1):
                    for i in cutlass.range_constexpr(cpl):
                        idx = lane + 32 * i
                        ch = idx % cpr
                        if ok[i] & (ch < self.tail_chunks):
                            n = r_first + idx // cpr
                            dst = b_stage + (n // 8) * 1024 + (n % 8) * 128 + ((ch ^ (n % 8)) * 16)
                            if cutlass.const_expr(self.rank3_fast):
                                _cp_async_16_ca_l2(dst, src[i] + Int64(kk * KBLK))
                            else:
                                _cp_async_16(dst, src[i] + Int64(kk * KBLK))
                else:
                    for i in cutlass.range_constexpr(cpl):
                        if ok[i]:
                            idx = lane + 32 * i
                            n = r_first + idx // cpr
                            ch = idx % cpr
                            dst = b_stage + (n // 8) * 1024 + (n % 8) * 128 + ((ch ^ (n % 8)) * 16)
                            if cutlass.const_expr(self.rank3_fast):
                                _cp_async_16_ca_l2(dst, src[i] + Int64(kk * KBLK))
                            else:
                                _cp_async_16(dst, src[i] + Int64(kk * KBLK))
                if sf_ok:
                    n = r_first + lane
                    dst = sfb_base + b_slot * Int32(SF_STAGE_BYTES) + (n % 32) * 16 + (n // 32) * 4
                    if cutlass.const_expr(self.rank3_fast):
                        _cp_async_4_ca_l2(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
                    else:
                        _cp_async_4(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
            cute.arch.cp_async_mbarrier_arrive_noinc(b_full + bs)
            if cutlass.const_expr(self.b_buf_slots == 2):
                bs = bs ^ Int32(1)
                if bs == Int32(0):
                    b_empty_phase = b_empty_phase ^ Int32(1)
            else:
                b_empty_phase = b_empty_phase ^ Int32(1)
            c = c + 1
            if c <= c_last:
                sf_src, sf_ok = self._token_sources(
                    c, h_addr, h_sf_addr, row_bytes, sf_row_bytes, tile_limit, p2t,
                    lane, r_first, src, ok,
                )  # fmt: skip

    @cute.jit
    def _produce_tokens(self, st, x_addr: Int64, x_sf_addr: Int64, h_addr: Int64, h_sf_addr: Int64, tile_limit,
                        p2t, nt: Int32, bid: Int32, nctas: Int32, gw: Int32):  # fmt: skip
        """cp.async of rows ``[32 gw, 32 gw + 32)`` of the tile (``kblk`` bytes of one K block per row,
        16-byte chunks into the SW128 K-major layout the MMA reads) and of their 4 scales (one
        4-byte word per row into the scale atom). Rows past the tile's limit are not loaded (their
        accumulator columns are never stored). Each lane's ``cp.async.mbarrier.arrive.noinc`` signals
        the stage's full barrier once its copies landed, so every ring stage can be in flight. FC1
        rows are the tile's tokens (``p2t``) of ``x``; FC2 rows are the tile's permuted rows of ``h``."""
        S = self.num_stages
        n_tile = self.n_tile
        rows_w = min(32, n_tile)  # rows of this warp
        cpr = self.kblk // 16  # 16-byte chunks per row (8 for SW128)
        cpl = rows_w * cpr // 32  # 16-byte chunks per lane and stage
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        lane = cute.arch.lane_idx()
        sb_base = st.sB.data_ptr().toint()
        sfb_base = st.sSFB.data_ptr().toint()
        src = cute.make_rmem_tensor((cpl,), Int64)
        ok = cute.make_rmem_tensor((cpl,), cutlass.Boolean)
        r_first = gw * 32
        base_addr = x_addr if self.fc1 else h_addr
        sf_base = x_sf_addr if self.fc1 else h_sf_addr
        row_bytes = self.hidden if self.fc1 else self.h_stride
        sf_row_bytes = self.hidden // SF_VEC if self.fc1 else self.h_sf_stride
        s = Int32(0)
        empty_phase = Int32(1)
        if cutlass.const_expr(self.contiguous_fc2):
            u, u_end = self._cta_chunk(nt, bid, nctas)
            c = Int32(0)
            mi = Int32(0)
            sf_src = Int64(0)
            sf_ok = cutlass.Boolean(False)
            if u < u_end:
                c, mi = self._unit(u)
                sf_src, sf_ok = self._token_sources(
                    c, base_addr, sf_base, row_bytes, sf_row_bytes, tile_limit, p2t,
                    lane, r_first, src, ok,
                )  # fmt: skip
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            while u < u_end:
                if cutlass.const_expr(self.tail_k == 0):
                    for kk in cutlass.range(0, self.kt, 1, unroll=1):
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        b_stage = sb_base + s * self.b_stage_bytes
                        for i in cutlass.range_constexpr(cpl):
                            if ok[i]:
                                idx = lane + 32 * i
                                n = r_first + idx // cpr
                                ch = idx % cpr
                                dst = (
                                    b_stage
                                    + (n // 8) * 1024
                                    + (n % 8) * 128
                                    + ((ch ^ (n % 8)) * 16)
                                )
                                _cp_async_16(dst, src[i] + Int64(kk * KBLK))
                        if sf_ok:
                            n = r_first + lane
                            dst = sfb_base + s * SF_STAGE_BYTES + (n % 32) * 16 + (n // 32) * 4
                            _cp_async_4(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
                        cute.arch.cp_async_mbarrier_arrive_noinc(full + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                else:
                    for kk in cutlass.range(0, self.kt - 1, 1, unroll=1):
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        b_stage = sb_base + s * self.b_stage_bytes
                        for i in cutlass.range_constexpr(cpl):
                            if ok[i]:
                                idx = lane + 32 * i
                                n = r_first + idx // cpr
                                ch = idx % cpr
                                dst = (
                                    b_stage
                                    + (n // 8) * 1024
                                    + (n % 8) * 128
                                    + ((ch ^ (n % 8)) * 16)
                                )
                                _cp_async_16(dst, src[i] + Int64(kk * KBLK))
                        if sf_ok:
                            n = r_first + lane
                            dst = sfb_base + s * SF_STAGE_BYTES + (n % 32) * 16 + (n // 32) * 4
                            _cp_async_4(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
                        cute.arch.cp_async_mbarrier_arrive_noinc(full + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                    kk_last = self.kt - 1
                    _mbarrier_test_wait_cta(empty + s, empty_phase)
                    b_stage = sb_base + s * self.b_stage_bytes
                    for i in cutlass.range_constexpr(cpl):
                        idx = lane + 32 * i
                        ch = idx % cpr
                        if ok[i] & (ch < self.tail_chunks):
                            n = r_first + idx // cpr
                            dst = b_stage + (n // 8) * 1024 + (n % 8) * 128 + ((ch ^ (n % 8)) * 16)
                            _cp_async_16(dst, src[i] + Int64(kk_last * KBLK))
                    if sf_ok:
                        n = r_first + lane
                        dst = sfb_base + s * SF_STAGE_BYTES + (n % 32) * 16 + (n // 32) * 4
                        _cp_async_4(dst, sf_src + Int64(kk_last * (KBLK // SF_VEC)))
                    cute.arch.cp_async_mbarrier_arrive_noinc(full + s)
                    s = s + 1
                    if s == S:
                        s = Int32(0)
                        empty_phase = empty_phase ^ 1
                u = u + 1
                mi = mi + 1
                if mi == self.mt:
                    mi = Int32(0)
                    c = c + 1
                    if u < u_end:
                        sf_src, sf_ok = self._token_sources(
                            c, base_addr, sf_base, row_bytes, sf_row_bytes, tile_limit, p2t,
                            lane, r_first, src, ok,
                        )  # fmt: skip
        elif cutlass.const_expr(self.streamk_fc1):
            k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
            k_rem = k_end - k_begin
            end_u = nt * self.mt
            u_sk = k_begin // self.kt
            k0_sk = k_begin - u_sk * self.kt
            u_dp = sk_units + bid
            g_step = (
                Int32(self.const_grid)
                if cutlass.const_expr(self.rank3_fast and self.const_grid > 0)
                else nctas
            )
            last_c = Int32(-1)
            sf_src = Int64(0)
            sf_ok = cutlass.Boolean(False)
            while (k_rem > 0) | (u_dp < end_u):
                u = Int32(0)
                k0 = Int32(0)
                k1 = Int32(self.kt)
                if k_rem > 0:
                    u = u_sk
                    k0 = k0_sk
                    k_cnt = cutlass.min(k_rem, self.kt - k0)
                    k1 = k0 + k_cnt
                    k_rem = k_rem - k_cnt
                    k0_sk = Int32(0)
                    u_sk = u_sk + 1
                else:
                    u = u_dp
                    u_dp = u_dp + g_step
                c = u // self.mt
                if c != last_c:
                    if cutlass.const_expr(self.rank3_fast):
                        sf_src, sf_ok = self._token_sources_shfl(
                            c, base_addr, sf_base, row_bytes, sf_row_bytes, tile_limit, p2t,
                            lane, r_first, src, ok,
                        )  # fmt: skip
                    else:
                        sf_src, sf_ok = self._token_sources(
                            c, base_addr, sf_base, row_bytes, sf_row_bytes, tile_limit, p2t,
                            lane, r_first, src, ok,
                        )  # fmt: skip
                    last_c = c
                for kk in cutlass.range(k0, k1, 1, unroll=1):
                    _mbarrier_test_wait_cta(empty + s, empty_phase)
                    b_stage = sb_base + s * self.b_stage_bytes
                    for i in cutlass.range_constexpr(cpl):
                        if ok[i]:
                            idx = lane + 32 * i
                            n = r_first + idx // cpr
                            ch = idx % cpr
                            dst = b_stage + (n // 8) * 1024 + (n % 8) * 128 + ((ch ^ (n % 8)) * 16)
                            if cutlass.const_expr(self.rank3_fast):
                                _cp_async_16_ca_l2(dst, src[i] + Int64(kk * KBLK))
                            else:
                                _cp_async_16(dst, src[i] + Int64(kk * KBLK))
                    if sf_ok:
                        n = r_first + lane
                        dst = sfb_base + s * SF_STAGE_BYTES + (n % 32) * 16 + (n // 32) * 4
                        if cutlass.const_expr(self.rank3_fast):
                            _cp_async_4_ca_l2(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
                        else:
                            _cp_async_4(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
                    cute.arch.cp_async_mbarrier_arrive_noinc(full + s)
                    s = s + 1
                    if s == S:
                        s = Int32(0)
                        empty_phase = empty_phase ^ 1
        else:
            u = bid
            end = nt * self.mt
            step_c = nctas // self.mt
            step_mi = nctas - step_c * self.mt
            c = Int32(0)
            mi = Int32(0)
            sf_src = Int64(0)
            sf_ok = cutlass.Boolean(False)
            if u < end:
                c, mi = self._unit(u)
                sf_src, sf_ok = self._token_sources(
                    c, base_addr, sf_base, row_bytes, sf_row_bytes, tile_limit, p2t,
                    lane, r_first, src, ok,
                )  # fmt: skip
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            while u < end:
                if cutlass.const_expr(self.tail_k == 0):
                    for kk in cutlass.range(0, self.kt, 1, unroll=1):
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        b_stage = sb_base + s * self.b_stage_bytes
                        for i in cutlass.range_constexpr(cpl):
                            if ok[i]:
                                idx = lane + 32 * i
                                n = r_first + idx // cpr
                                ch = idx % cpr
                                dst = (
                                    b_stage
                                    + (n // 8) * 1024
                                    + (n % 8) * 128
                                    + ((ch ^ (n % 8)) * 16)
                                )
                                _cp_async_16(dst, src[i] + Int64(kk * KBLK))
                        if sf_ok:
                            n = r_first + lane
                            dst = sfb_base + s * SF_STAGE_BYTES + (n % 32) * 16 + (n // 32) * 4
                            _cp_async_4(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
                        # the stage's full barrier gets one arrival per lane once that lane's copies landed
                        cute.arch.cp_async_mbarrier_arrive_noinc(full + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                else:
                    for kk in cutlass.range(0, self.kt - 1, 1, unroll=1):
                        _mbarrier_test_wait_cta(empty + s, empty_phase)
                        b_stage = sb_base + s * self.b_stage_bytes
                        for i in cutlass.range_constexpr(cpl):
                            if ok[i]:
                                idx = lane + 32 * i
                                n = r_first + idx // cpr
                                ch = idx % cpr
                                dst = (
                                    b_stage
                                    + (n // 8) * 1024
                                    + (n % 8) * 128
                                    + ((ch ^ (n % 8)) * 16)
                                )
                                _cp_async_16(dst, src[i] + Int64(kk * KBLK))
                        if sf_ok:
                            n = r_first + lane
                            dst = sfb_base + s * SF_STAGE_BYTES + (n % 32) * 16 + (n // 32) * 4
                            _cp_async_4(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
                        cute.arch.cp_async_mbarrier_arrive_noinc(full + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                    kk_last = self.kt - 1
                    _mbarrier_test_wait_cta(empty + s, empty_phase)
                    b_stage = sb_base + s * self.b_stage_bytes
                    for i in cutlass.range_constexpr(cpl):
                        idx = lane + 32 * i
                        ch = idx % cpr
                        if ok[i] & (ch < self.tail_chunks):
                            n = r_first + idx // cpr
                            dst = b_stage + (n // 8) * 1024 + (n % 8) * 128 + ((ch ^ (n % 8)) * 16)
                            _cp_async_16(dst, src[i] + Int64(kk_last * KBLK))
                    if sf_ok:
                        n = r_first + lane
                        dst = sfb_base + s * SF_STAGE_BYTES + (n % 32) * 16 + (n // 32) * 4
                        _cp_async_4(dst, sf_src + Int64(kk_last * (KBLK // SF_VEC)))
                    cute.arch.cp_async_mbarrier_arrive_noinc(full + s)
                    s = s + 1
                    if s == S:
                        s = Int32(0)
                        empty_phase = empty_phase ^ 1
                u = u + nctas
                c = c + step_c
                mi = mi + step_mi
                if mi >= self.mt:
                    mi = mi - self.mt
                    c = c + 1
                if u < end:
                    sf_src, sf_ok = self._token_sources(
                        c, base_addr, sf_base, row_bytes, sf_row_bytes, tile_limit, p2t,
                        lane, r_first, src, ok,
                    )  # fmt: skip

    @cute.jit
    def _token_sources(self, c: Int32, base: Int64, sf_base: Int64, row_bytes: cutlass.Constexpr,
                       sf_row_bytes: cutlass.Constexpr, tile_limit, p2t, lane: Int32, r_first: Int32,
                       src, ok):  # fmt: skip
        """This warp's row sources of tile ``c``: ``src`` / ``ok`` (16-byte chunks per lane, in the tile's
        limit) and the lane's scale-row source and predicate (returned). p2t is read for every row of
        the tile (in bounds: the tile's rows are allocated) without waiting for the limit, so the two
        loads overlap."""
        n_tile = self.n_tile
        rows_w = min(32, n_tile)
        cpr = self.kblk // 16
        cpl = rows_w * cpr // 32
        row0 = c * n_tile
        lim = Int32(tile_limit[c])
        for i in cutlass.range_constexpr(cpl):
            idx = lane + 32 * i
            p = row0 + r_first + idx // cpr
            tok = p
            if cutlass.const_expr(self.fc1):
                tok = Int32(p2t[p])
            src[i] = base + Int64(tok) * row_bytes + Int64((idx % cpr) * 16)
        p = row0 + r_first + lane
        tok = p
        if cutlass.const_expr(self.fc1):
            tok = Int32(p2t[cutlass.min(p, row0 + n_tile - 1)])
        sf_src = sf_base + Int64(tok) * sf_row_bytes
        for i in cutlass.range_constexpr(cpl):
            ok[i] = row0 + r_first + (lane + 32 * i) // cpr < lim
        sf_ok = (lane < rows_w) & (p < lim)
        return sf_src, sf_ok

    # ------------------------------------------------------------------ MMA
    @cute.jit
    def _mma(self, st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt: Int32, bid: Int32,
             nctas: Int32):  # fmt: skip
        S = self.num_stages
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_base = cute.make_tensor(
            acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        )
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        sfb_one = cute.slice_(sfb_layout, (None, None, None, 0))
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(acc_ptr + self.acc_cols, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfa(tiled_mma, self.sf_mma_tiler, SF_VEC, sfa_one),
        )
        s2t_sfa, tCsSFA, tCtSFA_s2t = _s2t_copy_and_partition(
            st.sSFA.get_tensor(sfa_layout), tCtSFA
        )
        tCrA = tiled_mma.make_fragment_A(st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner))
        tCrB = tiled_mma.make_fragment_B(st.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner))
        nkp = cute.size(tCrA, mode=[2])

        if cutlass.const_expr(self.b_stationary):
            b_full, b_empty = st.b_full.data_ptr(), st.b_empty.data_ptr()
            sfb_tmem_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.sf_mma_tiler, SF_VEC, sfb_one
            )
            sSFB = st.sSFB.get_tensor(sfb_layout)
            tCtSFB_list = []
            s2t_sfb_list = []
            for kk in cutlass.range_constexpr(self.kt):
                t_sfb_init = cute.make_tensor(
                    cute.recast_ptr(
                        acc_ptr + self.acc_cols + 16 + kk * 16, dtype=cutlass.Float8E8M0FNU
                    ),
                    sfb_tmem_layout,
                )
                tCtSFB_list.append(t_sfb_init)
                s2t_sfb_list.append(_s2t_copy_and_partition(sSFB, t_sfb_init))
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            u, u_end = self._cta_chunk(nt, bid, nctas)
            s = Int32(0)
            full_phase = Int32(0)
            bs = Int32(0)
            b_full_phase = Int32(0)
            a = Int32(0)
            acc_empty_phase = Int32(1)
            if u < u_end:
                c, mi = self._unit(u)
                last_c = Int32(-1)
                while u < u_end:
                    if c != last_c:
                        self._wait_mbar(b_full + bs, b_full_phase, False)
                        # Order generic-proxy cp.async writes to sB/sSFB before async-proxy reads.
                        cute.arch.fence_proxy("async.shared", space="cta")
                        for kk in cutlass.range_constexpr(self.kt):
                            cute.copy(
                                s2t_sfb_list[kk][0],
                                s2t_sfb_list[kk][1][
                                    (None, None, None, None, bs * Int32(self.kt) + Int32(kk))
                                ],
                                s2t_sfb_list[kk][2],
                            )
                        last_c = c
                    _mbarrier_test_wait_cta(acc_empty + a, acc_empty_phase)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    tAcc = tAcc_base[(None, None, None, a)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kk in cutlass.range_constexpr(self.kt):
                        if cutlass.const_expr(kk > 0):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        _mbarrier_test_wait_cta(full + s, full_phase)
                        cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, s)], tCtSFA_s2t)
                        b_idx = bs * Int32(self.kt) + Int32(kk)
                        for kp in cutlass.range_constexpr(
                            self.tail_kp if (self.tail_k > 0 and kk == self.kt - 1) else nkp
                        ):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(
                                tcgen05.Field.SFB, tCtSFB_list[kk][(None, None, kp)].iterator
                            )
                            cute.gemm(
                                tiled_mma,
                                tAcc[(None, 0, 0)],
                                tCrA[(None, 0, kp, s)],
                                tCrB[(None, 0, kp, b_idx)],
                                tAcc[(None, 0, 0)],
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            full_phase = full_phase ^ 1
                    u = u + 1
                    mi = mi + 1
                    if mi == self.mt:
                        mi = Int32(0)
                        c = c + 1
                        if u < u_end:
                            with cute.arch.elect_one():
                                tcgen05.commit(b_empty + bs)
                            if cutlass.const_expr(self.b_buf_slots == 2):
                                bs = bs ^ Int32(1)
                                if bs == Int32(0):
                                    b_full_phase = b_full_phase ^ Int32(1)
                            else:
                                b_full_phase = b_full_phase ^ Int32(1)
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + a)
                    a = a ^ 1
                    if a == 0:
                        acc_empty_phase = acc_empty_phase ^ 1
        else:
            tCtSFB = cute.make_tensor(
                cute.recast_ptr(acc_ptr + self.acc_cols + 16, dtype=cutlass.Float8E8M0FNU),
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma, self.sf_mma_tiler, SF_VEC, sfb_one
                ),
            )
            s2t_sfb, tCsSFB, tCtSFB_s2t = _s2t_copy_and_partition(
                st.sSFB.get_tensor(sfb_layout), tCtSFB
            )
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            if cutlass.const_expr(self.streamk_fc1):
                k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
                k_rem = k_end - k_begin
                end_u = nt * self.mt
                u_sk = k_begin // self.kt
                k0_sk = k_begin - u_sk * self.kt
                u_dp = sk_units + bid
                g_step = (
                    Int32(self.const_grid)
                    if cutlass.const_expr(self.rank3_fast and self.const_grid > 0)
                    else nctas
                )
                s = Int32(0)
                full_phase = Int32(0)
                a = Int32(0)
                acc_empty_phase = Int32(1)
                while (k_rem > 0) | (u_dp < end_u):
                    k_cnt = Int32(self.kt)
                    if k_rem > 0:
                        k_cnt = cutlass.min(k_rem, self.kt - k0_sk)
                        k_rem = k_rem - k_cnt
                        k0_sk = Int32(0)
                    else:
                        u_dp = u_dp + g_step
                    _mbarrier_test_wait_cta(acc_empty + a, acc_empty_phase)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    tAcc = tAcc_base[(None, None, None, a)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _kk in cutlass.range(0, k_cnt, 1, unroll=1):
                        _mbarrier_test_wait_cta(full + s, full_phase)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, s)], tCtSFA_s2t)
                        cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, s)], tCtSFB_s2t)
                        for kp in cutlass.range_constexpr(nkp):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                            cute.gemm(
                                tiled_mma,
                                tAcc[(None, 0, 0)],
                                tCrA[(None, 0, kp, s)],
                                tCrB[(None, 0, kp, s)],
                                tAcc[(None, 0, 0)],
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            full_phase = full_phase ^ 1
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + a)
                    a = a ^ 1
                    if a == 0:
                        acc_empty_phase = acc_empty_phase ^ 1
            else:
                if cutlass.const_expr(self.contiguous_fc2):
                    u, u_end = self._cta_chunk(nt, bid, nctas)
                    u_step = Int32(1)
                else:
                    u = bid
                    u_end = nt * self.mt
                    u_step = nctas
                s = Int32(0)
                full_phase = Int32(0)
                a = Int32(0)
                acc_empty_phase = Int32(1)
                while u < u_end:
                    _mbarrier_test_wait_cta(acc_empty + a, acc_empty_phase)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    tAcc = tAcc_base[(None, None, None, a)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    if cutlass.const_expr(self.tail_k == 0):
                        for _kk in cutlass.range(0, self.kt, 1, unroll=1):
                            _mbarrier_test_wait_cta(full + s, full_phase)
                            # the token rows came through cp.async (generic proxy): order them before the MMA reads
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, s)], tCtSFA_s2t)
                            cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, s)], tCtSFB_s2t)
                            for kp in cutlass.range_constexpr(nkp):
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                                cute.gemm(
                                    tiled_mma,
                                    tAcc[(None, 0, 0)],
                                    tCrA[(None, 0, kp, s)],
                                    tCrB[(None, 0, kp, s)],
                                    tAcc[(None, 0, 0)],
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(empty + s)
                            s = s + 1
                            if s == S:
                                s = Int32(0)
                                full_phase = full_phase ^ 1
                    else:
                        # Partial final K-tile (valid_inter % KBLK == 64): execute full nkp on all complete
                        # KBLK=128 blocks, then only tail_kp=2 on the final block so padded [valid_inter, inter)
                        # slots are never read by tcgen05.mma (avoiding 0*NaN and skipping half of tail MMAs).
                        for _kk in cutlass.range(0, self.kt - 1, 1, unroll=1):
                            _mbarrier_test_wait_cta(full + s, full_phase)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, s)], tCtSFA_s2t)
                            cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, s)], tCtSFB_s2t)
                            for kp in cutlass.range_constexpr(nkp):
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                                cute.gemm(
                                    tiled_mma,
                                    tAcc[(None, 0, 0)],
                                    tCrA[(None, 0, kp, s)],
                                    tCrB[(None, 0, kp, s)],
                                    tAcc[(None, 0, 0)],
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(empty + s)
                            s = s + 1
                            if s == S:
                                s = Int32(0)
                                full_phase = full_phase ^ 1
                        if cutlass.const_expr(self.kt > 1):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        _mbarrier_test_wait_cta(full + s, full_phase)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, s)], tCtSFA_s2t)
                        cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, s)], tCtSFB_s2t)
                        for kp in cutlass.range_constexpr(self.tail_kp):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                            cute.gemm(
                                tiled_mma,
                                tAcc[(None, 0, 0)],
                                tCrA[(None, 0, kp, s)],
                                tCrB[(None, 0, kp, s)],
                                tAcc[(None, 0, 0)],
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            full_phase = full_phase ^ 1
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + a)
                    a = a ^ 1
                    if a == 0:
                        acc_empty_phase = acc_empty_phase ^ 1
                    u = u + u_step
        _mbarrier_test_wait_cta(st.tmem_free, Int32(0))
        cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)

    # ------------------------------------------------------------------ epilogue
    @cute.jit
    def _epilogue(self, st, tiled_mma, tile_limit, h_addr: Int64, h_sf_addr: Int64, y_addr: Int64,
                  ws_flag_addr: Int64, ws_parts_addr: Int64, nt: Int32, bid: Int32, nctas: Int32,
                  tidx):  # fmt: skip
        """Per unit: the accumulator in chunks of ``epi_n`` token columns (TMEM -> registers), each through
        the FC1 (SiTU + MXFP8) or FC2 (BF16 rows) epilogue."""
        n_tile = self.n_tile
        epi_n = self.epi_n
        n_chunks = n_tile // epi_n
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        _mbarrier_test_wait_cta(st.tmem_ready, Int32(0))
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_base = cute.make_tensor(
            acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        )
        copy_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(epi_n)), Float32)
        tAcc_epi = cute.flat_divide(tAcc_base[((None, None), 0, 0, None)], (MMA_M, epi_n))
        tiled_t2r = tcgen05.make_tmem_copy(copy_atom, tAcc_epi[(None, None, 0, 0, 0)])
        thr_t2r = tiled_t2r.get_slice(tidx)
        tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
        tTR_cAcc = thr_t2r.partition_D(cute.make_identity_tensor((MMA_M, epi_n)))
        rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        epi_base = Int32(0)
        if cutlass.const_expr(self.epi_floats > 0):
            epi_base = st.sEpi.data_ptr().toint()
        rcp448 = Float32(0.0)
        if cutlass.const_expr(self.fc1):
            rcp448 = _rcp_approx(Float32(448.0))
        warp = tidx // 32
        lane = tidx % 32
        hidden_col = Int32(0)
        if cutlass.const_expr(not self.fc1 and not self.fc2_warp_shfl):
            hidden_col = 32 * warp + 4 * (lane % 8) + lane // 8

        a = Int32(0)
        acc_full_phase = Int32(0)
        if cutlass.const_expr(self.contiguous_fc2):
            u, u_end = self._cta_chunk(nt, bid, nctas)
            if u < u_end:
                c, mi = self._unit(u)
                row0 = c * n_tile
                lim = Int32(tile_limit[c])
                while u < u_end:
                    self._wait_mbar(acc_full + a, acc_full_phase, True)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    for ch in cutlass.range_constexpr(n_chunks):
                        n0 = ch * epi_n
                        live = row0 + n0 < lim
                        if cutlass.const_expr(ch == n_chunks - 1):
                            cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(acc_empty + a)
                        elif live:
                            cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc)
                        if live:
                            if cutlass.const_expr(self.fc2_warp_shfl):
                                self._epi_fc2_shfl(
                                    rAcc, tTR_cAcc, y_addr, row0 + n0, lim, mi, warp, lane
                                )
                            else:
                                self._epi_fc2(
                                    rAcc,
                                    tTR_cAcc,
                                    epi_base,
                                    hidden_col,
                                    y_addr,
                                    row0 + n0,
                                    lim,
                                    mi,
                                    tidx,
                                )
                    a = a ^ 1
                    if a == 0:
                        acc_full_phase = acc_full_phase ^ 1
                    u = u + 1
                    mi = mi + 1
                    if mi == self.mt:
                        mi = Int32(0)
                        c = c + 1
                        if u < u_end:
                            row0 = c * n_tile
                            lim = Int32(tile_limit[c])
        elif cutlass.const_expr(self.streamk_fc1):
            k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
            k_rem = k_end - k_begin
            end_u = nt * self.mt
            u_sk = k_begin // self.kt
            k0_sk = k_begin - u_sk * self.kt
            u_dp = sk_units + bid
            g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
            part_stride = Int64(n_tile * MMA_M * 4)
            last_c = Int32(-1)
            row0 = Int32(0)
            lim = Int32(0)
            while (k_rem > 0) | (u_dp < end_u):
                u = Int32(0)
                k0 = Int32(0)
                k1 = Int32(self.kt)
                if k_rem > 0:
                    u = u_sk
                    k0 = k0_sk
                    k_cnt = cutlass.min(k_rem, self.kt - k0)
                    k1 = k0 + k_cnt
                    k_rem = k_rem - k_cnt
                    k0_sk = Int32(0)
                    u_sk = u_sk + 1
                else:
                    u = u_dp
                    u_dp = u_dp + g_step
                c, mi = self._unit(u)
                if c != last_c:
                    row0 = c * n_tile
                    lim = Int32(tile_limit[c])
                    last_c = c
                self._wait_mbar(acc_full + a, acc_full_phase, True)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0, a)], rAcc)
                cute.arch.fence_view_async_tmem_load()
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(acc_empty + a)
                if k0 > 0:
                    part_base = ws_parts_addr + Int64(bid) * part_stride
                    for i in cutlass.range_constexpr(cute.size(rAcc)):
                        r, n = tTR_cAcc[i]
                        if row0 + n < lim:
                            _stg_relaxed_f32(part_base + Int64(n * MMA_M + r) * 4, rAcc[i])
                    _bar_sync(_EPI_BAR, 128)
                    if tidx == 0:
                        _st_release_gpu_u32(ws_flag_addr + Int64(bid) * 128, Int32(1))
                else:
                    if k1 < self.kt:
                        p1 = bid + 1
                        if tidx == 0:
                            _wait_flag_eq_and_zero_u32(ws_flag_addr + Int64(p1) * 128, Int32(1))
                        _bar_sync(_EPI_BAR, 128)
                        pb1 = ws_parts_addr + Int64(p1) * part_stride
                        for i in cutlass.range_constexpr(cute.size(rAcc)):
                            r, n = tTR_cAcc[i]
                            if row0 + n < lim:
                                rAcc[i] = rAcc[i] + _ldg_relaxed_f32(pb1 + Int64(n * MMA_M + r) * 4)
                    if row0 < lim:
                        if cutlass.const_expr(self.fc1_epi_shfl):
                            self._epi_fc1_shfl(
                                rAcc,
                                tTR_cAcc,
                                epi_base,
                                rcp448,
                                h_addr,
                                h_sf_addr,
                                row0,
                                lim,
                                mi,
                                warp,
                                lane,
                            )
                        else:
                            self._epi_fc1(
                                rAcc,
                                tTR_cAcc,
                                epi_base,
                                rcp448,
                                h_addr,
                                h_sf_addr,
                                row0,
                                lim,
                                mi,
                                tidx,
                            )
                a = a ^ 1
                if a == 0:
                    acc_full_phase = acc_full_phase ^ 1
        else:
            u = bid
            end = nt * self.mt
            g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
            if u < end:
                step_c = g_step // self.mt
                step_mi = g_step - step_c * self.mt
                c, mi = self._unit(u)
                while u < end:
                    row0 = c * n_tile
                    lim = Int32(tile_limit[c])
                    _mbarrier_test_wait_cta(acc_full + a, acc_full_phase)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    for ch in cutlass.range_constexpr(n_chunks):
                        n0 = ch * epi_n
                        live = row0 + n0 < lim
                        if cutlass.const_expr(ch == n_chunks - 1):
                            cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(acc_empty + a)
                        elif live:
                            cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc)
                        if live:
                            if cutlass.const_expr(self.fc1):
                                if cutlass.const_expr(self.fc1_epi_shfl):
                                    self._epi_fc1_shfl(
                                        rAcc,
                                        tTR_cAcc,
                                        epi_base,
                                        rcp448,
                                        h_addr,
                                        h_sf_addr,
                                        row0 + n0,
                                        lim,
                                        mi,
                                        warp,
                                        lane,
                                    )
                                else:
                                    self._epi_fc1(
                                        rAcc,
                                        tTR_cAcc,
                                        epi_base,
                                        rcp448,
                                        h_addr,
                                        h_sf_addr,
                                        row0 + n0,
                                        lim,
                                        mi,
                                        tidx,
                                    )
                            else:
                                self._epi_fc2(
                                    rAcc,
                                    tTR_cAcc,
                                    epi_base,
                                    hidden_col,
                                    y_addr,
                                    row0 + n0,
                                    lim,
                                    mi,
                                    tidx,
                                )
                    a = a ^ 1
                    if a == 0:
                        acc_full_phase = acc_full_phase ^ 1
                    u = u + g_step
                    c = c + step_c
                    mi = mi + step_mi
                    if mi >= self.mt:
                        mi = mi - self.mt
                        c = c + 1
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(st.tmem_free)

    @cute.jit
    def _epi_fc1_shfl_pass1(self, rAcc, tTR_cAcc, epi_base, row0, lim, warp: Int32, lane: Int32,
                            idx: cutlass.Constexpr[int]):  # fmt: skip
        _r, n = tTR_cAcc[idx]
        lin = rAcc[idx]
        gate = _shfl_xor_f32(lin, Int32(8))
        val = Float32(0.0)
        if (lane & Int32(8)) == Int32(0):
            val = self._situ(gate, lin)
        rAcc[idx] = val
        a = cute.math.absf(val)
        a = cute.arch.fmax(a, _shfl_xor_f32(a, Int32(1)))
        a = cute.arch.fmax(a, _shfl_xor_f32(a, Int32(2)))
        a = cute.arch.fmax(a, _shfl_xor_f32(a, Int32(4)))
        a = cute.arch.fmax(a, _shfl_xor_f32(a, Int32(16)))
        if lane == Int32(0):
            _sts_f32(epi_base + (warp * Int32(self.epi_n) + n) * Int32(4), a)

    @cute.jit
    def _epi_fc1_shfl_pass2(self, rAcc, tTR_cAcc, epi_base, rcp448, h_addr: Int64, h_sf_addr: Int64,
                            row0, mi, warp: Int32, lane: Int32, partner: Int32,
                            idx: cutlass.Constexpr[int]):  # fmt: skip
        _r, n = tTR_cAcc[idx]
        p = row0 + n
        my_a = _lds_f32(epi_base + (warp * Int32(self.epi_n) + n) * Int32(4))
        other_a = _lds_f32(epi_base + (partner * Int32(self.epi_n) + n) * Int32(4))
        amax = cute.arch.fmax(my_a, other_a)
        sf, sc = _mxfp8_scale(amax, rcp448)
        v0 = rAcc[idx]
        v1 = _shfl_xor_f32(v0, Int32(16))
        v2 = _shfl_xor_f32(v0, Int32(1))
        v3 = _shfl_xor_f32(v1, Int32(1))
        packed = _e4m3x4(v0 * sc, v1 * sc, v2 * sc, v3 * sc)
        p1 = _shfl_xor_i32(packed, Int32(2))
        p2 = _shfl_xor_i32(packed, Int32(4))
        p3 = _shfl_xor_i32(p1, Int32(4))
        if lane == Int32(0):
            _stg_v4(
                h_addr + Int64(p) * self.h_stride + Int64(mi * 64) + Int64(warp * 16),
                packed,
                p1,
                p2,
                p3,
            )
            if (warp & Int32(1)) == Int32(0):
                _stg_u8(
                    h_sf_addr
                    + Int64(p) * self.h_sf_stride
                    + Int64(mi * 2)
                    + Int64(warp >> Int32(1)),
                    sf,
                )

    @cute.jit
    def _epi_fc1_shfl(
        self,
        rAcc,
        tTR_cAcc,
        epi_base,
        rcp448,
        h_addr: Int64,
        h_sf_addr: Int64,
        row0,
        lim,
        mi,
        warp: Int32,
        lane: Int32,
    ):
        """128 B warp-shuffle FC1 epilogue (SiTU + MXFP8 requant) with zero ``rAcc`` SMEM staging.

        Each epilogue warp owns 16 contiguous intermediate outputs: linear in lanes
        ``{0..7, 16..23}`` and gate 8 lanes above (fetched via ``shfl.xor 8``). Only the 16-wide
        warp ``amax`` (``4 * epi_n`` floats = 128 B at ``n_tile=8``) crosses warps ``(0,1)`` /
        ``(2,3)`` via SMEM, then butterfly shuffles pack 16 E4M3 bytes into lane 0 for a single
        aligned 16-byte global store per warp per valid row.
        """
        n_sz = cute.size(rAcc)
        self._epi_fc1_shfl_pass1(rAcc, tTR_cAcc, epi_base, row0, lim, warp, lane, 0)
        if row0 + Int32(1) < lim:
            self._epi_fc1_shfl_pass1(rAcc, tTR_cAcc, epi_base, row0, lim, warp, lane, 1)
            if row0 + Int32(2) < lim:
                self._epi_fc1_shfl_pass1(rAcc, tTR_cAcc, epi_base, row0, lim, warp, lane, 2)
                if row0 + Int32(3) < lim:
                    self._epi_fc1_shfl_pass1(rAcc, tTR_cAcc, epi_base, row0, lim, warp, lane, 3)
                    for i in cutlass.range_constexpr(4, n_sz):
                        if row0 + Int32(i) < lim:
                            self._epi_fc1_shfl_pass1(
                                rAcc, tTR_cAcc, epi_base, row0, lim, warp, lane, i
                            )
        _bar_sync(_EPI_BAR, 128)
        partner = warp ^ Int32(1)
        self._epi_fc1_shfl_pass2(
            rAcc, tTR_cAcc, epi_base, rcp448, h_addr, h_sf_addr, row0, mi, warp, lane, partner, 0
        )
        if row0 + Int32(1) < lim:
            self._epi_fc1_shfl_pass2(
                rAcc,
                tTR_cAcc,
                epi_base,
                rcp448,
                h_addr,
                h_sf_addr,
                row0,
                mi,
                warp,
                lane,
                partner,
                1,
            )
            if row0 + Int32(2) < lim:
                self._epi_fc1_shfl_pass2(
                    rAcc, tTR_cAcc, epi_base, rcp448, h_addr, h_sf_addr, row0, mi, warp, lane,
                    partner, 2,
                )  # fmt: skip
                if row0 + Int32(3) < lim:
                    self._epi_fc1_shfl_pass2(
                        rAcc, tTR_cAcc, epi_base, rcp448, h_addr, h_sf_addr, row0, mi, warp, lane,
                        partner, 3,
                    )  # fmt: skip
                    for i in cutlass.range_constexpr(4, n_sz):
                        if row0 + Int32(i) < lim:
                            self._epi_fc1_shfl_pass2(
                                rAcc, tTR_cAcc, epi_base, rcp448, h_addr, h_sf_addr, row0, mi,
                                warp, lane, partner, i,
                            )  # fmt: skip
        _bar_sync(_EPI_BAR, 128)

    @cute.jit
    def _epi_fc1(
        self, rAcc, tTR_cAcc, epi_base, rcp448, h_addr: Int64, h_sf_addr: Int64, row0, lim, mi, tidx
    ):
        """SiTU of the tile's 64 (linear, gate) row pairs + MXFP8 requant for ``epi_n`` token columns,
        through a token-major staging buffer: job = (token n, quad s) handles outputs 4 s .. 4 s + 3
        (pair p of 32-row block w: linear in stored lane (p >> 1) + 16 (p & 1), gate 8 lanes above).
        ``row0`` is the chunk's first permuted row. Padded rows ``row0 + n >= lim`` exit early before
        staging or evaluating SiTU. Ends with an epilogue-warp barrier."""
        epi_n = self.epi_n
        for i in cutlass.range_constexpr(cute.size(rAcc)):
            r, n = tTR_cAcc[i]
            if row0 + n < lim:
                _sts_f32(epi_base + (n * _EPI_ROW + r + 8 * (r // 32)) * 4, rAcc[i])
        _bar_sync(_EPI_BAR, 128)
        warp = tidx // 32
        for rd in cutlass.range_constexpr(epi_n * 16 // 128):
            if row0 + 2 * warp + 8 * rd < lim:
                job = tidx + 128 * rd
                n = job // 16
                s = job % 16
                p = row0 + n
                v = cute.make_rmem_tensor((4,), Float32)
                amax = Float32(0.0)
                if p < lim:
                    for q4 in cutlass.range_constexpr(4):
                        jl = 4 * s + q4
                        w = jl // 16
                        pair = jl % 16
                        r_lin = (
                            40 * w + (pair >> 1) + ((pair & 1) << 4)
                        )  # stored lane of the pair's linear row, shifted
                        lin = _lds_f32(epi_base + (n * _EPI_ROW + r_lin) * 4)
                        gate = _lds_f32(epi_base + (n * _EPI_ROW + r_lin + 8) * 4)
                        val = self._situ(gate, lin)
                        v[q4] = val
                        amax = cute.arch.fmax(amax, cute.math.absf(val))
                for m in cutlass.range_constexpr(3):
                    amax = cute.arch.fmax(amax, _shfl_xor_f32(amax, 1 << m))
                if p < lim:
                    sf, sc = _mxfp8_scale(amax, rcp448)
                    packed = _e4m3x4(v[0] * sc, v[1] * sc, v[2] * sc, v[3] * sc)
                    _stg_b32(h_addr + Int64(p) * self.h_stride + mi * 64 + 4 * s, packed)
                    if s % 8 == 0:
                        _stg_u8(h_sf_addr + Int64(p) * self.h_sf_stride + mi * 2 + s // 8, sf)
        _bar_sync(_EPI_BAR, 128)

    @cute.jit
    def _epi_fc2_shfl_row(self, rAcc, tTR_cAcc, y_addr: Int64, row0, col_base: Int32, lane: Int32,
                          idx: cutlass.Constexpr[int]):  # fmt: skip
        _r, n = tTR_cAcc[idx]
        p = row0 + n
        v0 = rAcc[idx]
        v1 = _shfl_xor_f32(v0, 8)
        b01 = _bf16x2(v0, v1)
        b23 = _shfl_xor_i32(b01, 16)
        if lane < 8:
            _stg_v2(y_addr + (Int64(p) * self.hidden + Int64(col_base)) * 2, b01, b23)

    @cute.jit
    def _epi_fc2_shfl(self, rAcc, tTR_cAcc, y_addr: Int64, row0, lim, mi, warp: Int32, lane: Int32):
        """Zero-SMEM, zero-barrier warp-local 32-row shuffle BF16 epilogue for FC2.

        Each epilogue warp owns 32 contiguous hidden columns ``[32 * warp, 32 * warp + 32)`` under
        the runner's 32-row block permutation ``4 * (lane % 8) + (lane // 8)``: lanes
        ``b, b + 8, b + 16, b + 24`` hold consecutive output columns ``4 * b .. 4 * b + 3``. Two
        butterfly shuffles pack all four BF16 values into lanes ``0..7`` for coalesced 8-byte global
        stores (64 bytes contiguous per warp per valid row), with nested early-exit on padded rows.
        """
        col_base = mi * MMA_M + 32 * warp + 4 * lane
        if cutlass.const_expr(self.packed_tma or self.rank3_fast or self.dual_tma):
            n_sz = cute.size(rAcc)
            self._epi_fc2_shfl_row(rAcc, tTR_cAcc, y_addr, row0, col_base, lane, 0)
            if row0 + Int32(1) < lim:
                self._epi_fc2_shfl_row(rAcc, tTR_cAcc, y_addr, row0, col_base, lane, 1)
                if row0 + Int32(2) < lim:
                    self._epi_fc2_shfl_row(rAcc, tTR_cAcc, y_addr, row0, col_base, lane, 2)
                    if row0 + Int32(3) < lim:
                        self._epi_fc2_shfl_row(rAcc, tTR_cAcc, y_addr, row0, col_base, lane, 3)
                        for i in cutlass.range_constexpr(4, n_sz):
                            if row0 + Int32(i) < lim:
                                self._epi_fc2_shfl_row(
                                    rAcc, tTR_cAcc, y_addr, row0, col_base, lane, i
                                )
        else:
            for i in cutlass.range_constexpr(cute.size(rAcc)):
                _r, n = tTR_cAcc[i]
                p = row0 + n
                if p < lim:
                    v0 = rAcc[i]
                    v1 = _shfl_xor_f32(v0, 8)
                    b01 = _bf16x2(v0, v1)
                    b23 = _shfl_xor_i32(b01, 16)
                    if lane < 8:
                        _stg_v2(y_addr + (Int64(p) * self.hidden + Int64(col_base)) * 2, b01, b23)

    @cute.jit
    def _epi_fc2(self, rAcc, tTR_cAcc, epi_base, hidden_col, y_addr: Int64, row0, lim, mi, tidx):
        """BF16 rows of ``epi_n`` token columns: staged token-major at their output positions
        (``[n][128]``), then 16-byte stores (16 per token row of the m-tile). ``row0`` is the chunk's
        first permuted row. Ends with an epilogue-warp barrier."""
        epi_n = self.epi_n
        for i in cutlass.range_constexpr(cute.size(rAcc)):
            _r, n = tTR_cAcc[i]
            _sts_b16(epi_base + (n * MMA_M + hidden_col) * 2, _bf16x2(rAcc[i], Float32(0.0)))
        _bar_sync(_EPI_BAR, 128)
        for rd in cutlass.range_constexpr(epi_n * 16 // 128):
            q = tidx + 128 * rd
            n = q // 16
            c16 = q % 16
            p = row0 + n
            if p < lim:
                v0, v1, v2, v3 = _lds_v4(epi_base + (n * MMA_M + 8 * c16) * 2)
                _stg_v4(
                    y_addr + (Int64(p) * self.hidden + mi * MMA_M + 8 * c16) * 2, v0, v1, v2, v3
                )
        _bar_sync(_EPI_BAR, 128)

    @cute.jit
    def _situ(self, gate: Float32, lin: Float32) -> Float32:
        """``beta tanh(lin / beta) * alpha tanh(gate / alpha) sigmoid(gate)`` (TRTLLM-Gen SiTuGlu,
        gate on x1)."""
        alpha = Float32(self.gate_cap)
        beta = Float32(self.linear_cap)
        left = beta * _tanh_approx(lin * Float32(1.0 / self.linear_cap))
        sig = _rcp_approx(Float32(1.0) + _ex2_approx(gate * Float32(-1.4426950408889634)))
        right = alpha * _tanh_approx(gate * Float32(1.0 / self.gate_cap)) * sig
        return left * right


W4A8MoeKernel.kernel.set_name_prefix(
    W4A8MoeKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
W4A8MoeKernel.kernel_dual_tma.set_name_prefix(
    W4A8MoeKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
W4A8MoeKernel.kernel_packed.set_name_prefix(
    W4A8MoeKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def _s2t_copy_and_partition(sSF: cute.Tensor, tSF: cute.Tensor):
    """tcgen05.cp (SMEM -> TMEM) partitions of a scale-factor operand."""
    tCsSF_compact = cute.filter_zeros(sSF)
    tCtSF_compact = cute.filter_zeros(tSF)
    copy_atom_s2t = cute.make_copy_atom(
        tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), cutlass.Float8E8M0FNU
    )
    tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
    thr_copy_s2t = tiled_copy_s2t.get_slice(0)
    tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
    tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
    tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
    return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t


# ---------------------------------------------------------------------- launch
def num_sms() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _i32_arg(t: torch.Tensor):
    return from_dlpack(t.detach(), assumed_align=4).mark_layout_dynamic()


def _fp4_ptr(t: torch.Tensor):
    return make_ptr(cutlass.Float4E2M1FN, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)


def _sf_ptr(t: torch.Tensor):
    return make_ptr(cutlass.Float8E8M0FNU, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)


@functools.cache
def _compiled(n_tile: int, inter: int, hidden: int, fc1: bool, gate_cap: float, linear_cap: float,
              early_weights: bool, max_stages: int, early_release: bool,
              valid_inter: Optional[int] = None, pdl_coresident: bool = True,
              fast_fc2: bool = True, streamk_fc1: bool = False, const_grid: int = 0,
              tma_release_rem: int = -1, smem_carveout: Optional[int] = None,
              packed_tma: bool = False, a_mma_stages: int = 2,
              pack_swizzle_128b: bool = False, pack_l2_promo: Optional[int] = None,
              double_buf_b: bool = True, fc1_epi_shfl: Optional[bool] = None,
              w_stride_bytes: Optional[int] = None, stg_warps: int = 2,
              wait_mode: int = 0, rank3_fast: bool = False,
              dual_tma: bool = False, dual_tma_ev0_normal: bool = False,
              prefetch_tail_ctas: int = 152):  # fmt: skip
    kernel = W4A8MoeKernel(n_tile, inter, hidden, fc1, gate_cap, linear_cap, early_weights, max_stages,
                           early_release, valid_inter=valid_inter,
                           pdl_coresident=pdl_coresident, fast_fc2=fast_fc2,
                           streamk_fc1=streamk_fc1, const_grid=const_grid,
                           tma_release_rem=tma_release_rem, smem_carveout=smem_carveout,
                           packed_tma=packed_tma, a_mma_stages=a_mma_stages,
                           pack_swizzle_128b=pack_swizzle_128b, pack_l2_promo=pack_l2_promo,
                           double_buf_b=double_buf_b, fc1_epi_shfl=fc1_epi_shfl,
                           w_stride_bytes=w_stride_bytes, stg_warps=stg_warps,
                           wait_mode=wait_mode, rank3_fast=rank3_fast,
                           dual_tma=dual_tma, dual_tma_ev0_normal=dual_tma_ev0_normal,
                           prefetch_tail_ctas=prefetch_tail_ctas)  # fmt: skip
    dev = torch.device("cuda")
    i32 = torch.zeros(64, dtype=torch.int32, device=dev)
    dummy = make_ptr(cutlass.Float4E2M1FN, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
    dummy_sf = make_ptr(cutlass.Float8E8M0FNU, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
    a = Int64(1 << 20)
    compiled = cute.compile(
        kernel,
        dummy,
        dummy_sf,
        a,
        a,
        Int32(1),
        a,
        a,
        a,
        a,
        a,
        a,
        a,
        _i32_arg(i32),
        _i32_arg(i32),
        _i32_arg(i32),
        _i32_arg(i32[:1]),
        Int32(1),
        Int64(0),
        Int32(0),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    try:
        _apply_smem_carveout(compiled, kernel.preferred_smem_carveout)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        pass
    return compiled


def workspace_bytes(
    max_tiles: int,
    inter: int,
    hidden: int,
    n_tile: int,
    grid: Optional[int] = None,
    valid_inter: Optional[int] = None,
) -> int:
    """Bytes of the zero-initialized workspace :func:`run_w4a8_moe` needs."""
    return workspace_layout(max_tiles, inter, hidden, n_tile, grid or num_sms(), valid_inter)[
        "bytes"
    ]


def run_w4a8_moe(
    w1: Optional[torch.Tensor],
    w1_sf: Optional[torch.Tensor],
    w2: Optional[torch.Tensor],
    w2_sf: Optional[torch.Tensor],
    x: Optional[torch.Tensor],
    x_sf: Optional[torch.Tensor],
    h: torch.Tensor,
    h_sf: torch.Tensor,
    y: Optional[torch.Tensor],
    tile_expert: torch.Tensor,
    tile_limit: torch.Tensor,
    p2t: torch.Tensor,
    num_tiles: torch.Tensor,
    workspace: torch.Tensor,
    n_tile: int,
    max_tiles: int,
    gate_cap: float = 4.0,
    linear_cap: float = 25.0,
    early_weights: bool = False,
    max_stages: int = 16,
    early_release: bool = False,
    valid_inter: Optional[int] = None,
    prefetch_ptr: int = 0,
    prefetch_bytes: int = 0,
) -> None:
    """Launch FC1 (``w1`` given) or FC2 (``w2`` given) on the current stream (inputs not validated).
    ``early_release`` / ``valid_inter``: see :class:`W4A8MoeKernel`.

    ``w1`` uint8 ``[E, 2 * inter, hidden / 2]`` / ``w2`` ``[E, hidden, inter / 2]`` (or dense
    ``[E, hidden, valid_inter / 2]`` for packed UINT8 TMA lean FC2) with their interleaved UE8M0
    scales; ``x`` E4M3 ``[tokens, hidden]`` + ``x_sf`` uint8 ``[tokens, hidden / 32]`` (FC1's
    input, gathered through ``p2t``); ``h`` E4M3 ``[perm rows, valid_inter]`` + ``h_sf``
    ``[perm rows, ceil4(valid_inter / 32)]`` (FC1's output, FC2's input); ``y`` BF16
    ``[perm rows, hidden]`` (FC2's output). ``workspace``: :func:`workspace_bytes` zeroed bytes
    (kept zero by every launch). ``max_tiles`` bounds ``num_tiles[0]``. ``p2t`` holds the token
    of each permuted row."""
    fc1 = w1 is not None
    assert fc1 != (w2 is not None), "one GEMM per launch"
    w, w_sf = (w1, w1_sf) if fc1 else (w2, w2_sf)
    num_experts = w.shape[0]
    if fc1:
        inter, hidden = w.shape[1] // 2, 2 * w.shape[2]
        w_stride_bytes = w.shape[2]
    else:
        hidden = w.shape[1]
        w_stride_bytes = w.shape[2]
        inter = max(2 * w_stride_bytes, w_sf.shape[2] * SF_VEC)
    v_inter = int(inter if valid_inter is None else valid_inter)
    fast_fc2_on = w4a8_fast_fc2_enabled()
    kt_128 = (hidden if fc1 else (v_inter + KBLK - 1)) // KBLK
    sms = num_sms()
    pdl_cores_legacy = w4a8_pdl_coresident_enabled()
    latetma_on = w4a8_pdl_latetma_enabled()
    packed_enabled = w4a8_packed_tma_enabled()
    dual_tma_enabled = w4a8_dual_tma_enabled()
    # Zero-staging hardware 16U4_ALIGN16B dual-TMA (+32B overlapped SW128 descriptors) activates
    # for dense lean FC2 weights [E, hidden, 96] at n_tile <= 16 when enabled, eliminating both
    # 25% dead HBM3e padding and all software staging warps / sA_mma SMEM overhead.
    use_dual_tma_fc2 = (
        not fc1
        and packed_enabled
        and dual_tma_enabled
        and fast_fc2_on
        and v_inter == 192
        and w_stride_bytes == v_inter // 2
        and int(n_tile) <= _FAST_FC2_BSTAT_MAX_N_TILE
    )
    use_packed_lean_fc2 = (
        not fc1
        and packed_enabled
        and not use_dual_tma_fc2
        and v_inter == 192
        and w_stride_bytes == v_inter // 2
    )
    rank3_fast = packed_enabled and not use_packed_lean_fc2 and not use_dual_tma_fc2
    use_asym_pdl = (
        not pdl_cores_legacy
        and latetma_on
        and fast_fc2_on
        and int(n_tile) <= _PDL_LATETMA_MAX_N_TILE
        and int(max_tiles) <= _PDL_LATETMA_MAX_TILES
        and (bool(early_release) if fc1 else bool(early_weights))
    )
    use_fc2_two_cta_per_sm = (
        not fc1
        and not use_asym_pdl
        and fast_fc2_on
        and int(n_tile) <= _FAST_FC2_BSTAT_MAX_N_TILE
        and kt_128 <= _FAST_FC2_BSTAT_MAX_KT
        and (int(n_tile) == 16 or int(max_tiles) >= 192)
    )
    dual_tma_ev0_normal = False
    if use_dual_tma_fc2:
        a_mma_stages = 2
        pack_swizzle_128b = False
        pack_l2_promo: Optional[int] = None
        stg_warps = 2
        fc1_epi_shfl: Optional[bool] = False
        wait_mode = 1
        if int(n_tile) <= _PDL_LATETMA_MAX_N_TILE and int(max_tiles) <= _PDL_LATETMA_MAX_TILES:
            # 55 KiB CTA (S=3, double-buffered sB, 1-slot sSFB): 4 CTAs/SM (g=608, 4x56=224 <= 228 KiB,
            # preserving finalize PDL overlap) and 1:1 co-resident with 168 KiB FC1 S=9 (169+56=225 <= 228 KiB).
            eff_max_stages = min(int(max_stages), 3)
            double_buf_b = True
            grid = _PDL_LATETMA_FC2_GRID_MULT * sms
            smem_carveout: Optional[int] = _PDL_CARVEOUT_PERCENT
        elif int(n_tile) <= _PDL_LATETMA_MAX_N_TILE:
            # Larger tile bounds (e.g. M=32): 72 KiB CTA (S=4, double-buffered sB, 3 CTAs/SM g=456,
            # 3x73=219 <= 228 KiB) with EVICT_NORMAL on d0 so d1's +32B overlap stays L2-resident.
            eff_max_stages = min(int(max_stages), 4)
            double_buf_b = True
            dual_tma_ev0_normal = True
            grid = 3 * sms
            smem_carveout = _PDL_CARVEOUT_PERCENT
        else:
            # n_tile=16: 72 KiB CTA (S=4, 1-slot sB, 1-slot sSFB) -> 3 CTAs/SM (g=456, 3x73=219 <= 228 KiB).
            eff_max_stages = min(int(max_stages), 4)
            double_buf_b = False
            grid = 3 * sms
            smem_carveout = _PDL_CARVEOUT_PERCENT
    elif use_packed_lean_fc2:
        a_mma_stages = 2
        pack_swizzle_128b = False
        pack_l2_promo = 128
        stg_warps = 2
        wait_mode = 1
        fc1_epi_shfl = False
        if int(n_tile) <= _PDL_LATETMA_MAX_N_TILE and (use_asym_pdl or int(max_tiles) >= 192):
            # 74 KiB CTA (S=3, M_A=2, compact 512 B sSFB): 3 CTAs/SM = 225 <= 228 KiB (3 KiB free
            # for finalize PDL overlap) and 1:1 co-resident with 150 KiB FC1 S=8.
            eff_max_stages = min(int(max_stages), 3)
            double_buf_b = False
            grid = 3 * sms
            smem_carveout = _PDL_CARVEOUT_PERCENT
        elif use_fc2_two_cta_per_sm:
            eff_max_stages = min(int(max_stages), 4)
            double_buf_b = True
            grid = 2 * sms
            smem_carveout = _PDL_CARVEOUT_PERCENT
        else:
            eff_max_stages = int(max_stages)
            double_buf_b = True
            grid = sms
            smem_carveout = _PDL_CARVEOUT_PERCENT if use_asym_pdl else None
    else:
        a_mma_stages = 2
        pack_swizzle_128b = False
        pack_l2_promo = None
        stg_warps = 2
        double_buf_b = False
        fc1_epi_shfl = False
        wait_mode = 3 if rank3_fast else 0
        if use_asym_pdl:
            eff_max_stages = min(
                int(max_stages), _PDL_LATETMA_FC1_STAGES if fc1 else _PDL_LATETMA_FC2_STAGES
            )
        elif use_fc2_two_cta_per_sm:
            eff_max_stages = min(int(max_stages), _PDL_FC2_BSTAT_MAX_STAGES)
        else:
            eff_max_stages = int(max_stages)
        if not fc1 and use_asym_pdl:
            grid = _PDL_LATETMA_FC2_GRID_MULT * sms
        elif use_fc2_two_cta_per_sm:
            grid = 2 * sms
        else:
            grid = sms
        smem_carveout = _PDL_CARVEOUT_PERCENT if use_asym_pdl else None
    use_fc1_streamk = (
        fc1
        and w4a8_fc1_streamk_enabled()
        and int(n_tile) <= _FC1_STREAMK_MAX_N_TILE
        and kt_128 > 1
        and int(max_tiles) * (2 * v_inter // MMA_M) > sms
    )
    if fc1:
        const_grid = sms if (use_fc1_streamk or use_asym_pdl) else 0
    else:
        const_grid = (
            grid if (fast_fc2_on and (latetma_on or use_packed_lean_fc2 or use_dual_tma_fc2)) else 0
        )
    tma_release_rem = _PDL_LATETMA_TMA_REL_REM if (fc1 and use_asym_pdl) else -1
    compiled = _compiled(int(n_tile), int(inter), int(hidden), fc1, float(gate_cap), float(linear_cap),
                         bool(early_weights), eff_max_stages, bool(early_release), v_inter,
                         pdl_cores_legacy, fast_fc2_on, use_fc1_streamk, const_grid,
                         tma_release_rem, smem_carveout, use_packed_lean_fc2, a_mma_stages,
                         pack_swizzle_128b, pack_l2_promo, double_buf_b, fc1_epi_shfl,
                         w_stride_bytes if use_packed_lean_fc2 else None, stg_warps, wait_mode,
                         rank3_fast, use_dual_tma_fc2, dual_tma_ev0_normal,
                         0 if fc1 else sms)  # fmt: skip
    assert const_grid == 0 or grid == const_grid, (grid, const_grid)
    lay = workspace_layout(int(max_tiles), int(inter), int(hidden), int(n_tile), sms, v_inter)
    ws_bytes = workspace.numel() * workspace.element_size()
    assert ws_bytes >= lay["bytes"]
    ws_base = workspace.data_ptr()
    # Place 128B-padded per-CTA flags at the fixed end of the workspace (invariant across max_tiles
    # and n_tile on a shared buffer) and scratch partial accumulators immediately below them.
    flag_bytes = sms * 128
    ws_flag_addr = ws_base + ((ws_bytes - flag_bytes) // 128) * 128
    ws_parts_addr = ws_flag_addr - sms * int(n_tile) * MMA_M * 4
    pf_ptr = 0 if fc1 else int(prefetch_ptr)
    pf_bytes = (
        0 if (fc1 or pf_ptr == 0 or (pf_ptr & 15) != 0) else (max(0, int(prefetch_bytes)) & ~15)
    )
    if pf_bytes == 0:
        pf_ptr = 0
    compiled(
        _fp4_ptr(w),
        _sf_ptr(w_sf),
        Int64(w.data_ptr()),
        Int64(w_sf.data_ptr()),
        Int32(num_experts),
        Int64(x.data_ptr() if x is not None else 0),
        Int64(x_sf.data_ptr() if x_sf is not None else 0),
        Int64(h.data_ptr()),
        Int64(h_sf.data_ptr()),
        Int64(y.data_ptr() if y is not None else 0),
        Int64(ws_flag_addr),
        Int64(ws_parts_addr),
        _i32_arg(tile_expert),
        _i32_arg(tile_limit),
        _i32_arg(p2t),
        _i32_arg(num_tiles),
        Int32(grid),
        Int64(pf_ptr),
        Int32(pf_bytes),
        cuda.CUstream(torch.cuda.current_stream(w.device).cuda_stream),
    )


__all__ = [
    "ENV_W4A8_DUAL_TMA",
    "ENV_W4A8_FAST_FC2",
    "ENV_W4A8_FC1_STREAMK",
    "ENV_W4A8_L2_PREFETCH_MB",
    "ENV_W4A8_PACKED_TMA",
    "ENV_W4A8_PDL_CORESIDENT",
    "ENV_W4A8_PDL_LATETMA",
    "HIDDEN",
    "KBLK",
    "MMA_M",
    "SUPPORTED_N_TILES",
    "W4A8MoeKernel",
    "num_sms",
    "run_w4a8_moe",
    "w4a8_dual_tma_enabled",
    "w4a8_fast_fc2_enabled",
    "w4a8_fc1_streamk_enabled",
    "w4a8_l2_prefetch_bytes",
    "w4a8_l2_prefetch_mb",
    "w4a8_packed_tma_enabled",
    "w4a8_pdl_coresident_enabled",
    "w4a8_pdl_latetma_enabled",
    "workspace_bytes",
    "workspace_layout",
]
