# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 Pro routed experts: NVFP4 (A4W4) unpadded low-M grouped GEMMs in CuTe DSL (SM103).

NVFP4 expert weights (packed E2M1 x E4M3FN per 16) times NVFP4 activations (packed E2M1 x E4M3FN
per 16) in native ``tcgen05.mma.kind::mxf4nvf4.block_scale.block16`` (K = 64 per instruction),
FP32 accumulation in tensor memory, with zero U4->U8 unpack in shared memory. Weights are the
MMA's A operand (128 output rows per tile) and routed tokens its B operand (``n_tile`` in
``(8, 16, 32, 64)``), so low-M decode / verify steps stream every weight byte once without wasting
MMA rows on padding tokens.

FC1 and FC2 share one kernel class (one GEMM per launch) with adaptive K-stage width
(``select_kblk`` picks 256 -> ``SWIZZLE_128B`` / 4 MMAs per stage when ``k_phys`` is divisible and
either ``k_lean`` is divisible or ``k_lean < k_phys`` with ``tail_kp`` MMA masking on the final
K-tile, else 128 -> ``SWIZZLE_64B`` / 2 MMAs, else 64 -> ``SWIZZLE_32B`` / 1 MMA):

* FC1 (``K = hidden = 3584`` -> ``kblk = 256``, 14 K-tiles, 8 pipeline stages for ``n_tile <= 8``
  or ``inter_lean <= 192`` and 6 stages for ``inter_lean >= 384, n_tile >= 16`` or PDL co-resident
  Stream-K, compile-time ``const_grid = num_sms()``, four 32x4x4 SF atoms = 2048 B):
  ``acc = W13[e] @ x[rows of tile]^T``, scaled by ``fc1_alpha[e]``, followed by capped SiTU
  ``beta * tanh(lin / beta) * alpha * tanh(gate / alpha) * sigmoid(gate)`` and NVFP4 group-16
  requantization (global scale ``fc1_output_scale[e]``), stored as compact permuted rows
  ``h [perm_rows, inter_lean / 2]`` (packed E2M1) + ``h_sf [perm_rows, inter_lean / 16]``
  (linear E4M3FN). When ``zero_out`` is provided, FC1's epilogue warps zero the output tensor
  in parallel before the first accumulator barrier so FC2 can finalize directly into it.
  When ``streamk_fc1=True`` is active (``n_tile <= 8``, or ``n_tile == 16`` with
  ``inter_lean <= 192`` or ``inter_lean == 384``), FC1 uses a persistent hybrid
  2-way Stream-K-first + round-robin data-parallel-last schedule: the partial tail wave plus one
  full wave splits at most 2-way across consecutive CTAs ``(bid, bid + 1)`` using lock-free
  L2-coherent ``st.release.gpu`` / ``ld.relaxed.gpu`` self-rearming 128B-padded per-CTA flags
  (zero atomics, zero ``CCTL.IVALL``) ahead of the remaining round-robin DP waves, while capping
  FC1 to 6 stages with a 100% (228 KiB) SMEM carveout and releasing dependent FC2 from the TMA
  warp at the final ``4`` (``n_tile <= 8``) or ``6`` (``n_tile == 16``) K-tiles so FC1 and FC2
  co-reside per SM under PDL. At TP8 with 16 token columns the contributing CTA computes
  the lower K prefix. The owner resumes from that FP32 accumulator in TMEM.
  At 24 rows on TP8 EP1 each CTA instead accumulates the complete K dimension in
  that same order, with eight pipeline stages and round-robin output tiles.
  For the TP8/EP2 eight-row verify grid, a CTA can own both fragments of its tiles.
  Two passes through seven stages feed the same 120-way arithmetic partition, with
  the split results added in FP32 after the TMEM loads. FC2 can launch with 7 or 10 K-tiles left.
  When ``split_k=2`` is active (``n_tile <= 8`` with even K-tiles), work units partition into
  7-K-tile halves with interior pairs coalesced to full 14-K-tile tiles and boundary halves merged
  in an L2-resident FP32 partial buffer via lock-free per-warp ``atom.release.gpu.global.xor.b32``
  toggles and L2-coherent ``ld.relaxed.gpu.global.f32`` loads.
  When weights are physically zero-padded (``inter_padded > inter_lean``, e.g. ``inter_lean = 192``
  inside ``inter_padded = 256`` under ``TP16xEP1``), only the active ``2 * inter_lean / 128``
  M-tiles (rows ``0..2*inter_lean-1``) are loaded and computed.
* FC2 (``kblk = 256, kt = 1, tail_kp = 3`` for padded ``192/256`` with lean 1xM-tile B-stationary
  activation reuse; zero-staging dual-TMA ``SWIZZLE_64B + SWIZZLE_32B`` + 1D bulk ``1536 B`` SF
  for dense 96 B/row ``w2`` ``[E, hidden, 96]`` on ``inter_lean = 192, n_tile <= 16`` with compact
  1-slot ``sSFB`` and ``S = 3, 4 CTAs/SM``; ``kblk = 128, kt = 3`` for ``384``, with all three
  B slices stationary at ``n_tile in (8, 16)`` and two full-width TMA weight buffers; ``kblk = 256,
  kt = 3`` for ``768``):
  ``acc = W2[e] @ h[rows of tile]^T``, scaled by ``fc2_alpha[e]``. When dense 96 B/row ``w2`` is
  supplied on ``inter_lean = 192, n_tile <= 16, fuse_finalize = False``, TMA loads ``[64, 128]``
  (``SWIZZLE_64B``, ``EVICT_FIRST``, ``L2::none``) and ``[32, 128]`` (``SWIZZLE_32B``,
  ``EVICT_FIRST``, ``L2::none``) directly alongside 1D bulk ``1536 B`` reads from unmodified
  ``w2_sf`` (zero staging warps, ``44/46 KiB`` SMEM, fitting ``1 FC1 (127/133 KiB) + 2 FC2`` in
  ``228 KiB`` on both ``n_tile = 8`` and ``n_tile = 16``). When padded ``w2`` has ``tail_kp < nkp``
  (such as ``inter_lean = 192, inter_padded = 256``), TMA loads full 16 KiB ``SWIZZLE_128B`` weight
  tiles while token gather loads only the active ``tail_kp * 32`` bytes / ``tail_kp * 4`` scales
  and the MMA loop issues only ``tail_kp`` instructions so padded weight and scale tails never
  enter the accumulator. Both FC1 and FC2 use compact ``SharedStorage`` (1024B-aligned tensor
  buffers first, barriers last, omitting epilogue staging when ``fuse_finalize=False``).
  With ``fuse_finalize=False``, stores BF16 permuted rows ``y [perm_rows, hidden]``; with
  ``fuse_finalize=True``, multiplies each BF16 expert row by its routing weight in FP32 and
  reduces directly into ``out [M, hidden]`` via 128-bit FP32 L2 reductions (``red.global.add.v4.f32``)
  and a self-rearming per-(token, m-tile) last-arriver BF16 writeback (with a direct-store fast
  path when a token has only one local expert on this rank).

Weights are read in place from ``K31TepNvfp4RoutedExperts`` (``fc1_weight``
``[E, 2 * inter_padded, hidden / 2]``, ``fc2_weight`` ``[E, hidden, inter_padded / 2]``, and their
128x4-interleaved E4M3FN scales); the epilogues undo the gated-activation interleave and 32-row
epilogue-tile shuffle.

Warp roles: warps 0-3 epilogue (one TMEM lane group each), warp 4 MMA + TMEM allocation, warp 5
weight + weight-scale TMA, warps 6..6+gather_warps-1 token + token-scale ``cp.async`` gather.
"""

from __future__ import annotations

import functools
import os
from typing import Dict, NamedTuple, Optional, Set, Tuple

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
#: Maximum K extent of one pipeline stage (four K=64 MMAs, 128 B/row, SWIZZLE_128B).
KBLK_FC1 = 256
#: Minimum K extent of one FC2 pipeline stage (one K=64 MMA, 32 B/row, SWIZZLE_32B; exact for 192).
KBLK_FC2 = 64
#: Supported K-stage extents ordered widest-first.
SUPPORTED_KBLKS = (256, 128, 64)
#: NVFP4 scale-factor block size (elements per E4M3FN scale).
SF_VEC = 16
#: Bytes of one 32x4x4 scale-factor atom (128 rows x 4 E4M3FN scales).
SF_ATOM_BYTES = 512
#: Kimi K3.1 routed-expert latent width and top-k count.
HIDDEN = 3584
TOP_K = 16
#: Token tiles (UMMA N) supported by the 1-CTA NVFP4 grouped GEMM.
SUPPORTED_N_TILES = (8, 16, 32, 64)

_EPI_WARPS = 4
_MMA_WARP = 4
_TMA_WARP = 5
#: First token-gather warp; a tile of ``n_tile`` rows uses ``max(1, n_tile // 32)`` gather warps.
_GATHER_WARP = 6
#: Named barrier of the four epilogue warps.
_EPI_BAR = 1
#: L2 eviction hint for streamed expert weights (CacheHintSm90::EVICT_FIRST).
_EVICT_FIRST = 0x12F0000000000000
#: Dense 96 B/row dual-TMA FC2 geometry and co-resident schedule (inter_lean=192, n_tile<=16).
_DENSE_W2_INTER_LEAN = 192
_DENSE_W2_ROW_BYTES = 96
_DENSE_W2_MAX_N_TILE = 16
_DENSE_W2_STAGES = 3
_DENSE_W2_GRID_MULT = 4
#: Chunk size in bytes for ``cp.async.bulk.prefetch.L2.global`` inside FC2.
_PREFETCH_CHUNK_BYTES = 16384
_PREFETCH_CHUNK_SHIFT = _PREFETCH_CHUNK_BYTES.bit_length() - 1
#: Accumulator token columns loaded per TMEM epilogue chunk.
_EPI_CHUNK = 8
#: Maximum pipeline stages for FC1 at n_tile <= 8 or inter_lean <= 192.
_MAX_FC1_STAGES = 8
#: Maximum pipeline stages for wide-intermediate FC1 (inter_lean >= 384, n_tile >= 16).
_MAX_FC1_WIDE_STAGES = 6
#: Dynamic SMEM cap for lean kt=1 B-stationary FC2 (fits 2 CTAs/SM in 228 KiB SMEM).
_FC2_BSTAT_SMEM_CAP = 88 * 1024
#: Dynamic SMEM cap for low-M (n_tile <= 16) multi-kt FC2 (fits 2 CTAs/SM in 228 KiB SMEM).
_FC2_PDL_SMEM_CAP = 90 * 1024
#: CTA grid multiplier for FC2 specializations that fit 2 CTAs/SM (dsmem <= 90 KiB).
_FC2_GRID_MULT = 2
#: Asymmetric 228 KiB PDL co-resident TP16 (inter_lean <= 192) B-stationary FC2 (stages, grid_mult):
#: n_tile <= 8 fits 1 FC1 (128 KiB) + 2 FC2 (2x44 KiB) <= 228 KiB (4 CTAs/SM = 608 CTAs);
#: n_tile == 16 fits 1 FC1 (134 KiB) + 1 FC2 (64 KiB) and 3x FC2 <= 228 KiB (3 CTAs/SM = 456 CTAs).
_FC2_ASYM_N8_STAGES = 2
_FC2_ASYM_N8_GRID_MULT = 4
_FC2_ASYM_N16_STAGES = 3
_FC2_ASYM_N16_GRID_MULT = 3
#: TP8 FC2 keeps both complete activation tiles in SMEM and streams K=128 weight slices.
_TP8_INTER = 384
_FC2_TP8_A_STAGES = 6
_FC2_TP8_GRID_MULT = 3
#: Maximum weight pipeline stages in B-stationary FC2 shared memory.
_MAX_BSTAT_A_STAGES = 12
#: Preferred shared-memory carveout percentage when an explicit SMEM carveout is requested.
_PDL_CARVEOUT_PERCENT = 100
#: Maximum token tile width for explicit SMEM carveout (0 leaves SMEM/L1 at hardware default).
_PDL_CARVEOUT_MAX_N_TILE = 0
#: Opt-out environment flag enabling persistent hybrid 2-way Stream-K-first + round-robin DP-last FC1.
ENV_NVFP4_FC1_STREAMK = "TRTLLM_K31_NVFP4_FC1_STREAMK"
#: Maximum token tile width for persistent hybrid Stream-K FC1 on narrow intermediates (inter <= 192).
_FC1_STREAMK_MAX_N_TILE = 16
#: Maximum token tile width for persistent hybrid Stream-K FC1 on wide intermediates (inter > 192).
_FC1_STREAMK_WIDE_INTER_MAX_N_TILE = 8
#: Maximum ``inter_lean`` width eligible for ``n_tile == 16`` co-resident Stream-K FC1.
_FC1_STREAMK_NARROW_INTER_MAX = 192
#: Single-full-wave tail remainder limit below which FC1 activates Stream-K instead of relying on
#: wave-2 HBM saturation and FC1->FC2 PDL early-weights overlap.
_FC1_STREAMK_TAIL_REM_MAX = 48
#: Multi-full-wave tail remainder limit below which FC1 activates Stream-K.
_FC1_STREAMK_MULTI_REM_MAX = 128
#: Pipeline stage cap for PDL co-resident Stream-K FC1 so FC1 + FC2 share 228 KiB SMEM per SM.
_FC1_STREAMK_CORESIDENT_STAGES = 6
#: Remaining TMA K-tiles at which co-resident Stream-K FC1 releases dependent FC2 under PDL.
_FC1_STREAMK_TMA_REL_N8 = 4
_FC1_STREAMK_TMA_REL_N16 = 6
#: Byte stride of each 128B-padded per-CTA Stream-K completion flag.
_FC1_STREAMK_FLAG_STRIDE = 128

_SK_WAIT_LABEL_ID = [0]
_MBAR_WAIT_LABEL_ID = [0]
_FC1_STREAMK_WORKSPACES: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}

_CacheKey = Tuple[
    int,
    int,
    int,
    int,
    bool,
    float,
    float,
    bool,
    int,
    bool,
    bool,
    int,
    bool,
    int,
    bool,
    bool,
    bool,
    bool,
]
_COMPILED_KEYS: Set[_CacheKey] = set()
_COMPILED_GRID_MULT: Dict[_CacheKey, int] = {}


def select_kblk(k_lean: int, k_phys: int) -> int:
    """Widest stage K extent in ``(256, 128, 64)`` dividing ``k_phys`` (and ``k_lean`` when
    unpadded; when ``k_lean < k_phys`` with ``k_lean % 64 == 0``, wider ``k_phys``-aligned stages
    are selected and masked to ``tail_kp`` MMAs on the final K-tile)."""
    if k_lean <= 0 or k_phys < k_lean or k_lean % KBLK_FC2 != 0 or k_phys % KBLK_FC2 != 0:
        raise ValueError(f"K extent ({k_lean}, {k_phys}) must be divisible by {KBLK_FC2}")
    for kblk in SUPPORTED_KBLKS:
        if k_phys % kblk == 0 and (k_lean % kblk == 0 or k_lean < k_phys):
            return kblk
    raise ValueError(f"K extent ({k_lean}, {k_phys}) must be divisible by {KBLK_FC2}")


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
    _asm(
        None,
        [_i32(dst, loc, ip), _i64(src, loc, ip)],
        "cp.async.ca.shared.global.L2::128B [$0], [$1], 16;",
        "r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_4(dst, src, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(dst, loc, ip), _i64(src, loc, ip)],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_4_l2(dst, src, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(dst, loc, ip), _i64(src, loc, ip)],
        "cp.async.ca.shared.global.L2::128B [$0], [$1], 4;",
        "r,l",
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
        (
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes."
            "L2::cache_hint [$0], [$1], $2, [$3], $4;"
        ),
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
def _mbarrier_try_wait_cta(mbar_ptr, phase, *, loc=None, ip=None):
    _MBAR_WAIT_LABEL_ID[0] += 1
    label = f"NVFP4_CTA_TRYWAIT_{_MBAR_WAIT_LABEL_ID[0]}"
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
def _shfl_xor_i32_mask(v, mask, member_mask, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i32(v, loc, ip), _i32(mask, loc, ip), _i32(member_mask, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, $3;",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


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
def _mul_rn_f32(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_e4m3_lo(v, *, loc=None, ip=None):
    """Single non-negative FP32 value converted to an E4M3FN byte (RN, satfinite) in bits 0..7."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(v, loc, ip)],
            "{\n.reg .b16 h;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h, 0f00000000, $1;\n"
            "cvt.u32.u16 $0, h;\n"
            "and.b32 $0, $0, 255;\n}",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )


def _e4m3_byte_to_f32(byte: Int32) -> Float32:
    """Exact ``static_cast<float>(__nv_fp8_e4m3)`` for a non-negative finite E4M3FN byte."""
    exp = (byte >> Int32(3)) & Int32(15)
    man = byte & Int32(7)
    normal = ((exp + Int32(120)) << Int32(23)) | (man << Int32(20))
    # Exponent field 0 (subnormal): man * 2^-9, exact in FP32 (2^-9 = 0x3B000000).
    sub = Float32(man) * Int32(0x3B000000).bitcast(Float32)
    return Float32(cutlass.select_(exp == Int32(0), sub, normal.bitcast(Float32)))


def _nvfp4_scale(
    amax: Float32, sf_scale: Float32, sf_scale_inv: Float32, rcp6: Float32
) -> Tuple[Int32, Float32]:
    """``(e4m3_sf_byte, quant_mul)`` for a 16-element NVFP4 block, matching ``fp4_quantize``."""
    sf_val = _mul_rn_f32(sf_scale, _mul_rn_f32(amax, rcp6))
    sf_byte = _cvt_e4m3_lo(sf_val)
    sf_f32 = _e4m3_byte_to_f32(sf_byte)
    out_scale = Float32(
        cutlass.select_(
            sf_byte != Int32(0),
            _rcp_approx(_mul_rn_f32(sf_f32, sf_scale_inv)),
            Float32(0.0),
        )
    )
    return sf_byte, out_scale


@dsl_user_op
def _e2m1x4(v0, v1, v2, v3, *, loc=None, ip=None):
    """Four FP32 values packed as E2M1 nibbles in bits 0..15 (``v0`` in bits 0..3)."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(v0, loc, ip), _f32(v1, loc, ip), _f32(v2, loc, ip), _f32(v3, loc, ip)],
            "{\n.reg .b8 b0, b1;\n.reg .b16 w;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n"
            "mov.b16 w, {b0, b1};\n"
            "cvt.u32.u16 $0, w;\n}",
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
def _lds_v2(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_i32(addr, loc, ip)],
        "ld.shared.v2.b32 {$0, $1}, [$2];",
        "=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _sts_b32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(v, loc, ip)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_s32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_i32(addr, loc, ip)], "ld.shared.s32 $0, [$1];", "=r,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _ldg_s32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_i64(addr, loc, ip)], "ld.global.nc.s32 $0, [$1];", "=r,l", loc=loc, ip=ip)
    )


@dsl_user_op
def _ldg_bf16_as_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip)],
            "{\n.reg .u16 h;\n.reg .b32 b;\n"
            "ld.global.nc.u16 h, [$1];\n"
            "cvt.u32.u16 b, h;\n"
            "shl.b32 b, b, 16;\n"
            "mov.b32 $0, b;\n}",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lo_f32(v, *, loc=None, ip=None):
    """Low BF16 half of a packed 32-bit word as FP32."""
    return Float32(
        _asm(
            T.f32(),
            [_i32(v, loc, ip)],
            "{\n.reg .b32 b;\nshl.b32 b, $1, 16;\nmov.b32 $0, b;\n}",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _hi_f32(v, *, loc=None, ip=None):
    """High BF16 half of a packed 32-bit word as FP32."""
    return Float32(
        _asm(
            T.f32(),
            [_i32(v, loc, ip)],
            "{\n.reg .b32 b;\nand.b32 b, $1, 0xFFFF0000;\nmov.b32 $0, b;\n}",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _red_f32x4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [
            _i64(addr, loc, ip),
            _f32(a, loc, ip),
            _f32(b, loc, ip),
            _f32(c, loc, ip),
            _f32(d, loc, ip),
        ],
        "red.relaxed.gpu.global.add.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_release_gpu_u32(addr, v, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip), _i32(v, loc, ip)],
            "atom.release.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atom_xor_release_gpu_u32(addr, v, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip), _i32(v, loc, ip)],
            "atom.acq_rel.gpu.global.xor.b32 $0, [$1], $2;",
            "=r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.gpu;", "", loc=loc, ip=ip)


@dsl_user_op
def _ldg_relaxed_gpu_f32(addr, *, loc=None, ip=None):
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
def _stg_relaxed_gpu_f32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _f32(v, loc, ip)],
        "st.relaxed.gpu.global.f32 [$0], $1;",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_relaxed_gpu_v4_f32(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_i64(addr, loc, ip)],
        "ld.relaxed.gpu.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _stg_relaxed_gpu_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [
            _i64(addr, loc, ip),
            _i32(a, loc, ip),
            _i32(b, loc, ip),
            _i32(c, loc, ip),
            _i32(d, loc, ip),
        ],
        "st.relaxed.gpu.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_relaxed_gpu_u32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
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
    """Spin on L2-coherent ``ld.acquire.gpu.global.u32`` until ``*addr == expected``, then reset
    ``*addr = 0``. Paired with producer ``st.release.gpu`` and consumer ``bar.sync`` +
    ``ld.relaxed.gpu`` partial loads."""
    _SK_WAIT_LABEL_ID[0] += 1
    label = f"NVFP4_SK_WAIT_{_SK_WAIT_LABEL_ID[0]}"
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


def nvfp4_fc1_streamk_enabled() -> bool:
    """Whether ``TRTLLM_K31_NVFP4_FC1_STREAMK`` enables persistent hybrid Stream-K FC1."""
    val = os.environ.get(ENV_NVFP4_FC1_STREAMK, "1").strip().lower()
    return val in ("1", "true", "yes", "on")


def _device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device()) if device.type == "cuda" else -1


def get_fc1_streamk_workspace(
    device: torch.device, num_ctas: int, n_tile: int = _FC1_STREAMK_MAX_N_TILE
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Return the persistent per-CTA ``(parts_f32, flags_i32)`` Stream-K FC1 workspace on
    ``device``, or ``None`` if unsupported or capture prevents first allocation."""
    if device.type != "cuda" or num_ctas <= 0 or n_tile <= 0 or n_tile > _FC1_STREAMK_MAX_N_TILE:
        return None
    key = (_device_index(device), int(num_ctas))
    ws = _FC1_STREAMK_WORKSPACES.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        parts_f32 = torch.zeros(
            (int(num_ctas), _FC1_STREAMK_MAX_N_TILE, MMA_M),
            dtype=torch.float32,
            device=device,
        )
        flags_i32 = torch.zeros(
            (int(num_ctas), _FC1_STREAMK_FLAG_STRIDE // 4),
            dtype=torch.int32,
            device=device,
        )
        ws = (parts_f32, flags_i32)
        _FC1_STREAMK_WORKSPACES[key] = ws
    return ws


def has_fc1_streamk_workspace(
    device: torch.device, num_ctas: int, n_tile: int = _FC1_STREAMK_MAX_N_TILE
) -> bool:
    """Whether the persistent Stream-K FC1 workspace for ``(device, num_ctas)`` is allocated."""
    if device.type != "cuda" or num_ctas <= 0 or n_tile <= 0 or n_tile > _FC1_STREAMK_MAX_N_TILE:
        return False
    return (_device_index(device), int(num_ctas)) in _FC1_STREAMK_WORKSPACES


def _streamk_regime_for(inter_lean: int, n_tile: int) -> bool:
    """Whether ``(inter_lean, n_tile)`` supports co-resident hybrid Stream-K FC1 + FC2 in 228 KiB."""
    nt = int(n_tile)
    if nt <= _FC1_STREAMK_WIDE_INTER_MAX_N_TILE:
        return True
    return nt <= _FC1_STREAMK_MAX_N_TILE and (
        inter_lean <= _FC1_STREAMK_NARROW_INTER_MAX or inter_lean == _TP8_INTER
    )


def _effective_streamk_fc1(
    fc1: bool, streamk_fc1: bool, split_k: int, inter_lean: int, n_tile: int, hidden: int
) -> bool:
    """Resolve whether persistent hybrid 2-way Stream-K FC1 is active."""
    if (
        not fc1
        or not streamk_fc1
        or int(split_k) != 1
        or not _streamk_regime_for(inter_lean, n_tile)
    ):
        return False
    kblk = select_kblk(int(hidden), int(hidden))
    kt = (int(hidden) + kblk - 1) // kblk
    tail_kp = (int(hidden) - (kt - 1) * kblk) // KBLK_FC2
    return kt > 1 and tail_kp == kblk // KBLK_FC2


def _effective_pdl_coresident(
    fc1: bool,
    pdl_coresident: bool,
    early_weights: bool,
    early_release: bool,
    streamk_fc1: bool,
    inter_lean: int,
    n_tile: int,
) -> bool:
    """Resolve whether SM103 228 KiB FC1+FC2 PDL co-residency is active for this specialization."""
    if fc1:
        return bool(streamk_fc1) and bool(early_release)
    return bool(pdl_coresident) and bool(early_weights) and _streamk_regime_for(inter_lean, n_tile)


def _effective_dense_w2(
    fc1: bool,
    dense_w2: bool,
    inter_lean: int,
    n_tile: int,
    fuse_finalize: bool,
) -> bool:
    """Resolve whether zero-staging dual-TMA dense 96 B/row FC2 is active."""
    return (
        (not fc1)
        and bool(dense_w2)
        and int(inter_lean) == _DENSE_W2_INTER_LEAN
        and int(n_tile) <= _DENSE_W2_MAX_N_TILE
        and not bool(fuse_finalize)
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


def _launch_supports_carveout() -> bool:
    """Whether this CuTe DSL version's ``LaunchConfig`` accepts ``preferred_smem_carveout``."""
    try:
        from cutlass.base_dsl.dsl import BaseDSL

        return "preferred_smem_carveout" in BaseDSL.LaunchConfig.__dataclass_fields__
    except (ImportError, AttributeError):
        return False


_SUPPORTS_LAUNCH_CARVEOUT = _launch_supports_carveout()


def _effective_split_k(fc1: bool, split_k: int, n_tile: int, hidden: int) -> int:
    """Resolve effective FC1 split-K factor (2 only when even K-tiles >= 2 and ``n_tile <= 8``)."""
    sk = int(split_k)
    assert sk in (1, 2), f"unsupported split_k={split_k}"
    if not fc1 or sk != 2 or int(n_tile) > _EPI_CHUNK:
        return 1
    kblk = select_kblk(int(hidden), int(hidden))
    kt = (int(hidden) + kblk - 1) // kblk
    return 2 if (kt >= 2 and kt % 2 == 0) else 1


def _set_cu_kernel_carveout(kernel, carveout: int, device) -> bool:
    """Apply ``CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT`` to one ``CUkernel``."""
    attr = cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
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

    Runs once immediately after ``cute.compile(...)`` (never during CUDA graph capture) when an
    explicit carveout is requested. Returns the number of kernels updated, or 0 if ``carveout`` is
    ``None`` or no live CUDA runtime handle is available.
    """
    if carveout is None or not torch.cuda.is_available():
        return 0
    if torch.cuda.is_current_stream_capturing():
        return 0
    err, device = cuda.cuCtxGetDevice()
    if err != cuda.CUresult.CUDA_SUCCESS:
        device = cuda.CUdevice(torch.cuda.current_device())
    updated = 0
    libraries = []
    if hasattr(compiled, "library"):
        try:
            libraries.append(compiled.library)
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
                    if kern is not None and _set_cu_kernel_carveout(kern, int(carveout), device):
                        updated += 1
                return updated
    for raw_lib in libraries:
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
    return updated


def _resolve_prefetch_tail_ctas(
    fc1: bool,
    prefetch_tail_ctas: Optional[int],
    const_grid: int,
    grid_mult: int,
) -> int:
    """Number of tail-wave CTAs (one per SM) that issue in-kernel next-layer L2 prefetch."""
    if fc1:
        return 0
    if prefetch_tail_ctas is not None:
        return max(1, int(prefetch_tail_ctas))
    if const_grid > 0:
        return max(1, int(const_grid) // max(1, int(grid_mult)))
    return 152


class Nvfp4MoeKernel:
    """SM103 1-CTA NVFP4 (A4W4) grouped GEMM for Kimi K3.1 routed experts: FC1 (dequant + SiTU +
    NVFP4 group-16 requant, with optional coalesced 2-way split-K) or FC2 (dequant + BF16 permuted
    rows or fused FP32 finalize).

    FC1 uses one CTA per SM with round-robin output tiles and optional two-way Stream-K.
    FC2 assigns contiguous output tiles to each CTA. Its stationary paths retain the activation
    in shared memory and its scales in TMEM across the CTA's output tiles for each expert tile.
    ``inter_lean`` is the active per-rank intermediate width (e.g. 192, 384, 768) while
    ``inter_padded`` is the physical weight stride (e.g. 256 when ``inter_lean == 192``); TMA
    descriptors carry ``inter_padded`` strides while FC1 visits only active M-tiles and FC2 masks
    final-K-tile MMA and token-gather work to ``tail_kp`` active K=64 sub-blocks.
    """

    def __init__(
        self,
        n_tile: int,
        inter_lean: int,
        inter_padded: Optional[int] = None,
        hidden: int = HIDDEN,
        fc1: bool = True,
        gate_cap: float = 4.0,
        linear_cap: float = 25.0,
        early_weights: bool = False,
        max_stages: int = 16,
        early_release: bool = False,
        smem_capacity: Optional[int] = None,
        fuse_finalize: bool = False,
        split_k: int = 1,
        streamk_fc1: bool = False,
        const_grid: int = 0,
        pdl_coresident: bool = False,
        dense_w2: bool = False,
        prefetch_tail_ctas: Optional[int] = None,
    ):
        inter_padded = inter_lean if inter_padded is None else inter_padded
        assert n_tile in SUPPORTED_N_TILES, n_tile
        assert inter_lean > 0 and inter_padded >= inter_lean, (inter_lean, inter_padded)
        assert (
            (2 * inter_lean) % MMA_M == 0
            and (2 * inter_padded) % MMA_M == 0
            and inter_lean % KBLK_FC2 == 0
            and inter_padded % KBLK_FC2 == 0
            and hidden % MMA_M == 0
            and hidden % KBLK_FC2 == 0
        ), (inter_lean, inter_padded, hidden)
        self.n_tile = n_tile
        self.inter_lean = inter_lean
        self.inter_padded = inter_padded
        self.hidden = hidden
        self.fc1 = fc1
        self.publish_history = False
        self.frontload_fc2 = False
        self.gate_cap = float(gate_cap)
        self.linear_cap = float(linear_cap)
        self.early_weights = early_weights and not fc1
        self.early_release = early_release and not self.early_weights
        self.fuse_finalize = bool(fuse_finalize) and not fc1
        self.split_k = _effective_split_k(fc1, split_k, n_tile, hidden)
        self.streamk_fc1 = _effective_streamk_fc1(
            fc1, streamk_fc1, self.split_k, inter_lean, n_tile, hidden
        )
        self.ordered_streamk = self.streamk_fc1 and inter_lean == _TP8_INTER and n_tile == 16
        self.round_robin = bool(fc1) and self.split_k == 1 and not self.streamk_fc1
        self.const_grid = max(0, int(const_grid))
        self.pdl_coresident = _effective_pdl_coresident(
            fc1,
            pdl_coresident,
            self.early_weights,
            self.early_release,
            self.streamk_fc1,
            inter_lean,
            n_tile,
        )
        self.tma_release_rem = (
            (_FC1_STREAMK_TMA_REL_N8 if n_tile <= 8 else _FC1_STREAMK_TMA_REL_N16)
            if (fc1 and self.pdl_coresident)
            else -1
        )
        self.dense_w2 = _effective_dense_w2(fc1, dense_w2, inter_lean, n_tile, self.fuse_finalize)
        self.compact_sfb = self.dense_w2
        self.local_streamk = False
        if self.dense_w2:
            self.sf_mt_atoms = inter_padded // (SF_VEC * 4)
            assert self.sf_mt_atoms in (3, 4), self.sf_mt_atoms
            self.preferred_smem_carveout = _PDL_CARVEOUT_PERCENT
            self.kblk = _DENSE_W2_INTER_LEAN
            self.nkp = 3
            self.sf_atoms_per_stage = 3
            self.sf_stage_bytes = 3 * SF_ATOM_BYTES
            self.sf_tmem_cols = 12
            self.mt = hidden // MMA_M
            self.kt = 1
            self.kt_half = 1
            self.tail_kp = 3
            self._gather_chunks_per_row = 6
            self.phys_m = hidden
            self.phys_k = _DENSE_W2_INTER_LEAN
            self.mma_tiler_64 = (MMA_M, n_tile, 128)
            self.mma_tiler_32 = (MMA_M, n_tile, 64)
            self.mma_tiler = self.mma_tiler_32
            self.a_stage_bytes = MMA_M * _DENSE_W2_ROW_BYTES
            self.b_stage_bytes = n_tile * _DENSE_W2_ROW_BYTES
            self.gather_warps = 1
            self.threads = 32 * (_GATHER_WARP + self.gather_warps)
            self.epi_n = min(n_tile, _EPI_CHUNK)
            self.epi_floats = 1
            self.m_group = 1
            self.mt_units = self.mt
            self.acc_slots = 2
            self.acc_cols = 2 * n_tile
            self.b_stationary = True
            self.num_stages = max(2, min(max_stages, _DENSE_W2_STAGES))
            self.num_a_stages = self.num_stages
            self.num_b_stages = 2
            self.sfb_slots = 1
            self.grid_mult = _DENSE_W2_GRID_MULT
            self.prefetch_tail_ctas = _resolve_prefetch_tail_ctas(
                fc1, prefetch_tail_ctas, self.const_grid, self.grid_mult
            )
            # TMEM cols: acc_cols + 16 (SFA 3x4=12, 16-col aligned SFB start) + 12 -> 64 cols.
            cols = self.acc_cols + 16 + 12
            self.tmem_cols = 32
            while self.tmem_cols < cols:
                self.tmem_cols *= 2
            self.tx_bytes = 12288 + 1536
            return

        self.preferred_smem_carveout = (
            _PDL_CARVEOUT_PERCENT
            if (self.pdl_coresident or n_tile <= _PDL_CARVEOUT_MAX_N_TILE)
            else None
        )
        k_lean = hidden if fc1 else inter_lean
        k_phys = hidden if fc1 else inter_padded
        self.kblk = select_kblk(k_lean, k_phys)
        self.nkp = self.kblk // KBLK_FC2
        self.sf_atoms_per_stage = self.kblk // (SF_VEC * 4)
        self.sf_stage_bytes = self.sf_atoms_per_stage * SF_ATOM_BYTES
        self.sf_tmem_cols = 4 * self.sf_atoms_per_stage
        self.mt = (2 * inter_lean if fc1 else hidden) // MMA_M
        self.kt = (k_lean + self.kblk - 1) // self.kblk
        self.kt_half = self.kt // 2 if self.split_k == 2 else self.kt
        self.tail_kp = (k_lean - (self.kt - 1) * self.kblk) // KBLK_FC2
        self._gather_chunks_per_row = self.tail_kp * 2 if self.kt == 1 else (self.kblk // 2) // 16
        self.phys_m = 2 * inter_padded if fc1 else hidden
        self.phys_k = k_phys
        self.mma_tiler = (MMA_M, n_tile, self.kblk)
        self.a_stage_bytes = MMA_M * self.kblk // 2
        self.b_stage_bytes = n_tile * self.kblk // 2
        stage = self.a_stage_bytes + self.b_stage_bytes + 2 * self.sf_stage_bytes
        self.gather_warps = max(1, n_tile // 32)
        self.threads = 32 * (_GATHER_WARP + self.gather_warps)
        self.epi_n = min(n_tile, _EPI_CHUNK)
        # Only fused-finalize FC2 stages epilogue rows in SMEM; FC1 and unfused FC2 shuffle
        # directly within each warp with zero SMEM staging and zero CTA barriers.
        self.epi_floats = self.epi_n * MMA_M // 2 if self.fuse_finalize else 1
        cap = _smem_capacity() if smem_capacity is None else smem_capacity
        # SharedStorage headroom for stage selection across padded and fused-finalize layouts.
        if self.fuse_finalize:
            overhead = 4608 if (self.kblk < 256 and n_tile < 16) else 4096
        else:
            overhead = 2048
        self.m_group = 1
        self.mt_units = self.mt
        self.local_streamk = (
            self.streamk_fc1
            and self.pdl_coresident
            and self.const_grid == 120
            and n_tile == 8
            and inter_lean == inter_padded == _TP8_INTER
            and hidden == HIDDEN
            and self.kt == 14
            and self.mt == 6
            and max_stages >= 7
            and cap - overhead >= 7 * stage
        )
        if self.local_streamk:
            self.tma_release_rem = 10
        # Two ping-pong slots, with a second FP32 accumulator for each split tile.
        self.acc_slots = 4 if self.local_streamk else 2
        self.acc_cols = self.acc_slots * n_tile
        tp8_bstat = not fc1 and inter_lean == inter_padded == _TP8_INTER and n_tile in (8, 16)
        b_k_tiles = self.kt if tp8_bstat else 1
        cols = self.acc_cols + (1 + b_k_tiles) * self.sf_tmem_cols
        b_stat_b_bytes = 2 * b_k_tiles * (self.b_stage_bytes + self.sf_stage_bytes)
        b_stat_a_stage = self.a_stage_bytes + self.sf_stage_bytes
        b_stat_cap = min(cap, _FC2_BSTAT_SMEM_CAP)
        self.b_stationary = (
            (not fc1)
            and (self.kt == 1 or tp8_bstat)
            and (cols <= 512)
            and (b_stat_cap - overhead - b_stat_b_bytes >= 2 * b_stat_a_stage)
        )
        self.a_k_slices = 1
        if self.b_stationary:
            bstat_max = min(_MAX_BSTAT_A_STAGES, max_stages)
            if (
                self.pdl_coresident
                and not self.fuse_finalize
                and inter_lean <= _FC1_STREAMK_NARROW_INTER_MAX
                and n_tile <= 16
            ):
                bstat_max = min(
                    bstat_max, _FC2_ASYM_N8_STAGES if n_tile <= 8 else _FC2_ASYM_N16_STAGES
                )
            if tp8_bstat:
                bstat_max = min(bstat_max, _FC2_TP8_A_STAGES)
            self.num_a_stages = max(
                2,
                min(
                    bstat_max,
                    (b_stat_cap - overhead - b_stat_b_bytes) // b_stat_a_stage,
                ),
            )
            # A full-width weight buffer contains the three consecutive swizzled K=128 slices.
            if tp8_bstat and self.num_a_stages >= self.kt:
                self.a_k_slices = self.kt
                self.num_a_stages -= self.num_a_stages % self.kt
            self.num_stages = self.num_a_stages
            self.num_b_stages = 2 * b_k_tiles
        else:
            self.num_a_stages = 0
            if fc1:
                if self.pdl_coresident:
                    fc1_cap = 7 if self.local_streamk else _FC1_STREAMK_CORESIDENT_STAGES
                else:
                    fc1_cap = (
                        _MAX_FC1_STAGES
                        if (
                            n_tile <= 8
                            or inter_lean <= 192
                            or (
                                self.round_robin
                                and n_tile == 16
                                and inter_lean == _TP8_INTER
                                and max_stages == _MAX_FC1_STAGES
                            )
                        )
                        else _MAX_FC1_WIDE_STAGES
                    )
                stage_cap = min(max_stages, fc1_cap)
                eff_cap = cap
            else:
                stage_cap = max_stages
                eff_cap = min(cap, _FC2_PDL_SMEM_CAP) if n_tile <= 16 else cap
            self.num_stages = max(2, min(stage_cap, (eff_cap - overhead) // stage))
            self.num_b_stages = self.num_stages
        self.a_groups = self.num_stages // self.a_k_slices
        self.weight_tiler = (MMA_M, n_tile, self.kblk * self.a_k_slices)
        self.sfb_slots = self.num_b_stages
        self.grid_mult = _grid_mult_for(
            fc1,
            n_tile,
            inter_lean,
            inter_padded,
            pdl_coresident=self.pdl_coresident,
            fuse_finalize=self.fuse_finalize,
            b_stationary=self.b_stationary,
        )
        self.prefetch_tail_ctas = _resolve_prefetch_tail_ctas(
            fc1, prefetch_tail_ctas, self.const_grid, self.grid_mult
        )
        self.tmem_cols = 32
        while self.tmem_cols < cols:
            self.tmem_cols *= 2

    # ------------------------------------------------------------------ host
    def estimated_smem_bytes(self) -> int:
        """Exact dynamic shared-memory footprint (bytes, 1024B-aligned) of this specialization."""

        def _align(off: int, align: int) -> int:
            return (off + align - 1) // align * align

        off = 0
        if self.dense_w2:
            S = self.num_stages
            off = _align(off, 1024) + S * MMA_M * 64
            off = _align(off, 1024) + S * MMA_M * 32
            off = _align(off, 1024) + 2 * self.n_tile * 64
            off = _align(off, 256) + 2 * self.n_tile * 32
            off = _align(off, 128) + S * 3 * SF_ATOM_BYTES
            off = _align(off, 128) + self.sfb_slots * 3 * SF_ATOM_BYTES
            bar_i64 = 2 * S + 4 + 1 + 4 + 2
            off = _align(off, 8) + bar_i64 * 8 + 4
            return _align(off, 1024)

        S_a = self.num_stages
        S_b = self.num_b_stages
        M_a = self.a_groups
        M_b = 2 if self.b_stationary else 1
        off = _align(off, 1024) + S_a * self.a_stage_bytes
        off = _align(off, 1024) + S_b * self.b_stage_bytes
        off = _align(off, 128) + S_a * self.sf_stage_bytes
        off = _align(off, 128) + S_b * self.sf_stage_bytes
        if self.fuse_finalize:
            off = _align(off, 16) + self.epi_floats * 4
            off = _align(off, 16) + self.n_tile * 4
            off = _align(off, 16) + self.n_tile * 4
            off = _align(off, 16) + self.n_tile * 4
        bar_i64 = 2 * M_a + 2 * M_b + 4 + 2 + int(self.ordered_streamk)
        off = _align(off, 8) + bar_i64 * 8 + 4
        return _align(off, 1024)

    def _make_shared_storage(self, a_layout, b_layout, sfa_layout, sfb_layout):
        """Compact SharedStorage: 1024B-aligned tensors first, optional fuse tail, barriers last."""
        M_a = self.a_groups
        M_b = 2 if self.b_stationary else 1
        fields = {
            "sA": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float4E2M1FN, cute.cosize(a_layout.outer)], 1024
            ],
            "sB": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float4E2M1FN, cute.cosize(b_layout.outer)], 1024
            ],
            "sSFA": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sfa_layout)], 128
            ],
            "sSFB": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sfb_layout)], 128
            ],
        }
        if self.fuse_finalize:
            meta_n = self.n_tile
            fields["sEpi"] = cute.struct.Align[cute.struct.MemRange[Float32, self.epi_floats], 16]
            fields["sTok"] = cute.struct.Align[cute.struct.MemRange[Int32, meta_n], 16]
            fields["sWgt"] = cute.struct.Align[cute.struct.MemRange[Float32, meta_n], 16]
            fields["sCnt"] = cute.struct.Align[cute.struct.MemRange[Int32, meta_n], 16]
        fields["full"] = cute.struct.MemRange[cutlass.Int64, M_a]
        fields["empty"] = cute.struct.MemRange[cutlass.Int64, M_a]
        fields["b_full"] = cute.struct.MemRange[cutlass.Int64, M_b]
        fields["b_empty"] = cute.struct.MemRange[cutlass.Int64, M_b]
        fields["acc_full"] = cute.struct.MemRange[cutlass.Int64, 2]
        fields["acc_empty"] = cute.struct.MemRange[cutlass.Int64, 2]
        fields["tmem_ready"] = cutlass.Int64
        fields["tmem_free"] = cutlass.Int64
        if self.ordered_streamk:
            fields["acc_seeded"] = cutlass.Int64
        fields["tmem_holding_buf"] = cutlass.Int32
        return cute.struct(type("SharedStorage", (), {"__annotations__": fields}))

    def _make_shared_storage_dense(
        self, a64_layout, a32_layout, b64_layout, b32_layout, sfa_layout, sfb_layout
    ):
        """Compact SharedStorage for zero-staging dual-TMA dense 96 B/row FC2 (1-slot sSFB)."""
        S = self.num_stages
        fields = {
            "sA64": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float4E2M1FN, cute.cosize(a64_layout.outer)], 1024
            ],
            "sA32": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float4E2M1FN, cute.cosize(a32_layout.outer)], 1024
            ],
            "sB64": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float4E2M1FN, cute.cosize(b64_layout.outer)], 1024
            ],
            "sB32": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float4E2M1FN, cute.cosize(b32_layout.outer)], 256
            ],
            "sSFA": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sfa_layout)], 128
            ],
            "sSFB": cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sfb_layout)], 128
            ],
            "full": cute.struct.MemRange[cutlass.Int64, S],
            "empty": cute.struct.MemRange[cutlass.Int64, S],
            "b_full": cute.struct.MemRange[cutlass.Int64, 2],
            "b_empty": cute.struct.MemRange[cutlass.Int64, 2],
            "sfb_empty": cute.struct.MemRange[cutlass.Int64, 1],
            "acc_full": cute.struct.MemRange[cutlass.Int64, 2],
            "acc_empty": cute.struct.MemRange[cutlass.Int64, 2],
            "tmem_ready": cutlass.Int64,
            "tmem_free": cutlass.Int64,
            "tmem_holding_buf": cutlass.Int32,
        }
        return cute.struct(type("SharedStorageDense", (), {"__annotations__": fields}))

    def _a_tensors(
        self, tiled_mma, a_layout, sfa_layout, cl, w_ptr, w_sf_ptr, m_phys, k_phys, num_experts
    ):
        a = cute.make_tensor(
            w_ptr, cute.make_ordered_layout((m_phys, k_phys, num_experts), order=(1, 0, 2))
        )
        sfa = cute.make_tensor(w_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a.shape, SF_VEC))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_one, self.weight_tiler, tiled_mma, cl.shape
        )
        tma_sfa, tSFA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, sfa, sfa_one, self.weight_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int16
        )
        return tma_a, tA, tma_sfa, tSFA

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        w_sf_ptr: cute.Pointer,
        w_addr: Int64,
        w_sf_addr: Int64,
        num_experts: Int32,
        alpha: cute.Tensor,
        out_scale: cute.Tensor,
        x_addr: Int64,
        x_sf_addr: Int64,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        topk_ids_addr: Int64,
        topk_weights_addr: Int64,
        acc_f32_addr: Int64,
        cnt_addr: Int64,
        local_offset: Int32,
        local_num: Int32,
        out_vec4s: Int32,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        p2t: cute.Tensor,
        num_tiles: cute.Tensor,
        grid_ctas: Int32,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
        route_history: Int64,
        stream: cuda.CUstream,
    ):
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN,
            cutlass.Float4E2M1FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E4M3FN,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (MMA_M, self.n_tile),
        )
        if cutlass.const_expr(self.dense_w2):
            S = self.num_stages
            a64_layout = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler_64, cutlass.Float4E2M1FN, S
            )
            a32_layout = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler_32, cutlass.Float4E2M1FN, S
            )
            b64_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler_64, cutlass.Float4E2M1FN, 2
            )
            b32_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler_32, cutlass.Float4E2M1FN, 2
            )
            sfa_layout = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler_32, SF_VEC, S * 3
            )
            sfb_layout = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler_32, SF_VEC, 3
            )
            tma_a64 = cuda_exp.create_tensor_map_tiled(
                global_address=w_addr,
                dtype=cutlass.Uint8,
                global_dims=[_DENSE_W2_ROW_BYTES, Int64(num_experts) * Int64(self.hidden)],
                global_strides=[_DENSE_W2_ROW_BYTES // 16],
                box_dims=[64, MMA_M],
                swizzle=cuda_exp.TensorMapSwizzle.s64b,
                l2_promotion=cuda_exp.TensorMapL2Promotion.none,
            )
            tma_a32 = cuda_exp.create_tensor_map_tiled(
                global_address=w_addr,
                dtype=cutlass.Uint8,
                global_dims=[_DENSE_W2_ROW_BYTES, Int64(num_experts) * Int64(self.hidden)],
                global_strides=[_DENSE_W2_ROW_BYTES // 16],
                box_dims=[32, MMA_M],
                swizzle=cuda_exp.TensorMapSwizzle.s32b,
                l2_promotion=cuda_exp.TensorMapL2Promotion.none,
            )
            self.shared_storage = self._make_shared_storage_dense(
                a64_layout, a32_layout, b64_layout, b32_layout, sfa_layout, sfb_layout
            )
            kernel_call = self.kernel_dual_tma(
                tiled_mma,
                tma_a64,
                tma_a32,
                w_sf_addr,
                alpha,
                h_addr,
                h_sf_addr,
                y_addr,
                tile_expert,
                tile_limit,
                num_tiles,
                prefetch_ptr,
                prefetch_bytes,
                a64_layout,
                a32_layout,
                b64_layout,
                b32_layout,
                sfa_layout,
                sfb_layout,
            )
        else:
            S_a = self.num_stages
            S_b = self.num_b_stages
            a_layout = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, cutlass.Float4E2M1FN, S_a
            )
            b_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, cutlass.Float4E2M1FN, S_b
            )
            sfa_layout = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler, SF_VEC, S_a
            )
            sfb_layout = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler, SF_VEC, S_b
            )
            cl = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
            dma_a, dma_sfa = a_layout, sfa_layout
            if cutlass.const_expr(self.a_k_slices > 1):
                dma_a = sm100_utils.make_smem_layout_a(
                    tiled_mma, self.weight_tiler, cutlass.Float4E2M1FN, self.a_groups
                )
                dma_sfa = blockscaled_utils.make_smem_layout_sfa(
                    tiled_mma, self.weight_tiler, SF_VEC, self.a_groups
                )
            tma_a, tA, tma_sfa, tSFA = self._a_tensors(
                tiled_mma,
                dma_a,
                dma_sfa,
                cl,
                w_ptr,
                w_sf_ptr,
                self.phys_m,
                self.phys_k,
                num_experts,
            )
            a_one = cute.slice_(dma_a, (None, None, None, 0))
            sfa_one = cute.slice_(dma_sfa, (None, None, None, 0))
            self.tx_bytes = cute.size_in_bytes(cutlass.Float4E2M1FN, a_one) + cute.size_in_bytes(
                cutlass.Float8E4M3FN, sfa_one
            )
            self.shared_storage = self._make_shared_storage(
                a_layout, b_layout, sfa_layout, sfb_layout
            )
            kernel_call = self.kernel(
                tiled_mma,
                tma_a,
                tA,
                tma_sfa,
                tSFA,
                alpha,
                out_scale,
                x_addr,
                x_sf_addr,
                h_addr,
                h_sf_addr,
                y_addr,
                topk_ids_addr,
                topk_weights_addr,
                acc_f32_addr,
                cnt_addr,
                local_offset,
                local_num,
                out_vec4s,
                tile_expert,
                tile_limit,
                p2t,
                num_tiles,
                prefetch_ptr,
                prefetch_bytes,
                route_history,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
                dma_a,
                dma_sfa,
                cl,
            )
        if cutlass.const_expr(self.local_streamk):
            # The logical grid describes only the arithmetic cuts.
            grid_ctas = Int32(142)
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
    def _prefetch_l2_range(
        self,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
        idx0: Int32,
        stride: Int32,
    ):
        """Issue 16 KiB ``cp.async.bulk.prefetch.L2.global`` chunks for one tail-wave CTA."""
        n_chunks = (prefetch_bytes + Int32(_PREFETCH_CHUNK_BYTES - 1)) >> Int32(
            _PREFETCH_CHUNK_SHIFT
        )
        idx = idx0
        while idx < n_chunks:
            off = idx << Int32(_PREFETCH_CHUNK_SHIFT)
            sz = (
                cutlass.min(prefetch_bytes - off, Int32(_PREFETCH_CHUNK_BYTES)) >> Int32(4)
            ) << Int32(4)
            if sz > Int32(0):
                with cute.arch.elect_one():
                    _prefetch_l2(prefetch_ptr + Int64(off), sz)
            idx = idx + stride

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
            self._prefetch_l2_range(prefetch_ptr, prefetch_bytes, bid - start_cta, tail_w)

    # ------------------------------------------------------------------ device (dense dual-TMA FC2)
    @cute.kernel
    def kernel_dual_tma(
        self,
        tiled_mma: cute.TiledMma,
        tma_a64: cutlass.GridConstant[cuda_exp.TensorMap],
        tma_a32: cutlass.GridConstant[cuda_exp.TensorMap],
        w_sf_addr: Int64,
        alpha: cute.Tensor,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        num_tiles: cute.Tensor,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
        a64_layout: cute.ComposedLayout,
        a32_layout: cute.ComposedLayout,
        b64_layout: cute.ComposedLayout,
        b32_layout: cute.ComposedLayout,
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
        p64 = tma_a64.get_ptr()
        p32 = tma_a32.get_ptr()
        if warp == _TMA_WARP:
            prims.prefetch_tensormap(p64)
            prims.prefetch_tensormap(p32)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(st.full.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(st.b_full.data_ptr() + i, 32)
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
                p64.toint(),
                p32.toint(),
                w_sf_addr,
                tile_expert,
                nt,
                bid,
                nctas,
                prefetch_ptr,
                prefetch_bytes,
            )
        elif warp == _GATHER_WARP:
            self._produce_tokens_dual_tma(st, h_addr, h_sf_addr, tile_limit, nt, bid, nctas)
        elif warp == _MMA_WARP:
            self._mma_dual_tma(
                st,
                tiled_mma,
                a64_layout,
                a32_layout,
                b64_layout,
                b32_layout,
                sfa_layout,
                sfb_layout,
                nt,
                bid,
                nctas,
            )
        elif warp < _EPI_WARPS:
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            self._epilogue_dual_tma(
                st, tiled_mma, tile_expert, tile_limit, alpha, y_addr, nt, bid, nctas, tidx
            )
        _griddepcontrol_launch_dependents()

    @cute.jit
    def _produce_weights_dual_tma(
        self,
        st,
        p64: Int64,
        p32: Int64,
        w_sf_addr: Int64,
        tile_expert,
        nt: Int32,
        bid: Int32,
        nctas: Int32,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
    ):
        u_start, u_end = self._cta_range(nt, bid, nctas)
        rem = u_end - u_start
        S = self.num_stages
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        stage = Int32(0)
        empty_phase = Int32(1)
        warmed = Int32(0)
        if rem > Int32(0):
            a64_base = st.sA64.data_ptr().toint()
            a32_base = st.sA32.data_ptr().toint()
            sfa_base = st.sSFA.data_ptr().toint()
            sf_mt_stride = self.sf_mt_atoms * SF_ATOM_BYTES
            c = u_start // Int32(self.mt)
            mi_u = u_start - c * Int32(self.mt)
            e = Int32(tile_expert[c])
            for i in cutlass.range(0, rem, 1, unroll=1):
                if warmed != Int32(0):
                    _mbarrier_try_wait_cta(empty + stage, empty_phase)
                row = e * Int32(self.hidden) + mi_u * Int32(MMA_M)
                sf_addr = w_sf_addr + (Int64(e) * Int64(self.mt) + Int64(mi_u)) * Int64(
                    sf_mt_stride
                )
                mbar = full + stage
                mbar_i = mbar.toint()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar, 8192 + 4096 + 1536)
                    _tma_load_2d_ptr(
                        a64_base + stage * Int32(8192),
                        p64,
                        Int32(0),
                        row,
                        mbar_i,
                        Int64(_EVICT_FIRST),
                    )
                    _tma_load_2d_ptr(
                        a32_base + stage * Int32(4096),
                        p32,
                        Int32(64),
                        row,
                        mbar_i,
                        Int64(_EVICT_FIRST),
                    )
                    _cp_async_bulk_1d_evict(
                        sfa_base + stage * Int32(1536),
                        sf_addr,
                        Int32(1536),
                        mbar_i,
                        Int64(_EVICT_FIRST),
                    )
                stage += Int32(1)
                if stage == Int32(S):
                    stage = Int32(0)
                    empty_phase ^= Int32(1)
                    warmed = Int32(1)
                mi_u += Int32(1)
                if mi_u == Int32(self.mt):
                    mi_u = Int32(0)
                    c += Int32(1)
                    if i + Int32(1) < rem:
                        e = Int32(tile_expert[c])
        if (prefetch_ptr != Int64(0)) & (prefetch_bytes > Int32(0)):
            _griddepcontrol_launch_dependents()
            workers = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
            tail_w = cutlass.min(workers, Int32(self.prefetch_tail_ctas))
            start_cta = workers - tail_w
            if bid >= start_cta:
                if rem > Int32(0):
                    last_stage = cutlass.select_(stage == Int32(0), Int32(S - 1), stage - Int32(1))
                    last_phase = cutlass.select_(
                        stage == Int32(0), empty_phase, empty_phase ^ Int32(1)
                    )
                    _mbarrier_try_wait_cta(empty + last_stage, last_phase)
                self._prefetch_l2_range(prefetch_ptr, prefetch_bytes, bid - start_cta, tail_w)

    @cute.jit
    def _produce_tokens_dual_tma(
        self,
        st,
        h_addr: Int64,
        h_sf_addr: Int64,
        tile_limit,
        nt: Int32,
        bid: Int32,
        nctas: Int32,
    ):
        """Gather [n_tile, 96 B] FP4 into SW64 + SW32 and [n_tile, 12 B] scales into 1-slot sSFB."""
        n_tile = self.n_tile
        cpl = (n_tile * 6 + 31) // 32
        lane = cute.arch.lane_idx()
        sfb_base = st.sSFB.data_ptr().toint()
        sb64_base = st.sB64.data_ptr().toint()
        sb32_base = st.sB32.data_ptr().toint()
        u_start, u_end = self._cta_range(nt, bid, nctas)
        rem = u_end - u_start
        c_first = Int32(0)
        c_last = Int32(-1)
        if rem > Int32(0):
            c_first = u_start // Int32(self.mt)
            c_last = (u_end - Int32(1)) // Int32(self.mt)
        if cutlass.const_expr(self.early_weights):
            _griddepcontrol_wait()
        if rem > Int32(0):
            b_full, b_empty = st.b_full.data_ptr(), st.b_empty.data_ptr()
            sfb_empty = st.sfb_empty.data_ptr()
            b_unit = Int32(0)
            b_empty_phase = Int32(1)
            b_warmed = Int32(0)
            sfb_empty_phase = Int32(1)
            sfb_warmed = Int32(0)
            for c_cur in cutlass.range(c_first, c_last + Int32(1), 1, unroll=1):
                row0 = c_cur * Int32(n_tile)
                lim = Int32(tile_limit[c_cur])
                if b_warmed != Int32(0):
                    _mbarrier_try_wait_cta(b_empty + b_unit, b_empty_phase)
                if sfb_warmed != Int32(0):
                    _mbarrier_try_wait_cta(sfb_empty, sfb_empty_phase)
                for i in cutlass.range_constexpr(cpl):
                    idx = lane + Int32(32 * i)
                    n = idx // Int32(6)
                    ch = idx % Int32(6)
                    p = row0 + n
                    if (n < Int32(n_tile)) & (p < lim):
                        src = h_addr + Int64(p) * Int64(96) + Int64(ch * Int32(16))
                        if ch < Int32(4):
                            sw_ch = ch ^ ((n >> Int32(1)) & Int32(3))
                            dst = (
                                sb64_base
                                + b_unit * Int32(n_tile * 64)
                                + n * Int32(64)
                                + sw_ch * Int32(16)
                            )
                            _cp_async_16(dst, src)
                        else:
                            ch32 = ch - Int32(4)
                            sw_ch = ch32 ^ ((n >> Int32(2)) & Int32(1))
                            dst = (
                                sb32_base
                                + b_unit * Int32(n_tile * 32)
                                + n * Int32(32)
                                + sw_ch * Int32(16)
                            )
                            _cp_async_16(dst, src)
                p_lane = row0 + lane
                if (lane < Int32(n_tile)) & (p_lane < lim):
                    sf_src = h_sf_addr + Int64(p_lane) * Int64(12)
                    sf_dst = sfb_base + lane * Int32(16)
                    for sa in cutlass.range_constexpr(3):
                        _cp_async_4_l2(sf_dst + Int32(sa * SF_ATOM_BYTES), sf_src + Int64(sa * 4))
                cute.arch.cp_async_mbarrier_arrive_noinc(b_full + b_unit)
                sfb_empty_phase ^= Int32(1)
                sfb_warmed = Int32(1)
                b_unit ^= Int32(1)
                if b_unit == Int32(0):
                    b_empty_phase ^= Int32(1)
                    b_warmed = Int32(1)

    @cute.jit
    def _mma_dual_tma(
        self,
        st,
        tiled_mma,
        a64_layout,
        a32_layout,
        b64_layout,
        b32_layout,
        sfa_layout,
        sfb_layout,
        nt: Int32,
        bid: Int32,
        nctas: Int32,
    ):
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        b_full, b_empty = st.b_full.data_ptr(), st.b_empty.data_ptr()
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C((MMA_M, self.n_tile))
        tAcc_base = cute.make_tensor(
            acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        )
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        sfb_one = cute.slice_(sfb_layout, (None, None, None, 0))
        sfa_tmem_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma, self.mma_tiler_32, SF_VEC, sfa_one
        )
        sfb_tmem_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma, self.mma_tiler_32, SF_VEC, sfb_one
        )
        sSFA = st.sSFA.get_tensor(sfa_layout)
        sSFB = st.sSFB.get_tensor(sfb_layout)
        tCtSFA_list = []
        s2t_sfa_list = []
        tCtSFB_list = []
        s2t_sfb_list = []
        for kp in cutlass.range_constexpr(3):
            ta = cute.make_tensor(
                cute.recast_ptr(acc_ptr + self.acc_cols + kp * 4, dtype=cutlass.Float8E4M3FN),
                sfa_tmem_layout,
            )
            tCtSFA_list.append(ta)
            s2t_sfa_list.append(_s2t_copy_and_partition(sSFA, ta))
            tb = cute.make_tensor(
                cute.recast_ptr(acc_ptr + self.acc_cols + 16 + kp * 4, dtype=cutlass.Float8E4M3FN),
                sfb_tmem_layout,
            )
            tCtSFB_list.append(tb)
            s2t_sfb_list.append(_s2t_copy_and_partition(sSFB, tb))

        tCrA64 = tiled_mma.make_fragment_A(
            st.sA64.get_tensor(a64_layout.outer, swizzle=a64_layout.inner)
        )
        tCrA32 = tiled_mma.make_fragment_A(
            st.sA32.get_tensor(a32_layout.outer, swizzle=a32_layout.inner)
        )
        tCrB64 = tiled_mma.make_fragment_B(
            st.sB64.get_tensor(b64_layout.outer, swizzle=b64_layout.inner)
        )
        tCrB32 = tiled_mma.make_fragment_B(
            st.sB32.get_tensor(b32_layout.outer, swizzle=b32_layout.inner)
        )

        u_start, u_end = self._cta_range(nt, bid, nctas)
        rem = u_end - u_start
        if rem > Int32(0):
            S = self.num_stages
            mi_u = u_start - (u_start // Int32(self.mt)) * Int32(self.mt)
            stage = Int32(0)
            phase = Int32(0)
            b_unit = Int32(0)
            b_phase = Int32(0)
            a = Int32(0)
            acc_empty_phase = Int32(1)
            acc_warmed = Int32(0)
            for i in cutlass.range(0, rem, 1, unroll=1):
                if acc_warmed != Int32(0):
                    _mbarrier_try_wait_cta(acc_empty + a, acc_empty_phase)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                is_first_of_c = (i == Int32(0)) | (mi_u == Int32(0))
                is_last_of_c = (i + Int32(1) == rem) | (mi_u + Int32(1) == Int32(self.mt))
                if is_first_of_c:
                    _mbarrier_try_wait_cta(b_full + b_unit, b_phase)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    for kp in cutlass.range_constexpr(3):
                        cute.copy(
                            s2t_sfb_list[kp][0],
                            s2t_sfb_list[kp][1][(None, None, None, None, Int32(kp))],
                            s2t_sfb_list[kp][2],
                        )
                    with cute.arch.elect_one():
                        tcgen05.commit(st.sfb_empty.data_ptr())
                tAcc = tAcc_base[(None, None, None, a)]
                _mbarrier_try_wait_cta(full + stage, phase)
                for kp in cutlass.range_constexpr(3):
                    cute.copy(
                        s2t_sfa_list[kp][0],
                        s2t_sfa_list[kp][1][(None, None, None, None, stage * Int32(3) + Int32(kp))],
                        s2t_sfa_list[kp][2],
                    )
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kp in cutlass.range_constexpr(2):
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA_list[kp][(None, None, 0)].iterator)
                    tiled_mma.set(tcgen05.Field.SFB, tCtSFB_list[kp][(None, None, 0)].iterator)
                    cute.gemm(
                        tiled_mma,
                        tAcc[(None, 0, 0)],
                        tCrA64[(None, 0, kp, stage)],
                        tCrB64[(None, 0, kp, b_unit)],
                        tAcc[(None, 0, 0)],
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                tiled_mma.set(tcgen05.Field.SFA, tCtSFA_list[2][(None, None, 0)].iterator)
                tiled_mma.set(tcgen05.Field.SFB, tCtSFB_list[2][(None, None, 0)].iterator)
                cute.gemm(
                    tiled_mma,
                    tAcc[(None, 0, 0)],
                    tCrA32[(None, 0, 0, stage)],
                    tCrB32[(None, 0, 0, b_unit)],
                    tAcc[(None, 0, 0)],
                )
                with cute.arch.elect_one():
                    tcgen05.commit(empty + stage)
                    if is_last_of_c:
                        tcgen05.commit(b_empty + b_unit)
                    tcgen05.commit(acc_full + a)
                stage += Int32(1)
                if stage == Int32(S):
                    stage = Int32(0)
                    phase ^= Int32(1)
                if is_last_of_c:
                    b_unit ^= Int32(1)
                    if b_unit == Int32(0):
                        b_phase ^= Int32(1)
                a ^= Int32(1)
                if a == Int32(0):
                    acc_empty_phase ^= Int32(1)
                    acc_warmed = Int32(1)
                mi_u += Int32(1)
                if mi_u == Int32(self.mt):
                    mi_u = Int32(0)
        _mbarrier_try_wait_cta(st.tmem_free, Int32(0))
        cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)

    @cute.jit
    def _epilogue_dual_tma(
        self,
        st,
        tiled_mma,
        tile_expert,
        tile_limit,
        alpha,
        y_addr: Int64,
        nt: Int32,
        bid: Int32,
        nctas: Int32,
        tidx,
    ):
        n_tile = self.n_tile
        epi_n = self.epi_n
        n_chunks = n_tile // epi_n
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        _mbarrier_try_wait_cta(st.tmem_ready, Int32(0))
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C((MMA_M, n_tile))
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
        warp = Int32(tidx) // Int32(32)
        lane = Int32(tidx) % Int32(32)

        u_start, u_end = self._cta_range(nt, bid, nctas)
        rem = u_end - u_start
        if rem > Int32(0):
            c = u_start // Int32(self.mt)
            mi_u = u_start - c * Int32(self.mt)
            a = Int32(0)
            acc_phase = Int32(0)
            e = Int32(0)
            alpha_e = Float32(0.0)
            row0 = Int32(0)
            lim = Int32(0)
            for i in cutlass.range(0, rem, 1, unroll=1):
                if (i == Int32(0)) | (mi_u == Int32(0)):
                    e = Int32(tile_expert[c])
                    alpha_e = Float32(alpha[e])
                    row0 = c * Int32(n_tile)
                    lim = Int32(tile_limit[c])
                _mbarrier_try_wait_cta(acc_full + a, acc_phase)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                if row0 < lim:
                    if cutlass.const_expr(n_chunks == 1):
                        cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0, a)], rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(acc_empty + a)
                        self._epi_fc2(rAcc, tTR_cAcc, alpha_e, y_addr, row0, lim, mi_u, warp, lane)
                    else:
                        for ch in cutlass.range(0, n_chunks, 1, unroll=1):
                            n0 = ch * Int32(epi_n)
                            if row0 + n0 < lim:
                                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc)
                                if (ch == Int32(n_chunks - 1)) | (row0 + n0 + Int32(epi_n) >= lim):
                                    cute.arch.fence_view_async_tmem_load()
                                    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                                    cute.arch.sync_warp()
                                    with cute.arch.elect_one():
                                        cute.arch.mbarrier_arrive(acc_empty + a)
                                else:
                                    cute.arch.fence_view_async_tmem_load()
                                self._epi_fc2(
                                    rAcc,
                                    tTR_cAcc,
                                    alpha_e,
                                    y_addr,
                                    row0 + n0,
                                    lim,
                                    mi_u,
                                    warp,
                                    lane,
                                )
                else:
                    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(acc_empty + a)
                a ^= Int32(1)
                if a == Int32(0):
                    acc_phase ^= Int32(1)
                mi_u += Int32(1)
                if mi_u == Int32(self.mt):
                    mi_u = Int32(0)
                    c += Int32(1)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(st.tmem_free)

    # ------------------------------------------------------------------ device
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_sfa: cute.CopyAtom,
        mSFA: cute.Tensor,
        alpha: cute.Tensor,
        out_scale: cute.Tensor,
        x_addr: Int64,
        x_sf_addr: Int64,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        topk_ids_addr: Int64,
        topk_weights_addr: Int64,
        acc_f32_addr: Int64,
        cnt_addr: Int64,
        local_offset: Int32,
        local_num: Int32,
        out_vec4s: Int32,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        p2t: cute.Tensor,
        num_tiles: cute.Tensor,
        prefetch_ptr: Int64,
        prefetch_bytes: Int32,
        route_history: Int64,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        dma_a: cute.ComposedLayout,
        dma_sfa: cute.Layout,
        cl: cute.Layout,
    ):
        M_a = self.a_groups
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
                    for i in cutlass.range_constexpr(M_a):
                        cute.arch.mbarrier_init(st.full.data_ptr() + i, 1)
                        cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                    for i in cutlass.range_constexpr(2):
                        cute.arch.mbarrier_init(st.b_full.data_ptr() + i, 32 * self.gather_warps)
                        cute.arch.mbarrier_init(st.b_empty.data_ptr() + i, 1)
                else:
                    for i in cutlass.range_constexpr(M_a):
                        cute.arch.mbarrier_init(st.full.data_ptr() + i, 1 + 32 * self.gather_warps)
                        cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(st.acc_full.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(st.acc_empty.data_ptr() + i, _EPI_WARPS)
                cute.arch.mbarrier_init(st.tmem_ready, 1)
                cute.arch.mbarrier_init(st.tmem_free, _EPI_WARPS)
                if cutlass.const_expr(self.ordered_streamk):
                    cute.arch.mbarrier_init(st.acc_seeded, _EPI_WARPS)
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
                dma_a,
                dma_sfa,
                cl,
                tile_expert,
                nt,
                bid,
                nctas,
                prefetch_ptr,
                prefetch_bytes,
            )
        elif warp >= _GATHER_WARP:
            self._produce_tokens(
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
            self._mma(st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt, bid, nctas)
        elif warp < _EPI_WARPS:
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            if cutlass.const_expr(self.publish_history):
                if (route_history != Int64(0)) & (tidx == 0) & (bid < Int32(128)):
                    # Missing tiles carry zero. Higher frequencies then lower local expert IDs sort first.
                    key = Int32(0)
                    if bid < nt:
                        eid = Int32(tile_expert[bid])
                        count = cutlass.max(
                            Int32(0), cutlass.min(Int32(8), Int32(tile_limit[bid]) - bid * 8)
                        )
                        if (eid >= 0) & (eid < 448) & (count > 0):
                            key = (count << 10) + (1023 - eid)
                    _st_release_gpu_u32(route_history + Int64(bid) * 4, key)
            self._epilogue(
                st,
                tiled_mma,
                tile_expert,
                tile_limit,
                p2t,
                alpha,
                out_scale,
                h_addr,
                h_sf_addr,
                y_addr,
                topk_ids_addr,
                topk_weights_addr,
                acc_f32_addr,
                cnt_addr,
                local_offset,
                local_num,
                out_vec4s,
                nt,
                bid,
                nctas,
                tidx,
            )
        if cutlass.const_expr(not self.early_release):
            _griddepcontrol_launch_dependents()

    @cute.jit
    def _cta_range(self, nt: Int32, bid: Int32, nctas: Int32):
        """Contiguous work-unit range ``[u_start, u_end)`` owned by CTA ``bid``."""
        total = nt * Int32(self.mt_units)
        if cutlass.const_expr(self.const_grid > 0):
            G = self.const_grid
            if cutlass.const_expr(self.frontload_fc2):
                # Assign the remainder to the first CTAs. For a full grid, move one tile per SM
                # from the last group to the first group, which starts loading weights beside FC1.
                tiles = total // Int32(G)
                rem = total - tiles * Int32(G)
                shift = cutlass.min(tiles, Int32(1))
                nxt = bid + Int32(1)
                u_start = bid * tiles + cutlass.min(bid, rem)
                u_end = nxt * tiles + cutlass.min(nxt, rem)
                u_start += shift * cutlass.min(cutlass.min(bid, Int32(G) - bid), Int32(G // 3))
                u_end += shift * cutlass.min(cutlass.min(nxt, Int32(G) - nxt), Int32(G // 3))
            else:
                u_start = (bid * total) // Int32(G)
                u_end = ((bid + Int32(1)) * total) // Int32(G)
        else:
            u_start = (bid * total) // nctas
            u_end = ((bid + Int32(1)) * total) // nctas
        return u_start, u_end

    @cute.jit
    def _cta_rr_rem(self, nt: Int32, bid: Int32, nctas: Int32):
        """Number of work units owned by CTA ``bid`` under round-robin ``u = bid + i * nctas``."""
        total = nt * Int32(self.mt_units)
        if cutlass.const_expr(self.const_grid > 0):
            G = self.const_grid
            return cutlass.select_(bid < total, (total - bid + Int32(G - 1)) // Int32(G), Int32(0))
        return cutlass.select_(bid < total, (total - bid + nctas - Int32(1)) // nctas, Int32(0))

    @cute.jit
    def _cta_k_slice(self, nt: Int32, bid: Int32, nctas: Int32):
        """Hybrid Stream-K-first / round-robin data-parallel-last partition for CTA ``bid``.

        Uses compile-time ``const_grid`` when set so grid divisions fold to multiplies. Every split
        unit spans at most two consecutive CTAs. In ordered mode the contributor's first unit
        produces the lower K prefix. The owner's last split unit can then resume that accumulator
        without either CTA waiting for a later unit on its peer.
        """
        total_u = nt * Int32(self.mt)
        if cutlass.const_expr(self.const_grid > 0):
            G = self.const_grid
            full_waves = total_u // Int32(G)
            rem_u = total_u - full_waves * Int32(G)
            sk_units = Int32(0)
            if rem_u > Int32(0):
                if full_waves >= Int32(2):
                    if rem_u < Int32(_FC1_STREAMK_MULTI_REM_MAX):
                        sk_units = Int32(G) + rem_u
                elif full_waves == Int32(1):
                    if rem_u < Int32(_FC1_STREAMK_TAIL_REM_MAX):
                        sk_units = total_u
            k_sk = sk_units * Int32(self.kt)
            base = k_sk // Int32(G)
            rem = k_sk - base * Int32(G)
        else:
            full_waves = total_u // nctas
            rem_u = total_u - full_waves * nctas
            sk_units = Int32(0)
            if rem_u > Int32(0):
                if full_waves >= Int32(2):
                    if rem_u < Int32(_FC1_STREAMK_MULTI_REM_MAX):
                        sk_units = nctas + rem_u
                elif full_waves == Int32(1):
                    if rem_u < Int32(_FC1_STREAMK_TAIL_REM_MAX):
                        sk_units = total_u
            k_sk = sk_units * Int32(self.kt)
            base = k_sk // nctas
            rem = k_sk - base * nctas
        k_begin = bid * base + cutlass.min(bid, rem)
        k_end = (bid + Int32(1)) * base + cutlass.min(bid + Int32(1), rem)
        return k_begin, k_end, sk_units

    @cute.jit
    def _streamk_plan(self, nt: Int32, bid: Int32, nctas: Int32):
        """Common K interval and whole-tile iterator for both producers, MMA and epilogue."""
        if cutlass.const_expr(self.local_streamk):
            k_rem, u_sk, k0_sk = Int32(0), Int32(0), Int32(0)
            tiles = nt * Int32(self.mt)
            width = Int32(142)
            # Two- and three-pass stripes divide the six M tiles per expert
            # exactly. Small cohorts still need enough independent TMA issuers.
            fit = cutlass.select_(tiles <= width * Int32(2), nt * Int32(3), nt * Int32(2))
            cohort = cutlass.min(width, cutlass.max(Int32(96), fit))
            # If a 120-CTA stripe is almost full, preserve its regular
            # assignment and only expand it to eliminate a pass.
            cohort = cutlass.select_(fit > Int32(120), width, cohort)
            keep = (fit >= Int32(108)) & (fit <= Int32(120))
            cohort = cutlass.select_(keep, Int32(120), cohort)
            g_step = cutlass.select_(tiles <= width, width, cohort)
            u_dp = bid
            end_u = cutlass.select_(bid < g_step, tiles, Int32(0))
        else:
            k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
            k_rem = k_end - k_begin
            end_u = nt * Int32(self.mt)
            u_sk = k_begin // Int32(self.kt)
            k0_sk = k_begin - u_sk * Int32(self.kt)
            u_dp = sk_units + bid
            g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
        return k_rem, u_sk, k0_sk, u_dp, end_u, g_step

    @cute.jit
    def _streamk_floor(self, n: Int32, d: Int32):
        """Exact floor(n / d) for 0 <= n < 14 * (120 + 19 * 6), 14 <= d <= 28."""
        # Q = 2**17. The linear seed uses the midpoint of the range of
        # d*(42-d), [392,441]. Two integer Newton steps yield ceil(Q/d)
        # after adding one for each possible d. Products fit signed int32.
        # With m = ceil(Q/d), 0 <= n*(m*d-Q) < 3276*28 < Q, so rounding
        # up the reciprocal cannot carry into the next quotient.
        seed = (Int32(42) - d) * Int32(315)
        t = (seed * (Int32(262144) - seed * d)) >> Int32(17)
        m = ((t * (Int32(262144) - t * d)) >> Int32(17)) + Int32(1)
        return (n * m) >> Int32(17)

    @cute.jit
    def _streamk_prefix_steps(self, nt: Int32, unit: Int32):
        """First strict interior endpoint in this unit of the logical 120-worker partition."""
        # Six M tiles per expert and 120 logical workers. A partial
        # wave joins one full wave in the same regimes as _cta_k_slice.
        tail = nt % Int32(20)
        stream = (tail != 0) & (
            ((nt > 20) & (nt < 40) & (tail * 6 < _FC1_STREAMK_TAIL_REM_MAX))
            | ((nt > 40) & (tail * 6 < _FC1_STREAMK_MULTI_REM_MAX))
        )
        end = Int32(14)
        if stream & (unit < Int32(120) + tail * Int32(6)):
            # B(i) = i*q + min(i,r). To the right of B(r), subtract r before
            # taking the residue. Both strides are >= 14, so at most one cut fits.
            length = (Int32(120) + tail * Int32(6)) * Int32(14)
            q = length // Int32(120)
            r = length - q * Int32(120)
            x = unit * Int32(14)
            front = x < r * (q + Int32(1))
            width = q + cutlass.select_(front, Int32(1), Int32(0))
            local = cutlass.select_(front, x, x - r)
            next_cut = (self._streamk_floor(local, width) + Int32(1)) * width
            end = cutlass.min(Int32(14), next_cut - local)
        return end

    @cute.jit
    def _cta_splitk_range(self, nt: Int32, bid: Int32, nctas: Int32):
        """Coalesced tile bounds ``(n_tiles, t_first, start_odd, end_odd)`` for 2-way split-K FC1."""
        total = nt * Int32(self.mt * 2)
        u_start = (bid * total) // nctas
        u_end = ((bid + Int32(1)) * total) // nctas
        rem = u_end - u_start
        t_first = u_start // Int32(2)
        t_last = cutlass.select_(rem > Int32(0), (u_end - Int32(1)) // Int32(2), Int32(0))
        n_tiles = cutlass.select_(rem > Int32(0), t_last - t_first + Int32(1), Int32(0))
        start_odd = u_start & Int32(1)
        end_odd = u_end & Int32(1)
        return n_tiles, t_first, start_odd, end_odd

    # ------------------------------------------------------------------ weight producer
    @cute.jit
    def _a_partition(self, st, tiled_mma, tma_a, mA, tma_sfa, mSFA, a_layout, sfa_layout, cl):
        sA = st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sSFA = st.sSFA.get_tensor(sfa_layout)
        thr_mma = tiled_mma.get_slice(0)
        tiler = cute.slice_(self.weight_tiler, (None, 0, None))
        tCgA = thr_mma.partition_A(cute.local_tile(mA, tiler, (None, None, None)))
        tCgSFA = thr_mma.partition_A(cute.local_tile(mSFA, tiler, (None, None, None)))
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
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        tAsA, tAgA, tAsSFA, tAgSFA = self._a_partition(
            st, tiled_mma, tma_a, mA, tma_sfa, mSFA, a_layout, sfa_layout, cl
        )
        if cutlass.const_expr(self.split_k == 2):
            n_tiles, t_first, start_odd, end_odd = self._cta_splitk_range(nt, bid, nctas)
            if n_tiles > Int32(0):
                c = t_first // Int32(self.mt)
                mi = t_first - c * Int32(self.mt)
                e = Int32(tile_expert[c])
                stage = Int32(0)
                phase = Int32(0)
                warmed = Int32(0)
                S = self.num_stages
                for idx in cutlass.range(0, n_tiles, 1, unroll=1):
                    missing_lo = (idx == Int32(0)) & (start_odd != Int32(0))
                    missing_hi = (idx + Int32(1) == n_tiles) & (end_odd != Int32(0))
                    kk_start = cutlass.select_(missing_lo, Int32(self.kt_half), Int32(0))
                    kk_end = cutlass.select_(missing_hi, Int32(self.kt_half), Int32(self.kt))
                    for kk in cutlass.range(kk_start, kk_end, 1, unroll=1):
                        if warmed != Int32(0):
                            cute.arch.mbarrier_wait(empty + stage, phase ^ Int32(1))
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + stage, self.tx_bytes)
                        cute.copy(
                            tma_a,
                            tAgA[(None, mi, kk, e)],
                            tAsA[(None, stage)],
                            tma_bar_ptr=full + stage,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, mi, kk, e)],
                            tAsSFA[(None, stage)],
                            tma_bar_ptr=full + stage,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        stage += Int32(1)
                        if stage == Int32(S):
                            stage = Int32(0)
                            phase ^= Int32(1)
                            warmed = Int32(1)
                    mi += Int32(1)
                    if mi == Int32(self.mt):
                        mi = Int32(0)
                        c += Int32(1)
                        if idx + Int32(1) < n_tiles:
                            e = Int32(tile_expert[c])
        elif cutlass.const_expr(self.streamk_fc1):
            k_rem, u_sk, k0_sk, u_dp, end_u, g_step = self._streamk_plan(nt, bid, nctas)
            if cutlass.const_expr(self.local_streamk):
                # The unrolled producer signals within its last full tile. Only idle
                # CTAs signal at entry, independently of the physical wave stride.
                k_left = cutlass.select_(u_dp < end_u, Int32(self.kt), Int32(0))
            else:
                dp_cnt = cutlass.select_(
                    u_dp < end_u, (end_u - u_dp + g_step - Int32(1)) // g_step, Int32(0)
                )
                k_left = k_rem + dp_cnt * Int32(self.kt)
            released = Int32(0)
            if cutlass.const_expr(self.tma_release_rem >= 0):
                if k_left <= Int32(self.tma_release_rem):
                    _griddepcontrol_launch_dependents()
                    released = Int32(1)
            S = self.num_stages
            stage = Int32(0)
            phase = Int32(0)
            warmed = Int32(0)
            last_c = Int32(-1)
            e = Int32(0)
            while (k_rem > Int32(0)) | (u_dp < end_u):
                u = Int32(0)
                k0 = Int32(0)
                k1 = Int32(self.kt)
                if k_rem > Int32(0):
                    u = u_sk
                    k0 = k0_sk
                    k_cnt = cutlass.min(k_rem, Int32(self.kt) - k0)
                    k1 = k0 + k_cnt
                    k_rem = k_rem - k_cnt
                    k0_sk = Int32(0)
                    u_sk = u_sk + Int32(1)
                else:
                    u = u_dp
                    u_dp = u_dp + g_step
                c = u // Int32(self.mt)
                mi = u - c * Int32(self.mt)
                if c != last_c:
                    e = Int32(tile_expert[c])
                    last_c = c
                if cutlass.const_expr(self.ordered_streamk):
                    k0, k1 = Int32(self.kt) - k1, Int32(self.kt) - k0
                if cutlass.const_expr(self.local_streamk and self.num_stages == 7):
                    # K=14 is exactly two passes through the ring. The phase returns
                    # to zero between units, including across expert transitions.
                    for panel in cutlass.range_constexpr(2):
                        for slot in cutlass.range_constexpr(7):
                            # Leave more of the last panel in flight for light
                            # routes, whose weights occupy fewer TMA issuers.
                            if cutlass.const_expr(panel * 7 + slot == 4):
                                if (u_dp >= end_u) & (nt <= Int32(40)):
                                    _griddepcontrol_launch_dependents()
                            if cutlass.const_expr(panel * 7 + slot == 7):
                                if (u_dp >= end_u) & (nt > Int32(40)):
                                    _griddepcontrol_launch_dependents()
                            sidx = Int32(slot)
                            kk = Int32(panel * 7 + slot)
                            if cutlass.const_expr(panel == 0):
                                if warmed != Int32(0):
                                    cute.arch.mbarrier_wait(empty + sidx, Int32(1))
                            else:
                                cute.arch.mbarrier_wait(empty + sidx, Int32(0))
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full + sidx, self.tx_bytes)
                            cute.copy(
                                tma_a,
                                tAgA[(None, mi, kk, e)],
                                tAsA[(None, sidx)],
                                tma_bar_ptr=full + sidx,
                                cache_policy=Int64(_EVICT_FIRST),
                            )
                            cute.copy(
                                tma_sfa,
                                tAgSFA[(None, mi, kk, e)],
                                tAsSFA[(None, sidx)],
                                tma_bar_ptr=full + sidx,
                                cache_policy=Int64(_EVICT_FIRST),
                            )
                    warmed = Int32(1)
                else:
                    for kk in cutlass.range(k0, k1, 1, unroll=1):
                        if warmed != Int32(0):
                            cute.arch.mbarrier_wait(empty + stage, phase ^ Int32(1))
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + stage, self.tx_bytes)
                        cute.copy(
                            tma_a,
                            tAgA[(None, mi, kk, e)],
                            tAsA[(None, stage)],
                            tma_bar_ptr=full + stage,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, mi, kk, e)],
                            tAsSFA[(None, stage)],
                            tma_bar_ptr=full + stage,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        stage += Int32(1)
                        if stage == Int32(S):
                            stage = Int32(0)
                            phase ^= Int32(1)
                            warmed = Int32(1)
                        if cutlass.const_expr(self.tma_release_rem >= 0):
                            k_left -= Int32(1)
                            if (released == Int32(0)) & (k_left <= Int32(self.tma_release_rem)):
                                _griddepcontrol_launch_dependents()
                                released = Int32(1)
        elif cutlass.const_expr(self.round_robin):
            rem = self._cta_rr_rem(nt, bid, nctas)
            if rem > Int32(0):
                g_step = (
                    Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
                )
                stage = Int32(0)
                phase = Int32(0)
                warmed = Int32(0)
                S = self.num_stages
                for i in cutlass.range(0, rem, 1, unroll=1):
                    u = bid + i * g_step
                    c = u // Int32(self.mt_units)
                    mi_u = u - c * Int32(self.mt_units)
                    e = Int32(tile_expert[c])
                    if cutlass.const_expr(self.kt == 1):
                        if warmed != Int32(0):
                            cute.arch.mbarrier_wait(empty + stage, phase ^ Int32(1))
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + stage, self.tx_bytes)
                        cute.copy(
                            tma_a,
                            tAgA[(None, mi_u, Int32(0), e)],
                            tAsA[(None, stage)],
                            tma_bar_ptr=full + stage,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, mi_u, Int32(0), e)],
                            tAsSFA[(None, stage)],
                            tma_bar_ptr=full + stage,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        stage += Int32(1)
                        if stage == Int32(S):
                            stage = Int32(0)
                            phase ^= Int32(1)
                            warmed = Int32(1)
                    else:
                        for kk in cutlass.range(0, self.kt, 1, unroll=1):
                            if warmed != Int32(0):
                                cute.arch.mbarrier_wait(empty + stage, phase ^ Int32(1))
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full + stage, self.tx_bytes)
                            cute.copy(
                                tma_a,
                                tAgA[(None, mi_u, kk, e)],
                                tAsA[(None, stage)],
                                tma_bar_ptr=full + stage,
                                cache_policy=Int64(_EVICT_FIRST),
                            )
                            cute.copy(
                                tma_sfa,
                                tAgSFA[(None, mi_u, kk, e)],
                                tAsSFA[(None, stage)],
                                tma_bar_ptr=full + stage,
                                cache_policy=Int64(_EVICT_FIRST),
                            )
                            stage += Int32(1)
                            if stage == Int32(S):
                                stage = Int32(0)
                                phase ^= Int32(1)
                                warmed = Int32(1)
        else:
            u_start, u_end = self._cta_range(nt, bid, nctas)
            rem = u_end - u_start
            if rem > Int32(0):
                c = u_start // Int32(self.mt_units)
                mi_u = u_start - c * Int32(self.mt_units)
                e = Int32(tile_expert[c])
                stage = Int32(0)
                phase = Int32(0)
                warmed = Int32(0)
                S = self.a_groups
                for i in cutlass.range(0, rem, 1, unroll=1):
                    if cutlass.const_expr(self.kt == self.a_k_slices):
                        if warmed != Int32(0):
                            cute.arch.mbarrier_wait(empty + stage, phase ^ Int32(1))
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + stage, self.tx_bytes)
                        cute.copy(
                            tma_a,
                            tAgA[(None, mi_u, Int32(0), e)],
                            tAsA[(None, stage)],
                            tma_bar_ptr=full + stage,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, mi_u, Int32(0), e)],
                            tAsSFA[(None, stage)],
                            tma_bar_ptr=full + stage,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        stage += Int32(1)
                        if stage == Int32(S):
                            stage = Int32(0)
                            phase ^= Int32(1)
                            warmed = Int32(1)
                    else:
                        for kk in cutlass.range(0, self.kt, 1, unroll=1):
                            if warmed != Int32(0):
                                cute.arch.mbarrier_wait(empty + stage, phase ^ Int32(1))
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full + stage, self.tx_bytes)
                            cute.copy(
                                tma_a,
                                tAgA[(None, mi_u, kk, e)],
                                tAsA[(None, stage)],
                                tma_bar_ptr=full + stage,
                                cache_policy=Int64(_EVICT_FIRST),
                            )
                            cute.copy(
                                tma_sfa,
                                tAgSFA[(None, mi_u, kk, e)],
                                tAsSFA[(None, stage)],
                                tma_bar_ptr=full + stage,
                                cache_policy=Int64(_EVICT_FIRST),
                            )
                            stage += Int32(1)
                            if stage == Int32(S):
                                stage = Int32(0)
                                phase ^= Int32(1)
                                warmed = Int32(1)
                    mi_u += Int32(1)
                    if mi_u == Int32(self.mt_units):
                        mi_u = Int32(0)
                        c += Int32(1)
                        if i + Int32(1) < rem:
                            e = Int32(tile_expert[c])
            if cutlass.const_expr(not self.fc1):
                if (prefetch_ptr != Int64(0)) & (prefetch_bytes > Int32(0)):
                    _griddepcontrol_launch_dependents()
                    self._prefetch_l2_fc2(prefetch_ptr, prefetch_bytes, bid, nctas)

    # ------------------------------------------------------------------ token gather
    @cute.jit
    def _issue_token_stage(
        self,
        s: Int32,
        kk,
        sb_base: Int32,
        sfb_base: Int32,
        src,
        ok,
        sf_src: Int64,
        sf_ok,
        lane: Int32,
        r_first: Int32,
    ):
        rows_w = min(32, self.n_tile)
        k_stage_bytes = self.kblk // 2
        chunks_per_row = self._gather_chunks_per_row
        cpl = max(1, (rows_w * chunks_per_row + 31) // 32)
        b_stage = sb_base + s * Int32(self.b_stage_bytes)
        tail_chunks = self.tail_kp * 2
        partial_multi_kt = (self.kt > 1) and (self.tail_kp < self.nkp)
        for i in cutlass.range_constexpr(cpl):
            if ok[i]:
                idx = lane + 32 * i
                n = r_first + idx // chunks_per_row
                ch = idx % chunks_per_row
                if cutlass.const_expr(self.kblk == 256):
                    sw_ch = ch ^ (n & 7)
                elif cutlass.const_expr(self.kblk == 128):
                    sw_ch = ch ^ ((n >> 1) & 3)
                else:
                    sw_ch = ch ^ ((n >> 2) & 1)
                dst = b_stage + n * k_stage_bytes + sw_ch * 16
                if cutlass.const_expr(self.kt == 1):
                    _cp_async_16(dst, src[i])
                elif cutlass.const_expr(partial_multi_kt):
                    if (kk < Int32(self.kt - 1)) | (ch < Int32(tail_chunks)):
                        _cp_async_16(dst, src[i] + Int64(kk * k_stage_bytes))
                else:
                    _cp_async_16(dst, src[i] + Int64(kk * k_stage_bytes))
        if sf_ok:
            n = r_first + lane
            sf_dst = sfb_base + s * Int32(self.sf_stage_bytes) + (n % 32) * 16 + (n // 32) * 4
            if cutlass.const_expr(self.kt == 1):
                for sa in cutlass.range_constexpr(self.tail_kp):
                    _cp_async_4(sf_dst + sa * SF_ATOM_BYTES, sf_src + Int64(sa * 4))
            else:
                sf_kk = sf_src + Int64(kk * (self.sf_atoms_per_stage * 4))
                for sa in cutlass.range_constexpr(self.sf_atoms_per_stage):
                    if cutlass.const_expr((not partial_multi_kt) or (sa < self.tail_kp)):
                        _cp_async_4(sf_dst + sa * SF_ATOM_BYTES, sf_kk + Int64(sa * 4))
                    else:
                        if kk < Int32(self.kt - 1):
                            _cp_async_4(sf_dst + sa * SF_ATOM_BYTES, sf_kk + Int64(sa * 4))

    @cute.jit
    def _produce_tokens(
        self,
        st,
        x_addr: Int64,
        x_sf_addr: Int64,
        h_addr: Int64,
        h_sf_addr: Int64,
        tile_limit,
        p2t,
        nt: Int32,
        bid: Int32,
        nctas: Int32,
        gw: Int32,
    ):
        """``cp.async`` of packed E2M1 activation rows into ``SWIZZLE_128B`` (kblk=256),
        ``SWIZZLE_64B`` (kblk=128), or ``SWIZZLE_32B`` (kblk=64) and their E4M3FN scales into
        32x4x4 SF atoms."""
        rows_w = min(32, self.n_tile)
        chunks_per_row = self._gather_chunks_per_row
        cpl = max(1, (rows_w * chunks_per_row + 31) // 32)
        lane = cute.arch.lane_idx()
        sb_base = st.sB.data_ptr().toint()
        sfb_base = st.sSFB.data_ptr().toint()
        src = cute.make_rmem_tensor((cpl,), Int64)
        ok = cute.make_rmem_tensor((cpl,), cutlass.Boolean)
        r_first = gw * 32
        base = x_addr if self.fc1 else h_addr
        sf_base = x_sf_addr if self.fc1 else h_sf_addr
        row_bytes = (self.hidden if self.fc1 else self.inter_lean) // 2
        sf_row_bytes = (self.hidden if self.fc1 else self.inter_lean) // SF_VEC
        if cutlass.const_expr(self.split_k == 2):
            n_tiles, t_first, start_odd, end_odd = self._cta_splitk_range(nt, bid, nctas)
            if n_tiles > Int32(0):
                S = self.num_stages
                full, empty = st.full.data_ptr(), st.empty.data_ptr()
                c = t_first // Int32(self.mt)
                mi = t_first - c * Int32(self.mt)
                sf_src, sf_ok = self._token_sources(
                    c,
                    base,
                    sf_base,
                    row_bytes,
                    sf_row_bytes,
                    tile_limit,
                    p2t,
                    lane,
                    r_first,
                    src,
                    ok,
                )
                stage = Int32(0)
                phase = Int32(0)
                warmed = Int32(0)
                for idx in cutlass.range(0, n_tiles, 1, unroll=1):
                    missing_lo = (idx == Int32(0)) & (start_odd != Int32(0))
                    missing_hi = (idx + Int32(1) == n_tiles) & (end_odd != Int32(0))
                    kk_start = cutlass.select_(missing_lo, Int32(self.kt_half), Int32(0))
                    kk_end = cutlass.select_(missing_hi, Int32(self.kt_half), Int32(self.kt))
                    for kk in cutlass.range(kk_start, kk_end, 1, unroll=1):
                        if warmed != Int32(0):
                            cute.arch.mbarrier_wait(empty + stage, phase ^ Int32(1))
                        self._issue_token_stage(
                            stage, kk, sb_base, sfb_base, src, ok, sf_src, sf_ok, lane, r_first
                        )
                        cute.arch.cp_async_mbarrier_arrive_noinc(full + stage)
                        stage += Int32(1)
                        if stage == Int32(S):
                            stage = Int32(0)
                            phase ^= Int32(1)
                            warmed = Int32(1)
                    mi += Int32(1)
                    if mi == Int32(self.mt):
                        mi = Int32(0)
                        c += Int32(1)
                        if idx + Int32(1) < n_tiles:
                            sf_src, sf_ok = self._token_sources(
                                c,
                                base,
                                sf_base,
                                row_bytes,
                                sf_row_bytes,
                                tile_limit,
                                p2t,
                                lane,
                                r_first,
                                src,
                                ok,
                            )
        elif cutlass.const_expr(self.streamk_fc1):
            k_rem, u_sk, k0_sk, u_dp, end_u, g_step = self._streamk_plan(nt, bid, nctas)
            S = self.num_stages
            full, empty = st.full.data_ptr(), st.empty.data_ptr()
            stage = Int32(0)
            phase = Int32(0)
            warmed = Int32(0)
            last_c = Int32(-1)
            sf_src = Int64(0)
            sf_ok = cutlass.Boolean(False)
            while (k_rem > Int32(0)) | (u_dp < end_u):
                u = Int32(0)
                k0 = Int32(0)
                k1 = Int32(self.kt)
                if k_rem > Int32(0):
                    u = u_sk
                    k0 = k0_sk
                    k_cnt = cutlass.min(k_rem, Int32(self.kt) - k0)
                    k1 = k0 + k_cnt
                    k_rem = k_rem - k_cnt
                    k0_sk = Int32(0)
                    u_sk = u_sk + Int32(1)
                else:
                    u = u_dp
                    u_dp = u_dp + g_step
                c = u // Int32(self.mt)
                if c != last_c:
                    sf_src, sf_ok = self._token_sources(
                        c,
                        base,
                        sf_base,
                        row_bytes,
                        sf_row_bytes,
                        tile_limit,
                        p2t,
                        lane,
                        r_first,
                        src,
                        ok,
                    )
                    last_c = c
                if cutlass.const_expr(self.ordered_streamk):
                    k0, k1 = Int32(self.kt) - k1, Int32(self.kt) - k0
                for kk in cutlass.range(k0, k1, 1, unroll=1):
                    if warmed != Int32(0):
                        cute.arch.mbarrier_wait(empty + stage, phase ^ Int32(1))
                    self._issue_token_stage(
                        stage, kk, sb_base, sfb_base, src, ok, sf_src, sf_ok, lane, r_first
                    )
                    cute.arch.cp_async_mbarrier_arrive_noinc(full + stage)
                    stage += Int32(1)
                    if stage == Int32(S):
                        stage = Int32(0)
                        phase ^= Int32(1)
                        warmed = Int32(1)
        elif cutlass.const_expr(self.round_robin):
            rem = self._cta_rr_rem(nt, bid, nctas)
            if cutlass.const_expr(self.early_weights):
                _griddepcontrol_wait()
            if rem > Int32(0):
                g_step = (
                    Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
                )
                S = self.num_stages
                full, empty = st.full.data_ptr(), st.empty.data_ptr()
                stage = Int32(0)
                phase = Int32(0)
                warmed = Int32(0)
                for i in cutlass.range(0, rem, 1, unroll=1):
                    u = bid + i * g_step
                    c = u // Int32(self.mt_units)
                    sf_src, sf_ok = self._token_sources(
                        c,
                        base,
                        sf_base,
                        row_bytes,
                        sf_row_bytes,
                        tile_limit,
                        p2t,
                        lane,
                        r_first,
                        src,
                        ok,
                    )
                    for kk in cutlass.range(0, self.kt, 1, unroll=1):
                        if warmed != Int32(0):
                            cute.arch.mbarrier_wait(empty + stage, phase ^ Int32(1))
                        self._issue_token_stage(
                            stage, kk, sb_base, sfb_base, src, ok, sf_src, sf_ok, lane, r_first
                        )
                        cute.arch.cp_async_mbarrier_arrive_noinc(full + stage)
                        stage += Int32(1)
                        if stage == Int32(S):
                            stage = Int32(0)
                            phase ^= Int32(1)
                            warmed = Int32(1)
        else:
            u_start, u_end = self._cta_range(nt, bid, nctas)
            rem = u_end - u_start
            c_first = Int32(0)
            sf_src = Int64(0)
            sf_ok = cutlass.Boolean(False)
            if rem > Int32(0):
                c_first = u_start // Int32(self.mt_units)
                sf_src, sf_ok = self._token_sources(
                    c_first,
                    base,
                    sf_base,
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
            if rem > Int32(0):
                if cutlass.const_expr(self.b_stationary):
                    b_full, b_empty = st.b_full.data_ptr(), st.b_empty.data_ptr()
                    c_last = (u_end - Int32(1)) // Int32(self.mt_units)
                    b_unit = Int32(0)
                    b_phase = Int32(0)
                    b_warmed = Int32(0)
                    for c_cur in cutlass.range(c_first, c_last + Int32(1), 1, unroll=1):
                        if c_cur > c_first:
                            sf_src, sf_ok = self._token_sources(
                                c_cur,
                                base,
                                sf_base,
                                row_bytes,
                                sf_row_bytes,
                                tile_limit,
                                p2t,
                                lane,
                                r_first,
                                src,
                                ok,
                            )
                        if b_warmed != Int32(0):
                            cute.arch.mbarrier_wait(b_empty + b_unit, b_phase ^ Int32(1))
                        for kk in cutlass.range_constexpr(self.kt):
                            self._issue_token_stage(
                                b_unit * self.kt + kk,
                                Int32(kk),
                                sb_base,
                                sfb_base,
                                src,
                                ok,
                                sf_src,
                                sf_ok,
                                lane,
                                r_first,
                            )
                        cute.arch.cp_async_mbarrier_arrive_noinc(b_full + b_unit)
                        b_unit ^= Int32(1)
                        if b_unit == Int32(0):
                            b_phase ^= Int32(1)
                            b_warmed = Int32(1)
                else:
                    S = self.num_stages
                    full, empty = st.full.data_ptr(), st.empty.data_ptr()
                    c = c_first
                    mi_u = u_start - c * Int32(self.mt_units)
                    stage = Int32(0)
                    phase = Int32(0)
                    warmed = Int32(0)
                    for i in cutlass.range(0, rem, 1, unroll=1):
                        for kk in cutlass.range(0, self.kt, 1, unroll=1):
                            if warmed != Int32(0):
                                cute.arch.mbarrier_wait(empty + stage, phase ^ Int32(1))
                            self._issue_token_stage(
                                stage, kk, sb_base, sfb_base, src, ok, sf_src, sf_ok, lane, r_first
                            )
                            cute.arch.cp_async_mbarrier_arrive_noinc(full + stage)
                            stage += Int32(1)
                            if stage == Int32(S):
                                stage = Int32(0)
                                phase ^= Int32(1)
                                warmed = Int32(1)
                        mi_u += Int32(1)
                        if mi_u == Int32(self.mt_units):
                            mi_u = Int32(0)
                            c += Int32(1)
                            if i + Int32(1) < rem:
                                sf_src, sf_ok = self._token_sources(
                                    c,
                                    base,
                                    sf_base,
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
    def _token_sources(
        self,
        c: Int32,
        base: Int64,
        sf_base: Int64,
        row_bytes: cutlass.Constexpr,
        sf_row_bytes: cutlass.Constexpr,
        tile_limit,
        p2t,
        lane: Int32,
        r_first: Int32,
        src,
        ok,
    ):
        """Per-warp row and scale pointers of tile ``c``, gated by ``tile_limit[c]``."""
        n_tile = self.n_tile
        rows_w = min(32, n_tile)
        chunks_per_row = self._gather_chunks_per_row
        cpl = max(1, (rows_w * chunks_per_row + 31) // 32)
        row0 = c * n_tile
        lim = Int32(tile_limit[c])
        p_lane = row0 + r_first + lane
        tok_lane = p_lane
        if cutlass.const_expr(self.fc1):
            tok_lane = Int32(p2t[cutlass.min(p_lane, row0 + n_tile - 1)])
        for i in cutlass.range_constexpr(cpl):
            idx = lane + 32 * i
            row_in_warp = idx // chunks_per_row
            ch = idx % chunks_per_row
            p = row0 + r_first + row_in_warp
            tok = p
            if cutlass.const_expr(self.fc1):
                tok = _shfl_idx_i32(tok_lane, cutlass.min(row_in_warp, Int32(31)))
            src[i] = base + Int64(tok) * row_bytes + Int64(ch * 16)
            ok[i] = (row_in_warp < rows_w) & (p < lim)
        sf_src = sf_base + Int64(tok_lane) * sf_row_bytes
        sf_ok = (lane < rows_w) & (p_lane < lim)
        return sf_src, sf_ok

    # ------------------------------------------------------------------ MMA
    @cute.jit
    def _mma(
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
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_base = cute.make_tensor(
            acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_slots)).layout
        )
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        sfb_one = cute.slice_(sfb_layout, (None, None, None, 0))
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(acc_ptr + self.acc_cols, dtype=cutlass.Float8E4M3FN),
            blockscaled_utils.make_tmem_layout_sfa(tiled_mma, self.mma_tiler, SF_VEC, sfa_one),
        )
        s2t_sfa, tCsSFA, tCtSFA_s2t = _s2t_copy_and_partition(
            st.sSFA.get_tensor(sfa_layout), tCtSFA
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(
                acc_ptr + self.acc_cols + self.sf_tmem_cols, dtype=cutlass.Float8E4M3FN
            ),
            blockscaled_utils.make_tmem_layout_sfb(tiled_mma, self.mma_tiler, SF_VEC, sfb_one),
        )
        s2t_sfb, tCsSFB, tCtSFB_s2t = _s2t_copy_and_partition(
            st.sSFB.get_tensor(sfb_layout), tCtSFB
        )
        tCrA = tiled_mma.make_fragment_A(st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner))
        tCrB = tiled_mma.make_fragment_B(st.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner))
        nkp = cute.size(tCrA, mode=[2])

        if cutlass.const_expr(self.split_k == 2):
            n_tiles, _t_first, start_odd, end_odd = self._cta_splitk_range(nt, bid, nctas)
            if n_tiles > Int32(0):
                S = self.num_stages
                stage = Int32(0)
                phase = Int32(0)
                a = Int32(0)
                acc_phase = Int32(0)
                acc_warmed = Int32(0)
                for idx in cutlass.range(0, n_tiles, 1, unroll=1):
                    if acc_warmed != Int32(0):
                        cute.arch.mbarrier_wait(acc_empty + a, acc_phase ^ Int32(1))
                        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    tAcc = tAcc_base[(None, None, None, a)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    missing_lo = (idx == Int32(0)) & (start_odd != Int32(0))
                    missing_hi = (idx + Int32(1) == n_tiles) & (end_odd != Int32(0))
                    kk_start = cutlass.select_(missing_lo, Int32(self.kt_half), Int32(0))
                    kk_end = cutlass.select_(missing_hi, Int32(self.kt_half), Int32(self.kt))
                    for _kk in cutlass.range(kk_start, kk_end, 1, unroll=1):
                        cute.arch.mbarrier_wait(full + stage, phase)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, stage)], tCtSFA_s2t)
                        cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, stage)], tCtSFB_s2t)
                        for kp in cutlass.range_constexpr(nkp):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                            cute.gemm(
                                tiled_mma,
                                tAcc[(None, 0, 0)],
                                tCrA[(None, 0, kp, stage)],
                                tCrB[(None, 0, kp, stage)],
                                tAcc[(None, 0, 0)],
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + stage)
                        stage += Int32(1)
                        if stage == Int32(S):
                            stage = Int32(0)
                            phase ^= Int32(1)
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + a)
                    a ^= Int32(1)
                    if a == Int32(0):
                        acc_phase ^= Int32(1)
                        acc_warmed = Int32(1)
        elif cutlass.const_expr(self.streamk_fc1):
            k_rem, u_sk, k0_sk, u_dp, end_u, g_step = self._streamk_plan(nt, bid, nctas)
            S = self.num_stages
            stage = Int32(0)
            phase = Int32(0)
            a = Int32(0)
            acc_phase = Int32(0)
            acc_warmed = Int32(0)
            while (k_rem > Int32(0)) | (u_dp < end_u):
                k_cnt = Int32(self.kt)
                resume_acc = cutlass.Boolean(False)
                if k_rem > Int32(0):
                    k_cnt = cutlass.min(k_rem, Int32(self.kt) - k0_sk)
                    if cutlass.const_expr(self.ordered_streamk):
                        resume_acc = k0_sk + k_cnt < Int32(self.kt)
                    k_rem = k_rem - k_cnt
                    k0_sk = Int32(0)
                else:
                    u_dp = u_dp + g_step
                if acc_warmed != Int32(0):
                    cute.arch.mbarrier_wait(acc_empty + a, acc_phase ^ Int32(1))
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                if cutlass.const_expr(self.local_streamk):
                    unit = u_dp - g_step
                    cut = self._streamk_prefix_steps(nt, unit)
                    parts = cutlass.select_(cut < Int32(14), Int32(2), Int32(1))
                    for part in cutlass.range(0, parts, 1, unroll=1):
                        slot = a + part * Int32(2)
                        num_k = cutlass.select_(part == 0, cut, Int32(14) - cut)
                        tAcc = tAcc_base[(None, None, None, slot)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for _kk in cutlass.range(0, num_k, 1, unroll=1):
                            cute.arch.mbarrier_wait(full + stage, phase)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, stage)], tCtSFA_s2t)
                            cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, stage)], tCtSFB_s2t)
                            for kp in cutlass.range_constexpr(nkp):
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                                cute.gemm(
                                    tiled_mma,
                                    tAcc[(None, 0, 0)],
                                    tCrA[(None, 0, kp, stage)],
                                    tCrB[(None, 0, kp, stage)],
                                    tAcc[(None, 0, 0)],
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(empty + stage)
                            stage += Int32(1)
                            if stage == Int32(S):
                                stage = Int32(0)
                                phase ^= Int32(1)
                else:
                    tAcc = tAcc_base[(None, None, None, a)]
                    if cutlass.const_expr(self.ordered_streamk):
                        if resume_acc:
                            cute.arch.mbarrier_wait(st.acc_seeded, 0)
                            prims.tcgen05_fence("after_thread_sync")
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, resume_acc)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _kk in cutlass.range(0, k_cnt, 1, unroll=1):
                        cute.arch.mbarrier_wait(full + stage, phase)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, stage)], tCtSFA_s2t)
                        cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, stage)], tCtSFB_s2t)
                        for kp in cutlass.range_constexpr(nkp):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                            cute.gemm(
                                tiled_mma,
                                tAcc[(None, 0, 0)],
                                tCrA[(None, 0, kp, stage)],
                                tCrB[(None, 0, kp, stage)],
                                tAcc[(None, 0, 0)],
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + stage)
                        stage += Int32(1)
                        if stage == Int32(S):
                            stage = Int32(0)
                            phase ^= Int32(1)
                with cute.arch.elect_one():
                    tcgen05.commit(acc_full + a)
                a ^= Int32(1)
                if a == Int32(0):
                    acc_phase ^= Int32(1)
                    acc_warmed = Int32(1)
        else:
            if cutlass.const_expr(self.round_robin):
                rem = self._cta_rr_rem(nt, bid, nctas)
                u_start = Int32(0)
            else:
                u_start, u_end = self._cta_range(nt, bid, nctas)
                rem = u_end - u_start
            if rem > Int32(0):
                S = self.num_stages
                if cutlass.const_expr(self.b_stationary):
                    b_full, b_empty = st.b_full.data_ptr(), st.b_empty.data_ptr()
                    # Every K slice of an expert's activation scales stays in its own TMEM columns.
                    b_scales = [tCtSFB]
                    b_scale_dst = [tCtSFB_s2t]
                    for kk in cutlass.range_constexpr(1, self.kt):
                        tb = cute.make_tensor(
                            cute.recast_ptr(
                                acc_ptr + self.acc_cols + (1 + kk) * self.sf_tmem_cols,
                                dtype=cutlass.Float8E4M3FN,
                            ),
                            tCtSFB.layout,
                        )
                        b_scales.append(tb)
                        _, _, dst = _s2t_copy_and_partition(st.sSFB.get_tensor(sfb_layout), tb)
                        b_scale_dst.append(dst)
                    mi_u = u_start - (u_start // Int32(self.mt_units)) * Int32(self.mt_units)
                    stage = Int32(0)
                    phase = Int32(0)
                    b_unit = Int32(0)
                    b_phase = Int32(0)
                    a = Int32(0)
                    acc_phase = Int32(0)
                    acc_warmed = Int32(0)
                    for i in cutlass.range(0, rem, 1, unroll=1):
                        if acc_warmed != Int32(0):
                            cute.arch.mbarrier_wait(acc_empty + a, acc_phase ^ Int32(1))
                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                        is_first_of_c = (i == Int32(0)) | (mi_u == Int32(0))
                        is_last_of_c = (i + Int32(1) == rem) | (
                            mi_u + Int32(1) == Int32(self.mt_units)
                        )
                        if is_first_of_c:
                            cute.arch.mbarrier_wait(b_full + b_unit, b_phase)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            for kk in cutlass.range_constexpr(self.kt):
                                b_stage = b_unit * self.kt + kk
                                if cutlass.const_expr(self.tail_kp == self.nkp):
                                    cute.copy(
                                        s2t_sfb,
                                        tCsSFB[(None, None, None, None, b_stage)],
                                        b_scale_dst[kk],
                                    )
                                else:
                                    for kp in cutlass.range_constexpr(self.tail_kp):
                                        cute.copy(
                                            s2t_sfb,
                                            tCsSFB[(None, None, None, kp, b_stage)],
                                            b_scale_dst[kk][(None, None, None, kp)],
                                        )
                        tAcc = tAcc_base[(None, None, None, a)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kk in cutlass.range_constexpr(self.kt):
                            if cutlass.const_expr(kk % self.a_k_slices == 0):
                                cute.arch.mbarrier_wait(full + stage, phase)
                            a_stage = stage * self.a_k_slices + kk % self.a_k_slices
                            if cutlass.const_expr(self.tail_kp == self.nkp):
                                cute.copy(
                                    s2t_sfa, tCsSFA[(None, None, None, None, a_stage)], tCtSFA_s2t
                                )
                            else:
                                for kp in cutlass.range_constexpr(self.tail_kp):
                                    cute.copy(
                                        s2t_sfa,
                                        tCsSFA[(None, None, None, kp, a_stage)],
                                        tCtSFA_s2t[(None, None, None, kp)],
                                    )
                            for kp in cutlass.range_constexpr(self.tail_kp):
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                                tiled_mma.set(
                                    tcgen05.Field.SFB, b_scales[kk][(None, None, kp)].iterator
                                )
                                cute.gemm(
                                    tiled_mma,
                                    tAcc[(None, 0, 0)],
                                    tCrA[(None, 0, kp, a_stage)],
                                    tCrB[(None, 0, kp, b_unit * self.kt + kk)],
                                    tAcc[(None, 0, 0)],
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            if cutlass.const_expr((kk + 1) % self.a_k_slices == 0):
                                with cute.arch.elect_one():
                                    tcgen05.commit(empty + stage)
                                stage += Int32(1)
                                if stage == Int32(self.a_groups):
                                    stage = Int32(0)
                                    phase ^= Int32(1)
                        if is_last_of_c:
                            with cute.arch.elect_one():
                                tcgen05.commit(b_empty + b_unit)
                            b_unit ^= Int32(1)
                            if b_unit == Int32(0):
                                b_phase ^= Int32(1)
                        with cute.arch.elect_one():
                            tcgen05.commit(acc_full + a)
                        a ^= Int32(1)
                        if a == Int32(0):
                            acc_phase ^= Int32(1)
                            acc_warmed = Int32(1)
                        mi_u += Int32(1)
                        if mi_u == Int32(self.mt_units):
                            mi_u = Int32(0)
                else:
                    stage = Int32(0)
                    phase = Int32(0)
                    a = Int32(0)
                    acc_phase = Int32(0)
                    acc_warmed = Int32(0)
                    for _i in cutlass.range(0, rem, 1, unroll=1):
                        if acc_warmed != Int32(0):
                            cute.arch.mbarrier_wait(acc_empty + a, acc_phase ^ Int32(1))
                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                        tAcc = tAcc_base[(None, None, None, a)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for _kk in cutlass.range(0, self.kt, 1, unroll=1):
                            cute.arch.mbarrier_wait(full + stage, phase)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, stage)], tCtSFA_s2t)
                            cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, stage)], tCtSFB_s2t)
                            if cutlass.const_expr(self.tail_kp == self.nkp):
                                for kp in cutlass.range_constexpr(nkp):
                                    tiled_mma.set(
                                        tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator
                                    )
                                    tiled_mma.set(
                                        tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator
                                    )
                                    cute.gemm(
                                        tiled_mma,
                                        tAcc[(None, 0, 0)],
                                        tCrA[(None, 0, kp, stage)],
                                        tCrB[(None, 0, kp, stage)],
                                        tAcc[(None, 0, 0)],
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            else:
                                is_tail = _kk == Int32(self.kt - 1)
                                for kp in cutlass.range_constexpr(nkp):
                                    if cutlass.const_expr(kp < self.tail_kp):
                                        tiled_mma.set(
                                            tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator
                                        )
                                        tiled_mma.set(
                                            tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator
                                        )
                                        cute.gemm(
                                            tiled_mma,
                                            tAcc[(None, 0, 0)],
                                            tCrA[(None, 0, kp, stage)],
                                            tCrB[(None, 0, kp, stage)],
                                            tAcc[(None, 0, 0)],
                                        )
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    else:
                                        if not is_tail:
                                            tiled_mma.set(
                                                tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator
                                            )
                                            tiled_mma.set(
                                                tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator
                                            )
                                            cute.gemm(
                                                tiled_mma,
                                                tAcc[(None, 0, 0)],
                                                tCrA[(None, 0, kp, stage)],
                                                tCrB[(None, 0, kp, stage)],
                                                tAcc[(None, 0, 0)],
                                            )
                                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(empty + stage)
                            stage += Int32(1)
                            if stage == Int32(S):
                                stage = Int32(0)
                                phase ^= Int32(1)
                        with cute.arch.elect_one():
                            tcgen05.commit(acc_full + a)
                        a ^= Int32(1)
                        if a == Int32(0):
                            acc_phase ^= Int32(1)
                            acc_warmed = Int32(1)
        cute.arch.mbarrier_wait(st.tmem_free, 0)
        cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)

    # ------------------------------------------------------------------ epilogue
    @cute.jit
    def _epilogue(
        self,
        st,
        tiled_mma,
        tile_expert,
        tile_limit,
        p2t,
        alpha,
        out_scale,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        topk_ids_addr: Int64,
        topk_weights_addr: Int64,
        acc_f32_addr: Int64,
        cnt_addr: Int64,
        local_offset: Int32,
        local_num: Int32,
        out_vec4s: Int32,
        nt: Int32,
        bid: Int32,
        nctas: Int32,
        tidx,
    ):
        """Load TMEM accumulator chunks of ``epi_n`` tokens and run FC1 or FC2 epilogue."""
        n_tile = self.n_tile
        epi_n = self.epi_n
        n_chunks = n_tile // epi_n
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        if cutlass.const_expr(self.fc1):
            g_step_z = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
            if cutlass.const_expr(self.local_streamk):
                g_step_z = Int32(142)
            idx = bid * Int32(128) + Int32(tidx)
            stride = g_step_z * Int32(128)
            z = Int32(0)
            while idx < out_vec4s:
                _stg_v4(y_addr + Int64(idx) * Int64(16), z, z, z, z)
                idx += stride
        cute.arch.mbarrier_wait(st.tmem_ready, 0)
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_base = cute.make_tensor(
            acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_slots)).layout
        )
        copy_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(epi_n)), Float32)
        tAcc_epi = cute.flat_divide(tAcc_base[((None, None), 0, 0, None)], (MMA_M, epi_n))
        tiled_t2r = tcgen05.make_tmem_copy(copy_atom, tAcc_epi[(None, None, 0, 0, 0)])
        thr_t2r = tiled_t2r.get_slice(tidx)
        tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
        tTR_cAcc = thr_t2r.partition_D(cute.make_identity_tensor((MMA_M, epi_n)))
        rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        rcp6 = _rcp_approx(Float32(6.0))
        warp = Int32(tidx) // Int32(32)
        lane = Int32(tidx) % Int32(32)
        hidden_col = Int32(32) * warp + Int32(4) * (lane % Int32(8)) + lane // Int32(8)

        if cutlass.const_expr(self.split_k == 2):
            n_tiles, t_first, start_odd, end_odd = self._cta_splitk_range(nt, bid, nctas)
            if n_tiles > Int32(0):
                c = t_first // Int32(self.mt)
                mi = t_first - c * Int32(self.mt)
                a = Int32(0)
                acc_phase = Int32(0)
                e = Int32(0)
                alpha_e = Float32(0.0)
                out_scale_e = Float32(1.0)
                out_scale_inv_e = Float32(1.0)
                row0 = Int32(0)
                lim = Int32(0)
                for idx in cutlass.range(0, n_tiles, 1, unroll=1):
                    if (idx == Int32(0)) | (mi == Int32(0)):
                        e = Int32(tile_expert[c])
                        alpha_e = Float32(alpha[e])
                        out_scale_e = Float32(out_scale[e])
                        out_scale_inv_e = _rcp_approx(out_scale_e)
                        row0 = c * Int32(n_tile)
                        lim = Int32(tile_limit[c])
                    cute.arch.mbarrier_wait(acc_full + a, acc_phase)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    if row0 < lim:
                        cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0, a)], rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(acc_empty + a)
                        missing_lo = (idx == Int32(0)) & (start_odd != Int32(0))
                        missing_hi = (idx + Int32(1) == n_tiles) & (end_odd != Int32(0))
                        is_partial = missing_lo | missing_hi
                        run_epi = cutlass.Boolean(True)
                        if is_partial:
                            ks = cutlass.select_(missing_lo, Int32(1), Int32(0))
                            run_epi = self._merge_fc1_splitk(
                                rAcc,
                                tTR_cAcc,
                                acc_f32_addr,
                                cnt_addr,
                                t_first + idx,
                                ks,
                                row0,
                                lim,
                                warp,
                                lane,
                            )
                        if run_epi:
                            self._epi_fc1(
                                rAcc,
                                tTR_cAcc,
                                alpha_e,
                                out_scale_e,
                                out_scale_inv_e,
                                rcp6,
                                h_addr,
                                h_sf_addr,
                                row0,
                                lim,
                                mi,
                                warp,
                                lane,
                            )
                    else:
                        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(acc_empty + a)
                    a ^= Int32(1)
                    if a == Int32(0):
                        acc_phase ^= Int32(1)
                    mi += Int32(1)
                    if mi == Int32(self.mt):
                        mi = Int32(0)
                        c += Int32(1)
        elif cutlass.const_expr(self.streamk_fc1):
            k_rem, u_sk, k0_sk, u_dp, end_u, g_step = self._streamk_plan(nt, bid, nctas)
            if cutlass.const_expr(self.local_streamk):
                suffix = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
            part_stride = Int64(n_tile * MMA_M * 4)
            flag_stride = Int64(_FC1_STREAMK_FLAG_STRIDE)
            a = Int32(0)
            acc_phase = Int32(0)
            last_c = Int32(-1)
            e = Int32(0)
            alpha_e = Float32(0.0)
            out_scale_e = Float32(1.0)
            out_scale_inv_e = Float32(1.0)
            row0 = Int32(0)
            lim = Int32(0)
            while (k_rem > Int32(0)) | (u_dp < end_u):
                u = Int32(0)
                k0 = Int32(0)
                k1 = Int32(self.kt)
                if k_rem > Int32(0):
                    u = u_sk
                    k0 = k0_sk
                    k_cnt = cutlass.min(k_rem, Int32(self.kt) - k0)
                    k1 = k0 + k_cnt
                    k_rem = k_rem - k_cnt
                    k0_sk = Int32(0)
                    u_sk = u_sk + Int32(1)
                else:
                    u = u_dp
                    u_dp = u_dp + g_step
                c = u // Int32(self.mt)
                mi = u - c * Int32(self.mt)
                if c != last_c:
                    e = Int32(tile_expert[c])
                    alpha_e = Float32(alpha[e])
                    out_scale_e = Float32(out_scale[e])
                    out_scale_inv_e = _rcp_approx(out_scale_e)
                    row0 = c * Int32(n_tile)
                    lim = Int32(tile_limit[c])
                    last_c = c
                if cutlass.const_expr(self.ordered_streamk):
                    if k1 < Int32(self.kt):
                        self._seed_streamk_acc(
                            st,
                            tAcc_epi,
                            tTR_cAcc,
                            rAcc,
                            a,
                            tidx,
                            row0,
                            lim,
                            acc_f32_addr + Int64(bid + 1) * part_stride,
                            cnt_addr + Int64(bid + 1) * flag_stride,
                        )
                if cutlass.const_expr(self.local_streamk):
                    split = self._streamk_prefix_steps(nt, u) < Int32(14)
                cute.arch.mbarrier_wait(acc_full + a, acc_phase)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                if cutlass.const_expr(n_chunks == 1):
                    if row0 < lim:
                        if cutlass.const_expr(self.local_streamk):
                            if split:
                                # One fence completes both TMEM loads before the slot is released.
                                cute.copy(
                                    tiled_t2r, tTR_tAcc[(None, None, None, 0, 0, a + 2)], suffix
                                )
                        cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0, a)], rAcc)
                        cute.arch.fence_view_async_tmem_load()
                    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(acc_empty + a)
                    if k0 > Int32(0):
                        if row0 < lim:
                            part_base = acc_f32_addr + Int64(bid) * part_stride
                            for k in cutlass.range_constexpr(epi_n):
                                r, nk = tTR_cAcc[k]
                                if row0 + nk < lim:
                                    _stg_relaxed_gpu_f32(
                                        part_base + Int64(nk * Int32(MMA_M) + r) * Int64(4),
                                        rAcc[k],
                                    )
                        _bar_sync(_EPI_BAR, 128)
                        if Int32(tidx) == Int32(0):
                            _st_release_gpu_u32(cnt_addr + Int64(bid) * flag_stride, Int32(1))
                    else:
                        if cutlass.const_expr(self.local_streamk):
                            if split and row0 < lim:
                                for k in cutlass.range_constexpr(epi_n):
                                    rAcc[k] = rAcc[k] + suffix[k]
                        else:
                            if k1 < Int32(self.kt):
                                p1 = bid + Int32(1)
                                if Int32(tidx) == Int32(0):
                                    _wait_flag_eq_and_zero_u32(
                                        cnt_addr + Int64(p1) * flag_stride, Int32(1)
                                    )
                                _bar_sync(_EPI_BAR, 128)
                                if row0 < lim:
                                    pb1 = acc_f32_addr + Int64(p1) * part_stride
                                    for k in cutlass.range_constexpr(epi_n):
                                        r, nk = tTR_cAcc[k]
                                        if row0 + nk < lim:
                                            rAcc[k] = rAcc[k] + _ldg_relaxed_gpu_f32(
                                                pb1 + Int64(nk * Int32(MMA_M) + r) * Int64(4)
                                            )
                        if row0 < lim:
                            if cutlass.const_expr(self.local_streamk):
                                self._epi_fc1_pairs(
                                    rAcc,
                                    tTR_cAcc,
                                    alpha_e,
                                    out_scale_e,
                                    out_scale_inv_e,
                                    rcp6,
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
                                    alpha_e,
                                    out_scale_e,
                                    out_scale_inv_e,
                                    rcp6,
                                    h_addr,
                                    h_sf_addr,
                                    row0,
                                    lim,
                                    mi,
                                    warp,
                                    lane,
                                )
                else:
                    if k0 > Int32(0):
                        if row0 < lim:
                            part_base = acc_f32_addr + Int64(bid) * part_stride
                            for ch in cutlass.range(0, n_chunks, 1, unroll=1):
                                n0 = ch * Int32(epi_n)
                                if row0 + n0 < lim:
                                    cute.copy(
                                        tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc
                                    )
                                    cute.arch.fence_view_async_tmem_load()
                                    for k in cutlass.range_constexpr(epi_n):
                                        r, nk = tTR_cAcc[k]
                                        if row0 + n0 + nk < lim:
                                            _stg_relaxed_gpu_f32(
                                                part_base
                                                + Int64((n0 + nk) * Int32(MMA_M) + r) * Int64(4),
                                                rAcc[k],
                                            )
                        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(acc_empty + a)
                        _bar_sync(_EPI_BAR, 128)
                        if Int32(tidx) == Int32(0):
                            _st_release_gpu_u32(cnt_addr + Int64(bid) * flag_stride, Int32(1))
                    else:
                        if cutlass.const_expr(not self.ordered_streamk):
                            if k1 < Int32(self.kt):
                                p1 = bid + Int32(1)
                                if Int32(tidx) == Int32(0):
                                    _wait_flag_eq_and_zero_u32(
                                        cnt_addr + Int64(p1) * flag_stride, Int32(1)
                                    )
                                _bar_sync(_EPI_BAR, 128)
                        if row0 < lim:
                            pb1 = acc_f32_addr + Int64(bid + Int32(1)) * part_stride
                            for ch in cutlass.range(0, n_chunks, 1, unroll=1):
                                n0 = ch * Int32(epi_n)
                                if row0 + n0 < lim:
                                    cute.copy(
                                        tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc
                                    )
                                    if (ch == Int32(n_chunks - 1)) | (
                                        row0 + n0 + Int32(epi_n) >= lim
                                    ):
                                        cute.arch.fence_view_async_tmem_load()
                                        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                                        cute.arch.sync_warp()
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive(acc_empty + a)
                                    else:
                                        cute.arch.fence_view_async_tmem_load()
                                    if cutlass.const_expr(not self.ordered_streamk):
                                        if k1 < Int32(self.kt):
                                            for k in cutlass.range_constexpr(epi_n):
                                                r, nk = tTR_cAcc[k]
                                                if row0 + n0 + nk < lim:
                                                    rAcc[k] = rAcc[k] + _ldg_relaxed_gpu_f32(
                                                        pb1
                                                        + Int64((n0 + nk) * Int32(MMA_M) + r)
                                                        * Int64(4)
                                                    )
                                    self._epi_fc1(
                                        rAcc,
                                        tTR_cAcc,
                                        alpha_e,
                                        out_scale_e,
                                        out_scale_inv_e,
                                        rcp6,
                                        h_addr,
                                        h_sf_addr,
                                        row0 + n0,
                                        lim,
                                        mi,
                                        warp,
                                        lane,
                                    )
                        else:
                            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(acc_empty + a)
                a ^= Int32(1)
                if a == Int32(0):
                    acc_phase ^= Int32(1)
        else:
            if cutlass.const_expr(self.round_robin):
                rem = self._cta_rr_rem(nt, bid, nctas)
                u_start = Int32(0)
            else:
                u_start, u_end = self._cta_range(nt, bid, nctas)
                rem = u_end - u_start
            if rem > Int32(0):
                g_step = (
                    Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas
                )
                c = u_start // Int32(self.mt_units)
                mi_u = u_start - c * Int32(self.mt_units)
                a = Int32(0)
                acc_phase = Int32(0)
                e = Int32(0)
                alpha_e = Float32(0.0)
                out_scale_e = Float32(1.0)
                out_scale_inv_e = Float32(1.0)
                row0 = Int32(0)
                lim = Int32(0)
                for i in cutlass.range(0, rem, 1, unroll=1):
                    if cutlass.const_expr(self.round_robin):
                        u = bid + i * g_step
                        c = u // Int32(self.mt_units)
                        mi_u = u - c * Int32(self.mt_units)
                        e = Int32(tile_expert[c])
                        alpha_e = Float32(alpha[e])
                        if cutlass.const_expr(self.fc1):
                            out_scale_e = Float32(out_scale[e])
                            out_scale_inv_e = _rcp_approx(out_scale_e)
                        row0 = c * Int32(n_tile)
                        lim = Int32(tile_limit[c])
                        if cutlass.const_expr(self.fuse_finalize):
                            self._load_finalize_meta(
                                st,
                                p2t,
                                topk_ids_addr,
                                topk_weights_addr,
                                e + local_offset,
                                local_offset,
                                local_num,
                                row0,
                                lim,
                                tidx,
                            )
                    elif (i == Int32(0)) | (mi_u == Int32(0)):
                        e = Int32(tile_expert[c])
                        alpha_e = Float32(alpha[e])
                        if cutlass.const_expr(self.fc1):
                            out_scale_e = Float32(out_scale[e])
                            out_scale_inv_e = _rcp_approx(out_scale_e)
                        row0 = c * Int32(n_tile)
                        lim = Int32(tile_limit[c])
                        if cutlass.const_expr(self.fuse_finalize):
                            self._load_finalize_meta(
                                st,
                                p2t,
                                topk_ids_addr,
                                topk_weights_addr,
                                e + local_offset,
                                local_offset,
                                local_num,
                                row0,
                                lim,
                                tidx,
                            )
                    cute.arch.mbarrier_wait(acc_full + a, acc_phase)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    for sub in cutlass.range_constexpr(self.m_group):
                        mi = mi_u * Int32(self.m_group) + Int32(sub)
                        acc_slot = a * Int32(self.m_group) + Int32(sub)
                        is_last_sub = sub == self.m_group - 1
                        if row0 < lim:
                            if cutlass.const_expr(n_chunks == 1):
                                cute.copy(
                                    tiled_t2r, tTR_tAcc[(None, None, None, 0, 0, acc_slot)], rAcc
                                )
                                if cutlass.const_expr(is_last_sub):
                                    cute.arch.fence_view_async_tmem_load()
                                    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                                    cute.arch.sync_warp()
                                    with cute.arch.elect_one():
                                        cute.arch.mbarrier_arrive(acc_empty + a)
                                else:
                                    cute.arch.fence_view_async_tmem_load()
                                if cutlass.const_expr(self.fc1):
                                    self._epi_fc1(
                                        rAcc,
                                        tTR_cAcc,
                                        alpha_e,
                                        out_scale_e,
                                        out_scale_inv_e,
                                        rcp6,
                                        h_addr,
                                        h_sf_addr,
                                        row0,
                                        lim,
                                        mi,
                                        warp,
                                        lane,
                                    )
                                elif cutlass.const_expr(self.fuse_finalize):
                                    self._epi_fc2_fused(
                                        rAcc,
                                        tTR_cAcc,
                                        st,
                                        alpha_e,
                                        hidden_col,
                                        y_addr,
                                        acc_f32_addr,
                                        cnt_addr,
                                        row0,
                                        Int32(0),
                                        lim,
                                        mi,
                                        tidx,
                                    )
                                else:
                                    self._epi_fc2(
                                        rAcc,
                                        tTR_cAcc,
                                        alpha_e,
                                        y_addr,
                                        row0,
                                        lim,
                                        mi,
                                        warp,
                                        lane,
                                    )
                            else:
                                for ch in cutlass.range(0, n_chunks, 1, unroll=1):
                                    n0 = ch * Int32(epi_n)
                                    if row0 + n0 < lim:
                                        cute.copy(
                                            tiled_t2r,
                                            tTR_tAcc[(None, None, None, 0, ch, acc_slot)],
                                            rAcc,
                                        )
                                        if cutlass.const_expr(is_last_sub):
                                            if (ch == Int32(n_chunks - 1)) | (
                                                row0 + n0 + Int32(epi_n) >= lim
                                            ):
                                                cute.arch.fence_view_async_tmem_load()
                                                prims.tcgen05_fence(
                                                    prims.Tcgen05Fence.BEFORE_THREAD_SYNC
                                                )
                                                cute.arch.sync_warp()
                                                with cute.arch.elect_one():
                                                    cute.arch.mbarrier_arrive(acc_empty + a)
                                            else:
                                                cute.arch.fence_view_async_tmem_load()
                                        else:
                                            cute.arch.fence_view_async_tmem_load()
                                        if cutlass.const_expr(self.fc1):
                                            self._epi_fc1(
                                                rAcc,
                                                tTR_cAcc,
                                                alpha_e,
                                                out_scale_e,
                                                out_scale_inv_e,
                                                rcp6,
                                                h_addr,
                                                h_sf_addr,
                                                row0 + n0,
                                                lim,
                                                mi,
                                                warp,
                                                lane,
                                            )
                                        elif cutlass.const_expr(self.fuse_finalize):
                                            self._epi_fc2_fused(
                                                rAcc,
                                                tTR_cAcc,
                                                st,
                                                alpha_e,
                                                hidden_col,
                                                y_addr,
                                                acc_f32_addr,
                                                cnt_addr,
                                                row0 + n0,
                                                n0,
                                                lim,
                                                mi,
                                                tidx,
                                            )
                                        else:
                                            self._epi_fc2(
                                                rAcc,
                                                tTR_cAcc,
                                                alpha_e,
                                                y_addr,
                                                row0 + n0,
                                                lim,
                                                mi,
                                                warp,
                                                lane,
                                            )
                        else:
                            if cutlass.const_expr(is_last_sub):
                                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                                cute.arch.sync_warp()
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive(acc_empty + a)
                    a ^= Int32(1)
                    if a == Int32(0):
                        acc_phase ^= Int32(1)
                    if cutlass.const_expr(not self.round_robin):
                        mi_u += Int32(1)
                        if mi_u == Int32(self.mt_units):
                            mi_u = Int32(0)
                            c += Int32(1)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(st.tmem_free)

    @cute.jit
    def _seed_streamk_acc(self, st, tAcc_epi, coords, rAcc, a, tidx, row0, lim, parts, flag):
        """Resume an ordered K slice from the contributor's FP32 accumulator in TMEM."""
        if tidx == 0:
            _wait_flag_eq_and_zero_u32(flag, Int32(1))
        _bar_sync(_EPI_BAR, 128)
        store = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(self.epi_n)), Float32)
        copy = tcgen05.make_tmem_copy(store, tAcc_epi[(None, None, 0, 0, 0)])
        dst = copy.get_slice(tidx).partition_D(tAcc_epi)
        for ch in cutlass.range_constexpr(self.n_tile // self.epi_n):
            n0 = ch * self.epi_n
            if row0 + n0 < lim:
                for i in cutlass.range_constexpr(self.epi_n):
                    r, n = coords[i]
                    rAcc[i] = Float32(0)
                    if row0 + n0 + n < lim:
                        rAcc[i] = _ldg_relaxed_gpu_f32(parts + Int64((n0 + n) * MMA_M + r) * 4)
                cute.copy(copy, rAcc, dst[(None, None, None, 0, ch, a)])
        cute.arch.fence_view_async_tmem_store()
        prims.tcgen05_fence("before_thread_sync")
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(st.acc_seeded)

    @cute.jit
    def _merge_fc1_splitk(
        self,
        rAcc,
        tTR_cAcc,
        partial_addr: Int64,
        cnt_addr: Int64,
        tile_idx: Int32,
        ks: Int32,
        row0: Int32,
        lim: Int32,
        warp: Int32,
        lane: Int32,
    ) -> cutlass.Boolean:
        """Lock-free 2-way split-K merge in L2-resident FP32 partials with zero ``CCTL.IVALL``.

        Each epilogue warp independently owns its 32-row slice and 1-bit toggle
        ``cnt[tile_idx, warp]`` (``0 -> 1 -> 0`` via ``atom.release.gpu.global.xor.b32``). The
        first arriver writes valid rows to slot ``ks`` and returns ``False``; the second arriver
        loads slot ``ks ^ 1`` via L2-coherent ``ld.relaxed.gpu.global.f32``, adds into ``rAcc`` in
        registers (commutative FP32 sum independent of arrival order), and returns ``True``.
        """
        slot_bytes = Int64(self.n_tile * MMA_M * 4)
        row_bytes = Int64(MMA_M * 4)
        lane_off = Int64((warp * Int32(32) + lane) * Int32(4))
        self_base = partial_addr + (Int64(tile_idx) * Int64(2) + Int64(ks)) * slot_bytes + lane_off
        peer_base = (
            partial_addr
            + (Int64(tile_idx) * Int64(2) + Int64(ks ^ Int32(1))) * slot_bytes
            + lane_off
        )
        cnt_p = cnt_addr + (Int64(tile_idx) * Int64(_EPI_WARPS) + Int64(warp)) * Int64(4)
        n_valid = cutlass.min(Int32(self.n_tile), lim - row0)
        for k in cutlass.range_constexpr(self.epi_n):
            _, nk = tTR_cAcc[k]
            if nk < n_valid:
                _stg_relaxed_gpu_f32(self_base + Int64(nk) * row_bytes, rAcc[k])
        cute.arch.sync_warp()
        old = Int32(0)
        if lane == Int32(0):
            old = _atom_xor_release_gpu_u32(cnt_p, Int32(1))
        old = _shfl_idx_i32(old, Int32(0))
        is_second = old != Int32(0)
        if is_second:
            for k in cutlass.range_constexpr(self.epi_n):
                _, nk = tTR_cAcc[k]
                if nk < n_valid:
                    rAcc[k] = rAcc[k] + _ldg_relaxed_gpu_f32(peer_base + Int64(nk) * row_bytes)
        return is_second

    @cute.jit
    def _load_finalize_meta(
        self,
        st,
        p2t,
        topk_ids_addr: Int64,
        topk_weights_addr: Int64,
        global_e: Int32,
        local_offset: Int32,
        local_num: Int32,
        row0: Int32,
        lim: Int32,
        tidx,
    ):
        """Resolve each tile row's token index, routing weight, and rank-local expert count into
        shared memory ahead of the accumulator barrier."""
        n_tile = self.n_tile
        tok_s = st.sTok.data_ptr().toint()
        wgt_s = st.sWgt.data_ptr().toint()
        cnt_s = st.sCnt.data_ptr().toint()
        grp = Int32(tidx) // Int32(TOP_K)
        slot = Int32(tidx) % Int32(TOP_K)
        lane = Int32(tidx) % Int32(32)
        hmask = cutlass.select_(lane < Int32(16), Int32(0x0000FFFF), Int32(-65536))
        lo = local_offset
        hi = local_offset + local_num
        for rd in cutlass.range_constexpr(n_tile // 8):
            n = Int32(rd * 8) + grp
            p = row0 + n
            if p < lim:
                tok = Int32(p2t[p])
                id_k = _ldg_s32(
                    topk_ids_addr + (Int64(tok) * Int64(TOP_K) + Int64(slot)) * Int64(4)
                )
                is_loc = cutlass.select_((id_k >= lo) & (id_k < hi), Int32(1), Int32(0))
                is_loc = is_loc + _shfl_xor_i32_mask(is_loc, Int32(1), hmask)
                is_loc = is_loc + _shfl_xor_i32_mask(is_loc, Int32(2), hmask)
                is_loc = is_loc + _shfl_xor_i32_mask(is_loc, Int32(4), hmask)
                is_loc = is_loc + _shfl_xor_i32_mask(is_loc, Int32(8), hmask)
                if id_k == global_e:
                    w_f32 = _ldg_bf16_as_f32(
                        topk_weights_addr + (Int64(tok) * Int64(TOP_K) + Int64(slot)) * Int64(2)
                    )
                    _sts_b32(tok_s + n * Int32(4), tok)
                    _sts_f32(wgt_s + n * Int32(4), w_f32)
                    _sts_b32(cnt_s + n * Int32(4), is_loc)
            else:
                if slot == Int32(0):
                    _sts_b32(tok_s + n * Int32(4), Int32(-1))
        _bar_sync(_EPI_BAR, 128)

    @cute.jit
    def _pack_fc1_group(
        self,
        val: Float32,
        out_scale_e: Float32,
        out_scale_inv_e: Float32,
        rcp6: Float32,
        h_ptr: Int64,
        h_sf_ptr: Int64,
        emit: cutlass.Boolean,
    ):
        """The XOR masks keep bit 3 fixed, closing each 16-lane group under every exchange."""
        amax = cute.math.absf(val)
        amax = cute.arch.fmax(amax, _shfl_xor_f32(amax, Int32(16)))
        amax = cute.arch.fmax(amax, _shfl_xor_f32(amax, Int32(1)))
        amax = cute.arch.fmax(amax, _shfl_xor_f32(amax, Int32(2)))
        amax = cute.arch.fmax(amax, _shfl_xor_f32(amax, Int32(4)))
        sf, sc = _nvfp4_scale(amax, out_scale_e, out_scale_inv_e, rcp6)
        q = _mul_rn_f32(val, sc)
        q1 = _shfl_xor_f32(q, Int32(16))
        q2 = _shfl_xor_f32(q, Int32(1))
        q3 = _shfl_xor_f32(q1, Int32(1))
        lo16 = _e2m1x4(q, q1, q2, q3)
        hi16 = _shfl_xor_i32(lo16, Int32(2))
        w0 = lo16 | (hi16 << Int32(16))
        w1 = _shfl_xor_i32(w0, Int32(4))
        if emit:
            _stg_v2(h_ptr, w0, w1)
            _stg_u8(h_sf_ptr, sf)

    @cute.jit
    def _epi_fc1_pairs(
        self,
        rAcc,
        tTR_cAcc,
        alpha_e: Float32,
        out_scale_e: Float32,
        out_scale_inv_e: Float32,
        rcp6: Float32,
        h_addr: Int64,
        h_sf_addr: Int64,
        row0: Int32,
        lim: Int32,
        mi: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Scale by ``fc1_alpha[e]``, apply capped SiTU, and requantize to NVFP4 group-16 in
        registers (zero SMEM staging, zero CTA barriers, uniform early-exit on sparse tiles)."""
        h_stride = self.inter_lean // 2
        sf_stride = self.inter_lean // SF_VEC
        h_base = h_addr + Int64(row0) * Int64(h_stride) + Int64(mi * Int32(32) + warp * Int32(8))
        sf_base = h_sf_addr + Int64(row0) * Int64(sf_stride) + Int64(mi * Int32(4) + warp)
        # Lanes differing in bit 3 own a linear/gate pair for each token.
        # Keep the even linear value and the odd gate in place; cross the
        # two complementary values with one shuffle. Each half now has a
        # complete group for one token. No padded row can issue a store.
        upper = (lane & Int32(8)) != Int32(0)
        writer = (lane == Int32(0)) | (lane == Int32(8))
        for k in cutlass.range_constexpr(0, 8, 2):
            _, lo = tTR_cAcc[k]
            _, hi = tTR_cAcc[k + 1]
            if row0 + lo < lim:
                even = rAcc[k] * alpha_e
                odd = rAcc[k + 1] * alpha_e
                cross = _shfl_xor_f32(cutlass.select_(upper, even, odd), Int32(8))
                gate = cutlass.select_(upper, odd, cross)
                lin = cutlass.select_(upper, cross, even)
                n = cutlass.select_(upper, Int32(hi), Int32(lo))
                self._pack_fc1_group(
                    self._situ(gate, lin),
                    out_scale_e,
                    out_scale_inv_e,
                    rcp6,
                    h_base + Int64(n) * Int64(h_stride),
                    sf_base + Int64(n) * Int64(sf_stride),
                    writer & (row0 + n < lim),
                )

    @cute.jit
    def _epi_fc1_row(
        self,
        acc_val: Float32,
        alpha_e: Float32,
        out_scale_e: Float32,
        out_scale_inv_e: Float32,
        rcp6: Float32,
        h_ptr: Int64,
        h_sf_ptr: Int64,
        lane: Int32,
    ):
        """Warp-local SiTU + NVFP4 group-16 requant for one token row and one 16-element block.

        Within warp ``w``, lanes with ``(lane & 8) == 0`` hold the 16 linear outputs of block
        ``w`` and ``lane ^ 8`` holds the matching gate output. XOR masks ``{16, 1, 2, 4}`` keep
        that 16-lane subset closed for amax reduction and E2M1 nibble packing.
        """
        x = acc_val * alpha_e
        peer = _shfl_xor_f32(x, Int32(8))
        val = self._situ(peer, x)
        amax = cute.math.absf(val)
        amax = cute.arch.fmax(amax, _shfl_xor_f32(amax, Int32(16)))
        amax = cute.arch.fmax(amax, _shfl_xor_f32(amax, Int32(1)))
        amax = cute.arch.fmax(amax, _shfl_xor_f32(amax, Int32(2)))
        amax = cute.arch.fmax(amax, _shfl_xor_f32(amax, Int32(4)))
        sf, sc = _nvfp4_scale(amax, out_scale_e, out_scale_inv_e, rcp6)
        q = _mul_rn_f32(val, sc)
        q1 = _shfl_xor_f32(q, Int32(16))
        q2 = _shfl_xor_f32(q, Int32(1))
        q3 = _shfl_xor_f32(q1, Int32(1))
        lo16 = _e2m1x4(q, q1, q2, q3)
        hi16 = _shfl_xor_i32(lo16, Int32(2))
        w0 = lo16 | (hi16 << Int32(16))
        w1 = _shfl_xor_i32(w0, Int32(4))
        if lane == Int32(0):
            _stg_v2(h_ptr, w0, w1)
            _stg_u8(h_sf_ptr, sf)

    @cute.jit
    def _epi_fc1(
        self,
        rAcc,
        tTR_cAcc,
        alpha_e: Float32,
        out_scale_e: Float32,
        out_scale_inv_e: Float32,
        rcp6: Float32,
        h_addr: Int64,
        h_sf_addr: Int64,
        row0: Int32,
        lim: Int32,
        mi: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Scale by ``fc1_alpha[e]``, apply capped SiTU, and requantize to NVFP4 group-16 in
        registers (zero SMEM staging, zero CTA barriers, uniform early-exit on sparse tiles)."""
        h_stride = self.inter_lean // 2
        sf_stride = self.inter_lean // SF_VEC
        h_base = h_addr + Int64(row0) * Int64(h_stride) + Int64(mi * Int32(32) + warp * Int32(8))
        sf_base = h_sf_addr + Int64(row0) * Int64(sf_stride) + Int64(mi * Int32(4) + warp)
        _, n0 = tTR_cAcc[0]
        self._epi_fc1_row(
            rAcc[0],
            alpha_e,
            out_scale_e,
            out_scale_inv_e,
            rcp6,
            h_base + Int64(n0) * Int64(h_stride),
            sf_base + Int64(n0) * Int64(sf_stride),
            lane,
        )
        _, n1 = tTR_cAcc[1]
        if row0 + n1 < lim:
            self._epi_fc1_row(
                rAcc[1],
                alpha_e,
                out_scale_e,
                out_scale_inv_e,
                rcp6,
                h_base + Int64(n1) * Int64(h_stride),
                sf_base + Int64(n1) * Int64(sf_stride),
                lane,
            )
            _, n2 = tTR_cAcc[2]
            if row0 + n2 < lim:
                self._epi_fc1_row(
                    rAcc[2],
                    alpha_e,
                    out_scale_e,
                    out_scale_inv_e,
                    rcp6,
                    h_base + Int64(n2) * Int64(h_stride),
                    sf_base + Int64(n2) * Int64(sf_stride),
                    lane,
                )
                _, n3 = tTR_cAcc[3]
                if row0 + n3 < lim:
                    self._epi_fc1_row(
                        rAcc[3],
                        alpha_e,
                        out_scale_e,
                        out_scale_inv_e,
                        rcp6,
                        h_base + Int64(n3) * Int64(h_stride),
                        sf_base + Int64(n3) * Int64(sf_stride),
                        lane,
                    )
                    _, n4 = tTR_cAcc[4]
                    if row0 + n4 < lim:
                        self._epi_fc1_row(
                            rAcc[4],
                            alpha_e,
                            out_scale_e,
                            out_scale_inv_e,
                            rcp6,
                            h_base + Int64(n4) * Int64(h_stride),
                            sf_base + Int64(n4) * Int64(sf_stride),
                            lane,
                        )
                        _, n5 = tTR_cAcc[5]
                        if row0 + n5 < lim:
                            self._epi_fc1_row(
                                rAcc[5],
                                alpha_e,
                                out_scale_e,
                                out_scale_inv_e,
                                rcp6,
                                h_base + Int64(n5) * Int64(h_stride),
                                sf_base + Int64(n5) * Int64(sf_stride),
                                lane,
                            )
                            _, n6 = tTR_cAcc[6]
                            if row0 + n6 < lim:
                                self._epi_fc1_row(
                                    rAcc[6],
                                    alpha_e,
                                    out_scale_e,
                                    out_scale_inv_e,
                                    rcp6,
                                    h_base + Int64(n6) * Int64(h_stride),
                                    sf_base + Int64(n6) * Int64(sf_stride),
                                    lane,
                                )
                                _, n7 = tTR_cAcc[7]
                                if row0 + n7 < lim:
                                    self._epi_fc1_row(
                                        rAcc[7],
                                        alpha_e,
                                        out_scale_e,
                                        out_scale_inv_e,
                                        rcp6,
                                        h_base + Int64(n7) * Int64(h_stride),
                                        sf_base + Int64(n7) * Int64(sf_stride),
                                        lane,
                                    )

    @cute.jit
    def _epi_fc2_row(
        self,
        acc_val: Float32,
        alpha_e: Float32,
        y_ptr: Int64,
        lane: Int32,
    ):
        """Warp-local 32-row unshuffle into BF16x4 and 64B coalesced ``STG.64`` store."""
        v = acc_val * alpha_e
        v_odd = _shfl_xor_f32(v, Int32(8))
        b01 = _bf16x2(v, v_odd)
        b23 = _shfl_xor_i32(b01, Int32(16))
        if lane < Int32(8):
            _stg_v2(y_ptr, b01, b23)

    @cute.jit
    def _epi_fc2(
        self,
        rAcc,
        tTR_cAcc,
        alpha_e: Float32,
        y_addr: Int64,
        row0: Int32,
        lim: Int32,
        mi: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Scale by ``fc2_alpha[e]``, unshuffle 32-row blocks in registers into BF16, and store
        coalesced (zero SMEM staging, zero CTA barriers, uniform early-exit on sparse tiles)."""
        y_stride = self.hidden * 2
        col_bytes = (mi * Int32(MMA_M) + warp * Int32(32) + lane * Int32(4)) * Int32(2)
        y_base = y_addr + Int64(row0) * Int64(y_stride) + Int64(col_bytes)
        _, n0 = tTR_cAcc[0]
        self._epi_fc2_row(rAcc[0], alpha_e, y_base + Int64(n0) * Int64(y_stride), lane)
        _, n1 = tTR_cAcc[1]
        if row0 + n1 < lim:
            self._epi_fc2_row(rAcc[1], alpha_e, y_base + Int64(n1) * Int64(y_stride), lane)
            _, n2 = tTR_cAcc[2]
            if row0 + n2 < lim:
                self._epi_fc2_row(rAcc[2], alpha_e, y_base + Int64(n2) * Int64(y_stride), lane)
                _, n3 = tTR_cAcc[3]
                if row0 + n3 < lim:
                    self._epi_fc2_row(rAcc[3], alpha_e, y_base + Int64(n3) * Int64(y_stride), lane)
                    _, n4 = tTR_cAcc[4]
                    if row0 + n4 < lim:
                        self._epi_fc2_row(
                            rAcc[4], alpha_e, y_base + Int64(n4) * Int64(y_stride), lane
                        )
                        _, n5 = tTR_cAcc[5]
                        if row0 + n5 < lim:
                            self._epi_fc2_row(
                                rAcc[5], alpha_e, y_base + Int64(n5) * Int64(y_stride), lane
                            )
                            _, n6 = tTR_cAcc[6]
                            if row0 + n6 < lim:
                                self._epi_fc2_row(
                                    rAcc[6], alpha_e, y_base + Int64(n6) * Int64(y_stride), lane
                                )
                                _, n7 = tTR_cAcc[7]
                                if row0 + n7 < lim:
                                    self._epi_fc2_row(
                                        rAcc[7],
                                        alpha_e,
                                        y_base + Int64(n7) * Int64(y_stride),
                                        lane,
                                    )

    @cute.jit
    def _epi_fc2_fused(
        self,
        rAcc,
        tTR_cAcc,
        st,
        alpha_e: Float32,
        hidden_col,
        out_addr: Int64,
        acc_f32_addr: Int64,
        cnt_addr: Int64,
        chunk_row0,
        n0,
        lim,
        mi,
        tidx,
    ):
        """Scale by ``fc2_alpha[e]``, unshuffle into BF16, multiply by routing weight in FP32, and
        reduce into ``out_addr [M, hidden]`` via self-rearming FP32 L2 reductions."""
        epi_n = self.epi_n
        epi_base = st.sEpi.data_ptr().toint()
        tok_s = st.sTok.data_ptr().toint()
        wgt_s = st.sWgt.data_ptr().toint()
        cnt_s = st.sCnt.data_ptr().toint()
        for i in cutlass.range_constexpr(cute.size(rAcc)):
            _r, n = tTR_cAcc[i]
            if chunk_row0 + n < lim:
                _sts_b16(
                    epi_base + (n * MMA_M + hidden_col) * 2,
                    _bf16x2(rAcc[i] * alpha_e, Float32(0.0)),
                )
        _bar_sync(_EPI_BAR, 128)
        warp = Int32(tidx) // Int32(32)
        lane = Int32(tidx) % Int32(32)
        col_off = Int64(mi) * Int64(MMA_M) + Int64(lane) * Int64(4)
        for n_base in cutlass.range_constexpr(0, epi_n, 4):
            n = Int32(n_base) + warp
            meta_off = (Int32(n0) + n) * Int32(4)
            tok = _lds_s32(tok_s + meta_off)
            if tok >= Int32(0):
                b0, b1 = _lds_v2(epi_base + (n * Int32(MMA_M) + lane * Int32(4)) * Int32(2))
                w = _lds_f32(wgt_s + meta_off)
                f0 = w * _lo_f32(b0)
                f1 = w * _hi_f32(b0)
                f2 = w * _lo_f32(b1)
                f3 = w * _hi_f32(b1)
                lcnt = _lds_s32(cnt_s + meta_off)
                out_p = out_addr + (Int64(tok) * Int64(self.hidden) + col_off) * Int64(2)
                if lcnt == Int32(1):
                    _stg_v2(out_p, _bf16x2(f0, f1), _bf16x2(f2, f3))
                else:
                    acc_p = acc_f32_addr + (Int64(tok) * Int64(self.hidden) + col_off) * Int64(4)
                    cnt_p = cnt_addr + (Int64(tok) * Int64(self.mt) + Int64(mi)) * Int64(4)
                    _red_f32x4(acc_p, f0, f1, f2, f3)
                    cute.arch.sync_warp()
                    old = Int32(0)
                    if lane == Int32(0):
                        old = _atom_add_release_gpu_u32(cnt_p, Int32(1))
                    old = _shfl_idx_i32(old, Int32(0))
                    if old + Int32(1) == lcnt:
                        _fence_acq_rel_gpu()
                        a0, a1, a2, a3 = _ldg_relaxed_gpu_v4_f32(acc_p)
                        _stg_v2(out_p, _bf16x2(a0, a1), _bf16x2(a2, a3))
                        z = Int32(0)
                        _stg_relaxed_gpu_v4(acc_p, z, z, z, z)
                        if lane == Int32(0):
                            _stg_relaxed_gpu_u32(cnt_p, z)
        _bar_sync(_EPI_BAR, 128)

    @cute.jit
    def _situ(self, gate: Float32, lin: Float32) -> Float32:
        """``beta * tanh(lin / beta) * alpha * tanh(gate / alpha) * sigmoid(gate)``."""
        alpha = Float32(self.gate_cap)
        beta = Float32(self.linear_cap)
        left = beta * _tanh_approx(lin * Float32(1.0 / self.linear_cap))
        sig = _rcp_approx(Float32(1.0) + _ex2_approx(gate * Float32(-1.4426950408889634)))
        right = alpha * _tanh_approx(gate * Float32(1.0 / self.gate_cap)) * sig
        return left * right


Nvfp4MoeKernel.kernel_dual_tma.set_name_prefix(
    Nvfp4MoeKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


Nvfp4MoeKernel.kernel.set_name_prefix(
    Nvfp4MoeKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def _s2t_copy_and_partition(sSF: cute.Tensor, tSF: cute.Tensor):
    """``tcgen05.cp`` (SMEM -> TMEM) partitions of an E4M3FN scale-factor operand."""
    tCsSF_compact = cute.filter_zeros(sSF)
    tCtSF_compact = cute.filter_zeros(tSF)
    copy_atom_s2t = cute.make_copy_atom(
        tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), cutlass.Float8E4M3FN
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


class VerifyPlan(NamedTuple):
    fc1_sms: int
    fc2_sms: int
    whole_k_stages: int = 0
    frontload_fc2: bool = False


def verify_plan(
    sms: int,
    hidden: int,
    inter_lean: int,
    inter_padded: int,
    n_tile: int,
    rows: Optional[int],
    local_experts: Optional[int],
) -> VerifyPlan:
    """Persistent grid widths and optional whole-K FC1 for unfinalized verify calls."""
    if (sms, hidden, inter_lean, inter_padded) == (152, HIDDEN, 384, 384):
        if (n_tile, rows, local_experts) == (8, 8, 448):
            return VerifyPlan(120, 144)
        if n_tile == 16 and local_experts == 896 and rows in (24, 30):
            # Ordered Stream-K resumes from an FP32 prefix. One CTA per tile
            # keeps that order and avoids the inter-CTA handoff.
            return VerifyPlan(sms, sms, whole_k_stages=_MAX_FC1_STAGES, frontload_fc2=True)
    return VerifyPlan(sms, sms)


def verify_plans(
    sms: int,
    hidden: int,
    inter_lean: int,
    inter_padded: int,
    n_tile: int,
    rows: Optional[int],
    local_experts: Optional[int],
    finalize: bool,
) -> set[VerifyPlan]:
    """Cover the same launch keys in prewarm and capture, including unspecified shapes."""
    if finalize:
        return {VerifyPlan(sms, sms)}
    shapes = [(rows, local_experts)]
    if rows is None or local_experts is None:
        for m, experts in ((8, 448), (24, 896), (30, 896)):
            if rows in (None, m) and local_experts in (None, experts):
                shapes.append((m, experts))
    return {
        verify_plan(sms, hidden, inter_lean, inter_padded, n_tile, m, experts)
        for m, experts in shapes
    }


def _i32_arg(t: torch.Tensor):
    return from_dlpack(t.detach(), assumed_align=4).mark_layout_dynamic()


def _f32_arg(t: torch.Tensor):
    return from_dlpack(t.detach(), assumed_align=4).mark_layout_dynamic()


def _fp4_ptr(t: torch.Tensor):
    return make_ptr(cutlass.Float4E2M1FN, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)


def _sf_ptr(t: torch.Tensor):
    return make_ptr(cutlass.Float8E4M3FN, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)


def _cache_key(
    n_tile: int,
    inter_lean: int,
    inter_padded: int,
    hidden: int,
    fc1: bool,
    gate_cap: float,
    linear_cap: float,
    early_weights: bool,
    max_stages: int,
    early_release: bool,
    fuse_finalize: bool = False,
    split_k: int = 1,
    streamk_fc1: bool = False,
    const_grid: int = 0,
    pdl_coresident: bool = False,
    dense_w2: bool = False,
    publish_history: bool = False,
    frontload_fc2: bool = False,
) -> _CacheKey:
    ew = bool(early_weights) and not bool(fc1)
    er = bool(early_release) and not ew
    fused = bool(fuse_finalize) and not bool(fc1)
    sk = _effective_split_k(bool(fc1), int(split_k), int(n_tile), int(hidden))
    streamk = _effective_streamk_fc1(
        bool(fc1), bool(streamk_fc1), sk, int(inter_lean), int(n_tile), int(hidden)
    )
    cores = _effective_pdl_coresident(
        bool(fc1), bool(pdl_coresident), ew, er, streamk, int(inter_lean), int(n_tile)
    )
    dense = _effective_dense_w2(bool(fc1), bool(dense_w2), int(inter_lean), int(n_tile), fused)
    pub = bool(publish_history) and not bool(fc1) and not fused
    return (
        int(n_tile),
        int(inter_lean),
        int(inter_padded),
        int(hidden),
        bool(fc1),
        float(gate_cap),
        float(linear_cap),
        ew,
        int(max_stages),
        er,
        fused,
        sk,
        streamk,
        max(0, int(const_grid)),
        cores,
        dense,
        pub,
        bool(frontload_fc2) and not fc1 and not fused,
    )


def is_compiled(
    n_tile: int,
    inter_lean: int,
    inter_padded: int,
    hidden: int,
    fc1: bool,
    gate_cap: float = 4.0,
    linear_cap: float = 25.0,
    early_weights: bool = False,
    max_stages: int = 16,
    early_release: bool = False,
    fuse_finalize: bool = False,
    split_k: int = 1,
    streamk_fc1: bool = False,
    const_grid: int = 0,
    pdl_coresident: bool = False,
    dense_w2: bool = False,
    publish_history: bool = False,
    frontload_fc2: bool = False,
) -> bool:
    """Whether this ``Nvfp4MoeKernel`` specialization is already compiled in process."""
    return (
        _cache_key(
            n_tile,
            inter_lean,
            inter_padded,
            hidden,
            fc1,
            gate_cap,
            linear_cap,
            early_weights,
            max_stages,
            early_release,
            fuse_finalize,
            split_k,
            streamk_fc1,
            const_grid,
            pdl_coresident,
            dense_w2,
            publish_history,
            frontload_fc2,
        )
        in _COMPILED_KEYS
    )


def _grid_mult_for(
    fc1: bool,
    n_tile: int,
    inter_lean: int,
    inter_padded: int,
    *,
    pdl_coresident: bool = False,
    fuse_finalize: bool = False,
    dense_w2: bool = False,
    b_stationary: Optional[bool] = None,
) -> int:
    """Grid size in CTAs per SM, shared by compilation, capture readiness and launch."""
    if fc1:
        return 1
    if _effective_dense_w2(fc1, dense_w2, inter_lean, n_tile, fuse_finalize):
        return _DENSE_W2_GRID_MULT
    tp8 = inter_lean == inter_padded == _TP8_INTER and n_tile in (8, 16)
    if b_stationary is None:
        b_stationary = tp8 or select_kblk(inter_lean, inter_padded) >= inter_lean
    if tp8 and b_stationary:
        return _FC2_TP8_GRID_MULT
    if (
        b_stationary
        and pdl_coresident
        and not fuse_finalize
        and inter_lean <= _FC1_STREAMK_NARROW_INTER_MAX
        and n_tile <= 16
    ):
        return _FC2_ASYM_N8_GRID_MULT if n_tile <= 8 else _FC2_ASYM_N16_GRID_MULT
    if n_tile <= 16 or b_stationary:
        return _FC2_GRID_MULT
    return 1


@functools.cache
def _compiled(
    n_tile: int,
    inter_lean: int,
    inter_padded: int,
    hidden: int,
    fc1: bool,
    gate_cap: float,
    linear_cap: float,
    early_weights: bool,
    max_stages: int,
    early_release: bool,
    fuse_finalize: bool,
    split_k: int,
    streamk_fc1: bool = False,
    const_grid: int = 0,
    pdl_coresident: bool = False,
    dense_w2: bool = False,
    publish_history: bool = False,
    frontload_fc2: bool = False,
):
    kernel = Nvfp4MoeKernel(
        n_tile,
        inter_lean,
        inter_padded,
        hidden,
        fc1,
        gate_cap,
        linear_cap,
        early_weights,
        max_stages,
        early_release,
        fuse_finalize=fuse_finalize,
        split_k=split_k,
        streamk_fc1=streamk_fc1,
        const_grid=const_grid,
        pdl_coresident=pdl_coresident,
        dense_w2=dense_w2,
    )
    kernel.publish_history = publish_history
    kernel.frontload_fc2 = frontload_fc2
    dev = torch.device("cuda")
    i32 = torch.zeros(64, dtype=torch.int32, device=dev)
    f32 = torch.ones(64, dtype=torch.float32, device=dev)
    dummy = make_ptr(cutlass.Float4E2M1FN, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
    dummy_sf = make_ptr(cutlass.Float8E4M3FN, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
    a = Int64(1 << 20)
    compiled = cute.compile(
        kernel,
        dummy,
        dummy_sf,
        a,
        a,
        Int32(1),
        _f32_arg(f32),
        _f32_arg(f32),
        a,
        a,
        a,
        a,
        a,
        a,
        a,
        a,
        a,
        Int32(0),
        Int32(1),
        Int32(0),
        _i32_arg(i32),
        _i32_arg(i32),
        _i32_arg(i32),
        _i32_arg(i32[:1]),
        Int32(1),
        Int64(0),
        Int32(0),
        Int64(0),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    _apply_smem_carveout(compiled, kernel.preferred_smem_carveout)
    ck = _cache_key(
        n_tile,
        inter_lean,
        inter_padded,
        hidden,
        fc1,
        gate_cap,
        linear_cap,
        early_weights,
        max_stages,
        early_release,
        fuse_finalize,
        split_k,
        streamk_fc1,
        const_grid,
        pdl_coresident,
        dense_w2,
        publish_history,
        frontload_fc2,
    )
    _COMPILED_KEYS.add(ck)
    _COMPILED_GRID_MULT[ck] = kernel.grid_mult
    return compiled


def run_nvfp4_moe(
    w1: Optional[torch.Tensor],
    w1_sf: Optional[torch.Tensor],
    w2: Optional[torch.Tensor],
    w2_sf: Optional[torch.Tensor],
    alpha: torch.Tensor,
    out_scale: Optional[torch.Tensor],
    x: Optional[torch.Tensor],
    x_sf: Optional[torch.Tensor],
    h: torch.Tensor,
    h_sf: torch.Tensor,
    y: Optional[torch.Tensor],
    tile_expert: torch.Tensor,
    tile_limit: torch.Tensor,
    p2t: torch.Tensor,
    num_tiles: torch.Tensor,
    n_tile: int,
    inter_lean: Optional[int] = None,
    gate_cap: float = 4.0,
    linear_cap: float = 25.0,
    early_weights: bool = False,
    max_stages: int = 16,
    early_release: bool = False,
    fuse_finalize: bool = False,
    topk_ids: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    acc_f32: Optional[torch.Tensor] = None,
    cnt: Optional[torch.Tensor] = None,
    local_expert_offset: int = 0,
    local_num_experts: int = 0,
    zero_out: Optional[torch.Tensor] = None,
    split_k: int = 1,
    streamk_fc1: Optional[bool] = None,
    const_grid: Optional[int] = None,
    pdl_coresident: Optional[bool] = None,
    prefetch_ptr: int = 0,
    prefetch_bytes: int = 0,
    verify_rows: Optional[int] = None,
) -> None:
    """Launch NVFP4 FC1 (``w1`` given) or FC2 (``w2`` given) on the current CUDA stream.

    ``w1`` uint8 ``[E, 2 * inter_padded, hidden / 2]`` and ``w2`` uint8
    ``[E, hidden, inter_padded / 2]`` (or dense ``[E, hidden, 96]`` for ``inter_lean = 192``
    zero-staging ``dual_tma`` FC2) with 128x4-interleaved E4M3FN scales; ``alpha`` FP32 ``[E]``
    (``fc1_alpha`` for FC1, ``fc2_alpha`` for FC2); ``out_scale`` FP32 ``[E]`` (``fc1_output_scale``
    for FC1, ignored for FC2); ``x`` uint8 ``[tokens, hidden / 2]`` + ``x_sf`` uint8
    ``[tokens, hidden / 16]``; ``h`` uint8 ``[perm_rows, inter_lean / 2]`` + ``h_sf`` uint8
    ``[perm_rows, inter_lean / 16]``; ``y`` BF16 ``[perm_rows, hidden]`` (or ``[tokens, hidden]``
    when ``fuse_finalize=True``). When ``zero_out`` is given on FC1, FC1's epilogue warps zero it
    in parallel before its accumulator loop. When ``split_k=2`` is active on FC1, ``acc_f32`` and
    ``cnt`` supply the persistent self-rearming split-K partial buffer and per-warp toggle array.
    When ``streamk_fc1`` is active on FC1, ``acc_f32`` and ``cnt`` supply (or lazily allocate) the
    per-CTA FP32 partial buffer and 128B-padded self-rearming completion flags.
    """
    fc1 = w1 is not None
    assert fc1 != (w2 is not None), "one GEMM per launch"
    w, w_sf = (w1, w1_sf) if fc1 else (w2, w2_sf)
    num_experts = w.shape[0]
    if fc1:
        inter_padded, hidden = w.shape[1] // 2, 2 * w.shape[2]
        w2_row_bytes = 0
    else:
        hidden = w.shape[1]
        w2_row_bytes = w.shape[2]
        w2_sf_cols = w_sf.shape[2] if w_sf.dim() == 3 else (w_sf.numel() // (num_experts * hidden))
        inter_padded = max(2 * w2_row_bytes, w2_sf_cols * SF_VEC)
    if inter_lean is None:
        lean = (
            _DENSE_W2_INTER_LEAN
            if (not fc1 and w2_row_bytes == _DENSE_W2_ROW_BYTES)
            else inter_padded
        )
    else:
        lean = int(inter_lean)
    fused = bool(fuse_finalize) and not fc1
    eff_dense_w2 = (
        (not fc1)
        and (w2_row_bytes == _DENSE_W2_ROW_BYTES)
        and _effective_dense_w2(False, True, lean, int(n_tile), fused)
    )
    if (not fc1) and (not eff_dense_w2) and (2 * w2_row_bytes != inter_padded):
        raise ValueError(
            f"Dense {_DENSE_W2_ROW_BYTES}B/row w2 with padded w2_sf requires "
            f"inter_lean={_DENSE_W2_INTER_LEAN}, n_tile<={_DENSE_W2_MAX_N_TILE}, "
            f"and fuse_finalize=False; got (inter_lean={lean}, inter_padded={inter_padded}, "
            f"n_tile={n_tile}, fuse_finalize={fused})."
        )
    if eff_dense_w2:
        assert w.is_contiguous() and w.data_ptr() % 16 == 0, (
            "dense w2 must be contiguous and 16B-aligned"
        )
        assert w_sf.is_contiguous() and w_sf.data_ptr() % 16 == 0, (
            "w2_sf must be contiguous and 16B-aligned"
        )
    eff_split_k = _effective_split_k(fc1, int(split_k), int(n_tile), int(hidden))
    sms = num_sms()
    plan = verify_plan(sms, hidden, lean, inter_padded, n_tile, verify_rows, num_experts)
    if fc1 and plan.whole_k_stages:
        streamk_fc1 = False
        max_stages = plan.whole_k_stages
    sk_env = nvfp4_fc1_streamk_enabled()
    want_streamk = sk_env if streamk_fc1 is None else bool(streamk_fc1)
    eff_streamk = _effective_streamk_fc1(
        fc1, want_streamk, eff_split_k, lean, int(n_tile), int(hidden)
    )
    sk_parts = acc_f32
    sk_flags = cnt
    if eff_streamk:
        if sk_parts is None or sk_flags is None:
            ws = get_fc1_streamk_workspace(w.device, sms, int(n_tile))
            if ws is not None:
                sk_parts, sk_flags = ws
            else:
                eff_streamk = False
    ew = bool(early_weights) and not fc1
    er = bool(early_release) and not ew
    want_cores = (
        (eff_streamk if fc1 else sk_env) if pdl_coresident is None else bool(pdl_coresident)
    )
    eff_cores = _effective_pdl_coresident(fc1, want_cores, ew, er, eff_streamk, lean, int(n_tile))
    est_grid_mult = _grid_mult_for(
        fc1,
        int(n_tile),
        lean,
        int(inter_padded),
        pdl_coresident=eff_cores,
        fuse_finalize=fused,
        dense_w2=eff_dense_w2,
    )
    sms = plan.fc1_sms if fc1 else plan.fc2_sms
    est_grid = est_grid_mult * sms
    eff_const_grid = est_grid if const_grid is None else max(0, int(const_grid))
    history_ptr = 0
    if not fc1 and not fused and int(n_tile) == 8 and lean == 384:
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.route_weight_lookahead import (
            fc2_history,
        )

        record = fc2_history(w)
        if record is not None:
            history_ptr = record.entries.data_ptr()
    key = _cache_key(
        int(n_tile),
        lean,
        int(inter_padded),
        int(hidden),
        fc1,
        float(gate_cap),
        float(linear_cap),
        ew,
        int(max_stages),
        er,
        fused,
        eff_split_k,
        eff_streamk,
        eff_const_grid,
        eff_cores,
        eff_dense_w2,
        bool(history_ptr),
        plan.frontload_fc2,
    )
    compiled = _compiled(*key)
    grid_mult = _COMPILED_GRID_MULT.get(key, est_grid_mult)
    grid = grid_mult * sms
    assert eff_const_grid == 0 or grid == eff_const_grid, (grid, eff_const_grid)
    scale_arg = alpha if out_scale is None else out_scale
    if fc1 and zero_out is not None:
        assert zero_out.is_contiguous() and zero_out.data_ptr() % 16 == 0
        out_ptr = zero_out.data_ptr()
        out_vec4s = (zero_out.numel() * zero_out.element_size()) // 16
    else:
        out_ptr = y.data_ptr() if y is not None else 0
        out_vec4s = 0
    if fused:
        assert (
            y is not None
            and topk_ids is not None
            and topk_weights is not None
            and acc_f32 is not None
            and cnt is not None
        ), "fuse_finalize requires y (out), topk_ids, topk_weights, acc_f32, and cnt"
        assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
        assert topk_weights.dtype == torch.bfloat16 and topk_weights.is_contiguous()
        assert acc_f32.dtype == torch.float32 and acc_f32.is_contiguous()
        assert cnt.dtype == torch.int32 and cnt.is_contiguous()
        assert y.dtype == torch.bfloat16 and y.is_contiguous() and y.data_ptr() % 16 == 0
        ids_ptr = topk_ids.data_ptr()
        wgt_ptr = topk_weights.data_ptr()
        acc_ptr = acc_f32.data_ptr()
        cnt_ptr = cnt.data_ptr()
        loc_off = int(local_expert_offset)
        loc_num = int(local_num_experts) if local_num_experts > 0 else int(num_experts)
    elif fc1 and eff_split_k > 1:
        assert acc_f32 is not None and cnt is not None, (
            "split_k > 1 on FC1 requires acc_f32 partial buffer and cnt toggle array"
        )
        assert acc_f32.dtype == torch.float32 and acc_f32.is_contiguous()
        assert cnt.dtype == torch.int32 and cnt.is_contiguous()
        max_tiles = tile_expert.shape[0]
        mt = (2 * lean) // MMA_M
        assert acc_f32.numel() >= max_tiles * mt * 2 * int(n_tile) * MMA_M, (
            f"FC1 split-K partial buffer too small: {acc_f32.numel()} < "
            f"{max_tiles * mt * 2 * int(n_tile) * MMA_M}"
        )
        assert cnt.numel() >= max_tiles * mt * _EPI_WARPS, (
            f"FC1 split-K cnt buffer too small: {cnt.numel()} < {max_tiles * mt * _EPI_WARPS}"
        )
        ids_ptr = wgt_ptr = 0
        acc_ptr = acc_f32.data_ptr()
        cnt_ptr = cnt.data_ptr()
        loc_off = loc_num = 0
    elif fc1 and eff_streamk:
        assert sk_parts is not None and sk_flags is not None, (
            "streamk_fc1 requires acc_f32 partial buffer and cnt flag buffer"
        )
        assert sk_parts.dtype == torch.float32 and sk_parts.is_contiguous()
        assert sk_flags.is_contiguous() and sk_flags.data_ptr() % 128 == 0
        assert sk_parts.numel() >= grid * int(n_tile) * MMA_M, (
            f"FC1 Stream-K partial buffer too small: {sk_parts.numel()} < "
            f"{grid * int(n_tile) * MMA_M}"
        )
        assert sk_flags.numel() * sk_flags.element_size() >= grid * _FC1_STREAMK_FLAG_STRIDE, (
            f"FC1 Stream-K flag buffer too small: {sk_flags.numel() * sk_flags.element_size()} < "
            f"{grid * _FC1_STREAMK_FLAG_STRIDE}"
        )
        ids_ptr = wgt_ptr = 0
        acc_ptr = sk_parts.data_ptr()
        cnt_ptr = sk_flags.data_ptr()
        loc_off = loc_num = 0
    else:
        ids_ptr = wgt_ptr = acc_ptr = cnt_ptr = 0
        loc_off = loc_num = 0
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
        _f32_arg(alpha),
        _f32_arg(scale_arg),
        Int64(x.data_ptr() if x is not None else 0),
        Int64(x_sf.data_ptr() if x_sf is not None else 0),
        Int64(h.data_ptr()),
        Int64(h_sf.data_ptr()),
        Int64(out_ptr),
        Int64(ids_ptr),
        Int64(wgt_ptr),
        Int64(acc_ptr),
        Int64(cnt_ptr),
        Int32(loc_off),
        Int32(loc_num),
        Int32(out_vec4s),
        _i32_arg(tile_expert),
        _i32_arg(tile_limit),
        _i32_arg(p2t),
        _i32_arg(num_tiles),
        Int32(grid),
        Int64(pf_ptr),
        Int32(pf_bytes),
        Int64(history_ptr),
        cuda.CUstream(torch.cuda.current_stream(w.device).cuda_stream),
    )


__all__ = [
    "ENV_NVFP4_FC1_STREAMK",
    "HIDDEN",
    "KBLK_FC1",
    "KBLK_FC2",
    "MMA_M",
    "SF_ATOM_BYTES",
    "SF_VEC",
    "SUPPORTED_KBLKS",
    "SUPPORTED_N_TILES",
    "TOP_K",
    "Nvfp4MoeKernel",
    "get_fc1_streamk_workspace",
    "has_fc1_streamk_workspace",
    "is_compiled",
    "num_sms",
    "nvfp4_fc1_streamk_enabled",
    "run_nvfp4_moe",
    "select_kblk",
]
