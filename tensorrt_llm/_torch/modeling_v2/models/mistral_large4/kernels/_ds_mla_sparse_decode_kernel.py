# SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# This kernel reproduces the arithmetic of FlashMLA's sm100 sparse fp8 decode and its split-K
# combine (https://github.com/deepseek-ai/FlashMLA, commit
# 15f13e5030374295491c5ce31b02d7e63a7772c6), which is distributed under the MIT License:
#
# MIT License
#
# Copyright (c) 2025 DeepSeek
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""The CuTe DSL kernel behind `cute_dsl_ds_mla_sparse_decode`: sparse MLA decode of 4, 8 or 16
query heads over the fp8_ds_mla latent pool (sm_100f).

One query row per sequence, top-k 2048 selected pool rows. A 656-byte pool row holds 512 e4m3
codes, four fp32 power-of-two scales (one per 128 codes) and 64 bf16 rope values. The
arithmetic is FlashMLA's sm100 ``head64`` sparse fp8 decode (V32 layout) and its split-K
combine, operation for operation and in the same order; the entry's ``note`` maps every stage
to FlashMLA's source. What differs is the work layout: the heads are not padded to 64, a
sequence's 2048 selections split over a cluster of 1, 2, 4 or 8 CTAs (a fixed partition,
where FlashMLA's scheduler partitions by load), and the split-K partials merge through the
cluster's shared memory instead of a second kernel.

Per CTA: a contiguous 2048/splits slice of one row's selections, in tiles of 64 tokens. The
QK MMA is swapped, S^T = K Q^T with M = 64 tokens and N = 16 heads (8 heads run with 8 zero
query rows), as two fp32 accumulators -- FlashMLA's dual-GEMM half-sums. PV is
O^T = V^T P^T, M = 128 latent columns per stripe, N = 16. Warp roles:

* W9: the query TMA, the index ring, the odd raw slots' TMA gathers.
* W10: the even raw slots' TMA gathers (whole 656-byte rows, ``tile::gather4``).
* W12-15: dequantization into the bf16 K/V tile (SW128, K-major).
* W8: the QK MMAs. W11: the PV MMAs.
* W0-3: the online softmax, one token per thread.
* W4-7: the O rescale, the softmax denominator (FlashMLA's summation order), the epilogue.
"""

from __future__ import annotations

import struct
from collections.abc import Callable

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
import cutlass.experimental.primitives.descriptors as _d
import torch
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

D_NOPE = 512
D_ROPE = 64
D_QK = D_NOPE + D_ROPE
ROW_BYTES = 656
ROW_WORDS = ROW_BYTES // 4
SCALE_WORD = D_NOPE // 4
TOPK = 2048
BT = 64  # tokens per tile: the QK MMA is M = 64 (rows on TMEM lanes 32*(r//16) + r%16)
N_MMA = 16
NUM_STRIPES = 4
CHUNK_BYTES = BT * 128  # one 64-column bf16 chunk (or one 128-code e4m3 stripe) of a tile
CHUNK_WORDS = CHUNK_BYTES // 4
ROPE_CHUNK = 8
BUF_WORDS = 9 * CHUNK_WORDS  # one tile: 8 NoPE chunks + the rope chunk
NUM_BUFS = 2
KV_WORDS = NUM_BUFS * BUF_WORDS
Q_CHUNK_BYTES = N_MMA * 128
RAW_TOK = 16  # tokens per raw slot (one whole 656-byte row each, TMA box of 82 int64)
RAW_SLOT_BYTES = RAW_TOK * ROW_BYTES  # bytes one slot's TMA transactions deliver
RAW_GROUP_BYTES = 2688  # one gather4 (4 rows of 656 B) padded to a 128-byte boundary
RAW_GROUP_WORDS = RAW_GROUP_BYTES // 4
RAW_SLOT_WORDS = (RAW_TOK // 4) * RAW_GROUP_WORDS
RAW_PER_TILE = BT // RAW_TOK
NUM_RAW = 5
ST_S = 2
ST_P = 2
ST_I = 4
ST_C = 1
S_COLS = 2 * N_MMA  # one S stage: FlashMLA's two QK half-sums, 16 columns each
TMEM_O = ST_S * S_COLS
TMEM_COLS = 128
PF_STRIDE = 66  # fp32 P row stride (words) of the li hand-off: conflict-free both ways
THREADS = 512
W_CORR0 = 4
W_QK = 8
W_IDX = 9
W_TMA = 10
W_PV = 11
W_DQ0 = 12
BAR_SOFTMAX = 1
BAR_CORR = 2
MAX_INIT = -1.0e30
LOG2_E_F32 = 1.44269504  # FlashMLA's `LOG_2_E`, a float constant
SUPPORTED_HEADS = (4, 8, 16)
SUPPORTED_SPLITS = (1, 2, 4, 8)
SW128 = prims.Tcgen05SmemSwizzle.SWIZZLE_128B
COOP_BAR_ROW_STRIDE = 32  # 128-byte cache-line stride per row in bar_buf (zero false sharing)
# SM103 opt-in dynamic shared-memory ceiling per CTA (228 KiB = 233,472 B; leave 1 KiB margin for
# driver/runtime metadata, i.e., 227 KiB = 232,448 B).
COOP_SMEM_LIMIT_BYTES = 228 * 1024


def coop_direct_vup_smem_layout(num_heads: int, num_splits: int) -> dict[str, object]:
    """Compute exact aligned SMEM byte layout for ``_dsmla_coop_direct_vup_kernel``.

    Validates non-overlapping region intervals, 16-byte / 1024-byte alignment invariants, and the
    SM103 ``<= 228 KiB`` ceiling. Also records whether ``sVb`` aliases ``sKV[0]`` (``num_kt > 1``)
    so callers and tests can enforce strict lifetime/aliasing safety.
    """
    if num_heads not in SUPPORTED_HEADS or num_splits not in (8, 16, 32):
        raise ValueError(
            f"unsupported coop_direct_vup geometry: num_heads={num_heads}, num_splits={num_splits}"
        )
    num_kt = (TOPK // num_splits) // BT
    num_bufs = 1 if num_kt == 1 else NUM_BUFS
    num_raw = RAW_PER_TILE if num_kt == 1 else NUM_RAW
    st_s = 1 if num_kt == 1 else ST_S
    st_p = 1 if num_kt == 1 else ST_P
    st_i = 1 if num_kt == 1 else ST_I
    vup_ctas_per_head = num_splits // num_heads if num_splits > num_heads else 1
    v_total = 128 // vup_ctas_per_head
    has_ded_vb = num_kt == 1
    v_chunk = 64 if v_total > 64 else v_total
    v_bytes = v_chunk * D_NOPE * 2
    svb_words = (v_chunk * (D_NOPE // 2)) if has_ded_vb else 4
    mbar_count = 1 + st_i + 2 * num_raw + 1 + 2 * num_bufs + 2 * st_s + 2 * st_p + 2 * ST_C + 4

    specs = (
        ("sKV", num_bufs * BUF_WORDS * 4, 1024),
        ("sRaw", num_raw * RAW_SLOT_WORDS * 4, 1024),
        ("sVb", svb_words * 4, 1024),
        ("sQ", (9 * Q_CHUNK_BYTES // 4) * 4, 1024),
        ("sP", st_p * N_MMA * 64 * 2, 1024),
        ("sIdx", st_i * BT * 4, 16),
        ("sMax", 2 * 4 * N_MMA * 4, 16),
        ("sFin", N_MMA * 4, 16),
        ("sPf", N_MMA * PF_STRIDE * 4, 16),
        ("sLi", 2 * N_MMA * 4, 16),
        ("sCorr", ST_C * N_MMA * 4, 16),
        ("sFlag", ST_C * 4, 4),
        ("mbarriers", mbar_count * 8, 8),
        ("tmem_i32", 4, 4),
    )
    regions: dict[str, tuple[int, int]] = {}
    offset = 0
    for name, size, align in specs:
        offset = (offset + align - 1) // align * align
        start = offset
        end = start + size
        regions[name] = (start, end)
        offset = end
    # Verify strictly non-overlapping ordered SMEM allocations.
    prev_end = 0
    for name, _, _ in specs:
        start, end = regions[name]
        if start < prev_end or end < start:
            raise AssertionError(
                f"overlapping coop_direct_vup SMEM region {name}: [{start}, {end}) vs {prev_end}"
            )
        prev_end = end
    total_bytes = offset
    skv_buf0_bytes = BUF_WORDS * 4
    svb_aliases_skv0 = not has_ded_vb
    if total_bytes > COOP_SMEM_LIMIT_BYTES:
        raise AssertionError(
            f"coop_direct_vup SMEM {total_bytes} B exceeds SM103 {COOP_SMEM_LIMIT_BYTES} B ceiling "
            f"for (H={num_heads}, ns={num_splits})"
        )
    if svb_aliases_skv0 and v_bytes > skv_buf0_bytes:
        raise AssertionError(
            f"coop_direct_vup v_bytes={v_bytes} exceeds sKV[0]={skv_buf0_bytes} for "
            f"(H={num_heads}, ns={num_splits})"
        )
    return {
        "num_heads": num_heads,
        "num_splits": num_splits,
        "num_kt": num_kt,
        "has_ded_vb": has_ded_vb,
        "svb_aliases_skv0": svb_aliases_skv0,
        "v_total": v_total,
        "v_chunk": v_chunk,
        "v_bytes": v_bytes,
        "skv_buf0_bytes": skv_buf0_bytes,
        "regions": regions,
        "total_bytes": total_bytes,
        "limit_bytes": COOP_SMEM_LIMIT_BYTES,
    }


def f32(x: float) -> float:
    """Round a Python float to fp32."""
    return struct.unpack("f", struct.pack("f", x))[0]


def scale_log2_of(softmax_scale: float) -> float:
    """FlashMLA's `sm_scale_div_log2`: the fp32 product `float(scale) * 1.44269504f`."""
    return f32(f32(softmax_scale) * f32(LOG2_E_F32))


# --------------------------------------------------------------------------- small helpers
@dsl_user_op
def _smem_desc(start_address, leading_byte_offset=0, stride_byte_offset=0, *, loc=None, ip=None):
    """A tcgen05 SMEM matrix descriptor (128B swizzle), byte offsets."""
    if isinstance(start_address, (_d.Array, cutlass.Pointer)):
        addr = cutlass.Int32(_d.llvm.ptrtoint(cutlass.Int32.mlir_type, start_address.ir_value()))
    else:
        addr = cutlass.Int32(start_address)
    lbo = cutlass.Int32(_d._drop_low_bits(leading_byte_offset, 4, "leading_byte_offset"))
    sbo = cutlass.Int32(_d._drop_low_bits(stride_byte_offset, 4, "stride_byte_offset"))
    return _d.Tcgen05SmemDesc(
        cutlass.Int64(
            _d._nvvm.tcgen05_mma_smem_desc_v2(
                addr >> 4,
                lbo,
                sbo,
                cutlass.Int8(1),
                cutlass.Int8(0),
                cutlass.Boolean(0),
                cutlass.Boolean(0),
                cutlass.Int8(int(SW128)),
                loc=loc,
                ip=ip,
            )
        )
    )


@dsl_user_op
def _ptx1_asm(code, a0=None, a1=None, a2=None, *, loc=None, ip=None):
    ir_args = []
    cons = ["=f"]
    for a in (a0, a1, a2):
        if a is not None:
            if isinstance(a, cutlass.Int32):
                ir_args.append(a.ir_value(loc=loc, ip=ip))
                cons.append("r")
            else:
                ir_args.append(cutlass.Float32(a).ir_value(loc=loc, ip=ip))
                cons.append("f")
    ptx = code.replace("{$w0}", "$0")
    for idx in range(len(ir_args)):
        ptx = ptx.replace(f"{{$r{idx}}}", f"${idx + 1}")
    return cutlass.Float32(
        _llvm.inline_asm(
            _T.f32(),
            ir_args,
            ptx,
            ",".join(cons),
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _ptx1(code, *args):
    return _ptx1_asm(code, *args)


def _ex2(x):  # exp2f under --use_fast_math
    return _ptx1("ex2.approx.ftz.f32 {$w0}, {$r0};", x)


def _lg2(x):  # log2f under --use_fast_math
    return _ptx1("lg2.approx.ftz.f32 {$w0}, {$r0};", x)


def _rcp(x):  # __fdividef(1.0f, x)
    return _ptx1("div.approx.ftz.f32 {$w0}, 0f3F800000, {$r0};", x)


def _fma_rn(a, b, c):  # ku::float2_fma: fma.rn.f32x2 (inline asm, no ftz)
    return _ptx1("fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};", a, b, c)


def _fma_ftz(a, b, c):  # fmaf under --use_fast_math
    return _ptx1("fma.rn.ftz.f32 {$w0}, {$r0}, {$r1}, {$r2};", a, b, c)


def _mul_rn(a, b):  # ku::float2_mul: mul.f32x2 (inline asm, no ftz)
    return _ptx1("mul.rn.f32 {$w0}, {$r0}, {$r1};", a, b)


def _mul_ftz(a, b):  # float * under --use_fast_math
    return _ptx1("mul.rn.ftz.f32 {$w0}, {$r0}, {$r1};", a, b)


def _sub_ftz(a, b):
    return _ptx1("sub.rn.ftz.f32 {$w0}, {$r0}, {$r1};", a, b)


def _add_ftz(a, b):  # float + under --use_fast_math
    return _ptx1("add.rn.ftz.f32 {$w0}, {$r0}, {$r1};", a, b)


def _add_rn(a, b):  # ku::float2_add: add.f32x2 (inline asm, no ftz)
    return _ptx1("add.rn.f32 {$w0}, {$r0}, {$r1};", a, b)


def _mul_into_zero(a, b):  # `0.0f += a * b`, contracted: fma.rn.ftz(a, b, +0)
    return _ptx1("fma.rn.ftz.f32 {$w0}, {$r0}, {$r1}, 0f00000000;", a, b)


def _fmax(a, b):
    return _ptx1("max.ftz.f32 {$w0}, {$r0}, {$r1};", a, b)


def _bf16x2(lo, hi) -> cutlass.Int32:
    """cvt.rn.bf16x2.f32 (`__float22bfloat162_rn`): lo in bits 0-15."""
    return cutlass.Int32(
        prims.inline_ptx_hl(
            "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Int32],
            read_only_args=[hi, lo],
        )
    )


def _scales_to_bf16x2(lo, hi) -> cutlass.Int32:
    """Two fp32 scales (as their bit patterns) to bf16x2, lo in bits 0-15: `cvt.rz.ue8m0x2.f32`
    (`__nv_cvt_float2_to_e8m0x2(.., __NV_NOSAT, cudaRoundZero)`), then `cvt.rn.bf16x2.ue8m0x2`
    (`__nv_cvt_e8m0x2_to_bf162raw`)."""
    return cutlass.Int32(
        prims.inline_ptx_hl(
            "{\n\t.reg .b16 e;\n\tcvt.rz.ue8m0x2.f32 e, {$r1}, {$r0};\n\t"
            "cvt.rn.bf16x2.ue8m0x2 {$w0}, e;\n\t}",
            write_only_types=[cutlass.Int32],
            read_only_args=[lo, hi],
        )
    )


def _sel(flag, a, b):
    """flag (Int32, nonzero = true) ? a : b, fp32 registers (selp)."""
    return _ptx1(
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, {$r0}, 0;\n\tselp.f32 {$w0}, {$r1}, {$r2}, p;\n\t}",
        flag,
        a,
        b,
    )


def _sel_i32(flag, a, b):
    """flag ? a : b (Int32 registers)."""
    return cutlass.Int32(
        prims.inline_ptx_hl(
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, {$r0}, 0;\n\tselp.b32 {$w0}, {$r1}, {$r2}, p;\n\t}",
            write_only_types=[cutlass.Int32],
            read_only_args=[flag, a, b],
        )
    )


# Constants live in the PTX text: inline-asm float operands must be registers.
F32_NEG_INF = "0fFF800000"
F32_POS_INF = "0f7F800000"
F32_ZERO = "0f00000000"
F32_SIX = "0f40C00000"


@dsl_user_op
def _cmp_i32_asm(op, a, lit, *, loc=None, ip=None) -> cutlass.Int32:
    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\tsetp."
            + op
            + ".f32 p, $1, "
            + lit
            + ";\n\tselp.s32 $0, 1, 0, p;\n\t}",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _cmp_i32(op, a, lit) -> cutlass.Int32:
    """1 if (a <op> lit) for an fp32 PTX literal, else 0."""
    return _cmp_i32_asm(op, a, lit)


def _sel_lit(flag, a, lit):
    """flag ? a : lit (fp32 PTX literal)."""
    return _ptx1(
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, {$r0}, 0;\n\t"
        "selp.f32 {$w0}, {$r1}, " + lit + ", p;\n\t}",
        flag,
        a,
    )


@dsl_user_op
def _cp_async_bulk_1d(smem_addr, gmem_addr, nbytes, mbar_addr, *, loc=None, ip=None):
    """1D TMA bulk copy global -> shared::cta with mbarrier tx-count completion."""
    _llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(nbytes).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _smem_addr_u32(ptr) -> cutlass.Int32:
    """Return the 32-bit CTA shared-memory byte offset of an address-space-3 pointer."""
    return cutlass.Int32(ptr.toint())


def _shfl_bfly(v, offset):
    return cutlass.Float32(
        prims.shfl_sync(
            thread_mask=0xFFFFFFFF, val=v, offset=offset, mask_and_clamp=0x1F, kind=prims.Shfl.BFLY
        )
    )


def _pick_word(raw4, half, w: int):
    """raw4[half * 2 + w] for a runtime half in {0, 1}."""
    return _sel_i32(half, raw4[2 + w], raw4[w])


def _max_scatter16(vals, lane):
    """Warp max of 16 per-lane values; returns, on lane l, the max of value (l >> 1) & 15 over
    all 32 lanes (16 shuffles instead of 80)."""
    v = list(vals)
    n = 16
    for off in (16, 8, 4, 2):
        up = (lane >> cutlass.Int32(off.bit_length() - 1)) & cutlass.Int32(1)
        half = n // 2
        nv = []
        for i in range(half):
            send = _sel(up, v[i], v[half + i])
            keep = _sel(up, v[half + i], v[i])
            other = _shfl_bfly(send, off)
            nv.append(_fmax(keep, other))
        v = nv
        n = half
    return _fmax(v[0], _shfl_bfly(v[0], 1))


def _butterfly_sum(terms):
    """The sum a xor butterfly over lanes 0..n-1 (n a power of two) produces: pairs i, i + n/2
    first, then halving."""
    while len(terms) > 1:
        hn = len(terms) // 2
        terms = [_add_ftz(terms[i], terms[i + hn]) for i in range(hn)]
    return terms[0]


@dsl_user_op
def _atom_add_release_gpu_u32(addr, val, *, loc=None, ip=None):
    return cutlass.Uint32(
        _llvm.inline_asm(
            _T.i32(),
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.add.release.gpu.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_relaxed_gpu_u32(addr, *, loc=None, ip=None):
    return cutlass.Uint32(
        _llvm.inline_asm(
            _T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.u32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fence_acquire_gpu(*, loc=None, ip=None) -> None:
    _llvm.inline_asm(
        None,
        [],
        "fence.acquire.gpu;",
        "~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _create_evict_first_policy(*, loc=None, ip=None):
    return cutlass.Int64(
        _llvm.inline_asm(
            _T.i64(),
            [],
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_cg_f32(addr, val, *, loc=None, ip=None) -> None:
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.f32 [$0], $1;",
        "l,f,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


def _shfl_idx_i32(v, src_lane) -> cutlass.Int32:
    return cutlass.Int32(
        prims.shfl_sync(
            thread_mask=0xFFFFFFFF,
            val=cutlass.Int32(v),
            offset=cutlass.Int32(src_lane),
            mask_and_clamp=0x1F,
            kind=prims.Shfl.IDX,
        )
    )


def _shfl_idx_f32(v, src_lane) -> cutlass.Float32:
    return cutlass.Float32(
        prims.shfl_sync(
            thread_mask=0xFFFFFFFF,
            val=cutlass.Float32(v),
            offset=cutlass.Int32(src_lane),
            mask_and_clamp=0x1F,
            kind=prims.Shfl.IDX,
        )
    )


@cute.jit
def _dequant_slot_runtime_4w(q_slot, dq_tid, sRaw, raw_full, sKV) -> None:
    """4 warps (128 threads) dequantize raw slot `q_slot` (runtime Int32 in 0..3) into sKV[0]."""
    t = dq_tid >> cutlass.Int32(3)
    part = dq_tid & cutlass.Int32(7)
    _wait(raw_full.data_ptr() + q_slot, cutlass.Int32(0))
    rrow = (
        q_slot * cutlass.Int32(RAW_SLOT_WORDS)
        + (t >> cutlass.Int32(2)) * cutlass.Int32(RAW_GROUP_WORDS)
        + (t & cutlass.Int32(3)) * cutlass.Int32(ROW_WORDS)
    )
    trow = q_slot * cutlass.Int32(RAW_TOK) + t
    sw = trow % cutlass.Int32(8)
    sc = (sRaw.data_ptr() + rrow + cutlass.Int32(SCALE_WORD)).load(count=4, alignment=16)
    pairs = [_scales_to_bf16x2(sc[0], sc[1]), _scales_to_bf16x2(sc[2], sc[3])]
    for m in cutlass.range_constexpr(NUM_STRIPES):
        sbits = (pairs[m // 2] >> cutlass.Int32(16 * (m % 2))) & cutlass.Int32(0xFFFF)
        scale2 = sbits | (sbits << cutlass.Int32(16))
        k = part + cutlass.Int32(8 * m)
        raw4 = (sRaw.data_ptr() + rrow + k * cutlass.Int32(4)).load(count=4, alignment=16)
        chunk = k >> cutlass.Int32(2)
        flip = part >> cutlass.Int32(2)
        for hh in cutlass.range_constexpr(2):
            half = cutlass.Int32(hh) ^ flip
            packed = []
            for w in cutlass.range_constexpr(2):
                word = _pick_word(raw4, half, w)
                lo = prims.cvt_e4m3x2_word_to_bf16x2(word, 0)
                hi = prims.cvt_e4m3x2_word_to_bf16x2(word, 16)
                packed.append(prims.mul_bf16x2(lo, scale2))
                packed.append(prims.mul_bf16x2(hi, scale2))
            vec = cutlass.Vector.from_elements(tuple(packed), dtype=cutlass.Int32)
            piece = (k & cutlass.Int32(3)) * cutlass.Int32(2) + half
            dst = (
                chunk * cutlass.Int32(CHUNK_WORDS)
                + trow * cutlass.Int32(32)
                + ((piece ^ sw) * cutlass.Int32(4))
            )
            (sKV.data_ptr() + dst).store(vec.bitcast(cutlass.Float32), alignment=16)
    rope4 = (sRaw.data_ptr() + rrow + cutlass.Int32(SCALE_WORD + 4) + part * cutlass.Int32(4)).load(
        count=4, alignment=16
    )
    rdst = (
        cutlass.Int32(ROPE_CHUNK * CHUNK_WORDS)
        + trow * cutlass.Int32(32)
        + ((part ^ sw) * cutlass.Int32(4))
    )
    (sKV.data_ptr() + rdst).store(rope4.bitcast(cutlass.Float32), alignment=16)


@cute.jit
def _warp_lse_weights_reg(lse_val, lane, n_items: cutlass.Constexpr[int]):
    """Compute FlashMLA split-K softmax weights in registers across one warp."""
    max_lse = lse_val
    steps: cutlass.Constexpr[int] = (
        5 if n_items > 16 else (4 if n_items > 8 else (3 if n_items > 4 else 2))
    )
    for off in cutlass.range_constexpr(steps):
        max_lse = _fmax(max_lse, _shfl_bfly(max_lse, (1 << (steps - 1)) >> off))
    max_lse = _sel_lit(_cmp_i32("ne", max_lse, F32_NEG_INF), max_lse, F32_ZERO)
    e_val = cutlass.Float32(0.0)
    if lane < cutlass.Int32(n_items):
        e_val = _ex2(_sub_ftz(lse_val, max_lse))
    sum_lse = e_val
    for off in cutlass.range_constexpr(steps):
        sum_lse = _add_ftz(sum_lse, _shfl_bfly(sum_lse, (1 << (steps - 1)) >> off))
    has_any = _cmp_i32("ne", sum_lse, F32_ZERO)
    lse_sum_val = _add_ftz(_lg2(sum_lse), max_lse)
    global_lse = _sel_lit(has_any, lse_sum_val, F32_POS_INF)
    w = cutlass.Float32(0.0)
    if lane < cutlass.Int32(n_items):
        w = _ex2(_sub_ftz(lse_val, global_lse))
    return w


@cute.jit
def _vup_dot_and_store_fast(
    row,
    h_cur,
    v_slot,
    tidx,
    sVb_ptr,
    sQ,
    sMax,
    out_vup_ptr,
    num_heads: cutlass.Constexpr[int],
    v_total: cutlass.Constexpr[int],
) -> None:
    """512-thread bank-conflict-free V-up dot product + coalesced bf16x2 store."""
    t_per_v: cutlass.Constexpr[int] = THREADS // v_total
    iters_v4: cutlass.Constexpr[int] = (256 // t_per_v) // 4
    v_local = tidx // cutlass.Int32(t_per_v)
    tv = tidx % cutlass.Int32(t_per_v)
    sw_mask = (v_local * cutlass.Int32(t_per_v)) & cutlass.Int32(7)
    vb_row_base = v_local * cutlass.Int32(D_NOPE // 2)

    dot0 = cutlass.Float32(0.0)
    dot1 = cutlass.Float32(0.0)
    for c in cutlass.range_constexpr(iters_v4):
        eff_chunk = (cutlass.Int32(c * t_per_v) + tv) ^ sw_mask
        w_idx = eff_chunk * cutlass.Int32(4)
        a4 = (sVb_ptr + vb_row_base + w_idx).load(count=4, alignment=16)
        b4 = sQ.load(idx=w_idx, vector_size=4, alignment=16)
        for j in cutlass.range_constexpr(4):
            aw = a4[j].bitcast(cutlass.Int32)
            bw = cutlass.Int32(b4[j])
            a_lo = (aw << cutlass.Int32(16)).bitcast(cutlass.Float32)
            a_hi = (aw & cutlass.Int32(-65536)).bitcast(cutlass.Float32)
            b_lo = (bw << cutlass.Int32(16)).bitcast(cutlass.Float32)
            b_hi = (bw & cutlass.Int32(-65536)).bitcast(cutlass.Float32)
            dot0 = _fma_ftz(a_lo, b_lo, dot0)
            dot1 = _fma_ftz(a_hi, b_hi, dot1)
    dot = dot0 + dot1
    if cutlass.const_expr(t_per_v >= 32):
        dot = dot + _shfl_bfly(dot, 16)
    if cutlass.const_expr(t_per_v >= 16):
        dot = dot + _shfl_bfly(dot, 8)
    if cutlass.const_expr(t_per_v >= 8):
        dot = dot + _shfl_bfly(dot, 4)
    if cutlass.const_expr(t_per_v >= 4):
        dot = dot + _shfl_bfly(dot, 2)
    if cutlass.const_expr(t_per_v >= 2):
        dot = dot + _shfl_bfly(dot, 1)

    if cutlass.const_expr(t_per_v <= 16):
        other = _shfl_bfly(dot, t_per_v)
        if (tv == cutlass.Int32(0)) & ((v_local & cutlass.Int32(1)) == cutlass.Int32(0)):
            out_off = (
                cutlass.Int64(row) * cutlass.Int64(num_heads) + cutlass.Int64(h_cur)
            ) * cutlass.Int64(64) + cutlass.Int64((v_slot + v_local) >> cutlass.Int32(1))
            out_vup_ptr[out_off] = _bf16x2(dot, other)
    else:
        if tv == cutlass.Int32(0):
            sMax[cutlass.Int32(64) + v_local] = dot
        prims.barrier_cta_sync(0)
        if tidx < cutlass.Int32(v_total // 2):
            d_lo = sMax[cutlass.Int32(64) + tidx * cutlass.Int32(2)]
            d_hi = sMax[cutlass.Int32(64) + tidx * cutlass.Int32(2) + cutlass.Int32(1)]
            out_off = (
                (cutlass.Int64(row) * cutlass.Int64(num_heads) + cutlass.Int64(h_cur))
                * cutlass.Int64(64)
                + cutlass.Int64(v_slot >> cutlass.Int32(1))
                + cutlass.Int64(tidx)
            )
            out_vup_ptr[out_off] = _bf16x2(d_lo, d_hi)


@cute.jit
def _issue_tile_raw(
    kt,
    st,
    parity: cutlass.Constexpr[int],
    lane,
    sIdx,
    raw_full,
    raw_empty,
    sRaw,
    tma_raw,
    num_raw: cutlass.Constexpr[int] = NUM_RAW,
    skip_empty_wait: cutlass.Constexpr[bool] = False,
    cache_hint: cutlass.Int64 = cutlass.Int64(0),
) -> None:
    """Gather the raw slots q = parity, parity + 2 of tile kt (16 whole 656-byte rows each)
    into the shared ring; lanes 0..3 issue one gather4 each."""
    rl = lane % cutlass.Int32(RAW_TOK // 4)
    for qq in cutlass.range_constexpr(RAW_PER_TILE // 2):
        q: cutlass.Constexpr[int] = 2 * qq + parity
        rows4 = (
            sIdx.data_ptr()
            + st * cutlass.Int32(BT)
            + cutlass.Int32(q * RAW_TOK)
            + rl * cutlass.Int32(4)
        ).load(count=4, alignment=16)
        g = kt * cutlass.Int32(RAW_PER_TILE) + cutlass.Int32(q)
        slot = g % cutlass.Int32(num_raw)
        if cutlass.const_expr(not skip_empty_wait):
            gph = (g // cutlass.Int32(num_raw)) % cutlass.Int32(2)
            _wait(raw_empty.data_ptr() + slot, gph ^ cutlass.Int32(1))
        else:
            prims.bar_warp_sync(0xFFFFFFFF)
        if prims.elect_sync():
            prims.mbarrier_arrive_expect_tx(raw_full.data_ptr() + slot, RAW_SLOT_BYTES)
        prims.bar_warp_sync(0xFFFFFFFF)
        if lane < cutlass.Int32(RAW_TOK // 4):
            _tma_gather4_lanes(
                sRaw.data_ptr()
                + slot * cutlass.Int32(RAW_SLOT_WORDS)
                + rl * cutlass.Int32(RAW_GROUP_WORDS),
                tma_raw.get_ptr(),
                raw_full.data_ptr() + slot,
                cutlass.Int32(0),
                rows4[0],
                rows4[1],
                rows4[2],
                rows4[3],
                cache_hint,
            )
        prims.bar_warp_sync(0xFFFFFFFF)


@cute.jit
def _wait(bar, phase):
    while not prims.mbarrier_try_wait_parity(bar, phase):
        pass
    prims.bar_warp_sync(0xFFFFFFFF)


@cute.jit
def _tma_gather4_lanes(
    smem_dst, tma_desc, mbarrier, col, row0, row1, row2, row3, cache_hint=cutlass.Int64(0)
) -> None:
    """Every lane issues its own `tile::gather4` TMA transaction (4 rows of one box): one
    warp instruction moves 128 rows."""
    local_barrier = prims.cvta_to(mbarrier, prims.CvtaSpace.SHARED)
    prims.inline_ptx_hl(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
        ".mbarrier::complete_tx::bytes.L2::cache_hint"
        " [{$r0}], [{$r1}, {{$r2}, {$r3}, {$r4}, {$r5}, {$r6}}], [{$r7}], {$r8};",
        read_only_args=[
            smem_dst,
            tma_desc,
            col,
            row0,
            row1,
            row2,
            row3,
            local_barrier,
            cache_hint,
        ],
    )


# ----------------------------------------------------------------------------------- kernel
@cute.kernel
def _dsmla_decode_kernel(
    tma_q: cutlass.GridConstant[cuda.TensorMap],
    tma_raw: cutlass.GridConstant[cuda.TensorMap],
    indices: cute.Tensor,
    out: cute.Tensor,
    scale_log2: cutlass.Float32,
    req_id: cute.Tensor,
    block_table: cute.Tensor,
    block_size: cutlass.Int32,
    block_shift: cutlass.Int32,
    stride_factor: cutlass.Int32,
    layer_id: cutlass.Int32,
    max_blocks: cutlass.Int32,
    bt_stride: cutlass.Int32,
    num_heads: cutlass.Constexpr[int],
    num_splits: cutlass.Constexpr[int],
    global_partials: cutlass.Constexpr[bool] = False,
    resolve_req_idx: cutlass.Constexpr[bool] = False,
    evict_first_kv: cutlass.Constexpr[bool] = False,
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    warp = cute.arch.warp_idx()
    lane = tidx % cutlass.Int32(32)
    eff_cluster: cutlass.Constexpr[int] = 1 if global_partials else num_splits
    split_x, _, row = cute.arch.block_idx()
    split = cute.arch.block_idx_in_cluster() if cutlass.const_expr(eff_cluster > 1) else split_x
    tokens_per_cta: cutlass.Constexpr[int] = TOPK // num_splits
    num_kt: cutlass.Constexpr[int] = tokens_per_cta // BT
    num_bufs: cutlass.Constexpr[int] = 1 if num_kt == 1 else NUM_BUFS
    kv_words: cutlass.Constexpr[int] = num_bufs * BUF_WORDS
    num_raw: cutlass.Constexpr[int] = 4 if num_kt == 1 else NUM_RAW
    st_s: cutlass.Constexpr[int] = 1 if num_kt == 1 else ST_S
    st_p: cutlass.Constexpr[int] = 1 if num_kt == 1 else ST_P
    st_i: cutlass.Constexpr[int] = 1 if num_kt == 1 else ST_I
    tmem_o: cutlass.Constexpr[int] = st_s * S_COLS
    tok_base = row * cutlass.Int32(TOPK) + split * cutlass.Int32(tokens_per_cta)

    # ---- shared memory ------------------------------------------------------------------
    # The KV tile is typed fp32 so that it doubles as the fp32 split-K partial afterwards;
    # dequantized bf16 pairs are stored as bit-cast 32-bit words.
    sKV = cutlass.Array(cutlass.Float32, kv_words, space=cutlass.AddressSpace.smem, alignment=1024)
    sRaw = cutlass.Array(
        cutlass.Int32, num_raw * RAW_SLOT_WORDS, space=cutlass.AddressSpace.smem, alignment=1024
    )
    sQ = cutlass.Array(
        cutlass.Int32, 9 * Q_CHUNK_BYTES // 4, space=cutlass.AddressSpace.smem, alignment=1024
    )
    sP = cutlass.Array(
        cutlass.Int16, st_p * N_MMA * 64, space=cutlass.AddressSpace.smem, alignment=1024
    )
    sIdx = cutlass.Array(cutlass.Int32, st_i * BT, space=cutlass.AddressSpace.smem, alignment=16)
    sMax = cutlass.Array(
        cutlass.Float32, 2 * 4 * N_MMA, space=cutlass.AddressSpace.smem, alignment=16
    )
    sCorr = cutlass.Array(
        cutlass.Float32, ST_C * N_MMA, space=cutlass.AddressSpace.smem, alignment=16
    )
    sFlag = cutlass.Array(cutlass.Int32, ST_C, space=cutlass.AddressSpace.smem, alignment=16)
    sFin = cutlass.Array(cutlass.Float32, N_MMA, space=cutlass.AddressSpace.smem, alignment=16)
    sLse = cutlass.Array(cutlass.Float32, N_MMA, space=cutlass.AddressSpace.smem, alignment=16)
    # fp32 P of the current tile [head][token] for the denominator chains, and their partials.
    sPf = cutlass.Array(
        cutlass.Float32, N_MMA * PF_STRIDE, space=cutlass.AddressSpace.smem, alignment=16
    )
    sLi = cutlass.Array(cutlass.Float32, 2 * N_MMA, space=cutlass.AddressSpace.smem, alignment=16)
    q_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    idx_full = cutlass.Array(cutlass.Int64, st_i, space=cutlass.AddressSpace.smem)
    idx_empty = cutlass.Array(cutlass.Int64, st_i, space=cutlass.AddressSpace.smem)
    raw_full = cutlass.Array(cutlass.Int64, num_raw, space=cutlass.AddressSpace.smem)
    raw_empty = cutlass.Array(cutlass.Int64, num_raw, space=cutlass.AddressSpace.smem)
    kv_full = cutlass.Array(cutlass.Int64, num_bufs, space=cutlass.AddressSpace.smem)
    kv_empty = cutlass.Array(cutlass.Int64, num_bufs, space=cutlass.AddressSpace.smem)
    s_full = cutlass.Array(cutlass.Int64, st_s, space=cutlass.AddressSpace.smem)
    s_empty = cutlass.Array(cutlass.Int64, st_s, space=cutlass.AddressSpace.smem)
    p_full = cutlass.Array(cutlass.Int64, st_p, space=cutlass.AddressSpace.smem)
    p_empty = cutlass.Array(cutlass.Int64, st_p, space=cutlass.AddressSpace.smem)
    c_full = cutlass.Array(cutlass.Int64, ST_C, space=cutlass.AddressSpace.smem)
    c_empty = cutlass.Array(cutlass.Int64, ST_C, space=cutlass.AddressSpace.smem)
    o_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    o_empty = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    fin_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    tmem_i32 = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)

    fast_idx: cutlass.Constexpr[bool] = resolve_req_idx and num_kt <= 4
    kv_hint = (
        _create_evict_first_policy() if cutlass.const_expr(evict_first_kv) else cutlass.Int64(0)
    )
    if warp == 0:
        if prims.elect_sync():
            prims.mbarrier_init(q_full, 2 if num_heads < N_MMA else 1)
            for i in cutlass.range_constexpr(st_i):
                prims.mbarrier_init(idx_full.data_ptr() + i, 2 if fast_idx else 1)
                prims.mbarrier_init(idx_empty.data_ptr() + i, 6)
            for i in cutlass.range_constexpr(num_raw):
                prims.mbarrier_init(raw_full.data_ptr() + i, 1)
                prims.mbarrier_init(raw_empty.data_ptr() + i, 4)
            for b in cutlass.range_constexpr(num_bufs):
                prims.mbarrier_init(kv_full.data_ptr() + b, 4)
                prims.mbarrier_init(kv_empty.data_ptr() + b, 1)
            for i in cutlass.range_constexpr(st_s):
                prims.mbarrier_init(s_full.data_ptr() + i, 1)
                prims.mbarrier_init(s_empty.data_ptr() + i, 4)
            for i in cutlass.range_constexpr(st_p):
                prims.mbarrier_init(p_full.data_ptr() + i, 4)
                prims.mbarrier_init(p_empty.data_ptr() + i, 1)
            for i in cutlass.range_constexpr(ST_C):
                prims.mbarrier_init(c_full.data_ptr() + i, 4)
                prims.mbarrier_init(c_empty.data_ptr() + i, 4)
            prims.mbarrier_init(o_full, 1)
            prims.mbarrier_init(o_empty, 4)
            prims.mbarrier_init(fin_full, 1)
    prims.fence_mbarrier_init()
    if cutlass.const_expr(eff_cluster > 1):
        prims.barrier_cluster_arrive_relaxed()
    if warp == W_PV:
        prims.tcgen05_alloc(tmem_i32, TMEM_COLS, group="cta_1")
    if cutlass.const_expr(eff_cluster > 1):
        prims.barrier_cluster_wait()
    prims.barrier_cta_sync(0)
    tmem_raw = tmem_i32.load()
    if warp == W_PV:
        prims.tcgen05_relinquish_alloc_permit(group="cta_1")

    # Pre-load constant req_id / block_table base BEFORE PDL WAIT so multi-warp sIdx resolution
    # hides req_id latency and executes in parallel with W9's sQ zeroing + tma_q.
    fast_bt_base = cutlass.Int64(0)
    fast_layer_off = cutlass.Int32(0)
    fast_block_mask = cutlass.Int32(0)
    if cutlass.const_expr(fast_idx):
        if cutlass.const_expr(num_kt <= 2):
            is_fast_w = (warp >= cutlass.Int32(10)) & (warp < cutlass.Int32(10 + 2 * num_kt))
        else:
            is_fast_w = (warp >= cutlass.Int32(10)) | (warp < cutlass.Int32(2))
        if is_fast_w:
            req_val_f = req_id.iterator.raw_ptr()[row]
            fast_bt_base = cutlass.Int64(req_val_f) * cutlass.Int64(bt_stride)
            fast_layer_off = layer_id * block_size
            fast_block_mask = block_size - cutlass.Int32(1)

    # Everything below reads what the preceding kernels wrote (query, indices, pool rows).
    prims.griddepcontrol(prims.GridDepAction.WAIT)

    if cutlass.const_expr(fast_idx):
        # Cooperative 2*num_kt-warp (1 token/thread) inline req_idx -> page_table lookup overlapped
        # with W9's sQ zeroing & Q TMA. W10+W11 fill kt=0, W12+W13 kt=1, and for num_kt==4
        # W14+W15 fill kt=2 and W0+W1 fill kt=3 simultaneously (ST_I=4, zero ring wrap).
        if cutlass.const_expr(num_kt <= 2):
            is_fast_w2 = (warp >= cutlass.Int32(10)) & (warp < cutlass.Int32(10 + 2 * num_kt))
            idx_slot_f = warp - cutlass.Int32(10)
        else:
            is_fast_w2 = (warp >= cutlass.Int32(10)) | (warp < cutlass.Int32(2))
            idx_slot_f = warp - cutlass.Int32(10)
            if warp < cutlass.Int32(2):
                idx_slot_f = warp + cutlass.Int32(6)
        if is_fast_w2:
            idx_ptr_f = indices.iterator.raw_ptr()
            bt_ptr_f = block_table.iterator.raw_ptr()
            kt_f = idx_slot_f >> cutlass.Int32(1)
            half_f = idx_slot_f & cutlass.Int32(1)
            col_f = half_f * cutlass.Int32(32) + lane
            tok_f = idx_ptr_f[tok_base + kt_f * cutlass.Int32(BT) + col_f]
            slot_f = cutlass.Int32(-1)
            if tok_f >= cutlass.Int32(0):
                block_f = tok_f >> block_shift
                rem_f = tok_f & fast_block_mask
                if block_shift < cutlass.Int32(0):
                    block_f = tok_f // block_size
                    rem_f = tok_f - block_f * block_size
                if block_f < max_blocks:
                    base_f = bt_ptr_f[fast_bt_base + cutlass.Int64(block_f)]
                    if base_f >= cutlass.Int32(0):
                        slot_f = base_f * stride_factor + rem_f + fast_layer_off
            sIdx[kt_f * cutlass.Int32(BT) + col_f] = slot_f
            prims.bar_warp_sync(0xFFFFFFFF)
            if prims.elect_sync():
                prims.mbarrier_arrive(idx_full.data_ptr() + kt_f)

    # =====================================================================================
    # W9: query TMA (9 chunks of 64 bf16 x heads, SW128) and the per-tile index ring.
    # =====================================================================================
    if warp == W_IDX:
        if prims.elect_sync():
            prims.mbarrier_arrive_expect_tx(q_full, 9 * num_heads * 128)
            for c in cutlass.range_constexpr(9):
                prims.cp_async_bulk_tensor_shared_cta_global(
                    sQ.data_ptr() + c * (Q_CHUNK_BYTES // 4),
                    tma_q.get_ptr(),
                    [c * 64, 0, row],
                    q_full,
                )
        if cutlass.const_expr(num_heads < N_MMA):
            # Rows num_heads..15 of every query chunk are zero (overlapped with tma_q flight).
            zero = cutlass.Vector.from_elements(
                tuple(cutlass.Int32(0) for _ in range(4)), dtype=cutlass.Int32
            )
            for c in cutlass.range_constexpr(9):
                for rep_ in cutlass.range_constexpr((N_MMA - num_heads) * 128 // 16 // 32):
                    off = c * (Q_CHUNK_BYTES // 4) + num_heads * 32 + (lane + rep_ * 32) * 4
                    (sQ.data_ptr() + off).store(zero, alignment=16)
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            prims.bar_warp_sync(0xFFFFFFFF)
            if prims.elect_sync():
                prims.mbarrier_arrive(q_full)
        if cutlass.const_expr(fast_idx and num_kt > 2):
            for kt in cutlass.range(0, num_kt, 1, unroll=1):
                _wait(idx_full.data_ptr() + kt, cutlass.Int32(0))
                _issue_tile_raw(
                    kt,
                    kt,
                    1,
                    lane,
                    sIdx,
                    raw_full,
                    raw_empty,
                    sRaw,
                    tma_raw,
                    num_raw,
                    False,
                    kv_hint,
                )
        elif cutlass.const_expr(not fast_idx):
            idx_ptr = indices.iterator.raw_ptr()
            bt_ptr = block_table.iterator.raw_ptr()
            bt_row_base = cutlass.Int64(0)
            layer_off = cutlass.Int32(0)
            block_mask = cutlass.Int32(0)
            if cutlass.const_expr(resolve_req_idx):
                req_val = req_id.iterator.raw_ptr()[row]
                bt_row_base = cutlass.Int64(req_val) * cutlass.Int64(bt_stride)
                layer_off = layer_id * block_size
                block_mask = block_size - cutlass.Int32(1)
            for kt in cutlass.range(0, num_kt, 1, unroll=1):
                st = kt % cutlass.Int32(st_i)
                ph = (kt // cutlass.Int32(st_i)) % cutlass.Int32(2)
                _wait(idx_empty.data_ptr() + st, ph ^ cutlass.Int32(1))
                if cutlass.const_expr(resolve_req_idx):
                    for rep in cutlass.range_constexpr(2):
                        col_i = lane + cutlass.Int32(rep * 32)
                        tok = idx_ptr[tok_base + kt * cutlass.Int32(BT) + col_i]
                        slot = cutlass.Int32(-1)
                        if tok >= cutlass.Int32(0):
                            block = tok >> block_shift
                            rem = tok & block_mask
                            if block_shift < cutlass.Int32(0):
                                block = tok // block_size
                                rem = tok - block * block_size
                            if block < max_blocks:
                                base = bt_ptr[bt_row_base + cutlass.Int64(block)]
                                if base >= cutlass.Int32(0):
                                    slot = base * stride_factor + rem + layer_off
                        sIdx[st * cutlass.Int32(BT) + col_i] = slot
                else:
                    if lane < cutlass.Int32(BT // 4):
                        vals = (
                            idx_ptr + tok_base + kt * cutlass.Int32(BT) + lane * cutlass.Int32(4)
                        ).load(count=4, alignment=16)
                        (sIdx.data_ptr() + st * cutlass.Int32(BT) + lane * cutlass.Int32(4)).store(
                            vals, alignment=16
                        )
                prims.bar_warp_sync(0xFFFFFFFF)
                if prims.elect_sync():
                    prims.mbarrier_arrive(idx_full.data_ptr() + st)
                # W9 also issues the odd raw slots of this tile (W10 the even ones): the TMA unit
                # serves one warp's requests one after another, two warps' in parallel.
                _issue_tile_raw(
                    kt,
                    st,
                    1,
                    lane,
                    sIdx,
                    raw_full,
                    raw_empty,
                    sRaw,
                    tma_raw,
                    num_raw,
                    False,
                    kv_hint,
                )
                prims.bar_warp_sync(0xFFFFFFFF)
                if prims.elect_sync():
                    prims.mbarrier_arrive(idx_empty.data_ptr() + st)

    # =====================================================================================
    # W10: TMA gathers of the even raw slots (16 whole 656-byte rows each) into the raw
    # ring. A -1 index is an out-of-bounds row: TMA zero-fills it, codes and scales (FlashMLA
    # sets `tma_coords = -1` and the scale bytes 0; the token is masked to -inf either way).
    # =====================================================================================
    if warp == W_TMA:
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            st = kt % cutlass.Int32(st_i)
            ph = (kt // cutlass.Int32(st_i)) % cutlass.Int32(2)
            _wait(idx_full.data_ptr() + st, ph)
            _issue_tile_raw(
                kt,
                st,
                0,
                lane,
                sIdx,
                raw_full,
                raw_empty,
                sRaw,
                tma_raw,
                num_raw,
                num_kt == 1,
                kv_hint,
            )
            if cutlass.const_expr(not fast_idx):
                prims.bar_warp_sync(0xFFFFFFFF)
                if prims.elect_sync():
                    prims.mbarrier_arrive(idx_empty.data_ptr() + st)

    # =====================================================================================
    # W12-15: dequantization, eight threads per token row. bf16(e4m3) * bf16(scale) with the
    # scale rounded toward zero to a power of two (FlashMLA: e8m0 RZ, then e8m0 -> bf16), in
    # the SW128 K-major layout the QK MMA reads and the PV MMA reads MN-major; the rope is
    # copied as it is.
    # =====================================================================================
    if warp >= W_DQ0:
        dq = tidx - cutlass.Int32(W_DQ0 * 32)
        t = dq >> cutlass.Int32(3)  # token within a 16-token raw slot
        part = dq & cutlass.Int32(7)  # 16-byte pieces part, part+8, part+16, part+24 of the codes
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            b = kt % cutlass.Int32(num_bufs)
            u = kt // cutlass.Int32(num_bufs)
            kvb = b * cutlass.Int32(BUF_WORDS)
            for q in cutlass.range_constexpr(RAW_PER_TILE):
                g = kt * cutlass.Int32(RAW_PER_TILE) + cutlass.Int32(q)
                slot = g % cutlass.Int32(num_raw)
                gph = (g // cutlass.Int32(num_raw)) % cutlass.Int32(2)
                _wait(raw_full.data_ptr() + slot, gph)
                if cutlass.const_expr(q == 0 and num_kt > 1):
                    _wait(kv_empty.data_ptr() + b, (u % cutlass.Int32(2)) ^ cutlass.Int32(1))
                rrow = (
                    slot * cutlass.Int32(RAW_SLOT_WORDS)
                    + (t >> cutlass.Int32(2)) * cutlass.Int32(RAW_GROUP_WORDS)
                    + (t & cutlass.Int32(3)) * cutlass.Int32(ROW_WORDS)
                )
                trow = cutlass.Int32(q * RAW_TOK) + t  # row of the 64-token tile
                sw = trow % cutlass.Int32(8)
                sc = (sRaw.data_ptr() + rrow + cutlass.Int32(SCALE_WORD)).load(
                    count=4, alignment=16
                )
                # FlashMLA's two conversions: the fp32 scales to e8m0 toward zero, then to bf16.
                pairs = [_scales_to_bf16x2(sc[0], sc[1]), _scales_to_bf16x2(sc[2], sc[3])]
                for m in cutlass.range_constexpr(NUM_STRIPES):
                    sbits = (pairs[m // 2] >> cutlass.Int32(16 * (m % 2))) & cutlass.Int32(0xFFFF)
                    scale2 = sbits | (sbits << cutlass.Int32(16))
                    k = part + cutlass.Int32(8 * m)  # 16-code piece of the row
                    raw4 = (sRaw.data_ptr() + rrow + k * cutlass.Int32(4)).load(
                        count=4, alignment=16
                    )
                    chunk = k >> cutlass.Int32(2)
                    # Threads part and part+4 of a token write the same piece slots of two
                    # chunks 8 KB apart (same banks): the upper four take the halves in the
                    # opposite order so that each store instruction hits 8 distinct bank groups.
                    flip = part >> cutlass.Int32(2)
                    for hh in cutlass.range_constexpr(2):
                        half = cutlass.Int32(hh) ^ flip
                        packed = []
                        for w in cutlass.range_constexpr(2):
                            word = _pick_word(raw4, half, w)
                            lo = prims.cvt_e4m3x2_word_to_bf16x2(word, 0)
                            hi = prims.cvt_e4m3x2_word_to_bf16x2(word, 16)
                            packed.append(prims.mul_bf16x2(lo, scale2))
                            packed.append(prims.mul_bf16x2(hi, scale2))
                        vec = cutlass.Vector.from_elements(tuple(packed), dtype=cutlass.Int32)
                        piece = (k & cutlass.Int32(3)) * cutlass.Int32(2) + half
                        dst = (
                            kvb
                            + chunk * cutlass.Int32(CHUNK_WORDS)
                            + trow * cutlass.Int32(32)
                            + ((piece ^ sw) * cutlass.Int32(4))
                        )
                        (sKV.data_ptr() + dst).store(vec.bitcast(cutlass.Float32), alignment=16)
                # Rope: 8 pieces of 8 bf16, copied as they are.
                rope4 = (
                    sRaw.data_ptr() + rrow + cutlass.Int32(SCALE_WORD + 4) + part * cutlass.Int32(4)
                ).load(count=4, alignment=16)
                rdst = (
                    kvb
                    + cutlass.Int32(ROPE_CHUNK * CHUNK_WORDS)
                    + trow * cutlass.Int32(32)
                    + ((part ^ sw) * cutlass.Int32(4))
                )
                (sKV.data_ptr() + rdst).store(rope4.bitcast(cutlass.Float32), alignment=16)
                if cutlass.const_expr(num_kt > 1):
                    prims.bar_warp_sync(0xFFFFFFFF)
                    if prims.elect_sync():
                        prims.mbarrier_arrive(raw_empty.data_ptr() + slot)
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            prims.bar_warp_sync(0xFFFFFFFF)
            if prims.elect_sync():
                prims.mbarrier_arrive(kv_full.data_ptr() + b)

    # =====================================================================================
    # W8: QK. S^T[tok, h] = K[tok, :] . Q[h, :] as FlashMLA's two half-sums (below), each
    # its own fp32 accumulator in TMEM.
    # =====================================================================================
    if warp == W_QK:
        idesc_qk = prims.Tcgen05InstrDesc.build(
            c_dtype=cutlass.Float32,
            a_dtype=cutlass.BFloat16,
            b_dtype=cutlass.BFloat16,
            n_dim=N_MMA,
            m_dim=BT,
        )
        _wait(q_full, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            sst = kt % cutlass.Int32(st_s)
            sph = (kt // cutlass.Int32(st_s)) % cutlass.Int32(2)
            if cutlass.const_expr(num_kt > 1):
                _wait(s_empty.data_ptr() + sst, sph ^ cutlass.Int32(1))
            # FlashMLA's dual GEMM (V32 layout): half 0 = rope dims 0-31, then NoPE chunks
            # 0, 2, 4, 6; half 1 = rope dims 32-63, then chunks 1, 3, 5, 7. Each half is its own
            # fp32 accumulator, K = 16 per MMA in that order; the softmax adds the two.
            s_tm0 = tmem_raw + sst * cutlass.Int32(S_COLS)
            b = kt % cutlass.Int32(num_bufs)
            u = kt // cutlass.Int32(num_bufs)
            kvb = sKV.data_ptr() + b * cutlass.Int32(BUF_WORDS)
            _wait(kv_full.data_ptr() + b, u % cutlass.Int32(2))
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            dkr = _smem_desc(kvb + ROPE_CHUNK * CHUNK_WORDS, 16, 1024)
            dqr = _smem_desc(sQ.data_ptr() + ROPE_CHUNK * (Q_CHUNK_BYTES // 4), 16, 1024)
            for step in cutlass.range_constexpr(2):
                for half in cutlass.range_constexpr(2):
                    s_tmem = cutlass.inttoptr(s_tm0 + half * N_MMA, 6, cutlass.Float32)
                    kb: cutlass.Constexpr[int] = 2 * half + step
                    if prims.elect_sync():
                        prims.tcgen05_mma(
                            prims.Tcgen05MMAKind.F16,
                            prims.CTAGroup.CTA_1,
                            s_tmem,
                            dkr.advance_start_address(kb * 32),
                            dqr.advance_start_address(kb * 32),
                            idesc_qk,
                            step != 0,
                        )
            for j2 in cutlass.range_constexpr(4):
                for kb in cutlass.range_constexpr(4):
                    for half in cutlass.range_constexpr(2):
                        c: cutlass.Constexpr[int] = 2 * j2 + half
                        s_tmem = cutlass.inttoptr(s_tm0 + half * N_MMA, 6, cutlass.Float32)
                        dk = _smem_desc(kvb + c * CHUNK_WORDS, 16, 1024)
                        dq = _smem_desc(sQ.data_ptr() + c * (Q_CHUNK_BYTES // 4), 16, 1024)
                        if prims.elect_sync():
                            prims.tcgen05_mma(
                                prims.Tcgen05MMAKind.F16,
                                prims.CTAGroup.CTA_1,
                                s_tmem,
                                dk.advance_start_address(kb * 32),
                                dq.advance_start_address(kb * 32),
                                idesc_qk,
                                True,
                            )
            if prims.elect_sync():
                prims.tcgen05_commit(s_full.data_ptr() + sst, group=prims.CTAGroup.CTA_1)
            prims.bar_warp_sync(0xFFFFFFFF)

    # =====================================================================================
    # W11: PV. O^T[d, h] += V^T[d, tok] . P^T[tok, h] per 128-column stripe; V^T is the
    # dequantized NoPE tile read MN-major (two 64-column chunks 16 KB apart).
    # When fast_idx=True, W11 first issues the odd raw TMA gathers in parallel with W10
    # (decoupled from W9's tma_q/sQ zeroing), long before p_full[0] can arrive.
    # =====================================================================================
    if warp == W_PV:
        if cutlass.const_expr(fast_idx and num_kt <= 2):
            for kt in cutlass.range(0, num_kt, 1, unroll=1):
                _wait(idx_full.data_ptr() + kt, cutlass.Int32(0))
                _issue_tile_raw(
                    kt,
                    kt,
                    1,
                    lane,
                    sIdx,
                    raw_full,
                    raw_empty,
                    sRaw,
                    tma_raw,
                    num_raw,
                    num_kt == 1,
                    kv_hint,
                )
        idesc_pv = prims.Tcgen05InstrDesc.build(
            c_dtype=cutlass.Float32,
            a_dtype=cutlass.BFloat16,
            b_dtype=cutlass.BFloat16,
            n_dim=N_MMA,
            m_dim=128,
            a_major=1,
            b_major=0,
        )
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            pst = kt % cutlass.Int32(st_p)
            pph = (kt // cutlass.Int32(st_p)) % cutlass.Int32(2)
            _wait(p_full.data_ptr() + pst, pph)
            if cutlass.const_expr(num_kt > 1):
                _wait(o_empty, kt % cutlass.Int32(2))
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            b = kt % cutlass.Int32(num_bufs)
            kvb = sKV.data_ptr() + b * cutlass.Int32(BUF_WORDS)
            dp = _smem_desc(sP.data_ptr() + pst * cutlass.Int32(N_MMA * 64), 16, 1024)
            for s in cutlass.range_constexpr(NUM_STRIPES):
                o_tmem = cutlass.inttoptr(tmem_raw + tmem_o + s * N_MMA, 6, cutlass.Float32)
                dv = _smem_desc(kvb + 2 * s * CHUNK_WORDS, CHUNK_BYTES, 1024)
                for kk in cutlass.range_constexpr(BT // 16):
                    if prims.elect_sync():
                        prims.tcgen05_mma(
                            prims.Tcgen05MMAKind.F16,
                            prims.CTAGroup.CTA_1,
                            o_tmem,
                            dv.advance_start_address(kk * 2048),
                            dp.advance_start_address(kk * 32),
                            idesc_pv,
                            (kt > cutlass.Int32(0)) or (kk != 0),
                        )
            if prims.elect_sync():
                if cutlass.const_expr(num_kt > 1):
                    prims.tcgen05_commit(kv_empty.data_ptr() + b, group=prims.CTAGroup.CTA_1)
                    prims.tcgen05_commit(p_empty.data_ptr() + pst, group=prims.CTAGroup.CTA_1)
                prims.tcgen05_commit(o_full, group=prims.CTAGroup.CTA_1)
            prims.bar_warp_sync(0xFFFFFFFF)

    # =====================================================================================
    # W0-3: online softmax, one token per thread (TMEM lane), 16 heads per thread.
    # =====================================================================================
    if warp < 4:
        # M = 64 accumulator: token 16*warp + lane on lanes 0..15 of the warp's quadrant.
        t = warp * cutlass.Int32(16) + lane % cutlass.Int32(16)
        live = cutlass.Int32(1)
        if lane >= cutlass.Int32(16):
            live = cutlass.Int32(0)
        base = prims.TmemAddr(tmem_raw)
        my_lane_addr = ((base.row_id + warp * cutlass.Int32(32)) << cutlass.Int32(16)) | base.col_id
        neg_inf = cutlass.Float32(-float("inf"))
        mi = cutlass.Vector.from_elements(
            tuple(cutlass.Float32(MAX_INIT) for _ in range(N_MMA)), dtype=cutlass.Float32
        )
        real_mi = cutlass.Vector.from_elements(
            tuple(neg_inf for _ in range(N_MMA)), dtype=cutlass.Float32
        )
        p_byte = t * cutlass.Int32(2)
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            sst = kt % cutlass.Int32(st_s)
            sph = (kt // cutlass.Int32(st_s)) % cutlass.Int32(2)
            idx_st = kt % cutlass.Int32(st_i)
            idx_ph = (kt // cutlass.Int32(st_i)) % cutlass.Int32(2)
            _wait(idx_full.data_ptr() + idx_st, idx_ph)
            valid = live
            if sIdx[idx_st * cutlass.Int32(BT) + t] == cutlass.Int32(-1):
                valid = cutlass.Int32(0)
            if cutlass.const_expr(not fast_idx and num_kt > 1):
                prims.bar_warp_sync(0xFFFFFFFF)
                if prims.elect_sync():
                    prims.mbarrier_arrive(idx_empty.data_ptr() + idx_st)
            _wait(s_full.data_ptr() + sst, sph)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            raw = prims.tcgen05_ld(
                "32x32b",
                cutlass.inttoptr(my_lane_addr + sst * cutlass.Int32(S_COLS), 6, cutlass.Float32),
                num=S_COLS,
            )
            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            if cutlass.const_expr(num_kt > 1):
                prims.bar_warp_sync(0xFFFFFFFF)
                if prims.elect_sync():
                    prims.mbarrier_arrive(s_empty.data_ptr() + sst)
            # The two QK half-sums added (ku::float2_add); invalid tokens masked to -inf.
            sv = [
                _sel_lit(valid, _add_rn(raw[h], raw[N_MMA + h]), F32_NEG_INF) for h in range(N_MMA)
            ]
            # Per-head max over this tile's 128 tokens.
            hmax = _max_scatter16(sv, lane)
            mbuf = (kt % cutlass.Int32(2)) * cutlass.Int32(4 * N_MMA) + warp * cutlass.Int32(N_MMA)
            if lane % cutlass.Int32(2) == cutlass.Int32(0):
                sMax[mbuf + (lane >> cutlass.Int32(1))] = hmax
            prims.barrier_cta_sync(BAR_SOFTMAX, thread_count=128)
            mb0 = (kt % cutlass.Int32(2)) * cutlass.Int32(4 * N_MMA)
            cur = []
            for h in cutlass.range_constexpr(N_MMA):
                m = sMax[mb0 + h]
                for w in cutlass.range_constexpr(1, 4):
                    m = _fmax(m, sMax[mb0 + w * N_MMA + h])
                cur.append(_mul_ftz(m, scale_log2))
            # FlashMLA's lazy rescale: move the running max only when some head's tile max
            # exceeds it by more than 6 (log2 units); all live heads vote together.
            should = cutlass.Int32(0)
            for h in cutlass.range_constexpr(num_heads):
                should = should | _cmp_i32("gt", _sub_ftz(cur[h], mi[h]), F32_SIX)
            new_max = [_sel(should, _fmax(cur[h], mi[h]), mi[h]) for h in range(N_MMA)]
            # exp2(0) is exactly 1: heads (or tiles) that keep their max get factor 1.
            sfo = [_ex2(_sub_ftz(mi[h], new_max[h])) for h in range(N_MMA)]
            real_mi = cutlass.Vector.from_elements(
                tuple(_fmax(real_mi[h], cur[h]) for h in range(N_MMA)), dtype=cutlass.Float32
            )
            mi = cutlass.Vector.from_elements(tuple(new_max), dtype=cutlass.Float32)
            pv = [_ex2(_fma_rn(sv[h], scale_log2, -new_max[h])) for h in range(N_MMA)]
            # P^T [h][tok] bf16, K-major SW128 (one 64-token atom per head row).
            pst = kt % cutlass.Int32(st_p)
            pph = (kt // cutlass.Int32(st_p)) % cutlass.Int32(2)
            if cutlass.const_expr(num_kt > 1):
                _wait(p_empty.data_ptr() + pst, pph ^ cutlass.Int32(1))
            p_katom = pst * cutlass.Int32(N_MMA * 64)
            for h2 in cutlass.range_constexpr(N_MMA // 2):
                pk = _bf16x2(pv[2 * h2], pv[2 * h2 + 1])
                for e in cutlass.range_constexpr(2):
                    h: cutlass.Constexpr[int] = 2 * h2 + e
                    piece = (p_byte // cutlass.Int32(16)) ^ cutlass.Int32(h % 8)
                    elt = (
                        p_katom
                        + cutlass.Int32(h * 64)
                        + piece * cutlass.Int32(8)
                        + (p_byte % cutlass.Int32(16)) // cutlass.Int32(2)
                    )
                    if live != cutlass.Int32(0):
                        sP[elt] = cutlass.Int16(
                            (pk >> cutlass.Int32(16 * e)) & cutlass.Int32(0xFFFF)
                        )
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            prims.bar_warp_sync(0xFFFFFFFF)
            if prims.elect_sync():
                prims.mbarrier_arrive(p_full.data_ptr() + pst)
            # Hand-off to the correction warps: the fp32 P of this tile (they sum it in
            # FlashMLA's order), the factor on the old O and l, and whether O is rescaled.
            cst = kt % cutlass.Int32(ST_C)
            cph = (kt // cutlass.Int32(ST_C)) % cutlass.Int32(2)
            if cutlass.const_expr(num_kt > 1):
                _wait(c_empty.data_ptr() + cst, cph ^ cutlass.Int32(1))
            if live != cutlass.Int32(0):
                for h in cutlass.range_constexpr(N_MMA):
                    sPf[cutlass.Int32(h * PF_STRIDE) + t] = pv[h]
            if cutlass.const_expr(num_kt > 1):
                if warp == 0:
                    if lane == cutlass.Int32(0):
                        for h in cutlass.range_constexpr(N_MMA):
                            sCorr[cst * cutlass.Int32(N_MMA) + h] = sfo[h]
                        sFlag[cst] = should
            prims.bar_warp_sync(0xFFFFFFFF)
            if prims.elect_sync():
                prims.mbarrier_arrive(c_full.data_ptr() + cst)
        # Final max. No valid index at all: max = -inf, and l = 0 (FlashMLA).
        if tidx == cutlass.Int32(0):
            for h in cutlass.range_constexpr(N_MMA):
                has = _cmp_i32("ne", real_mi[h], F32_NEG_INF)
                sFin[h] = _sel_lit(has, mi[h], F32_NEG_INF)
            prims.mbarrier_arrive(fin_full)

    # =====================================================================================
    # W4-7: the O rescale per tile, the softmax denominator, then the epilogue. Thread = TMEM
    # lane = latent column of every 128-column O stripe.
    # =====================================================================================
    if warp >= W_CORR0 and warp < W_QK:
        cw = warp - cutlass.Int32(W_CORR0)
        col = cw * cutlass.Int32(32) + lane
        base = prims.TmemAddr(tmem_raw)
        my_addr = ((base.row_id + cw * cutlass.Int32(32)) << cutlass.Int32(16)) | base.col_id
        # Warps 4 and 5 keep FlashMLA's denominator: warp 4 the tokens 0-31 of every tile, warp
        # 5 the tokens 32-63; lane = 2 * head + parity (even or odd tokens).
        lh = lane >> cutlass.Int32(1)
        lpar = lane & cutlass.Int32(1)
        pf0 = lh * cutlass.Int32(PF_STRIDE) + cw * cutlass.Int32(32) + lpar
        li_part = cutlass.Float32(0.0)
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            cst = kt % cutlass.Int32(ST_C)
            cph = (kt // cutlass.Int32(ST_C)) % cutlass.Int32(2)
            _wait(c_full.data_ptr() + cst, cph)
            if cutlass.const_expr(num_kt == 1):
                if cw < cutlass.Int32(2):
                    tsum = sPf[pf0]
                    for i2 in cutlass.range_constexpr(1, 16):
                        tsum = _add_rn(tsum, sPf[pf0 + cutlass.Int32(2 * i2)])
                    li_part = _add_ftz(tsum, _shfl_bfly(tsum, 1))
            else:
                flag = sFlag[cst]
                corr = (sCorr.data_ptr() + cst * cutlass.Int32(N_MMA)).load(
                    count=N_MMA, alignment=16
                )
                if cw < cutlass.Int32(2):
                    # ku::float2_add chain from 0: d0 + d2 + ... (exact first add), in token order.
                    tsum = sPf[pf0]
                    for i2 in cutlass.range_constexpr(1, 16):
                        tsum = _add_rn(tsum, sPf[pf0 + cutlass.Int32(2 * i2)])
                    sfo_h = sCorr[cst * cutlass.Int32(N_MMA) + lh]
                    both = _add_ftz(tsum, _shfl_bfly(tsum, 1))
                    li_part = _fma_ftz(li_part, sfo_h, both)
                prims.bar_warp_sync(0xFFFFFFFF)
                if prims.elect_sync():
                    prims.mbarrier_arrive(c_empty.data_ptr() + cst)
                if kt > cutlass.Int32(0):
                    _wait(o_full, (kt - cutlass.Int32(1)) % cutlass.Int32(2))
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    if flag != cutlass.Int32(0):
                        for s in cutlass.range_constexpr(NUM_STRIPES):
                            tp = cutlass.inttoptr(my_addr + tmem_o + s * N_MMA, 6, cutlass.Float32)
                            ov = prims.tcgen05_ld("32x32b", tp, num=N_MMA)
                            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                            nv = cutlass.Vector.from_elements(
                                tuple(_mul_rn(ov[h], corr[h]) for h in range(N_MMA)),
                                dtype=cutlass.Float32,
                            )
                            prims.tcgen05_st("32x32b", tp, nv)
                        prims.tcgen05_wait(prims.Tcgen05Wait.STORE)
                    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                prims.bar_warp_sync(0xFFFFFFFF)
                if prims.elect_sync():
                    prims.mbarrier_arrive(o_empty)
        _wait(o_full, (cutlass.Int32(num_kt) - cutlass.Int32(1)) % cutlass.Int32(2))
        _wait(fin_full, 0)
        if cw < cutlass.Int32(2):
            if lpar == cutlass.Int32(0):
                sLi[cw * cutlass.Int32(N_MMA) + lh] = li_part
        prims.barrier_cta_sync(BAR_CORR, thread_count=128)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        fin_m = sFin.data_ptr().load(count=N_MMA, alignment=16)
        # l = l(tokens 0-31) + l(tokens 32-63); 0 when no index was valid.
        fin_l = [
            _sel_lit(
                _cmp_i32("ne", fin_m[h], F32_NEG_INF), _add_ftz(sLi[h], sLi[N_MMA + h]), F32_ZERO
            )
            for h in range(N_MMA)
        ]
        osc = [
            _sel_lit(_cmp_i32("ne", fin_l[h], F32_ZERO), _rcp(fin_l[h]), F32_ZERO)
            for h in range(N_MMA)
        ]
        if cutlass.const_expr(num_splits == 1):
            optr = out.iterator.raw_ptr()
            obase = row * cutlass.Int32(num_heads * D_NOPE)
            for s in cutlass.range_constexpr(NUM_STRIPES):
                tp = cutlass.inttoptr(my_addr + tmem_o + s * N_MMA, 6, cutlass.Float32)
                ov = prims.tcgen05_ld("32x32b", tp, num=N_MMA)
                prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                for h2 in cutlass.range_constexpr(num_heads // 2):
                    pk = _bf16x2(
                        _mul_rn(ov[2 * h2], osc[2 * h2]), _mul_rn(ov[2 * h2 + 1], osc[2 * h2 + 1])
                    )
                    for e in cutlass.range_constexpr(2):
                        h: cutlass.Constexpr[int] = 2 * h2 + e
                        optr[obase + h * D_NOPE + s * 128 + col] = cutlass.Int16(
                            (pk >> cutlass.Int32(16 * e)) & cutlass.Int32(0xFFFF)
                        )
        else:
            # fp32 partial O / l into the (now idle) KV tile or global workspace,
            # lse = lg2(l) + max (FlashMLA).
            part = sKV
            for s in cutlass.range_constexpr(NUM_STRIPES):
                tp = cutlass.inttoptr(my_addr + tmem_o + s * N_MMA, 6, cutlass.Float32)
                ov = prims.tcgen05_ld("32x32b", tp, num=N_MMA)
                prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                for h in cutlass.range_constexpr(num_heads):
                    value = _mul_rn(ov[h], osc[h])
                    if cutlass.const_expr(global_partials):
                        offset = (
                            (cutlass.Int64(row) * cutlass.Int64(num_splits) + cutlass.Int64(split))
                            * cutlass.Int64(num_heads)
                            + cutlass.Int64(h)
                        ) * cutlass.Int64(516)
                        out.iterator.raw_ptr()[offset + cutlass.Int32(s * 128) + col] = value
                    else:
                        part[h * D_NOPE + s * 128 + col] = value
            if cw == cutlass.Int32(0) and lane < cutlass.Int32(1):
                for h in cutlass.range_constexpr(N_MMA):
                    lse = _add_ftz(_lg2(fin_l[h]), fin_m[h])
                    if cutlass.const_expr(global_partials):
                        if cutlass.const_expr(h < num_heads):
                            offset = (
                                (
                                    cutlass.Int64(row) * cutlass.Int64(num_splits)
                                    + cutlass.Int64(split)
                                )
                                * cutlass.Int64(num_heads)
                                + cutlass.Int64(h)
                            ) * cutlass.Int64(516)
                            out.iterator.raw_ptr()[offset + cutlass.Int32(512)] = lse
                    else:
                        sLse[h] = lse

    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    prims.barrier_cta_sync(0)
    if warp == W_PV:
        prims.tcgen05_dealloc(
            cutlass.inttoptr(tmem_raw, 6, cutlass.Float32), TMEM_COLS, group="cta_1"
        )
    if cutlass.const_expr(global_partials):
        prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)
    if cutlass.const_expr(num_splits > 1 and not global_partials):
        # FlashMLA's combine (smxx/decode/combine/combine.cu) over the cluster's partials:
        # each CTA merges 1/num_splits of the [heads x 512] output.
        prims.barrier_cluster_arrive()
        prims.barrier_cluster_wait()
        total4: cutlass.Constexpr[int] = num_heads * D_NOPE // 4
        per_cta4: cutlass.Constexpr[int] = total4 // num_splits
        iters: cutlass.Constexpr[int] = (per_cta4 + THREADS - 1) // THREADS
        part_local = sKV.data_ptr()
        for it in cutlass.range_constexpr(iters):
            v4 = split * cutlass.Int32(per_cta4) + tidx + cutlass.Int32(it * THREADS)
            if tidx + cutlass.Int32(it * THREADS) < cutlass.Int32(per_cta4):
                h = v4 // cutlass.Int32(D_NOPE // 4)
                d0 = (v4 % cutlass.Int32(D_NOPE // 4)) * cutlass.Int32(4)
                lses = []
                for p in cutlass.range_constexpr(num_splits):
                    peer_lse = prims.mapa(sLse.data_ptr(), cutlass.Int32(p))
                    lses.append(cutlass.Float32((peer_lse + h).load()))
                max_lse = lses[0]
                for p in cutlass.range_constexpr(1, num_splits):
                    max_lse = _fmax(max_lse, lses[p])
                max_lse = _sel_lit(_cmp_i32("ne", max_lse, F32_NEG_INF), max_lse, F32_ZERO)
                sum_lse = _butterfly_sum(
                    [_ex2(_sub_ftz(lses[p], max_lse)) for p in range(num_splits)]
                )
                global_lse = _sel_lit(
                    _cmp_i32("ne", sum_lse, F32_ZERO),
                    _add_ftz(_lg2(sum_lse), max_lse),
                    F32_POS_INF,
                )
                acc = []
                for p in cutlass.range_constexpr(num_splits):
                    w = _ex2(_sub_ftz(lses[p], global_lse))
                    peer_o = prims.mapa(part_local, cutlass.Int32(p))
                    o4 = (peer_o + h * cutlass.Int32(D_NOPE) + d0).load(count=4, alignment=16)
                    if cutlass.const_expr(p == 0):
                        acc = [_mul_into_zero(w, o4[e]) for e in range(4)]
                    else:
                        acc = [_fma_ftz(w, o4[e], acc[e]) for e in range(4)]
                lo = _bf16x2(acc[0], acc[1])
                hi = _bf16x2(acc[2], acc[3])
                ob = (row * cutlass.Int32(num_heads) + h) * cutlass.Int32(D_NOPE) + d0
                m16 = cutlass.Int32(0xFFFF)
                halves = (
                    lo & m16,
                    (lo >> cutlass.Int32(16)) & m16,
                    hi & m16,
                    (hi >> cutlass.Int32(16)) & m16,
                )
                (out.iterator.raw_ptr() + ob).store(
                    cutlass.Vector.from_elements(
                        tuple(cutlass.Int16(x) for x in halves), dtype=cutlass.Int16
                    ),
                    alignment=8,
                )
        prims.barrier_cluster_arrive()
        prims.barrier_cluster_wait()
        prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)


@cute.jit
def _launch(
    q: cute.Tensor,
    pool: cute.Tensor,
    indices: cute.Tensor,
    out: cute.Tensor,
    scale_log2: cutlass.Float32,
    stream: cuda_driver.CUstream,
    num_heads: cutlass.Constexpr[int],
    num_splits: cutlass.Constexpr[int],
    global_partials: cutlass.Constexpr[bool] = False,
    use_pdl: cutlass.Constexpr[bool] = True,
) -> None:
    rows = indices.shape[0]
    h_q = q.shape[1]
    # The query: the first `num_heads` of `h_q` heads, 64 dims per box (SW128).
    tma_q = cuda.create_tensor_map_tiled(
        global_address=q.iterator.toint(),
        dtype=cutlass.BFloat16,
        global_dims=[D_QK, h_q, rows],
        global_strides=[D_QK * 2 // 16, h_q * (D_QK * 2 // 16)],
        box_dims=[64, num_heads, 1],
        swizzle=cuda.TensorMapSwizzle.s128b,
    )
    # Whole pool rows, 82 x int64 a box; rows past the pool (the -1 slots) read as zeros.
    tma_raw = cuda.create_tensor_map_tiled(
        global_address=pool.iterator.toint(),
        dtype=cutlass.Int64,
        global_dims=[ROW_BYTES // 8, pool.shape[0]],
        global_strides=[ROW_BYTES // 16],
        box_dims=[ROW_BYTES // 8, 1],
        swizzle=cuda.TensorMapSwizzle.none,
    )
    cluster_splits: cutlass.Constexpr[int] = 1 if global_partials else num_splits
    zero_i32 = cutlass.Int32(0)
    _dsmla_decode_kernel(
        tma_q,
        tma_raw,
        indices,
        out,
        scale_log2,
        indices,
        indices,
        zero_i32,
        zero_i32,
        zero_i32,
        zero_i32,
        zero_i32,
        zero_i32,
        num_heads,
        num_splits,
        global_partials,
        False,
        False,
    ).launch(
        grid=(num_splits, 1, rows),
        block=(THREADS, 1, 1),
        cluster=(cluster_splits, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=use_pdl,
    )


@cute.jit
def _launch_direct(
    q: cute.Tensor,
    pool: cute.Tensor,
    indices: cute.Tensor,
    out: cute.Tensor,
    scale_log2: cutlass.Float32,
    req_id: cute.Tensor,
    block_table: cute.Tensor,
    block_size: cutlass.Int32,
    block_shift: cutlass.Int32,
    stride_factor: cutlass.Int32,
    layer_id: cutlass.Int32,
    stream: cuda_driver.CUstream,
    num_heads: cutlass.Constexpr[int],
    num_splits: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool] = True,
) -> None:
    rows = indices.shape[0]
    h_q = q.shape[1]
    tma_q = cuda.create_tensor_map_tiled(
        global_address=q.iterator.toint(),
        dtype=cutlass.BFloat16,
        global_dims=[D_QK, h_q, rows],
        global_strides=[D_QK * 2 // 16, h_q * (D_QK * 2 // 16)],
        box_dims=[64, num_heads, 1],
        swizzle=cuda.TensorMapSwizzle.s128b,
    )
    tma_raw = cuda.create_tensor_map_tiled(
        global_address=pool.iterator.toint(),
        dtype=cutlass.Int64,
        global_dims=[ROW_BYTES // 8, pool.shape[0]],
        global_strides=[ROW_BYTES // 16],
        box_dims=[ROW_BYTES // 8, 1],
        swizzle=cuda.TensorMapSwizzle.none,
    )
    max_blocks = cutlass.Int32(block_table.shape[1])
    bt_stride = cutlass.Int32(block_table.stride[0])
    _dsmla_decode_kernel(
        tma_q,
        tma_raw,
        indices,
        out,
        scale_log2,
        req_id,
        block_table,
        block_size,
        block_shift,
        stride_factor,
        layer_id,
        max_blocks,
        bt_stride,
        num_heads,
        num_splits,
        False,
        True,
        False,
    ).launch(
        grid=(num_splits, 1, rows),
        block=(THREADS, 1, 1),
        cluster=(num_splits, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=use_pdl,
    )


_COMPILED: dict[tuple[int, int, int, bool], Callable] = {}
_DIRECT_COMPILED: dict[tuple[int, int, int, bool], Callable] = {}


def compile_direct_variant(
    num_heads: int, num_splits: int, device_index: int, *, use_pdl: bool = True
) -> Callable:
    """Compile a cluster-combine decode variant with inline request-index-to-page-table lookup."""
    if num_heads not in SUPPORTED_HEADS or num_splits not in SUPPORTED_SPLITS:
        raise ValueError(f"no direct variant for {num_heads} heads and {num_splits} splits")
    key = (device_index, num_heads, num_splits, bool(use_pdl))
    if key not in _DIRECT_COMPILED:
        make = cute.runtime.make_fake_compact_tensor
        make_strided = cute.runtime.make_fake_tensor
        rows, h_q, n_rows = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
        req_rows = cute.sym_int64()
        bt_rows, bt_cols, bt_st0 = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
        cutlass.cuda.initialize_cuda_context(device_index)
        _DIRECT_COMPILED[key] = cute.compile(
            _launch_direct,
            make(cutlass.BFloat16, (rows, h_q, D_QK), stride_order=(2, 1, 0), assumed_align=16),
            make(cutlass.Uint8, (n_rows, ROW_BYTES), stride_order=(1, 0), assumed_align=16),
            make(cutlass.Int32, (rows, TOPK), stride_order=(1, 0), assumed_align=16),
            make(
                cutlass.Int16, (rows, num_heads, D_NOPE), stride_order=(2, 1, 0), assumed_align=16
            ),
            cutlass.Float32(0.0),
            make(cutlass.Int32, (req_rows,), assumed_align=4),
            make_strided(cutlass.Int32, (bt_rows, bt_cols), stride=(bt_st0, 1), assumed_align=4),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            num_heads,
            num_splits,
            bool(use_pdl),
            options="--enable-tvm-ffi --opt-level 2",
        )
    return _DIRECT_COMPILED[key]


def launch_direct(
    fn: Callable,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    *,
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    stride_factor: int,
    layer_id: int,
) -> torch.Tensor:
    """Run a compiled cluster-combine direct-index variant on the current stream."""
    pool = kv_cache.view(torch.uint8).view(-1, ROW_BYTES)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    bs = int(block_size)
    block_shift = (bs.bit_length() - 1) if (bs > 0 and (bs & (bs - 1)) == 0) else -1
    fn(
        q,
        pool,
        indices,
        out.view(torch.int16),
        scale_log2_of(softmax_scale),
        req_id,
        block_table,
        bs,
        block_shift,
        int(stride_factor),
        int(layer_id),
        stream,
    )
    return out


def compile_variant(
    num_heads: int, num_splits: int, device_index: int, *, use_pdl: bool = True
) -> Callable:
    """The launcher for `num_heads` real heads and `num_splits` CTAs per row, compiled once per
    process and device. Rows, the query's head count and the pool's row count are runtime."""
    key = (device_index, num_heads, num_splits, bool(use_pdl))
    if key not in _COMPILED:
        if num_heads not in SUPPORTED_HEADS or num_splits not in SUPPORTED_SPLITS:
            raise ValueError(f"no variant for {num_heads} heads and {num_splits} splits")
        make = cute.runtime.make_fake_compact_tensor
        rows, h_q, n_rows = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
        cutlass.cuda.initialize_cuda_context(device_index)
        _COMPILED[key] = cute.compile(
            _launch,
            make(cutlass.BFloat16, (rows, h_q, D_QK), stride_order=(2, 1, 0), assumed_align=16),
            make(cutlass.Uint8, (n_rows, ROW_BYTES), stride_order=(1, 0), assumed_align=16),
            make(cutlass.Int32, (rows, TOPK), stride_order=(1, 0), assumed_align=16),
            make(
                cutlass.Int16, (rows, num_heads, D_NOPE), stride_order=(2, 1, 0), assumed_align=16
            ),
            cutlass.Float32(0.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            num_heads,
            num_splits,
            False,
            bool(use_pdl),
            options="--enable-tvm-ffi --opt-level 2",
        )
    return _COMPILED[key]


def pick_splits(batch: int, num_sms: int) -> int:
    """CTAs per row (the cluster size) for a batch of `batch` rows. Measured on GB300
    at 8.7K and 32K contexts: an 8-CTA cluster stops paying past ~15 rows, a 4-CTA one past ~38,
    two past ~76; the bounds scale with the SM count."""
    per = num_sms / 152.0
    if batch <= 15 * per:
        return 8
    if batch <= 38 * per:
        return 4
    if batch <= 76 * per:
        return 2
    return 1


def launch(
    fn: Callable,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Run a compiled variant on the current stream; `out` written and returned."""
    pool = kv_cache.view(torch.uint8).view(-1, ROW_BYTES)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    fn(q, pool, indices, out.view(torch.int16), scale_log2_of(softmax_scale), stream)
    return out


@cute.kernel
def _global_combine_kernel(
    partials: cute.Tensor,
    out: cute.Tensor,
    num_heads: cutlass.Constexpr[int],
    num_splits: cutlass.Constexpr[int],
) -> None:
    """Merge independent CTA partials with the cluster combine's FP32 arithmetic."""
    tidx, _, _ = cute.arch.thread_idx()
    row, head, _ = cute.arch.block_idx()
    prims.griddepcontrol(prims.GridDepAction.WAIT)
    ptr = partials.iterator.raw_ptr()
    base = (
        cutlass.Int64(row) * cutlass.Int64(num_splits * num_heads) + cutlass.Int64(head)
    ) * cutlass.Int64(516)
    lses = [
        cutlass.Float32(ptr[base + cutlass.Int32(p * num_heads * 516 + 512)])
        for p in range(num_splits)
    ]
    max_lse = lses[0]
    for p in cutlass.range_constexpr(1, num_splits):
        max_lse = _fmax(max_lse, lses[p])
    max_lse = _sel_lit(_cmp_i32("ne", max_lse, F32_NEG_INF), max_lse, F32_ZERO)
    sum_lse = _butterfly_sum([_ex2(_sub_ftz(lses[p], max_lse)) for p in range(num_splits)])
    global_lse = _sel_lit(
        _cmp_i32("ne", sum_lse, F32_ZERO), _add_ftz(_lg2(sum_lse), max_lse), F32_POS_INF
    )
    acc = []
    for p in cutlass.range_constexpr(num_splits):
        weight = _ex2(_sub_ftz(lses[p], global_lse))
        offset = base + cutlass.Int32(p * num_heads * 516) + tidx * cutlass.Int32(4)
        o4 = (ptr + offset).load(count=4, alignment=16)
        if cutlass.const_expr(p == 0):
            acc = [_mul_into_zero(weight, o4[e]) for e in range(4)]
        else:
            acc = [_fma_ftz(weight, o4[e], acc[e]) for e in range(4)]
    lo, hi = _bf16x2(acc[0], acc[1]), _bf16x2(acc[2], acc[3])
    mask = cutlass.Int32(0xFFFF)
    halves = (
        lo & mask,
        (lo >> cutlass.Int32(16)) & mask,
        hi & mask,
        (hi >> cutlass.Int32(16)) & mask,
    )
    offset = (cutlass.Int64(row) * cutlass.Int64(num_heads) + cutlass.Int64(head)) * cutlass.Int64(
        D_NOPE
    ) + cutlass.Int64(tidx * 4)
    (out.iterator.raw_ptr() + offset).store(
        cutlass.Vector.from_elements(tuple(cutlass.Int16(x) for x in halves), dtype=cutlass.Int16),
        alignment=8,
    )
    prims.barrier_cta_sync(0)
    prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)


@cute.jit
def _launch_global_combine(
    partials: cute.Tensor,
    out: cute.Tensor,
    stream: cuda_driver.CUstream,
    num_heads: cutlass.Constexpr[int],
    num_splits: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool] = True,
) -> None:
    _global_combine_kernel(partials, out, num_heads, num_splits).launch(
        grid=(out.shape[0], num_heads, 1),
        block=(128, 1, 1),
        stream=stream,
        use_pdl=use_pdl,
    )


_GLOBAL_COMPILED: dict[tuple[int, int, int, bool], tuple[Callable, Callable]] = {}
_GLOBAL_DIRECT_COMPILED: dict[tuple[int, int, int, bool, bool], tuple[Callable, Callable]] = {}


@cute.jit
def _launch_global_direct_partial(
    q: cute.Tensor,
    pool: cute.Tensor,
    indices: cute.Tensor,
    workspace: cute.Tensor,
    scale_log2: cutlass.Float32,
    req_id: cute.Tensor,
    block_table: cute.Tensor,
    block_size: cutlass.Int32,
    block_shift: cutlass.Int32,
    stride_factor: cutlass.Int32,
    layer_id: cutlass.Int32,
    stream: cuda_driver.CUstream,
    num_heads: cutlass.Constexpr[int],
    num_splits: cutlass.Constexpr[int],
    evict_first_kv: cutlass.Constexpr[bool] = False,
    use_pdl: cutlass.Constexpr[bool] = True,
) -> None:
    rows = indices.shape[0]
    h_q = q.shape[1]
    tma_q = cuda.create_tensor_map_tiled(
        global_address=q.iterator.toint(),
        dtype=cutlass.BFloat16,
        global_dims=[D_QK, h_q, rows],
        global_strides=[D_QK * 2 // 16, h_q * (D_QK * 2 // 16)],
        box_dims=[64, num_heads, 1],
        swizzle=cuda.TensorMapSwizzle.s128b,
    )
    tma_raw = cuda.create_tensor_map_tiled(
        global_address=pool.iterator.toint(),
        dtype=cutlass.Int64,
        global_dims=[ROW_BYTES // 8, pool.shape[0]],
        global_strides=[ROW_BYTES // 16],
        box_dims=[ROW_BYTES // 8, 1],
        swizzle=cuda.TensorMapSwizzle.none,
    )
    max_blocks = cutlass.Int32(block_table.shape[1])
    bt_stride = cutlass.Int32(block_table.stride[0])
    _dsmla_decode_kernel(
        tma_q,
        tma_raw,
        indices,
        workspace,
        scale_log2,
        req_id,
        block_table,
        block_size,
        block_shift,
        stride_factor,
        layer_id,
        max_blocks,
        bt_stride,
        num_heads,
        num_splits,
        True,
        True,
        evict_first_kv,
    ).launch(
        grid=(num_splits, 1, rows),
        block=(THREADS, 1, 1),
        cluster=(1, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=use_pdl,
    )


@cute.kernel
def _dsmla_coop_direct_vup_kernel(
    tma_q: cutlass.GridConstant[cuda.TensorMap],
    tma_raw: cutlass.GridConstant[cuda.TensorMap],
    indices: cute.Tensor,
    ws_buf: cute.Tensor,
    lse_buf: cute.Tensor,
    scale_log2: cutlass.Float32,
    req_id: cute.Tensor,
    block_table: cute.Tensor,
    block_size: cutlass.Int32,
    block_shift: cutlass.Int32,
    stride_factor: cutlass.Int32,
    layer_id: cutlass.Int32,
    max_blocks: cutlass.Int32,
    bt_stride: cutlass.Int32,
    v_b: cute.Tensor,
    out_vup: cute.Tensor,
    bar_buf: cute.Tensor,
    num_heads: cutlass.Constexpr[int],
    num_splits: cutlass.Constexpr[int],
    evict_first_kv: cutlass.Constexpr[bool] = False,
) -> None:
    """Single-launch cooperative split-K SparseMLA decode + combine + V-up kernel (sm_100f).

    Preserves FlashMLA's exact FP32 arithmetic across split-K slices of 2048 top-k tokens:
      - Register-shuffled tile-0 page-table lookup + gather4 with zero sIdx stall, followed by
        16-warp parallel dequantization of tile 0 (4 warps per 16-token raw slot).
      - Dedicated sVb prefetch at PDL WAIT for num_kt == 1, or sKV reuse prefetched at o_full
        for num_kt > 1 (capped at 64 V-rows = 64 KB per bulk copy).
      - Real-head-only TMEM loads, softmax, and O correction (zero dummy-head work).
      - Head-major L2-coherent partial writes (`ws_buf` + contiguous `lse_buf`) into an early W4
        128B-padded monotonic per-row GPU barrier (`atom.add.release.gpu` / `ld.relaxed.gpu` +
        `fence.acquire.gpu`).
      - Batched-load 512-thread register-butterfly combine + bank-conflict-free V-up epilogue.
    """
    tidx, _, _ = cute.arch.thread_idx()
    warp = cute.arch.warp_idx()
    lane = tidx % cutlass.Int32(32)
    split, _, row = cute.arch.block_idx()

    num_kt: cutlass.Constexpr[int] = (TOPK // num_splits) // BT  # 1, 2, or 4
    num_bufs: cutlass.Constexpr[int] = 1 if num_kt == 1 else NUM_BUFS
    num_raw: cutlass.Constexpr[int] = RAW_PER_TILE if num_kt == 1 else NUM_RAW
    st_s: cutlass.Constexpr[int] = 1 if num_kt == 1 else ST_S
    st_p: cutlass.Constexpr[int] = 1 if num_kt == 1 else ST_P
    st_i: cutlass.Constexpr[int] = 1 if num_kt == 1 else ST_I
    tmem_o: cutlass.Constexpr[int] = st_s * S_COLS
    tok_base = row * cutlass.Int32(TOPK) + split * cutlass.Int32(TOPK // num_splits)

    vup_heads_per_cta: cutlass.Constexpr[int] = (
        num_heads // num_splits if num_heads > num_splits else 1
    )
    vup_ctas_per_head: cutlass.Constexpr[int] = (
        num_splits // num_heads if num_splits > num_heads else 1
    )
    v_total: cutlass.Constexpr[int] = 128 // vup_ctas_per_head
    has_ded_vb: cutlass.Constexpr[bool] = num_kt == 1
    v_chunk: cutlass.Constexpr[int] = 64 if v_total > 64 else v_total
    v_chunks: cutlass.Constexpr[int] = v_total // v_chunk
    v_bytes: cutlass.Constexpr[int] = v_chunk * D_NOPE * 2
    head_base = (
        split * cutlass.Int32(vup_heads_per_cta)
        if cutlass.const_expr(num_heads > num_splits)
        else split // cutlass.Int32(vup_ctas_per_head)
    )
    v_slot = (
        cutlass.Int32(0)
        if cutlass.const_expr(vup_ctas_per_head == 1)
        else (split % cutlass.Int32(vup_ctas_per_head)) * cutlass.Int32(v_total)
    )
    svb_words: cutlass.Constexpr[int] = (v_chunk * (D_NOPE // 2)) if has_ded_vb else 4

    sKV = cutlass.Array(
        cutlass.Float32, num_bufs * BUF_WORDS, space=cutlass.AddressSpace.smem, alignment=1024
    )
    sRaw = cutlass.Array(
        cutlass.Int32, num_raw * RAW_SLOT_WORDS, space=cutlass.AddressSpace.smem, alignment=1024
    )
    sVb = cutlass.Array(cutlass.Float32, svb_words, space=cutlass.AddressSpace.smem, alignment=1024)
    sQ = cutlass.Array(
        cutlass.Int32, 9 * Q_CHUNK_BYTES // 4, space=cutlass.AddressSpace.smem, alignment=1024
    )
    sP = cutlass.Array(
        cutlass.Int16, st_p * N_MMA * 64, space=cutlass.AddressSpace.smem, alignment=1024
    )
    sIdx = cutlass.Array(cutlass.Int32, st_i * BT, space=cutlass.AddressSpace.smem, alignment=16)
    sMax = cutlass.Array(
        cutlass.Float32, 2 * 4 * N_MMA, space=cutlass.AddressSpace.smem, alignment=16
    )
    sFin = cutlass.Array(cutlass.Float32, N_MMA, space=cutlass.AddressSpace.smem, alignment=16)
    sPf = cutlass.Array(
        cutlass.Float32, N_MMA * PF_STRIDE, space=cutlass.AddressSpace.smem, alignment=16
    )
    sLi = cutlass.Array(cutlass.Float32, 2 * N_MMA, space=cutlass.AddressSpace.smem, alignment=16)
    sCorr = cutlass.Array(
        cutlass.Float32, ST_C * N_MMA, space=cutlass.AddressSpace.smem, alignment=16
    )
    sFlag = cutlass.Array(cutlass.Int32, ST_C, space=cutlass.AddressSpace.smem)

    q_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    idx_full = cutlass.Array(cutlass.Int64, st_i, space=cutlass.AddressSpace.smem)
    raw_full = cutlass.Array(cutlass.Int64, num_raw, space=cutlass.AddressSpace.smem)
    raw_empty = cutlass.Array(cutlass.Int64, num_raw, space=cutlass.AddressSpace.smem)
    kv0_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    kv_full = cutlass.Array(cutlass.Int64, num_bufs, space=cutlass.AddressSpace.smem)
    kv_empty = cutlass.Array(cutlass.Int64, num_bufs, space=cutlass.AddressSpace.smem)
    s_full = cutlass.Array(cutlass.Int64, st_s, space=cutlass.AddressSpace.smem)
    s_empty = cutlass.Array(cutlass.Int64, st_s, space=cutlass.AddressSpace.smem)
    p_full = cutlass.Array(cutlass.Int64, st_p, space=cutlass.AddressSpace.smem)
    p_empty = cutlass.Array(cutlass.Int64, st_p, space=cutlass.AddressSpace.smem)
    c_full = cutlass.Array(cutlass.Int64, ST_C, space=cutlass.AddressSpace.smem)
    c_empty = cutlass.Array(cutlass.Int64, ST_C, space=cutlass.AddressSpace.smem)
    o_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    o_empty = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    fin_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    vb_bar = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    tmem_i32 = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)

    vb_base_addr = cutlass.Int64(v_b.iterator.toint())
    sVb_dst_ptr = sVb.data_ptr() if cutlass.const_expr(has_ded_vb) else sKV.data_ptr()
    sVb_addr = _smem_addr_u32(sVb_dst_ptr)
    vb_bar_addr = _smem_addr_u32(vb_bar.data_ptr())
    kv_hint = (
        _create_evict_first_policy() if cutlass.const_expr(evict_first_kv) else cutlass.Int64(0)
    )

    if warp == 0:
        if prims.elect_sync():
            prims.mbarrier_init(q_full, 1)
            prims.mbarrier_init(idx_full.data_ptr(), 4)
            for i in cutlass.range_constexpr(1, st_i):
                prims.mbarrier_init(idx_full.data_ptr() + i, 2)
            for i in cutlass.range_constexpr(num_raw):
                prims.mbarrier_init(raw_full.data_ptr() + i, 1)
                if cutlass.const_expr(num_kt > 1):
                    prims.mbarrier_init(raw_empty.data_ptr() + i, 4)
            prims.mbarrier_init(kv0_full, 16)
            for i in cutlass.range_constexpr(num_bufs):
                if cutlass.const_expr(num_kt > 1):
                    prims.mbarrier_init(kv_full.data_ptr() + i, 4)
                    prims.mbarrier_init(kv_empty.data_ptr() + i, 1)
            for i in cutlass.range_constexpr(st_s):
                prims.mbarrier_init(s_full.data_ptr() + i, 1)
                if cutlass.const_expr(num_kt > 1):
                    prims.mbarrier_init(s_empty.data_ptr() + i, 4)
            for i in cutlass.range_constexpr(st_p):
                prims.mbarrier_init(p_full.data_ptr() + i, 4)
                if cutlass.const_expr(num_kt > 1):
                    prims.mbarrier_init(p_empty.data_ptr() + i, 1)
            for i in cutlass.range_constexpr(ST_C):
                prims.mbarrier_init(c_full.data_ptr() + i, 4)
                if cutlass.const_expr(num_kt > 1):
                    prims.mbarrier_init(c_empty.data_ptr() + i, 4)
            prims.mbarrier_init(o_full, 1)
            if cutlass.const_expr(num_kt > 1):
                prims.mbarrier_init(o_empty, 4)
            prims.mbarrier_init(fin_full, 1)
            prims.mbarrier_init(vb_bar, 1)
    prims.fence_mbarrier_init()
    if warp == W_PV:
        prims.tcgen05_alloc(tmem_i32, TMEM_COLS, group="cta_1")
    prims.barrier_cta_sync(0)
    tmem_raw = tmem_i32.load()
    if warp == W_PV:
        prims.tcgen05_relinquish_alloc_permit(group="cta_1")

    prims.griddepcontrol(prims.GridDepAction.WAIT)

    if cutlass.const_expr(has_ded_vb):
        if warp == cutlass.Int32(0):
            if prims.elect_sync():
                prims.mbarrier_arrive_expect_tx(vb_bar, v_bytes)
                src0 = vb_base_addr + (
                    cutlass.Int64(head_base) * cutlass.Int64(128) + cutlass.Int64(v_slot)
                ) * cutlass.Int64(D_NOPE * 2)
                _cp_async_bulk_1d(sVb_addr, src0, cutlass.Int32(v_bytes), vb_bar_addr)
            prims.bar_warp_sync(0xFFFFFFFF)

    fast_bt_base = cutlass.Int64(0)
    fast_layer_off = cutlass.Int32(0)
    fast_block_mask = cutlass.Int32(0)
    req_val_f = cutlass.Int32(0)
    if cutlass.const_expr(num_kt == 1):
        is_fast_w = (warp >= cutlass.Int32(10)) & (warp < cutlass.Int32(14))
    elif cutlass.const_expr(num_kt == 2):
        is_fast_w = warp >= cutlass.Int32(10)
    else:
        is_fast_w = (warp >= cutlass.Int32(10)) | (warp < cutlass.Int32(4))
    if is_fast_w:
        req_val_f = req_id.iterator.raw_ptr()[row]
        fast_bt_base = cutlass.Int64(req_val_f) * cutlass.Int64(bt_stride)
        fast_layer_off = layer_id * block_size
        fast_block_mask = block_size - cutlass.Int32(1)

    if warp == W_IDX:
        if prims.elect_sync():
            prims.mbarrier_arrive_expect_tx(q_full, 9 * num_heads * 128)
            for c in cutlass.range_constexpr(9):
                prims.cp_async_bulk_tensor_shared_cta_global(
                    sQ.data_ptr() + c * (Q_CHUNK_BYTES // 4),
                    tma_q.get_ptr(),
                    [c * 64, 0, row],
                    q_full,
                )
        prims.bar_warp_sync(0xFFFFFFFF)

    if (warp >= cutlass.Int32(10)) & (warp < cutlass.Int32(14)):
        q_slot = warp - cutlass.Int32(10)
        slot_f = cutlass.Int32(-1)
        if lane < cutlass.Int32(RAW_TOK):
            idx_ptr_f = indices.iterator.raw_ptr()
            bt_ptr_f = block_table.iterator.raw_ptr()
            col_f = q_slot * cutlass.Int32(RAW_TOK) + lane
            tok_f = idx_ptr_f[tok_base + col_f]
            if tok_f >= cutlass.Int32(0):
                block_f = tok_f >> block_shift
                rem_f = tok_f & fast_block_mask
                if block_shift < cutlass.Int32(0):
                    block_f = tok_f // block_size
                    rem_f = tok_f - block_f * block_size
                if (req_val_f >= cutlass.Int32(0)) & (block_f < max_blocks):
                    base_f = bt_ptr_f[fast_bt_base + cutlass.Int64(block_f)]
                    if base_f >= cutlass.Int32(0):
                        slot_f = base_f * stride_factor + rem_f + fast_layer_off
        g_lane = lane & cutlass.Int32(3)
        r0 = _shfl_idx_i32(slot_f, g_lane * cutlass.Int32(4))
        r1 = _shfl_idx_i32(slot_f, g_lane * cutlass.Int32(4) + cutlass.Int32(1))
        r2 = _shfl_idx_i32(slot_f, g_lane * cutlass.Int32(4) + cutlass.Int32(2))
        r3 = _shfl_idx_i32(slot_f, g_lane * cutlass.Int32(4) + cutlass.Int32(3))
        if prims.elect_sync():
            prims.mbarrier_arrive_expect_tx(raw_full.data_ptr() + q_slot, RAW_SLOT_BYTES)
        prims.bar_warp_sync(0xFFFFFFFF)
        if lane < cutlass.Int32(RAW_TOK // 4):
            _tma_gather4_lanes(
                sRaw.data_ptr()
                + q_slot * cutlass.Int32(RAW_SLOT_WORDS)
                + lane * cutlass.Int32(RAW_GROUP_WORDS),
                tma_raw.get_ptr(),
                raw_full.data_ptr() + q_slot,
                cutlass.Int32(0),
                r0,
                r1,
                r2,
                r3,
                kv_hint,
            )
        if lane < cutlass.Int32(RAW_TOK):
            sIdx[q_slot * cutlass.Int32(RAW_TOK) + lane] = slot_f
        prims.bar_warp_sync(0xFFFFFFFF)
        if prims.elect_sync():
            prims.mbarrier_arrive(idx_full.data_ptr())

    if cutlass.const_expr(num_kt >= 2):
        is_extra_idx = (
            (warp >= cutlass.Int32(14))
            if cutlass.const_expr(num_kt == 2)
            else ((warp >= cutlass.Int32(14)) | (warp < cutlass.Int32(4)))
        )
        if is_extra_idx:
            idx_ptr_f = indices.iterator.raw_ptr()
            bt_ptr_f = block_table.iterator.raw_ptr()
            kt_f = cutlass.Int32(0)
            half_f = cutlass.Int32(0)
            if warp >= cutlass.Int32(14):
                kt_f = cutlass.Int32(1)
                half_f = warp - cutlass.Int32(14)
            else:
                kt_f = cutlass.Int32(2) + (warp >> cutlass.Int32(1))
                half_f = warp & cutlass.Int32(1)
            col_f = half_f * cutlass.Int32(32) + lane
            tok_f = idx_ptr_f[tok_base + kt_f * cutlass.Int32(BT) + col_f]
            slot_f = cutlass.Int32(-1)
            if tok_f >= cutlass.Int32(0):
                block_f = tok_f >> block_shift
                rem_f = tok_f & fast_block_mask
                if block_shift < cutlass.Int32(0):
                    block_f = tok_f // block_size
                    rem_f = tok_f - block_f * block_size
                if (req_val_f >= cutlass.Int32(0)) & (block_f < max_blocks):
                    base_f = bt_ptr_f[fast_bt_base + cutlass.Int64(block_f)]
                    if base_f >= cutlass.Int32(0):
                        slot_f = base_f * stride_factor + rem_f + fast_layer_off
            sIdx[kt_f * cutlass.Int32(BT) + col_f] = slot_f
            prims.bar_warp_sync(0xFFFFFFFF)
            if prims.elect_sync():
                prims.mbarrier_arrive(idx_full.data_ptr() + kt_f)

    # All 16 warps dequantize tile 0's 4 raw slots in parallel (4 warps per 16-token slot).
    dq_slot0 = warp >> cutlass.Int32(2)
    dq_tid0 = (warp & cutlass.Int32(3)) * cutlass.Int32(32) + lane
    _dequant_slot_runtime_4w(dq_slot0, dq_tid0, sRaw, raw_full, sKV)
    prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
    prims.bar_warp_sync(0xFFFFFFFF)
    if prims.elect_sync():
        if cutlass.const_expr(num_kt > 1):
            prims.mbarrier_arrive(raw_empty.data_ptr() + dq_slot0)
        prims.mbarrier_arrive(kv0_full)
    prims.bar_warp_sync(0xFFFFFFFF)

    if cutlass.const_expr(num_kt > 1):
        if cutlass.const_expr(num_kt == 2):
            # For num_kt == 2 (num_splits == 16), sKV[0] (72 KB) is dead as soon as kt=0's PV MMA
            # completes (kv_empty[0]), while W_IDX is idle. Prefetch v_b (<= 64 KB) into sKV[0]
            # immediately so HBM latency overlaps with all of kt=1 + W_CORR + barrier + combine.
            if warp == W_IDX:
                _wait(kv_empty.data_ptr(), cutlass.Int32(0))
                if prims.elect_sync():
                    prims.mbarrier_arrive_expect_tx(vb_bar, v_bytes)
                    src0 = vb_base_addr + (
                        cutlass.Int64(head_base) * cutlass.Int64(128) + cutlass.Int64(v_slot)
                    ) * cutlass.Int64(D_NOPE * 2)
                    _cp_async_bulk_1d(sVb_addr, src0, cutlass.Int32(v_bytes), vb_bar_addr)
                prims.bar_warp_sync(0xFFFFFFFF)
        if cutlass.const_expr(num_kt > 2):
            if warp == W_IDX:
                for kt in cutlass.range(1, num_kt, 1, unroll=1):
                    if kt == cutlass.Int32(2):
                        _wait(kv0_full, cutlass.Int32(0))
                    _wait(idx_full.data_ptr() + kt, cutlass.Int32(0))
                    _issue_tile_raw(
                        kt,
                        kt,
                        1,
                        lane,
                        sIdx,
                        raw_full,
                        raw_empty,
                        sRaw,
                        tma_raw,
                        num_raw,
                        False,
                        kv_hint,
                    )
        if warp == W_TMA:
            for kt in cutlass.range(1, num_kt, 1, unroll=1):
                if cutlass.const_expr(num_kt > 2):
                    if kt == cutlass.Int32(2):
                        _wait(kv0_full, cutlass.Int32(0))
                _wait(idx_full.data_ptr() + kt, cutlass.Int32(0))
                _issue_tile_raw(
                    kt,
                    kt,
                    0,
                    lane,
                    sIdx,
                    raw_full,
                    raw_empty,
                    sRaw,
                    tma_raw,
                    num_raw,
                    False,
                    kv_hint,
                )
        if warp >= W_DQ0:
            dq = tidx - cutlass.Int32(W_DQ0 * 32)
            t = dq >> cutlass.Int32(3)
            part = dq & cutlass.Int32(7)
            for kt in cutlass.range(1, num_kt, 1, unroll=1):
                b = kt % cutlass.Int32(num_bufs)
                u = kt // cutlass.Int32(num_bufs)
                kvb = b * cutlass.Int32(BUF_WORDS)
                for q in cutlass.range_constexpr(RAW_PER_TILE):
                    g = kt * cutlass.Int32(RAW_PER_TILE) + cutlass.Int32(q)
                    slot = g % cutlass.Int32(num_raw)
                    gph = (g // cutlass.Int32(num_raw)) % cutlass.Int32(2)
                    _wait(raw_full.data_ptr() + slot, gph)
                    if cutlass.const_expr(q == 0):
                        _wait(kv_empty.data_ptr() + b, (u % cutlass.Int32(2)) ^ cutlass.Int32(1))
                    rrow = (
                        slot * cutlass.Int32(RAW_SLOT_WORDS)
                        + (t >> cutlass.Int32(2)) * cutlass.Int32(RAW_GROUP_WORDS)
                        + (t & cutlass.Int32(3)) * cutlass.Int32(ROW_WORDS)
                    )
                    trow = cutlass.Int32(q * RAW_TOK) + t
                    sw = trow % cutlass.Int32(8)
                    sc = (sRaw.data_ptr() + rrow + cutlass.Int32(SCALE_WORD)).load(
                        count=4, alignment=16
                    )
                    pairs = [_scales_to_bf16x2(sc[0], sc[1]), _scales_to_bf16x2(sc[2], sc[3])]
                    for m in cutlass.range_constexpr(NUM_STRIPES):
                        sbits = (pairs[m // 2] >> cutlass.Int32(16 * (m % 2))) & cutlass.Int32(
                            0xFFFF
                        )
                        scale2 = sbits | (sbits << cutlass.Int32(16))
                        k = part + cutlass.Int32(8 * m)
                        raw4 = (sRaw.data_ptr() + rrow + k * cutlass.Int32(4)).load(
                            count=4, alignment=16
                        )
                        chunk = k >> cutlass.Int32(2)
                        flip = part >> cutlass.Int32(2)
                        for hh in cutlass.range_constexpr(2):
                            half = cutlass.Int32(hh) ^ flip
                            packed = []
                            for w in cutlass.range_constexpr(2):
                                word = _pick_word(raw4, half, w)
                                lo = prims.cvt_e4m3x2_word_to_bf16x2(word, 0)
                                hi = prims.cvt_e4m3x2_word_to_bf16x2(word, 16)
                                packed.append(prims.mul_bf16x2(lo, scale2))
                                packed.append(prims.mul_bf16x2(hi, scale2))
                            vec = cutlass.Vector.from_elements(tuple(packed), dtype=cutlass.Int32)
                            piece = (k & cutlass.Int32(3)) * cutlass.Int32(2) + half
                            dst = (
                                kvb
                                + chunk * cutlass.Int32(CHUNK_WORDS)
                                + trow * cutlass.Int32(32)
                                + ((piece ^ sw) * cutlass.Int32(4))
                            )
                            (sKV.data_ptr() + dst).store(vec.bitcast(cutlass.Float32), alignment=16)
                    rope4 = (
                        sRaw.data_ptr()
                        + rrow
                        + cutlass.Int32(SCALE_WORD + 4)
                        + part * cutlass.Int32(4)
                    ).load(count=4, alignment=16)
                    rdst = (
                        kvb
                        + cutlass.Int32(ROPE_CHUNK * CHUNK_WORDS)
                        + trow * cutlass.Int32(32)
                        + ((part ^ sw) * cutlass.Int32(4))
                    )
                    (sKV.data_ptr() + rdst).store(rope4.bitcast(cutlass.Float32), alignment=16)
                    prims.bar_warp_sync(0xFFFFFFFF)
                    if prims.elect_sync():
                        prims.mbarrier_arrive(raw_empty.data_ptr() + slot)
                prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                prims.bar_warp_sync(0xFFFFFFFF)
                if prims.elect_sync():
                    prims.mbarrier_arrive(kv_full.data_ptr() + b)

    if warp == W_QK:
        idesc_qk = prims.Tcgen05InstrDesc.build(
            c_dtype=cutlass.Float32,
            a_dtype=cutlass.BFloat16,
            b_dtype=cutlass.BFloat16,
            n_dim=N_MMA,
            m_dim=BT,
        )
        _wait(q_full, 0)
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            sst = kt % cutlass.Int32(st_s)
            sph = (kt // cutlass.Int32(st_s)) % cutlass.Int32(2)
            if cutlass.const_expr(num_kt > 1):
                _wait(s_empty.data_ptr() + sst, sph ^ cutlass.Int32(1))
            s_tm0 = tmem_raw + sst * cutlass.Int32(S_COLS)
            b = kt % cutlass.Int32(num_bufs)
            kvb = sKV.data_ptr() + b * cutlass.Int32(BUF_WORDS)
            if kt == cutlass.Int32(0):
                _wait(kv0_full, cutlass.Int32(0))
            else:
                kv_ph = cutlass.Int32(0)
                if kt == cutlass.Int32(3):
                    kv_ph = cutlass.Int32(1)
                _wait(kv_full.data_ptr() + b, kv_ph)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            if prims.elect_sync():
                dkr = _smem_desc(kvb + ROPE_CHUNK * CHUNK_WORDS, 16, 1024)
                dqr = _smem_desc(sQ.data_ptr() + ROPE_CHUNK * (Q_CHUNK_BYTES // 4), 16, 1024)
                for step in cutlass.range_constexpr(2):
                    for half in cutlass.range_constexpr(2):
                        s_tmem = cutlass.inttoptr(s_tm0 + half * N_MMA, 6, cutlass.Float32)
                        kb: cutlass.Constexpr[int] = 2 * half + step
                        prims.tcgen05_mma(
                            prims.Tcgen05MMAKind.F16,
                            prims.CTAGroup.CTA_1,
                            s_tmem,
                            dkr.advance_start_address(kb * 32),
                            dqr.advance_start_address(kb * 32),
                            idesc_qk,
                            step != 0,
                        )
                for j2 in cutlass.range_constexpr(4):
                    c0: cutlass.Constexpr[int] = 2 * j2
                    c1: cutlass.Constexpr[int] = 2 * j2 + 1
                    dk0 = _smem_desc(kvb + c0 * CHUNK_WORDS, 16, 1024)
                    dq0 = _smem_desc(sQ.data_ptr() + c0 * (Q_CHUNK_BYTES // 4), 16, 1024)
                    dk1 = _smem_desc(kvb + c1 * CHUNK_WORDS, 16, 1024)
                    dq1 = _smem_desc(sQ.data_ptr() + c1 * (Q_CHUNK_BYTES // 4), 16, 1024)
                    s_tmem0 = cutlass.inttoptr(s_tm0, 6, cutlass.Float32)
                    s_tmem1 = cutlass.inttoptr(s_tm0 + N_MMA, 6, cutlass.Float32)
                    for kb in cutlass.range_constexpr(4):
                        prims.tcgen05_mma(
                            prims.Tcgen05MMAKind.F16,
                            prims.CTAGroup.CTA_1,
                            s_tmem0,
                            dk0.advance_start_address(kb * 32),
                            dq0.advance_start_address(kb * 32),
                            idesc_qk,
                            True,
                        )
                        prims.tcgen05_mma(
                            prims.Tcgen05MMAKind.F16,
                            prims.CTAGroup.CTA_1,
                            s_tmem1,
                            dk1.advance_start_address(kb * 32),
                            dq1.advance_start_address(kb * 32),
                            idesc_qk,
                            True,
                        )
                prims.tcgen05_commit(s_full.data_ptr() + sst, group=prims.CTAGroup.CTA_1)
            prims.bar_warp_sync(0xFFFFFFFF)

    if warp == W_PV:
        if cutlass.const_expr(num_kt == 2):
            _wait(idx_full.data_ptr() + cutlass.Int32(1), cutlass.Int32(0))
            _issue_tile_raw(
                cutlass.Int32(1),
                cutlass.Int32(1),
                1,
                lane,
                sIdx,
                raw_full,
                raw_empty,
                sRaw,
                tma_raw,
                num_raw,
                False,
                kv_hint,
            )
        idesc_pv = prims.Tcgen05InstrDesc.build(
            c_dtype=cutlass.Float32,
            a_dtype=cutlass.BFloat16,
            b_dtype=cutlass.BFloat16,
            n_dim=N_MMA,
            m_dim=128,
            a_major=1,
            b_major=0,
        )
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            pst = kt % cutlass.Int32(st_p)
            pph = (kt // cutlass.Int32(st_p)) % cutlass.Int32(2)
            _wait(p_full.data_ptr() + pst, pph)
            if cutlass.const_expr(num_kt > 1):
                _wait(o_empty, kt % cutlass.Int32(2))
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            b = kt % cutlass.Int32(num_bufs)
            kvb = sKV.data_ptr() + b * cutlass.Int32(BUF_WORDS)
            if prims.elect_sync():
                dp = _smem_desc(sP.data_ptr() + pst * (N_MMA * 64), 16, 1024)
                for s in cutlass.range_constexpr(NUM_STRIPES):
                    o_tmem = cutlass.inttoptr(tmem_raw + tmem_o + s * N_MMA, 6, cutlass.Float32)
                    dv = _smem_desc(kvb + 2 * s * CHUNK_WORDS, CHUNK_BYTES, 1024)
                    for kk in cutlass.range_constexpr(BT // 16):
                        prims.tcgen05_mma(
                            prims.Tcgen05MMAKind.F16,
                            prims.CTAGroup.CTA_1,
                            o_tmem,
                            dv.advance_start_address(kk * 2048),
                            dp.advance_start_address(kk * 32),
                            idesc_pv,
                            (kt > cutlass.Int32(0)) or (kk != 0),
                        )
                if cutlass.const_expr(num_kt > 1):
                    prims.tcgen05_commit(kv_empty.data_ptr() + b, group=prims.CTAGroup.CTA_1)
                    prims.tcgen05_commit(p_empty.data_ptr() + pst, group=prims.CTAGroup.CTA_1)
                prims.tcgen05_commit(o_full, group=prims.CTAGroup.CTA_1)
            prims.bar_warp_sync(0xFFFFFFFF)
        if cutlass.const_expr((not has_ded_vb) and (num_kt != 2)):
            _wait(o_full, (cutlass.Int32(num_kt) - cutlass.Int32(1)) % cutlass.Int32(2))
            if prims.elect_sync():
                prims.mbarrier_arrive_expect_tx(vb_bar, v_bytes)
                src0 = vb_base_addr + (
                    cutlass.Int64(head_base) * cutlass.Int64(128) + cutlass.Int64(v_slot)
                ) * cutlass.Int64(D_NOPE * 2)
                _cp_async_bulk_1d(sVb_addr, src0, cutlass.Int32(v_bytes), vb_bar_addr)
            prims.bar_warp_sync(0xFFFFFFFF)

    if warp < 4:
        t = warp * cutlass.Int32(16) + lane % cutlass.Int32(16)
        live = cutlass.Int32(1)
        if lane >= cutlass.Int32(16):
            live = cutlass.Int32(0)
        base = prims.TmemAddr(tmem_raw)
        my_lane_addr = ((base.row_id + warp * cutlass.Int32(32)) << cutlass.Int32(16)) | base.col_id
        neg_inf = cutlass.Float32(-float("inf"))
        mi = cutlass.Vector.from_elements(
            tuple(cutlass.Float32(MAX_INIT) for _ in range(num_heads)), dtype=cutlass.Float32
        )
        real_mi = cutlass.Vector.from_elements(
            tuple(neg_inf for _ in range(num_heads)), dtype=cutlass.Float32
        )
        p_byte = t * cutlass.Int32(2)
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            idx_st = kt % cutlass.Int32(st_i)
            _wait(idx_full.data_ptr() + idx_st, cutlass.Int32(0))
            valid = live
            if sIdx[idx_st * cutlass.Int32(BT) + t] == cutlass.Int32(-1):
                valid = cutlass.Int32(0)
            sst = kt % cutlass.Int32(st_s)
            sph = (kt // cutlass.Int32(st_s)) % cutlass.Int32(2)
            _wait(s_full.data_ptr() + sst, sph)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            mb0 = (kt % cutlass.Int32(2)) * cutlass.Int32(4 * N_MMA)
            if cutlass.const_expr(num_heads == 16):
                raw = prims.tcgen05_ld(
                    "32x32b",
                    cutlass.inttoptr(
                        my_lane_addr + sst * cutlass.Int32(S_COLS), 6, cutlass.Float32
                    ),
                    num=S_COLS,
                )
                prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                if cutlass.const_expr(num_kt > 1):
                    prims.bar_warp_sync(0xFFFFFFFF)
                    if prims.elect_sync():
                        prims.mbarrier_arrive(s_empty.data_ptr() + sst)
                sv = [
                    _sel_lit(valid, _add_rn(raw[h], raw[N_MMA + h]), F32_NEG_INF) for h in range(16)
                ]
                hmax = _max_scatter16(sv, lane)
                if lane % cutlass.Int32(2) == cutlass.Int32(0):
                    sMax[mb0 + warp * cutlass.Int32(16) + (lane >> cutlass.Int32(1))] = hmax
            else:
                raw0 = prims.tcgen05_ld(
                    "32x32b",
                    cutlass.inttoptr(
                        my_lane_addr + sst * cutlass.Int32(S_COLS), 6, cutlass.Float32
                    ),
                    num=num_heads,
                )
                raw1 = prims.tcgen05_ld(
                    "32x32b",
                    cutlass.inttoptr(
                        my_lane_addr + sst * cutlass.Int32(S_COLS) + cutlass.Int32(N_MMA),
                        6,
                        cutlass.Float32,
                    ),
                    num=num_heads,
                )
                prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                if cutlass.const_expr(num_kt > 1):
                    prims.bar_warp_sync(0xFFFFFFFF)
                    if prims.elect_sync():
                        prims.mbarrier_arrive(s_empty.data_ptr() + sst)
                sv = [
                    _sel_lit(valid, _add_rn(raw0[h], raw1[h]), F32_NEG_INF)
                    for h in range(num_heads)
                ]
                for h in cutlass.range_constexpr(num_heads):
                    m = sv[h]
                    for off in cutlass.range_constexpr(4):
                        m = _fmax(m, _shfl_bfly(m, 8 >> off))
                    if lane == cutlass.Int32(0):
                        sMax[mb0 + warp * cutlass.Int32(num_heads) + cutlass.Int32(h)] = m
            prims.barrier_cta_sync(BAR_SOFTMAX, thread_count=128)
            cur = []
            for h in cutlass.range_constexpr(num_heads):
                m = sMax[mb0 + h]
                for w in cutlass.range_constexpr(1, 4):
                    m = _fmax(m, sMax[mb0 + w * num_heads + h])
                cur.append(_mul_ftz(m, scale_log2))
            should = cutlass.Int32(0)
            for h in cutlass.range_constexpr(num_heads):
                should = should | _cmp_i32("gt", _sub_ftz(cur[h], mi[h]), F32_SIX)
            new_max = [_sel(should, _fmax(cur[h], mi[h]), mi[h]) for h in range(num_heads)]
            sfo = [_ex2(_sub_ftz(mi[h], new_max[h])) for h in range(num_heads)]
            real_mi = cutlass.Vector.from_elements(
                tuple(_fmax(real_mi[h], cur[h]) for h in range(num_heads)), dtype=cutlass.Float32
            )
            mi = cutlass.Vector.from_elements(tuple(new_max), dtype=cutlass.Float32)
            pv = [_ex2(_fma_rn(sv[h], scale_log2, -new_max[h])) for h in range(num_heads)]
            pst = kt % cutlass.Int32(st_p)
            pph = (kt // cutlass.Int32(st_p)) % cutlass.Int32(2)
            if cutlass.const_expr(num_kt > 1):
                _wait(p_empty.data_ptr() + pst, pph ^ cutlass.Int32(1))
            for h2 in cutlass.range_constexpr(num_heads // 2):
                pk = _bf16x2(pv[2 * h2], pv[2 * h2 + 1])
                for e in cutlass.range_constexpr(2):
                    h: cutlass.Constexpr[int] = 2 * h2 + e
                    piece = (p_byte // cutlass.Int32(16)) ^ cutlass.Int32(h % 8)
                    elt = (
                        pst * cutlass.Int32(N_MMA * 64)
                        + cutlass.Int32(h * 64)
                        + piece * cutlass.Int32(8)
                        + (p_byte % cutlass.Int32(16)) // cutlass.Int32(2)
                    )
                    if live != cutlass.Int32(0):
                        sP[elt] = cutlass.Int16(
                            (pk >> cutlass.Int32(16 * e)) & cutlass.Int32(0xFFFF)
                        )
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            prims.bar_warp_sync(0xFFFFFFFF)
            if prims.elect_sync():
                prims.mbarrier_arrive(p_full.data_ptr() + pst)
            cst = kt % cutlass.Int32(ST_C)
            cph = (kt // cutlass.Int32(ST_C)) % cutlass.Int32(2)
            if cutlass.const_expr(num_kt > 1):
                _wait(c_empty.data_ptr() + cst, cph ^ cutlass.Int32(1))
            if live != cutlass.Int32(0):
                for h in cutlass.range_constexpr(num_heads):
                    sPf[cutlass.Int32(h * PF_STRIDE) + t] = pv[h]
            if cutlass.const_expr(num_kt > 1):
                if warp == 0 and lane == cutlass.Int32(0):
                    for h in cutlass.range_constexpr(num_heads):
                        sCorr[cst * cutlass.Int32(N_MMA) + h] = sfo[h]
                    sFlag[cst] = should
            prims.bar_warp_sync(0xFFFFFFFF)
            if prims.elect_sync():
                prims.mbarrier_arrive(c_full.data_ptr() + cst)
        if tidx == cutlass.Int32(0):
            for h in cutlass.range_constexpr(num_heads):
                has = _cmp_i32("ne", real_mi[h], F32_NEG_INF)
                sFin[h] = _sel_lit(has, mi[h], F32_NEG_INF)
            prims.mbarrier_arrive(fin_full)

    ws_base_i64 = cutlass.Int64(ws_buf.iterator.toint())
    lse_base_i64 = cutlass.Int64(lse_buf.iterator.toint())
    if warp >= W_CORR0 and warp < W_QK:
        cw = warp - cutlass.Int32(W_CORR0)
        col = cw * cutlass.Int32(32) + lane
        base = prims.TmemAddr(tmem_raw)
        my_addr = ((base.row_id + cw * cutlass.Int32(32)) << cutlass.Int32(16)) | base.col_id
        lh = lane >> cutlass.Int32(1)
        lpar = lane & cutlass.Int32(1)
        pf0 = lh * cutlass.Int32(PF_STRIDE) + cw * cutlass.Int32(32) + lpar
        li_part = cutlass.Float32(0.0)
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            cst = kt % cutlass.Int32(ST_C)
            cph = (kt // cutlass.Int32(ST_C)) % cutlass.Int32(2)
            _wait(c_full.data_ptr() + cst, cph)
            if cutlass.const_expr(num_kt == 1):
                if cw < cutlass.Int32(2):
                    tsum = cutlass.Float32(0.0)
                    if lh < cutlass.Int32(num_heads):
                        tsum = sPf[pf0]
                        for i2 in cutlass.range_constexpr(1, 16):
                            tsum = _add_rn(tsum, sPf[pf0 + cutlass.Int32(2 * i2)])
                    li_part = _add_ftz(tsum, _shfl_bfly(tsum, 1))
            else:
                flag = sFlag[cst]
                corr = (sCorr.data_ptr() + cst * cutlass.Int32(N_MMA)).load(
                    count=num_heads, alignment=16
                )
                if cw < cutlass.Int32(2):
                    tsum = cutlass.Float32(0.0)
                    sfo_h = cutlass.Float32(1.0)
                    if lh < cutlass.Int32(num_heads):
                        tsum = sPf[pf0]
                        for i2 in cutlass.range_constexpr(1, 16):
                            tsum = _add_rn(tsum, sPf[pf0 + cutlass.Int32(2 * i2)])
                        sfo_h = sCorr[cst * cutlass.Int32(N_MMA) + lh]
                    both = _add_ftz(tsum, _shfl_bfly(tsum, 1))
                    li_part = _fma_ftz(li_part, sfo_h, both)
                prims.bar_warp_sync(0xFFFFFFFF)
                if prims.elect_sync():
                    prims.mbarrier_arrive(c_empty.data_ptr() + cst)
                if kt > cutlass.Int32(0):
                    _wait(o_full, (kt - cutlass.Int32(1)) % cutlass.Int32(2))
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    if flag != cutlass.Int32(0):
                        for s in cutlass.range_constexpr(NUM_STRIPES):
                            tp = cutlass.inttoptr(my_addr + tmem_o + s * N_MMA, 6, cutlass.Float32)
                            ov = prims.tcgen05_ld("32x32b", tp, num=num_heads)
                            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                            nv = cutlass.Vector.from_elements(
                                tuple(_mul_rn(ov[h], corr[h]) for h in range(num_heads)),
                                dtype=cutlass.Float32,
                            )
                            prims.tcgen05_st("32x32b", tp, nv)
                        prims.tcgen05_wait(prims.Tcgen05Wait.STORE)
                    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                prims.bar_warp_sync(0xFFFFFFFF)
                if prims.elect_sync():
                    prims.mbarrier_arrive(o_empty)

        _wait(o_full, (cutlass.Int32(num_kt) - cutlass.Int32(1)) % cutlass.Int32(2))
        _wait(fin_full, 0)
        if cw < cutlass.Int32(2):
            if (lpar == cutlass.Int32(0)) & (lh < cutlass.Int32(num_heads)):
                sLi[cw * cutlass.Int32(N_MMA) + lh] = li_part
        prims.barrier_cta_sync(BAR_CORR, thread_count=128)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        fin_m = sFin.data_ptr().load(count=num_heads, alignment=16)
        fin_l = [
            _sel_lit(
                _cmp_i32("ne", fin_m[h], F32_NEG_INF),
                _add_ftz(sLi[h], sLi[N_MMA + h]),
                F32_ZERO,
            )
            for h in range(num_heads)
        ]
        osc = [
            _sel_lit(_cmp_i32("ne", fin_l[h], F32_ZERO), _rcp(fin_l[h]), F32_ZERO)
            for h in range(num_heads)
        ]
        if cw == cutlass.Int32(0) and lane < cutlass.Int32(1):
            for h in cutlass.range_constexpr(num_heads):
                lse = _add_ftz(_lg2(fin_l[h]), fin_m[h])
                lse_off = (
                    (cutlass.Int64(row) * cutlass.Int64(num_heads) + cutlass.Int64(h))
                    * cutlass.Int64(num_splits)
                    + cutlass.Int64(split)
                ) * cutlass.Int64(4)
                _st_global_cg_f32(lse_base_i64 + lse_off, lse)
        for s in cutlass.range_constexpr(NUM_STRIPES):
            tp = cutlass.inttoptr(my_addr + tmem_o + s * N_MMA, 6, cutlass.Float32)
            ov = prims.tcgen05_ld("32x32b", tp, num=num_heads)
            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
            for h in cutlass.range_constexpr(num_heads):
                val = _mul_rn(ov[h], osc[h])
                w_off = (
                    (
                        (cutlass.Int64(row) * cutlass.Int64(num_heads) + cutlass.Int64(h))
                        * cutlass.Int64(num_splits)
                        + cutlass.Int64(split)
                    )
                    * cutlass.Int64(D_NOPE)
                    + cutlass.Int64(s * 128)
                    + cutlass.Int64(col)
                ) * cutlass.Int64(4)
                _st_global_cg_f32(ws_base_i64 + w_off, val)

        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        prims.barrier_cta_sync(BAR_CORR, thread_count=128)
        if cw == cutlass.Int32(0) and lane == cutlass.Int32(0):
            bar_addr = cutlass.Int64(bar_buf.iterator.toint()) + cutlass.Int64(
                row * cutlass.Int32(COOP_BAR_ROW_STRIDE)
            ) * cutlass.Int64(4)
            old_cnt = _atom_add_release_gpu_u32(bar_addr, cutlass.Uint32(1))
            target_cnt = (old_cnt | cutlass.Uint32(num_splits - 1)) + cutlass.Uint32(1)
            while (_ld_relaxed_gpu_u32(bar_addr) - target_cnt) >= cutlass.Uint32(0x80000000):
                pass
            _fence_acquire_gpu()

    prims.barrier_cta_sync(0)

    ws_ptr = ws_buf.iterator.raw_ptr()
    lse_ptr = lse_buf.iterator.raw_ptr()
    out_vup_ptr = out_vup.iterator.raw_ptr()

    sub8 = lane & cutlass.Int32(7)
    grp4 = lane >> cutlass.Int32(3)
    col4 = (warp << cutlass.Int32(3)) | sub8
    splits_per_grp: cutlass.Constexpr[int] = num_splits // 4
    p_start = grp4 * cutlass.Int32(splits_per_grp)

    for hi in cutlass.range_constexpr(vup_heads_per_cta):
        h_cur = head_base + cutlass.Int32(hi)
        if cutlass.const_expr(hi > 0):
            if warp == cutlass.Int32(0):
                if prims.elect_sync():
                    prims.mbarrier_arrive_expect_tx(vb_bar, v_bytes)
                    src_h = vb_base_addr + (
                        cutlass.Int64(h_cur) * cutlass.Int64(128) + cutlass.Int64(v_slot)
                    ) * cutlass.Int64(D_NOPE * 2)
                    _cp_async_bulk_1d(sVb_addr, src_h, cutlass.Int32(v_bytes), vb_bar_addr)
                prims.bar_warp_sync(0xFFFFFFFF)
        lse_base_h = (
            cutlass.Int64(row) * cutlass.Int64(num_heads) + cutlass.Int64(h_cur)
        ) * cutlass.Int64(num_splits)
        lse_val = cutlass.Float32(-float("inf"))
        if lane < cutlass.Int32(num_splits):
            lse_val = cutlass.Float32(lse_ptr[lse_base_h + cutlass.Int64(lane)])
        my_w = _warp_lse_weights_reg(lse_val, lane, num_splits)

        w_vals = [_shfl_idx_f32(my_w, p_start + cutlass.Int32(dp)) for dp in range(splits_per_grp)]
        ws_head_base = (
            (cutlass.Int64(row) * cutlass.Int64(num_heads) + cutlass.Int64(h_cur))
            * cutlass.Int64(num_splits)
        ) * cutlass.Int64(D_NOPE)

        o_batches = []
        for dp in cutlass.range_constexpr(splits_per_grp):
            p = p_start + cutlass.Int32(dp)
            elem_off = (
                ws_head_base
                + cutlass.Int64(p) * cutlass.Int64(D_NOPE)
                + cutlass.Int64(col4 * cutlass.Int32(4))
            )
            o_batches.append((ws_ptr + elem_off).load(count=4, alignment=16))

        acc0 = _mul_into_zero(w_vals[0], o_batches[0][0])
        acc1 = _mul_into_zero(w_vals[0], o_batches[0][1])
        acc2 = _mul_into_zero(w_vals[0], o_batches[0][2])
        acc3 = _mul_into_zero(w_vals[0], o_batches[0][3])
        for dp in cutlass.range_constexpr(1, splits_per_grp):
            acc0 = _fma_ftz(w_vals[dp], o_batches[dp][0], acc0)
            acc1 = _fma_ftz(w_vals[dp], o_batches[dp][1], acc1)
            acc2 = _fma_ftz(w_vals[dp], o_batches[dp][2], acc2)
            acc3 = _fma_ftz(w_vals[dp], o_batches[dp][3], acc3)

        acc0 = _add_ftz(acc0, _shfl_bfly(acc0, 16))
        acc1 = _add_ftz(acc1, _shfl_bfly(acc1, 16))
        acc2 = _add_ftz(acc2, _shfl_bfly(acc2, 16))
        acc3 = _add_ftz(acc3, _shfl_bfly(acc3, 16))
        acc0 = _add_ftz(acc0, _shfl_bfly(acc0, 8))
        acc1 = _add_ftz(acc1, _shfl_bfly(acc1, 8))
        acc2 = _add_ftz(acc2, _shfl_bfly(acc2, 8))
        acc3 = _add_ftz(acc3, _shfl_bfly(acc3, 8))
        if grp4 == cutlass.Int32(0):
            sQ[col4 * cutlass.Int32(2)] = _bf16x2(acc0, acc1)
            sQ[col4 * cutlass.Int32(2) + cutlass.Int32(1)] = _bf16x2(acc2, acc3)
        prims.barrier_cta_sync(0)

        for vc in cutlass.range_constexpr(v_chunks):
            tma_step: cutlass.Constexpr[int] = hi * v_chunks + vc
            if cutlass.const_expr(vc > 0):
                if warp == cutlass.Int32(0):
                    if prims.elect_sync():
                        prims.mbarrier_arrive_expect_tx(vb_bar, v_bytes)
                        src_vc = vb_base_addr + (
                            cutlass.Int64(h_cur) * cutlass.Int64(128)
                            + cutlass.Int64(v_slot + cutlass.Int32(vc * v_chunk))
                        ) * cutlass.Int64(D_NOPE * 2)
                        _cp_async_bulk_1d(sVb_addr, src_vc, cutlass.Int32(v_bytes), vb_bar_addr)
                    prims.bar_warp_sync(0xFFFFFFFF)
            _wait(vb_bar.data_ptr(), cutlass.Int32(tma_step % 2))
            _vup_dot_and_store_fast(
                row,
                h_cur,
                v_slot + cutlass.Int32(vc * v_chunk),
                tidx,
                sVb_dst_ptr,
                sQ,
                sMax,
                out_vup_ptr,
                num_heads,
                v_chunk,
            )
            if cutlass.const_expr(tma_step + 1 < vup_heads_per_cta * v_chunks):
                prims.barrier_cta_sync(0)

    if warp == W_PV:
        prims.tcgen05_dealloc(
            cutlass.inttoptr(tmem_raw, 6, cutlass.Float32), TMEM_COLS, group="cta_1"
        )
    prims.barrier_cta_sync(0)
    prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)


@cute.jit
def _launch_coop_direct_vup(
    q: cute.Tensor,
    pool: cute.Tensor,
    indices: cute.Tensor,
    ws_buf: cute.Tensor,
    lse_buf: cute.Tensor,
    scale_log2: cutlass.Float32,
    req_id: cute.Tensor,
    block_table: cute.Tensor,
    block_size: cutlass.Int32,
    block_shift: cutlass.Int32,
    stride_factor: cutlass.Int32,
    layer_id: cutlass.Int32,
    v_b: cute.Tensor,
    out_vup: cute.Tensor,
    bar_buf: cute.Tensor,
    stream: cuda_driver.CUstream,
    num_heads: cutlass.Constexpr[int],
    num_splits: cutlass.Constexpr[int],
    evict_first_kv: cutlass.Constexpr[bool] = False,
    use_pdl: cutlass.Constexpr[bool] = True,
) -> None:
    rows = indices.shape[0]
    h_q = q.shape[1]
    tma_q = cuda.create_tensor_map_tiled(
        global_address=q.iterator.toint(),
        dtype=cutlass.BFloat16,
        global_dims=[D_QK, h_q, rows],
        global_strides=[D_QK * 2 // 16, h_q * (D_QK * 2 // 16)],
        box_dims=[64, num_heads, 1],
        swizzle=cuda.TensorMapSwizzle.s128b,
    )
    tma_raw = cuda.create_tensor_map_tiled(
        global_address=pool.iterator.toint(),
        dtype=cutlass.Int64,
        global_dims=[ROW_BYTES // 8, pool.shape[0]],
        global_strides=[ROW_BYTES // 16],
        box_dims=[ROW_BYTES // 8, 1],
        swizzle=cuda.TensorMapSwizzle.none,
    )
    max_blocks = cutlass.Int32(block_table.shape[1])
    bt_stride = cutlass.Int32(block_table.stride[0])
    _dsmla_coop_direct_vup_kernel(
        tma_q,
        tma_raw,
        indices,
        ws_buf,
        lse_buf,
        scale_log2,
        req_id,
        block_table,
        block_size,
        block_shift,
        stride_factor,
        layer_id,
        max_blocks,
        bt_stride,
        v_b,
        out_vup,
        bar_buf,
        num_heads,
        num_splits,
        evict_first_kv,
    ).launch(
        grid=(num_splits, 1, rows),
        block=(THREADS, 1, 1),
        cluster=(1, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=use_pdl,
    )


_COOP_DIRECT_VUP_COMPILED: dict[tuple[int, int, int, bool, bool], Callable] = {}


def compile_coop_direct_vup_variant(
    num_heads: int,
    num_splits: int,
    device_index: int,
    *,
    evict_first_kv: bool = False,
    use_pdl: bool = True,
) -> Callable:
    """Compile single-launch cooperative split-K direct decode + combine + V-up kernel."""
    if num_heads not in SUPPORTED_HEADS or num_splits not in (8, 16, 32):
        raise ValueError(
            f"no coop-direct-vup variant for {num_heads} heads and {num_splits} splits"
        )
    coop_direct_vup_smem_layout(num_heads, num_splits)
    key = (device_index, num_heads, num_splits, bool(evict_first_kv), bool(use_pdl))
    if key not in _COOP_DIRECT_VUP_COMPILED:
        make = cute.runtime.make_fake_compact_tensor
        make_strided = cute.runtime.make_fake_tensor
        rows, h_q, n_rows = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
        req_rows = cute.sym_int64()
        bt_rows, bt_cols, bt_st0 = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
        ws_len, lse_len, bar_len = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
        cutlass.cuda.initialize_cuda_context(device_index)
        ws_buf = make(cutlass.Float32, (ws_len,), assumed_align=16)
        lse_buf = make(cutlass.Float32, (lse_len,), assumed_align=16)
        v_b = make(
            cutlass.BFloat16, (num_heads * 128, D_NOPE), stride_order=(1, 0), assumed_align=16
        )
        out_vup = make(
            cutlass.Int32, (rows, num_heads, 64), stride_order=(2, 1, 0), assumed_align=16
        )
        bar_buf = make(cutlass.Int32, (bar_len,), assumed_align=16)
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False)
        _COOP_DIRECT_VUP_COMPILED[key] = cute.compile(
            _launch_coop_direct_vup,
            make(cutlass.BFloat16, (rows, h_q, D_QK), stride_order=(2, 1, 0), assumed_align=16),
            make(cutlass.Uint8, (n_rows, ROW_BYTES), stride_order=(1, 0), assumed_align=16),
            make(cutlass.Int32, (rows, TOPK), stride_order=(1, 0), assumed_align=16),
            ws_buf,
            lse_buf,
            cutlass.Float32(0.0),
            make(cutlass.Int32, (req_rows,), assumed_align=4),
            make_strided(cutlass.Int32, (bt_rows, bt_cols), stride=(bt_st0, 1), assumed_align=4),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            v_b,
            out_vup,
            bar_buf,
            stream,
            num_heads,
            num_splits,
            bool(evict_first_kv),
            bool(use_pdl),
            options="--enable-tvm-ffi --opt-level 2",
        )
    return _COOP_DIRECT_VUP_COMPILED[key]


def launch_coop_direct_vup(
    coop_fn: Callable,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    v_b_2d: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    workspace: torch.Tensor,
    bar_buf: torch.Tensor,
    *,
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    stride_factor: int,
    layer_id: int,
) -> torch.Tensor:
    """Run single-launch cooperative split-K direct decode + combine + V-up."""
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    pool = kv_cache.view(torch.uint8).view(-1, ROW_BYTES)
    bs = int(block_size)
    block_shift = (bs.bit_length() - 1) if (bs > 0 and (bs & (bs - 1)) == 0) else -1
    rows, num_splits, num_heads, _ = workspace.shape
    ws_flat = workspace.reshape(-1)
    ws_elems = rows * num_heads * num_splits * D_NOPE
    lse_elems = rows * num_heads * num_splits
    ws_buf = ws_flat[:ws_elems]
    lse_buf = ws_flat[ws_elems : ws_elems + lse_elems]
    coop_fn(
        q,
        pool,
        indices,
        ws_buf,
        lse_buf,
        scale_log2_of(softmax_scale),
        req_id,
        block_table,
        bs,
        block_shift,
        int(stride_factor),
        int(layer_id),
        v_b_2d,
        out.view(torch.int32).view(rows, -1, 64),
        bar_buf,
        stream,
    )
    return out


def compile_global_direct_variant(
    num_heads: int,
    num_splits: int,
    device_index: int,
    *,
    evict_first_kv: bool = False,
    use_pdl: bool = True,
) -> tuple[Callable, Callable]:
    """Compile cluster-free, zero-atomic split-K decode with inline req-index lookup + combine."""
    if num_heads not in SUPPORTED_HEADS or num_splits not in (4, 8, 16, 32):
        raise ValueError(f"no global-direct variant for {num_heads} heads and {num_splits} splits")
    key = (device_index, num_heads, num_splits, bool(evict_first_kv), bool(use_pdl))
    if key not in _GLOBAL_DIRECT_COMPILED:
        make = cute.runtime.make_fake_compact_tensor
        make_strided = cute.runtime.make_fake_tensor
        rows, h_q, n_rows = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
        req_rows = cute.sym_int64()
        bt_rows, bt_cols, bt_st0 = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
        cutlass.cuda.initialize_cuda_context(device_index)
        workspace = make(
            cutlass.Float32,
            (rows, num_splits, num_heads, 516),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        )
        output = make(
            cutlass.Int16, (rows, num_heads, D_NOPE), stride_order=(2, 1, 0), assumed_align=16
        )
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False)
        partial = cute.compile(
            _launch_global_direct_partial,
            make(cutlass.BFloat16, (rows, h_q, D_QK), stride_order=(2, 1, 0), assumed_align=16),
            make(cutlass.Uint8, (n_rows, ROW_BYTES), stride_order=(1, 0), assumed_align=16),
            make(cutlass.Int32, (rows, TOPK), stride_order=(1, 0), assumed_align=16),
            workspace,
            cutlass.Float32(0.0),
            make(cutlass.Int32, (req_rows,), assumed_align=4),
            make_strided(cutlass.Int32, (bt_rows, bt_cols), stride=(bt_st0, 1), assumed_align=4),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            stream,
            num_heads,
            num_splits,
            bool(evict_first_kv),
            bool(use_pdl),
            options="--enable-tvm-ffi --opt-level 2",
        )
        combine = cute.compile(
            _launch_global_combine,
            workspace,
            output,
            stream,
            num_heads,
            num_splits,
            bool(use_pdl),
            options="--enable-tvm-ffi --opt-level 2",
        )
        _GLOBAL_DIRECT_COMPILED[key] = (partial, combine)
    return _GLOBAL_DIRECT_COMPILED[key]


def launch_global_direct(
    fns: tuple[Callable, Callable],
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    workspace: torch.Tensor,
    *,
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    stride_factor: int,
    layer_id: int,
) -> torch.Tensor:
    """Run cluster-free zero-atomic split-K direct-index decode + 32-CTA combine."""
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    pool = kv_cache.view(torch.uint8).view(-1, ROW_BYTES)
    bs = int(block_size)
    block_shift = (bs.bit_length() - 1) if (bs > 0 and (bs & (bs - 1)) == 0) else -1
    partial, combine = fns
    partial(
        q,
        pool,
        indices,
        workspace,
        scale_log2_of(softmax_scale),
        req_id,
        block_table,
        bs,
        block_shift,
        int(stride_factor),
        int(layer_id),
        stream,
    )
    combine(workspace, out.view(torch.int16), stream)
    return out


def _compile_global_variant(
    num_heads: int, num_splits: int, device_index: int, *, use_pdl: bool = True
) -> tuple[Callable, Callable]:
    """Compile independent split CTAs and a separate FP32 combine launch."""
    if num_heads not in SUPPORTED_HEADS or num_splits not in (4, 8, 16, 32):
        raise ValueError(f"no global variant for {num_heads} heads and {num_splits} splits")
    key = (device_index, num_heads, num_splits, bool(use_pdl))
    if key not in _GLOBAL_COMPILED:
        make = cute.runtime.make_fake_compact_tensor
        rows, h_q, n_rows = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
        cutlass.cuda.initialize_cuda_context(device_index)
        workspace = make(
            cutlass.Float32,
            (rows, num_splits, num_heads, 516),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        )
        output = make(
            cutlass.Int16, (rows, num_heads, D_NOPE), stride_order=(2, 1, 0), assumed_align=16
        )
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False)
        partial = cute.compile(
            _launch,
            make(cutlass.BFloat16, (rows, h_q, D_QK), stride_order=(2, 1, 0), assumed_align=16),
            make(cutlass.Uint8, (n_rows, ROW_BYTES), stride_order=(1, 0), assumed_align=16),
            make(cutlass.Int32, (rows, TOPK), stride_order=(1, 0), assumed_align=16),
            workspace,
            cutlass.Float32(0.0),
            stream,
            num_heads,
            num_splits,
            True,
            bool(use_pdl),
            options="--enable-tvm-ffi --opt-level 2",
        )
        combine = cute.compile(
            _launch_global_combine,
            workspace,
            output,
            stream,
            num_heads,
            num_splits,
            bool(use_pdl),
            options="--enable-tvm-ffi --opt-level 2",
        )
        _GLOBAL_COMPILED[key] = (partial, combine)
    return _GLOBAL_COMPILED[key]


def _launch_global(
    fns: tuple[Callable, Callable],
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    workspace: torch.Tensor,
) -> torch.Tensor:
    """Write caller-owned workspace and output on the current stream in two launches.

    Workspace is FP32 [rows, splits, heads, 516]. The caller owns its lifetime and
    must supply distinct workspaces to concurrently executing streams or graphs.
    """
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    pool = kv_cache.view(torch.uint8).view(-1, ROW_BYTES)
    partial, combine = fns
    partial(q, pool, indices, workspace, scale_log2_of(softmax_scale), stream)
    combine(workspace, out.view(torch.int16), stream)
    return out


VUP_BLOCKS = 8
VUP_BLOCKS_SUPPORTED = (1, 2, 4, 8, 16)
_COMBINE_VUP_COMPILED: dict[tuple[int, int, int, int], Callable] = {}


@cute.kernel
def _global_combine_vup_kernel(
    partials: cute.Tensor,
    v_b: cute.Tensor,
    out_i32: cute.Tensor,
    num_heads: cutlass.Constexpr[int],
    num_splits: cutlass.Constexpr[int],
    v_blocks: cutlass.Constexpr[int],
) -> None:
    """Fused 1-row-per-CTA SparseMLA split-K combine + V-up (out_vup = combine(partials) @ v_b^T).

    Grid = (rows, num_heads, v_blocks), block = (128, 1, 1):
      - Pre-loads contiguous v_b[head, vb_idx*v_tile : +v_tile, 0:512] via ONE 1D cp.async.bulk
        BEFORE PDL WAIT (overlapped with _dsmla_decode_kernel tail; zero host TensorMap overhead).
      - Combines ONE single row of partials[row, 0..num_splits-1, head, 0..511] into 1 KB sLat
        (rounded once to bf16, matching exact FlashMLA combine parity, zero register spilling).
      - Computes vectorized zero-bank-conflict bf16x2 dot products with warp-shuffle reduction
        and writes coalesced bf16x2 [rows, num_heads, 128] straight into ml4_mx_gemv(wo).
    """
    tidx, _, _ = cute.arch.thread_idx()
    row, head, vb_idx = cute.arch.block_idx()
    warp = tidx // cutlass.Int32(32)
    lane = tidx % cutlass.Int32(32)

    v_tile: cutlass.Constexpr[int] = 128 // v_blocks
    t_per_v: cutlass.Constexpr[int] = 128 // v_tile  # 2 (vb2), 4 (vb4), 8 (vb8)
    iters_v4: cutlass.Constexpr[int] = (256 // t_per_v) // 4  # 32, 16, 8
    v_bytes: cutlass.Constexpr[int] = v_tile * D_NOPE * 2

    sVb = cutlass.Array(
        cutlass.Int32, v_tile * (D_NOPE // 2), space=cutlass.AddressSpace.smem, alignment=1024
    )
    sLat = cutlass.Array(cutlass.Int32, D_NOPE // 2, space=cutlass.AddressSpace.smem, alignment=16)
    sW = cutlass.Array(cutlass.Float32, 32, space=cutlass.AddressSpace.smem, alignment=16)
    vb_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)

    # Pre-issue 1D TMA bulk copy of constant v_b slice BEFORE PDL WAIT to hide HBM4 latency.
    if warp == cutlass.Int32(0):
        if prims.elect_sync():
            prims.mbarrier_init(vb_full, 1)
            prims.fence_mbarrier_init()
            prims.mbarrier_arrive_expect_tx(vb_full, v_bytes)
            src_addr = cutlass.Int64(v_b.iterator.toint()) + (
                (
                    cutlass.Int64(head) * cutlass.Int64(128)
                    + cutlass.Int64(vb_idx * cutlass.Int32(v_tile))
                )
                * cutlass.Int64(D_NOPE * 2)
            )
            _cp_async_bulk_1d(
                _smem_addr_u32(sVb.data_ptr(0)),
                src_addr,
                cutlass.Int32(v_bytes),
                _smem_addr_u32(vb_full.data_ptr()),
            )

    prims.griddepcontrol(prims.GridDepAction.WAIT)

    ptr = partials.iterator.raw_ptr()
    row_base = (
        cutlass.Int64(row) * cutlass.Int64(num_splits * num_heads) + cutlass.Int64(head)
    ) * cutlass.Int64(516)

    # Step 1: Warp 0 computes FlashMLA butterfly softmax weights once for this (row, head).
    if warp == cutlass.Int32(0):
        lse_val = cutlass.Float32(-float("inf"))
        if lane < cutlass.Int32(num_splits):
            lse_off = (
                row_base + cutlass.Int64(lane) * cutlass.Int64(num_heads * 516) + cutlass.Int64(512)
            )
            lse_val = cutlass.Float32(ptr[lse_off])
        max_lse = lse_val
        for off in cutlass.range_constexpr(5):
            max_lse = _fmax(max_lse, _shfl_bfly(max_lse, 16 >> off))
        max_lse = _sel_lit(_cmp_i32("ne", max_lse, F32_NEG_INF), max_lse, F32_ZERO)
        e_val = cutlass.Float32(0.0)
        if lane < cutlass.Int32(num_splits):
            e_val = _ex2(_sub_ftz(lse_val, max_lse))
        sum_lse = e_val
        for off in cutlass.range_constexpr(5):
            sum_lse = _add_ftz(sum_lse, _shfl_bfly(sum_lse, 16 >> off))
        global_lse = _sel_lit(
            _cmp_i32("ne", sum_lse, F32_ZERO),
            _add_ftz(_lg2(sum_lse), max_lse),
            F32_POS_INF,
        )
        if lane < cutlass.Int32(num_splits):
            sW[lane] = _ex2(_sub_ftz(lse_val, global_lse))
    prims.barrier_cta_sync(0)

    # Step 2: All 128 threads combine ONE row of partials into 1 KB sLat (16 float4 loads for g16).
    acc = []
    for p in cutlass.range_constexpr(num_splits):
        w = sW[cutlass.Int32(p)]
        o4 = (
            ptr
            + row_base
            + cutlass.Int64(p * num_heads * 516)
            + cutlass.Int64(tidx * cutlass.Int32(4))
        ).load(count=4, alignment=16)
        if cutlass.const_expr(p == 0):
            acc = [_mul_into_zero(w, o4[e]) for e in range(4)]
        else:
            acc = [_fma_ftz(w, o4[e], acc[e]) for e in range(4)]
    sLat[tidx * cutlass.Int32(2)] = _bf16x2(acc[0], acc[1])
    sLat[tidx * cutlass.Int32(2) + cutlass.Int32(1)] = _bf16x2(acc[2], acc[3])
    prims.barrier_cta_sync(0)

    # Step 3: Wait on pre-fetched v_b slice and compute bank-conflict-free bf16x2 dot products.
    _wait(vb_full.data_ptr(), cutlass.Int32(0))
    v_local = tidx // cutlass.Int32(t_per_v)
    tv = tidx % cutlass.Int32(t_per_v)
    sw_mask = (v_local * cutlass.Int32(t_per_v)) & cutlass.Int32(7)
    vb_row_base = v_local * cutlass.Int32(D_NOPE // 2)
    dot0 = cutlass.Float32(0.0)
    dot1 = cutlass.Float32(0.0)
    for c in cutlass.range_constexpr(iters_v4):
        eff_chunk = (cutlass.Int32(c * t_per_v) + tv) ^ sw_mask
        w_idx = eff_chunk * cutlass.Int32(4)
        a4 = sVb.load(idx=vb_row_base + w_idx, vector_size=4, alignment=16)
        b4 = sLat.load(idx=w_idx, vector_size=4, alignment=16)
        for j in cutlass.range_constexpr(4):
            aw = cutlass.Int32(a4[j])
            bw = cutlass.Int32(b4[j])
            a_lo = (aw << cutlass.Int32(16)).bitcast(cutlass.Float32)
            a_hi = (aw & cutlass.Int32(-65536)).bitcast(cutlass.Float32)
            b_lo = (bw << cutlass.Int32(16)).bitcast(cutlass.Float32)
            b_hi = (bw & cutlass.Int32(-65536)).bitcast(cutlass.Float32)
            dot0 = _fma_ftz(a_lo, b_lo, dot0)
            dot1 = _fma_ftz(a_hi, b_hi, dot1)
    dot = dot0 + dot1
    if cutlass.const_expr(t_per_v >= 16):
        dot = dot + _shfl_bfly(dot, 8)
    if cutlass.const_expr(t_per_v >= 8):
        dot = dot + _shfl_bfly(dot, 4)
    if cutlass.const_expr(t_per_v >= 4):
        dot = dot + _shfl_bfly(dot, 2)
    if cutlass.const_expr(t_per_v >= 2):
        dot = dot + _shfl_bfly(dot, 1)

    # Pack adjacent (even, odd) V-rows via single warp shuffle and write coalesced bf16x2.
    other = _shfl_bfly(dot, t_per_v)
    if (tv == cutlass.Int32(0)) & ((v_local & cutlass.Int32(1)) == cutlass.Int32(0)):
        out_off = (
            cutlass.Int64(row) * cutlass.Int64(num_heads) + cutlass.Int64(head)
        ) * cutlass.Int64(64) + cutlass.Int64(
            vb_idx * cutlass.Int32(v_tile // 2) + (v_local >> cutlass.Int32(1))
        )
        out_i32.iterator.raw_ptr()[out_off] = _bf16x2(dot, other)
    prims.barrier_cta_sync(0)
    prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)


@cute.jit
def _launch_global_combine_vup(
    partials: cute.Tensor,
    v_b: cute.Tensor,
    out_i32: cute.Tensor,
    stream: cuda_driver.CUstream,
    num_heads: cutlass.Constexpr[int],
    num_splits: cutlass.Constexpr[int],
    v_blocks: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool] = True,
) -> None:
    _global_combine_vup_kernel(partials, v_b, out_i32, num_heads, num_splits, v_blocks).launch(
        grid=(out_i32.shape[0], num_heads, v_blocks),
        block=(128, 1, 1),
        stream=stream,
        use_pdl=use_pdl,
    )


def compile_combine_vup_variant(
    num_heads: int,
    num_splits: int,
    v_blocks: int,
    device_index: int,
    *,
    use_pdl: bool = True,
) -> Callable:
    """Compile fused split-K combine + V-up kernel for low/mid-row decode."""
    if (
        num_heads not in SUPPORTED_HEADS
        or num_splits not in (4, 8, 16, 32)
        or v_blocks not in VUP_BLOCKS_SUPPORTED
    ):
        raise ValueError(
            f"no combine_vup variant for heads={num_heads}, splits={num_splits}, v_blocks={v_blocks}"
        )
    key = (device_index, num_heads, num_splits, v_blocks, bool(use_pdl))
    if key not in _COMBINE_VUP_COMPILED:
        make = cute.runtime.make_fake_compact_tensor
        rows = cute.sym_int64()
        cutlass.cuda.initialize_cuda_context(device_index)
        workspace = make(
            cutlass.Float32,
            (rows, num_splits, num_heads, 516),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        )
        v_b = make(
            cutlass.BFloat16, (num_heads * 128, D_NOPE), stride_order=(1, 0), assumed_align=16
        )
        out_i32 = make(
            cutlass.Int32, (rows, num_heads, 64), stride_order=(2, 1, 0), assumed_align=16
        )
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False)
        _COMBINE_VUP_COMPILED[key] = cute.compile(
            _launch_global_combine_vup,
            workspace,
            v_b,
            out_i32,
            stream,
            num_heads,
            num_splits,
            v_blocks,
            bool(use_pdl),
            options="--enable-tvm-ffi --opt-level 2",
        )
    return _COMBINE_VUP_COMPILED[key]


def launch_global_direct_vup(
    partial_fn: Callable,
    combine_vup_fn: Callable,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    v_b_2d: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    workspace: torch.Tensor,
    *,
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    stride_factor: int,
    layer_id: int,
) -> torch.Tensor:
    """Run direct-index split-K decode + fused combine+V-up on the current stream."""
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    pool = kv_cache.view(torch.uint8).view(-1, ROW_BYTES)
    bs = int(block_size)
    block_shift = (bs.bit_length() - 1) if (bs > 0 and (bs & (bs - 1)) == 0) else -1
    partial_fn(
        q,
        pool,
        indices,
        workspace,
        scale_log2_of(softmax_scale),
        req_id,
        block_table,
        bs,
        block_shift,
        int(stride_factor),
        int(layer_id),
        stream,
    )
    combine_vup_fn(workspace, v_b_2d, out.view(torch.int32).view(q.shape[0], -1, 64), stream)
    return out


def launch_global_vup(
    partial_fn: Callable,
    combine_vup_fn: Callable,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    v_b_2d: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    workspace: torch.Tensor,
) -> torch.Tensor:
    """Run global-index split-K decode + fused combine+V-up on the current stream."""
    stream = cuda_driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    pool = kv_cache.view(torch.uint8).view(-1, ROW_BYTES)
    partial_fn(q, pool, indices, workspace, scale_log2_of(softmax_scale), stream)
    combine_vup_fn(workspace, v_b_2d, out.view(torch.int32).view(q.shape[0], -1, 64), stream)
    return out
