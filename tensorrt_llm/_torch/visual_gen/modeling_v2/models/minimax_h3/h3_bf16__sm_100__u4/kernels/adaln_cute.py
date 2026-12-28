# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for 4-GPU (Ulysses=4) SM100 BF16 hetero-FMHA / P2P-overlap path.

"""Blackwell SM100+ CuTe-DSL fused gate-residual + RMSNorm + indexed AdaLN modulation (R3).

Extends ``comb_v12`` SM100 CuTe-DSL ``gate_res_norm_mod`` (``D = 5376, eps = 1e-5,
gate_col = 2, shift_col = 3, scale_col = 4``) with:
- ``TRTLLM_H3_ADALN_MODE``:
  * ``v1`` (default, Wave-4 verified winner): pre-barrier ``w/scale/shift`` load hoisting.
  * ``stock``: original 1-row/CTA 224-thread SM100 kernel.
  * ``v2``: 4-row CTA register-pinned ``w`` (retained for ABBA comparison).
  * ``persist_w`` (R3): 3-warp (96-thread/CTA) persistent grid-strided kernel with
    85.7% 256-bit vector bandwidth (3x ``v8`` + 1x ``v4``) and register-pinned ``w``
    across rows at full occupancy.
  * ``persist_smem`` (R3): 7-warp (224-thread/CTA) persistent grid-strided kernel
    caching ``w`` once per CTA in 10.5 KB bank-conflict-free shared memory (3 SOA
    16-byte chunks -> 0-way bank conflicts, zero live ``w`` register pressure).
- ``TRTLLM_H3_ADALN_PF_MODE`` (R3): ``off`` (default, Wave-4 verified winner: -5.65%..-6.33%
  latency / -3.31%..-3.76% energy across M=9216..9984), ``stock`` (``pf_dist=925``), ``auto``
  (``304`` for ``M <= 12288``, ``925`` for ``M > 12288``), or ``short`` (``304``).
- ``TRTLLM_H3_ADALN_MINB`` (default ``5``) and ``TRTLLM_H3_ADALN_M_POLICY``
  (``first`` default | ``normal``).
- Shared PTX helpers ``st_shared_v4``, ``pack_bf16x2_from_f32_bits``, and
  ``_ld_row_f32_as_bf16x2`` exported for ``adaln_sharded_cute.py`` (including bit-exact
  ``adaln_norm_mod_fp32_in_cute``).
"""

# Intentionally omit ``from __future__ import annotations`` so CuTe-DSL resolves
# ``cute.Tensor``, ``cutlass.Constexpr``, ``Int32``, and ``cuda.CUstream`` annotations.

import os

import torch

cute = None
dsl_user_op = None
try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    _CUTE_AVAILABLE = True
except ImportError:
    _CUTE_AVAILABLE = False

D = 5376
M_ROWS = 6
MOD_D = 6 * D
EPS = 1e-5
MINB = 6
CARVE = 0
VEC = 8  # bf16 elements per 16-byte vector
NVEC = D // VEC  # 672 vectors per row
THREADS = 224  # 7 warps per CTA, all consumers
NWARPS = THREADS // 32
VPT = NVEC // THREADS  # 3 vectors per thread
WPT = VPT * 4  # 12 bf16x2 words per thread
ROW_BYTES = D * 2  # 10,752 B
ROW_BYTES_F32 = D * 4  # 21,504 B
MOD_ROW_BYTES = MOD_D * 2
GATE_OFF = 2 * D * 2
SHIFT_OFF = 3 * D * 2
SCALE_OFF = 4 * D * 2

# 3-warp persistent_w geometry: 96 threads * (3*32 + 16) = 96 * 112 = 10,752 B exact (85.7% v8)
THREADS_P96 = 96
NWARPS_P96 = 3
P96_V8_STRIDE_B = THREADS_P96 * 32  # 3,072 B per v8 stripe (3 stripes = 9,216 B)
P96_TAIL_OFF_B = 3 * P96_V8_STRIDE_B  # 9,216 B (+ 96 * 16 = 1,536 B -> 10,752 B)
P96_DEFAULT_CTAS = 152 * 8  # 1,216 persistent CTAs on 152-SM GB200

# 7-warp persist_smem geometry: 3 SOA 16B chunks * 224 threads * 16B = 10,752 B (0 bank conflicts)
SMEM_W_CHUNK_BYTES = THREADS * 16  # 3,584 B per chunk
SMEM_W_WORDS = D // 2  # 2,688 u32 words = 10,752 B
PSMEM_DEFAULT_CTAS = 152 * 6  # 912 persistent CTAs on 152-SM GB200

PF_GRP = 8
PF_DIST = 925  # stock: ~1 generation of resident CTAs for M=37757
PF_DIST_SHORT = 304  # R3 tuned for Ulysses-4 M=9216..9728 (~2 waves on 152 SMs)
PF_SHORT_M_THRESHOLD = 12288
STREAM = ".L1::no_allocate"
KEEP = ".L1::evict_last"
PART2 = THREADS * 32  # 7,168 B: byte offset of the 16B-per-thread tail segment

VALID_ADALN_MODES: tuple[str, ...] = ("stock", "v1", "v2", "persist_w", "persist_smem")
VALID_ADALN_PF_MODES: tuple[str, ...] = ("stock", "auto", "short", "off")


def resolve_pf_dist(pf_mode: str, rows: int) -> int:
    """Resolve L2 prefetch lead distance (in rows) for ``pf_mode`` and token count ``rows``."""
    mode = pf_mode.strip().lower()
    if mode == "off":
        return 0
    if mode == "short":
        return PF_DIST_SHORT
    if mode == "auto":
        return PF_DIST_SHORT if int(rows) <= PF_SHORT_M_THRESHOLD else PF_DIST
    return PF_DIST


def _resolve_adaln_runtime_cfg() -> tuple[str, int, bool, str]:
    """Read R3 AdaLN runtime configuration from environment variables.

    Wave-4 GB200 steady-state ABBA defaults: ``mode='v1'``, ``pf_mode='off'``
    (-5.65%..-6.33% latency, -3.31%..-3.76% energy across M=9216..9984).
    """
    mode = os.environ.get("TRTLLM_H3_ADALN_MODE", "v1").strip().lower()
    if mode not in VALID_ADALN_MODES:
        mode = "v1"
    raw_minb = os.environ.get("TRTLLM_H3_ADALN_MINB", "5").strip()
    try:
        minb = int(raw_minb)
        if minb < 1 or minb > 8:
            minb = 5
    except ValueError:
        minb = 5
    m_normal = os.environ.get("TRTLLM_H3_ADALN_M_POLICY", "first").strip().lower() == "normal"
    pf_mode = os.environ.get("TRTLLM_H3_ADALN_PF_MODE", "off").strip().lower()
    if pf_mode not in VALID_ADALN_PF_MODES:
        pf_mode = "off"
    return mode, minb, m_normal, pf_mode


if _CUTE_AVAILABLE and cute is not None and dsl_user_op is not None:

    def _asm(ret, args, s, cons, side=False, loc=None, ip=None):
        return llvm.inline_asm(
            ret,
            args,
            s,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _ext(res, ty, n, cls, loc=None, ip=None):
        return [cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n)]

    @dsl_user_op
    def ld_cached_v4(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_shared_v4(addr: Int32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def st_shared_v4(addr: Int32, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_shared_v4f(addr: Int32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.f32(), 4, Float32, loc=loc, ip=ip)

    @dsl_user_op
    def st_shared_f32(addr: Int32, v: Float32, *, loc=None, ip=None):
        _asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
            "st.shared.f32 [$0], $1;",
            "r,f",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v4(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def bulk_g2s(dst: Int32, src: Int64, nbytes: Int32, mbar: Int32, *, loc=None, ip=None):
        _asm(
            None,
            [
                Int32(dst).ir_value(loc=loc, ip=ip),
                Int64(src).ir_value(loc=loc, ip=ip),
                Int32(nbytes).ir_value(loc=loc, ip=ip),
                Int32(mbar).ir_value(loc=loc, ip=ip),
            ],
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
            "r,l,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def atom_add_shared(addr: Int32, v: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [Int32(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
                "atom.shared.add.u32 $0, [$1], $2;",
                "=r,r,r",
                side=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def fma_bf16x2(a: Uint32, b: Uint32, c: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(a).ir_value(loc=loc, ip=ip),
                    Uint32(b).ir_value(loc=loc, ip=ip),
                    Uint32(c).ir_value(loc=loc, ip=ip),
                ],
                "fma.rn.bf16x2 $0, $1, $2, $3;",
                "=r,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def unpack_bf16x2(v: Uint32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [Uint32(v).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 t0, t1;\nshl.b32 t0, $2, 16;\nand.b32 t1, $2, 0xFFFF0000;\n"
            "mov.b32 $0, t0;\nmov.b32 $1, t1;\n}",
            "=f,=f,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def pack_bf16x2_from_f32_bits(lo_bits: Uint32, hi_bits: Uint32, *, loc=None, ip=None) -> Uint32:
        """Round two IEEE-754 f32 bit patterns (as u32) to packed bf16x2 via exact RNE."""
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(lo_bits).ir_value(loc=loc, ip=ip),
                    Uint32(hi_bits).ir_value(loc=loc, ip=ip),
                ],
                "{\n.reg .f32 fl, fh;\nmov.b32 fl, $1;\nmov.b32 fh, $2;\n"
                "cvt.rn.bf16x2.f32 $0, fh, fl;\n}",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def fma2(a, b, c, *, loc=None, ip=None):
        args = [Float32(v).ir_value(loc=loc, ip=ip) for v in (a[0], a[1], b[0], b[1], c[0], c[1])]
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            args,
            "{\n.reg .b64 ra, rb, rc, rd;\nmov.b64 ra, {$2, $3};\nmov.b64 rb, {$4, $5};\n"
            "mov.b64 rc, {$6, $7};\nfma.rn.f32x2 rd, ra, rb, rc;\nmov.b64 {$0, $1}, rd;\n}",
            "=f,=f,f,f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def mul2(a, b, *, loc=None, ip=None):
        args = [Float32(v).ir_value(loc=loc, ip=ip) for v in (a[0], a[1], b[0], b[1])]
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            args,
            "{\n.reg .b64 ra, rb, rd;\nmov.b64 ra, {$2, $3};\nmov.b64 rb, {$4, $5};\n"
            "mul.rn.f32x2 rd, ra, rb;\nmov.b64 {$0, $1}, rd;\n}",
            "=f,=f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def ld_stream_v4(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_keep_v4(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::evict_last.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v8(addr: Int64, hint: str, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc" + hint + ".v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v4h(addr: Int64, hint: str, *, loc=None, ip=None):
        if hint == ".L1::no_allocate":
            txt = (
                "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
                "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], pol;\n}"
            )
        else:
            txt = "ld.global.nc" + hint + ".v4.u32 {$0, $1, $2, $3}, [$4];"
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            txt,
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def st_v4_ef(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, pol;\n}",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v8(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.L2::evict_first.v8.u32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
            "l,r,r,r,r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def prefetch_l2(addr: Int64, nbytes: Int32, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
            "cp.async.bulk.prefetch.L2.global.L2::cache_hint [$0], $1, pol;\n}",
            "l,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v4_normal(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v8_normal(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.v8.u32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
            "l,r,r,r,r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_bf16x2_to_f32_bits(v: Uint32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32(), T.i32()]),
            [Uint32(v).ir_value(loc=loc, ip=ip)],
            "{\nshl.b32 $0, $2, 16;\nand.b32 $1, $2, 0xffff0000;\n}",
            "=r,=r,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.i32(), 2, Uint32, loc=loc, ip=ip))

    @cute.jit
    def _ld_row(base: Int64, off8: Int64, off4: Int64, hint: cutlass.Constexpr):
        v8 = ld_v8(base + off8, hint + (".L2::evict_first" if hint == STREAM else ""))
        v4 = ld_v4h(base + PART2 + off4, hint)
        return tuple(v8) + tuple(v4)

    @cute.jit
    def _ld_row_f32_as_bf16x2(base_f32: Int64, tidx: Int32):
        """Read 24 FP32 elements per thread via 3x 256-bit v8 loads and pack to 12 bf16x2 words.

        Element indices match ``_ld_row`` on BF16 identically:
          - words 0..3: elems [tidx*16 + 0 .. tidx*16 + 7]   (byte offset tidx*64)
          - words 4..7: elems [tidx*16 + 8 .. tidx*16 + 15]  (byte offset tidx*64 + 32)
          - words 8..11: elems [3584 + tidx*8 .. +7]         (byte offset 14336 + tidx*32)
        """
        off64 = Int64(tidx * 64)
        off32 = Int64(tidx * 32)
        ef_hint = STREAM + ".L2::evict_first"
        f0 = ld_v8(base_f32 + off64, ef_hint)
        f1 = ld_v8(base_f32 + off64 + Int64(32), ef_hint)
        f2 = ld_v8(base_f32 + Int64(PART2 * 2) + off32, ef_hint)
        out = []
        for q in cutlass.range_constexpr(4):
            out.append(pack_bf16x2_from_f32_bits(f0[2 * q], f0[2 * q + 1]))
        for q in cutlass.range_constexpr(4):
            out.append(pack_bf16x2_from_f32_bits(f1[2 * q], f1[2 * q + 1]))
        for q in cutlass.range_constexpr(4):
            out.append(pack_bf16x2_from_f32_bits(f2[2 * q], f2[2 * q + 1]))
        return tuple(out)

    @cute.jit
    def _st_row(base: Int64, off8: Int64, off4: Int64, w):
        st_v8(base + off8, [w[i] for i in range(8)])
        st_v4_ef(base + PART2 + off4, [w[8 + i] for i in range(4)])

    @cute.jit
    def _st_row_normal(base: Int64, off8: Int64, off4: Int64, w):
        st_v8_normal(base + off8, [w[i] for i in range(8)])
        st_v4_normal(base + PART2 + off4, [w[8 + i] for i in range(4)])

    @cute.jit
    def _st_row_f32_from_bf16x2(base: Int64, tidx: Int32, w, m_normal: cutlass.Constexpr):
        off64 = Int64(tidx * 64)
        off32 = Int64(tidx * 32)
        p0 = []
        for q in cutlass.range_constexpr(4):
            lo, hi = unpack_bf16x2_to_f32_bits(w[q])
            p0.append(lo)
            p0.append(hi)
        p1 = []
        for q in cutlass.range_constexpr(4):
            lo, hi = unpack_bf16x2_to_f32_bits(w[4 + q])
            p1.append(lo)
            p1.append(hi)
        p2 = []
        for q in cutlass.range_constexpr(4):
            lo, hi = unpack_bf16x2_to_f32_bits(w[8 + q])
            p2.append(lo)
            p2.append(hi)
        if cutlass.const_expr(m_normal):
            st_v8_normal(base + off64, p0)
            st_v8_normal(base + off64 + Int64(32), p1)
            st_v8_normal(base + Int64(PART2 * 2) + off32, p2)
        else:
            st_v8(base + off64, p0)
            st_v8(base + off64 + Int64(32), p1)
            st_v8(base + Int64(PART2 * 2) + off32, p2)

    @dsl_user_op
    def sumsq_bf16x2(v: Uint32, acc0: Float32, acc1: Float32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                Uint32(v).ir_value(loc=loc, ip=ip),
                Float32(acc0).ir_value(loc=loc, ip=ip),
                Float32(acc1).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b16 l, h;\nmov.b32 {l, h}, $2;\n"
            "fma.rn.f32.bf16 $0, l, l, $3;\nfma.rn.f32.bf16 $1, h, h, $4;\n}",
            "=f,=f,r,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def fhfma2(a: Uint32, b: Uint32, c0, c1, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Uint32(b).ir_value(loc=loc, ip=ip),
                Float32(c0).ir_value(loc=loc, ip=ip),
                Float32(c1).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b16 al, ah, bl, bh;\nmov.b32 {al, ah}, $2;\nmov.b32 {bl, bh}, $3;\n"
            "fma.rn.f32.bf16 $0, al, bl, $4;\nfma.rn.f32.bf16 $1, ah, bh, $5;\n}",
            "=f,=f,r,r,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def fhmul2(a: Uint32, b: Uint32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 al, ah, bl, bh;\nmov.b32 {al, ah}, $2;\nmov.b32 {bl, bh}, $3;\n"
            "fma.rn.f32.bf16 $0, al, bl, 0f80000000;\nfma.rn.f32.bf16 $1, ah, bh, 0f80000000;\n}",
            "=f,=f,r,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def fhadd2(a: Uint32, c0, c1, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Float32(c0).ir_value(loc=loc, ip=ip),
                Float32(c1).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b16 al, ah;\nmov.b32 {al, ah}, $2;\n"
            "add.rn.f32.bf16 $0, al, $3;\nadd.rn.f32.bf16 $1, ah, $4;\n}",
            "=f,=f,r,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @cute.jit
    def _mod_words(x1w, wv, sv, hv, rs2, count: cutlass.Constexpr):
        out = []
        for q in cutlass.range_constexpr(count):
            t = mul2(fhmul2(x1w[q], wv[q]), rs2)
            nb = pack_bf16x2(t[0], t[1])
            u = fhmul2(nb, sv[q])
            v = fhadd2(nb, u[0], u[1])
            mm = fhadd2(hv[q], v[0], v[1])
            out.append(pack_bf16x2(mm[0], mm[1]))
        return tuple(out)

    @cute.jit
    def _ld_row_p96(base: Int64, off32: Int64, off16: Int64, hint: cutlass.Constexpr):
        """96-thread/CTA row load: 3x 256-bit v8 (9,216 B) + 1x 128-bit v4 (1,536 B) = 10,752 B."""
        v8_hint = hint + (".L2::evict_first" if hint == STREAM else "")
        a0 = ld_v8(base + off32, v8_hint)
        a1 = ld_v8(base + Int64(P96_V8_STRIDE_B) + off32, v8_hint)
        a2 = ld_v8(base + Int64(2 * P96_V8_STRIDE_B) + off32, v8_hint)
        a3 = ld_v4h(base + Int64(P96_TAIL_OFF_B) + off16, hint)
        return tuple(a0) + tuple(a1) + tuple(a2) + tuple(a3)

    @cute.jit
    def _st_row_p96(base: Int64, off32: Int64, off16: Int64, w, m_normal: cutlass.Constexpr):
        if cutlass.const_expr(m_normal):
            st_v8_normal(base + off32, [w[i] for i in range(8)])
            st_v8_normal(base + Int64(P96_V8_STRIDE_B) + off32, [w[8 + i] for i in range(8)])
            st_v8_normal(base + Int64(2 * P96_V8_STRIDE_B) + off32, [w[16 + i] for i in range(8)])
            st_v4_normal(base + Int64(P96_TAIL_OFF_B) + off16, [w[24 + i] for i in range(4)])
        else:
            st_v8(base + off32, [w[i] for i in range(8)])
            st_v8(base + Int64(P96_V8_STRIDE_B) + off32, [w[8 + i] for i in range(8)])
            st_v8(base + Int64(2 * P96_V8_STRIDE_B) + off32, [w[16 + i] for i in range(8)])
            st_v4_ef(base + Int64(P96_TAIL_OFF_B) + off16, [w[24 + i] for i in range(4)])

    ROWS_PER_CTA_V2 = 4

    def _make_launcher(mode: str, minb: int, m_normal: bool, pf_mode: str = "off"):
        use_pf = pf_mode != "off"

        @cute.kernel
        def _stock_or_v1_kernel(
            mX: cute.Tensor,
            mA: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            pf_dist: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            row, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            red_base = red.iterator.toint()

            k = mIdx[row] % M_ROWS
            if k < 0:
                k = k + M_ROWS

            off8 = Int64(tidx * 32)
            off4 = Int64(tidx * 16)
            row_off = Int64(row) * ROW_BYTES
            x_p = mX.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
            a_p = mA.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
            x1_p = mX1.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
            m_p = mM.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
            w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
            mod_p = (
                mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(k) * MOD_ROW_BYTES
            )

            if cutlass.const_expr(use_pf):
                if tidx == 0:
                    if row % PF_GRP == 0:
                        rp = row + pf_dist
                        nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                        if nrow > 0:
                            pf_off = Int64(rp) * ROW_BYTES

                            prefetch_l2(
                                mX.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                                nrow * ROW_BYTES,
                            )  # pyrefly: ignore[missing-attribute]

                            prefetch_l2(
                                mA.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                                nrow * ROW_BYTES,
                            )  # pyrefly: ignore[missing-attribute]

            xv = _ld_row(x_p, off8, off4, STREAM)
            av = _ld_row(a_p, off8, off4, STREAM)
            gv = _ld_row(mod_p + GATE_OFF, off8, off4, KEEP)

            acc0 = (Float32(0.0), Float32(0.0))
            acc1 = (Float32(0.0), Float32(0.0))
            x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
            _st_row(x1_p, off8, off4, x1w)

            if cutlass.const_expr(mode == "v1"):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + SCALE_OFF, off8, off4, KEEP)
                hv = _ld_row(mod_p + SHIFT_OFF, off8, off4, KEEP)

            for q in cutlass.range_constexpr(WPT):
                if q % 2 == 0:
                    acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
                else:
                    acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
            ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
            ss = cute.arch.warp_reduction_sum(ss)
            if lane == 0:
                red[warp] = ss
            if tidx == 7:
                red[7] = Float32(0.0)
            cute.arch.barrier()
            r0 = ld_shared_v4f(red_base)
            r1 = ld_shared_v4f(red_base + 16)
            tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
            rstd = cute.math.rsqrt(tot * (1.0 / D) + EPS, fastmath=True)
            rs2 = (rstd, rstd)

            if cutlass.const_expr(mode != "v1"):
                wv = _ld_row(w_p, off8, off4, KEEP)
                sv = _ld_row(mod_p + SCALE_OFF, off8, off4, KEEP)
                hv = _ld_row(mod_p + SHIFT_OFF, off8, off4, KEEP)

            o2 = _mod_words(x1w, wv, sv, hv, rs2, WPT)
            if cutlass.const_expr(m_normal):
                _st_row_normal(m_p, off8, off4, o2)
            else:
                _st_row(m_p, off8, off4, o2)

        @cute.kernel
        def _v2_kernel(
            mX: cute.Tensor,
            mA: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            pf_dist: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            cta, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            red_base = red.iterator.toint()

            S = mX.shape[0]
            row0 = cta * ROWS_PER_CTA_V2
            off8 = Int64(tidx * 32)
            off4 = Int64(tidx * 16)
            wv = _ld_row(
                mW.iterator.toint(),  # pyrefly: ignore[missing-attribute]
                off8,
                off4,
                KEEP,
            )

            if cutlass.const_expr(use_pf):
                if tidx == 0:
                    rp = row0 + pf_dist
                    nrow = cutlass.min(S - rp, ROWS_PER_CTA_V2)
                    if nrow > 0:
                        pf_off = Int64(rp) * ROW_BYTES

                        prefetch_l2(
                            mX.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                            nrow * ROW_BYTES,
                        )  # pyrefly: ignore[missing-attribute]

                        prefetch_l2(
                            mA.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                            nrow * ROW_BYTES,
                        )  # pyrefly: ignore[missing-attribute]

            for dr in cutlass.range(ROWS_PER_CTA_V2, unroll=1):
                row = row0 + dr
                if row < S:
                    k = mIdx[row] % M_ROWS
                    if k < 0:
                        k = k + M_ROWS
                    row_off = Int64(row) * ROW_BYTES
                    x_p = mX.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
                    a_p = mA.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
                    x1_p = mX1.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
                    m_p = mM.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
                    mod_p = (
                        mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]
                        + Int64(k) * MOD_ROW_BYTES
                    )

                    xv = _ld_row(x_p, off8, off4, STREAM)
                    av = _ld_row(a_p, off8, off4, STREAM)
                    gv = _ld_row(mod_p + GATE_OFF, off8, off4, KEEP)

                    acc0 = (Float32(0.0), Float32(0.0))
                    acc1 = (Float32(0.0), Float32(0.0))
                    x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
                    _st_row(x1_p, off8, off4, x1w)

                    sv = _ld_row(mod_p + SCALE_OFF, off8, off4, KEEP)
                    hv = _ld_row(mod_p + SHIFT_OFF, off8, off4, KEEP)

                    for q in cutlass.range_constexpr(WPT):
                        if q % 2 == 0:
                            acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
                        else:
                            acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
                    ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
                    ss = cute.arch.warp_reduction_sum(ss)
                    if lane == 0:
                        red[warp] = ss
                    if tidx == 7:
                        red[7] = Float32(0.0)
                    cute.arch.barrier()
                    r0 = ld_shared_v4f(red_base)
                    r1 = ld_shared_v4f(red_base + 16)
                    tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
                    rstd = cute.math.rsqrt(tot * (1.0 / D) + EPS, fastmath=True)
                    rs2 = (rstd, rstd)

                    o2 = _mod_words(x1w, wv, sv, hv, rs2, WPT)
                    if cutlass.const_expr(m_normal):
                        _st_row_normal(m_p, off8, off4, o2)
                    else:
                        _st_row(m_p, off8, off4, o2)
                    cute.arch.barrier()

        @cute.kernel
        def _persist_w_kernel(
            mX: cute.Tensor,
            mA: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            grid_x: Int32,
        ):
            """R3 3-warp (96-thread/CTA) persistent kernel: 85.7% 256-bit v8 + register-pinned w."""
            tidx, _, _ = cute.arch.thread_idx()
            cta, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
            red_base = red.iterator.toint()
            if tidx == 3:
                red[3] = Float32(0.0)

            off32 = Int64(tidx * 32)
            off16 = Int64(tidx * 16)
            wv = _ld_row_p96(
                mW.iterator.toint(),  # pyrefly: ignore[missing-attribute]
                off32,
                off16,
                KEEP,
            )

            x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
            a_base = mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
            x1_base = mX1.iterator.toint()  # pyrefly: ignore[missing-attribute]
            m_base = mM.iterator.toint()  # pyrefly: ignore[missing-attribute]
            mod_base = mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]

            row = Int32(cta)
            while row < rows:
                if cutlass.const_expr(use_pf):
                    if tidx == 0:
                        rp = row + grid_x
                        if rp < rows:
                            pf_off = Int64(rp) * Int64(ROW_BYTES)
                            prefetch_l2(x_base + pf_off, Int32(ROW_BYTES))
                            prefetch_l2(a_base + pf_off, Int32(ROW_BYTES))

                k = mIdx[row] % M_ROWS
                if k < 0:
                    k = k + M_ROWS
                row_off = Int64(row) * Int64(ROW_BYTES)
                x_p = x_base + row_off
                a_p = a_base + row_off
                x1_p = x1_base + row_off
                m_p = m_base + row_off
                mod_p = mod_base + Int64(k) * Int64(MOD_ROW_BYTES)

                xv = _ld_row_p96(x_p, off32, off16, STREAM)
                av = _ld_row_p96(a_p, off32, off16, STREAM)
                gv = _ld_row_p96(mod_p + Int64(GATE_OFF), off32, off16, KEEP)

                x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(28)]
                _st_row_p96(x1_p, off32, off16, x1w, False)

                acc0 = (Float32(0.0), Float32(0.0))
                acc1 = (Float32(0.0), Float32(0.0))
                for q in cutlass.range_constexpr(28):
                    if q % 2 == 0:
                        acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
                    else:
                        acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
                ss = cute.arch.warp_reduction_sum((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
                if lane == 0:
                    red[warp] = ss
                cute.arch.barrier()
                r0 = ld_shared_v4f(red_base)
                tot = (r0[0] + r0[1]) + (r0[2] + r0[3])
                rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + Float32(EPS), fastmath=True)
                rs2 = (rstd, rstd)

                sv = _ld_row_p96(mod_p + Int64(SCALE_OFF), off32, off16, KEEP)
                hv = _ld_row_p96(mod_p + Int64(SHIFT_OFF), off32, off16, KEEP)
                o2 = _mod_words(x1w, wv, sv, hv, rs2, 28)
                _st_row_p96(m_p, off32, off16, o2, m_normal)
                cute.arch.barrier()
                row = row + grid_x

        @cute.kernel
        def _persist_smem_kernel(
            mX: cute.Tensor,
            mA: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            grid_x: Int32,
        ):
            """R3 7-warp (224-thread/CTA) persistent kernel caching w in 10.5 KB conflict-free SMEM."""
            tidx, _, _ = cute.arch.thread_idx()
            cta, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            sW = smem.allocate_tensor(Uint32, cute.make_layout((SMEM_W_WORDS,)), byte_alignment=128)
            red_base = red.iterator.toint()
            sw_base = sW.iterator.toint()

            off8 = Int64(tidx * 32)
            off4 = Int64(tidx * 16)
            sw_off0 = sw_base + Int32(tidx * 16)
            sw_off1 = sw_base + Int32(SMEM_W_CHUNK_BYTES + tidx * 16)
            sw_off2 = sw_base + Int32(2 * SMEM_W_CHUNK_BYTES + tidx * 16)

            # Stage w once per CTA into bank-conflict-free SOA shared memory (3x v4 = 10,752 B).
            w_init = _ld_row(
                mW.iterator.toint(),  # pyrefly: ignore[missing-attribute]
                off8,
                off4,
                KEEP,
            )
            st_shared_v4(sw_off0, [w_init[0], w_init[1], w_init[2], w_init[3]])
            st_shared_v4(sw_off1, [w_init[4], w_init[5], w_init[6], w_init[7]])
            st_shared_v4(sw_off2, [w_init[8], w_init[9], w_init[10], w_init[11]])
            if tidx == 7:
                red[7] = Float32(0.0)
            cute.arch.barrier()

            x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
            a_base = mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
            x1_base = mX1.iterator.toint()  # pyrefly: ignore[missing-attribute]
            m_base = mM.iterator.toint()  # pyrefly: ignore[missing-attribute]
            mod_base = mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]

            row = Int32(cta)
            while row < rows:
                if cutlass.const_expr(use_pf):
                    if tidx == 0:
                        rp = row + grid_x
                        if rp < rows:
                            pf_off = Int64(rp) * Int64(ROW_BYTES)
                            prefetch_l2(x_base + pf_off, Int32(ROW_BYTES))
                            prefetch_l2(a_base + pf_off, Int32(ROW_BYTES))

                k = mIdx[row] % M_ROWS
                if k < 0:
                    k = k + M_ROWS
                row_off = Int64(row) * Int64(ROW_BYTES)
                x_p = x_base + row_off
                a_p = a_base + row_off
                x1_p = x1_base + row_off
                m_p = m_base + row_off
                mod_p = mod_base + Int64(k) * Int64(MOD_ROW_BYTES)

                xv = _ld_row(x_p, off8, off4, STREAM)
                av = _ld_row(a_p, off8, off4, STREAM)
                gv = _ld_row(mod_p + Int64(GATE_OFF), off8, off4, KEEP)

                x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
                _st_row(x1_p, off8, off4, x1w)

                acc0 = (Float32(0.0), Float32(0.0))
                acc1 = (Float32(0.0), Float32(0.0))
                for q in cutlass.range_constexpr(WPT):
                    if q % 2 == 0:
                        acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
                    else:
                        acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
                ss = cute.arch.warp_reduction_sum((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
                if lane == 0:
                    red[warp] = ss
                cute.arch.barrier()
                r0 = ld_shared_v4f(red_base)
                r1 = ld_shared_v4f(red_base + 16)
                tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
                rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + Float32(EPS), fastmath=True)
                rs2 = (rstd, rstd)

                wv0 = ld_shared_v4(sw_off0)
                wv1 = ld_shared_v4(sw_off1)
                wv2 = ld_shared_v4(sw_off2)
                wv = tuple(wv0) + tuple(wv1) + tuple(wv2)
                sv = _ld_row(mod_p + Int64(SCALE_OFF), off8, off4, KEEP)
                hv = _ld_row(mod_p + Int64(SHIFT_OFF), off8, off4, KEEP)

                o2 = _mod_words(x1w, wv, sv, hv, rs2, WPT)
                if cutlass.const_expr(m_normal):
                    _st_row_normal(m_p, off8, off4, o2)
                else:
                    _st_row(m_p, off8, off4, o2)
                cute.arch.barrier()
                row = row + grid_x

        @cute.jit
        def _launch(
            mX: cute.Tensor,
            mA: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            stream: cuda.CUstream,
        ):
            S = mX.shape[0]
            pf_dist = Int32(PF_DIST)
            if cutlass.const_expr(pf_mode == "off"):
                pf_dist = Int32(0)
            elif cutlass.const_expr(pf_mode == "short"):
                pf_dist = Int32(PF_DIST_SHORT)
            elif cutlass.const_expr(pf_mode == "auto"):
                if S <= Int32(PF_SHORT_M_THRESHOLD):
                    pf_dist = Int32(PF_DIST_SHORT)

            if cutlass.const_expr(mode == "persist_w"):
                grid_x = cutlass.min(S, Int32(P96_DEFAULT_CTAS))
                _persist_w_kernel(mX, mA, mW, mMod, mIdx, mX1, mM, S, grid_x).launch(
                    grid=[grid_x, 1, 1],
                    block=[THREADS_P96, 1, 1],
                    min_blocks_per_mp=8,
                    preferred_smem_carveout=0,
                    stream=stream,
                )
            elif cutlass.const_expr(mode == "persist_smem"):
                grid_x = cutlass.min(S, Int32(PSMEM_DEFAULT_CTAS))
                _persist_smem_kernel(mX, mA, mW, mMod, mIdx, mX1, mM, S, grid_x).launch(
                    grid=[grid_x, 1, 1],
                    block=[THREADS, 1, 1],
                    min_blocks_per_mp=minb,
                    stream=stream,
                )
            elif cutlass.const_expr(mode == "v2"):
                grid_x = (S + ROWS_PER_CTA_V2 - 1) // ROWS_PER_CTA_V2
                _v2_kernel(mX, mA, mW, mMod, mIdx, mX1, mM, pf_dist).launch(
                    grid=[grid_x, 1, 1],
                    block=[THREADS, 1, 1],
                    min_blocks_per_mp=minb,
                    preferred_smem_carveout=0,
                    stream=stream,
                )
            else:
                _stock_or_v1_kernel(mX, mA, mW, mMod, mIdx, mX1, mM, pf_dist).launch(
                    grid=[S, 1, 1],
                    block=[THREADS, 1, 1],
                    min_blocks_per_mp=minb,
                    preferred_smem_carveout=0,
                    stream=stream,
                )

        return _launch

    _compiled: dict[tuple[int, str, int, bool, str], object] = {}

    def _get_compiled(device_idx: int):
        mode, minb, m_normal, pf_mode = _resolve_adaln_runtime_cfg()
        key = (device_idx, mode, minb, m_normal, pf_mode)
        fn = _compiled.get(key)
        if fn is None:
            s = cute.sym_int()
            bf = cutlass.BFloat16
            fx = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fa = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fw = cute.runtime.make_fake_tensor(bf, (D,), stride=(1,), assumed_align=16)
            fmod = cute.runtime.make_fake_tensor(
                bf, (M_ROWS, MOD_D), stride=(MOD_D, 1), assumed_align=16
            )
            fidx = cute.runtime.make_fake_tensor(cutlass.Int32, (s,), stride=(1,), assumed_align=4)
            fx1 = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fm = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            launcher = _make_launcher(mode, minb, m_normal, pf_mode)
            fn = cute.compile(
                launcher,
                fx,
                fa,
                fw,
                fmod,
                fidx,
                fx1,
                fm,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled[key] = fn
        return fn


def adaln_cute_available(device: torch.device) -> bool:
    """Return True when SM100+ Blackwell CuTe-DSL AdaLN kernel is usable on ``device``."""
    return (
        _CUTE_AVAILABLE
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 10
    )


def _pad_mod_rows(mod: torch.Tensor) -> torch.Tensor:
    """Extend ``mod`` to ``M_ROWS`` rows without zero-filling (avoids FillFunctor<BFloat16>)."""
    rows = mod.shape[0]
    if rows == M_ROWS:
        return mod
    pad_rows = M_ROWS - rows
    if pad_rows <= rows:
        return torch.cat((mod, mod[:pad_rows]), dim=0)
    reps = (M_ROWS + rows - 1) // rows
    return mod.repeat(reps, 1)[:M_ROWS].contiguous()


def _ensure_aligned_32(t: torch.Tensor) -> torch.Tensor:
    """Ensure ``t`` is contiguous and 32-byte aligned for 256-bit ld/st.v8.u32 instructions."""
    if not t.is_contiguous():
        t = t.contiguous()
    if t.data_ptr() % 32 != 0:
        t = t.clone()
    return t


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_gate_res_norm_mod_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque Blackwell SM100+ CuTe-DSL custom op for gate_res_norm_mod (D=5376, cols 2/3/4)."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or mod.dtype != torch.bfloat16
    ):
        raise ValueError("adaln_gate_res_norm_mod_cute requires CUDA BF16 tensors x, a, w, mod")
    if a.shape != x.shape or x.shape[-1] != D:
        raise ValueError(
            f"Expected x and a of shape [..., {D}], got {tuple(x.shape)} vs {tuple(a.shape)}"
        )
    if w.ndim != 1 or w.shape[0] != D:
        raise ValueError(f"Expected w of shape ({D},), got {tuple(w.shape)}")
    if mod.ndim != 2 or mod.shape[1] != MOD_D or not (1 <= mod.shape[0] <= M_ROWS):
        raise ValueError(f"Expected mod of shape [1..{M_ROWS}, {MOD_D}], got {tuple(mod.shape)}")
    if idx.ndim != 1 or idx.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"Expected 1D int32/int64 idx, got shape={tuple(idx.shape)} dtype={idx.dtype}"
        )
    if any(t.device != x.device for t in (a, w, mod, idx)):
        raise ValueError("All inputs to adaln_gate_res_norm_mod_cute must reside on x.device")

    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    if idx.shape[0] != rows:
        raise ValueError(
            f"Expected idx length {rows} matching flattened x rows, got {idx.shape[0]}"
        )

    x1 = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    m = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    if rows == 0:
        return x1.view(x.shape), m.view(x.shape)

    a2 = _ensure_aligned_32(a.reshape(-1, D))
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(_pad_mod_rows(mod))
    idx1 = idx if idx.dtype == torch.int32 else idx.to(torch.int32)
    if not idx1.is_contiguous():
        idx1 = idx1.contiguous()

    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled(device_idx)(x2, a2, w1, mod2, idx1, x1, m)
    return x1.view(x.shape), m.view(x.shape)


@_adaln_gate_res_norm_mod_cute_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del a, w, mod, idx
    return x.new_empty(x.shape), x.new_empty(x.shape)


def adaln_gate_res_norm_mod_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL fused gate-residual + RMSNorm + indexed AdaLN modulation."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, w, mod)):
        raise ValueError("MiniMax-H3 CuTe-DSL gate_res_norm_mod does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_cute_u4(x, a, w, mod, idx)
