# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PTX-level ops used by the conv, the GDP and the fused kernel, where CuTe has no op with the needed semantics or
rounding (named in each docstring). Each is a `dsl_user_op` that takes and returns DSL scalars, so call sites read like
`cute.arch` calls.

Most are NVVM dialect ops or LLVM NVVM intrinsics. This is the only module with inline assembly, which remains for:
  - fma_bf16: LLVM's fpext + fma form is not always selected as one BF16-operand FMA with high / low half operand
    selects;
  - prefetch_l2, store_hint: the NVVM forms (cp.async.bulk.prefetch, store.ext) are equivalent but give LLVM / ptxas
    more freedom, and the conv compiles to different code (register allocation, scheduling) with them;
  - tanh_approx: the llvm.nvvm.tanh.approx.f intrinsic is semantically equivalent, but LLVM schedules the code around
    it differently; inline asm keeps the codegen the dispatch tables were tuned on;
  - l2_policy, l2_discard: createpolicy / discard have no NVVM op or intrinsic;
  - the gate math (log_alpha_of, sigmoid_of and their BF16-word forms): a fixed-rounding sequence kept as one block,
    since as separate ops LLVM folds and reorders parts of it (e.g. a BF16 widen + add into one BF16 add);
  - tid_x_opaque, opaque: they exist to be opaque to LLVM.
"""

from __future__ import annotations

from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm, vector
from cutlass.cutlass_dsl import T as IRT
from cutlass.cutlass_dsl import dsl_user_op


def nvvm_intrinsic(result, name, args, loc, ip):
    """A call to the LLVM NVVM intrinsic `name` on DSL scalars."""
    return llvm.call_intrinsic(
        result, name, [a.ir_value(loc=loc, ip=ip) for a in args], [], [], loc=loc, ip=ip
    )


# ----------------------------------------------------------------------------------------------------- conv arithmetic
@dsl_user_op
def fma_bf16(a: Uint32, ah: int, b: Uint32, bh: int, c: Float32, *, loc=None, ip=None) -> Float32:
    """fma.rn.f32.bf16: half `ah` of the BF16x2 word a times half `bh` of word b, plus FP32 c (exact product, one
    rounding). One BF16-operand FMA with high / low half operand selects."""
    r = llvm.inline_asm(
        IRT.f32(),
        [
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
            Float32(c).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 a0, a1, b0, b1; mov.b32 {a0, a1}, $1; mov.b32 {b0, b1}, $2; "
        f"fma.rn.f32.bf16 $0, a{ah}, b{bh}, $3; }}",
        "=f,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(r)


def _pack(convert, element, lo, hi, rbits, loc, ip):
    """nvvm.convert_f32x2_to_{f16,bf16}x2 of (hi, lo) as one 32-bit word: lo in bits 0..15, hi in bits 16..31; RN, or
    RS with rbits (lo rounded with rbits[15:0] (FP16: [12:0]), hi with rbits[31:16] (FP16: [28:16]))."""
    vec = ir.VectorType.get(  # pyrefly: ignore[missing-attribute]
        [2], element.mlir_type, loc=loc
    )
    extra = (
        dict(rnd=nvvm.FPRoundingMode.RN)
        if rbits is None
        else dict(rnd=nvvm.FPRoundingMode.RS, random_bits=Uint32(rbits).ir_value(loc=loc, ip=ip))
    )
    word = convert(
        vec,
        Float32(hi).ir_value(loc=loc, ip=ip),
        Float32(lo).ir_value(loc=loc, ip=ip),
        **extra,
        loc=loc,
        ip=ip,
    )
    return Uint32(llvm.bitcast(IRT.i32(), word, loc=loc, ip=ip))


@dsl_user_op
def pack_f16x2_rs(lo: Float32, hi: Float32, rbits: Uint32, *, loc=None, ip=None) -> Uint32:
    """Stochastic round f32x2 to f16x2 (sm_100a / sm_103a / sm_107a) using rbits."""
    r = llvm.inline_asm(
        IRT.i32(),
        [
            Float32(hi).ir_value(loc=loc, ip=ip),
            Float32(lo).ir_value(loc=loc, ip=ip),
            Uint32(rbits).ir_value(loc=loc, ip=ip),
        ],
        "cvt.rs.f16x2.f32 $0, $1, $2, $3;",
        "=r,f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint32(r)


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """cvt.rn.bf16x2.f32: lo in bits 0..15, hi in bits 16..31."""
    return _pack(nvvm.convert_f32x2_to_bf16x2, BFloat16, lo, hi, None, loc, ip)


@dsl_user_op
def pack_bf16x2_rs(lo: Float32, hi: Float32, rbits: Uint32, *, loc=None, ip=None) -> Uint32:
    """Stochastic round f32x2 to bf16x2 (sm_100a / sm_103a / sm_107a) using rbits."""
    r = llvm.inline_asm(
        IRT.i32(),
        [
            Float32(hi).ir_value(loc=loc, ip=ip),
            Float32(lo).ir_value(loc=loc, ip=ip),
            Uint32(rbits).ir_value(loc=loc, ip=ip),
        ],
        "cvt.rs.bf16x2.f32 $0, $1, $2, $3;",
        "=r,f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint32(r)


@dsl_user_op
def bf16x2_lo_f32(w: Uint32, *, loc=None, ip=None) -> Float32:
    """The BF16 in bits 0..15 of w as FP32 (its bits shifted up)."""
    return Float32(
        llvm.bitcast(IRT.f32(), (Uint32(w) << Uint32(16)).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@dsl_user_op
def bf16x2_hi_f32(w: Uint32, *, loc=None, ip=None) -> Float32:
    """The BF16 in bits 16..31 of w as FP32 (its bits, low half cleared)."""
    return Float32(
        llvm.bitcast(
            IRT.f32(), (Uint32(w) & Uint32(0xFFFF0000)).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
        )
    )


@dsl_user_op
def tanh_approx(a: Float32, *, loc=None, ip=None) -> Float32:
    """tanh.approx.f32 (one special-function tanh; max relative error ~2^-11, PTX ISA)."""
    r = llvm.inline_asm(
        IRT.f32(),
        [Float32(a).ir_value(loc=loc, ip=ip)],
        "tanh.approx.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(r)


# ------------------------------------------------------------------------------------------- L2 hints and prefetches
@dsl_user_op
def prefetch_l2(address: Int64, nbytes: int, *, loc=None, ip=None) -> None:
    """cp.async.bulk.prefetch.L2.global [address], nbytes (16-B aligned, multiple of 16)."""
    llvm.inline_asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip)],
        f"cp.async.bulk.prefetch.L2.global [$0], {nbytes};",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def l2_policy(kind: str, *, loc=None, ip=None) -> Int64:
    """createpolicy.fractional.L2::<kind>.b64 (fraction 1.0): a 64-bit L2 cache-eviction policy for cache_hint ops."""
    r = llvm.inline_asm(
        IRT.i64(),
        [],
        f"createpolicy.fractional.L2::{kind}.b64 $0, 1.0;",
        "=l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int64(r)


@dsl_user_op
def l2_discard(address, *, loc=None, ip=None) -> None:
    """discard.global.L2 [a], 128: drop the 128-B L2 line at `address` without write-back; its memory contents become
    undefined. Only for dead scratch lines whose readers have all completed."""
    llvm.inline_asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "discard.global.L2 [$0], 128;",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def store_hint(address, words, policy, *, loc=None, ip=None) -> None:
    """st.global.L2::cache_hint.v{2,4}.b32: an 8/16-B vector store with an L2 eviction policy."""
    n = len(words)
    regs = ", ".join(f"${i + 1}" for i in range(n))
    llvm.inline_asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip)]
        + [Uint32(w).ir_value(loc=loc, ip=ip) for w in words]
        + [Int64(policy).ir_value(loc=loc, ip=ip)],
        f"st.global.L2::cache_hint.v{n}.b32 [$0], {{{regs}}}, ${n + 1};",
        "l," + ",".join("r" * n) + ",l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


# -------------------------------------------------------------------------------------------------------- gate math
# Gate math with fixed roundings: exp(v) as `mul.f32 v, log2e; ex2.approx.f32`, log as the FTZ libdevice __nv_logf
# sequence (_LOGF), 1/x as div.full.f32 (the roundings of the frameworks' Triton gate-prep kernel). CuTe's
# math library has no ops with exactly these roundings. The conv spells the whole sequence out (log_alpha_of /
# sigmoid_of and their BF16-word forms). The fused kernel (gdp_stages.gate_log_alpha / gate_beta) uses two
# one-instruction ops (ex2_approx, div_full) inside CuTe expressions, and its softplus takes cute.math.log, which must
# give the same values as _LOGF. The fused and separate paths then see the same gates: the package's gate-prep and
# contract tests check log_alpha / beta bit for bit.
_LOGF = (
    "setp.lt.f32 p2, s, 0f00800000; mul.rn.f32 t, s, 0f4B000000; selp.f32 s, t, s, p2; "
    "selp.f32 k, 0fC1B80000, 0f00000000, p2; add.s32 i, s, -1059760811; and.b32 i, i, -8388608; sub.s32 u, s, i; "
    "cvt.rn.f32.s32 t, i; fma.rn.ftz.f32 k, t, 0f34000000, k; add.rn.f32 u, u, 0fBF800000; "
    "fma.rn.ftz.f32 p, 0fBE055027, u, 0f3E1039F6; fma.rn.ftz.f32 p, p, u, 0fBDF8CDCC; "
    "fma.rn.ftz.f32 p, p, u, 0f3E0F2955; fma.rn.ftz.f32 p, p, u, 0fBE2AD8B9; fma.rn.ftz.f32 p, p, u, 0f3E4CED0B; "
    "fma.rn.ftz.f32 p, p, u, 0fBE7FFF22; fma.rn.ftz.f32 p, p, u, 0f3EAAAA78; fma.rn.ftz.f32 p, p, u, 0fBF000000; "
    "mul.rn.f32 p, u, p; fma.rn.ftz.f32 p, p, u, u; fma.rn.ftz.f32 lg, k, 0f3F317218, p; "
    "setp.lt.u32 p3, s, 2139095040; fma.rn.ftz.f32 t, s, 0f7F800000, 0f7F800000; selp.f32 lg, lg, t, p3; "
)


def f32_imm(value):
    """A PTX FP32 immediate (0fXXXXXXXX) of `value` rounded to FP32."""
    import struct

    return "0f%08X" % struct.unpack(">I", struct.pack(">f", float(value)))[0]


@dsl_user_op
def log_alpha_of(
    a: Float32, dt_bias: Float32, a_log: Float32, clamp=None, *, loc=None, ip=None
) -> Float32:
    """-exp(A_log) * softplus(a + dt_bias), softplus(z) = z if z > 20 else log(1 + exp(min(z, 20))); clamp (a
    compile-time float c > 0, or None): then max(., -c) in FP32 (gdp_conv_replay's g_clamp; one max.f32)."""
    r = llvm.inline_asm(
        IRT.f32(),
        [
            Float32(a).ir_value(loc=loc, ip=ip),
            Float32(dt_bias).ir_value(loc=loc, ip=ip),
            Float32(a_log).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 z, m, e, s, t, k, i, u, p, lg, sp, du, r; .reg .pred p2, p3, p5, p6; "
        "add.rn.f32 z, $1, $2; min.f32 m, z, 0f41A00000; mul.rn.f32 m, m, 0f3FB8AA3B; ex2.approx.f32 e, m; "
        "add.rn.f32 s, e, 0f3F800000; sub.rn.f32 du, s, 0f3F800000; "
        + _LOGF
        + "setp.eq.f32 p6, s, 0f00000000; selp.f32 lg, 0fFF800000, lg, p6; "
        "div.full.f32 r, e, du; mul.rn.f32 lg, lg, r; "
        "setp.eq.f32 p6, du, 0f00000000; selp.f32 lg, e, lg, p6; "
        "setp.gt.f32 p5, z, 0f41A00000; selp.f32 sp, z, lg, p5; "
        "mul.rn.f32 e, $3, 0f3FB8AA3B; ex2.approx.f32 e, e; sub.rn.f32 e, 0f00000000, e; "
        + (
            "mul.rn.f32 $0, e, sp; }"
            if clamp is None
            else f"mul.rn.f32 e, e, sp; max.f32 $0, e, {f32_imm(-clamp)}; }}"
        ),
        "=f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(r)


@dsl_user_op
def sigmoid_of(b: Float32, *, loc=None, ip=None) -> Float32:
    """1 / (1 + exp(-b))."""
    r = llvm.inline_asm(
        IRT.f32(),
        [Float32(b).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 t, o; sub.rn.f32 t, 0f00000000, $1; mul.rn.f32 t, t, 0f3FB8AA3B; ex2.approx.f32 t, t; "
        "add.rn.f32 t, t, 0f3F800000; mov.b32 o, 0f3F800000; div.full.f32 $0, o, t; }",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(r)


# _LOGF with typed f32 / b32 registers (the BF16-word forms keep the BF16 halves in .b16 registers)
_LOGF_TYPED = (
    "setp.lt.f32 p2, s, 0f00800000; mul.rn.f32 t, s, 0f4B000000; selp.f32 s, t, s, p2; "
    "selp.f32 k, 0fC1B80000, 0f00000000, p2; mov.b32 si, s; add.s32 i, si, -1059760811; and.b32 i, i, -8388608; "
    "sub.s32 ui, si, i; cvt.rn.f32.s32 t, i; fma.rn.ftz.f32 k, t, 0f34000000, k; mov.b32 u, ui; "
    "add.rn.f32 u, u, 0fBF800000; "
    "fma.rn.ftz.f32 p, 0fBE055027, u, 0f3E1039F6; fma.rn.ftz.f32 p, p, u, 0fBDF8CDCC; "
    "fma.rn.ftz.f32 p, p, u, 0f3E0F2955; fma.rn.ftz.f32 p, p, u, 0fBE2AD8B9; fma.rn.ftz.f32 p, p, u, 0f3E4CED0B; "
    "fma.rn.ftz.f32 p, p, u, 0fBE7FFF22; fma.rn.ftz.f32 p, p, u, 0f3EAAAA78; fma.rn.ftz.f32 p, p, u, 0fBF000000; "
    "mul.rn.f32 p, u, p; fma.rn.ftz.f32 p, p, u, u; fma.rn.ftz.f32 lg, k, 0f3F317218, p; "
    "setp.lt.u32 p3, si, 2139095040; fma.rn.ftz.f32 t, s, 0f7F800000, 0f7F800000; selp.f32 lg, lg, t, p3; "
)


@dsl_user_op
def log_alpha_bf16_half(
    word: Uint32, half: int, dt_bias: Uint32, a_log: Uint32, clamp=None, *, loc=None, ip=None
) -> Uint32:
    """log_alpha_of on half `half` of a BF16x2 word, FP32 dt_bias / A_log given as bits; returns the FP32 bits.
    clamp: as log_alpha_of's."""
    r = llvm.inline_asm(
        IRT.i32(),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Uint32(dt_bias).ir_value(loc=loc, ip=ip),
            Uint32(a_log).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 h0, h1; .reg .f32 z, m, e, s, t, k, u, p, lg, sp, du, r; .reg .b32 i, si, ui; "
        ".reg .pred p2, p3, p5, p6; mov.b32 {h0, h1}, $1; "
        f"cvt.f32.bf16 z, h{half}; "
        + "add.rn.f32 z, z, $2; min.f32 m, z, 0f41A00000; mul.rn.f32 m, m, 0f3FB8AA3B; ex2.approx.f32 e, m; "
        "add.rn.f32 s, e, 0f3F800000; sub.rn.f32 du, s, 0f3F800000; "
        + _LOGF_TYPED
        + "setp.eq.f32 p6, s, 0f00000000; selp.f32 lg, 0fFF800000, lg, p6; "
        "div.full.f32 r, e, du; mul.rn.f32 lg, lg, r; "
        "setp.eq.f32 p6, du, 0f00000000; selp.f32 lg, e, lg, p6; "
        "setp.gt.f32 p5, z, 0f41A00000; selp.f32 sp, z, lg, p5; "
        "mul.rn.f32 e, $3, 0f3FB8AA3B; ex2.approx.f32 e, e; sub.rn.f32 e, 0f00000000, e; "
        "mul.rn.f32 e, e, sp; "
        + ("" if clamp is None else f"max.f32 e, e, {f32_imm(-clamp)}; ")
        + "mov.b32 $0, e; }",
        "=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint32(r)


@dsl_user_op
def sigmoid_bf16_half(word: Uint32, half: int, *, loc=None, ip=None) -> Uint32:
    """sigmoid_of on half `half` of a BF16x2 word; returns the FP32 bits."""
    r = llvm.inline_asm(
        IRT.i32(),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h0, h1; .reg .f32 t, o; mov.b32 {h0, h1}, $1; "
        f"cvt.f32.bf16 t, h{half}; "
        + "sub.rn.f32 t, 0f00000000, t; mul.rn.f32 t, t, 0f3FB8AA3B; ex2.approx.f32 t, t; "
        "add.rn.f32 t, t, 0f3F800000; mov.f32 o, 0f3F800000; div.full.f32 t, o, t; mov.b32 $0, t; }",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint32(r)


@dsl_user_op
def ex2_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    """ex2.approx.f32 without .ftz (cute.math.exp2(fastmath=True) adds .ftz)."""
    return Float32(nvvm_intrinsic(IRT.f32(), "llvm.nvvm.ex2.approx.f32", [Float32(x)], loc, ip))


@dsl_user_op
def rcp_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    """rcp.approx.ftz.f32 (one special-function reciprocal; max error 1 ulp; a subnormal result flushes to +0)."""
    return Float32(nvvm_intrinsic(IRT.f32(), "llvm.nvvm.rcp.approx.ftz.f", [Float32(x)], loc, ip))


@dsl_user_op
def div_full(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """div.full.f32 (FP32 `/` lowers to div.rn)."""
    return Float32(
        nvvm_intrinsic(IRT.f32(), "llvm.nvvm.div.full", [Float32(a), Float32(b)], loc, ip)
    )


@dsl_user_op
def tid_x_opaque(*, loc=None, ip=None) -> Int32:
    """%tid.x read through side-effecting inline asm, so every call is a fresh read. A plain %tid.x is loop-invariant,
    so LLVM hoists it, and the lane address math built on it, out of the persistent item loop; those values then stay
    live across the whole loop and push the kernel past its register budget into spills. Re-reading it per item keeps
    that math inside the loop. LLVM no longer knows the result is small and non-negative, so callers mask it (& 255)."""
    return Int32(
        llvm.inline_asm(
            IRT.i32(),
            [],
            "mov.u32 $0, %tid.x;",
            "=r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def opaque(x: Int32, *, loc=None, ip=None) -> Int32:
    """x passed through a side-effecting mov, so LLVM cannot see where it came from. For a loop such as
    `range(3, opaque(sel(flush, 6, 3)), unroll=1)`, LLVM would otherwise know the trip count is 0 or 3 and unroll the
    body (or if-convert it into straight-line predicated code), duplicating it and making the common zero-trip path
    step through the flush-only work. With the count opaque the loop stays rolled behind a single branch."""
    return Int32(
        llvm.inline_asm(
            IRT.i32(),
            [Int32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def named_barrier_sync(barrier_id: int, count: int, *, loc=None, ip=None) -> None:
    """barrier.cta.sync barrier_id, count without .aligned (the roles reach it from different instructions)."""
    nvvm.barrier_cta_sync(
        Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(count).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def named_barrier_arrive(barrier_id: int, count: int, *, loc=None, ip=None) -> None:
    """barrier.cta.arrive barrier_id, count without .aligned (non-blocking; release)."""
    nvvm.barrier_cta_arrive(
        Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(count).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def load_hint(address, n: int, policy, *, loc=None, ip=None):
    """ld.global.L2::cache_hint.v{n}.b32 (nvvm.load_ext with an L2 cache hint): an 8/16-B vector load with an L2
    eviction policy (CuTe's autovec copy has no cache-hint form); returns n Uint32. A real load of a global pointer, so
    LLVM keeps it ordered with stores that may alias it (the conv-state tap rows are overwritten in the same kernel when
    R_c == T + 2)."""
    pointer = llvm.inttoptr(
        llvm.PointerType.get(1),  # pyrefly: ignore[missing-attribute]
        Int64(address).ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    words = nvvm.load_ext(
        ir.VectorType.get([n], IRT.i32(), loc=loc),  # pyrefly: ignore[missing-attribute]
        pointer,
        l2_cache_hint=Int64(policy).ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    return [Uint32(vector.extract(words, [], [i], loc=loc, ip=ip)) for i in range(n)]
