# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team
# SPDX-License-Identifier: Apache-2.0
"""PTX primitives for SM103 paged attention.

The tcgen05 wrappers follow vLLM's Apache-2.0 vllm/cute_utils/_tcgen05.py (commit bded28aa).
The E4M3-to-BF16 conversion follows vLLM's Muse Spark primitives.
"""

from __future__ import annotations

from cutlass import Boolean, Float32, Int32, Int64, Uint32, Uint64, cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm, vector
from cutlass.cutlass_dsl import T, dsl_user_op

NVVM_CTA_GROUP_MAP = [None, nvvm.CTAGroupKind.CTA_1, nvvm.CTAGroupKind.CTA_2]


LDST_MAP = {
    "32x32b": (nvvm.Tcgen05LdStShape.SHAPE_32X32B, 1),
    "16x128b": (nvvm.Tcgen05LdStShape.SHAPE_16X128B, 2),
    "16x256b": (nvvm.Tcgen05LdStShape.SHAPE_16X256B, 4),
}


L2_EVICT_FIRST = 0x12F0000000000000


def _asm(result, operands, text, constraints, *, side_effects=True, loc=None, ip=None):
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _ir(values, loc, ip):
    return [v.ir_value(loc=loc, ip=ip) for v in values]


def _tmem_ptr(addr, *, loc=None, ip=None):
    ptr_ty = llvm.PointerType.get(cute.AddressSpace.tmem.value)
    return llvm.inttoptr(ptr_ty, Int32(addr).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)


@dsl_user_op
def tmem_alloc(taddr: cute.Pointer, ncols: int = 512, *, loc=None, ip=None) -> None:
    nvvm.tcgen05_alloc(
        taddr.to_llvm_ptr(loc=loc, ip=ip),
        Uint32(ncols).ir_value(loc=loc, ip=ip),
        group=NVVM_CTA_GROUP_MAP[1],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_dealloc(ncols: int = 512, *, loc=None, ip=None) -> None:
    nvvm.tcgen05_dealloc(
        _tmem_ptr(0, loc=loc, ip=ip),
        Int32(ncols).ir_value(loc=loc, ip=ip),
        group=NVVM_CTA_GROUP_MAP[1],
        loc=loc,
        ip=ip,
    )


def make_bf16_idesc(
    mma_m: int, mma_n: int, *, transpose_a: bool = False, transpose_b: bool = False
):
    """kind::f16 instruction descriptor: BF16 A / B, FP32 D, dense."""
    idesc = Uint32((1 << 4) | (1 << 7) | (1 << 10) | ((mma_n >> 3) << 17) | ((mma_m >> 4) << 24))
    idesc |= Uint32(transpose_a) << 15
    idesc |= Uint32(transpose_b) << 16
    return idesc


def make_sdesc_128b_swizzle(lbo: int):
    """SMEM matrix descriptor (SM100) for 128B-swizzled operands: SBO = 8 rows x 128 B; start address OR-ed in."""
    sbo = 8 * 128
    return Uint64((lbo >> 4 << 16) | (sbo >> 4 << 32) | (1 << 46) | (2 << 61))


@dsl_user_op
def mma_ts_f16(d_tmem, a_tmem, b_desc, idesc, enable_input_d, *, loc=None, ip=None) -> None:
    """D (TMEM) (+)= A (TMEM) x B (SMEM descriptor), kind::f16, one CTA; issued by one elected thread."""
    with cute.arch.elect_one():
        nvvm.tcgen05_mma(
            nvvm.Tcgen05MMAKind.F16,
            NVVM_CTA_GROUP_MAP[1],
            _tmem_ptr(d_tmem, loc=loc, ip=ip),
            _tmem_ptr(a_tmem, loc=loc, ip=ip),
            Uint64(b_desc).ir_value(loc=loc, ip=ip),
            Int32(idesc).ir_value(loc=loc, ip=ip),
            Boolean(enable_input_d).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def commit(mbar, *, loc=None, ip=None):
    """Arrive on `mbar` once every tcgen05 op issued so far by this thread has completed."""
    with cute.arch.elect_one():
        nvvm.tcgen05_commit(
            mbar.to_llvm_ptr(loc=loc, ip=ip), group=NVVM_CTA_GROUP_MAP[1], loc=loc, ip=ip
        )


@dsl_user_op
def tmem_ld(row, col, shape: str, num: int, *, loc=None, ip=None):
    nvvm_shape, regs_per_num = LDST_MAP[shape]
    num_regs = regs_per_num * num
    tmem = (Int32(row) << Int32(16)) | Int32(col)
    tptr = _tmem_ptr(tmem, loc=loc, ip=ip)
    if num_regs == 1:
        reg = nvvm.tcgen05_ld(Int32.mlir_type, nvvm_shape, tptr, loc=loc, ip=ip)
        return Float32(llvm.bitcast(Float32.mlir_type, reg, loc=loc, ip=ip))
    vi = ir.VectorType.get([num_regs], Int32.mlir_type, loc=loc)
    vf = ir.VectorType.get([num_regs], Float32.mlir_type, loc=loc)
    regs = nvvm.tcgen05_ld(vi, nvvm_shape, tptr, loc=loc, ip=ip)
    return cute.TensorSSA(llvm.bitcast(vf, regs, loc=loc, ip=ip), (num_regs,), Float32)


@dsl_user_op
def tmem_ld_red_max(row, col, num: int, *, loc=None, ip=None):
    """SM103 `tcgen05.ld.red` of `num` f32 columns (32x32b) plus their max in one op. Returns (list, max)."""
    tmem = (Int32(row) << Int32(16)) | Int32(col)
    f32 = Float32.mlir_type
    regs = ", ".join(f"${i}" for i in range(num))
    out = llvm.inline_asm(
        llvm.StructType.get_literal([f32] * (num + 1)),
        [tmem.ir_value(loc=loc, ip=ip)],
        f"tcgen05.ld.red.sync.aligned.32x32b.x{num}.max.f32 {{{regs}}}, ${num}, [${num + 1}];",
        ",".join(["=f"] * (num + 1)) + ",r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    vals = [Float32(llvm.extractvalue(f32, out, [i], loc=loc, ip=ip)) for i in range(num + 1)]
    return vals[:num], vals[num]


@dsl_user_op
def tmem_st(row, col, shape: str, num: int, vals, *, loc=None, ip=None) -> None:
    if isinstance(vals, cute.TensorSSA):
        v2 = cute.make_rmem_tensor_like(vals)
        v2.store(vals)
        vals = v2
    vals = cute.recast_tensor(vals, Int32)
    nvvm_shape, regs_per_num = LDST_MAP[shape]
    num_regs = regs_per_num * num
    tmem = (Int32(row) << Int32(16)) | Int32(col)
    tptr = _tmem_ptr(tmem, loc=loc, ip=ip)
    if num_regs == 1:
        nvvm.tcgen05_st(nvvm_shape, tptr, vals[0].ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    else:
        vi = ir.VectorType.get([num_regs], Int32.mlir_type, loc=loc)
        vv = vector.from_elements(
            vi, [vals[i].ir_value(loc=loc, ip=ip) for i in range(num_regs)], loc=loc, ip=ip
        )
        nvvm.tcgen05_st(nvvm_shape, tptr, vv, loc=loc, ip=ip)


@dsl_user_op
def fence_after_thread_sync(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def fence_before_thread_sync(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def wait_ld(*, loc=None, ip=None):
    nvvm.tcgen05_wait(nvvm.Tcgen05WaitKind.LOAD, loc=loc, ip=ip)


@dsl_user_op
def wait_st(*, loc=None, ip=None):
    nvvm.tcgen05_wait(nvvm.Tcgen05WaitKind.STORE, loc=loc, ip=ip)


@dsl_user_op
def tma_load_2d_hint(
    dst: Int32, tensor_map: Int64, c0: Int32, c1: Int32, bar: Int32, *, loc=None, ip=None
) -> None:
    """Box of `tensor_map` at (c0, c1) (inner coordinate first) into shared `dst`, completing on mbarrier `bar`,
    L2 EVICT_FIRST."""
    _asm(
        None,
        _ir(
            (
                Int32(dst),
                Int64(tensor_map),
                Int32(c0),
                Int32(c1),
                Int32(bar),
                Int64(L2_EVICT_FIRST),
            ),
            loc,
            ip,
        ),
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [$0], [$1, {$2, $3}], [$4], $5;",
        "r,l,r,r,r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tma_prefetch_l2_2d(tensor_map: Int64, c0: Int32, c1: Int32, *, loc=None, ip=None) -> None:
    """Prefetch the box of `tensor_map` at (c0, c1) into L2 (no SMEM, no barrier)."""
    _asm(
        None,
        _ir((Int64(tensor_map), Int32(c0), Int32(c1)), loc, ip),
        "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [$0, {$1, $2}];",
        "l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tma_prefetch_desc(tensor_map: Int64, *, loc=None, ip=None) -> None:
    _asm(None, _ir((Int64(tensor_map),), loc, ip), "prefetch.tensormap [$0];", "l", loc=loc, ip=ip)


@dsl_user_op
def ld_g_s32_nc(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Read-only (stable for the whole launch) int32."""
    return Int32(
        _asm(
            T.i32(),
            _ir((Int64(addr),), loc, ip),
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_g_v4b32_cg(addr: Int64, *, loc=None, ip=None):
    """16 B through L2 (data another kernel or CTA wrote): four b32."""
    st = llvm.StructType.get_literal([T.i32()] * 4)
    v = _asm(
        st,
        _ir((Int64(addr),), loc, ip),
        "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), v, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_g_v4f32_cg(addr: Int64, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([T.f32()] * 4)
    v = _asm(
        st,
        _ir((Int64(addr),), loc, ip),
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), v, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_g_f32_cg(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Int64(addr),), loc, ip),
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_g_v4f32_cg_p(addr: Int64, pred, *, loc=None, ip=None):
    """ld.global.cg.v4.f32 when `pred`, else (0, 0, 0, 0) (no memory access)."""
    st = llvm.StructType.get_literal([T.f32()] * 4)
    v = _asm(
        st,
        _ir((Int64(addr), Int32(pred)), loc, ip),
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.f32 $0, 0f00000000;\n\tmov.f32 $1, 0f00000000;\n\t"
        "mov.f32 $2, 0f00000000;\n\tmov.f32 $3, 0f00000000;\n\t@p ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];\n\t}",
        "=f,=f,=f,=f,l,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), v, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def ld_g_v2f32_cg_p(addr: Int64, pred, *, loc=None, ip=None):
    """ld.global.cg.v2.f32 when `pred`, else (0, 0) (no memory access)."""
    st = llvm.StructType.get_literal([T.f32()] * 2)
    v = _asm(
        st,
        _ir((Int64(addr), Int32(pred)), loc, ip),
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\tmov.f32 $0, 0f00000000;\n\tmov.f32 $1, 0f00000000;\n\t"
        "@p ld.global.cg.v2.f32 {$0, $1}, [$2];\n\t}",
        "=f,=f,l,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), v, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def ld_g_f32_cg_p(addr: Int64, pred, other: float, *, loc=None, ip=None) -> Float32:
    """ld.global.cg.f32 when `pred`, else `other` (no memory access)."""
    return Float32(
        _asm(
            T.f32(),
            _ir((Int64(addr), Int32(pred)), loc, ip),
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.f32 $0, "
            + _f32hex(other)
            + ";\n\t@p ld.global.cg.f32 $0, [$1];\n\t}",
            "=f,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_g_v4f32(
    addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        _ir((Int64(addr), Float32(a), Float32(b), Float32(c), Float32(d)), loc, ip),
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_g_f32(addr: Int64, a: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int64(addr), Float32(a)), loc, ip),
        "st.global.f32 [$0], $1;",
        "l,f,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_g_v4b32(
    addr: Int64, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        _ir((Int64(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)), loc, ip),
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_g_v2b32(addr: Int64, a: Uint32, b: Uint32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int64(addr), Uint32(a), Uint32(b)), loc, ip),
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_g_u32(addr: Int64, a: Uint32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int64(addr), Uint32(a)), loc, ip),
        "st.global.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acq_rel.gpu;", "", loc=loc, ip=ip)


@dsl_user_op
def red_release_add_u32(addr: Int64, v: Uint32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int64(addr), Uint32(v)), loc, ip),
        "red.release.gpu.global.add.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atom_acq_rel_add_u32(addr: Int64, v: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            _ir((Int64(addr), Uint32(v)), loc, ip),
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_acquire_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            _ir((Int64(addr),), loc, ip),
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None) -> None:
    _asm(None, [], f"nanosleep.u32 {int(ns)};", "", loc=loc, ip=ip)


@dsl_user_op
def ld_s_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Int32(addr),), loc, ip),
            "ld.shared.f32 $0, [$1];",
            "=f,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_s_v2f32(addr: Int32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    st = llvm.StructType.get_literal([T.f32()] * 2)
    v = _asm(
        st,
        _ir((Int32(addr),), loc, ip),
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), v, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def st_s_v2f32(addr: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int32(addr), Float32(a), Float32(b)), loc, ip),
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_s_f32(addr: Int32, a: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int32(addr), Float32(a)), loc, ip),
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_s_v4f32(
    addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        _ir((Int32(addr), Float32(a), Float32(b), Float32(c), Float32(d)), loc, ip),
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_s_v4f32(addr: Int32, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([T.f32()] * 4)
    v = _asm(
        st,
        _ir((Int32(addr),), loc, ip),
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), v, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def bar_sync(bar_id: int, nthreads: int, *, loc=None, ip=None) -> None:
    _asm(None, [], f"bar.sync {int(bar_id)}, {int(nthreads)};", "", loc=loc, ip=ip)


@dsl_user_op
def e4m3x4_to_bf16x4(word: Uint32, *, loc=None, ip=None):
    """The four E4M3 bytes of `word` widened to BF16 (exact): (bytes 0-1, bytes 2-3) as BF16 pairs, the lower byte in
    the lower half."""
    pair = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        _ir((Uint32(word),), loc, ip),
        "{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, $2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 $0, lo;\n\tcvt.rn.bf16x2.e4m3x2 $1, hi;\n\t}",
        "=r,=r,r",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), pair, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Two FP32 -> one BF16 pair (round to nearest even), `lo` in the low half."""
    return Uint32(
        _asm(
            T.i32(),
            _ir((Float32(hi), Float32(lo)), loc, ip),
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


def _f32hex(v: float) -> str:
    import struct

    return "0f%08X" % struct.unpack("<I", struct.pack("<f", float(v)))[0]


@dsl_user_op
def ex2_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(x),), loc, ip),
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def lg2_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(x),), loc, ip),
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def div_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(a), Float32(b)), loc, ip),
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ldsm_x2_trans_b8(addr: Int32, *, loc=None, ip=None) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    st = llvm.StructType.get_literal([T.i32()] * 4)
    v = _asm(
        st,
        _ir((Int32(addr),), loc, ip),
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return tuple((Uint32(llvm.extractvalue(T.i32(), v, [i], loc=loc, ip=ip)) for i in range(4)))


@dsl_user_op
def fmax3(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir((Float32(a), Float32(b), Float32(c)), loc, ip),
            "max.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


def make_sdesc_sw32(lbo: int, sbo: int) -> Uint64:
    return Uint64(lbo >> 4 << 16 | sbo >> 4 << 32 | 1 << 46 | 6 << 61)


@dsl_user_op
def ld_s_v4b32(addr: Int32, *, loc=None, ip=None) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    st = llvm.StructType.get_literal([T.i32()] * 4)
    v = _asm(
        st,
        _ir((Int32(addr),), loc, ip),
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return tuple((Uint32(llvm.extractvalue(T.i32(), v, [i], loc=loc, ip=ip)) for i in range(4)))


@dsl_user_op
def st_s_v4b32(
    addr: Int32, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        _ir((Int32(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)), loc, ip),
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_s_s32(addr: Int32, a: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int32(addr), Int32(a)), loc, ip),
        "st.shared.s32 [$0], $1;",
        "r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bar_sync_dyn(bar_id: Int32, nthreads: int, *, loc=None, ip=None) -> None:
    _asm(
        None,
        _ir((Int32(bar_id),), loc, ip),
        f"bar.sync $0, {int(nthreads)};",
        "r,~{memory}",
        loc=loc,
        ip=ip,
    )
