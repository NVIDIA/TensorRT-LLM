# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 NVLink 5 dual-addend SHARP and Lamport all-reduce kernels for Mistral Large 4 TP4."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir import ir as _ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils.smem_allocator import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._lamport import (
    ensure_process_group,
)

Int32 = cutlass.Int32
Int64 = cutlass.Int64
Float32 = cutlass.Float32
BFloat16 = cutlass.BFloat16

_HIDDEN = 6144
_WORLD = 4
_MAX_GRID = 152
_LAMPORT_MAX_ROWS = 256
_SHARP_CHUNK_ROWS = 2048


def _asm(result_type, operands, code: str, constraints: str, loc, ip, *, side_effects: bool = True):
    return llvm.inline_asm(
        result_type,
        [op.ir_value(loc=loc, ip=ip) for op in operands],
        code,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_v4_b32(addr: Int64, *, loc=None, ip=None):
    st = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), st, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _st_v4_b32(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [addr, w0, w1, w2, w3],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _multimem_st_v4(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [addr, w0, w1, w2, w3],
        "multimem.st.weak.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _multimem_ld_reduce_bf16x8(mc_addr: Int64, *, loc=None, ip=None):
    st = _asm(
        _ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [mc_addr],
        "multimem.ld_reduce.weak.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), st, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _multimem_red_add_release_sys(mc_addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [mc_addr, val],
        "multimem.red.release.sys.global.add.u32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def _ld_acquire_sys_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [addr], "ld.acquire.sys.global.u32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def _ld_volatile_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [addr], "ld.volatile.global.s32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def _st_volatile_i32(addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm(None, [addr, val], "st.volatile.global.s32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def _ld_v4_b32_volatile(addr: Int64, *, loc=None, ip=None):
    st = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr],
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), st, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _st_v4_b32_cg(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [addr, w0, w1, w2, w3],
        "st.global.cg.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _atom_add_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [addr, val],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf16x2_to_f32x2(word: Int32, *, loc=None, ip=None):
    st = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [word],
        "{\n.reg .b32 lo, hi;\nshl.b32 lo, $2, 16;\nand.b32 hi, $2, 0xffff0000;\n"
        "mov.b32 $0, lo;\nmov.b32 $1, hi;\n}",
        "=f,=f,r",
        loc,
        ip,
        side_effects=False,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), st, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), st, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f32x2_to_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(), [a, b], "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", loc, ip, side_effects=False
        )
    )


@dsl_user_op
def _add_bf16x2_rn(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [a, b],
            "add.rn.bf16x2 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _shfl_xor_f32(val: Float32, mask: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [val, mask],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _rsqrt_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [x], "rsqrt.approx.f32 $0, $1;", "=f,f", loc, ip, side_effects=False)
    )


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)


@dsl_user_op
def _fence_acq_rel_sys(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.sys;", "", loc, ip)


@dsl_user_op
def _fence_proxy_alias(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.alias;", "", loc, ip)


@dsl_user_op
def _i32_wrap_inc(val: Int32, *, loc=None, ip=None) -> Int32:
    """Return ``(val + 1) mod 2^32`` as signed int32."""
    return Int32(_asm(T.i32(), [val], "add.s32 $0, $1, 1;", "=r,r", loc, ip, side_effects=False))


@dsl_user_op
def _i32_wrap_target_x4(ep: Int32, *, loc=None, ip=None) -> Int32:
    """Return ``((ep + 1) * 4) mod 2^32`` as signed int32."""
    return Int32(
        _asm(
            T.i32(),
            [ep],
            "{ .reg .b32 t; add.s32 t, $1, 1; shl.b32 $0, t, 2; }",
            "=r,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _i32_mod_lt(cur: Int32, target: Int32, *, loc=None, ip=None) -> Int32:
    """Return 1 if ``cur`` is behind ``target`` in 32-bit modular arithmetic."""
    return Int32(
        _asm(
            T.i32(),
            [cur, target],
            "{ .reg .s32 d; .reg .pred p; sub.s32 d, $1, $2; setp.lt.s32 p, d, 0; selp.s32 $0, 1, 0, p; }",
            "=r,r,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _scrub_neg_zero_bf16x2(w: Int32, *, loc=None, ip=None) -> Int32:
    """Replace any BF16 ``-0.0`` (``0x8000``) lane in ``w`` with ``+0.0``."""
    return Int32(
        _asm(
            T.i32(),
            [w],
            "{\n.reg .b32 lo, hi;\n.reg .pred plo, phi;\n"
            "and.b32 lo, $1, 0x0000ffff;\nand.b32 hi, $1, 0xffff0000;\n"
            "setp.eq.u32 plo, lo, 0x00008000;\nsetp.eq.u32 phi, hi, 0x80000000;\n"
            "selp.b32 lo, 0, lo, plo;\nselp.b32 hi, 0, hi, phi;\n"
            "or.b32 $0, lo, hi;\n}",
            "=r,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _has_neg_zero_v4(w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None) -> Int32:
    """Return 1 if any of the 8 BF16 lanes in ``(w0..w3)`` equals ``-0.0``."""
    return Int32(
        _asm(
            T.i32(),
            [w0, w1, w2, w3],
            "{\n.reg .b32 a, b, c, d;\n.reg .pred p0, p1, p2, p3, p4, p5, p6, p7;\n"
            "and.b32 a, $1, 0x0000ffff; setp.eq.u32 p0, a, 0x00008000;\n"
            "and.b32 b, $1, 0xffff0000; setp.eq.u32 p1, b, 0x80000000;\n"
            "and.b32 c, $2, 0x0000ffff; setp.eq.u32 p2, c, 0x00008000;\n"
            "and.b32 d, $2, 0xffff0000; setp.eq.u32 p3, d, 0x80000000;\n"
            "or.pred p0, p0, p1; or.pred p2, p2, p3; or.pred p0, p0, p2;\n"
            "and.b32 a, $3, 0x0000ffff; setp.eq.u32 p4, a, 0x00008000;\n"
            "and.b32 b, $3, 0xffff0000; setp.eq.u32 p5, b, 0x80000000;\n"
            "and.b32 c, $4, 0x0000ffff; setp.eq.u32 p6, c, 0x00008000;\n"
            "and.b32 d, $4, 0xffff0000; setp.eq.u32 p7, d, 0x80000000;\n"
            "or.pred p4, p4, p5; or.pred p6, p6, p7; or.pred p4, p4, p6;\n"
            "or.pred p0, p0, p4;\n"
            "selp.u32 $0, 1, 0, p0;\n}",
            "=r,r,r,r,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@cute.jit
def _device_global_barrier(
    tid: Int32,
    grid_sz: Int32,
    local_arr_addr: Int64,
    uc_flag_addr: Int64,
    mc_flag_addr: Int64,
    target_val: Int32,
    s_done,
):
    """Synchronize all CTAs and all 4 ranks with one local atomic and one multicast add."""
    _fence_proxy_alias()
    cute.arch.barrier()
    if tid == Int32(0):
        arr = _atom_add_gpu_i32(local_arr_addr, Int32(1))
        if arr == grid_sz - Int32(1):
            _st_volatile_i32(local_arr_addr, Int32(0))
            _fence_acq_rel_sys()
            _multimem_red_add_release_sys(mc_flag_addr, Int32(1))
        cur = _ld_acquire_sys_i32(uc_flag_addr)
        while _i32_mod_lt(cur, target_val) != Int32(0):
            cur = _ld_acquire_sys_i32(uc_flag_addr)
        s_done[Int32(0)] = cur
    cute.arch.barrier()
    _fence_proxy_alias()


@cute.jit
def _row_res_norm_epilogue(
    row: Int32,
    tid: Int32,
    lane: Int32,
    warp: Int32,
    s_warp,
    sum_w0,
    res_base: Int64,
    w_base: Int64,
    out_base: Int64,
    eps: cutlass.Constexpr[float],
):
    """Add reduced row to residual in place and write RMSNorm output."""
    row_bytes = Int64(row) * Int64(_HIDDEN * 2)
    p_res = res_base + row_bytes
    p_out = out_base + row_bytes

    sum_sq = Float32(0.0)
    res_vals = []
    for v in cutlass.range_constexpr(3):
        off = Int64((v * 256 + tid) * 16)
        rs = _ld_v4_b32(p_res + off)
        sw = sum_w0[v]
        packed = []
        vals = []
        for j in cutlass.range_constexpr(4):
            a0, a1 = _bf16x2_to_f32x2(sw[j])
            r0, r1 = _bf16x2_to_f32x2(rs[j])
            n01 = _f32x2_to_bf16x2(a0 + r0, a1 + r1)
            n0, n1 = _bf16x2_to_f32x2(n01)
            sum_sq = sum_sq + n0 * n0 + n1 * n1
            packed.append(n01)
            vals.append((n0, n1))
        _st_v4_b32(p_res + off, packed[0], packed[1], packed[2], packed[3])
        res_vals.append(vals)

    sum_sq = sum_sq + _shfl_xor_f32(sum_sq, Int32(16))
    sum_sq = sum_sq + _shfl_xor_f32(sum_sq, Int32(8))
    sum_sq = sum_sq + _shfl_xor_f32(sum_sq, Int32(4))
    sum_sq = sum_sq + _shfl_xor_f32(sum_sq, Int32(2))
    sum_sq = sum_sq + _shfl_xor_f32(sum_sq, Int32(1))
    if lane == Int32(0):
        s_warp[warp] = sum_sq
    cute.arch.barrier()

    total = Float32(0.0)
    for wp in cutlass.range_constexpr(8):
        total = total + s_warp[wp]
    inv_rms = _rsqrt_approx(total * Float32(1.0 / float(_HIDDEN)) + Float32(eps))

    for v in cutlass.range_constexpr(3):
        off = Int64((v * 256 + tid) * 16)
        wv = _ld_v4_b32(w_base + off)
        vals = res_vals[v]
        ow = []
        for j in cutlass.range_constexpr(4):
            w0, w1 = _bf16x2_to_f32x2(wv[j])
            n0, n1 = vals[j]
            ow.append(_f32x2_to_bf16x2((n0 * inv_rms) * w0, (n1 * inv_rms) * w1))
        _st_v4_b32(p_out + off, ow[0], ow[1], ow[2], ow[3])


class ML4SharpTwoShotTiledDualARNorm:
    """L2-tiled 2-shot NVSwitch SHARP dual-addend all-reduce with residual add and RMSNorm."""

    def __init__(
        self, rank: int, eps: float, chunk_rows: int = _SHARP_CHUNK_ROWS, use_pdl: bool = True
    ):
        self.rank = rank
        self.eps = float(eps)
        self.chunk_rows = chunk_rows
        self.chunk_bytes = chunk_rows * _HIDDEN * 2
        self.use_pdl = bool(use_pdl)
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        routed: cute.Tensor,
        shared: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        symm_uc_ptr: Int64,
        symm_mc_ptr: Int64,
        flag_uc_ptr: Int64,
        flag_mc_ptr: Int64,
        state: cute.Tensor,
        m_rows: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        s_done = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        st_addr = state.iterator.toint()
        if tid == Int32(0):
            s_done[Int32(1)] = _ld_volatile_i32(st_addr)
        cute.arch.barrier()
        ep = s_done[Int32(1)]

        rt_base = routed.iterator.toint()
        sh_base = shared.iterator.toint()
        res_base = residual.iterator.toint()
        w_base = weight.iterator.toint()
        out_base = out.iterator.toint()
        row_bytes = Int64(_HIDDEN * 2)
        cbytes = Int64(self.chunk_bytes)

        base = Int32(0)
        while base < m_rows:
            c_rows = m_rows - base
            if c_rows > Int32(self.chunk_rows):
                c_rows = Int32(self.chunk_rows)

            slot = ep & Int32(1)
            in_uc = symm_uc_ptr + Int64(slot) * cbytes
            in_mc = symm_mc_ptr + Int64(slot) * cbytes
            sum_uc = symm_uc_ptr + Int64(Int32(2) + slot) * cbytes
            sum_mc = symm_mc_ptr + Int64(Int32(2) + slot) * cbytes

            # Stage routed + shared into local symmetric input slot.
            r = cta
            while r < c_rows:
                g_row = base + r
                p_rt = rt_base + Int64(g_row) * row_bytes
                p_sh = sh_base + Int64(g_row) * row_bytes
                p_in = in_uc + Int64(r) * row_bytes
                for v in cutlass.range_constexpr(3):
                    off = Int64((v * 256 + tid) * 16)
                    rv = _ld_v4_b32(p_rt + off)
                    sv = _ld_v4_b32(p_sh + off)
                    w0 = _add_bf16x2_rn(rv[0], sv[0])
                    w1 = _add_bf16x2_rn(rv[1], sv[1])
                    w2 = _add_bf16x2_rn(rv[2], sv[2])
                    w3 = _add_bf16x2_rn(rv[3], sv[3])
                    _st_v4_b32(p_in + off, w0, w1, w2, w3)
                r = r + grid_sz

            target = _i32_wrap_target_x4(ep)
            _device_global_barrier(
                tid, grid_sz, st_addr + Int64(4), flag_uc_ptr, flag_mc_ptr, target, s_done
            )

            # Reduce owned 1/4 rows via SHARP, multicast to peers, and apply epilogue.
            r = Int32(self.rank) + cta * Int32(_WORLD)
            while r < c_rows:
                p_mc = in_mc + Int64(r) * row_bytes
                p_smc = sum_mc + Int64(r) * row_bytes
                sum_vecs = []
                for v in cutlass.range_constexpr(3):
                    off = Int64((v * 256 + tid) * 16)
                    sw = _multimem_ld_reduce_bf16x8(p_mc + off)
                    _multimem_st_v4(p_smc + off, sw[0], sw[1], sw[2], sw[3])
                    sum_vecs.append(sw)
                _row_res_norm_epilogue(
                    base + r,
                    tid,
                    lane,
                    warp,
                    s_warp,
                    sum_vecs,
                    res_base,
                    w_base,
                    out_base,
                    self.eps,
                )
                r = r + grid_sz * Int32(_WORLD)

            _device_global_barrier(
                tid,
                grid_sz,
                st_addr + Int64(8),
                flag_uc_ptr + Int64(4),
                flag_mc_ptr + Int64(4),
                target,
                s_done,
            )

            # Apply epilogue to the remaining 3/4 rows from local unicast buffer.
            r = cta
            while r < c_rows:
                if (r & Int32(3)) != Int32(self.rank):
                    p_suc = sum_uc + Int64(r) * row_bytes
                    sum_vecs_p3 = []
                    for v in cutlass.range_constexpr(3):
                        off = Int64((v * 256 + tid) * 16)
                        sum_vecs_p3.append(_ld_v4_b32(p_suc + off))
                    _row_res_norm_epilogue(
                        base + r,
                        tid,
                        lane,
                        warp,
                        s_warp,
                        sum_vecs_p3,
                        res_base,
                        w_base,
                        out_base,
                        self.eps,
                    )
                r = r + grid_sz

            ep = _i32_wrap_inc(ep)
            base = base + Int32(self.chunk_rows)

        cute.arch.barrier()
        if tid == Int32(0):
            done = _atom_add_gpu_i32(st_addr + Int64(12), Int32(1))
            if done == grid_sz - Int32(1):
                _st_volatile_i32(st_addr + Int64(12), Int32(0))
                _st_volatile_i32(st_addr, ep)
                _fence_acq_rel_gpu()

        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        routed: cute.Tensor,
        shared: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        symm_uc_ptr: Int64,
        symm_mc_ptr: Int64,
        flag_uc_ptr: Int64,
        flag_mc_ptr: Int64,
        state: cute.Tensor,
        m_rows: Int32,
        grid_sz: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            routed,
            shared,
            residual,
            weight,
            out,
            symm_uc_ptr,
            symm_mc_ptr,
            flag_uc_ptr,
            flag_mc_ptr,
            state,
            m_rows,
            grid_sz,
        ).launch(
            grid=(grid_sz, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


ML4SharpTwoShotTiledDualARNorm.kernel.set_name_prefix(
    ML4SharpTwoShotTiledDualARNorm.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class ML4LamportZeroBarrierDualARNorm:
    """Zero-barrier 3-slot Lamport dual-addend all-reduce with residual add and RMSNorm."""

    def __init__(
        self,
        rank: int,
        eps: float,
        slot_bytes: int,
        rank_bytes: int,
        use_pdl: bool = True,
    ):
        self.rank = rank
        self.eps = float(eps)
        self.slot_bytes = slot_bytes
        self.rank_bytes = rank_bytes
        self.use_pdl = bool(use_pdl)
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        routed: cute.Tensor,
        shared: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        lamp_mc_ptr: Int64,
        local_buf: Int64,
        state: cute.Tensor,
        m_rows: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        s_meta = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        st_addr = state.iterator.toint()
        if tid == Int32(0):
            s_meta[Int32(0)] = _ld_volatile_i32(st_addr)
            s_meta[Int32(1)] = _ld_volatile_i32(st_addr + Int64(4))
        cute.arch.barrier()

        cur_slot = s_meta[Int32(0)]
        prev_m = s_meta[Int32(1)]
        prev_slot = cur_slot - Int32(1)
        if cur_slot == Int32(0):
            prev_slot = Int32(2)
        cur_off = Int64(cur_slot) * Int64(self.slot_bytes)
        prev_off = Int64(prev_slot) * Int64(self.slot_bytes)
        my_rank_off = Int64(self.rank) * Int64(self.rank_bytes)

        rt_base = routed.iterator.toint()
        sh_base = shared.iterator.toint()
        res_base = residual.iterator.toint()
        w_base = weight.iterator.toint()
        out_base = out.iterator.toint()
        row_bytes = Int64(_HIDDEN * 2)

        # Publish scrubbed routed + shared to all 4 peers via hardware multicast.
        row = cta
        while row < m_rows:
            rb = Int64(row) * row_bytes
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                rv = _ld_v4_b32(rt_base + rb + off)
                sv = _ld_v4_b32(sh_base + rb + off)
                pw = []
                for j in cutlass.range_constexpr(4):
                    a0, a1 = _bf16x2_to_f32x2(rv[j])
                    b0, b1 = _bf16x2_to_f32x2(sv[j])
                    pw.append(_scrub_neg_zero_bf16x2(_f32x2_to_bf16x2(a0 + b0, a1 + b1)))
                dst_mc = lamp_mc_ptr + cur_off + my_rank_off + rb + off
                _multimem_st_v4(dst_mc, pw[0], pw[1], pw[2], pw[3])
            row = row + grid_sz

        # Reset the previous local slot to -0.0 while multicast transfers are in flight.
        clr_rows = m_rows
        if prev_m > clr_rows:
            clr_rows = prev_m
        neg_zero = Int32(-2147450880)
        row = cta
        while row < clr_rows:
            rb = Int64(row) * row_bytes
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                for r_id in cutlass.range_constexpr(4):
                    p_addr = local_buf + prev_off + Int64(r_id) * Int64(self.rank_bytes) + rb + off
                    _st_v4_b32_cg(p_addr, neg_zero, neg_zero, neg_zero, neg_zero)
            row = row + grid_sz

        _fence_proxy_alias()

        # Poll all 4 peer slices in local cur_slot and apply residual add + RMSNorm.
        row = cta
        while row < m_rows:
            rb = Int64(row) * row_bytes
            sum_vecs = []
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                acc = [Float32(0.0)] * 8
                for r_id in cutlass.range_constexpr(4):
                    p_addr = local_buf + cur_off + Int64(r_id) * Int64(self.rank_bytes) + rb + off
                    vw = _ld_v4_b32_volatile(p_addr)
                    while _has_neg_zero_v4(vw[0], vw[1], vw[2], vw[3]) != Int32(0):
                        vw = _ld_v4_b32_volatile(p_addr)
                    for j in cutlass.range_constexpr(4):
                        x0, x1 = _bf16x2_to_f32x2(vw[j])
                        acc[2 * j] = acc[2 * j] + x0
                        acc[2 * j + 1] = acc[2 * j + 1] + x1
                sum_vecs.append(
                    tuple(_f32x2_to_bf16x2(acc[2 * j], acc[2 * j + 1]) for j in range(4))
                )
            _row_res_norm_epilogue(
                row, tid, lane, warp, s_warp, sum_vecs, res_base, w_base, out_base, self.eps
            )
            row = row + grid_sz

        cute.arch.barrier()
        if tid == Int32(0):
            arr = _atom_add_gpu_i32(st_addr + Int64(8), Int32(1))
            if arr == grid_sz - Int32(1):
                next_slot = cur_slot + Int32(1)
                if cur_slot == Int32(2):
                    next_slot = Int32(0)
                _st_volatile_i32(st_addr + Int64(8), Int32(0))
                _st_volatile_i32(st_addr, next_slot)
                _st_volatile_i32(st_addr + Int64(4), m_rows)
                _fence_acq_rel_gpu()

        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        routed: cute.Tensor,
        shared: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        lamp_mc_ptr: Int64,
        local_buf: Int64,
        state: cute.Tensor,
        m_rows: Int32,
        grid_sz: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            routed,
            shared,
            residual,
            weight,
            out,
            lamp_mc_ptr,
            local_buf,
            state,
            m_rows,
            grid_sz,
        ).launch(
            grid=(grid_sz, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


ML4LamportZeroBarrierDualARNorm.kernel.set_name_prefix(
    ML4LamportZeroBarrierDualARNorm.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@dataclass(frozen=True)
class SharpARWorkspace:
    """Symmetric memory workspace and compiled kernels for TP4 dual-addend SHARP all-reduce."""

    rank: int
    world: int
    max_rows: int
    lamp_max_rows: int
    chunk_rows: int
    num_sms: int
    eps: float
    use_pdl: bool
    data_buf: torch.Tensor
    data_uc_ptr: int
    data_mc_ptr: int
    lamp_buf: torch.Tensor
    lamp_mc_ptr: int
    lamp_local_ptr: int
    lamp_slot_bytes: int
    lamp_rank_bytes: int
    flag_buf: torch.Tensor
    flag_uc_ptr: int
    flag_mc_ptr: int
    state_sharp: torch.Tensor
    state_lamp: torch.Tensor
    fn_sharp: object
    fn_lamp: object


@lru_cache(maxsize=8)
def _compile_sharp_kernels(
    rank: int,
    eps: float,
    chunk_rows: int,
    lamp_slot_bytes: int,
    lamp_rank_bytes: int,
    use_pdl: bool,
    device: int,
):
    del device
    m = cute.sym_int32()
    rt = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    sh = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    rs = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    w = make_fake_compact_tensor(BFloat16, (_HIDDEN,), stride_order=(0,), assumed_align=16)
    out = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    st = make_fake_compact_tensor(Int32, (4,), stride_order=(0,), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    fn_sharp = cute.compile(
        ML4SharpTwoShotTiledDualARNorm(rank, eps, chunk_rows=chunk_rows, use_pdl=use_pdl),
        rt,
        sh,
        rs,
        w,
        out,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        st,
        Int32(1),
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )
    fn_lamp = cute.compile(
        ML4LamportZeroBarrierDualARNorm(
            rank, eps, lamp_slot_bytes, lamp_rank_bytes, use_pdl=use_pdl
        ),
        rt,
        sh,
        rs,
        w,
        out,
        Int64(0),
        Int64(0),
        st,
        Int32(1),
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )
    return fn_sharp, fn_lamp


def build_sharp_ar_workspace(
    rank: int,
    world: int = 4,
    max_rows: int = 8192,
    eps: float = 1e-5,
    *,
    use_pdl: bool = True,
) -> SharpARWorkspace | None:
    """Allocate TP4 symmetric memory with multicast handles and compile SHARP kernels."""
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    from ._lamport_topology import check_lamport_topology

    if world != _WORLD or max_rows <= 0 or torch.cuda.get_device_capability() != (10, 3):
        return None
    dev = torch.device("cuda", torch.cuda.current_device())
    try:
        ensure_process_group(rank, world)
        group = dist.group.WORLD
        name = getattr(group, "group_name", group)
        probe = symm_mem.empty((1,), dtype=torch.int32, device=dev)
        check_lamport_topology(probe, world)
        del probe
    except Exception:
        return None
    num_sms = min(int(torch.cuda.get_device_properties(dev).multi_processor_count), _MAX_GRID)

    chunk_rows = min(max_rows, _SHARP_CHUNK_ROWS)
    data_buf = symm_mem.empty((4, chunk_rows * _HIDDEN), dtype=torch.bfloat16, device=dev)
    dh = symm_mem.rendezvous(data_buf, group=name)
    data_mc_ptr = int(getattr(dh, "multicast_ptr", 0) or 0)

    lamp_max_rows = min(max_rows, _LAMPORT_MAX_ROWS)
    lamp_rank_bytes = lamp_max_rows * _HIDDEN * 2
    lamp_slot_bytes = world * lamp_rank_bytes
    lamp_buf = symm_mem.empty((3, world, lamp_max_rows, _HIDDEN), dtype=torch.bfloat16, device=dev)
    lamp_buf.view(torch.uint16).fill_(0x8000)
    lh = symm_mem.rendezvous(lamp_buf, group=name)
    lamp_mc_ptr = int(getattr(lh, "multicast_ptr", 0) or 0)
    lamp_local_ptr = int(lamp_buf.data_ptr())

    flag_buf = symm_mem.empty((4,), dtype=torch.int32, device=dev).zero_()
    fh = symm_mem.rendezvous(flag_buf, group=name)
    flag_mc_ptr = int(getattr(fh, "multicast_ptr", 0) or 0)

    mc_ok = all(p != 0 for p in (data_mc_ptr, lamp_mc_ptr, flag_mc_ptr))
    agreed = torch.tensor([1 if mc_ok else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    if int(agreed.item()) == 0:
        return None

    state_sharp = torch.zeros((4,), dtype=torch.int32, device=dev)
    state_lamp = torch.zeros((4,), dtype=torch.int32, device=dev)
    fn_sharp, fn_lamp = _compile_sharp_kernels(
        rank,
        float(eps),
        chunk_rows,
        lamp_slot_bytes,
        lamp_rank_bytes,
        bool(use_pdl),
        dev.index,
    )
    torch.cuda.synchronize()
    dist.barrier(group=group)

    return SharpARWorkspace(
        rank=rank,
        world=world,
        max_rows=max_rows,
        lamp_max_rows=lamp_max_rows,
        chunk_rows=chunk_rows,
        num_sms=num_sms,
        eps=float(eps),
        use_pdl=bool(use_pdl),
        data_buf=data_buf,
        data_uc_ptr=data_buf.data_ptr(),
        data_mc_ptr=data_mc_ptr,
        lamp_buf=lamp_buf,
        lamp_mc_ptr=lamp_mc_ptr,
        lamp_local_ptr=lamp_local_ptr,
        lamp_slot_bytes=lamp_slot_bytes,
        lamp_rank_bytes=lamp_rank_bytes,
        flag_buf=flag_buf,
        flag_uc_ptr=flag_buf.data_ptr(),
        flag_mc_ptr=flag_mc_ptr,
        state_sharp=state_sharp,
        state_lamp=state_lamp,
        fn_sharp=fn_sharp,
        fn_lamp=fn_lamp,
    )


def run_sharp_dual_allreduce_add_rmsnorm(
    ws: SharpARWorkspace,
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Execute fused ``(routed + shared) -> TP4 AllReduce -> + residual -> RMSNorm``."""
    m = routed.shape[0]
    if m == 0:
        return out
    grid_sz = min(m, ws.num_sms)
    if m <= ws.lamp_max_rows:
        ws.fn_lamp(
            routed,
            shared,
            residual,
            weight,
            out,
            ws.lamp_mc_ptr,
            ws.lamp_local_ptr,
            ws.state_lamp,
            m,
            grid_sz,
        )
    else:
        ws.fn_sharp(
            routed,
            shared,
            residual,
            weight,
            out,
            ws.data_uc_ptr,
            ws.data_mc_ptr,
            ws.flag_uc_ptr,
            ws.flag_mc_ptr,
            ws.state_sharp,
            m,
            grid_sz,
        )
    return out
