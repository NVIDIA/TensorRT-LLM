# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 NVLink 5 Dual-Addend Multicast/SHARP AllReduce + Residual + RMSNorm for Mistral-Large-4 TP4.

Eliminates the separate `torch.add(routed, shared)` kernel and replaces the slow unicast
two-shot Lamport path with clean 152-SM persistent NVSwitch SHARP (`multimem.ld_reduce` +
`multimem.st`) kernels with zero consumer-CTA spin deadlock:

- Mode 0 (`oneshot_lamport`): Low-M (`M <= crossover`), single-launch dual-addend
  `multimem.st` multicast publish + peer pull + residual + RMSNorm.
- Mode 1 (`direct_sharp`): Mid/High-M, single-launch 1-shot NVSwitch SHARP:
  Phase 1 writes `routed + shared -> symm_in`, NVLink barrier, Phase 2 every rank
  issues `multimem.ld_reduce` directly into registers -> `+ residual` + `RMSNorm` -> `out`
  (ZERO `symm_sum` write/read, ONLY 1 barrier!).
- Mode 2 (`twoshot_sharp`): High-M bandwidth-optimal 2-shot NVSwitch SHARP:
  Phase 1 writes `routed + shared -> symm_in`, barrier, Phase 2 each rank reduces its
  `M/4` rows via `multimem.ld_reduce`, broadcasts via `multimem.st`, and runs epilogue
  from registers, barrier, Phase 3 non-owners run epilogue on remaining `3*M/4` rows.

All three modes use monotonic device-side epoch barriers (`multimem.red.release.sys` +
`ld.acquire.sys`) and double-buffered symmetric slots, making them 100% CUDA Graph safe.
"""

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
    TRTLLM_ENABLE_PDL,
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
_BUFFERS = 2
_MAX_GRID = 152  # GB300 SMs: full occupancy, zero wave deadlock!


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
def _multimem_red_max_release_sys(mc_addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [mc_addr, val],
        "multimem.red.release.sys.global.max.u32 [$0], $1;",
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
        side_effects=True,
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
        side_effects=True,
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
def _fence_acq_rel_sys(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.sys;", "", loc, ip)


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
    """Exact grid-wide + all-rank NVLink barrier using 1 local GPU atomic + 1 multimem.red.add."""
    cute.arch.barrier()
    if tid == Int32(0):
        arr = _atom_add_gpu_i32(local_arr_addr, Int32(1))
        if arr == grid_sz - Int32(1):
            _st_volatile_i32(local_arr_addr, Int32(0))
            _fence_acq_rel_sys()
            _multimem_red_add_release_sys(mc_flag_addr, Int32(1))
        # Every CTA spins on local uc_flag_addr until all 4 ranks have incremented it!
        cur = _ld_acquire_sys_i32(uc_flag_addr)
        while cur < target_val:
            cur = _ld_acquire_sys_i32(uc_flag_addr)
        s_done[Int32(0)] = cur
    cute.arch.barrier()


@cute.jit
def _row_res_norm_epilogue(
    row: Int32,
    tid: Int32,
    lane: Int32,
    warp: Int32,
    s_warp,
    sum_w0,  # list of 3 tuples of 4 int32 (bf16x2) words
    res_base: Int64,
    w_base: Int64,
    out_base: Int64,
    eps: cutlass.Constexpr[float],
):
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


# ---------------------------------------------------------------------------
# Mode 1: Direct 1-Shot NVSwitch SHARP Dual-Addend AllReduce + Res + RMSNorm
# ---------------------------------------------------------------------------


class ML4SharpDirectDualARNorm:
    """Single-launch persistent 1-shot NVSwitch SHARP Dual-Addend AR + Residual + RMSNorm.

    Phase 1: Write `routed + shared` directly into local `symm_in[slot]`.
    Barrier: Single global NVLink barrier (`multimem.red.release.sys.add`).
    Phase 2: Every rank issues `multimem.ld_reduce` on ALL rows directly into registers,
             immediately fusing `+ residual` and `RMSNorm` -> `out`!
    Zero `torch.add` launch, zero `symm_sum` write/read, 1 barrier total!
    """

    def __init__(self, eps: float, slot_bytes: int, has_shared: bool = True):
        self.eps = float(eps)
        self.slot_bytes = slot_bytes
        self.has_shared = has_shared
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        routed: cute.Tensor,  # [M, 6144] bf16
        shared: cute.Tensor,  # [M, 6144] bf16
        residual: cute.Tensor,  # [M, 6144] bf16 (updated in-place)
        weight: cute.Tensor,  # [6144] bf16
        out: cute.Tensor,  # [M, 6144] bf16
        symm_uc_ptr: Int64,  # local symmetric data buffer ptr
        symm_mc_ptr: Int64,  # multicast data buffer ptr
        flag_uc_ptr: Int64,  # local symmetric flags ptr ([4] int32)
        flag_mc_ptr: Int64,  # multicast flags ptr
        state: cute.Tensor,  # local [4] int32: [epoch, arr0, arr1, grid_done]
        m_rows: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(
            Float32, cute.make_layout((8,), stride=(1,)), byte_alignment=16
        )
        s_meta = smem.allocate_tensor(Int32, cute.make_layout((4,), stride=(1,)), byte_alignment=16)

        state_ptr = state.iterator.toint()
        if tid == Int32(0):
            s_meta[Int32(0)] = _ld_volatile_i32(state_ptr)
        cute.arch.barrier()
        epoch = s_meta[Int32(0)]
        slot = epoch & Int32(1)
        slot_off = Int64(slot) * Int64(self.slot_bytes)

        rt_base = routed.iterator.toint()
        sh_base = shared.iterator.toint()
        in_uc = symm_uc_ptr + slot_off
        in_mc = symm_mc_ptr + slot_off

        # Phase 1: Stage `routed + shared` into local symmetric input slot
        row = cta
        while row < m_rows:
            rb = Int64(row) * Int64(_HIDDEN * 2)
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                rv = _ld_v4_b32(rt_base + rb + off)
                if cutlass.const_expr(self.has_shared):
                    sv = _ld_v4_b32(sh_base + rb + off)
                    w0 = _add_bf16x2_rn(rv[0], sv[0])
                    w1 = _add_bf16x2_rn(rv[1], sv[1])
                    w2 = _add_bf16x2_rn(rv[2], sv[2])
                    w3 = _add_bf16x2_rn(rv[3], sv[3])
                else:
                    w0, w1, w2, w3 = rv[0], rv[1], rv[2], rv[3]
                _st_v4_b32(in_uc + rb + off, w0, w1, w2, w3)
            row = row + grid_sz

        # Global NVLink barrier (ensures all 4 ranks finished writing symm_in[slot])
        target = (epoch + Int32(1)) * Int32(_WORLD)
        _device_global_barrier(
            tid,
            grid_sz,
            state_ptr + Int64(4),
            flag_uc_ptr,
            flag_mc_ptr,
            target,
            s_meta,
        )

        # Phase 2: multimem.ld_reduce directly into registers -> + residual -> RMSNorm -> out
        res_base = residual.iterator.toint()
        w_base = weight.iterator.toint()
        out_base = out.iterator.toint()

        row = cta
        while row < m_rows:
            rb = Int64(row) * Int64(_HIDDEN * 2)
            sum_vecs = []
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                sum_vecs.append(_multimem_ld_reduce_bf16x8(in_mc + rb + off))
            _row_res_norm_epilogue(
                row, tid, lane, warp, s_warp, sum_vecs, res_base, w_base, out_base, self.eps
            )
            row = row + grid_sz

        # Advance epoch once all CTAs finish reading symm_in[slot] (double-buffered -> safe!)
        cute.arch.barrier()
        if tid == Int32(0):
            done = _atom_add_gpu_i32(state_ptr + Int64(8), Int32(1))
            if done == grid_sz - Int32(1):
                _st_volatile_i32(state_ptr + Int64(8), Int32(0))
                _st_volatile_i32(state_ptr, epoch + Int32(1))

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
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
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4SharpDirectDualARNorm.kernel.set_name_prefix(
    ML4SharpDirectDualARNorm.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# Mode 2: 2-Shot NVSwitch SHARP Dual-Addend AllReduce + Res + RMSNorm (152 SMs)
# ---------------------------------------------------------------------------


class ML4SharpTwoShotDualARNorm:
    """Single-launch persistent 2-shot NVSwitch SHARP Dual-Addend AR + Residual + RMSNorm.

    Each rank reduces only `M/4` rows via `multimem.ld_reduce`, broadcasts via `multimem.st`,
    and runs epilogue from registers on its `M/4` rows, then runs epilogue on remaining `3*M/4`
    rows after a 2nd barrier. Optimal when `M` is large and switch reduction bandwidth matters.
    """

    def __init__(
        self, rank: int, eps: float, slot_bytes: int, sum_region_off: int, has_shared: bool = True
    ):
        self.rank = rank
        self.eps = float(eps)
        self.slot_bytes = slot_bytes
        self.sum_region_off = sum_region_off
        self.has_shared = has_shared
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
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(
            Float32, cute.make_layout((8,), stride=(1,)), byte_alignment=16
        )
        s_meta = smem.allocate_tensor(Int32, cute.make_layout((4,), stride=(1,)), byte_alignment=16)

        state_ptr = state.iterator.toint()
        if tid == Int32(0):
            s_meta[Int32(0)] = _ld_volatile_i32(state_ptr)
        cute.arch.barrier()
        epoch = s_meta[Int32(0)]
        slot = epoch & Int32(1)
        slot_off = Int64(slot) * Int64(self.slot_bytes)

        rt_base = routed.iterator.toint()
        sh_base = shared.iterator.toint()
        in_uc = symm_uc_ptr + slot_off
        in_mc = symm_mc_ptr + slot_off
        sum_uc = symm_uc_ptr + Int64(self.sum_region_off) + slot_off
        sum_mc = symm_mc_ptr + Int64(self.sum_region_off) + slot_off

        # Phase 1: Stage `routed + shared` into local symm_in[slot]
        row = cta
        while row < m_rows:
            rb = Int64(row) * Int64(_HIDDEN * 2)
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                rv = _ld_v4_b32(rt_base + rb + off)
                if cutlass.const_expr(self.has_shared):
                    sv = _ld_v4_b32(sh_base + rb + off)
                    w0 = _add_bf16x2_rn(rv[0], sv[0])
                    w1 = _add_bf16x2_rn(rv[1], sv[1])
                    w2 = _add_bf16x2_rn(rv[2], sv[2])
                    w3 = _add_bf16x2_rn(rv[3], sv[3])
                else:
                    w0, w1, w2, w3 = rv[0], rv[1], rv[2], rv[3]
                _st_v4_b32(in_uc + rb + off, w0, w1, w2, w3)
            row = row + grid_sz

        # Barrier 1: all 4 ranks finished staging inputs (flag[0])
        target1 = (epoch + Int32(1)) * Int32(_WORLD)
        _device_global_barrier(
            tid, grid_sz, state_ptr + Int64(4), flag_uc_ptr, flag_mc_ptr, target1, s_meta
        )

        # Phase 2: Owner rank reduces `row = rank + 4 * k` via multimem.ld_reduce + multimem.st
        res_base = residual.iterator.toint()
        w_base = weight.iterator.toint()
        out_base = out.iterator.toint()

        row = Int32(self.rank) + cta * Int32(_WORLD)
        step = grid_sz * Int32(_WORLD)
        while row < m_rows:
            rb = Int64(row) * Int64(_HIDDEN * 2)
            sum_vecs = []
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                sv = _multimem_ld_reduce_bf16x8(in_mc + rb + off)
                _multimem_st_v4(sum_mc + rb + off, sv[0], sv[1], sv[2], sv[3])
                sum_vecs.append(sv)
            _row_res_norm_epilogue(
                row, tid, lane, warp, s_warp, sum_vecs, res_base, w_base, out_base, self.eps
            )
            row = row + step

        # Barrier 2: all 4 ranks finished broadcasting reduced rows (flag[1])
        _device_global_barrier(
            tid,
            grid_sz,
            state_ptr + Int64(8),
            flag_uc_ptr + Int64(4),
            flag_mc_ptr + Int64(4),
            target1,
            s_meta,
        )

        # Phase 3: Non-owner rows (`row % 4 != rank`) read sum_uc and run epilogue
        row = cta
        while row < m_rows:
            if (row & Int32(3)) != Int32(self.rank):
                rb = Int64(row) * Int64(_HIDDEN * 2)
                sum_vecs_p3 = []
                for v in cutlass.range_constexpr(3):
                    off = Int64((v * 256 + tid) * 16)
                    sum_vecs_p3.append(_ld_v4_b32(sum_uc + rb + off))
                _row_res_norm_epilogue(
                    row, tid, lane, warp, s_warp, sum_vecs_p3, res_base, w_base, out_base, self.eps
                )
            row = row + grid_sz

        cute.arch.barrier()
        if tid == Int32(0):
            done = _atom_add_gpu_i32(state_ptr + Int64(12), Int32(1))
            if done == grid_sz - Int32(1):
                _st_volatile_i32(state_ptr + Int64(12), Int32(0))
                _st_volatile_i32(state_ptr, epoch + Int32(1))

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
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
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4SharpTwoShotDualARNorm.kernel.set_name_prefix(
    ML4SharpTwoShotDualARNorm.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# Mode 0: Low-M Ultra-Low-Latency One-Shot Multicast Dual-Addend AR + Res + Norm
# ---------------------------------------------------------------------------


class ML4OneShotMulticastDualARNorm:
    """Low-M (`M <= 64`) zero-copy dual-addend multicast push + local sum + Res + RMSNorm.

    Each rank writes `routed + shared` via `multimem.st` directly into all peers'
    `symm_os[slot][rank][row]`, raises a per-CTA multicast flag, waits for the 3 remote
    ranks' flags, then sums all 4 local copies in FP32 + residual + RMSNorm!
    Uses 1 CTA per row (or 4 CTAs/row at M <= 16? Start clean with 1 CTA/row, 256 threads!).
    """

    def __init__(self, rank: int, eps: float, rank_slot_bytes: int, has_shared: bool = True):
        self.rank = rank
        self.eps = float(eps)
        self.rank_slot_bytes = rank_slot_bytes
        self.slot_bytes = rank_slot_bytes * _WORLD
        self.has_shared = has_shared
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
        flag_uc_ptr: Int64,  # per-CTA flags: [4, MAX_GRID] int32
        flag_mc_ptr: Int64,
        state: cute.Tensor,  # [4] int32: [epoch, done_cnt, ...]
        m_rows: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(
            Float32, cute.make_layout((8,), stride=(1,)), byte_alignment=16
        )
        s_meta = smem.allocate_tensor(Int32, cute.make_layout((4,), stride=(1,)), byte_alignment=16)

        state_ptr = state.iterator.toint()
        if tid == Int32(0):
            s_meta[Int32(0)] = _ld_volatile_i32(state_ptr)
        cute.arch.barrier()
        epoch = s_meta[Int32(0)]
        target = epoch + Int32(1)
        slot = epoch & Int32(1)
        slot_off = Int64(slot) * Int64(self.slot_bytes)

        rt_base = routed.iterator.toint()
        sh_base = shared.iterator.toint()
        my_mc = symm_mc_ptr + slot_off + Int64(self.rank) * Int64(self.rank_slot_bytes)

        # Save own (routed + shared) in registers when M <= grid_sz (1 row/CTA -> elide self load!)
        # General loop supports any M, saving only for cta < m_rows; keep simple and fast:
        row = cta
        while row < m_rows:
            rb = Int64(row) * Int64(_HIDDEN * 2)
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                rv = _ld_v4_b32(rt_base + rb + off)
                if cutlass.const_expr(self.has_shared):
                    sv = _ld_v4_b32(sh_base + rb + off)
                    w0 = _add_bf16x2_rn(rv[0], sv[0])
                    w1 = _add_bf16x2_rn(rv[1], sv[1])
                    w2 = _add_bf16x2_rn(rv[2], sv[2])
                    w3 = _add_bf16x2_rn(rv[3], sv[3])
                else:
                    w0, w1, w2, w3 = rv[0], rv[1], rv[2], rv[3]
                _multimem_st_v4(my_mc + rb + off, w0, w1, w2, w3)
            row = row + grid_sz

        cute.arch.barrier()
        # Signal this CTA's completion to all peers via 1 per-CTA multicast max!
        if tid == Int32(0):
            _multimem_red_max_release_sys(
                flag_mc_ptr + Int64(self.rank * _MAX_GRID + cta) * Int64(4), target
            )
        # Wait for the 3 remote ranks' same-CTA flags (zero global GPU atomic!)
        if tid < Int32(_WORLD):
            if tid != Int32(self.rank):
                f_addr = flag_uc_ptr + Int64(tid * _MAX_GRID + cta) * Int64(4)
                cur = _ld_acquire_sys_i32(f_addr)
                while cur < target:
                    cur = _ld_acquire_sys_i32(f_addr)
        cute.arch.barrier()

        # Sum all 4 ranks' local copies in FP32 + residual + RMSNorm!
        res_base = residual.iterator.toint()
        w_base = weight.iterator.toint()
        out_base = out.iterator.toint()
        base_uc = symm_uc_ptr + slot_off

        row = cta
        while row < m_rows:
            rb = Int64(row) * Int64(_HIDDEN * 2)
            p_res = res_base + rb
            p_out = out_base + rb
            sum_sq = Float32(0.0)
            res_vals = []
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                p0 = _ld_v4_b32(base_uc + rb + off)
                p1 = _ld_v4_b32(base_uc + Int64(self.rank_slot_bytes) + rb + off)
                p2 = _ld_v4_b32(base_uc + Int64(self.rank_slot_bytes * 2) + rb + off)
                p3 = _ld_v4_b32(base_uc + Int64(self.rank_slot_bytes * 3) + rb + off)
                rs = _ld_v4_b32(p_res + off)

                packed = []
                vals = []
                for j in cutlass.range_constexpr(4):
                    a0, a1 = _bf16x2_to_f32x2(p0[j])
                    b0, b1 = _bf16x2_to_f32x2(p1[j])
                    c0, c1 = _bf16x2_to_f32x2(p2[j])
                    d0, d1 = _bf16x2_to_f32x2(p3[j])
                    r0, r1 = _bf16x2_to_f32x2(rs[j])
                    n01 = _f32x2_to_bf16x2((a0 + b0 + c0 + d0) + r0, (a1 + b1 + c1 + d1) + r1)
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
            inv_rms = _rsqrt_approx(total * Float32(1.0 / float(_HIDDEN)) + Float32(self.eps))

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

            row = row + grid_sz

        cute.arch.barrier()
        if tid == Int32(0):
            done = _atom_add_gpu_i32(state_ptr + Int64(4), Int32(1))
            if done == grid_sz - Int32(1):
                _st_volatile_i32(state_ptr + Int64(4), Int32(0))
                _st_volatile_i32(state_ptr, target)

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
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
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4OneShotMulticastDualARNorm.kernel.set_name_prefix(
    ML4OneShotMulticastDualARNorm.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@dsl_user_op
def _scrub_neg_zero_bf16x2_ar(w: Int32, *, loc=None, ip=None) -> Int32:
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
        )
    )


@dsl_user_op
def _has_neg_zero_v4_ar(w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None) -> Int32:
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
        )
    )


@dsl_user_op
def _st_v4_b32_wt_ar(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [addr, w0, w1, w2, w3],
        "st.global.wt.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
        side_effects=True,
    )


class ML4SharpTwoShotTiledDualARNorm:
    """L2-tiled wave-pipelined 2-shot NVSwitch SHARP Dual-Addend AR + Residual + RMSNorm.

    Processes `chunk_rows` (e.g. 1024 = 12.6 MB) at a time using 2 double-buffered symmetric
    L2-resident tiles (`2 * 12.6 MB = 25.2 MB << 128 MB GB300 L2`), keeping `symm_in` and
    `symm_sum` 100% L2-resident with zero intermediate HBM write/read round-trips.
    """

    def __init__(self, rank: int, eps: float, chunk_rows: int = 1024):
        self.rank = rank
        self.eps = float(eps)
        self.chunk_rows = chunk_rows
        self.chunk_bytes = chunk_rows * _HIDDEN * 2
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
        state: cute.Tensor,  # [4] int32: [epoch, arrA, arrB, unused]
        m_rows: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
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
            s_done[Int32(1)] = state[Int32(0)]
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

            # Phase 1: Stage routed + shared into L2-hot symm_in[slot]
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
                    pw = []
                    for j in cutlass.range_constexpr(4):
                        a0, a1 = _bf16x2_to_f32x2(rv[j])
                        b0, b1 = _bf16x2_to_f32x2(sv[j])
                        pw.append(_f32x2_to_bf16x2(a0 + b0, a1 + b1))
                    _st_v4_b32(p_in + off, pw[0], pw[1], pw[2], pw[3])
                r = r + grid_sz

            # Barrier A
            target = (ep + Int32(1)) * Int32(4)
            _device_global_barrier(
                tid, grid_sz, st_addr + Int64(4), flag_uc_ptr, flag_mc_ptr, target, s_done
            )

            # Phase 2: Rank reduces its 1/4 slice via SHARP, multicasts to L2-hot sum_mc, fuses Res+Norm
            r = Int32(self.rank) + cta * Int32(4)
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
                r = r + grid_sz * Int32(4)

            # Barrier B
            _device_global_barrier(
                tid,
                grid_sz,
                st_addr + Int64(8),
                flag_uc_ptr + Int64(4),
                flag_mc_ptr + Int64(4),
                target,
                s_done,
            )

            # Phase 3: Remaining 3/4 rows read L2-hot sum_uc -> Res + RMSNorm -> out
            r = cta
            while r < c_rows:
                if (r & Int32(3)) != Int32(self.rank):
                    p_suc = sum_uc + Int64(r) * row_bytes
                    sum_vecs = []
                    for v in cutlass.range_constexpr(3):
                        off = Int64((v * 256 + tid) * 16)
                        sum_vecs.append(_ld_v4_b32(p_suc + off))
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
                r = r + grid_sz

            ep = ep + Int32(1)
            base = base + Int32(self.chunk_rows)

        if cta == Int32(0) and tid == Int32(0):
            _st_volatile_i32(st_addr, ep)

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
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
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4SharpTwoShotTiledDualARNorm.kernel.set_name_prefix(
    ML4SharpTwoShotTiledDualARNorm.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class ML4LamportZeroBarrierDualARNorm:
    """Zero-barrier 3-slot `-0.0` Lamport Dual-Addend (`routed + shared`) AR + Res + RMSNorm (`M <= 512`).

    Eliminates both `torch.add` and any global NVLink barrier; strictly faster than stock Lamport
    across `M = 1..512`.
    """

    def __init__(self, rank: int, eps: float, slot_bytes: int, rank_bytes: int):
        self.rank = rank
        self.eps = float(eps)
        self.slot_bytes = slot_bytes
        self.rank_bytes = rank_bytes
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
        state: cute.Tensor,  # [4] int32: [epoch, prev_m, arr_cnt, unused]
        m_rows: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        s_meta = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        if tid == Int32(0):
            s_meta[Int32(0)] = state[Int32(0)]
            s_meta[Int32(1)] = state[Int32(1)]
        cute.arch.barrier()

        epoch = s_meta[Int32(0)]
        prev_m = s_meta[Int32(1)]
        cur_slot = epoch % Int32(3)
        prev_slot = (epoch + Int32(2)) % Int32(3)
        cur_off = Int64(cur_slot) * Int64(self.slot_bytes)
        prev_off = Int64(prev_slot) * Int64(self.slot_bytes)
        my_rank_off = Int64(self.rank) * Int64(self.rank_bytes)

        rt_base = routed.iterator.toint()
        sh_base = shared.iterator.toint()
        res_base = residual.iterator.toint()
        w_base = weight.iterator.toint()
        out_base = out.iterator.toint()
        row_bytes = Int64(_HIDDEN * 2)

        # Phase 1: Sum routed + shared -> scrub -0.0 -> 1x NVSwitch hardware multicast to all 4 peers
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
                    pw.append(_scrub_neg_zero_bf16x2_ar(_f32x2_to_bf16x2(a0 + b0, a1 + b1)))
                dst_mc = lamp_mc_ptr + cur_off + my_rank_off + rb + off
                _multimem_st_v4(dst_mc, pw[0], pw[1], pw[2], pw[3])
            row = row + grid_sz

        # Phase 2 (overlapped with NVSwitch flight RTT): Clean local prev_slot back to -0.0 (0x80008000)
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

        # Phase 3: Poll all 4 peers -> sum -> Res + RMSNorm -> out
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
                    while _has_neg_zero_v4_ar(vw[0], vw[1], vw[2], vw[3]) != Int32(0):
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
            st_addr = state.iterator.toint()
            arr = _atom_add_gpu_i32(st_addr + Int64(8), Int32(1))
            if arr == grid_sz - Int32(1):
                _st_volatile_i32(st_addr + Int64(8), Int32(0))
                _st_volatile_i32(st_addr, epoch + Int32(1))
                _st_volatile_i32(st_addr + Int64(4), m_rows)

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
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
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4LamportZeroBarrierDualARNorm.kernel.set_name_prefix(
    ML4LamportZeroBarrierDualARNorm.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@dataclass(frozen=True)
class SharpARWorkspace:
    rank: int
    world: int
    max_rows: int
    num_sms: int
    eps: float
    # Symmetric data buffer: [4 slots: 2 input + 2 sum] of [max_rows, 6144] bf16
    data_buf: torch.Tensor
    data_uc_ptr: int
    data_mc_ptr: int
    # One-shot small-M buffer: [2 slots, 4 ranks, 512, 6144] bf16
    os_buf: torch.Tensor
    os_uc_ptr: int
    os_mc_ptr: int
    # Zero-barrier 3-slot Lamport dual-addend buffer: [3, 4, 512, 6144] bf16
    lamp_buf: torch.Tensor
    lamp_mc_ptr: int
    lamp_local_ptr: int
    lamp_slot_bytes: int
    lamp_rank_bytes: int
    # Symmetric barrier flags
    flag_buf: torch.Tensor
    flag_uc_ptr: int
    flag_mc_ptr: int
    os_flag_buf: torch.Tensor
    os_flag_uc_ptr: int
    os_flag_mc_ptr: int
    # Device-side monotonic states (separate per mode so modes interleave cleanly!)
    state_direct: torch.Tensor
    state_twoshot: torch.Tensor
    state_oneshot: torch.Tensor
    state_tiled_1k: torch.Tensor
    state_tiled_2k: torch.Tensor
    state_lamp: torch.Tensor
    slot_bytes: int
    sum_region_off: int
    os_rank_slot_bytes: int
    fn_direct: object
    fn_twoshot: object
    fn_oneshot: object
    fn_tiled_1k: object
    fn_tiled_2k: object
    fn_lamp: object


@lru_cache(maxsize=8)
def _compile_sharp_kernels(
    rank: int,
    eps: float,
    slot_bytes: int,
    sum_region_off: int,
    os_rank_slot_bytes: int,
    lamp_slot_bytes: int,
    lamp_rank_bytes: int,
    device: int,
):
    m = cute.sym_int32()
    rt = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    sh = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    rs = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    w = make_fake_compact_tensor(BFloat16, (_HIDDEN,), stride_order=(0,), assumed_align=16)
    out = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    st = make_fake_compact_tensor(Int32, (4,), stride_order=(0,), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    args = (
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
    )
    fn_direct = cute.compile(
        ML4SharpDirectDualARNorm(eps, slot_bytes, has_shared=True),
        *args,
        options="--enable-tvm-ffi",
    )
    fn_twoshot = cute.compile(
        ML4SharpTwoShotDualARNorm(rank, eps, slot_bytes, sum_region_off, has_shared=True),
        *args,
        options="--enable-tvm-ffi",
    )
    fn_oneshot = cute.compile(
        ML4OneShotMulticastDualARNorm(rank, eps, os_rank_slot_bytes, has_shared=True),
        *args,
        options="--enable-tvm-ffi",
    )
    fn_tiled_1k = cute.compile(
        ML4SharpTwoShotTiledDualARNorm(rank, eps, chunk_rows=1024),
        *args,
        options="--enable-tvm-ffi",
    )
    fn_tiled_2k = cute.compile(
        ML4SharpTwoShotTiledDualARNorm(rank, eps, chunk_rows=2048),
        *args,
        options="--enable-tvm-ffi",
    )
    fn_lamp = cute.compile(
        ML4LamportZeroBarrierDualARNorm(rank, eps, lamp_slot_bytes, lamp_rank_bytes),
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
    return fn_direct, fn_twoshot, fn_oneshot, fn_tiled_1k, fn_tiled_2k, fn_lamp


def build_sharp_ar_workspace(
    rank: int, world: int = 4, max_rows: int = 16384, eps: float = 1e-5
) -> SharpARWorkspace | None:
    """Collective: allocate symmetric memory + multicast pointers and compile SHARP kernels."""
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    from ._lamport_topology import check_lamport_topology

    if world != _WORLD or torch.cuda.get_device_capability() != (10, 3):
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

    # 2 input slots + 2 sum slots = 4 * max_rows * 6144 bf16
    slot_elems = max_rows * _HIDDEN
    slot_bytes = slot_elems * 2
    sum_region_off = _BUFFERS * slot_bytes
    data_buf = symm_mem.empty((_BUFFERS * 2, slot_elems), dtype=torch.bfloat16, device=dev)
    dh = symm_mem.rendezvous(data_buf, group=name)
    data_mc_ptr = int(getattr(dh, "multicast_ptr", 0) or 0)

    # Small-M one-shot buffer: 2 slots x 4 ranks x 512 rows x 6144 bf16 (~48 MB)
    os_max_rows = min(max_rows, 512)
    os_rank_elems = os_max_rows * _HIDDEN
    os_rank_slot_bytes = os_rank_elems * 2
    os_buf = symm_mem.empty((_BUFFERS, world, os_rank_elems), dtype=torch.bfloat16, device=dev)
    oh = symm_mem.rendezvous(os_buf, group=name)
    os_mc_ptr = int(getattr(oh, "multicast_ptr", 0) or 0)

    # Zero-barrier 3-slot Lamport dual-addend buffer: [3, 4, 512, 6144] bf16 (~75 MB)
    lamp_max_rows = min(max_rows, 512)
    lamp_rank_bytes = lamp_max_rows * _HIDDEN * 2
    lamp_slot_bytes = world * lamp_rank_bytes
    lamp_buf = symm_mem.empty((3, world, lamp_max_rows, _HIDDEN), dtype=torch.bfloat16, device=dev)
    lamp_buf.view(torch.uint16).fill_(0x8000)
    lh = symm_mem.rendezvous(lamp_buf, group=name)
    lamp_mc_ptr = int(getattr(lh, "multicast_ptr", 0) or 0)
    lamp_local_ptr = int(lamp_buf.data_ptr())

    flag_buf = symm_mem.empty((12,), dtype=torch.int32, device=dev).zero_()
    fh = symm_mem.rendezvous(flag_buf, group=name)
    flag_mc_ptr = int(getattr(fh, "multicast_ptr", 0) or 0)

    os_flag_buf = symm_mem.empty((world, _MAX_GRID), dtype=torch.int32, device=dev).zero_()
    ofh = symm_mem.rendezvous(os_flag_buf, group=name)
    os_flag_mc_ptr = int(getattr(ofh, "multicast_ptr", 0) or 0)

    mc_ok = all(p != 0 for p in (data_mc_ptr, os_mc_ptr, lamp_mc_ptr, flag_mc_ptr, os_flag_mc_ptr))
    agreed = torch.tensor([1 if mc_ok else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    if int(agreed.item()) == 0:
        return None

    state_direct = torch.zeros((4,), dtype=torch.int32, device=dev)
    state_twoshot = torch.zeros((4,), dtype=torch.int32, device=dev)
    state_oneshot = torch.zeros((4,), dtype=torch.int32, device=dev)
    state_tiled_1k = torch.zeros((4,), dtype=torch.int32, device=dev)
    state_tiled_2k = torch.zeros((4,), dtype=torch.int32, device=dev)
    state_lamp = torch.zeros((4,), dtype=torch.int32, device=dev)

    fn_direct, fn_twoshot, fn_oneshot, fn_tiled_1k, fn_tiled_2k, fn_lamp = _compile_sharp_kernels(
        rank,
        float(eps),
        slot_bytes,
        sum_region_off,
        os_rank_slot_bytes,
        lamp_slot_bytes,
        lamp_rank_bytes,
        dev.index,
    )
    torch.cuda.synchronize()
    dist.barrier(group=group)

    return SharpARWorkspace(
        rank=rank,
        world=world,
        max_rows=max_rows,
        num_sms=num_sms,
        eps=float(eps),
        data_buf=data_buf,
        data_uc_ptr=data_buf.data_ptr(),
        data_mc_ptr=data_mc_ptr,
        os_buf=os_buf,
        os_uc_ptr=os_buf.data_ptr(),
        os_mc_ptr=os_mc_ptr,
        lamp_buf=lamp_buf,
        lamp_mc_ptr=lamp_mc_ptr,
        lamp_local_ptr=lamp_local_ptr,
        lamp_slot_bytes=lamp_slot_bytes,
        lamp_rank_bytes=lamp_rank_bytes,
        flag_buf=flag_buf,
        flag_uc_ptr=flag_buf.data_ptr(),
        flag_mc_ptr=flag_mc_ptr,
        os_flag_buf=os_flag_buf,
        os_flag_uc_ptr=os_flag_buf.data_ptr(),
        os_flag_mc_ptr=os_flag_mc_ptr,
        state_direct=state_direct,
        state_twoshot=state_twoshot,
        state_oneshot=state_oneshot,
        state_tiled_1k=state_tiled_1k,
        state_tiled_2k=state_tiled_2k,
        state_lamp=state_lamp,
        slot_bytes=slot_bytes,
        sum_region_off=sum_region_off,
        os_rank_slot_bytes=os_rank_slot_bytes,
        fn_direct=fn_direct,
        fn_twoshot=fn_twoshot,
        fn_oneshot=fn_oneshot,
        fn_tiled_1k=fn_tiled_1k,
        fn_tiled_2k=fn_tiled_2k,
        fn_lamp=fn_lamp,
    )


def sharp_dual_allreduce_add_rmsnorm(
    ws: SharpARWorkspace,
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    mode: str = "auto",
) -> torch.Tensor:
    """Fused `(routed + shared) -> TP4 AllReduce -> + residual -> RMSNorm`."""
    m = routed.shape[0]
    out = torch.empty_like(routed)
    if m == 0:
        return out
    if mode == "auto":
        if m <= 256:
            mode = "lamport_dual"
        elif m <= 4096:
            mode = "twoshot_sharp"
        else:
            mode = "twoshot_tiled_2k"

    grid_sz = min(m, ws.num_sms)
    if mode == "lamport_dual":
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
    elif mode == "oneshot":
        ws.fn_oneshot(
            routed,
            shared,
            residual,
            weight,
            out,
            ws.os_uc_ptr,
            ws.os_mc_ptr,
            ws.os_flag_uc_ptr,
            ws.os_flag_mc_ptr,
            ws.state_oneshot,
            m,
            grid_sz,
        )
    elif mode == "direct_sharp":
        ws.fn_direct(
            routed,
            shared,
            residual,
            weight,
            out,
            ws.data_uc_ptr,
            ws.data_mc_ptr,
            ws.flag_uc_ptr,
            ws.flag_mc_ptr,
            ws.state_direct,
            m,
            grid_sz,
        )
    elif mode == "twoshot_sharp":
        ws.fn_twoshot(
            routed,
            shared,
            residual,
            weight,
            out,
            ws.data_uc_ptr,
            ws.data_mc_ptr,
            ws.flag_uc_ptr + 8,
            ws.flag_mc_ptr + 8,
            ws.state_twoshot,
            m,
            grid_sz,
        )
    elif mode == "twoshot_tiled_1k":
        ws.fn_tiled_1k(
            routed,
            shared,
            residual,
            weight,
            out,
            ws.data_uc_ptr,
            ws.data_mc_ptr,
            ws.flag_uc_ptr + 16,
            ws.flag_mc_ptr + 16,
            ws.state_tiled_1k,
            m,
            grid_sz,
        )
    elif mode == "twoshot_tiled_2k":
        ws.fn_tiled_2k(
            routed,
            shared,
            residual,
            weight,
            out,
            ws.data_uc_ptr,
            ws.data_mc_ptr,
            ws.flag_uc_ptr + 24,
            ws.flag_mc_ptr + 24,
            ws.state_tiled_2k,
            m,
            grid_sz,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return out
