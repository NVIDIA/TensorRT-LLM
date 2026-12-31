# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 DEP4 Ragged Multicast NVFP4 Dispatch & Zero-Copy SHARP Combine+Shared+Residual+RMSNorm.

Eliminates ALL four Stock DEP4 bottlenecks in one unified symmetric-memory transport:
1. Route + NVFP4 Quant runs locally on each rank's own `M_r` live rows (4x less work, 0 padding).
2. `Dep4SharpWorkspace.dispatch` multicasts ONLY each rank's live NVFP4 rows (`3,488 B/row`,
   3.54x smaller than BF16) into compact SoA symmetric buffers `[0 .. sum(M_r))` via
   `multimem.st` + 1-us `multimem.red.release.sys` barrier. Zero padding rows, zero NCCL.
3. Local 32-expert MoE writes directly into `workspace.combine_buffer(total_rows)` (zero copy;
   CuteDSL FC1 scheduler warp zeroes it for free).
4. `Dep4SharpWorkspace.combine_add_shared_residual_rmsnorm` hits a 1-us barrier, then each
   rank issues `multimem.ld_reduce` ONLY on its own live slice `[row_offset : row_offset + M_r)`
   directly into registers, fusing `+ shared + residual + RMSNorm` in ONE launch!

Supports `M_r == 0` (idle ranks participate cleanly in barriers with 0 row work) and arbitrary
skew (`[0,0,0,4]`, `[0,1,4,16]`, `[0,1,4,64]`, `[4,4,455,4]`, `[16384,4,4,4]`), and is 100%
CUDA Graph safe via double-buffered slots and monotonic device-side epoch barriers.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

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
Uint8 = cutlass.Uint8
Float32 = cutlass.Float32
BFloat16 = cutlass.BFloat16

_HIDDEN = 6144
_TOP_K = 4
_SF_VEC = 16
_WORLD = 4
_BUFFERS = 2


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
def _fence_acq_rel_sys(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.sys;", "", loc, ip)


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


# ---------------------------------------------------------------------------
# 1. Ragged Multicast NVFP4 Dispatch (SoA zero-copy)
# ---------------------------------------------------------------------------


class ML4Dep4Nvfp4RaggedDispatch:
    """Multicast local `[M_r]` NVFP4 `(xq, xs, ids, weights)` into `[row_offset : row_offset + M_r)`
    of every rank's compact symmetric SoA buffers, followed by a 1-us NVLink barrier.

    Per row:
    - xq: 3072 B = 192 x 16B vectors (threads 0..191)
    - xs:  384 B =  24 x 16B vectors (threads 192..215)
    - ids:  16 B =   1 x 16B vector  (thread 216)
    - w:    16 B =   1 x 16B vector  (thread 217)
    All 218 x 16B transfers of a row happen in ONE SINGLE 256-thread step!
    """

    def __init__(self):
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        xq_in: cute.Tensor,  # [M_r, 3072] uint8
        xs_in: cute.Tensor,  # [M_r, 384] uint8
        ids_in: cute.Tensor,  # [M_r, 4] int32
        w_in: cute.Tensor,  # [M_r, 4] fp32
        mc_xq_ptr: Int64,  # multicast dest base for current slot's xq
        mc_xs_ptr: Int64,  # multicast dest base for current slot's xs
        mc_ids_ptr: Int64,  # multicast dest base for current slot's ids
        mc_w_ptr: Int64,  # multicast dest base for current slot's weights
        flag_uc_ptr: Int64,  # symmetric dispatch barrier flag uc ptr
        flag_mc_ptr: Int64,  # symmetric dispatch barrier flag mc ptr
        state: cute.Tensor,  # [4] int32: [disp_epoch, disp_arr, comb_epoch, comb_arr]
        row_offset: Int32,
        num_local: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()

        smem = SmemAllocator()
        s_meta = smem.allocate_tensor(Int32, cute.make_layout((4,), stride=(1,)), byte_alignment=16)

        state_ptr = state.iterator.toint()
        if tid == Int32(0):
            s_meta[Int32(0)] = _ld_volatile_i32(state_ptr)
        cute.arch.barrier()
        epoch = s_meta[Int32(0)]

        # Multicast local rows (skipped automatically when num_local == 0!)
        xq_base = xq_in.iterator.toint()
        xs_base = xs_in.iterator.toint()
        ids_base = ids_in.iterator.toint()
        w_base = w_in.iterator.toint()

        i = cta
        while i < num_local:
            g = row_offset + i
            if tid < Int32(192):
                off = Int64(tid) * Int64(16)
                v = _ld_v4_b32(xq_base + Int64(i) * Int64(3072) + off)
                _multimem_st_v4(mc_xq_ptr + Int64(g) * Int64(3072) + off, v[0], v[1], v[2], v[3])
            elif tid < Int32(216):
                off = Int64(tid - Int32(192)) * Int64(16)
                v = _ld_v4_b32(xs_base + Int64(i) * Int64(384) + off)
                _multimem_st_v4(mc_xs_ptr + Int64(g) * Int64(384) + off, v[0], v[1], v[2], v[3])
            elif tid == Int32(216):
                v = _ld_v4_b32(ids_base + Int64(i) * Int64(16))
                _multimem_st_v4(mc_ids_ptr + Int64(g) * Int64(16), v[0], v[1], v[2], v[3])
            elif tid == Int32(217):
                v = _ld_v4_b32(w_base + Int64(i) * Int64(16))
                _multimem_st_v4(mc_w_ptr + Int64(g) * Int64(16), v[0], v[1], v[2], v[3])
            i = i + grid_sz

        # Global NVLink barrier across all 4 ranks (all CTAs participate!)
        cute.arch.barrier()
        target = (epoch + Int32(1)) * Int32(_WORLD)
        if tid == Int32(0):
            arr = _atom_add_gpu_i32(state_ptr + Int64(4), Int32(1))
            if arr == grid_sz - Int32(1):
                _st_volatile_i32(state_ptr + Int64(4), Int32(0))
                _st_volatile_i32(state_ptr, epoch + Int32(1))
                _fence_acq_rel_sys()
                _multimem_red_add_release_sys(flag_mc_ptr, Int32(1))
            cur = _ld_acquire_sys_i32(flag_uc_ptr)
            while cur < target:
                cur = _ld_acquire_sys_i32(flag_uc_ptr)
        cute.arch.barrier()

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        xq_in: cute.Tensor,
        xs_in: cute.Tensor,
        ids_in: cute.Tensor,
        w_in: cute.Tensor,
        mc_xq_ptr: Int64,
        mc_xs_ptr: Int64,
        mc_ids_ptr: Int64,
        mc_w_ptr: Int64,
        flag_uc_ptr: Int64,
        flag_mc_ptr: Int64,
        state: cute.Tensor,
        row_offset: Int32,
        num_local: Int32,
        grid_sz: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            xq_in,
            xs_in,
            ids_in,
            w_in,
            mc_xq_ptr,
            mc_xs_ptr,
            mc_ids_ptr,
            mc_w_ptr,
            flag_uc_ptr,
            flag_mc_ptr,
            state,
            row_offset,
            num_local,
            grid_sz,
        ).launch(
            grid=(grid_sz, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4Dep4Nvfp4RaggedDispatch.kernel.set_name_prefix(
    ML4Dep4Nvfp4RaggedDispatch.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# 2. Ragged SHARP Combine + Shared + Residual + RMSNorm (Single Launch!)
# ---------------------------------------------------------------------------


class ML4Dep4SharpRaggedCombineNorm:
    """Global NVLink barrier (ensures all 4 ranks finished writing local MoE partials into
    `symm_combine`), then each rank reduces ONLY its own live slice `[row_offset : row_offset + M_r)`
    via NVSwitch SHARP `multimem.ld_reduce`, fusing `+ shared + residual + RMSNorm -> out`!
    """

    def __init__(self, eps: float = 1e-5):
        self.eps = float(eps)
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        shared: cute.Tensor,  # [M_r, 6144] bf16
        residual: cute.Tensor,  # [M_r, 6144] bf16 (updated in-place)
        weight: cute.Tensor,  # [6144] bf16
        out: cute.Tensor,  # [M_r, 6144] bf16
        mc_comb_ptr: Int64,  # multicast ptr of symm_combine[slot]
        flag_uc_ptr: Int64,  # symmetric combine barrier flag uc ptr
        flag_mc_ptr: Int64,  # symmetric combine barrier flag mc ptr
        state: cute.Tensor,  # [4] int32: [disp_epoch, disp_arr, comb_epoch, comb_arr]
        row_offset: Int32,
        num_local: Int32,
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
            s_meta[Int32(0)] = _ld_volatile_i32(state_ptr + Int64(8))
        cute.arch.barrier()
        epoch = s_meta[Int32(0)]

        # Global NVLink barrier: wait for all 4 ranks' local 32-expert MoE writes to land!
        target = (epoch + Int32(1)) * Int32(_WORLD)
        if tid == Int32(0):
            arr = _atom_add_gpu_i32(state_ptr + Int64(12), Int32(1))
            if arr == grid_sz - Int32(1):
                _st_volatile_i32(state_ptr + Int64(12), Int32(0))
                _st_volatile_i32(state_ptr + Int64(8), epoch + Int32(1))
                _fence_acq_rel_sys()
                _multimem_red_add_release_sys(flag_mc_ptr, Int32(1))
            cur = _ld_acquire_sys_i32(flag_uc_ptr)
            while cur < target:
                cur = _ld_acquire_sys_i32(flag_uc_ptr)
        cute.arch.barrier()

        # Reduce ONLY this rank's own live rows [row_offset .. row_offset + num_local)
        sh_base = shared.iterator.toint()
        res_base = residual.iterator.toint()
        w_base = weight.iterator.toint()
        out_base = out.iterator.toint()

        i = cta
        while i < num_local:
            g = row_offset + i
            gb = Int64(g) * Int64(_HIDDEN * 2)
            lb = Int64(i) * Int64(_HIDDEN * 2)
            p_sh = sh_base + lb
            p_res = res_base + lb
            p_out = out_base + lb

            sum_sq = Float32(0.0)
            res_vals = []
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                rt = _multimem_ld_reduce_bf16x8(mc_comb_ptr + gb + off)
                sh = _ld_v4_b32(p_sh + off)
                rs = _ld_v4_b32(p_res + off)

                packed = []
                vals = []
                for j in cutlass.range_constexpr(4):
                    r0, r1 = _bf16x2_to_f32x2(rt[j])
                    s0, s1 = _bf16x2_to_f32x2(sh[j])
                    x0, x1 = _bf16x2_to_f32x2(rs[j])
                    m01 = _f32x2_to_bf16x2(r0 + s0, r1 + s1)
                    m0, m1 = _bf16x2_to_f32x2(m01)
                    n01 = _f32x2_to_bf16x2(x0 + m0, x1 + m1)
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

            i = i + grid_sz

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        shared: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        mc_comb_ptr: Int64,
        flag_uc_ptr: Int64,
        flag_mc_ptr: Int64,
        state: cute.Tensor,
        row_offset: Int32,
        num_local: Int32,
        grid_sz: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            shared,
            residual,
            weight,
            out,
            mc_comb_ptr,
            flag_uc_ptr,
            flag_mc_ptr,
            state,
            row_offset,
            num_local,
            grid_sz,
        ).launch(
            grid=(grid_sz, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4Dep4SharpRaggedCombineNorm.kernel.set_name_prefix(
    ML4Dep4SharpRaggedCombineNorm.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@lru_cache(maxsize=8)
def _compile_dep4_sharp(eps: float, device: int):
    m = cute.sym_int32()
    xq = make_fake_compact_tensor(Uint8, (m, _HIDDEN // 2), stride_order=(1, 0), assumed_align=16)
    xs = make_fake_compact_tensor(
        Uint8, (m, _HIDDEN // _SF_VEC), stride_order=(1, 0), assumed_align=16
    )
    ids = make_fake_compact_tensor(Int32, (m, _TOP_K), stride_order=(1, 0), assumed_align=16)
    w = make_fake_compact_tensor(Float32, (m, _TOP_K), stride_order=(1, 0), assumed_align=16)
    st = make_fake_compact_tensor(Int32, (4,), stride_order=(0,), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    fn_disp = cute.compile(
        ML4Dep4Nvfp4RaggedDispatch(),
        xq,
        xs,
        ids,
        w,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        st,
        Int32(0),
        Int32(0),
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )

    sh = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    rs = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    nw = make_fake_compact_tensor(BFloat16, (_HIDDEN,), stride_order=(0,), assumed_align=16)
    out = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    fn_comb = cute.compile(
        ML4Dep4SharpRaggedCombineNorm(eps),
        sh,
        rs,
        nw,
        out,
        Int64(0),
        Int64(0),
        Int64(0),
        st,
        Int32(0),
        Int32(0),
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )
    return fn_disp, fn_comb


class ML4Dep4BalancedSharedDispatchFP8:
    """Multicast each rank's local FP8 activations + packed UE8M0 scales (`12 x int32/row`)
    across NVSwitch, barrier once, and unpack this rank's balanced slice's column-major scales."""

    def __init__(self):
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        oq_local: cute.Tensor,  # [M_local, 6144] uint8
        os_local_flat: cute.Tensor,  # [12 * m_local_stride] int32 (col-major: sc_col * stride + r)
        slice_os_flat: cute.Tensor,  # [12 * slice_stride] int32 (output col-major for balanced slice)
        fp8_mc_ptr: Int64,
        sf_uc_ptr: Int64,
        sf_mc_ptr: Int64,
        flag_uc_ptr: Int64,
        flag_mc_ptr: Int64,
        state: cute.Tensor,  # [4] int32: [ep_d, arr_d, ep_g, arr_g]
        row_offset: Int32,
        m_local: Int32,
        m_local_stride: Int32,
        slice_start: Int32,
        slice_m: Int32,
        slice_stride: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()

        smem = SmemAllocator()
        s_done = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        st_addr = state.iterator.toint()
        if tid == Int32(0):
            s_done[Int32(1)] = _ld_volatile_i32(st_addr)
        cute.arch.barrier()
        ep = s_done[Int32(1)]

        oq_base = oq_local.iterator.toint()
        os_base = os_local_flat.iterator.toint()
        sl_os_base = slice_os_flat.iterator.toint()
        # 6144 bytes/row = 384 x 16B vectors; 256 threads handle 0..255 + 256..383
        r = cta
        while r < m_local:
            g_row = row_offset + r
            src_fp8 = oq_base + Int64(r) * Int64(_HIDDEN)
            dst_fp8 = fp8_mc_ptr + Int64(g_row) * Int64(_HIDDEN)
            w0 = _ld_v4_b32(src_fp8 + Int64(tid * 16))
            _multimem_st_v4(dst_fp8 + Int64(tid * 16), w0[0], w0[1], w0[2], w0[3])
            if tid < Int32(128):
                w1 = _ld_v4_b32(src_fp8 + Int64((256 + tid) * 16))
                _multimem_st_v4(dst_fp8 + Int64((256 + tid) * 16), w1[0], w1[1], w1[2], w1[3])
            if tid < Int32(12):
                # Read col-major os_local[tid * m_local_stride + r] -> multicast to row-major sf_mc[g_row, tid]
                sc_val = _ld_i32_global_a2a(
                    os_base + (Int64(tid) * Int64(m_local_stride) + Int64(r)) * Int64(4)
                )
                _multimem_st_i32(
                    sf_mc_ptr + (Int64(g_row) * Int64(12) + Int64(tid)) * Int64(4), sc_val
                )
            r = r + grid_sz

        # Race-free NVLink barrier: last-arriving CTA updates epoch BEFORE releasing remote ranks
        cute.arch.barrier()
        target = (ep + Int32(1)) * Int32(4)
        if tid == Int32(0):
            arr = _atom_add_gpu_i32(st_addr + Int64(4), Int32(1))
            if arr == grid_sz - Int32(1):
                _st_volatile_i32(st_addr + Int64(4), Int32(0))
                _st_volatile_i32(st_addr, ep + Int32(1))
                _fence_acq_rel_sys()
                _multimem_red_add_release_sys(flag_mc_ptr, Int32(1))
            cur = _ld_acquire_sys_i32(flag_uc_ptr)
            while cur < target:
                cur = _ld_acquire_sys_i32(flag_uc_ptr)
        cute.arch.barrier()

        # Unpack this rank's balanced slice [slice_start : slice_start + slice_m) scales into col-major
        r = cta
        while r < slice_stride:
            if tid < Int32(12):
                val = Int32(0)
                if r < slice_m:
                    g_row = slice_start + r
                    p_sf = sf_uc_ptr + (Int64(g_row) * Int64(12) + Int64(tid)) * Int64(4)
                    val = _ld_i32_global_a2a(p_sf)
                _st_i32_global_a2a(
                    sl_os_base + (Int64(tid) * Int64(slice_stride) + Int64(r)) * Int64(4), val
                )
            r = r + grid_sz

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        oq_local: cute.Tensor,
        os_local_flat: cute.Tensor,
        slice_os_flat: cute.Tensor,
        fp8_mc_ptr: Int64,
        sf_uc_ptr: Int64,
        sf_mc_ptr: Int64,
        flag_uc_ptr: Int64,
        flag_mc_ptr: Int64,
        state: cute.Tensor,
        row_offset: Int32,
        m_local: Int32,
        m_local_stride: Int32,
        slice_start: Int32,
        slice_m: Int32,
        slice_stride: Int32,
        grid_sz: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            oq_local,
            os_local_flat,
            slice_os_flat,
            fp8_mc_ptr,
            sf_uc_ptr,
            sf_mc_ptr,
            flag_uc_ptr,
            flag_mc_ptr,
            state,
            row_offset,
            m_local,
            m_local_stride,
            slice_start,
            slice_m,
            slice_stride,
            grid_sz,
        ).launch(
            grid=(grid_sz, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4Dep4BalancedSharedDispatchFP8.kernel.set_name_prefix(
    ML4Dep4BalancedSharedDispatchFP8.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class ML4Dep4BalancedSharedPushBF16:
    """Multicast this rank's computed balanced BF16 shared-expert rows into symmetric `sh_bf16_buf`.

    No barrier needed here when followed by `combine_add_shared_residual_rmsnorm`, whose NVLink
    barrier guarantees all 4 ranks' shared-output stores are globally visible before reading!
    """

    def __init__(self):
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        sh_slice: cute.Tensor,  # [slice_m, 6144] bf16
        sh_mc_ptr: Int64,
        slice_start: Int32,
        slice_m: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()

        src_base = sh_slice.iterator.toint()
        row_bytes = Int64(_HIDDEN * 2)
        r = cta
        while r < slice_m:
            g_row = slice_start + r
            p_src = src_base + Int64(r) * row_bytes
            p_dst = sh_mc_ptr + Int64(g_row) * row_bytes
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                w = _ld_v4_b32(p_src + off)
                _multimem_st_v4(p_dst + off, w[0], w[1], w[2], w[3])
            r = r + grid_sz

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        sh_slice: cute.Tensor,
        sh_mc_ptr: Int64,
        slice_start: Int32,
        slice_m: Int32,
        grid_sz: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(sh_slice, sh_mc_ptr, slice_start, slice_m, grid_sz).launch(
            grid=(grid_sz, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4Dep4BalancedSharedPushBF16.kernel.set_name_prefix(
    ML4Dep4BalancedSharedPushBF16.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@dsl_user_op
def _ld_i32_global_a2a(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(), [addr], "ld.global.s32 $0, [$1];", "=r,l,~{memory}", loc, ip, side_effects=True
        )
    )


@dsl_user_op
def _st_i32_global_a2a(addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm(None, [addr, val], "st.global.s32 [$0], $1;", "l,r", loc, ip, side_effects=True)


@dsl_user_op
def _multimem_st_i32(addr: Int64, val: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [addr, val],
        "multimem.st.relaxed.sys.global.b32 [$0], $1;",
        "l,r",
        loc,
        ip,
        side_effects=True,
    )


@lru_cache(maxsize=8)
def _compile_dep4_bal_shared(device: int):
    m_loc = cute.sym_int32()
    s1 = cute.sym_int64()
    s2 = cute.sym_int64()
    m_sl = cute.sym_int32()
    oq = make_fake_compact_tensor(Uint8, (m_loc, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    os1 = make_fake_compact_tensor(Int32, (s1,), stride_order=(0,), assumed_align=4)
    os2 = make_fake_compact_tensor(Int32, (s2,), stride_order=(0,), assumed_align=4)
    st = make_fake_compact_tensor(Int32, (4,), stride_order=(0,), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    fn_disp = cute.compile(
        ML4Dep4BalancedSharedDispatchFP8(),
        oq,
        os1,
        os2,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        st,
        Int32(0),
        Int32(0),
        Int32(4),
        Int32(0),
        Int32(0),
        Int32(4),
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )
    sh = make_fake_compact_tensor(BFloat16, (m_sl, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    fn_push = cute.compile(
        ML4Dep4BalancedSharedPushBF16(),
        sh,
        Int64(0),
        Int32(0),
        Int32(0),
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )
    return fn_disp, fn_push


@dataclass
class Dep4SharpWorkspace:
    rank: int
    world: int
    max_total_rows: int
    num_sms: int
    eps: float
    # Double-buffered SoA symmetric dispatch buffers (slot 0 & slot 1)
    xq_buf: torch.Tensor  # [2, max_total_rows, 3072] uint8
    xs_buf: torch.Tensor  # [2, max_total_rows, 384] uint8
    ids_buf: torch.Tensor  # [2, max_total_rows, 4] int32
    w_buf: torch.Tensor  # [2, max_total_rows, 4] fp32
    xq_mc: int
    xs_mc: int
    ids_mc: int
    w_mc: int
    # Double-buffered symmetric combine buffers
    comb_buf: torch.Tensor  # [2, max_total_rows, 6144] bf16
    comb_mc: int
    # Route D4 Balanced Shared-Expert symmetric buffers (max_bal_rows <= 24576)
    sh_fp8_buf: torch.Tensor
    sh_fp8_mc: int
    sh_sf_buf: torch.Tensor
    sh_sf_mc: int
    sh_bf16_buf: torch.Tensor
    sh_bf16_mc: int
    # Symmetric flags [disp_flag, comb_flag, bal_sh_flag, unused]
    flag_buf: torch.Tensor
    flag_uc: int
    flag_mc: int
    # Local device-side monotonic barrier state
    state: torch.Tensor
    bal_state: torch.Tensor
    fn_disp: object
    fn_comb: object
    fn_bal_disp: object
    fn_bal_push: object
    # Host-side slot parity (tracks static buffer binding cleanly for CUDA Graph capture too!)
    slot_parity: int = 0

    def next_slot(self) -> int:
        s = self.slot_parity & 1
        self.slot_parity ^= 1
        return s

    def dispatch(
        self,
        xq: torch.Tensor,
        xs: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        row_offset: int,
        num_local: int,
        total_rows: int,
        slot: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert total_rows <= self.max_total_rows
        s = slot & 1
        xq_slot_bytes = self.max_total_rows * (_HIDDEN // 2)
        xs_slot_bytes = self.max_total_rows * (_HIDDEN // _SF_VEC)
        ids_slot_bytes = self.max_total_rows * _TOP_K * 4
        w_slot_bytes = self.max_total_rows * _TOP_K * 4

        grid_sz = max(1, min(max(num_local, 1), self.num_sms))
        self.fn_disp(
            xq,
            xs,
            ids,
            weights,
            self.xq_mc + s * xq_slot_bytes,
            self.xs_mc + s * xs_slot_bytes,
            self.ids_mc + s * ids_slot_bytes,
            self.w_mc + s * w_slot_bytes,
            self.flag_uc,
            self.flag_mc,
            self.state,
            row_offset,
            num_local,
            grid_sz,
        )
        return (
            self.xq_buf[s, :total_rows],
            self.xs_buf[s, :total_rows],
            self.ids_buf[s, :total_rows],
            self.w_buf[s, :total_rows],
        )

    def balanced_shared_dispatch_fp8(
        self,
        oq_local: torch.Tensor,
        os_local: torch.Tensor,
        row_offset: int,
        num_local: int,
        total_rows: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """Distribute FP8 activations + packed UE8M0 scales across 4 ranks for balanced Shared Expert."""
        assert total_rows <= self.sh_fp8_buf.shape[0]
        base = total_rows // self.world
        rem = total_rows % self.world
        slice_m = base + (1 if self.rank < rem else 0)
        slice_start = self.rank * base + min(self.rank, rem)

        m_local_stride = int(os_local.stride(1)) if num_local > 0 else 4
        slice_stride = ((slice_m + 3) // 4) * 4 if slice_m > 0 else 4
        scale_cols = _HIDDEN // 512  # 12

        if num_local > 0:
            # os_local has shape (num_local, 12) with stride (1, m_local_stride);
            # exact underlying span is (scale_cols - 1) * m_local_stride + num_local elements.
            os_local_flat = os_local.as_strided(
                ((scale_cols - 1) * m_local_stride + num_local,), (1,)
            )
            oq_u8 = oq_local.view(torch.uint8)
        else:
            os_local_flat = torch.empty(
                (scale_cols * 4,), dtype=torch.int32, device=oq_local.device
            )
            oq_u8 = torch.empty((0, _HIDDEN), dtype=torch.uint8, device=oq_local.device)

        slice_os_flat = torch.empty(
            (scale_cols * slice_stride,), dtype=torch.int32, device=oq_local.device
        )
        grid_sz = max(1, min(max(num_local, slice_m, 1), self.num_sms))
        self.fn_bal_disp(
            oq_u8,
            os_local_flat,
            slice_os_flat,
            self.sh_fp8_mc,
            self.sh_sf_buf.data_ptr(),
            self.sh_sf_mc,
            self.flag_uc + 8,
            self.flag_mc + 8,
            self.bal_state,
            row_offset,
            num_local,
            m_local_stride,
            slice_start,
            slice_m,
            slice_stride,
            grid_sz,
        )
        slice_fp8 = self.sh_fp8_buf[slice_start : slice_start + slice_m].view(torch.float8_e4m3fn)
        slice_sf = slice_os_flat.as_strided((slice_m, scale_cols), (1, slice_stride))
        return slice_fp8, slice_sf, slice_start, slice_m

    def balanced_shared_push_bf16(
        self,
        sh_slice: torch.Tensor,
        slice_start: int,
        slice_m: int,
        row_offset: int,
        num_local: int,
    ) -> torch.Tensor:
        """Multicast computed BF16 shared-expert slice; returns local view synced by combine barrier."""
        if slice_m > 0:
            grid_sz = max(1, min(slice_m, self.num_sms))
            self.fn_bal_push(sh_slice, self.sh_bf16_mc, slice_start, slice_m, grid_sz)
        return self.sh_bf16_buf[row_offset : row_offset + num_local]

    def combine_buffer(self, total_rows: int, slot: int) -> torch.Tensor:
        return self.comb_buf[slot & 1, :total_rows]

    def combine_add_shared_residual_rmsnorm(
        self,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        row_offset: int,
        num_local: int,
        slot: int,
    ) -> torch.Tensor:
        s = slot & 1
        comb_slot_bytes = self.max_total_rows * _HIDDEN * 2
        out = torch.empty_like(residual)
        grid_sz = max(1, min(max(num_local, 1), self.num_sms))
        self.fn_comb(
            shared,
            residual,
            weight,
            out,
            self.comb_mc + s * comb_slot_bytes,
            self.flag_uc + 4,
            self.flag_mc + 4,
            self.state,
            row_offset,
            num_local,
            grid_sz,
        )
        return out


def build_dep4_sharp_workspace(
    rank: int, world: int = 4, max_total_rows: int = 65536, eps: float = 1e-5
) -> Optional[Dep4SharpWorkspace]:
    """Collective: allocate symmetric SoA dispatch + combine buffers and compile DEP4 SHARP kernels.

    Returns ``None`` cleanly when ``world != 4``, on non-SM103 GPUs, across multiple hosts,
    or if NVSwitch multicast symmetric memory is unavailable.
    """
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
    num_sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)

    def _alloc_symm(shape, dtype):
        t = symm_mem.empty(shape, dtype=dtype, device=dev)
        h = symm_mem.rendezvous(t, group=name)
        mc = int(getattr(h, "multicast_ptr", 0) or 0)
        return t, mc

    xq_buf, xq_mc = _alloc_symm((_BUFFERS, max_total_rows, _HIDDEN // 2), torch.uint8)
    xs_buf, xs_mc = _alloc_symm((_BUFFERS, max_total_rows, _HIDDEN // _SF_VEC), torch.uint8)
    ids_buf, ids_mc = _alloc_symm((_BUFFERS, max_total_rows, _TOP_K), torch.int32)
    w_buf, w_mc = _alloc_symm((_BUFFERS, max_total_rows, _TOP_K), torch.float32)
    comb_buf, comb_mc = _alloc_symm((_BUFFERS, max_total_rows, _HIDDEN), torch.bfloat16)
    max_bal_rows = min(max_total_rows, 24576)
    sh_fp8_buf, sh_fp8_mc = _alloc_symm((max_bal_rows, _HIDDEN), torch.uint8)
    sh_sf_buf, sh_sf_mc = _alloc_symm((max_bal_rows, _HIDDEN // 512), torch.int32)
    sh_bf16_buf, sh_bf16_mc = _alloc_symm((max_bal_rows, _HIDDEN), torch.bfloat16)
    comb_buf.zero_()
    sh_bf16_buf.zero_()
    flag_buf, flag_mc = _alloc_symm((4,), torch.int32)
    flag_buf.zero_()
    mc_ok = all(
        m != 0
        for m in (xq_mc, xs_mc, ids_mc, w_mc, comb_mc, sh_fp8_mc, sh_sf_mc, sh_bf16_mc, flag_mc)
    )
    agreed = torch.tensor([1 if mc_ok else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    if int(agreed.item()) == 0:
        return None

    state = torch.zeros((4,), dtype=torch.int32, device=dev)
    bal_state = torch.zeros((4,), dtype=torch.int32, device=dev)
    fn_disp, fn_comb = _compile_dep4_sharp(float(eps), dev.index)
    fn_bal_disp, fn_bal_push = _compile_dep4_bal_shared(dev.index)
    torch.cuda.synchronize()
    dist.barrier(group=group)

    return Dep4SharpWorkspace(
        rank=rank,
        world=world,
        max_total_rows=max_total_rows,
        num_sms=num_sms,
        eps=float(eps),
        xq_buf=xq_buf,
        xs_buf=xs_buf,
        ids_buf=ids_buf,
        w_buf=w_buf,
        xq_mc=xq_mc,
        xs_mc=xs_mc,
        ids_mc=ids_mc,
        w_mc=w_mc,
        comb_buf=comb_buf,
        comb_mc=comb_mc,
        sh_fp8_buf=sh_fp8_buf,
        sh_fp8_mc=sh_fp8_mc,
        sh_sf_buf=sh_sf_buf,
        sh_sf_mc=sh_sf_mc,
        sh_bf16_buf=sh_bf16_buf,
        sh_bf16_mc=sh_bf16_mc,
        flag_buf=flag_buf,
        flag_uc=flag_buf.data_ptr(),
        flag_mc=flag_mc,
        state=state,
        bal_state=bal_state,
        fn_disp=fn_disp,
        fn_comb=fn_comb,
        fn_bal_disp=fn_bal_disp,
        fn_bal_push=fn_bal_push,
    )
