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
#
# The SwiGLU element code is that of the family's MiniMax-M3 kernel
# (models/minimax_m3/kernels/megamoe/swiglu_mxfp8.py); the MXFP8 epilogue is solopt_norm_mxfp8's (FlashInfer's MXFP8
# quantize helpers).
"""The shared expert's SwiGLU writes its down projection's MXFP8 input.

Per row t of x = [gate | up], each half I wide, and per element, in FP32:
    a    = min(gate, limit)
    b    = min(max(up, -limit), limit)
    h[t] = bf16(a * (1 / (1 + 2^((alpha * a) * -log2(e)))) * (b + beta))
as the Triton `silu_and_mul_kernel` behind `torch.ops.trtllm.silu_and_mul` computes it: every product and sum
rounded to nearest on its own, the exponential `ex2.approx.f32` and the reciprocal `div.full.f32`. The MXFP8 form
of h (32-element blocks over 4 lanes, UE8M0 round-up scale, RN satfinite E4M3, swizzled 128x4 scales, pad rows up to
128 zero) is what the MXFP8 quantize kernels write for h. Each CTA owns `num_threads` vectors of one row. With PDL
the kernel waits for its predecessor before its first load and releases its dependents right after that wait only with
`early_launch`, else at its end.

The shared expert's gate_up weight rows are stored interleaved in groups of GATE_UP_GROUP (32): [gate_0 | up_0 |
gate_1 | up_1 | ...] (`interleave_gate_up_weight`, once at load), so each 64-column tile of the gate_up GEMM holds
the gate and up columns of one 32-wide block of h. Where the weight-first GEMM runs its 128 x 64 tile, its epilogue
computes h from the BF16-rounded accumulators and writes the MXFP8 form directly (`store_row_block`, the same
arithmetic as this kernel); elsewhere this kernel reads the interleaved row (`gate_up_interleaved`) and writes the
same bytes.
"""

import functools
import struct
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from flashinfer.cute_dsl.fp4_common import fmax_f32, st_global_u64
from flashinfer.norm.utils import get_ptr_as_int64
from flashinfer.quantization.quantization_cute_dsl_utils import (
    INV_FLOAT8_E4M3_MAX,
    bfloat2_hmax_reduce_to_f32,
    bfloat2_max_abs_4,
    bfloat2x4_to_fp8x8_packed,
    compute_sf_index_swizzled_128x4_gpu,
    float_to_ue8m0_fast,
    reduce_max_4threads,
    ue8m0_to_inv_scale_fast,
)

from tensorrt_llm._torch.modules.linear import Linear, MXFP8LinearMethod
from tensorrt_llm._torch.utils import unswizzle_sf

#: The widest step (rows) the SwiGLU kernel takes.
MAX_ROWS = 256

_VEC = 8
SF_VEC = 32
GATE_UP_GROUP = SF_VEC
SF_ROW_PAD = 128
_LOG2E = 1.4426950408889634


def sf_numel(rows: int, width: int) -> int:
    return (rows + SF_ROW_PAD - 1) // SF_ROW_PAD * SF_ROW_PAD * ((width // SF_VEC + 3) // 4 * 4)


def gate_up_interleave_index(rows: int, device=None) -> torch.Tensor:
    """The source row of each row of an interleaved [gate | up] weight of `rows` (2 * I) rows: interleaved row
    `64 * j + 32 * half + i` is row `half * I + 32 * j + i` of [gate | up]."""
    if rows % (2 * GATE_UP_GROUP) != 0:
        raise ValueError(f"{rows} gate_up rows are not whole {2 * GATE_UP_GROUP}-row groups")
    return (
        torch.arange(rows, device=device)
        .view(2, rows // (2 * GATE_UP_GROUP), GATE_UP_GROUP)
        .transpose(0, 1)
        .reshape(rows)
    )


def deinterleave_gate_up(x: torch.Tensor) -> torch.Tensor:
    """[..., 2 * I] in the interleaved column order back to [gate | up] (a copy)."""
    width = x.shape[-1]
    return (
        x.unflatten(-1, (width // (2 * GATE_UP_GROUP), 2, GATE_UP_GROUP))
        .transpose(-3, -2)
        .reshape(*x.shape[:-1], width)
    )


def _f32_literal(value: float) -> str:
    """`value` rounded to FP32, as a PTX hexadecimal literal."""
    return "0f" + struct.pack(">f", value).hex().upper()


def swiglu_ptx(alpha: float, beta: float, limit: Optional[float]) -> str:
    """The PTX of one element: `$1` gate, `$2` up, `$0` the FP32 result."""
    if limit is None:
        clamps = ["mov.f32 sw_a, $1;", "mov.f32 sw_b, $2;"]
    else:
        clamps = [
            f"min.f32 sw_a, $1, {_f32_literal(limit)};",
            f"max.f32 sw_b, $2, {_f32_literal(-limit)};",
            f"min.f32 sw_b, sw_b, {_f32_literal(limit)};",
        ]
    body = clamps + [
        f"mul.rn.f32 sw_t, sw_a, {_f32_literal(alpha)};",
        f"mul.rn.f32 sw_t, sw_t, {_f32_literal(-_LOG2E)};",
        "ex2.approx.f32 sw_t, sw_t;",
        "add.rn.f32 sw_t, sw_t, 0f3F800000;",
        "div.full.f32 sw_t, 0f3F800000, sw_t;",
        "mul.rn.f32 sw_a, sw_a, sw_t;",
        f"add.rn.f32 sw_b, sw_b, {_f32_literal(beta)};",
        "mul.rn.f32 $0, sw_a, sw_b;",
    ]
    return "{\n\t.reg .f32 sw_a, sw_b, sw_t;\n\t" + "\n\t".join(body) + "\n\t}\n"


def _swiglu_op(ptx: str):
    @dsl_user_op
    def swiglu(gate: Float32, up: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                T.f32(),
                [Float32(gate).ir_value(loc=loc, ip=ip), Float32(up).ir_value(loc=loc, ip=ip)],
                ptx,
                "=f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    return swiglu


def _aligned(tensor: cute.Tensor, byte_alignment: int) -> cute.Tensor:
    pointer = tensor.iterator
    return cute.make_tensor(
        cute.make_ptr(
            pointer.dtype, pointer.toint(), pointer.memspace, assumed_align=byte_alignment
        ),
        tensor.layout,
    )


class SwigluMxfp8Kernel:
    """The SwiGLU of BF16 rows [M, 2 * I] into BF16 rows [M, I], plus their MXFP8 form.

    Args:
        width: The output width I, a multiple of 256 (whole warps of 8-element vectors).
        num_threads: Threads per CTA, whole warps; I / 8 must be a multiple of it.
        alpha: The gain inside the sigmoid.
        beta: The offset added to up.
        limit: The clamp of gate (from above) and up (both sides), or None for none.
        early_launch: Release the dependent launch right after the grid-dependency wait (PDL only).
        interleaved: x's columns are [gate_0 | up_0 | gate_1 | up_1 | ...] in GATE_UP_GROUP-wide groups.
    """

    def __init__(
        self,
        width: int,
        num_threads: int,
        alpha: float,
        beta: float,
        limit: Optional[float],
        early_launch: bool,
        interleaved: bool = False,
    ):
        num_vectors = width // _VEC
        if width % 256 != 0 or num_threads % 32 != 0 or num_vectors % num_threads != 0:
            raise ValueError(
                f"{num_threads} threads do not tile the {num_vectors} vectors of a {width}-wide row"
            )
        self.width = width
        self.num_threads = num_threads
        self.num_segments = num_vectors // num_threads
        self.padded_sf_cols = (width // SF_VEC + 3) // 4 * 4
        self.early_launch = bool(early_launch)
        self.interleaved = bool(interleaved)
        self._swiglu = _swiglu_op(swiglu_ptx(alpha, beta, limit))

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mH: cute.Tensor,
        mQ: cute.Tensor,
        mSF: cute.Tensor,
        M: Int64,
        padded_M: Int32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(mX, mH, mQ, mSF, Int32(M), padded_M, enable_pdl).launch(
            grid=[M, self.num_segments, 1],
            block=[self.num_threads, 1, 1],
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mH: cute.Tensor,
        mQ: cute.Tensor,
        mSF: cute.Tensor,
        num_rows: Int32,
        padded_M: Int32,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, segment, _ = cute.arch.block_idx()
        num_threads: cutlass.Constexpr[int] = self.num_threads
        num_vectors: cutlass.Constexpr[int] = self.width // _VEC
        padded_sf_cols: cutlass.Constexpr[int] = self.padded_sf_cols

        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8
        gX = cute.zipped_divide(mX[row, None], (_VEC,))
        gH = cute.zipped_divide(mH[row, None], (_VEC,))

        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.early_launch):
                # A dependent's griddepcontrol.wait still waits for this grid to complete.
                cute.arch.griddepcontrol_launch_dependents()

        v = segment * num_threads + tidx
        gate = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
        up = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
        if cutlass.const_expr(self.interleaved):
            group_vectors: cutlass.Constexpr[int] = GATE_UP_GROUP // _VEC
            vg = v // group_vectors * (2 * group_vectors) + v % group_vectors
            cute.copy(bf16_atom, _aligned(gX[(None,), vg], vec_bytes), gate)
            cute.copy(bf16_atom, _aligned(gX[(None,), vg + group_vectors], vec_bytes), up)
        else:
            cute.copy(bf16_atom, _aligned(gX[(None,), v], vec_bytes), gate)
            cute.copy(bf16_atom, _aligned(gX[(None,), v + num_vectors], vec_bytes), up)
        a = cute.make_rmem_tensor((_VEC,), Float32)
        b = cute.make_rmem_tensor((_VEC,), Float32)
        a.store(gate.load().to(Float32))
        b.store(up.load().to(Float32))
        h = cute.make_rmem_tensor((_VEC,), Float32)
        for j in cutlass.range_constexpr(_VEC):
            h[j] = self._swiglu(a[j], b[j])
        out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
        out.store(h.load().to(cutlass.BFloat16))
        cute.copy(bf16_atom, out, _aligned(gH[(None,), v], vec_bytes))

        # The MXFP8 quantize epilogue of solopt_norm_mxfp8: 32-element blocks over 4 consecutive lanes.
        rU32 = cute.make_tensor(
            cute.recast_ptr(out.iterator, dtype=cutlass.Uint32), cute.make_layout(_VEC // 2)
        )
        v0, v1, v2, v3 = rU32[0], rU32[1], rU32[2], rU32[3]
        lmax = bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(v0, v1, v2, v3))
        gmax = reduce_max_4threads(lmax)
        scale_u32 = float_to_ue8m0_fast(gmax * Float32(INV_FLOAT8_E4M3_MAX))
        inv_scale = ue8m0_to_inv_scale_fast(scale_u32)
        packed = bfloat2x4_to_fp8x8_packed(v0, v1, v2, v3, inv_scale)
        col = v * Int32(_VEC)
        st_global_u64(get_ptr_as_int64(mQ[row, None], col), packed)
        if tidx % 4 == 0:
            sf_off = compute_sf_index_swizzled_128x4_gpu(
                Int32(row), col // Int32(SF_VEC), Int32(padded_sf_cols)
            )
            mSF[sf_off] = scale_u32.to(Uint8)

        # Zero scales of the rows that pad num_rows to a multiple of 128: the segment-0 CTAs take consecutive bytes.
        if segment == 0:
            pad_bytes = (padded_M - num_rows) * Int32(padded_sf_cols)
            for idx in range(
                Int32(row) * Int32(num_threads) + tidx, pad_bytes, num_rows * Int32(num_threads)
            ):
                prow = num_rows + idx // Int32(padded_sf_cols)
                pcol = idx % Int32(padded_sf_cols)
                mSF[compute_sf_index_swizzled_128x4_gpu(prow, pcol, Int32(padded_sf_cols))] = Uint8(
                    0
                )

        if cutlass.const_expr(enable_pdl):
            if cutlass.const_expr(not self.early_launch):
                cute.arch.griddepcontrol_launch_dependents()


SwigluMxfp8Kernel.kernel.set_name_prefix(
    SwigluMxfp8Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@cute.jit
def store_row_block(
    swiglu: cutlass.Constexpr,
    gate: cute.Tensor,
    up: cute.Tensor,
    row: Int32,
    block: Int32,
    mQ: cute.Tensor,
    mSF: cute.Tensor,
):
    """From the GEMM epilogue on the interleaved gate_up weight: one row's 32-wide block `block` of
    h = SwiGLU(gate, up) into its MXFP8 form, with SwigluMxfp8Kernel's arithmetic. `gate` and `up`: SF_VEC BF16
    values each (the GEMM's BF16 outputs); `mQ`: E4M3 [M, I]; `mSF`: the swizzled 128x4 scales. Rows at or past
    M (up to the next multiple of 128) get a zero scale and no data, as the kernel's padding."""
    a = cute.make_rmem_tensor((SF_VEC,), Float32)
    b = cute.make_rmem_tensor((SF_VEC,), Float32)
    a.store(gate.load().to(Float32))
    b.store(up.load().to(Float32))
    h = cute.make_rmem_tensor((SF_VEC,), Float32)
    for j in cutlass.range_constexpr(SF_VEC):
        h[j] = swiglu(a[j], b[j])
    out = cute.make_rmem_tensor((SF_VEC,), cutlass.BFloat16)
    out.store(h.load().to(cutlass.BFloat16))
    rU32 = cute.make_tensor(
        cute.recast_ptr(out.iterator, dtype=cutlass.Uint32), cute.make_layout(SF_VEC // 2)
    )
    # The four 8-element vectors the kernel's four lanes hold, and their xor-1 then xor-2 max.
    lmax0 = bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(rU32[0], rU32[1], rU32[2], rU32[3]))
    lmax1 = bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(rU32[4], rU32[5], rU32[6], rU32[7]))
    lmax2 = bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(rU32[8], rU32[9], rU32[10], rU32[11]))
    lmax3 = bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(rU32[12], rU32[13], rU32[14], rU32[15]))
    gmax = fmax_f32(fmax_f32(lmax0, lmax1), fmax_f32(lmax2, lmax3))
    scale_u32 = float_to_ue8m0_fast(gmax * Float32(INV_FLOAT8_E4M3_MAX))
    inv_scale = ue8m0_to_inv_scale_fast(scale_u32)
    width = cute.size(mQ, mode=[1])
    padded_sf_cols = (width // Int32(SF_VEC) + Int32(3)) // Int32(4) * Int32(4)
    sf_off = compute_sf_index_swizzled_128x4_gpu(row, block, padded_sf_cols)
    if row < cute.size(mQ, mode=[0]):
        col = block * Int32(SF_VEC)
        for g in cutlass.range_constexpr(SF_VEC // _VEC):
            packed = bfloat2x4_to_fp8x8_packed(
                rU32[4 * g], rU32[4 * g + 1], rU32[4 * g + 2], rU32[4 * g + 3], inv_scale
            )
            st_global_u64(get_ptr_as_int64(mQ[row, None], col + Int32(g * _VEC)), packed)
        mSF[sf_off] = scale_u32.to(Uint8)
    else:
        mSF[sf_off] = Uint8(0)


def _num_threads(width: int) -> int:
    """128 threads where they tile the row's vectors, else the largest whole-warp count that does."""
    num_vectors = width // _VEC
    for threads in (128, 96, 64, 32):
        if num_vectors % threads == 0:
            return threads
    raise ValueError(f"no whole-warp CTA tiles the {num_vectors} vectors of a {width}-wide row")


@functools.cache
def _compiled(
    width: int,
    alpha: float,
    beta: float,
    limit: Optional[float],
    enable_pdl: bool,
    early_launch: bool,
    interleaved: bool = False,
):
    kernel_obj = SwigluMxfp8Kernel(
        width, _num_threads(width), alpha, beta, limit, early_launch, interleaved
    )
    sym_m = cute.sym_int(64)
    x = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, 2 * width), stride_order=(1, 0), assumed_align=16
    )
    h = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, width), stride_order=(1, 0), assumed_align=16
    )
    q = cute.runtime.make_fake_compact_tensor(
        cutlass.Float8E4M3FN, (sym_m, width), stride_order=(1, 0), assumed_align=16
    )
    sf = cute.runtime.make_fake_compact_tensor(cutlass.Uint8, (cute.sym_int(),), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel_obj,
        x,
        h,
        q,
        sf,
        Int64(1),
        Int32(128),
        enable_pdl,
        stream,
        options="--enable-tvm-ffi",
    )


def applicable(x: torch.Tensor) -> bool:
    """Whether `x` ([M, 2 * I] gate | up rows) fits the kernel: contiguous 16-byte-aligned BF16, I a multiple of 256,
    0 < M <= MAX_ROWS."""
    return (
        x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and x.shape[1] % 512 == 0
        and 0 < x.shape[0] <= MAX_ROWS
    )


def swiglu_mxfp8(
    x: torch.Tensor,
    *,
    alpha: float,
    beta: float,
    limit: Optional[float],
    enable_pdl: bool,
    early_launch: bool = False,
    gate_up_interleaved: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`h = torch.ops.trtllm.silu_and_mul(x, swiglu_limit=limit, swiglu_alpha=alpha, swiglu_beta=beta)` and the
    MXFP8 form of h (E4M3 [M, I], swizzled 128x4 UE8M0 scales, flat uint8, pad rows zero), in one launch. Returns
    (h, q, sf).

    Args:
        x: [M, 2 * I] BF16, contiguous, 16-byte aligned: gate in the first half, up in the second.
        alpha: The gain inside the sigmoid.
        beta: The offset added to up.
        limit: The clamp of gate (from above) and up (both sides), or None for none.
        enable_pdl: Launch with programmatic dependent launch.
        early_launch: Release the dependent launch right after the grid-dependency wait (with `enable_pdl`): only
            for a consumer that waits for this grid before reading.
        gate_up_interleaved: x's columns are [gate_0 | up_0 | gate_1 | up_1 | ...] in GATE_UP_GROUP-wide groups
            (`interleave_gate_up_weight`'s layout) instead of [gate | up].
    """
    num_rows, width = x.shape[0], x.shape[1] // 2
    h = torch.empty((num_rows, width), dtype=x.dtype, device=x.device)
    q = torch.empty((num_rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    sf = torch.empty((sf_numel(num_rows, width),), dtype=torch.uint8, device=x.device)
    if num_rows == 0:
        return h, q, sf
    padded_m = (num_rows + SF_ROW_PAD - 1) // SF_ROW_PAD * SF_ROW_PAD
    kernel = _compiled(
        int(width),
        float(alpha),
        float(beta),
        None if limit is None else float(limit),
        bool(enable_pdl),
        bool(enable_pdl and early_launch),
        bool(gate_up_interleaved),
    )
    kernel(x, h, q, sf, num_rows, padded_m)
    return h, q, sf


def interleave_gate_up_weight(gate_up: Linear) -> bool:
    """Reorder the shared expert's MXFP8 gate_up weight rows, and the rows of its swizzled scales, into 32-row
    [gate_j | up_j] groups; returns whether the weight is interleaved. Once, at load, after the weights are real."""
    method = getattr(gate_up, "quant_method", None)
    rows, cols = (int(d) for d in gate_up.weight.shape)
    if not (
        isinstance(method, MXFP8LinearMethod)
        and method.use_cutlass
        and getattr(gate_up, "_locality_domain_runtime", None) is None
        and rows % 128 == 0
        and (cols // SF_VEC) % 4 == 0
        and rows // 2 % 256 == 0
        and gate_up.weight_scale.numel() == rows * cols // SF_VEC
    ):
        return False
    with torch.no_grad():
        index = gate_up_interleave_index(rows, device=gate_up.weight.device)
        gate_up.weight.data.copy_(gate_up.weight.data.index_select(0, index))
        scale_2d = unswizzle_sf(gate_up.weight_scale.data, rows, cols, SF_VEC)
        swizzled = torch.ops.trtllm.block_scale_interleave(
            scale_2d.index_select(0, index).contiguous()
        )
        gate_up.weight_scale.data.copy_(swizzled.view(-1).view(gate_up.weight_scale.dtype))
    return True
