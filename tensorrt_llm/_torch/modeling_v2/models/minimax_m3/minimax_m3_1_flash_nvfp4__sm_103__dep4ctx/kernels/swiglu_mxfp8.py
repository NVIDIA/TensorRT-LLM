# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# MV2-EXCEPTION(kernel): copies the SwiGLU element code of the family's kernels/megamoe/swiglu_mxfp8.py. This copy
# quantizes with FlashInfer's MXFP8 helpers, zeroes the pad scales and releases its dependents at its end.
"""The shared expert's SwiGLU that also writes its down projection's MXFP8 input in one kernel.

Per element of x = [gate | up], in FP32:
    a = min(gate, limit)
    b = min(max(up, -limit), limit)
    h = bf16(a * (1 / (1 + 2^((alpha * a) * -log2(e)))) * (b + beta))
This matches the Triton kernel behind `torch.ops.trtllm.silu_and_mul` bit for bit (RN products and sums,
`ex2.approx.f32`, `div.full.f32`; no clamps without a limit). The MXFP8 output equals
`trtllm::mxfp8_quantize(h, True)`.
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
from flashinfer.cute_dsl.fp4_common import st_global_u64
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

MAX_ROWS = 32768

_VEC = 8
SF_VEC = 32
SF_ROW_PAD = 128
_LOG2E = 1.4426950408889634


def sf_numel(rows: int, width: int) -> int:
    """Bytes of the swizzled 128x4 UE8M0 scales of [rows, width] MXFP8 rows."""
    return (rows + SF_ROW_PAD - 1) // SF_ROW_PAD * SF_ROW_PAD * ((width // SF_VEC + 3) // 4 * 4)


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
    """

    def __init__(
        self,
        width: int,
        num_threads: int,
        alpha: float,
        beta: float,
        limit: Optional[float],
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

        v = segment * num_threads + tidx
        gate = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
        up = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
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

        # MXFP8 epilogue of norm_mxfp8.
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

        # Segment-0 CTAs zero the scales of the rows that pad num_rows to 128.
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
            cute.arch.griddepcontrol_launch_dependents()


SwigluMxfp8Kernel.kernel.set_name_prefix(
    SwigluMxfp8Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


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
):
    kernel_obj = SwigluMxfp8Kernel(width, _num_threads(width), alpha, beta, limit)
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
    """Whether `x` fits the kernel: contiguous 16-byte-aligned BF16 [M, 2 * I], I a multiple of 256,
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`h = torch.ops.trtllm.silu_and_mul(x, swiglu_limit=limit, swiglu_alpha=alpha, swiglu_beta=beta)` and its
    MXFP8 form. The caller checks `applicable(x)`.

    Args:
        x: [M, 2 * I] BF16, contiguous, 16-byte aligned: gate in the first half, up in the second.
        alpha: The gain inside the sigmoid.
        beta: The offset added to up.
        limit: The clamp of gate (from above) and up (both sides), or None for none.
        enable_pdl: Launch with programmatic dependent launch.

    Returns:
        (h [M, I] BF16, E4M3 [M, I], swizzled 128x4 UE8M0 scales of `sf_numel(M, I)` bytes).
    """
    num_rows, width = x.shape[0], x.shape[1] // 2
    h = torch.empty((num_rows, width), dtype=x.dtype, device=x.device)
    q = torch.empty((num_rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    sf = torch.empty((sf_numel(num_rows, width),), dtype=torch.uint8, device=x.device)
    padded_m = (num_rows + SF_ROW_PAD - 1) // SF_ROW_PAD * SF_ROW_PAD
    kernel = _compiled(
        int(width),
        float(alpha),
        float(beta),
        None if limit is None else float(limit),
        bool(enable_pdl),
    )
    kernel(x, h, q, sf, num_rows, padded_m)
    return h, q, sf


__all__ = ["MAX_ROWS", "SwigluMxfp8Kernel", "applicable", "sf_numel", "swiglu_mxfp8", "swiglu_ptx"]
