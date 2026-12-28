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
# Target-local kernel: specialized for 4-GPU (Ulysses=4) SM100 BF16 hetero-FMHA / P2P-overlap path.

"""SM100 Blackwell CuTe-DSL 256-bit 1-warp RMSNorm & Scaled-Residual kernels for MiniMax-H3 Video VAE.

Implements four zero-SMEM, zero-barrier, 256-bit vector I/O kernels for the Video VAE ViT width
``D_MODEL = 2048`` using SM100 streaming cache hints (``L1::no_allocate.L2::evict_first`` on
large streaming residual tensors ``x, a, x1``; ``L1::evict_last`` on L1-resident ``scale, weight``;
``normal`` L2 retention on ``m`` for the immediately following QKV/SwiGLU GEMM):

1. ``VaeScaleResRmsNormFp32Res1Warp`` — 71x/req fused ``x1 = x + a * scale`` (FP32) + RMSNorm -> FP16
2. ``VaeScaleResRmsNormFp16Res1Warp`` — FP16-residual variant of the above
3. ``VaeRmsNormFp32ToFp16_1Warp``     — Block-0 standalone FP32 -> FP16 RMSNorm (single-pass)
4. ``VaeScaleResAddFp32_1Warp``       — Block-35 standalone FP32 scaled residual ``x + a * scale``

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe-DSL ``@cute.jit``
parameter annotations evaluate natively at runtime.
"""

import os
from typing import Any

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ...kernels.fused_vae_extra import (
    apply_vae_rmsnorm_fp16,
    apply_vae_scale_resid_add,
    apply_vae_scale_resid_rmsnorm_fp16_fast,
)

VAE_RMSNORM_CUTE_DIM = 2048
_ROW_BYTES_F32 = VAE_RMSNORM_CUTE_DIM * 4
_ROW_BYTES_F16 = VAE_RMSNORM_CUTE_DIM * 2
_RMSNORM_IMPL_ENV = "TRTLLM_H3_VAE_RMSNORM_IMPL"

_CUTE_DSL_AVAILABLE = False
BFloat16 = None
Float16 = None
Float32 = None
cute = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        import cutlass.utils
        import tvm_ffi  # noqa: F401
        from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
        from cutlass.cutlass_dsl import T, dsl_user_op

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if (
    _CUTE_DSL_AVAILABLE
    and BFloat16 is not None
    and Float16 is not None
    and Float32 is not None
    and cute is not None
    and dsl_user_op is not None
):
    _BF16 = BFloat16
    _F16 = Float16
    _F32 = Float32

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
    def _ld_v8_nc_ef(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def _ld_v8_nc_keep(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::evict_last.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def _ld_v4_nc_ef(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], pol;\n}",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def _st_v8_ef(addr: Int64, v, *, loc=None, ip=None):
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
    def _st_v8_normal(addr: Int64, v, *, loc=None, ip=None):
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
    def _st_v4_ef(addr: Int64, v, *, loc=None, ip=None):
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
    def _st_v4_normal(addr: Int64, v, *, loc=None, ip=None):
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
    def _u32_to_f32(v: Uint32, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Uint32(v).ir_value(loc=loc, ip=ip)],
                "mov.b32 $0, $1;",
                "=f,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _f32_to_u32(v: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Float32(v).ir_value(loc=loc, ip=ip)],
                "mov.b32 $0, $1;",
                "=r,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _pack_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                "cvt.rn.f16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _unpack_f16x2(v: Uint32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [Uint32(v).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 h0, h1;\nmov.b32 {h0, h1}, $2;\ncvt.f32.f16 $0, h0;\ncvt.f32.f16 $1, h1;\n}",
            "=f,=f,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def _fma2(a, b, c, *, loc=None, ip=None):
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
    def _mul_add_rn2(a, b, c, *, loc=None, ip=None):
        """Two-step IEEE ``fl(fl(a * b) + c)`` matching eager PyTorch ``x.float() + a.float() * s.float()``.

        Uses explicit scalar ``mul.rn.f32`` + ``add.rn.f32`` so neither LLVM nor SM100 ``ptxas``
        contracts into FMA (avoiding 1-BF16-ULP tie-break flips on BF16 residual quantization).
        """
        args = [Float32(v).ir_value(loc=loc, ip=ip) for v in (a[0], a[1], b[0], b[1], c[0], c[1])]
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            args,
            "{\n.reg .f32 p0, p1;\n"
            "mul.rn.f32 p0, $2, $4;\n"
            "mul.rn.f32 p1, $3, $5;\n"
            "add.rn.f32 $0, p0, $6;\n"
            "add.rn.f32 $1, p1, $7;\n}",
            "=f,=f,f,f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def _mul2(a, b, *, loc=None, ip=None):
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
    def _sub2(a, b, *, loc=None, ip=None):
        args = [Float32(v).ir_value(loc=loc, ip=ip) for v in (a[0], a[1], b[0], b[1])]
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            args,
            "{\n.reg .b64 ra, rb, rd;\nmov.b64 ra, {$2, $3};\nmov.b64 rb, {$4, $5};\n"
            "sub.rn.f32x2 rd, ra, rb;\nmov.b64 {$0, $1}, rd;\n}",
            "=f,=f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def _add2(a, b, *, loc=None, ip=None):
        args = [Float32(v).ir_value(loc=loc, ip=ip) for v in (a[0], a[1], b[0], b[1])]
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            args,
            "{\n.reg .b64 ra, rb, rd;\nmov.b64 ra, {$2, $3};\nmov.b64 rb, {$4, $5};\n"
            "add.rn.f32x2 rd, ra, rb;\nmov.b64 {$0, $1}, rd;\n}",
            "=f,=f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def _pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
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
    def _unpack_bf16x2(v: Uint32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [Uint32(v).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 b0, b1;\nshl.b32 b0, $2, 16;\nand.b32 b1, $2, 0xffff0000;\n"
            "mov.b32 $0, b0;\nmov.b32 $1, b1;\n}",
            "=f,=f,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    class VaeScaleResRmsNormFp32Res1Warp:
        """256-bit 1-warp/row fused ``x1 = x + a * scale`` (FP32) + RMSNorm -> FP16 (D=2048)."""

        def __init__(self, m_hint: str = "normal"):
            self.m_hint = str(m_hint)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mX.shape[0]
            self._kernel(mX, mA, mScale, mW, mX1, mM, rows, eps).launch(
                grid=[(rows + 3) // 4, 1, 1],
                block=[128, 1, 1],
                min_blocks_per_mp=4,
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            eps: Float32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
            row = bidx * Int32(4) + warp
            if row < rows:
                r_f32 = Int64(row) * Int64(_ROW_BYTES_F32)
                r_f16 = Int64(row) * Int64(_ROW_BYTES_F16)

                x_p, a_p = (
                    mX.iterator.toint() + r_f32,  # pyrefly: ignore[missing-attribute]
                    mA.iterator.toint() + r_f16,  # pyrefly: ignore[missing-attribute]
                )  # pyrefly: ignore[missing-attribute]

                x1_p, m_p = (
                    mX1.iterator.toint() + r_f32,  # pyrefly: ignore[missing-attribute]
                    mM.iterator.toint() + r_f16,  # pyrefly: ignore[missing-attribute]
                )  # pyrefly: ignore[missing-attribute]
                s_p, w_p = (
                    mScale.iterator.toint(),  # pyrefly: ignore[missing-attribute]
                    mW.iterator.toint(),  # pyrefly: ignore[missing-attribute]
                )
                s00 = Float32(0.0)
                s01 = Float32(0.0)
                s10 = Float32(0.0)
                s11 = Float32(0.0)
                y_buf = []
                for c in cutlass.range_constexpr(8):
                    off_f32 = Int64(c * 1024 + lane * 32)
                    off_f16 = Int64(c * 512 + lane * 16)
                    xu = _ld_v8_nc_ef(x_p + off_f32)
                    au = _ld_v4_nc_ef(a_p + off_f16)
                    su = _ld_v8_nc_keep(s_p + off_f32)
                    yu = []
                    yf = []
                    for q in cutlass.range_constexpr(4):
                        yp = _fma2(
                            _unpack_f16x2(au[q]),
                            (_u32_to_f32(su[2 * q]), _u32_to_f32(su[2 * q + 1])),
                            (_u32_to_f32(xu[2 * q]), _u32_to_f32(xu[2 * q + 1])),
                        )
                        yf.append(yp[0])
                        yf.append(yp[1])
                        yu.append(_f32_to_u32(yp[0]))
                        yu.append(_f32_to_u32(yp[1]))
                        if cutlass.const_expr(q % 2 == 0):
                            s00, s01 = _fma2(yp, yp, (s00, s01))
                        else:
                            s10, s11 = _fma2(yp, yp, (s10, s11))
                    _st_v8_ef(x1_p + off_f32, yu)
                    y_buf.append(yf)
                rstd = cute.math.rsqrt(
                    cute.arch.warp_reduction_sum((s00 + s10) + (s01 + s11))
                    * Float32(1.0 / VAE_RMSNORM_CUTE_DIM)
                    + eps,
                    fastmath=True,
                )
                rs2 = (rstd, rstd)
                for c in cutlass.range_constexpr(8):
                    off_f32 = Int64(c * 1024 + lane * 32)
                    off_f16 = Int64(c * 512 + lane * 16)
                    wu = _ld_v8_nc_keep(w_p + off_f32)
                    yf = y_buf[c]
                    mv = []
                    for q in cutlass.range_constexpr(4):
                        t0 = _mul2((yf[2 * q], yf[2 * q + 1]), rs2)
                        o0 = _mul2(t0, (_u32_to_f32(wu[2 * q]), _u32_to_f32(wu[2 * q + 1])))
                        mv.append(_pack_f16x2(o0[0], o0[1]))
                    if cutlass.const_expr(self.m_hint == "first"):
                        _st_v4_ef(m_p + off_f16, mv)
                    else:
                        _st_v4_normal(m_p + off_f16, mv)

    VaeScaleResRmsNormFp32Res1Warp._kernel.set_name_prefix(
        VaeScaleResRmsNormFp32Res1Warp.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class VaeScaleResRmsNormFp16Res1Warp:
        """256-bit 1-warp/row fused ``x1 = x + a * scale`` (FP16) + RMSNorm -> FP16 (D=2048)."""

        def __init__(self, m_hint: str = "normal"):
            self.m_hint = str(m_hint)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mX.shape[0]
            self._kernel(mX, mA, mScale, mW, mX1, mM, rows, eps).launch(
                grid=[(rows + 3) // 4, 1, 1],
                block=[128, 1, 1],
                min_blocks_per_mp=4,
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            eps: Float32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
            row = bidx * Int32(4) + warp
            if row < rows:
                r_f16 = Int64(row) * Int64(_ROW_BYTES_F16)

                x_p, a_p = (
                    mX.iterator.toint() + r_f16,  # pyrefly: ignore[missing-attribute]
                    mA.iterator.toint() + r_f16,  # pyrefly: ignore[missing-attribute]
                )  # pyrefly: ignore[missing-attribute]

                x1_p, m_p = (
                    mX1.iterator.toint() + r_f16,  # pyrefly: ignore[missing-attribute]
                    mM.iterator.toint() + r_f16,  # pyrefly: ignore[missing-attribute]
                )  # pyrefly: ignore[missing-attribute]
                s_p, w_p = (
                    mScale.iterator.toint(),  # pyrefly: ignore[missing-attribute]
                    mW.iterator.toint(),  # pyrefly: ignore[missing-attribute]
                )
                s00 = Float32(0.0)
                s01 = Float32(0.0)
                s10 = Float32(0.0)
                s11 = Float32(0.0)
                y_buf = []
                for c in cutlass.range_constexpr(4):
                    off_f16 = Int64(c * 1024 + lane * 32)
                    off_f32 = Int64(c * 2048 + lane * 64)
                    xu = _ld_v8_nc_ef(x_p + off_f16)
                    au = _ld_v8_nc_ef(a_p + off_f16)
                    su0 = _ld_v8_nc_keep(s_p + off_f32)
                    su1 = _ld_v8_nc_keep(s_p + off_f32 + Int64(32))
                    yf = []
                    x1_pack = []
                    for q in cutlass.range_constexpr(4):
                        yp = _fma2(
                            _unpack_f16x2(au[q]),
                            (_u32_to_f32(su0[2 * q]), _u32_to_f32(su0[2 * q + 1])),
                            _unpack_f16x2(xu[q]),
                        )
                        yf.append(yp[0])
                        yf.append(yp[1])
                        x1_pack.append(_pack_f16x2(yp[0], yp[1]))
                        if cutlass.const_expr(q % 2 == 0):
                            s00, s01 = _fma2(yp, yp, (s00, s01))
                        else:
                            s10, s11 = _fma2(yp, yp, (s10, s11))
                    for q in cutlass.range_constexpr(4):
                        yp = _fma2(
                            _unpack_f16x2(au[4 + q]),
                            (_u32_to_f32(su1[2 * q]), _u32_to_f32(su1[2 * q + 1])),
                            _unpack_f16x2(xu[4 + q]),
                        )
                        yf.append(yp[0])
                        yf.append(yp[1])
                        x1_pack.append(_pack_f16x2(yp[0], yp[1]))
                        if cutlass.const_expr(q % 2 == 0):
                            s00, s01 = _fma2(yp, yp, (s00, s01))
                        else:
                            s10, s11 = _fma2(yp, yp, (s10, s11))
                    _st_v8_ef(x1_p + off_f16, x1_pack)
                    y_buf.append(yf)
                rstd = cute.math.rsqrt(
                    cute.arch.warp_reduction_sum((s00 + s10) + (s01 + s11))
                    * Float32(1.0 / VAE_RMSNORM_CUTE_DIM)
                    + eps,
                    fastmath=True,
                )
                rs2 = (rstd, rstd)
                for c in cutlass.range_constexpr(4):
                    off_f16 = Int64(c * 1024 + lane * 32)
                    off_f32 = Int64(c * 2048 + lane * 64)
                    wu0 = _ld_v8_nc_keep(w_p + off_f32)
                    wu1 = _ld_v8_nc_keep(w_p + off_f32 + Int64(32))
                    yf = y_buf[c]
                    mv = []
                    for q in cutlass.range_constexpr(4):
                        t0 = _mul2((yf[2 * q], yf[2 * q + 1]), rs2)
                        o0 = _mul2(t0, (_u32_to_f32(wu0[2 * q]), _u32_to_f32(wu0[2 * q + 1])))
                        mv.append(_pack_f16x2(o0[0], o0[1]))
                    for q in cutlass.range_constexpr(4):
                        t1 = _mul2((yf[8 + 2 * q], yf[8 + 2 * q + 1]), rs2)
                        o1 = _mul2(t1, (_u32_to_f32(wu1[2 * q]), _u32_to_f32(wu1[2 * q + 1])))
                        mv.append(_pack_f16x2(o1[0], o1[1]))
                    if cutlass.const_expr(self.m_hint == "first"):
                        _st_v8_ef(m_p + off_f16, mv)
                    else:
                        _st_v8_normal(m_p + off_f16, mv)

    VaeScaleResRmsNormFp16Res1Warp._kernel.set_name_prefix(
        VaeScaleResRmsNormFp16Res1Warp.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class VaeRmsNormFp32ToFp16_1Warp:
        """256-bit 1-warp/row single-pass FP32 -> FP16 RMSNorm (Block-0, D=2048)."""

        def __init__(self, m_hint: str = "normal"):
            self.m_hint = str(m_hint)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mM: cute.Tensor,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mX.shape[0]
            self._kernel(mX, mW, mM, rows, eps).launch(
                grid=[(rows + 3) // 4, 1, 1],
                block=[128, 1, 1],
                min_blocks_per_mp=4,
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            eps: Float32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
            row = bidx * Int32(4) + warp
            if row < rows:
                r_f32 = Int64(row) * Int64(_ROW_BYTES_F32)
                r_f16 = Int64(row) * Int64(_ROW_BYTES_F16)
                x_p = mX.iterator.toint() + r_f32  # pyrefly: ignore[missing-attribute]
                m_p = mM.iterator.toint() + r_f16  # pyrefly: ignore[missing-attribute]
                w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
                s00 = Float32(0.0)
                s01 = Float32(0.0)
                s10 = Float32(0.0)
                s11 = Float32(0.0)
                y_buf = []
                for c in cutlass.range_constexpr(8):
                    off_f32 = Int64(c * 1024 + lane * 32)
                    xu = _ld_v8_nc_ef(x_p + off_f32)
                    yf = []
                    for q in cutlass.range_constexpr(4):
                        yp = (_u32_to_f32(xu[2 * q]), _u32_to_f32(xu[2 * q + 1]))
                        yf.append(yp[0])
                        yf.append(yp[1])
                        if cutlass.const_expr(q % 2 == 0):
                            s00, s01 = _fma2(yp, yp, (s00, s01))
                        else:
                            s10, s11 = _fma2(yp, yp, (s10, s11))
                    y_buf.append(yf)
                rstd = cute.math.rsqrt(
                    cute.arch.warp_reduction_sum((s00 + s10) + (s01 + s11))
                    * Float32(1.0 / VAE_RMSNORM_CUTE_DIM)
                    + eps,
                    fastmath=True,
                )
                rs2 = (rstd, rstd)
                for c in cutlass.range_constexpr(8):
                    off_f32 = Int64(c * 1024 + lane * 32)
                    off_f16 = Int64(c * 512 + lane * 16)
                    wu = _ld_v8_nc_keep(w_p + off_f32)
                    yf = y_buf[c]
                    mv = []
                    for q in cutlass.range_constexpr(4):
                        t0 = _mul2((yf[2 * q], yf[2 * q + 1]), rs2)
                        o0 = _mul2(t0, (_u32_to_f32(wu[2 * q]), _u32_to_f32(wu[2 * q + 1])))
                        mv.append(_pack_f16x2(o0[0], o0[1]))
                    if cutlass.const_expr(self.m_hint == "first"):
                        _st_v4_ef(m_p + off_f16, mv)
                    else:
                        _st_v4_normal(m_p + off_f16, mv)

    VaeRmsNormFp32ToFp16_1Warp._kernel.set_name_prefix(
        VaeRmsNormFp32ToFp16_1Warp.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class VaeScaleResAddFp32_1Warp:
        """256-bit 1-warp/row single-pass FP32 scaled residual ``x + a * scale`` (Block-35, D=2048)."""

        def __init__(self, x1_hint: str = "normal"):
            self.x1_hint = str(x1_hint)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mX1: cute.Tensor,
            stream: cuda.CUstream,
        ):
            rows = mX.shape[0]
            self._kernel(mX, mA, mScale, mX1, rows).launch(
                grid=[(rows + 3) // 4, 1, 1],
                block=[128, 1, 1],
                min_blocks_per_mp=4,
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mX1: cute.Tensor,
            rows: Int32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
            row = bidx * Int32(4) + warp
            if row < rows:
                r_f32 = Int64(row) * Int64(_ROW_BYTES_F32)
                r_f16 = Int64(row) * Int64(_ROW_BYTES_F16)

                x_p, a_p = (
                    mX.iterator.toint() + r_f32,  # pyrefly: ignore[missing-attribute]
                    mA.iterator.toint() + r_f16,  # pyrefly: ignore[missing-attribute]
                )  # pyrefly: ignore[missing-attribute]
                x1_p = mX1.iterator.toint() + r_f32  # pyrefly: ignore[missing-attribute]
                s_p = mScale.iterator.toint()  # pyrefly: ignore[missing-attribute]
                for c in cutlass.range_constexpr(8):
                    off_f32 = Int64(c * 1024 + lane * 32)
                    off_f16 = Int64(c * 512 + lane * 16)
                    xu = _ld_v8_nc_ef(x_p + off_f32)
                    au = _ld_v4_nc_ef(a_p + off_f16)
                    su = _ld_v8_nc_keep(s_p + off_f32)
                    yu = []
                    for q in cutlass.range_constexpr(4):
                        yp = _fma2(
                            _unpack_f16x2(au[q]),
                            (_u32_to_f32(su[2 * q]), _u32_to_f32(su[2 * q + 1])),
                            (_u32_to_f32(xu[2 * q]), _u32_to_f32(xu[2 * q + 1])),
                        )
                        yu.append(_f32_to_u32(yp[0]))
                        yu.append(_f32_to_u32(yp[1]))
                    if cutlass.const_expr(self.x1_hint == "first"):
                        _st_v8_ef(x1_p + off_f32, yu)
                    else:
                        _st_v8_normal(x1_p + off_f32, yu)

    VaeScaleResAddFp32_1Warp._kernel.set_name_prefix(
        VaeScaleResAddFp32_1Warp.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class VaeScaleResRmsNormFp32Res2Warp:
        """256-bit 2-warp/row fused ``x1 = x + a * scale`` (FP32) + RMSNorm -> FP16 (D=2048).

        Uses 64 threads/row (2 warps, 4 rows/CTA = 256 threads, 32 B SMEM) so each thread holds
        only 32 FP32 values (half of 1-warp's 64) and issues full 256-bit ``ld/st.v8.u32`` on
        ALL six tensors (``x, a, scale, x1, weight, m``) with zero ``createpolicy`` overhead.
        """

        def __init__(self, m_hint: str = "normal"):
            self.m_hint = str(m_hint)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mX.shape[0]
            self._kernel(mX, mA, mScale, mW, mX1, mM, rows, eps).launch(
                grid=[(rows + 3) // 4, 1, 1],
                block=[256, 1, 1],
                min_blocks_per_mp=4,
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            eps: Float32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
            row_local = warp >> Int32(1)
            sub_warp = warp & Int32(1)
            tid_in_row = sub_warp * Int32(32) + lane
            row = bidx * Int32(4) + row_local

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            y_rmem = cute.make_rmem_tensor(32, Float32)

            ss = Float32(0.0)
            if row < rows:
                r_f32 = Int64(row) * Int64(_ROW_BYTES_F32)
                r_f16 = Int64(row) * Int64(_ROW_BYTES_F16)

                x_p, a_p = (
                    mX.iterator.toint() + r_f32,  # pyrefly: ignore[missing-attribute]
                    mA.iterator.toint() + r_f16,  # pyrefly: ignore[missing-attribute]
                )  # pyrefly: ignore[missing-attribute]
                x1_p = mX1.iterator.toint() + r_f32  # pyrefly: ignore[missing-attribute]
                s_p = mScale.iterator.toint()  # pyrefly: ignore[missing-attribute]
                s00 = Float32(0.0)
                s01 = Float32(0.0)
                s10 = Float32(0.0)
                s11 = Float32(0.0)
                for c in cutlass.range_constexpr(2):
                    off_f16 = Int64(c * 2048 + tid_in_row * 32)
                    off_f32 = Int64(c * 4096 + tid_in_row * 64)
                    au = _ld_v8_nc_ef(a_p + off_f16)
                    xu0 = _ld_v8_nc_ef(x_p + off_f32)
                    xu1 = _ld_v8_nc_ef(x_p + off_f32 + Int64(32))
                    su0 = _ld_v8_nc_keep(s_p + off_f32)
                    su1 = _ld_v8_nc_keep(s_p + off_f32 + Int64(32))
                    yu0 = []
                    for q in cutlass.range_constexpr(4):
                        yp = _fma2(
                            _unpack_f16x2(au[q]),
                            (_u32_to_f32(su0[2 * q]), _u32_to_f32(su0[2 * q + 1])),
                            (_u32_to_f32(xu0[2 * q]), _u32_to_f32(xu0[2 * q + 1])),
                        )
                        y_rmem[c * 16 + 2 * q] = yp[0]
                        y_rmem[c * 16 + 2 * q + 1] = yp[1]
                        yu0.append(_f32_to_u32(yp[0]))
                        yu0.append(_f32_to_u32(yp[1]))
                        if cutlass.const_expr(q % 2 == 0):
                            s00, s01 = _fma2(yp, yp, (s00, s01))
                        else:
                            s10, s11 = _fma2(yp, yp, (s10, s11))
                    _st_v8_ef(x1_p + off_f32, yu0)
                    yu1 = []
                    for q in cutlass.range_constexpr(4):
                        yp = _fma2(
                            _unpack_f16x2(au[4 + q]),
                            (_u32_to_f32(su1[2 * q]), _u32_to_f32(su1[2 * q + 1])),
                            (_u32_to_f32(xu1[2 * q]), _u32_to_f32(xu1[2 * q + 1])),
                        )
                        y_rmem[c * 16 + 8 + 2 * q] = yp[0]
                        y_rmem[c * 16 + 8 + 2 * q + 1] = yp[1]
                        yu1.append(_f32_to_u32(yp[0]))
                        yu1.append(_f32_to_u32(yp[1]))
                        if cutlass.const_expr(q % 2 == 0):
                            s00, s01 = _fma2(yp, yp, (s00, s01))
                        else:
                            s10, s11 = _fma2(yp, yp, (s10, s11))
                    _st_v8_ef(x1_p + off_f32 + Int64(32), yu1)
                ss = (s00 + s10) + (s01 + s11)

            ss = cute.arch.warp_reduction_sum(ss)
            if lane == 0:
                red[warp] = ss
            cute.arch.barrier()

            if row < rows:
                tot = red[row_local * Int32(2)] + red[row_local * Int32(2) + Int32(1)]
                rstd = cute.math.rsqrt(
                    tot * Float32(1.0 / VAE_RMSNORM_CUTE_DIM) + eps, fastmath=True
                )
                rs2 = (rstd, rstd)
                m_p = mM.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                    row
                ) * Int64(_ROW_BYTES_F16)
                w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
                for c2 in cutlass.range_constexpr(2):
                    off2_f16 = Int64(c2 * 2048 + tid_in_row * 32)
                    off2_f32 = Int64(c2 * 4096 + tid_in_row * 64)
                    wu0 = _ld_v8_nc_keep(w_p + off2_f32)
                    wu1 = _ld_v8_nc_keep(w_p + off2_f32 + Int64(32))
                    mv = []
                    for q2 in cutlass.range_constexpr(4):
                        t0 = _mul2((y_rmem[c2 * 16 + 2 * q2], y_rmem[c2 * 16 + 2 * q2 + 1]), rs2)
                        o0 = _mul2(t0, (_u32_to_f32(wu0[2 * q2]), _u32_to_f32(wu0[2 * q2 + 1])))
                        mv.append(_pack_f16x2(o0[0], o0[1]))
                    for q2 in cutlass.range_constexpr(4):
                        t1 = _mul2(
                            (y_rmem[c2 * 16 + 8 + 2 * q2], y_rmem[c2 * 16 + 8 + 2 * q2 + 1]), rs2
                        )
                        o1 = _mul2(t1, (_u32_to_f32(wu1[2 * q2]), _u32_to_f32(wu1[2 * q2 + 1])))
                        mv.append(_pack_f16x2(o1[0], o1[1]))
                    if cutlass.const_expr(self.m_hint == "first"):
                        _st_v8_ef(m_p + off2_f16, mv)
                    else:
                        _st_v8_normal(m_p + off2_f16, mv)

    VaeScaleResRmsNormFp32Res2Warp._kernel.set_name_prefix(
        VaeScaleResRmsNormFp32Res2Warp.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class VaeScaleResRmsNorm16bRes2Warp:
        """256-bit 2-warp/row fused ``x1 = x + a * scale`` (FP16 or BF16 residual) + RMSNorm -> FP16."""

        def __init__(self, res_dtype: str = "bf16", m_hint: str = "normal"):
            self.res_dtype = str(res_dtype)
            self.m_hint = str(m_hint)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mX.shape[0]
            self._kernel(mX, mA, mScale, mW, mX1, mM, rows, eps).launch(
                grid=[(rows + 3) // 4, 1, 1],
                block=[256, 1, 1],
                min_blocks_per_mp=4,
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            eps: Float32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
            row_local = warp >> Int32(1)
            sub_warp = warp & Int32(1)
            tid_in_row = sub_warp * Int32(32) + lane
            row = bidx * Int32(4) + row_local

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            y_rmem = cute.make_rmem_tensor(32, Float32)

            ss = Float32(0.0)
            if row < rows:
                r_16 = Int64(row) * Int64(_ROW_BYTES_F16)
                x_p, a_p = (
                    mX.iterator.toint() + r_16,  # pyrefly: ignore[missing-attribute]
                    mA.iterator.toint() + r_16,  # pyrefly: ignore[missing-attribute]
                )
                x1_p = mX1.iterator.toint() + r_16  # pyrefly: ignore[missing-attribute]
                s_p = mScale.iterator.toint()  # pyrefly: ignore[missing-attribute]
                s00 = Float32(0.0)
                s01 = Float32(0.0)
                s10 = Float32(0.0)
                s11 = Float32(0.0)
                for c in cutlass.range_constexpr(2):
                    off_16 = Int64(c * 2048 + tid_in_row * 32)
                    off_32 = Int64(c * 4096 + tid_in_row * 64)
                    xu = _ld_v8_nc_ef(x_p + off_16)
                    au = _ld_v8_nc_ef(a_p + off_16)
                    su0 = _ld_v8_nc_keep(s_p + off_32)
                    su1 = _ld_v8_nc_keep(s_p + off_32 + Int64(32))
                    x1_pack = []
                    for q in cutlass.range_constexpr(4):
                        if cutlass.const_expr(self.res_dtype == "bf16"):
                            xv = _unpack_bf16x2(xu[q])
                        else:
                            xv = _unpack_f16x2(xu[q])
                        yp = _mul_add_rn2(
                            _unpack_f16x2(au[q]),
                            (_u32_to_f32(su0[2 * q]), _u32_to_f32(su0[2 * q + 1])),
                            xv,
                        )
                        y_rmem[c * 16 + 2 * q] = yp[0]
                        y_rmem[c * 16 + 2 * q + 1] = yp[1]
                        if cutlass.const_expr(self.res_dtype == "bf16"):
                            x1_pack.append(_pack_bf16x2(yp[0], yp[1]))
                        else:
                            x1_pack.append(_pack_f16x2(yp[0], yp[1]))
                        if cutlass.const_expr(q % 2 == 0):
                            s00, s01 = _fma2(yp, yp, (s00, s01))
                        else:
                            s10, s11 = _fma2(yp, yp, (s10, s11))
                    for q in cutlass.range_constexpr(4):
                        if cutlass.const_expr(self.res_dtype == "bf16"):
                            xv = _unpack_bf16x2(xu[4 + q])
                        else:
                            xv = _unpack_f16x2(xu[4 + q])
                        yp = _mul_add_rn2(
                            _unpack_f16x2(au[4 + q]),
                            (_u32_to_f32(su1[2 * q]), _u32_to_f32(su1[2 * q + 1])),
                            xv,
                        )
                        y_rmem[c * 16 + 8 + 2 * q] = yp[0]
                        y_rmem[c * 16 + 8 + 2 * q + 1] = yp[1]
                        if cutlass.const_expr(self.res_dtype == "bf16"):
                            x1_pack.append(_pack_bf16x2(yp[0], yp[1]))
                        else:
                            x1_pack.append(_pack_f16x2(yp[0], yp[1]))
                        if cutlass.const_expr(q % 2 == 0):
                            s00, s01 = _fma2(yp, yp, (s00, s01))
                        else:
                            s10, s11 = _fma2(yp, yp, (s10, s11))
                    _st_v8_ef(x1_p + off_16, x1_pack)
                ss = (s00 + s10) + (s01 + s11)

            ss = cute.arch.warp_reduction_sum(ss)
            if lane == 0:
                red[warp] = ss
            cute.arch.barrier()

            if row < rows:
                tot = red[row_local * Int32(2)] + red[row_local * Int32(2) + Int32(1)]
                rstd = cute.math.rsqrt(
                    tot * Float32(1.0 / VAE_RMSNORM_CUTE_DIM) + eps, fastmath=True
                )
                rs2 = (rstd, rstd)
                m_p = mM.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                    row
                ) * Int64(_ROW_BYTES_F16)
                w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
                for c2 in cutlass.range_constexpr(2):
                    off2_16 = Int64(c2 * 2048 + tid_in_row * 32)
                    off2_32 = Int64(c2 * 4096 + tid_in_row * 64)
                    wu0 = _ld_v8_nc_keep(w_p + off2_32)
                    wu1 = _ld_v8_nc_keep(w_p + off2_32 + Int64(32))
                    mv = []
                    for q2 in cutlass.range_constexpr(4):
                        t0 = _mul2((y_rmem[c2 * 16 + 2 * q2], y_rmem[c2 * 16 + 2 * q2 + 1]), rs2)
                        o0 = _mul2(t0, (_u32_to_f32(wu0[2 * q2]), _u32_to_f32(wu0[2 * q2 + 1])))
                        mv.append(_pack_f16x2(o0[0], o0[1]))
                    for q2 in cutlass.range_constexpr(4):
                        t1 = _mul2(
                            (y_rmem[c2 * 16 + 8 + 2 * q2], y_rmem[c2 * 16 + 8 + 2 * q2 + 1]), rs2
                        )
                        o1 = _mul2(t1, (_u32_to_f32(wu1[2 * q2]), _u32_to_f32(wu1[2 * q2 + 1])))
                        mv.append(_pack_f16x2(o1[0], o1[1]))
                    if cutlass.const_expr(self.m_hint == "first"):
                        _st_v8_ef(m_p + off2_16, mv)
                    else:
                        _st_v8_normal(m_p + off2_16, mv)

    VaeScaleResRmsNorm16bRes2Warp._kernel.set_name_prefix(
        VaeScaleResRmsNorm16bRes2Warp.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class VaeRmsNorm2Warp:
        """256-bit 2-warp/row single-pass FP32/BF16 -> FP16 RMSNorm (Block-0, D=2048)."""

        def __init__(self, in_dtype: str = "fp32", m_hint: str = "normal"):
            self.in_dtype = str(in_dtype)
            self.m_hint = str(m_hint)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mM: cute.Tensor,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mX.shape[0]
            self._kernel(mX, mW, mM, rows, eps).launch(
                grid=[(rows + 3) // 4, 1, 1],
                block=[256, 1, 1],
                min_blocks_per_mp=4,
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            eps: Float32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
            row_local = warp >> Int32(1)
            sub_warp = warp & Int32(1)
            tid_in_row = sub_warp * Int32(32) + lane
            row = bidx * Int32(4) + row_local

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            y_rmem = cute.make_rmem_tensor(32, Float32)

            ss = Float32(0.0)
            if row < rows:
                s00 = Float32(0.0)
                s01 = Float32(0.0)
                s10 = Float32(0.0)
                s11 = Float32(0.0)
                if cutlass.const_expr(self.in_dtype == "fp32"):
                    x_p = mX.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                        row
                    ) * Int64(_ROW_BYTES_F32)
                    for c in cutlass.range_constexpr(2):
                        off_32 = Int64(c * 4096 + tid_in_row * 64)
                        xu0 = _ld_v8_nc_ef(x_p + off_32)
                        xu1 = _ld_v8_nc_ef(x_p + off_32 + Int64(32))
                        for q in cutlass.range_constexpr(4):
                            yp = (_u32_to_f32(xu0[2 * q]), _u32_to_f32(xu0[2 * q + 1]))
                            y_rmem[c * 16 + 2 * q] = yp[0]
                            y_rmem[c * 16 + 2 * q + 1] = yp[1]
                            if cutlass.const_expr(q % 2 == 0):
                                s00, s01 = _fma2(yp, yp, (s00, s01))
                            else:
                                s10, s11 = _fma2(yp, yp, (s10, s11))
                        for q in cutlass.range_constexpr(4):
                            yp = (_u32_to_f32(xu1[2 * q]), _u32_to_f32(xu1[2 * q + 1]))
                            y_rmem[c * 16 + 8 + 2 * q] = yp[0]
                            y_rmem[c * 16 + 8 + 2 * q + 1] = yp[1]
                            if cutlass.const_expr(q % 2 == 0):
                                s00, s01 = _fma2(yp, yp, (s00, s01))
                            else:
                                s10, s11 = _fma2(yp, yp, (s10, s11))
                else:
                    x_p = mX.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                        row
                    ) * Int64(_ROW_BYTES_F16)
                    for c in cutlass.range_constexpr(2):
                        off_16 = Int64(c * 2048 + tid_in_row * 32)
                        xu = _ld_v8_nc_ef(x_p + off_16)
                        for q in cutlass.range_constexpr(8):
                            if cutlass.const_expr(self.in_dtype == "bf16"):
                                yp = _unpack_bf16x2(xu[q])
                            else:
                                yp = _unpack_f16x2(xu[q])
                            y_rmem[c * 16 + 2 * q] = yp[0]
                            y_rmem[c * 16 + 2 * q + 1] = yp[1]
                            if cutlass.const_expr(q % 2 == 0):
                                s00, s01 = _fma2(yp, yp, (s00, s01))
                            else:
                                s10, s11 = _fma2(yp, yp, (s10, s11))
                ss = (s00 + s10) + (s01 + s11)

            ss = cute.arch.warp_reduction_sum(ss)
            if lane == 0:
                red[warp] = ss
            cute.arch.barrier()

            if row < rows:
                tot = red[row_local * Int32(2)] + red[row_local * Int32(2) + Int32(1)]
                rstd = cute.math.rsqrt(
                    tot * Float32(1.0 / VAE_RMSNORM_CUTE_DIM) + eps, fastmath=True
                )
                rs2 = (rstd, rstd)
                m_p = mM.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                    row
                ) * Int64(_ROW_BYTES_F16)
                w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
                for c2 in cutlass.range_constexpr(2):
                    off2_16 = Int64(c2 * 2048 + tid_in_row * 32)
                    off2_32 = Int64(c2 * 4096 + tid_in_row * 64)
                    wu0 = _ld_v8_nc_keep(w_p + off2_32)
                    wu1 = _ld_v8_nc_keep(w_p + off2_32 + Int64(32))
                    mv = []
                    for q2 in cutlass.range_constexpr(4):
                        t0 = _mul2((y_rmem[c2 * 16 + 2 * q2], y_rmem[c2 * 16 + 2 * q2 + 1]), rs2)
                        o0 = _mul2(t0, (_u32_to_f32(wu0[2 * q2]), _u32_to_f32(wu0[2 * q2 + 1])))
                        mv.append(_pack_f16x2(o0[0], o0[1]))
                    for q2 in cutlass.range_constexpr(4):
                        t1 = _mul2(
                            (y_rmem[c2 * 16 + 8 + 2 * q2], y_rmem[c2 * 16 + 8 + 2 * q2 + 1]), rs2
                        )
                        o1 = _mul2(t1, (_u32_to_f32(wu1[2 * q2]), _u32_to_f32(wu1[2 * q2 + 1])))
                        mv.append(_pack_f16x2(o1[0], o1[1]))
                    if cutlass.const_expr(self.m_hint == "first"):
                        _st_v8_ef(m_p + off2_16, mv)
                    else:
                        _st_v8_normal(m_p + off2_16, mv)

    VaeRmsNorm2Warp._kernel.set_name_prefix(
        VaeRmsNorm2Warp.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class VaePrologueCatRmsNorm2Warp:
        """Fused Block-0 decoder prologue: ``cat([proj_in, reg_tokens, cls_zero], dim=1)`` + RMSNorm.

        Eliminates the full-tensor FP32 ``torch.cat`` copy (~0.74 ms) + Block-0 standalone RMSNorm
        (~0.15 ms) in a single 256-bit 2-warp pass.
        """

        def __init__(self, in_dtype: str = "fp16", out_res_dtype: str = "fp32"):
            self.in_dtype = str(in_dtype)
            self.out_res_dtype = str(out_res_dtype)

        @cute.jit
        def __call__(
            self,
            mIn: cute.Tensor,
            mReg: cute.Tensor,
            mW: cute.Tensor,
            mX: cute.Tensor,
            mM: cute.Tensor,
            num_patches: Int32,
            num_reg: Int32,
            total_tokens: Int32,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            rows = mX.shape[0]
            self._kernel(
                mIn, mReg, mW, mX, mM, rows, num_patches, num_reg, total_tokens, eps
            ).launch(
                grid=[(rows + 3) // 4, 1, 1],
                block=[256, 1, 1],
                min_blocks_per_mp=4,
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mIn: cute.Tensor,
            mReg: cute.Tensor,
            mW: cute.Tensor,
            mX: cute.Tensor,
            mM: cute.Tensor,
            rows: Int32,
            num_patches: Int32,
            num_reg: Int32,
            total_tokens: Int32,
            eps: Float32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
            row_local = warp >> Int32(1)
            sub_warp = warp & Int32(1)
            tid_in_row = sub_warp * Int32(32) + lane
            row = bidx * Int32(4) + row_local

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            y_rmem = cute.make_rmem_tensor(32, Float32)
            y_rmem.fill(Float32(0.0))

            ss = Float32(0.0)
            if row < rows:
                b = row // total_tokens
                t = row % total_tokens
                if t < num_patches:
                    in_row = b * num_patches + t
                    if cutlass.const_expr(self.in_dtype == "fp16"):
                        in_p = mIn.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                            in_row
                        ) * Int64(  # pyrefly: ignore[missing-attribute]
                            _ROW_BYTES_F16
                        )  # pyrefly: ignore[missing-attribute]
                        for cp in cutlass.range_constexpr(2):
                            off_p16 = Int64(cp * 2048 + tid_in_row * 32)
                            vu = _ld_v8_nc_ef(in_p + off_p16)
                            for qp in cutlass.range_constexpr(8):
                                ypp = _unpack_f16x2(vu[qp])
                                y_rmem[cp * 16 + 2 * qp] = ypp[0]
                                y_rmem[cp * 16 + 2 * qp + 1] = ypp[1]
                    else:
                        in_p = mIn.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                            in_row
                        ) * Int64(  # pyrefly: ignore[missing-attribute]
                            _ROW_BYTES_F32
                        )  # pyrefly: ignore[missing-attribute]
                        for cp in cutlass.range_constexpr(2):
                            off_p32 = Int64(cp * 4096 + tid_in_row * 64)
                            vu0 = _ld_v8_nc_ef(in_p + off_p32)
                            vu1 = _ld_v8_nc_ef(in_p + off_p32 + Int64(32))
                            for qp in cutlass.range_constexpr(8):
                                y_rmem[cp * 16 + qp] = _u32_to_f32(vu0[qp])
                                y_rmem[cp * 16 + 8 + qp] = _u32_to_f32(vu1[qp])
                elif t < num_patches + num_reg:
                    reg_p = mReg.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                        t - num_patches
                    ) * Int64(  # pyrefly: ignore[missing-attribute]
                        _ROW_BYTES_F32
                    )  # pyrefly: ignore[missing-attribute]
                    for cr in cutlass.range_constexpr(2):
                        off_r32 = Int64(cr * 4096 + tid_in_row * 64)
                        ru0 = _ld_v8_nc_keep(reg_p + off_r32)
                        ru1 = _ld_v8_nc_keep(reg_p + off_r32 + Int64(32))
                        for qr in cutlass.range_constexpr(8):
                            y_rmem[cr * 16 + qr] = _u32_to_f32(ru0[qr])
                            y_rmem[cr * 16 + 8 + qr] = _u32_to_f32(ru1[qr])

                s00 = Float32(0.0)
                s01 = Float32(0.0)
                s10 = Float32(0.0)
                s11 = Float32(0.0)
                if cutlass.const_expr(self.out_res_dtype == "fp32"):
                    x_p = mX.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                        row
                    ) * Int64(_ROW_BYTES_F32)
                    for c in cutlass.range_constexpr(2):
                        off_32 = Int64(c * 4096 + tid_in_row * 64)
                        yu0 = []
                        yu1 = []
                        for q in cutlass.range_constexpr(8):
                            yu0.append(_f32_to_u32(y_rmem[c * 16 + q]))
                            yu1.append(_f32_to_u32(y_rmem[c * 16 + 8 + q]))
                        _st_v8_ef(x_p + off_32, yu0)
                        _st_v8_ef(x_p + off_32 + Int64(32), yu1)
                        for q in cutlass.range_constexpr(8):
                            yp = (y_rmem[c * 16 + 2 * q], y_rmem[c * 16 + 2 * q + 1])
                            if cutlass.const_expr(q % 2 == 0):
                                s00, s01 = _fma2(yp, yp, (s00, s01))
                            else:
                                s10, s11 = _fma2(yp, yp, (s10, s11))
                else:
                    x_p = mX.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                        row
                    ) * Int64(_ROW_BYTES_F16)
                    for c in cutlass.range_constexpr(2):
                        off_16 = Int64(c * 2048 + tid_in_row * 32)
                        x_pack = []
                        for q in cutlass.range_constexpr(8):
                            yp_raw = (y_rmem[c * 16 + 2 * q], y_rmem[c * 16 + 2 * q + 1])
                            if cutlass.const_expr(self.out_res_dtype == "bf16"):
                                pk = _pack_bf16x2(yp_raw[0], yp_raw[1])
                                x_pack.append(pk)
                                yp = _unpack_bf16x2(pk)
                            else:
                                pk = _pack_f16x2(yp_raw[0], yp_raw[1])
                                x_pack.append(pk)
                                yp = _unpack_f16x2(pk)
                            y_rmem[c * 16 + 2 * q] = yp[0]
                            y_rmem[c * 16 + 2 * q + 1] = yp[1]
                            if cutlass.const_expr(q % 2 == 0):
                                s00, s01 = _fma2(yp, yp, (s00, s01))
                            else:
                                s10, s11 = _fma2(yp, yp, (s10, s11))
                        _st_v8_ef(x_p + off_16, x_pack)
                ss = (s00 + s10) + (s01 + s11)

            ss = cute.arch.warp_reduction_sum(ss)
            if lane == 0:
                red[warp] = ss
            cute.arch.barrier()

            if row < rows:
                tot = red[row_local * Int32(2)] + red[row_local * Int32(2) + Int32(1)]
                rstd = cute.math.rsqrt(
                    tot * Float32(1.0 / VAE_RMSNORM_CUTE_DIM) + eps, fastmath=True
                )
                rs2 = (rstd, rstd)
                m_p = mM.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                    row
                ) * Int64(_ROW_BYTES_F16)
                w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
                for c2 in cutlass.range_constexpr(2):
                    off2_16 = Int64(c2 * 2048 + tid_in_row * 32)
                    off2_32 = Int64(c2 * 4096 + tid_in_row * 64)
                    wu0 = _ld_v8_nc_keep(w_p + off2_32)
                    wu1 = _ld_v8_nc_keep(w_p + off2_32 + Int64(32))
                    mv = []
                    for q2 in cutlass.range_constexpr(4):
                        t0 = _mul2((y_rmem[c2 * 16 + 2 * q2], y_rmem[c2 * 16 + 2 * q2 + 1]), rs2)
                        o0 = _mul2(t0, (_u32_to_f32(wu0[2 * q2]), _u32_to_f32(wu0[2 * q2 + 1])))
                        mv.append(_pack_f16x2(o0[0], o0[1]))
                    for q2 in cutlass.range_constexpr(4):
                        t1 = _mul2(
                            (y_rmem[c2 * 16 + 8 + 2 * q2], y_rmem[c2 * 16 + 8 + 2 * q2 + 1]), rs2
                        )
                        o1 = _mul2(t1, (_u32_to_f32(wu1[2 * q2]), _u32_to_f32(wu1[2 * q2 + 1])))
                        mv.append(_pack_f16x2(o1[0], o1[1]))
                    _st_v8_normal(m_p + off2_16, mv)

    VaePrologueCatRmsNorm2Warp._kernel.set_name_prefix(
        VaePrologueCatRmsNorm2Warp.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class VaeScaleResLayerNormFp16_2Warp:
        """Fused Block-35 epilogue: ``x[:, :N] + a[:, :N] * scale`` + LayerNorm -> FP16 ``[B, N, D]``.

        Eliminates ``VaeScaleResAddFp32`` (~0.25 ms), ``nn.LayerNorm`` (~0.47 ms), autocast
        FP32->FP16 conversion before ``proj_out``, and the trailing register/CLS token slice.
        Uses exact two-pass register mean/variance (``(y - mu)^2``) for zero cancellation drift.
        """

        def __init__(self, res_dtype: str = "fp32", has_affine: bool = False):
            self.res_dtype = str(res_dtype)
            self.has_affine = bool(has_affine)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mB: cute.Tensor,
            mOut: cute.Tensor,
            num_patches: Int32,
            total_tokens: Int32,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            out_rows = mOut.shape[0]
            self._kernel(
                mX, mA, mScale, mW, mB, mOut, out_rows, num_patches, total_tokens, eps
            ).launch(
                grid=[(out_rows + 3) // 4, 1, 1],
                block=[256, 1, 1],
                min_blocks_per_mp=4,
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mB: cute.Tensor,
            mOut: cute.Tensor,
            out_rows: Int32,
            num_patches: Int32,
            total_tokens: Int32,
            eps: Float32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
            row_local = warp >> Int32(1)
            sub_warp = warp & Int32(1)
            tid_in_row = sub_warp * Int32(32) + lane
            out_row = bidx * Int32(4) + row_local

            smem = cutlass.utils.SmemAllocator()
            red_sum = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            red_var = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            y_rmem = cute.make_rmem_tensor(32, Float32)

            local_sum = Float32(0.0)
            if out_row < out_rows:
                b = out_row // num_patches
                t = out_row % num_patches
                in_row = b * total_tokens + t
                a_p = mA.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                    in_row
                ) * Int64(_ROW_BYTES_F16)
                s_p = mScale.iterator.toint()  # pyrefly: ignore[missing-attribute]
                m0 = Float32(0.0)
                m1 = Float32(0.0)
                if cutlass.const_expr(self.res_dtype == "fp32"):
                    x_p = mX.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                        in_row
                    ) * Int64(  # pyrefly: ignore[missing-attribute]
                        _ROW_BYTES_F32
                    )  # pyrefly: ignore[missing-attribute]
                    for c in cutlass.range_constexpr(2):
                        off_16 = Int64(c * 2048 + tid_in_row * 32)
                        off_32 = Int64(c * 4096 + tid_in_row * 64)
                        au = _ld_v8_nc_ef(a_p + off_16)
                        xu0 = _ld_v8_nc_ef(x_p + off_32)
                        xu1 = _ld_v8_nc_ef(x_p + off_32 + Int64(32))
                        su0 = _ld_v8_nc_keep(s_p + off_32)
                        su1 = _ld_v8_nc_keep(s_p + off_32 + Int64(32))
                        for q in cutlass.range_constexpr(4):
                            yp = _fma2(
                                _unpack_f16x2(au[q]),
                                (_u32_to_f32(su0[2 * q]), _u32_to_f32(su0[2 * q + 1])),
                                (_u32_to_f32(xu0[2 * q]), _u32_to_f32(xu0[2 * q + 1])),
                            )
                            y_rmem[c * 16 + 2 * q] = yp[0]
                            y_rmem[c * 16 + 2 * q + 1] = yp[1]
                            m0, m1 = _add2((m0, m1), yp)
                        for q in cutlass.range_constexpr(4):
                            yp = _fma2(
                                _unpack_f16x2(au[4 + q]),
                                (_u32_to_f32(su1[2 * q]), _u32_to_f32(su1[2 * q + 1])),
                                (_u32_to_f32(xu1[2 * q]), _u32_to_f32(xu1[2 * q + 1])),
                            )
                            y_rmem[c * 16 + 8 + 2 * q] = yp[0]
                            y_rmem[c * 16 + 8 + 2 * q + 1] = yp[1]
                            m0, m1 = _add2((m0, m1), yp)
                else:
                    x_p = mX.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                        in_row
                    ) * Int64(  # pyrefly: ignore[missing-attribute]
                        _ROW_BYTES_F16
                    )  # pyrefly: ignore[missing-attribute]
                    for c in cutlass.range_constexpr(2):
                        off_16 = Int64(c * 2048 + tid_in_row * 32)
                        off_32 = Int64(c * 4096 + tid_in_row * 64)
                        au = _ld_v8_nc_ef(a_p + off_16)
                        xu = _ld_v8_nc_ef(x_p + off_16)
                        su0 = _ld_v8_nc_keep(s_p + off_32)
                        su1 = _ld_v8_nc_keep(s_p + off_32 + Int64(32))
                        for q in cutlass.range_constexpr(4):
                            if cutlass.const_expr(self.res_dtype == "bf16"):
                                xv = _unpack_bf16x2(xu[q])
                            else:
                                xv = _unpack_f16x2(xu[q])
                            yp = _fma2(
                                _unpack_f16x2(au[q]),
                                (_u32_to_f32(su0[2 * q]), _u32_to_f32(su0[2 * q + 1])),
                                xv,
                            )
                            y_rmem[c * 16 + 2 * q] = yp[0]
                            y_rmem[c * 16 + 2 * q + 1] = yp[1]
                            m0, m1 = _add2((m0, m1), yp)
                        for q in cutlass.range_constexpr(4):
                            if cutlass.const_expr(self.res_dtype == "bf16"):
                                xv = _unpack_bf16x2(xu[4 + q])
                            else:
                                xv = _unpack_f16x2(xu[4 + q])
                            yp = _fma2(
                                _unpack_f16x2(au[4 + q]),
                                (_u32_to_f32(su1[2 * q]), _u32_to_f32(su1[2 * q + 1])),
                                xv,
                            )
                            y_rmem[c * 16 + 8 + 2 * q] = yp[0]
                            y_rmem[c * 16 + 8 + 2 * q + 1] = yp[1]
                            m0, m1 = _add2((m0, m1), yp)
                local_sum = m0 + m1

            local_sum = cute.arch.warp_reduction_sum(local_sum)
            if lane == 0:
                red_sum[warp] = local_sum
            cute.arch.barrier()

            local_var = Float32(0.0)
            if out_row < out_rows:
                mu = (
                    red_sum[row_local * Int32(2)] + red_sum[row_local * Int32(2) + Int32(1)]
                ) * Float32(1.0 / VAE_RMSNORM_CUTE_DIM)
                mu2 = (mu, mu)
                v00 = Float32(0.0)
                v01 = Float32(0.0)
                v10 = Float32(0.0)
                v11 = Float32(0.0)
                for cv in cutlass.range_constexpr(2):
                    for qv in cutlass.range_constexpr(8):
                        dp = _sub2((y_rmem[cv * 16 + 2 * qv], y_rmem[cv * 16 + 2 * qv + 1]), mu2)
                        y_rmem[cv * 16 + 2 * qv] = dp[0]
                        y_rmem[cv * 16 + 2 * qv + 1] = dp[1]
                        if cutlass.const_expr(qv % 2 == 0):
                            v00, v01 = _fma2(dp, dp, (v00, v01))
                        else:
                            v10, v11 = _fma2(dp, dp, (v10, v11))
                local_var = (v00 + v10) + (v01 + v11)

            local_var = cute.arch.warp_reduction_sum(local_var)
            if lane == 0:
                red_var[warp] = local_var
            cute.arch.barrier()

            if out_row < out_rows:
                var = (
                    red_var[row_local * Int32(2)] + red_var[row_local * Int32(2) + Int32(1)]
                ) * Float32(1.0 / VAE_RMSNORM_CUTE_DIM)
                rstd = cute.math.rsqrt(var + eps, fastmath=True)
                rs2 = (rstd, rstd)

                o_p = mOut.iterator.toint() + Int64(  # pyrefly: ignore[missing-attribute]
                    out_row
                ) * Int64(  # pyrefly: ignore[missing-attribute]
                    _ROW_BYTES_F16
                )  # pyrefly: ignore[missing-attribute]
                w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
                b_p = mB.iterator.toint()  # pyrefly: ignore[missing-attribute]
                for c2 in cutlass.range_constexpr(2):
                    off2_16 = Int64(c2 * 2048 + tid_in_row * 32)
                    off2_32 = Int64(c2 * 4096 + tid_in_row * 64)
                    mv = []
                    if cutlass.const_expr(self.has_affine):
                        wu0 = _ld_v8_nc_keep(w_p + off2_32)
                        wu1 = _ld_v8_nc_keep(w_p + off2_32 + Int64(32))
                        bu0 = _ld_v8_nc_keep(b_p + off2_32)
                        bu1 = _ld_v8_nc_keep(b_p + off2_32 + Int64(32))
                        for q2 in cutlass.range_constexpr(4):
                            t0 = _mul2(
                                (y_rmem[c2 * 16 + 2 * q2], y_rmem[c2 * 16 + 2 * q2 + 1]), rs2
                            )
                            o0 = _fma2(
                                t0,
                                (_u32_to_f32(wu0[2 * q2]), _u32_to_f32(wu0[2 * q2 + 1])),
                                (_u32_to_f32(bu0[2 * q2]), _u32_to_f32(bu0[2 * q2 + 1])),
                            )
                            mv.append(_pack_f16x2(o0[0], o0[1]))
                        for q2 in cutlass.range_constexpr(4):
                            t1 = _mul2(
                                (y_rmem[c2 * 16 + 8 + 2 * q2], y_rmem[c2 * 16 + 8 + 2 * q2 + 1]),
                                rs2,
                            )
                            o1 = _fma2(
                                t1,
                                (_u32_to_f32(wu1[2 * q2]), _u32_to_f32(wu1[2 * q2 + 1])),
                                (_u32_to_f32(bu1[2 * q2]), _u32_to_f32(bu1[2 * q2 + 1])),
                            )
                            mv.append(_pack_f16x2(o1[0], o1[1]))
                    else:
                        for q2 in cutlass.range_constexpr(8):
                            o0 = _mul2(
                                (y_rmem[c2 * 16 + 2 * q2], y_rmem[c2 * 16 + 2 * q2 + 1]), rs2
                            )
                            mv.append(_pack_f16x2(o0[0], o0[1]))
                    _st_v8_normal(o_p + off2_16, mv)

    VaeScaleResLayerNormFp16_2Warp._kernel.set_name_prefix(
        VaeScaleResLayerNormFp16_2Warp.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class VaeUnpatchifyFp16_256b:
        """Destination-coalesced 256-bit CuTe-DSL unpatchify + optional kept-frame slice.

        Replaces ``view(B, F, H, W, C, pt, ph, pw=16).permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()``
        and optional ``[:, :, t_start:t_start+t_count]`` with full 32-byte ``ld/st.v8.u32`` vectors.
        """

        @cute.jit
        def __call__(
            self,
            mSrc: cute.Tensor,
            mDst: cute.Tensor,
            num_frames: Int32,
            height: Int32,
            width: Int32,
            out_channels: Int32,
            patch_t: Int32,
            patch_h: Int32,
            t_start: Int32,
            t_count: Int32,
            stream: cuda.CUstream,
        ):
            n_vec = mDst.shape[0]
            self._kernel(
                mSrc,
                mDst,
                n_vec,
                num_frames,
                height,
                width,
                out_channels,
                patch_t,
                patch_h,
                t_start,
                t_count,
            ).launch(
                grid=[(n_vec + 255) // 256, 1, 1],
                block=[256, 1, 1],
                preferred_smem_carveout=0,
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mSrc: cute.Tensor,
            mDst: cute.Tensor,
            n_vec: Int32,
            num_frames: Int32,
            height: Int32,
            width: Int32,
            out_channels: Int32,
            patch_t: Int32,
            patch_h: Int32,
            t_start: Int32,
            t_count: Int32,
        ):
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            vec_idx = bidx * Int32(256) + tidx
            if vec_idx < n_vec:
                w = vec_idx % width
                rem = vec_idx // width
                hi = rem % patch_h
                rem = rem // patch_h
                h = rem % height
                rem = rem // height
                t_out = rem % t_count
                rem = rem // t_count
                c = rem % out_channels
                b = rem // out_channels

                t_raw = t_start + t_out
                f = t_raw // patch_t
                ti = t_raw % patch_t

                src_vec = (
                    ((((b * num_frames + f) * height + h) * width + w) * out_channels + c) * patch_t
                    + ti
                ) * patch_h + hi

                v = _ld_v8_nc_ef(
                    mSrc.iterator.toint()  # pyrefly: ignore[missing-attribute]
                    + Int64(src_vec) * Int64(32)  # pyrefly: ignore[missing-attribute]
                )  # pyrefly: ignore[missing-attribute]

                _st_v8_normal(
                    mDst.iterator.toint()  # pyrefly: ignore[missing-attribute]
                    + Int64(vec_idx) * Int64(32),  # pyrefly: ignore[missing-attribute]
                    v,
                )  # pyrefly: ignore[missing-attribute]

    VaeUnpatchifyFp16_256b._kernel.set_name_prefix(
        VaeUnpatchifyFp16_256b.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


_COMPILED_SCALE_RES_RMSNORM: dict[tuple[int, str, str], Any] = {}
_COMPILED_RMSNORM: dict[tuple[int, str, str], Any] = {}
_COMPILED_SCALE_RES_ADD: dict[int, Any] = {}
_COMPILED_PROLOGUE: dict[tuple[int, str, str], Any] = {}
_COMPILED_EPILOGUE_LN: dict[tuple[int, str, bool], Any] = {}
_COMPILED_UNPATCHIFY: dict[int, Any] = {}
_SM_IS_SM100_PLUS: bool | None = None


def _resolve_rmsnorm_impl(impl: str | None = None) -> str:
    raw = impl if impl is not None else os.environ.get(_RMSNORM_IMPL_ENV, "2warp")
    norm = str(raw).strip().lower()
    if norm in ("1warp", "1-warp", "r2", "stock"):
        return "1warp"
    return "2warp"


def vae_rmsnorm_cute_available() -> bool:
    """Return whether the SM100+ CuTe-DSL 256-bit Video VAE RMSNorm/Epilogue kernels are available."""
    global _SM_IS_SM100_PLUS
    if not _CUTE_DSL_AVAILABLE:
        return False
    if _SM_IS_SM100_PLUS is None:
        _SM_IS_SM100_PLUS = bool(torch.cuda.is_available() and get_sm_version() >= 100)
    return _SM_IS_SM100_PLUS


def cleanup_vae_rmsnorm_cute_caches() -> None:
    """Release compiled CuTe-DSL Video VAE RMSNorm / prologue / epilogue / unpatchify executables."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        devs = (
            {k[0] for k in _COMPILED_SCALE_RES_RMSNORM}
            | {k[0] for k in _COMPILED_RMSNORM}
            | set(_COMPILED_SCALE_RES_ADD.keys())
            | {k[0] for k in _COMPILED_PROLOGUE}
            | {k[0] for k in _COMPILED_EPILOGUE_LN}
            | set(_COMPILED_UNPATCHIFY.keys())
        )
        for dev_idx in devs:
            torch.cuda.current_stream(dev_idx).synchronize()
    _COMPILED_SCALE_RES_RMSNORM.clear()
    _COMPILED_RMSNORM.clear()
    _COMPILED_SCALE_RES_ADD.clear()
    _COMPILED_PROLOGUE.clear()
    _COMPILED_EPILOGUE_LN.clear()
    _COMPILED_UNPATCHIFY.clear()


def _ensure_aligned_32(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 31) != 0:
        tensor = tensor.clone(memory_format=torch.contiguous_format)
    return tensor


def _dtype_to_key(dtype: torch.dtype) -> str:
    if dtype == torch.float32:
        return "fp32"
    if dtype == torch.bfloat16:
        return "bf16"
    return "fp16"


def _key_to_cute_dtype(key: str):
    if key == "fp32":
        return _F32
    if key == "bf16":
        return _BF16
    return _F16


def _get_compiled_scale_res_rmsnorm(dev_idx: int, res_dtype: str, impl: str | None = None):
    eff_impl = _resolve_rmsnorm_impl(impl)
    # BF16 residual is only implemented in the 2-warp kernel.
    if res_dtype == "bf16":
        eff_impl = "2warp"
    key = (int(dev_idx), str(res_dtype), eff_impl)
    fn = _COMPILED_SCALE_RES_RMSNORM.get(key)
    if fn is None:
        with torch.cuda.device(dev_idx):
            res_cute = _key_to_cute_dtype(res_dtype)
            if eff_impl == "1warp":
                op = (
                    VaeScaleResRmsNormFp32Res1Warp(m_hint="normal")
                    if res_dtype == "fp32"
                    else VaeScaleResRmsNormFp16Res1Warp(m_hint="normal")
                )
            else:
                op = (
                    VaeScaleResRmsNormFp32Res2Warp(m_hint="normal")
                    if res_dtype == "fp32"
                    else VaeScaleResRmsNorm16bRes2Warp(res_dtype=res_dtype, m_hint="normal")
                )
            s_sym = cute.sym_int()
            fn = cute.compile(
                op,
                make_fake_compact_tensor(
                    res_cute, (s_sym, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F16, (s_sym, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F32, (VAE_RMSNORM_CUTE_DIM,), stride_order=(0,), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F32, (VAE_RMSNORM_CUTE_DIM,), stride_order=(0,), assumed_align=32
                ),
                make_fake_compact_tensor(
                    res_cute, (s_sym, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F16, (s_sym, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _COMPILED_SCALE_RES_RMSNORM[key] = fn
            logger.info(
                f"H3VaeRmsNormCute[dev={dev_idx}]: compiled scale_res_rmsnorm {eff_impl} "
                f"(res_dtype={res_dtype}, D={VAE_RMSNORM_CUTE_DIM})."
            )
    return fn


def _get_compiled_rmsnorm(dev_idx: int, in_dtype: str = "fp32", impl: str | None = None):
    eff_impl = _resolve_rmsnorm_impl(impl)
    if in_dtype != "fp32":
        eff_impl = "2warp"
    key = (int(dev_idx), str(in_dtype), eff_impl)
    fn = _COMPILED_RMSNORM.get(key)
    if fn is None:
        with torch.cuda.device(dev_idx):
            in_cute = _key_to_cute_dtype(in_dtype)
            op = (
                VaeRmsNormFp32ToFp16_1Warp(m_hint="normal")
                if eff_impl == "1warp"
                else VaeRmsNorm2Warp(in_dtype=in_dtype, m_hint="normal")
            )
            s_sym = cute.sym_int()
            fn = cute.compile(
                op,
                make_fake_compact_tensor(
                    in_cute, (s_sym, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F32, (VAE_RMSNORM_CUTE_DIM,), stride_order=(0,), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F16, (s_sym, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _COMPILED_RMSNORM[key] = fn
            logger.info(
                f"H3VaeRmsNormCute[dev={dev_idx}]: compiled rmsnorm {eff_impl} "
                f"({in_dtype}->fp16, D={VAE_RMSNORM_CUTE_DIM})."
            )
    return fn


def _get_compiled_scale_res_add(dev_idx: int):
    dev_idx = int(dev_idx)
    fn = _COMPILED_SCALE_RES_ADD.get(dev_idx)
    if fn is None:
        with torch.cuda.device(dev_idx):
            op = VaeScaleResAddFp32_1Warp(x1_hint="normal")
            s_sym = cute.sym_int()
            fn = cute.compile(
                op,
                make_fake_compact_tensor(
                    _F32, (s_sym, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F16, (s_sym, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F32, (VAE_RMSNORM_CUTE_DIM,), stride_order=(0,), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F32, (s_sym, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _COMPILED_SCALE_RES_ADD[dev_idx] = fn
            logger.info(
                f"H3VaeRmsNormCute[dev={dev_idx}]: compiled scale_res_add 1-warp "
                f"(FP32, D={VAE_RMSNORM_CUTE_DIM})."
            )
    return fn


def _get_compiled_prologue(dev_idx: int, in_dtype: str, out_res_dtype: str):
    key = (int(dev_idx), str(in_dtype), str(out_res_dtype))
    fn = _COMPILED_PROLOGUE.get(key)
    if fn is None:
        with torch.cuda.device(dev_idx):
            in_cute = _key_to_cute_dtype(in_dtype)
            out_cute = _key_to_cute_dtype(out_res_dtype)
            op = VaePrologueCatRmsNorm2Warp(in_dtype=in_dtype, out_res_dtype=out_res_dtype)
            s_in = cute.sym_int()
            s_reg = cute.sym_int()
            s_out = cute.sym_int()
            fn = cute.compile(
                op,
                make_fake_compact_tensor(
                    in_cute, (s_in, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F32, (s_reg, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F32, (VAE_RMSNORM_CUTE_DIM,), stride_order=(0,), assumed_align=32
                ),
                make_fake_compact_tensor(
                    out_cute, (s_out, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F16, (s_out, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                Int32(1792),
                Int32(4),
                Int32(1797),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _COMPILED_PROLOGUE[key] = fn
            logger.info(
                f"H3VaeRmsNormCute[dev={dev_idx}]: compiled fused prologue_cat_rmsnorm 2-warp "
                f"(in={in_dtype}, out_res={out_res_dtype}, D={VAE_RMSNORM_CUTE_DIM})."
            )
    return fn


def _get_compiled_epilogue_ln(dev_idx: int, res_dtype: str, has_affine: bool):
    key = (int(dev_idx), str(res_dtype), bool(has_affine))
    fn = _COMPILED_EPILOGUE_LN.get(key)
    if fn is None:
        with torch.cuda.device(dev_idx):
            res_cute = _key_to_cute_dtype(res_dtype)
            op = VaeScaleResLayerNormFp16_2Warp(res_dtype=res_dtype, has_affine=bool(has_affine))
            s_in = cute.sym_int()
            s_out = cute.sym_int()
            fn = cute.compile(
                op,
                make_fake_compact_tensor(
                    res_cute, (s_in, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F16, (s_in, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F32, (VAE_RMSNORM_CUTE_DIM,), stride_order=(0,), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F32, (VAE_RMSNORM_CUTE_DIM,), stride_order=(0,), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F32, (VAE_RMSNORM_CUTE_DIM,), stride_order=(0,), assumed_align=32
                ),
                make_fake_compact_tensor(
                    _F16, (s_out, VAE_RMSNORM_CUTE_DIM), stride_order=(1, 0), assumed_align=32
                ),
                Int32(1792),
                Int32(1797),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _COMPILED_EPILOGUE_LN[key] = fn
            logger.info(
                f"H3VaeRmsNormCute[dev={dev_idx}]: compiled fused epilogue scale_res_layernorm 2-warp "
                f"(res={res_dtype}, affine={has_affine}, D={VAE_RMSNORM_CUTE_DIM})."
            )
    return fn


def _get_compiled_unpatchify(dev_idx: int):
    dev_idx = int(dev_idx)
    fn = _COMPILED_UNPATCHIFY.get(dev_idx)
    if fn is None:
        with torch.cuda.device(dev_idx):
            op = VaeUnpatchifyFp16_256b()
            s_src = cute.sym_int()
            s_dst = cute.sym_int()
            fn = cute.compile(
                op,
                make_fake_compact_tensor(_F16, (s_src, 16), stride_order=(1, 0), assumed_align=32),
                make_fake_compact_tensor(_F16, (s_dst, 16), stride_order=(1, 0), assumed_align=32),
                Int32(6),
                Int32(32),
                Int32(32),
                Int32(3),
                Int32(4),
                Int32(16),
                Int32(0),
                Int32(24),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _COMPILED_UNPATCHIFY[dev_idx] = fn
            logger.info(
                f"H3VaeRmsNormCute[dev={dev_idx}]: compiled 256-bit VaeUnpatchifyFp16_256b (pw=16)."
            )
    return fn


def warmup_vae_rmsnorm_cute(device: torch.device) -> None:
    """Pre-compile all SM100 CuTe-DSL 256-bit Video VAE RMSNorm / prologue / epilogue kernels."""
    if not vae_rmsnorm_cute_available():
        return
    if torch.cuda.is_current_stream_capturing():
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    impl = _resolve_rmsnorm_impl()
    _get_compiled_scale_res_rmsnorm(dev_idx, "fp32", impl=impl)
    _get_compiled_scale_res_rmsnorm(dev_idx, "fp16", impl=impl)
    _get_compiled_scale_res_rmsnorm(dev_idx, "bf16", impl="2warp")
    _get_compiled_rmsnorm(dev_idx, "fp32", impl=impl)
    _get_compiled_scale_res_add(dev_idx)
    _get_compiled_prologue(dev_idx, "fp16", "fp32")
    _get_compiled_prologue(dev_idx, "fp32", "fp32")
    _get_compiled_prologue(dev_idx, "fp16", "bf16")
    _get_compiled_epilogue_ln(dev_idx, "fp32", False)
    _get_compiled_epilogue_ln(dev_idx, "bf16", False)
    _get_compiled_unpatchify(dev_idx)


# Static Dynamo-safe precondition checks (no data_ptr() / stream-capturing calls here!).
def can_use_vae_scale_res_rmsnorm_cute_static(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> bool:
    return (
        vae_rmsnorm_cute_available()
        and x.is_cuda
        and a.device == x.device
        and scale.device == x.device
        and weight.device == x.device
        and x.ndim >= 2
        and a.shape == x.shape
        and x.shape[-1] == VAE_RMSNORM_CUTE_DIM
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and a.dtype == torch.float16
        and scale.ndim == 1
        and scale.shape[0] == VAE_RMSNORM_CUTE_DIM
        and scale.dtype == torch.float32
        and weight.ndim == 1
        and weight.shape[0] == VAE_RMSNORM_CUTE_DIM
        and weight.dtype == torch.float32
        and eps > 0
        and not (
            torch.is_grad_enabled()
            and (x.requires_grad or a.requires_grad or scale.requires_grad or weight.requires_grad)
        )
    )


def can_use_vae_rmsnorm_cute_static(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> bool:
    return (
        vae_rmsnorm_cute_available()
        and x.is_cuda
        and weight.device == x.device
        and x.ndim >= 2
        and x.shape[-1] == VAE_RMSNORM_CUTE_DIM
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and weight.ndim == 1
        and weight.shape[0] == VAE_RMSNORM_CUTE_DIM
        and weight.dtype == torch.float32
        and eps > 0
        and not (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    )


def can_use_vae_scale_res_add_cute_static(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
) -> bool:
    return (
        vae_rmsnorm_cute_available()
        and x.is_cuda
        and a.device == x.device
        and scale.device == x.device
        and x.ndim >= 2
        and a.shape == x.shape
        and x.shape[-1] == VAE_RMSNORM_CUTE_DIM
        and x.dtype == torch.float32
        and a.dtype == torch.float16
        and scale.ndim == 1
        and scale.shape[0] == VAE_RMSNORM_CUTE_DIM
        and scale.dtype == torch.float32
        and not (
            torch.is_grad_enabled() and (x.requires_grad or a.requires_grad or scale.requires_grad)
        )
    )


def can_use_vae_prologue_cat_rmsnorm_cute_static(
    proj_in_out: torch.Tensor,
    reg_tokens: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> bool:
    return (
        vae_rmsnorm_cute_available()
        and proj_in_out.is_cuda
        and reg_tokens.device == proj_in_out.device
        and weight.device == proj_in_out.device
        and proj_in_out.ndim == 3
        and proj_in_out.shape[-1] == VAE_RMSNORM_CUTE_DIM
        and proj_in_out.dtype in (torch.float16, torch.float32)
        and reg_tokens.ndim == 3
        and reg_tokens.shape[0] == 1
        and reg_tokens.shape[-1] == VAE_RMSNORM_CUTE_DIM
        and reg_tokens.dtype == torch.float32
        and weight.ndim == 1
        and weight.shape[0] == VAE_RMSNORM_CUTE_DIM
        and weight.dtype == torch.float32
        and eps > 0
        and not (
            torch.is_grad_enabled()
            and (proj_in_out.requires_grad or reg_tokens.requires_grad or weight.requires_grad)
        )
    )


def can_use_vae_scale_res_layernorm_cute_static(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    num_patches: int,
) -> bool:
    if not (
        vae_rmsnorm_cute_available()
        and x.is_cuda
        and a.device == x.device
        and scale.device == x.device
        and x.ndim == 3
        and a.shape == x.shape
        and x.shape[-1] == VAE_RMSNORM_CUTE_DIM
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and a.dtype == torch.float16
        and scale.ndim == 1
        and scale.shape[0] == VAE_RMSNORM_CUTE_DIM
        and scale.dtype == torch.float32
        and 0 < int(num_patches) <= int(x.shape[1])
        and eps > 0
    ):
        return False
    if (weight is None) != (bias is None):
        return False
    if weight is not None:
        if (
            weight.device != x.device
            or bias.device != x.device
            or weight.ndim != 1
            or bias.ndim != 1
            or weight.shape[0] != VAE_RMSNORM_CUTE_DIM
            or bias.shape[0] != VAE_RMSNORM_CUTE_DIM
            or weight.dtype != torch.float32
            or bias.dtype != torch.float32
        ):
            return False
    return not (
        torch.is_grad_enabled()
        and (
            x.requires_grad
            or a.requires_grad
            or scale.requires_grad
            or (weight is not None and weight.requires_grad)
            or (bias is not None and bias.requires_grad)
        )
    )


def can_use_vae_unpatchify_fp16_cute_static(
    x: torch.Tensor,
    patch_size_w: int,
) -> bool:
    return (
        vae_rmsnorm_cute_available()
        and x.is_cuda
        and x.dtype == torch.float16
        and int(patch_size_w) == 16
        and not (torch.is_grad_enabled() and x.requires_grad)
    )


def vae_scale_res_rmsnorm_cute_with_mode(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    impl: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct helper for A/B benchmarking 2-warp vs 1-warp and FP32 vs BF16 residual."""
    if x.numel() == 0:
        return torch.empty_like(x), torch.empty_like(x, dtype=torch.float16)
    orig_shape = x.shape
    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    res_dtype = _dtype_to_key(x.dtype)
    m_rows = x.numel() // VAE_RMSNORM_CUTE_DIM
    x_2d = _ensure_aligned_32(x.reshape(m_rows, VAE_RMSNORM_CUTE_DIM))
    a_2d = _ensure_aligned_32(a.reshape(m_rows, VAE_RMSNORM_CUTE_DIM))
    s_1d = _ensure_aligned_32(scale)
    w_1d = _ensure_aligned_32(weight)
    x1_2d = torch.empty((m_rows, VAE_RMSNORM_CUTE_DIM), dtype=x.dtype, device=dev)
    m_2d = torch.empty((m_rows, VAE_RMSNORM_CUTE_DIM), dtype=torch.float16, device=dev)
    fn = _get_compiled_scale_res_rmsnorm(dev_idx, res_dtype, impl=impl)
    with torch.cuda.device(dev):
        fn(x_2d, a_2d, s_1d, w_1d, x1_2d, m_2d, float(eps))
    return x1_2d.reshape(orig_shape), m_2d.reshape(orig_shape)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_res_rmsnorm_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def vae_scale_res_rmsnorm_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SM100 CuTe-DSL 256-bit fused ``x + a * scale`` + FP16 RMSNorm (CUDA-graph safe)."""
    if x.numel() == 0:
        return torch.empty_like(x), torch.empty_like(x, dtype=torch.float16)

    orig_shape = x.shape
    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    res_dtype = _dtype_to_key(x.dtype)
    eff_impl = "2warp" if res_dtype == "bf16" else _resolve_rmsnorm_impl()
    key = (int(dev_idx), res_dtype, eff_impl)

    if (
        _CUTE_DSL_AVAILABLE
        and x.shape[-1] == VAE_RMSNORM_CUTE_DIM
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and a.dtype == torch.float16
        and scale.dtype == torch.float32
        and weight.dtype == torch.float32
        and get_sm_version() >= 100
        and (key in _COMPILED_SCALE_RES_RMSNORM or not torch.cuda.is_current_stream_capturing())
    ):
        m_rows = x.numel() // VAE_RMSNORM_CUTE_DIM
        x_2d = _ensure_aligned_32(x.reshape(m_rows, VAE_RMSNORM_CUTE_DIM))
        a_2d = _ensure_aligned_32(a.reshape(m_rows, VAE_RMSNORM_CUTE_DIM))
        s_1d = _ensure_aligned_32(scale)
        w_1d = _ensure_aligned_32(weight)
        x1_2d = torch.empty((m_rows, VAE_RMSNORM_CUTE_DIM), dtype=x.dtype, device=dev)
        m_2d = torch.empty((m_rows, VAE_RMSNORM_CUTE_DIM), dtype=torch.float16, device=dev)
        fn = _get_compiled_scale_res_rmsnorm(dev_idx, res_dtype, impl=eff_impl)
        with torch.cuda.device(dev):
            fn(x_2d, a_2d, s_1d, w_1d, x1_2d, m_2d, float(eps))
        return x1_2d.reshape(orig_shape), m_2d.reshape(orig_shape)

    return apply_vae_scale_resid_rmsnorm_fp16_fast(x, a, scale, weight, eps)


@vae_scale_res_rmsnorm_cute.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x, dtype=torch.float16)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_rmsnorm_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def vae_rmsnorm_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """SM100 CuTe-DSL 256-bit single-pass FP32/BF16/FP16 -> FP16 RMSNorm (CUDA-graph safe)."""
    if x.numel() == 0:
        return torch.empty_like(x, dtype=torch.float16)

    orig_shape = x.shape
    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    in_dtype = _dtype_to_key(x.dtype)
    eff_impl = "2warp" if in_dtype != "fp32" else _resolve_rmsnorm_impl()
    key = (int(dev_idx), in_dtype, eff_impl)

    if (
        _CUTE_DSL_AVAILABLE
        and x.shape[-1] == VAE_RMSNORM_CUTE_DIM
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and weight.dtype == torch.float32
        and get_sm_version() >= 100
        and (key in _COMPILED_RMSNORM or not torch.cuda.is_current_stream_capturing())
    ):
        m_rows = x.numel() // VAE_RMSNORM_CUTE_DIM
        x_2d = _ensure_aligned_32(x.reshape(m_rows, VAE_RMSNORM_CUTE_DIM))
        w_1d = _ensure_aligned_32(weight)
        m_2d = torch.empty((m_rows, VAE_RMSNORM_CUTE_DIM), dtype=torch.float16, device=dev)
        fn = _get_compiled_rmsnorm(dev_idx, in_dtype, impl=eff_impl)
        with torch.cuda.device(dev):
            fn(x_2d, w_1d, m_2d, float(eps))
        return m_2d.reshape(orig_shape)

    return apply_vae_rmsnorm_fp16(x, weight, eps)


@vae_rmsnorm_cute.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(x, dtype=torch.float16)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_res_add_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def vae_scale_res_add_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """SM100 CuTe-DSL 256-bit FP32 scaled residual ``x + a * scale`` (CUDA-graph safe)."""
    if x.numel() == 0:
        return torch.empty_like(x)

    orig_shape = x.shape
    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()

    if (
        _CUTE_DSL_AVAILABLE
        and x.shape[-1] == VAE_RMSNORM_CUTE_DIM
        and x.dtype == torch.float32
        and a.dtype == torch.float16
        and scale.dtype == torch.float32
        and get_sm_version() >= 100
        and (
            int(dev_idx) in _COMPILED_SCALE_RES_ADD or not torch.cuda.is_current_stream_capturing()
        )
    ):
        m_rows = x.numel() // VAE_RMSNORM_CUTE_DIM
        x_2d = _ensure_aligned_32(x.reshape(m_rows, VAE_RMSNORM_CUTE_DIM))
        a_2d = _ensure_aligned_32(a.reshape(m_rows, VAE_RMSNORM_CUTE_DIM))
        s_1d = _ensure_aligned_32(scale)
        x1_2d = torch.empty((m_rows, VAE_RMSNORM_CUTE_DIM), dtype=torch.float32, device=dev)
        fn = _get_compiled_scale_res_add(dev_idx)
        with torch.cuda.device(dev):
            fn(x_2d, a_2d, s_1d, x1_2d)
        return x1_2d.reshape(orig_shape)

    return apply_vae_scale_resid_add(x, a, scale)


@vae_scale_res_add_cute.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(x)


def _fallback_prologue_cat_rmsnorm(
    proj_in_out: torch.Tensor,
    reg_tokens: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_res_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = proj_in_out.shape[0]
    reg_exp = reg_tokens.expand(batch_size, -1, -1)
    cls_zero = torch.zeros_like(proj_in_out[:, :1, :])
    x_full = torch.cat([proj_in_out, reg_exp, cls_zero], dim=1)
    if x_full.dtype != out_res_dtype:
        x_full = x_full.to(out_res_dtype)
    x_f32 = x_full.float()
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    m_full = (x_f32 * rstd * weight.float()).to(torch.float16)
    return x_full, m_full


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_prologue_cat_rmsnorm_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def vae_prologue_cat_rmsnorm_cute(
    proj_in_out: torch.Tensor,
    reg_tokens: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    use_bf16_residual: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Block-0 decoder prologue: ``cat([proj_in, reg_tokens, cls_zero])`` + RMSNorm."""
    out_res_dtype = torch.bfloat16 if use_bf16_residual else torch.float32
    batch_size, num_patches, dim = proj_in_out.shape
    num_reg = int(reg_tokens.shape[1])
    total_tokens = int(num_patches) + num_reg + 1
    if batch_size == 0:
        return (
            torch.empty((0, total_tokens, dim), dtype=out_res_dtype, device=proj_in_out.device),
            torch.empty((0, total_tokens, dim), dtype=torch.float16, device=proj_in_out.device),
        )

    dev = proj_in_out.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    in_key = _dtype_to_key(proj_in_out.dtype)
    out_key = _dtype_to_key(out_res_dtype)
    ckey = (int(dev_idx), in_key, out_key)

    if (
        _CUTE_DSL_AVAILABLE
        and dim == VAE_RMSNORM_CUTE_DIM
        and proj_in_out.dtype in (torch.float16, torch.float32)
        and reg_tokens.dtype == torch.float32
        and weight.dtype == torch.float32
        and get_sm_version() >= 100
        and (ckey in _COMPILED_PROLOGUE or not torch.cuda.is_current_stream_capturing())
    ):
        in_2d = _ensure_aligned_32(proj_in_out.reshape(batch_size * num_patches, dim))
        reg_2d = _ensure_aligned_32(reg_tokens.reshape(num_reg, dim))
        w_1d = _ensure_aligned_32(weight)
        total_rows = batch_size * total_tokens
        x_2d = torch.empty((total_rows, dim), dtype=out_res_dtype, device=dev)
        m_2d = torch.empty((total_rows, dim), dtype=torch.float16, device=dev)
        fn = _get_compiled_prologue(dev_idx, in_key, out_key)
        with torch.cuda.device(dev):
            fn(
                in_2d,
                reg_2d,
                w_1d,
                x_2d,
                m_2d,
                int(num_patches),
                int(num_reg),
                int(total_tokens),
                float(eps),
            )
        return (
            x_2d.reshape(batch_size, total_tokens, dim),
            m_2d.reshape(batch_size, total_tokens, dim),
        )

    return _fallback_prologue_cat_rmsnorm(proj_in_out, reg_tokens, weight, eps, out_res_dtype)


@vae_prologue_cat_rmsnorm_cute.register_fake
def _(
    proj_in_out: torch.Tensor,
    reg_tokens: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    use_bf16_residual: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_res_dtype = torch.bfloat16 if use_bf16_residual else torch.float32
    b, n, d = proj_in_out.shape
    t = n + reg_tokens.shape[1] + 1
    return (
        torch.empty((b, t, d), dtype=out_res_dtype, device=proj_in_out.device),
        torch.empty((b, t, d), dtype=torch.float16, device=proj_in_out.device),
    )


def _fallback_scale_res_layernorm_fp16(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    num_patches: int,
) -> torch.Tensor:
    y = x[:, :num_patches, :].float() + a[:, :num_patches, :].float() * scale.float()
    out = torch.nn.functional.layer_norm(
        y,
        (y.shape[-1],),
        weight=weight.float() if weight is not None else None,
        bias=bias.float() if bias is not None else None,
        eps=float(eps),
    )
    return out.to(torch.float16)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_res_layernorm_fp16_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def vae_scale_res_layernorm_fp16_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    num_patches: int,
) -> torch.Tensor:
    """Fused Block-35 epilogue: ``x[:, :N] + a[:, :N] * scale`` + LayerNorm -> FP16 ``[B, N, D]``."""
    batch_size, total_tokens, dim = x.shape
    n_keep = int(num_patches)
    if batch_size == 0 or n_keep == 0:
        return torch.empty((batch_size, n_keep, dim), dtype=torch.float16, device=x.device)

    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    res_key = _dtype_to_key(x.dtype)
    has_affine = (weight is not None) and (bias is not None)
    ckey = (int(dev_idx), res_key, bool(has_affine))

    if (
        _CUTE_DSL_AVAILABLE
        and dim == VAE_RMSNORM_CUTE_DIM
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and a.dtype == torch.float16
        and scale.dtype == torch.float32
        and ((weight is None and bias is None) or (weight is not None and bias is not None))
        and get_sm_version() >= 100
        and (ckey in _COMPILED_EPILOGUE_LN or not torch.cuda.is_current_stream_capturing())
    ):
        in_rows = batch_size * total_tokens
        out_rows = batch_size * n_keep
        x_2d = _ensure_aligned_32(x.reshape(in_rows, dim))
        a_2d = _ensure_aligned_32(a.reshape(in_rows, dim))
        s_1d = _ensure_aligned_32(scale)
        w_1d = _ensure_aligned_32(weight) if has_affine else s_1d
        b_1d = _ensure_aligned_32(bias) if has_affine else s_1d
        out_2d = torch.empty((out_rows, dim), dtype=torch.float16, device=dev)
        fn = _get_compiled_epilogue_ln(dev_idx, res_key, has_affine)
        with torch.cuda.device(dev):
            fn(
                x_2d,
                a_2d,
                s_1d,
                w_1d,
                b_1d,
                out_2d,
                int(n_keep),
                int(total_tokens),
                float(eps),
            )
        return out_2d.reshape(batch_size, n_keep, dim)

    return _fallback_scale_res_layernorm_fp16(x, a, scale, weight, bias, eps, n_keep)


@vae_scale_res_layernorm_fp16_cute.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    num_patches: int,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], int(num_patches), x.shape[2]), dtype=torch.float16, device=x.device
    )


def _fallback_unpatchify_fp16(
    x: torch.Tensor,
    num_frames: int,
    height: int,
    width: int,
    out_channels: int,
    patch_size_t: int,
    patch_size_h: int,
    patch_size_w: int,
    t_start: int,
    t_count: int,
) -> torch.Tensor:
    batch_size = x.shape[0]
    y = x.view(
        batch_size,
        num_frames,
        height,
        width,
        out_channels,
        patch_size_t,
        patch_size_h,
        patch_size_w,
    )
    y = y.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
        batch_size,
        out_channels,
        num_frames * patch_size_t,
        height * patch_size_h,
        width * patch_size_w,
    )
    if t_start != 0 or t_count != num_frames * patch_size_t:
        y = y[:, :, t_start : t_start + t_count]
    return y.contiguous()


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_unpatchify_fp16_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def vae_unpatchify_fp16_cute(
    x: torch.Tensor,
    num_frames: int,
    height: int,
    width: int,
    out_channels: int,
    patch_size_t: int,
    patch_size_h: int,
    patch_size_w: int,
    t_start: int,
    t_count: int,
) -> torch.Tensor:
    """256-bit destination-coalesced unpatchify + optional kept-frame extraction (pw == 16)."""
    batch_size = int(x.shape[0])
    if batch_size == 0 or t_count <= 0:
        return torch.empty(
            (
                batch_size,
                out_channels,
                max(0, t_count),
                height * patch_size_h,
                width * patch_size_w,
            ),
            dtype=x.dtype,
            device=x.device,
        )

    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if (
        _CUTE_DSL_AVAILABLE
        and x.dtype == torch.float16
        and int(patch_size_w) == 16
        and get_sm_version() >= 100
        and (int(dev_idx) in _COMPILED_UNPATCHIFY or not torch.cuda.is_current_stream_capturing())
    ):
        n_src_vec = (
            batch_size * num_frames * height * width * out_channels * patch_size_t * patch_size_h
        )
        n_dst_vec = batch_size * out_channels * t_count * height * patch_size_h * width
        src_2d = _ensure_aligned_32(x.reshape(n_src_vec, 16))
        dst_2d = torch.empty((n_dst_vec, 16), dtype=torch.float16, device=dev)
        fn = _get_compiled_unpatchify(dev_idx)
        with torch.cuda.device(dev):
            fn(
                src_2d,
                dst_2d,
                int(num_frames),
                int(height),
                int(width),
                int(out_channels),
                int(patch_size_t),
                int(patch_size_h),
                int(t_start),
                int(t_count),
            )
        return dst_2d.reshape(
            batch_size,
            out_channels,
            t_count,
            height * patch_size_h,
            width * patch_size_w,
        )

    return _fallback_unpatchify_fp16(
        x,
        num_frames,
        height,
        width,
        out_channels,
        patch_size_t,
        patch_size_h,
        patch_size_w,
        t_start,
        t_count,
    )


@vae_unpatchify_fp16_cute.register_fake
def _(
    x: torch.Tensor,
    num_frames: int,
    height: int,
    width: int,
    out_channels: int,
    patch_size_t: int,
    patch_size_h: int,
    patch_size_w: int,
    t_start: int,
    t_count: int,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], out_channels, t_count, height * patch_size_h, width * patch_size_w),
        dtype=x.dtype,
        device=x.device,
    )


__all__ = [
    "VAE_RMSNORM_CUTE_DIM",
    "can_use_vae_prologue_cat_rmsnorm_cute_static",
    "can_use_vae_rmsnorm_cute_static",
    "can_use_vae_scale_res_add_cute_static",
    "can_use_vae_scale_res_layernorm_cute_static",
    "can_use_vae_scale_res_rmsnorm_cute_static",
    "can_use_vae_unpatchify_fp16_cute_static",
    "cleanup_vae_rmsnorm_cute_caches",
    "vae_prologue_cat_rmsnorm_cute",
    "vae_rmsnorm_cute",
    "vae_rmsnorm_cute_available",
    "vae_scale_res_add_cute",
    "vae_scale_res_layernorm_fp16_cute",
    "vae_scale_res_rmsnorm_cute",
    "vae_scale_res_rmsnorm_cute_with_mode",
    "vae_unpatchify_fp16_cute",
    "warmup_vae_rmsnorm_cute",
]
