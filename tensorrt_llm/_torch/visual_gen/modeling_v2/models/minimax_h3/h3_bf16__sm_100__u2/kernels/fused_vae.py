# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for 2-GPU (Ulysses=2) SM100 BF16 CE/asymmetric-split path.

"""Fused CuTe-DSL, Triton, FlashInfer, and QuACK FP16/BF16 kernels for MiniMax-H3 Video ViT VAE.

Blackwell SM100 Video/Audio VAE Kernels:
  A. **256-bit SM100 CuTe-DSL ``scale_resid_rmsnorm`` (``D=2048``, FP16/BF16):**
     Vectorized 256-bit ``ld.global.nc...v8.u32`` / ``st.global...v8.u32`` with L2 prefetch,
     4-warp shared reduction, packed ``fma.rn.f32x2``/``mul.rn.f32x2``, and symbolic ``M``
     (zero cold-shape recompiles across ``B=1, 12..16``). Supports mixed ``a_dtype -> out_dtype``
     (e.g. BF16 ``attn_out`` -> FP16 FFN input, FP16 ``ff_out`` -> BF16 attention input) in
     registers with zero intermediate cast kernels.
  B. **SM100 2-CTA CuTe-DSL ``D=64`` Lossless Dense Attention + FlashInfer + cuDNN SDPA:**
     Fullgraph-safe custom ops for all dense ``D=64`` attention backends in both FP16 and BF16:
     ``apply_vae_attn_cute_2cta``, ``apply_vae_cudnn_sdpa``, and ``apply_vae_flashinfer``.
  C. **Single-Pass Bit-Exact Triton Fused 2D Spatial Stitch + Temporal Blend:**
     ``build_vae_stitch_plan`` + ``launch_vae_fused_stitch_clip`` replace ~2,877 small PyTorch
     ``_stitch_tiles`` / ``_blend`` / ``torch.cat`` kernels + final video ``torch.cat`` (and
     associated ``cudaMalloc`` stalls) with 1 coalesced segmented Triton kernel per clip (7 total)
     writing directly into the final contiguous ``[B, C, T_final, H_out, W_out]`` buffer with
     exact two-step FP16/BF16 rounding matching ``diffusers.AutoencoderKLMiniMaxH3``.
  D. **Native BF16 & FP16 VAE QK-Norm+RoPE, RMSNorm, SwiGLU, and Zero-Copy Strided Pixel Tail:**
     Fullgraph ``torch.compile``-safe custom ops enabling a 100% native BF16 Video VAE
     attention path (zero FP16 cast wrappers) alongside all existing FP16 exports.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version

from .vae_qkv_qk_rope_cute import vae_qkv_qk_rope_cute

apply_vae_qkv_qk_rope_cute = vae_qkv_qk_rope_cute

_VAE_HEAD_DIM = 64
_VAE_ROTARY_DIM = 48

_DEFAULT_QK_TOKENS_PER_PROG = 2
_DEFAULT_QK_HEADS_PER_PROG = 16
_DEFAULT_QK_NUM_WARPS = 4

_DEFAULT_NORM_ROWS_PER_PROG = 1
_DEFAULT_NORM_NUM_WARPS = 4

_DEFAULT_ADD_ROWS_PER_PROG = 4
_DEFAULT_ADD_NUM_WARPS = 8

_DEFAULT_SWIGLU_BLOCK_N = 1024
_DEFAULT_SWIGLU_ROWS_PER_PROG = 2
_DEFAULT_SWIGLU_NUM_WARPS = 4

_CUTE_DSL_AVAILABLE = False
cute = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cuda.bindings.driver as cuda_drv
        import cutlass
        import cutlass.cute as cute
        import tvm_ffi  # noqa: F401
        from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.utils import SmemAllocator

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False

_CUTE_NORM_D = 2048
_CUTE_NORM_V2_P256_THREADS = 256
_compiled_cute_norm: dict[tuple[int, bool, bool], object] = {}


def vae_scale_resid_rmsnorm_cute_available() -> bool:
    """Return True when the 256-bit SM100 CuTe-DSL ``scale_resid_rmsnorm`` kernel can run."""
    return _CUTE_DSL_AVAILABLE and torch.cuda.is_available() and get_sm_version() in (100, 103)


if _CUTE_DSL_AVAILABLE and cute is not None and dsl_user_op is not None:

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
    def _ld_v4_u32_l2normal(addr: Int64, *, loc=None, ip=None):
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
    def _st_v4_u32_l2normal(addr: Int64, v, *, loc=None, ip=None):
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
    def _ld_v8_f32_stream(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n.reg .u32 r0, r1, r2, r3, r4, r5, r6, r7;\n"
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 {r0, r1, r2, r3, r4, r5, r6, r7}, [$8];\n"
            "mov.b32 $0, r0; mov.b32 $1, r1; mov.b32 $2, r2; mov.b32 $3, r3;\n"
            "mov.b32 $4, r4; mov.b32 $5, r5; mov.b32 $6, r6; mov.b32 $7, r7;\n}",
            "=f,=f,=f,=f,=f,=f,=f,=f,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.f32(), 8, Float32, loc=loc, ip=ip)

    @dsl_user_op
    def _ld_v8_f32_keep(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n.reg .u32 r0, r1, r2, r3, r4, r5, r6, r7;\n"
            "ld.global.nc.L1::evict_last.v8.u32 {r0, r1, r2, r3, r4, r5, r6, r7}, [$8];\n"
            "mov.b32 $0, r0; mov.b32 $1, r1; mov.b32 $2, r2; mov.b32 $3, r3;\n"
            "mov.b32 $4, r4; mov.b32 $5, r5; mov.b32 $6, r6; mov.b32 $7, r7;\n}",
            "=f,=f,=f,=f,=f,=f,=f,=f,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.f32(), 8, Float32, loc=loc, ip=ip)

    @dsl_user_op
    def _st_v8_f32_stream(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Float32(t).ir_value(loc=loc, ip=ip) for t in v],
            "{\n.reg .u32 r0, r1, r2, r3, r4, r5, r6, r7;\n"
            "mov.b32 r0, $1; mov.b32 r1, $2; mov.b32 r2, $3; mov.b32 r3, $4;\n"
            "mov.b32 r4, $5; mov.b32 r5, $6; mov.b32 r6, $7; mov.b32 r7, $8;\n"
            "st.global.L1::no_allocate.L2::evict_first.v8.u32 [$0], {r0, r1, r2, r3, r4, r5, r6, r7};\n}",
            "l,f,f,f,f,f,f,f,f",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_shared_v4f(addr: Int32, *, loc=None, ip=None):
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
    def _unpack_bf16x2(v: Uint32, *, loc=None, ip=None):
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
    def _unpack_fp16x2(v: Uint32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [Uint32(v).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, $2;\ncvt.f32.f16 $0, lo;\ncvt.f32.f16 $1, hi;\n}",
            "=f,=f,r",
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
    def _pack_fp16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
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
    def _fma2_f32(a, b, c, *, loc=None, ip=None):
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
    def _mul2_f32(a, b, *, loc=None, ip=None):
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

    class _VaeScaleResRmsNormV2P256Runner:
        """L2-aware persistent 256-thread 256-bit CuTe-DSL ``scale_resid_rmsnorm`` (``D=2048``)."""

        def __init__(self, a_is_bf16: bool, out_is_bf16: bool, grid_cap: int) -> None:
            self.a_is_bf16 = a_is_bf16
            self.out_is_bf16 = out_is_bf16
            self.grid_cap = int(grid_cap)

        @cute.kernel
        def vae_scale_res_rmsnorm_v2_p256_kernel(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            eps: Float32,
            grid_x: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()

            smem = SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((16,)), byte_alignment=16)
            red_base = red.iterator.toint()

            row_bytes_f32 = Int64(_CUTE_NORM_D * 4)
            row_bytes_16 = Int64(_CUTE_NORM_D * 2)

            off_16 = Int64(tidx * 16)
            off_f = Int64(tidx * 32)

            x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
            a_base = mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
            x1_base = mX1.iterator.toint()  # pyrefly: ignore[missing-attribute]
            m_base = mM.iterator.toint()  # pyrefly: ignore[missing-attribute]
            s_p = mScale.iterator.toint()  # pyrefly: ignore[missing-attribute]
            w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]

            sv = _ld_v8_f32_keep(s_p + off_f)
            wv = _ld_v8_f32_keep(w_p + off_f)

            num_rows = Int32(mX.shape[0])
            num_iters = (num_rows - bidx + grid_x - Int32(1)) // grid_x
            for it in cutlass.range(num_iters, unroll=1):
                row = bidx + it * grid_x
                slot = it & Int32(1)
                x_p = x_base + Int64(row) * row_bytes_f32
                a_p = a_base + Int64(row) * row_bytes_16
                x1_p = x1_base + Int64(row) * row_bytes_f32
                m_p = m_base + Int64(row) * row_bytes_16

                av_u32 = _ld_v4_u32_l2normal(a_p + off_16)
                xv = _ld_v8_f32_stream(x_p + off_f)

                x1_vals: list[Float32] = []
                acc0 = (Float32(0.0), Float32(0.0))
                acc1 = (Float32(0.0), Float32(0.0))
                for q in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self.a_is_bf16):
                        ap = _unpack_bf16x2(av_u32[q])
                    else:
                        ap = _unpack_fp16x2(av_u32[q])
                    xp = (xv[2 * q], xv[2 * q + 1])
                    sp = (sv[2 * q], sv[2 * q + 1])
                    x1p = _fma2_f32(ap, sp, xp)
                    x1_vals.append(x1p[0])
                    x1_vals.append(x1p[1])
                    if cutlass.const_expr(q % 2 == 0):
                        acc0 = _fma2_f32(x1p, x1p, acc0)
                    else:
                        acc1 = _fma2_f32(x1p, x1p, acc1)

                _st_v8_f32_stream(x1_p + off_f, x1_vals)

                ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
                ss = cute.arch.warp_reduction_sum(ss)
                if lane == 0:
                    red[slot * Int32(8) + warp] = ss
                cute.arch.barrier()
                rb = red_base + slot * Int32(32)
                r0 = _ld_shared_v4f(rb)
                r1 = _ld_shared_v4f(rb + Int32(16))
                tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
                rstd = cute.math.rsqrt(
                    tot * Float32(1.0 / float(_CUTE_NORM_D)) + eps, fastmath=True
                )
                rs2 = (rstd, rstd)

                out_u32: list[Uint32] = []
                for q in cutlass.range_constexpr(4):
                    x1p = (x1_vals[2 * q], x1_vals[2 * q + 1])
                    wp = (wv[2 * q], wv[2 * q + 1])
                    mp = _mul2_f32(_mul2_f32(x1p, rs2), wp)
                    if cutlass.const_expr(self.out_is_bf16):
                        out_u32.append(_pack_bf16x2(mp[0], mp[1]))
                    else:
                        out_u32.append(_pack_fp16x2(mp[0], mp[1]))

                _st_v4_u32_l2normal(m_p + off_16, out_u32)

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
            stream: cuda_drv.CUstream,
        ):
            num_rows = Int32(mX.shape[0])
            grid_x = cutlass.min(num_rows, Int32(self.grid_cap))
            if grid_x > Int32(0):
                self.vae_scale_res_rmsnorm_v2_p256_kernel(
                    mX, mA, mScale, mW, mX1, mM, eps, grid_x
                ).launch(
                    grid=[grid_x, 1, 1],
                    block=[_CUTE_NORM_V2_P256_THREADS, 1, 1],
                    min_blocks_per_mp=4,
                    preferred_smem_carveout=0,
                    stream=stream,
                )

    _VaeScaleResRmsNormV2P256Runner.vae_scale_res_rmsnorm_v2_p256_kernel.set_name_prefix(
        _VaeScaleResRmsNormV2P256Runner.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    def _get_compiled_cute_norm(device: torch.device, a_is_bf16: bool, out_is_bf16: bool):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (dev_idx, a_is_bf16, out_is_bf16)
        fn = _compiled_cute_norm.get(key)
        if fn is None:
            with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
                m_sym = cute.sym_int()
                a_ty = BFloat16 if a_is_bf16 else Float16
                o_ty = BFloat16 if out_is_bf16 else Float16
                fx = make_fake_tensor(
                    Float32, (m_sym, _CUTE_NORM_D), stride=(_CUTE_NORM_D, 1), assumed_align=32
                )
                fa = make_fake_tensor(
                    a_ty, (m_sym, _CUTE_NORM_D), stride=(_CUTE_NORM_D, 1), assumed_align=32
                )
                fs = make_fake_tensor(Float32, (_CUTE_NORM_D,), stride=(1,), assumed_align=32)
                fw = make_fake_tensor(Float32, (_CUTE_NORM_D,), stride=(1,), assumed_align=32)
                fx1 = make_fake_tensor(
                    Float32, (m_sym, _CUTE_NORM_D), stride=(_CUTE_NORM_D, 1), assumed_align=32
                )
                fm = make_fake_tensor(
                    o_ty, (m_sym, _CUTE_NORM_D), stride=(_CUTE_NORM_D, 1), assumed_align=32
                )
                num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
                runner = _VaeScaleResRmsNormV2P256Runner(
                    a_is_bf16=a_is_bf16,
                    out_is_bf16=out_is_bf16,
                    grid_cap=max(1, num_sms * 4),
                )
                fn = cute.compile(
                    runner,
                    fx,
                    fa,
                    fs,
                    fw,
                    fx1,
                    fm,
                    Float32(1e-6),
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    options="--enable-tvm-ffi",
                )
                _compiled_cute_norm[key] = fn
        return fn


_NORM_BACKEND_ALIASES: dict[str, str] = {
    "": "cute_v2_p256",
    "auto": "cute_v2_p256",
    "cute": "cute_v2_p256",
    "cute_v2": "cute_v2_p256",
    "cute_v2_p256": "cute_v2_p256",
    "p256": "cute_v2_p256",
    "cute_v1": "cute_v1",
    "v1": "cute_v1",
    "triton": "triton",
}


def _validate_vae_scale_resid_rmsnorm_inputs(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
) -> None:
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("x must be a CUDA FP32, FP16, or BF16 tensor")
    if (
        a.shape != x.shape
        or a.device != x.device
        or a.dtype
        not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        )
    ):
        raise ValueError("a must match x.shape and device with FP32, FP16, or BF16 dtype")
    dim = x.shape[-1]
    for vec, name in ((scale, "scale"), (weight, "weight")):
        if vec.device != x.device or vec.ndim != 1 or vec.shape[0] != dim:
            raise ValueError(f"{name} must be a 1D tensor of length {dim} on x.device")


def _vae_cudnn_sdpa_impl(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    qh = q.transpose(1, 2)
    kh = k.transpose(1, 2)
    vh = v.transpose(1, 2)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.CUDNN_ATTENTION):
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=None, dropout_p=0.0, is_causal=False, scale=softmax_scale
        )
    return out.transpose(1, 2).contiguous()


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_cudnn_sdpa_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_cudnn_sdpa_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    return _vae_cudnn_sdpa_impl(q, k, v, softmax_scale)


@_vae_cudnn_sdpa_op.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    del k, v, softmax_scale
    return torch.empty_like(q)


def apply_vae_cudnn_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Fullgraph ``torch.compile``-safe cuDNN SDPA dense BSHD attention (BF16 & FP16)."""
    scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
    return torch.ops.trtllm.minimax_h3_v2_vae_cudnn_sdpa_u2(q, k, v, scale)


# -----------------------------------------------------------------------------
# 0D. Fullgraph-safe FlashInfer Dense BSHD Attention (D=64, BF16 & FP16)
# -----------------------------------------------------------------------------


# =============================================================================
# 1. Fused Video VAE QK RMSNorm (affine=False, D=64) + Partial 48/64 RoPE
# =============================================================================


@triton.jit
def _minimax_h3_vae_qk_norm_rope_kernel(
    qkv_ptr,
    q_out_ptr,
    k_out_ptr,
    cos_ptr,
    sin_ptr,
    NUM_TOKENS,
    SEQ_LEN,
    qkv_row_stride,
    k_col_offset,
    out_row_stride,
    cos_row_stride,
    sin_row_stride,
    eps,
    HEAD_DIM: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
    HEADS_PER_PROG: tl.constexpr,
):
    """Single-pass per-head RMSNorm (affine=False, D=64) + partial 48/64 split-half RoPE.

    Supports both FP16 and BF16 natively via ``out_ptr.dtype.element_ty``.
    """
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    which = tl.program_id(2)

    o8 = tl.arange(0, 8)[None, :]
    o16 = tl.arange(0, 16)[None, :]
    out_ptr = tl.where(which == 0, q_out_ptr, k_out_ptr)
    out_ty = q_out_ptr.dtype.element_ty

    if TOKENS_PER_PROG == 1:
        tok64 = pid_t.to(tl.int64)
        seq64 = (pid_t % SEQ_LEN).to(tl.int64)
        heads = (pid_h * HEADS_PER_PROG + tl.arange(0, HEADS_PER_PROG)).to(tl.int64)

        qkv_base = (tok64 * qkv_row_stride + which.to(tl.int64) * k_col_offset + heads * HEAD_DIM)[
            :, None
        ]
        out_base = (tok64 * out_row_stride + heads * HEAD_DIM)[:, None]

        x_a0 = tl.load(qkv_ptr + qkv_base + o8).to(tl.float32)
        x_a1 = tl.load(qkv_ptr + qkv_base + (8 + o16)).to(tl.float32)
        x_b0 = tl.load(qkv_ptr + qkv_base + (24 + o8)).to(tl.float32)
        x_b1 = tl.load(qkv_ptr + qkv_base + (32 + o16)).to(tl.float32)
        x_p = tl.load(qkv_ptr + qkv_base + (48 + o16)).to(tl.float32)

        sum_sq = (
            tl.sum(x_a0 * x_a0, axis=1)
            + tl.sum(x_a1 * x_a1, axis=1)
            + tl.sum(x_b0 * x_b0, axis=1)
            + tl.sum(x_b1 * x_b1, axis=1)
            + tl.sum(x_p * x_p, axis=1)
        )
        inv_rms = tl.rsqrt(sum_sq * (1.0 / HEAD_DIM) + eps)[:, None]

        y_a0 = x_a0 * inv_rms
        y_a1 = x_a1 * inv_rms
        y_b0 = x_b0 * inv_rms
        y_b1 = x_b1 * inv_rms
        y_p = x_p * inv_rms

        c8 = tl.arange(0, 8)
        c16 = tl.arange(0, 16)
        c_off = seq64 * cos_row_stride
        s_off = seq64 * sin_row_stride

        c_a0 = tl.load(cos_ptr + c_off + c8).to(tl.float32)[None, :]
        c_a1 = tl.load(cos_ptr + c_off + (8 + c16)).to(tl.float32)[None, :]
        c_b0 = tl.load(cos_ptr + c_off + (24 + c8)).to(tl.float32)[None, :]
        c_b1 = tl.load(cos_ptr + c_off + (32 + c16)).to(tl.float32)[None, :]

        s_a0 = tl.load(sin_ptr + s_off + c8).to(tl.float32)[None, :]
        s_a1 = tl.load(sin_ptr + s_off + (8 + c16)).to(tl.float32)[None, :]
        s_b0 = tl.load(sin_ptr + s_off + (24 + c8)).to(tl.float32)[None, :]
        s_b1 = tl.load(sin_ptr + s_off + (32 + c16)).to(tl.float32)[None, :]

        out_a0 = y_a0 * c_a0 - y_b0 * s_a0
        out_a1 = y_a1 * c_a1 - y_b1 * s_a1
        out_b0 = y_b0 * c_b0 + y_a0 * s_b0
        out_b1 = y_b1 * c_b1 + y_a1 * s_b1

        tl.store(out_ptr + out_base + o8, out_a0.to(out_ty))
        tl.store(out_ptr + out_base + (8 + o16), out_a1.to(out_ty))
        tl.store(out_ptr + out_base + (24 + o8), out_b0.to(out_ty))
        tl.store(out_ptr + out_base + (32 + o16), out_b1.to(out_ty))
        tl.store(out_ptr + out_base + (48 + o16), y_p.to(out_ty))
    else:
        rows = tl.arange(0, TOKENS_PER_PROG * HEADS_PER_PROG)
        tok = pid_t * TOKENS_PER_PROG + rows // HEADS_PER_PROG
        head = pid_h * HEADS_PER_PROG + rows % HEADS_PER_PROG
        tok_ok = (tok < NUM_TOKENS)[:, None]
        tok64 = tok.to(tl.int64)
        seq64 = (tok % SEQ_LEN).to(tl.int64)[:, None]

        qkv_base = (
            tok64 * qkv_row_stride
            + which.to(tl.int64) * k_col_offset
            + head.to(tl.int64) * HEAD_DIM
        )[:, None]
        out_base = (tok64 * out_row_stride + head.to(tl.int64) * HEAD_DIM)[:, None]

        x_a0 = tl.load(qkv_ptr + qkv_base + o8, mask=tok_ok, other=0.0).to(tl.float32)
        x_a1 = tl.load(qkv_ptr + qkv_base + (8 + o16), mask=tok_ok, other=0.0).to(tl.float32)
        x_b0 = tl.load(qkv_ptr + qkv_base + (24 + o8), mask=tok_ok, other=0.0).to(tl.float32)
        x_b1 = tl.load(qkv_ptr + qkv_base + (32 + o16), mask=tok_ok, other=0.0).to(tl.float32)
        x_p = tl.load(qkv_ptr + qkv_base + (48 + o16), mask=tok_ok, other=0.0).to(tl.float32)

        sum_sq = (
            tl.sum(x_a0 * x_a0, axis=1)
            + tl.sum(x_a1 * x_a1, axis=1)
            + tl.sum(x_b0 * x_b0, axis=1)
            + tl.sum(x_b1 * x_b1, axis=1)
            + tl.sum(x_p * x_p, axis=1)
        )
        inv_rms = tl.rsqrt(sum_sq * (1.0 / HEAD_DIM) + eps)[:, None]

        y_a0 = x_a0 * inv_rms
        y_a1 = x_a1 * inv_rms
        y_b0 = x_b0 * inv_rms
        y_b1 = x_b1 * inv_rms
        y_p = x_p * inv_rms

        c_off = seq64 * cos_row_stride
        s_off = seq64 * sin_row_stride

        c_a0 = tl.load(cos_ptr + c_off + o8, mask=tok_ok, other=1.0).to(tl.float32)
        c_a1 = tl.load(cos_ptr + c_off + (8 + o16), mask=tok_ok, other=1.0).to(tl.float32)
        c_b0 = tl.load(cos_ptr + c_off + (24 + o8), mask=tok_ok, other=1.0).to(tl.float32)
        c_b1 = tl.load(cos_ptr + c_off + (32 + o16), mask=tok_ok, other=1.0).to(tl.float32)

        s_a0 = tl.load(sin_ptr + s_off + o8, mask=tok_ok, other=0.0).to(tl.float32)
        s_a1 = tl.load(sin_ptr + s_off + (8 + o16), mask=tok_ok, other=0.0).to(tl.float32)
        s_b0 = tl.load(sin_ptr + s_off + (24 + o8), mask=tok_ok, other=0.0).to(tl.float32)
        s_b1 = tl.load(sin_ptr + s_off + (32 + o16), mask=tok_ok, other=0.0).to(tl.float32)

        out_a0 = y_a0 * c_a0 - y_b0 * s_a0
        out_a1 = y_a1 * c_a1 - y_b1 * s_a1
        out_b0 = y_b0 * c_b0 + y_a0 * s_b0
        out_b1 = y_b1 * c_b1 + y_a1 * s_b1

        tl.store(out_ptr + out_base + o8, out_a0.to(out_ty), mask=tok_ok)
        tl.store(out_ptr + out_base + (8 + o16), out_a1.to(out_ty), mask=tok_ok)
        tl.store(out_ptr + out_base + (24 + o8), out_b0.to(out_ty), mask=tok_ok)
        tl.store(out_ptr + out_base + (32 + o16), out_b1.to(out_ty), mask=tok_ok)
        tl.store(out_ptr + out_base + (48 + o16), y_p.to(out_ty), mask=tok_ok)


def launch_vae_qk_norm_rope_fp16(
    qkv: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_heads: int,
    head_dim: int,
    *,
    tokens_per_program: int = _DEFAULT_QK_TOKENS_PER_PROG,
    heads_per_program: Optional[int] = None,
    num_warps: int = _DEFAULT_QK_NUM_WARPS,
) -> None:
    """Launch single-pass Video VAE QK-RMSNorm + partial 48/64 RoPE kernel (FP16 or BF16)."""
    if head_dim != _VAE_HEAD_DIM:
        raise ValueError(f"Expected head_dim={_VAE_HEAD_DIM}, got {head_dim}")
    if cos.shape[-1] != _VAE_ROTARY_DIM or sin.shape[-1] != _VAE_ROTARY_DIM:
        raise ValueError(
            f"Expected rotary_dim={_VAE_ROTARY_DIM}, got cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )
    if heads_per_program is None:
        heads_per_program = next(
            h for h in (_DEFAULT_QK_HEADS_PER_PROG, 8, 4, 2, 1) if num_heads % h == 0
        )
    batch, seq_len, _ = qkv.shape
    num_tokens = batch * seq_len
    if num_tokens == 0:
        return

    qkv_c = qkv.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    hd = num_heads * head_dim

    grid = (
        triton.cdiv(num_tokens, tokens_per_program),
        num_heads // heads_per_program,
        2,
    )
    _minimax_h3_vae_qk_norm_rope_kernel[grid](
        qkv_c,
        q_out,
        k_out,
        cos_c,
        sin_c,
        num_tokens,
        seq_len,
        qkv_c.stride(1),
        hd,
        hd,
        cos_c.stride(0),
        sin_c.stride(0),
        float(eps),
        HEAD_DIM=head_dim,
        TOKENS_PER_PROG=tokens_per_program,
        HEADS_PER_PROG=heads_per_program,
        num_warps=num_warps,
    )


def _validate_vae_qk_norm_rope_inputs(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> None:
    if not qkv.is_cuda or qkv.dtype not in (torch.float16, torch.bfloat16) or qkv.ndim != 3:
        raise ValueError("qkv must be a CUDA FP16/BF16 3D tensor [B, T, >= 2*H*D]")
    if head_dim != _VAE_HEAD_DIM or num_heads < 1:
        raise ValueError(f"Expected head_dim={_VAE_HEAD_DIM} and num_heads>=1")
    if qkv.shape[2] < 2 * num_heads * head_dim:
        raise ValueError("qkv last dim must hold at least Q and K (2 * num_heads * head_dim)")
    if cos.ndim != 2 or sin.shape != cos.shape:
        raise ValueError("cos and sin must be 2D tensors [T, 48] with matching shapes")
    if cos.shape[0] != qkv.shape[1] or cos.shape[1] != _VAE_ROTARY_DIM:
        raise ValueError(
            f"cos/sin must have shape [T={qkv.shape[1]}, {_VAE_ROTARY_DIM}], got {tuple(cos.shape)}"
        )
    for table in (cos, sin):
        if table.device != qkv.device or table.dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError("cos and sin must be FP32/FP16/BF16 tensors on the qkv device")


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_qk_norm_rope_fp16_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_qk_norm_rope_fp16_op(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_vae_qk_norm_rope_inputs(qkv, cos, sin, num_heads, head_dim)
    batch, seq_len = qkv.shape[:2]
    q = torch.empty((batch, seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    k = torch.empty((batch, seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    launch_vae_qk_norm_rope_fp16(qkv, q, k, cos, sin, eps, num_heads, head_dim)
    return q, k


@_vae_qk_norm_rope_fp16_op.register_fake
def _(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = (qkv.shape[0], qkv.shape[1], num_heads, head_dim)
    return (
        qkv.new_empty(out_shape, dtype=qkv.dtype),
        qkv.new_empty(out_shape, dtype=qkv.dtype),
    )


def apply_vae_qk_norm_rope_fp16(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head QK RMSNorm (affine=False) + partial 48/64 split-half RoPE (FP16 or BF16)."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (qkv, cos, sin)):
        raise ValueError("MiniMax-H3 fused Video VAE QK-norm RoPE does not support autograd")
    if cos.ndim == 4:
        cos = cos[0, :, 0, :]
    elif cos.ndim == 3:
        cos = cos[0]
    if sin.ndim == 4:
        sin = sin[0, :, 0, :]
    elif sin.ndim == 3:
        sin = sin[0]
    return torch.ops.trtllm.minimax_h3_v2_vae_qk_norm_rope_fp16_u2(
        qkv, cos, sin, float(eps), int(num_heads), int(head_dim)
    )


apply_vae_qk_norm_rope = apply_vae_qk_norm_rope_fp16


# =============================================================================
# 2. Fused Video VAE RMSNorm -> FP16 / BF16 (D=2048)
# =============================================================================


@triton.jit
def _minimax_h3_vae_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_EXACT_POW2: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    eps,
):
    """Single-pass FP32 RMSNorm reading FP32/FP16/BF16 residual and storing ``out_ptr`` dtype."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    inv_D = 1.0 / D
    out_ty = out_ptr.dtype.element_ty

    if IS_EXACT_POW2:
        w = tl.load(w_ptr + cols).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off).to(tl.float32)
                inv_rms = tl.rsqrt(tl.sum(xv * xv, axis=0) * inv_D + eps)
                tl.store(out_ptr + off, (xv * inv_rms * w).to(out_ty))
    else:
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
                inv_rms = tl.rsqrt(tl.sum(xv * xv, axis=0) * inv_D + eps)
                tl.store(out_ptr + off, (xv * inv_rms * w).to(out_ty), mask=mask)


def launch_vae_rmsnorm_fp16(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    *,
    rows_per_program: int = _DEFAULT_NORM_ROWS_PER_PROG,
    num_warps: int = _DEFAULT_NORM_NUM_WARPS,
) -> None:
    """Launch vectorized RMSNorm converting ``x`` into ``out`` (FP16 or BF16)."""
    x_c = x.contiguous()
    w_c = weight.contiguous()
    dim = x_c.shape[-1]
    num_rows = x_c.numel() // dim
    if num_rows == 0:
        return
    block_d = triton.next_power_of_2(dim)
    grid = (triton.cdiv(num_rows, rows_per_program),)
    _minimax_h3_vae_rmsnorm_kernel[grid](
        x_c,
        w_c,
        out,
        num_rows,
        D=dim,
        BLOCK_D=block_d,
        IS_EXACT_POW2=(dim == block_d),
        ROWS_PER_PROG=rows_per_program,
        eps=float(eps),
        num_warps=num_warps,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_rmsnorm_fp16_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_rmsnorm_fp16_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("x must be a CUDA FP32, FP16, or BF16 tensor")
    if weight.device != x.device or weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight must be a 1D tensor matching x.shape[-1] on x.device")
    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    launch_vae_rmsnorm_fp16(x, weight, out, eps)
    return out


@_vae_rmsnorm_fp16_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x.new_empty(x.shape, dtype=torch.float16)


def apply_vae_rmsnorm_fp16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute FP32 RMSNorm of FP32/FP16/BF16 ``x`` and emit contiguous FP16 output."""
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise ValueError("MiniMax-H3 fused Video VAE RMSNorm does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_rmsnorm_fp16_u2(x, weight, float(eps))


# =============================================================================
# 3. Fused Video VAE Scaled-Residual + RMSNorm -> (x1, m) (CuTe-DSL 256b + Triton)
# =============================================================================


@triton.jit
def _minimax_h3_vae_scale_resid_rmsnorm_kernel(
    x_ptr,
    a_ptr,
    scale_ptr,
    w_ptr,
    x1_ptr,
    m_ptr,
    M,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_EXACT_POW2: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    eps,
):
    """Single-pass ``x1 = x + a * scale`` (in x's dtype) + ``m = rmsnorm(x1, w, eps)``."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    inv_D = 1.0 / D
    m_ty = m_ptr.dtype.element_ty

    if IS_EXACT_POW2:
        s = tl.load(scale_ptr + cols).to(tl.float32)
        w = tl.load(w_ptr + cols).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off).to(tl.float32)
                av = tl.load(a_ptr + off).to(tl.float32)
                x1 = xv + av * s
                tl.store(x1_ptr + off, x1.to(x1_ptr.dtype.element_ty))
                inv_rms = tl.rsqrt(tl.sum(x1 * x1, axis=0) * inv_D + eps)
                tl.store(m_ptr + off, (x1 * inv_rms * w).to(m_ty))
    else:
        mask = cols < D
        s = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
                av = tl.load(a_ptr + off, mask=mask, other=0.0).to(tl.float32)
                x1 = xv + av * s
                tl.store(x1_ptr + off, x1.to(x1_ptr.dtype.element_ty), mask=mask)
                inv_rms = tl.rsqrt(tl.sum(x1 * x1, axis=0) * inv_D + eps)
                tl.store(m_ptr + off, (x1 * inv_rms * w).to(m_ty), mask=mask)


def launch_vae_scale_resid_rmsnorm_triton(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    x1_out: torch.Tensor,
    m_out: torch.Tensor,
    eps: float,
    *,
    rows_per_program: int = _DEFAULT_NORM_ROWS_PER_PROG,
    num_warps: int = _DEFAULT_NORM_NUM_WARPS,
) -> None:
    """Launch Triton fallback fused scaled-residual + RMSNorm kernel."""
    _validate_vae_scale_resid_rmsnorm_inputs(x, a, scale, weight)
    x_c = x.contiguous()
    a_c = a.contiguous()
    s_c = scale.contiguous()
    w_c = weight.contiguous()
    dim = x_c.shape[-1]
    num_rows = x_c.numel() // dim
    if num_rows == 0:
        return
    block_d = triton.next_power_of_2(dim)
    grid = (triton.cdiv(num_rows, rows_per_program),)
    _minimax_h3_vae_scale_resid_rmsnorm_kernel[grid](
        x_c,
        a_c,
        s_c,
        w_c,
        x1_out,
        m_out,
        num_rows,
        D=dim,
        BLOCK_D=block_d,
        IS_EXACT_POW2=(dim == block_d),
        ROWS_PER_PROG=rows_per_program,
        eps=float(eps),
        num_warps=num_warps,
    )


launch_vae_scale_resid_rmsnorm_fp16 = launch_vae_scale_resid_rmsnorm_triton


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_resid_rmsnorm_fp16_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_scale_resid_rmsnorm_fp16_op(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_vae_scale_resid_rmsnorm_inputs(x, a, scale, weight)
    x1 = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    m = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    launch_vae_scale_resid_rmsnorm_triton(x, a, scale, weight, x1, m, eps)
    return x1, m


@_vae_scale_resid_rmsnorm_fp16_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), x.new_empty(x.shape, dtype=torch.float16)


def _ensure_aligned_32(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    if (t.data_ptr() & 31) != 0:
        t = t.clone()
    return t


def _can_use_cute_norm(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype,
) -> bool:
    return (
        vae_scale_resid_rmsnorm_cute_available()
        and x.is_cuda
        and x.dtype == torch.float32
        and a.dtype in (torch.float16, torch.bfloat16)
        and out_dtype in (torch.float16, torch.bfloat16)
        and scale.dtype == torch.float32
        and weight.dtype == torch.float32
        and x.shape[-1] == _CUTE_NORM_D
        and x.numel() > 0
    )


def launch_vae_scale_resid_rmsnorm_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    x1_out: torch.Tensor,
    m_out: torch.Tensor,
    eps: float,
) -> None:
    """Launch 256-bit SM100 CuTe-DSL ``scale_resid_rmsnorm`` (``D=2048``)."""
    x_c = _ensure_aligned_32(x).view(-1, _CUTE_NORM_D)
    a_c = _ensure_aligned_32(a).view(-1, _CUTE_NORM_D)
    s_c = _ensure_aligned_32(scale).view(_CUTE_NORM_D)
    w_c = _ensure_aligned_32(weight).view(_CUTE_NORM_D)
    x1_c = x1_out.view(-1, _CUTE_NORM_D)
    m_c = m_out.view(-1, _CUTE_NORM_D)
    fn = _get_compiled_cute_norm(
        x_c.device,
        a_c.dtype == torch.bfloat16,
        m_c.dtype == torch.bfloat16,
    )
    fn(x_c, a_c, s_c, w_c, x1_c, m_c, float(eps))


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_resid_rmsnorm_cute_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_scale_resid_rmsnorm_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_is_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_vae_scale_resid_rmsnorm_inputs(x, a, scale, weight)
    out_dtype = torch.bfloat16 if out_is_bf16 else torch.float16
    x1 = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    m = torch.empty(x.shape, dtype=out_dtype, device=x.device)
    if _can_use_cute_norm(x, a, scale, weight, out_dtype):
        launch_vae_scale_resid_rmsnorm_cute(x, a, scale, weight, x1, m, eps)
    else:
        launch_vae_scale_resid_rmsnorm_triton(x, a, scale, weight, x1, m, eps)
    return x1, m


@_vae_scale_resid_rmsnorm_cute_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_is_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = torch.bfloat16 if out_is_bf16 else torch.float16
    return x.new_empty(x.shape), x.new_empty(x.shape, dtype=out_dtype)


def apply_vae_scale_resid_rmsnorm_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``x1 = x + a * scale`` and ``out_dtype`` ``rmsnorm(x1, w, eps)`` via 256-bit CuTe-DSL."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, scale, weight)):
        raise ValueError(
            "MiniMax-H3 fused Video VAE scaled-residual RMSNorm does not support autograd"
        )
    target_dtype = a.dtype if out_dtype is None else out_dtype
    if target_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported out_dtype={target_dtype}; expected fp16 or bf16")
    return torch.ops.trtllm.minimax_h3_v2_vae_scale_resid_rmsnorm_cute_u2(
        x, a, scale, weight, float(eps), target_dtype == torch.bfloat16
    )


def apply_vae_scale_resid_rmsnorm_fp16(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    use_cute_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``x1 = x + a * scale`` and FP16 ``rmsnorm(x1, weight, eps)`` in one pass."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, scale, weight)):
        raise ValueError(
            "MiniMax-H3 fused Video VAE scaled-residual RMSNorm does not support autograd"
        )
    if use_cute_norm:
        return apply_vae_scale_resid_rmsnorm_cute(x, a, scale, weight, eps, out_dtype=torch.float16)
    return torch.ops.trtllm.minimax_h3_v2_vae_scale_resid_rmsnorm_fp16_u2(
        x, a, scale, weight, float(eps)
    )


# =============================================================================
# 4. Fused Video VAE Scaled-Residual Add (Final Block Exit / Standalone)
# =============================================================================


@triton.jit
def _minimax_h3_vae_scale_resid_add_kernel(
    x_ptr,
    a_ptr,
    scale_ptr,
    out_ptr,
    M,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_EXACT_POW2: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    """Vectorized ``out = x + a * scale`` in FP32, preserving ``x`` dtype."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    if IS_EXACT_POW2:
        s = tl.load(scale_ptr + cols).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off).to(tl.float32)
                av = tl.load(a_ptr + off).to(tl.float32)
                tl.store(out_ptr + off, (xv + av * s).to(out_ptr.dtype.element_ty))
    else:
        mask = cols < D
        s = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        for r in range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + r
            if row < M:
                off = row.to(tl.int64) * D + cols
                xv = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
                av = tl.load(a_ptr + off, mask=mask, other=0.0).to(tl.float32)
                tl.store(out_ptr + off, (xv + av * s).to(out_ptr.dtype.element_ty), mask=mask)


def launch_vae_scale_resid_add(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    *,
    rows_per_program: int = _DEFAULT_ADD_ROWS_PER_PROG,
    num_warps: int = _DEFAULT_ADD_NUM_WARPS,
) -> None:
    """Launch vectorized ``out = x + a * scale`` kernel."""
    x_c = x.contiguous()
    a_c = a.contiguous()
    s_c = scale.contiguous()
    dim = x_c.shape[-1]
    num_rows = x_c.numel() // dim
    if num_rows == 0:
        return
    block_d = triton.next_power_of_2(dim)
    grid = (triton.cdiv(num_rows, rows_per_program),)
    _minimax_h3_vae_scale_resid_add_kernel[grid](
        x_c,
        a_c,
        s_c,
        out,
        num_rows,
        D=dim,
        BLOCK_D=block_d,
        IS_EXACT_POW2=(dim == block_d),
        ROWS_PER_PROG=rows_per_program,
        num_warps=num_warps,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_resid_add_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_scale_resid_add_op(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("x must be a CUDA FP32, FP16, or BF16 tensor")
    if (
        a.shape != x.shape
        or a.device != x.device
        or a.dtype
        not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        )
    ):
        raise ValueError("a must match x.shape and device with FP32, FP16, or BF16 dtype")
    if scale.device != x.device or scale.ndim != 1 or scale.shape[0] != x.shape[-1]:
        raise ValueError("scale must be a 1D tensor matching x.shape[-1] on x.device")
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    launch_vae_scale_resid_add(x, a, scale, out)
    return out


@_vae_scale_resid_add_op.register_fake
def _(x: torch.Tensor, a: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape)


def apply_vae_scale_resid_add(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Compute ``x + a * scale`` in FP32, returning ``x.dtype``."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, scale)):
        raise ValueError("MiniMax-H3 fused Video VAE scaled-residual add does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_scale_resid_add_u2(x, a, scale)


# =============================================================================
# 5. Vectorized FP16/BF16 Triton SwiGLU (diffusers convention: second half is gate)
# =============================================================================


@triton.jit
def _minimax_h3_vae_swiglu_fp16_kernel(
    y_ptr,
    out_ptr,
    M,
    in_row_stride,
    out_row_stride,
    half_col_offset,
    BLOCK_N: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    IS_DIVISIBLE: tl.constexpr,
):
    """Vectorized diffusers SwiGLU: ``out = y[..., :N] * silu(y[..., N:])``."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    out_ty = out_ptr.dtype.element_ty

    if IS_DIVISIBLE:
        for r in range(ROWS_PER_PROG):
            row = pid_m * ROWS_PER_PROG + r
            if row < M:
                row64 = row.to(tl.int64)
                in_base = row64 * in_row_stride + cols
                a = tl.load(y_ptr + in_base).to(tl.float32)
                g = tl.load(y_ptr + in_base + half_col_offset).to(tl.float32)
                out = a * (g * tl.sigmoid(g))
                tl.store(out_ptr + row64 * out_row_stride + cols, out.to(out_ty))
    else:
        mask = cols < half_col_offset
        for r in range(ROWS_PER_PROG):
            row = pid_m * ROWS_PER_PROG + r
            if row < M:
                row64 = row.to(tl.int64)
                in_base = row64 * in_row_stride + cols
                a = tl.load(y_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
                g = tl.load(y_ptr + in_base + half_col_offset, mask=mask, other=0.0).to(tl.float32)
                out = a * (g * tl.sigmoid(g))
                tl.store(out_ptr + row64 * out_row_stride + cols, out.to(out_ty), mask=mask)


def launch_vae_swiglu_fp16(
    y: torch.Tensor,
    out: torch.Tensor,
    *,
    block_n: int = _DEFAULT_SWIGLU_BLOCK_N,
    rows_per_program: int = _DEFAULT_SWIGLU_ROWS_PER_PROG,
    num_warps: int = _DEFAULT_SWIGLU_NUM_WARPS,
) -> None:
    """Launch vectorized FP16/BF16 Triton diffusers SwiGLU kernel."""
    y_c = y.contiguous()
    two_n = y_c.shape[-1]
    half_n = two_n // 2
    num_rows = y_c.numel() // two_n
    if num_rows == 0 or half_n == 0:
        return
    grid = (
        triton.cdiv(num_rows, rows_per_program),
        triton.cdiv(half_n, block_n),
    )
    _minimax_h3_vae_swiglu_fp16_kernel[grid](
        y_c,
        out,
        num_rows,
        two_n,
        half_n,
        half_n,
        BLOCK_N=block_n,
        ROWS_PER_PROG=rows_per_program,
        IS_DIVISIBLE=(half_n % block_n == 0),
        num_warps=num_warps,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_swiglu_fp16_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_swiglu_fp16_op(y: torch.Tensor) -> torch.Tensor:
    if not y.is_cuda or y.dtype not in (torch.float16, torch.bfloat16) or y.shape[-1] % 2 != 0:
        raise ValueError("y must be a CUDA FP16/BF16 tensor with even last dimension")
    out_shape = (*y.shape[:-1], y.shape[-1] // 2)
    out = torch.empty(out_shape, dtype=y.dtype, device=y.device)
    launch_vae_swiglu_fp16(y, out)
    return out


@_vae_swiglu_fp16_op.register_fake
def _(y: torch.Tensor) -> torch.Tensor:
    return y.new_empty((*y.shape[:-1], y.shape[-1] // 2), dtype=y.dtype)


def apply_vae_swiglu_fp16(y: torch.Tensor) -> torch.Tensor:
    """Apply vectorized FP16/BF16 diffusers SwiGLU ``a * silu(gate)`` to ``y`` ``[..., 2*I]``."""
    if torch.is_grad_enabled() and y.requires_grad:
        raise ValueError("MiniMax-H3 fused Video VAE SwiGLU does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_swiglu_fp16_u2(y)


# =============================================================================
# 6. Fused Single-Pass Bit-Exact FP16/BF16 [B, 3, T, H, W] -> uint8 [B, T, H, W, 3]
# =============================================================================

_DEFAULT_PIXEL_UINT8_BLOCK_P = 1024
_DEFAULT_PIXEL_UINT8_NUM_WARPS = 8


@triton.jit
def _denorm_clamp_to_uint8_ptx(v, s, m, BLOCK_P: tl.constexpr):
    """Bit-exact IEEE-754 non-FMA ``((v * s + m).clamp(0, 1) * 255).round().to(uint8)``."""
    z = tl.zeros([BLOCK_P], dtype=tl.float32)
    s_vec = z + s
    m_vec = z + m
    q_u32 = tl.inline_asm_elementwise(
        asm="""{
            .reg .f32 t0, t1, t2, t3, c0, c1, c255;
            mov.f32 c0, 0f00000000;
            mov.f32 c1, 0f3f800000;
            mov.f32 c255, 0f437f0000;
            mul.rn.f32 t0, $1, $2;
            add.rn.f32 t1, t0, $3;
            max.f32 t2, t1, c0;
            min.f32 t2, t2, c1;
            mul.rn.f32 t3, t2, c255;
            cvt.rni.u32.f32 $0, t3;
        }""",
        constraints="=r,f,f,f",
        args=[v, s_vec, m_vec],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    return q_u32.to(tl.uint8)


@triton.jit
def _minimax_h3_vae_pixel_denorm_to_uint8_nhwc_kernel(
    x_ptr,
    out_ptr,
    n_pix,
    batch_stride,
    plane_stride,
    m0,
    m1,
    m2,
    s0,
    s1,
    s2,
    BLOCK_P: tl.constexpr,
):
    """Single-pass bit-exact FP16/BF16 [B, 3, T, H, W] -> uint8 [B, T, H, W, 3]."""
    pid_p = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)
    offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    mask = offs < n_pix

    in_base = pid_b * batch_stride + offs
    v0 = tl.load(x_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
    v1 = tl.load(x_ptr + in_base + plane_stride, mask=mask, other=0.0).to(tl.float32)
    v2 = tl.load(x_ptr + in_base + 2 * plane_stride, mask=mask, other=0.0).to(tl.float32)

    rq = _denorm_clamp_to_uint8_ptx(v0, s0, m0, BLOCK_P)
    gq = _denorm_clamp_to_uint8_ptx(v1, s1, m1, BLOCK_P)
    bq = _denorm_clamp_to_uint8_ptx(v2, s2, m2, BLOCK_P)

    out_base = (pid_b * n_pix + offs) * 3
    tl.store(out_ptr + out_base, rq, mask=mask)
    tl.store(out_ptr + out_base + 1, gq, mask=mask)
    tl.store(out_ptr + out_base + 2, bq, mask=mask)


def launch_vae_pixel_denorm_to_uint8_nhwc(
    video: torch.Tensor,
    out: torch.Tensor,
    m0: float,
    m1: float,
    m2: float,
    s0: float,
    s1: float,
    s2: float,
    *,
    block_p: int = _DEFAULT_PIXEL_UINT8_BLOCK_P,
    num_warps: int = _DEFAULT_PIXEL_UINT8_NUM_WARPS,
) -> None:
    """Launch fused single-pass FP16/BF16 [B, 3, T, H, W] -> uint8 [B, T, H, W, 3] kernel.

    Zero-copy fast path accepts both contiguous tensors and ``T``-sliced views (e.g.
    ``dec[:, :, :-pad_frames]``) where ``(T, H, W)`` remain densely packed per channel plane.
    """
    bsz, _, frames, h, w = video.shape
    n_pix = frames * h * w
    if bsz == 0 or n_pix == 0:
        return
    st = video.stride()
    inner_dense = (
        (w <= 1 or st[4] == 1) and (h <= 1 or st[3] == w) and (frames <= 1 or st[2] == h * w)
    )
    if inner_dense:
        video_in = video
        batch_stride = st[0]
        plane_stride = st[1]
    else:
        video_in = video.contiguous()
        batch_stride = 3 * n_pix
        plane_stride = n_pix
    grid = (triton.cdiv(n_pix, block_p), bsz)
    _minimax_h3_vae_pixel_denorm_to_uint8_nhwc_kernel[grid](
        video_in,
        out,
        n_pix,
        batch_stride,
        plane_stride,
        float(m0),
        float(m1),
        float(m2),
        float(s0),
        float(s1),
        float(s2),
        BLOCK_P=block_p,
        num_warps=num_warps,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_pixel_denorm_to_uint8_nhwc_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_pixel_denorm_to_uint8_nhwc_op(
    video: torch.Tensor,
    m0: float,
    m1: float,
    m2: float,
    s0: float,
    s1: float,
    s2: float,
) -> torch.Tensor:
    if (
        not video.is_cuda
        or video.dtype not in (torch.float16, torch.bfloat16)
        or video.ndim != 5
        or video.shape[1] != 3
    ):
        raise ValueError("video must be a CUDA FP16/BF16 tensor of shape [B, 3, T, H, W]")
    bsz, _, frames, h, w = video.shape
    out = torch.empty((bsz, frames, h, w, 3), dtype=torch.uint8, device=video.device)
    launch_vae_pixel_denorm_to_uint8_nhwc(video, out, m0, m1, m2, s0, s1, s2)
    return out


@_vae_pixel_denorm_to_uint8_nhwc_op.register_fake
def _(
    video: torch.Tensor,
    m0: float,
    m1: float,
    m2: float,
    s0: float,
    s1: float,
    s2: float,
) -> torch.Tensor:
    bsz, _, frames, h, w = video.shape
    return video.new_empty((bsz, frames, h, w, 3), dtype=torch.uint8)


def apply_vae_pixel_denorm_to_uint8_nhwc(
    video: torch.Tensor,
    pixel_mean: tuple[float, float, float],
    pixel_std: tuple[float, float, float],
) -> torch.Tensor:
    """Single-pass bit-exact FP16/BF16 [B, 3, T, H, W] -> uint8 [B, T, H, W, 3] denorm+quantize."""
    if torch.is_grad_enabled() and video.requires_grad:
        raise ValueError("MiniMax-H3 fused Video VAE pixel denorm does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_pixel_denorm_to_uint8_nhwc_u2(
        video,
        float(pixel_mean[0]),
        float(pixel_mean[1]),
        float(pixel_mean[2]),
        float(pixel_std[0]),
        float(pixel_std[1]),
        float(pixel_std[2]),
    )


# =============================================================================
# 7. Single-Pass Bit-Exact Fused 2D Spatial Stitch + Temporal Blend
# =============================================================================

_DEFAULT_STITCH_BLOCK_X = 256
_DEFAULT_STITCH_TILE_Y = 8
_DEFAULT_STITCH_NUM_WARPS = 4


def build_vae_stitch_segments_1d(
    tile_len: int,
    num_tiles: int,
    overlaps: list[int] | tuple[int, ...],
    block_size: int,
) -> tuple[list[tuple[int, int, int, int, int, int, int]], int] | None:
    """Partition 1D stitched axis into homogeneous coalesced segments <= ``block_size``.

    Returns ``(segments, out_len)`` where each segment tuple is
    ``(out_start, seg_len, idx0, local0, idx1, local1, weight_off)`` with ``idx1 == -1`` for
    non-overlap segments, or ``None`` if any tile experiences 3-way overlap or invalid geometry.
    """
    if tile_len <= 0 or num_tiles <= 0 or block_size <= 0:
        return None
    if len(overlaps) != max(0, num_tiles - 1):
        return None
    segments: list[tuple[int, int, int, int, int, int, int]] = []
    out_cursor = 0
    w_cursor = 0
    for idx in range(num_tiles):
        ov_left = int(overlaps[idx - 1]) if idx > 0 else 0
        ov_right = int(overlaps[idx]) if idx < num_tiles - 1 else 0
        if ov_left < 0 or ov_right < 0 or ov_left + ov_right > tile_len:
            return None
        non_ov = tile_len - ov_left - ov_right
        sub = 0
        while sub < non_ov:
            chunk = min(block_size, non_ov - sub)
            segments.append((out_cursor + sub, chunk, idx, ov_left + sub, -1, 0, 0))
            sub += chunk
        out_cursor += non_ov

        if ov_right > 0:
            sub = 0
            while sub < ov_right:
                chunk = min(block_size, ov_right - sub)
                segments.append(
                    (
                        out_cursor + sub,
                        chunk,
                        idx,
                        tile_len - ov_right + sub,
                        idx + 1,
                        sub,
                        w_cursor + sub,
                    )
                )
                sub += chunk
            out_cursor += ov_right
            w_cursor += ov_right
    return segments, out_cursor


class VaeStitchPlan:
    """Cached GPU segment tables and 1D blend weights for single-pass 2D+temporal stitching."""

    __slots__ = (
        "rows",
        "cols",
        "tile_h",
        "tile_w",
        "out_h",
        "out_w",
        "block_x",
        "tile_y",
        "dtype",
        "device",
        "x_segs",
        "y_segs",
        "x_w_a",
        "x_w_b",
        "y_w_a",
        "y_w_b",
        "num_x_blocks",
        "num_y_blocks",
    )

    def __init__(
        self,
        *,
        rows: int,
        cols: int,
        tile_h: int,
        tile_w: int,
        out_h: int,
        out_w: int,
        block_x: int,
        tile_y: int,
        dtype: torch.dtype,
        device: torch.device,
        x_segs: torch.Tensor,
        y_segs: torch.Tensor,
        x_w_a: torch.Tensor,
        x_w_b: torch.Tensor,
        y_w_a: torch.Tensor,
        y_w_b: torch.Tensor,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.tile_h = tile_h
        self.tile_w = tile_w
        self.out_h = out_h
        self.out_w = out_w
        self.block_x = block_x
        self.tile_y = tile_y
        self.dtype = dtype
        self.device = device
        self.x_segs = x_segs
        self.y_segs = y_segs
        self.x_w_a = x_w_a
        self.x_w_b = x_w_b
        self.y_w_a = y_w_a
        self.y_w_b = y_w_b
        self.num_x_blocks = int(x_segs.shape[0])
        self.num_y_blocks = int(y_segs.shape[0])


def build_vae_stitch_plan(
    *,
    rows: int,
    cols: int,
    tile_h: int,
    tile_w: int,
    y_overlaps: list[int] | tuple[int, ...],
    x_overlaps: list[int] | tuple[int, ...],
    weight_provider,
    dtype: torch.dtype,
    device: torch.device,
    block_x: int = _DEFAULT_STITCH_BLOCK_X,
    tile_y: int = _DEFAULT_STITCH_TILE_Y,
) -> VaeStitchPlan | None:
    """Build GPU segment tables and exact 1D blend weights (via ``weight_provider(ov)``)."""
    x_res = build_vae_stitch_segments_1d(tile_w, cols, x_overlaps, block_x)
    y_res = build_vae_stitch_segments_1d(tile_h, rows, y_overlaps, tile_y)
    if x_res is None or y_res is None:
        return None
    x_seg_list, out_w = x_res
    y_seg_list, out_h = y_res

    def _concat_weights(ovs: list[int] | tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        wa_parts: list[torch.Tensor] = []
        wb_parts: list[torch.Tensor] = []
        for ov in ovs:
            ov_i = int(ov)
            if ov_i > 0:
                wa, wb = weight_provider(ov_i, dtype, device)
                wa_parts.append(wa.to(device=device, dtype=dtype).reshape(-1))
                wb_parts.append(wb.to(device=device, dtype=dtype).reshape(-1))
        if not wa_parts:
            ones = torch.ones((1,), dtype=dtype, device=device)
            zeros = torch.zeros((1,), dtype=dtype, device=device)
            return ones, zeros
        return torch.cat(wa_parts, dim=0).contiguous(), torch.cat(wb_parts, dim=0).contiguous()

    x_w_a, x_w_b = _concat_weights(x_overlaps)
    y_w_a, y_w_b = _concat_weights(y_overlaps)
    x_segs = torch.tensor(x_seg_list, dtype=torch.int32, device=device).contiguous()
    y_segs = torch.tensor(y_seg_list, dtype=torch.int32, device=device).contiguous()
    return VaeStitchPlan(
        rows=rows,
        cols=cols,
        tile_h=tile_h,
        tile_w=tile_w,
        out_h=out_h,
        out_w=out_w,
        block_x=block_x,
        tile_y=tile_y,
        dtype=dtype,
        device=device,
        x_segs=x_segs,
        y_segs=y_segs,
        x_w_a=x_w_a,
        x_w_b=x_w_b,
        y_w_a=y_w_a,
        y_w_b=y_w_b,
    )


@triton.jit
def _load_and_xblend_row(
    local_ptr,
    recv_ptr,
    is_recv0,
    base0,
    has_c1,
    is_recv1,
    base1,
    wx0,
    wx1,
    dx,
    x_mask,
    OUT_DTYPE: tl.constexpr,
):
    if is_recv0 != 0:
        v0 = tl.load(recv_ptr + base0 + dx, mask=x_mask, other=0.0)
    else:
        v0 = tl.load(local_ptr + base0 + dx, mask=x_mask, other=0.0)
    res = v0
    if has_c1:
        if is_recv1 != 0:
            v1 = tl.load(recv_ptr + base1 + dx, mask=x_mask, other=0.0)
        else:
            v1 = tl.load(local_ptr + base1 + dx, mask=x_mask, other=0.0)
        p0 = (v0.to(tl.float32) * wx0.to(tl.float32)).to(OUT_DTYPE)
        p1 = (v1.to(tl.float32) * wx1.to(tl.float32)).to(OUT_DTYPE)
        res = (p0.to(tl.float32) + p1.to(tl.float32)).to(OUT_DTYPE)
    return res


@triton.jit
def _minimax_h3_vae_fused_stitch_clip_kernel(
    local_ptr,
    recv_ptr,
    prev_ov_ptr,
    out_ptr,
    next_ov_ptr,
    tile_map_ptr,
    x_segs_ptr,
    y_segs_ptr,
    x_w_a_ptr,
    x_w_b_ptr,
    y_w_a_ptr,
    y_w_b_ptr,
    t_w_a_ptr,
    t_w_b_ptr,
    B,
    COLS,
    T_CLIP,
    TILE_H,
    TILE_W,
    OUT_H,
    OUT_W,
    OUT_TOTAL_FRAMES,
    PREV_OV_LEN,
    NEXT_OV_LEN,
    N0_FRAMES,
    N_ACTIVE,
    T0_START,
    T1_START,
    OUT_FRAME_OFFSET,
    HAS_PREV_OV,
    PREV_OV_START,
    BLEND_T,
    IS_LAST_CLIP,
    CHANNELS: tl.constexpr,
    BLOCK_X: tl.constexpr,
    TILE_Y: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Single-pass bit-exact 2D tile stitch + temporal blend directly into final output buffer.

    Every CTA operates on one homogeneous ``(x_segment, y_segment, batch, active_frame)`` block
    with 100% coalesced vector loads/stores and zero intra-warp branch divergence. Uses exact
    two-step ``OUT_DTYPE`` rounding matching eager PyTorch ``a * (1 - w) + b * w``.
    """
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    pid_bf = tl.program_id(2)
    zero64 = (pid_x * 0).to(tl.int64)

    b = (pid_bf // N_ACTIVE).to(tl.int64)
    f_idx = pid_bf % N_ACTIVE

    is_j0 = f_idx < N0_FRAMES
    ov_idx = f_idx - N0_FRAMES
    src_t = tl.where(is_j0, T0_START + f_idx, T1_START + ov_idx).to(tl.int64)
    dst_is_out = is_j0 | (IS_LAST_CLIP != 0)
    dst_t_i32 = tl.where(
        is_j0,
        OUT_FRAME_OFFSET + f_idx,
        tl.where(IS_LAST_CLIP != 0, OUT_FRAME_OFFSET + N0_FRAMES + ov_idx, ov_idx),
    )
    frame_valid = tl.where(dst_is_out, dst_t_i32 < OUT_TOTAL_FRAMES, dst_t_i32 < NEXT_OV_LEN)

    if frame_valid:
        dst_t = dst_t_i32.to(tl.int64)
        do_t_blend = is_j0 & (HAS_PREV_OV != 0) & (f_idx < BLEND_T)
        tw_idx = tl.where(do_t_blend, f_idx, 0)
        wt0 = tl.load(t_w_a_ptr + tw_idx).to(tl.float32)
        wt1 = tl.load(t_w_b_ptr + tw_idx).to(tl.float32)

        xs_base = pid_x * 7
        out_x0 = tl.load(x_segs_ptr + xs_base + 0)
        xlen = tl.load(x_segs_ptr + xs_base + 1)
        c0 = tl.load(x_segs_ptr + xs_base + 2)
        lx0 = tl.load(x_segs_ptr + xs_base + 3)
        c1 = tl.load(x_segs_ptr + xs_base + 4)
        lx1 = tl.load(x_segs_ptr + xs_base + 5)
        xw_off = tl.load(x_segs_ptr + xs_base + 6)

        ys_base = pid_y * 7
        out_y0 = tl.load(y_segs_ptr + ys_base + 0)
        ylen = tl.load(y_segs_ptr + ys_base + 1)
        r0 = tl.load(y_segs_ptr + ys_base + 2)
        ly0 = tl.load(y_segs_ptr + ys_base + 3)
        r1 = tl.load(y_segs_ptr + ys_base + 4)
        ly1 = tl.load(y_segs_ptr + ys_base + 5)
        yw_off = tl.load(y_segs_ptr + ys_base + 6)

        has_c1 = c1 >= 0
        has_r1 = r1 >= 0
        c1_safe = tl.where(has_c1, c1, c0)
        r1_safe = tl.where(has_r1, r1, r0)

        dx = tl.arange(0, BLOCK_X).to(tl.int64)
        x_mask = dx < xlen
        xw_mask = x_mask & has_c1
        wx0 = tl.load(x_w_a_ptr + xw_off.to(tl.int64) + dx, mask=xw_mask, other=0.0)
        wx1 = tl.load(x_w_b_ptr + xw_off.to(tl.int64) + dx, mask=xw_mask, other=0.0)

        idx_00 = (r0 * COLS + c0) * 2
        ir_00 = tl.load(tile_map_ptr + idx_00 + 0)
        sl_00 = tl.load(tile_map_ptr + idx_00 + 1).to(tl.int64)

        idx_01 = (r0 * COLS + c1_safe) * 2
        ir_01 = tl.load(tile_map_ptr + idx_01 + 0)
        sl_01 = tl.load(tile_map_ptr + idx_01 + 1).to(tl.int64)

        idx_10 = (r1_safe * COLS + c0) * 2
        ir_10 = tl.load(tile_map_ptr + idx_10 + 0)
        sl_10 = tl.load(tile_map_ptr + idx_10 + 1).to(tl.int64)

        idx_11 = (r1_safe * COLS + c1_safe) * 2
        ir_11 = tl.load(tile_map_ptr + idx_11 + 0)
        sl_11 = tl.load(tile_map_ptr + idx_11 + 1).to(tl.int64)

        B64 = zero64 + B
        TW64 = zero64 + TILE_W
        THW64 = (zero64 + TILE_H) * TW64
        T_STRIDE_C = (zero64 + T_CLIP) * THW64
        T_STRIDE_N = CHANNELS * T_STRIDE_C

        OW64 = zero64 + OUT_W
        OHW64 = (zero64 + OUT_H) * OW64
        OUT_STRIDE_C = (zero64 + OUT_TOTAL_FRAMES) * OHW64
        OUT_STRIDE_B = CHANNELS * OUT_STRIDE_C

        POV_STRIDE_C = (zero64 + PREV_OV_LEN) * OHW64
        POV_STRIDE_B = CHANNELS * POV_STRIDE_C
        NOV_STRIDE_C = (zero64 + NEXT_OV_LEN) * OHW64
        NOV_STRIDE_B = CHANNELS * NOV_STRIDE_C

        t_off = src_t * THW64
        b_00 = (sl_00 * B64 + b) * T_STRIDE_N + t_off
        b_01 = (sl_01 * B64 + b) * T_STRIDE_N + t_off
        b_10 = (sl_10 * B64 + b) * T_STRIDE_N + t_off
        b_11 = (sl_11 * B64 + b) * T_STRIDE_N + t_off

        lx0_64 = lx0.to(tl.int64)
        lx1_64 = lx1.to(tl.int64)
        ly0_64 = ly0.to(tl.int64)
        ly1_64 = ly1.to(tl.int64)
        ox0_64 = out_x0.to(tl.int64)
        oy0_64 = out_y0.to(tl.int64)
        pov_t = (PREV_OV_START + f_idx).to(tl.int64)

        for dy in range(TILE_Y):
            if dy < ylen:
                dy64 = zero64 + dy
                yw_idx = tl.where(has_r1, yw_off + dy, 0)
                wy0 = tl.load(y_w_a_ptr + yw_idx).to(tl.float32)
                wy1 = tl.load(y_w_b_ptr + yw_idx).to(tl.float32)

                row_y0_off = (ly0_64 + dy64) * TW64
                row_y1_off = (ly1_64 + dy64) * TW64
                out_yx_off = (oy0_64 + dy64) * OW64 + ox0_64

                for c in tl.static_range(CHANNELS):
                    c_tile_off = c * T_STRIDE_C
                    if has_r1 and has_c1:
                        # Eager _stitch_tiles first y-blends raw top-right and
                        # bottom-right, then x-blends raw bottom-left into it.
                        # The raw top-left tile must not contribute here.
                        top_right = _load_and_xblend_row(
                            local_ptr,
                            recv_ptr,
                            ir_01,
                            b_01 + c_tile_off + row_y0_off + lx1_64,
                            False,
                            ir_01,
                            b_01,
                            wx0,
                            wx1,
                            dx,
                            x_mask,
                            OUT_DTYPE=OUT_DTYPE,
                        )
                        bottom_right = _load_and_xblend_row(
                            local_ptr,
                            recv_ptr,
                            ir_11,
                            b_11 + c_tile_off + row_y1_off + lx1_64,
                            False,
                            ir_11,
                            b_11,
                            wx0,
                            wx1,
                            dx,
                            x_mask,
                            OUT_DTYPE=OUT_DTYPE,
                        )
                        bottom_left = _load_and_xblend_row(
                            local_ptr,
                            recv_ptr,
                            ir_10,
                            b_10 + c_tile_off + row_y1_off + lx0_64,
                            False,
                            ir_10,
                            b_10,
                            wx0,
                            wx1,
                            dx,
                            x_mask,
                            OUT_DTYPE=OUT_DTYPE,
                        )
                        yp0 = (top_right.to(tl.float32) * wy0).to(OUT_DTYPE)
                        yp1 = (bottom_right.to(tl.float32) * wy1).to(OUT_DTYPE)
                        right = (yp0.to(tl.float32) + yp1.to(tl.float32)).to(OUT_DTYPE)
                        xp0 = (bottom_left.to(tl.float32) * wx0.to(tl.float32)).to(OUT_DTYPE)
                        xp1 = (right.to(tl.float32) * wx1.to(tl.float32)).to(OUT_DTYPE)
                        val = (xp0.to(tl.float32) + xp1.to(tl.float32)).to(OUT_DTYPE)
                    else:
                        val = _load_and_xblend_row(
                            local_ptr,
                            recv_ptr,
                            ir_00,
                            b_00 + c_tile_off + row_y0_off + lx0_64,
                            has_c1,
                            ir_01,
                            b_01 + c_tile_off + row_y0_off + lx1_64,
                            wx0,
                            wx1,
                            dx,
                            x_mask,
                            OUT_DTYPE=OUT_DTYPE,
                        )
                        if has_r1:
                            val1 = _load_and_xblend_row(
                                local_ptr,
                                recv_ptr,
                                ir_10,
                                b_10 + c_tile_off + row_y1_off + lx0_64,
                                has_c1,
                                ir_11,
                                b_11 + c_tile_off + row_y1_off + lx1_64,
                                wx0,
                                wx1,
                                dx,
                                x_mask,
                                OUT_DTYPE=OUT_DTYPE,
                            )
                            p0 = (val.to(tl.float32) * wy0).to(OUT_DTYPE)
                            p1 = (val1.to(tl.float32) * wy1).to(OUT_DTYPE)
                            val = (p0.to(tl.float32) + p1.to(tl.float32)).to(OUT_DTYPE)
                    if do_t_blend:
                        pov_off = b * POV_STRIDE_B + c * POV_STRIDE_C + pov_t * OHW64 + out_yx_off
                        pv = tl.load(prev_ov_ptr + pov_off + dx, mask=x_mask, other=0.0)
                        tp0 = (pv.to(tl.float32) * wt0).to(OUT_DTYPE)
                        tp1 = (val.to(tl.float32) * wt1).to(OUT_DTYPE)
                        val = (tp0.to(tl.float32) + tp1.to(tl.float32)).to(OUT_DTYPE)

                    if dst_is_out:
                        o_off = b * OUT_STRIDE_B + c * OUT_STRIDE_C + dst_t * OHW64 + out_yx_off
                        tl.store(out_ptr + o_off + dx, val, mask=x_mask)
                    else:
                        n_off = b * NOV_STRIDE_B + c * NOV_STRIDE_C + dst_t * OHW64 + out_yx_off
                        tl.store(next_ov_ptr + n_off + dx, val, mask=x_mask)


def launch_vae_fused_stitch_clip(
    plan: VaeStitchPlan,
    local_tiles: torch.Tensor,
    recv_tiles: torch.Tensor | None,
    tile_map: torch.Tensor,
    out_video: torch.Tensor,
    *,
    batch: int,
    t0_start: int,
    n0_frames: int,
    t1_start: int,
    n1_frames: int,
    out_frame_offset: int,
    is_last_clip: bool,
    prev_overlap: torch.Tensor | None = None,
    next_overlap: torch.Tensor | None = None,
    blend_t: int = 0,
    t_w_a: torch.Tensor | None = None,
    t_w_b: torch.Tensor | None = None,
    num_warps: int = _DEFAULT_STITCH_NUM_WARPS,
) -> None:
    """Launch single-pass bit-exact 2D tile stitch + temporal blend directly into ``out_video``."""
    n_active = n0_frames + n1_frames
    if batch <= 0 or n_active <= 0:
        return
    local_c = local_tiles.contiguous()
    recv_c = local_c if recv_tiles is None else recv_tiles.contiguous()
    channels = int(local_c.shape[1])
    t_clip = int(local_c.shape[2])
    out_total_frames = int(out_video.shape[2])

    has_prev_ov = 1 if (prev_overlap is not None and blend_t > 0) else 0
    prev_ov_c = out_video if prev_overlap is None else prev_overlap.contiguous()
    prev_ov_len = int(prev_ov_c.shape[2]) if prev_overlap is not None else 1
    prev_ov_start = max(0, prev_ov_len - blend_t) if has_prev_ov else 0

    next_ov_c = out_video if next_overlap is None else next_overlap.contiguous()
    next_ov_len = int(next_ov_c.shape[2]) if next_overlap is not None else 1

    if t_w_a is None or t_w_b is None:
        tw_a_c = plan.x_w_a
        tw_b_c = plan.x_w_b
    else:
        tw_a_c = t_w_a.contiguous()
        tw_b_c = t_w_b.contiguous()

    if local_c.dtype == torch.bfloat16:
        out_tl_dtype = tl.bfloat16
    elif local_c.dtype == torch.float16:
        out_tl_dtype = tl.float16
    else:
        raise ValueError(f"Unsupported stitch tile dtype {local_c.dtype}; expected fp16 or bf16")

    grid = (plan.num_x_blocks, plan.num_y_blocks, batch * n_active)
    _minimax_h3_vae_fused_stitch_clip_kernel[grid](
        local_c,
        recv_c,
        prev_ov_c,
        out_video,
        next_ov_c,
        tile_map,
        plan.x_segs,
        plan.y_segs,
        plan.x_w_a,
        plan.x_w_b,
        plan.y_w_a,
        plan.y_w_b,
        tw_a_c,
        tw_b_c,
        batch,
        plan.cols,
        t_clip,
        plan.tile_h,
        plan.tile_w,
        plan.out_h,
        plan.out_w,
        out_total_frames,
        prev_ov_len,
        next_ov_len,
        n0_frames,
        n_active,
        t0_start,
        t1_start,
        out_frame_offset,
        has_prev_ov,
        prev_ov_start,
        blend_t,
        1 if is_last_clip else 0,
        CHANNELS=channels,
        BLOCK_X=plan.block_x,
        TILE_Y=plan.tile_y,
        OUT_DTYPE=out_tl_dtype,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )


# =============================================================================
# E. Lossless FP32 Triton Audio VAE Depthwise 1D Resampling & Fused SnakeBeta
# =============================================================================


@triton.jit
def _minimax_h3_audio_vae_upsample1d_ncl_kernel(
    x_ptr,
    f_ptr,
    y_ptr,
    sx_b,
    sx_c,
    sx_l,
    sy_b,
    sy_c,
    sy_l,
    L_in,
    L_pad,
    L_out,
    pad,
    pad_left,
    ratio,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    T_MAX: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    o_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    o_mask = o_offs < L_out
    o_ct = o_offs + pad_left
    q = o_ct // STRIDE
    rem = o_ct % STRIDE

    base_x = pid_b.to(tl.int64) * sx_b + pid_c.to(tl.int64) * sx_c
    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)

    for tap in tl.static_range(T_MAX):
        k = rem + tap * STRIDE
        p = q - tap
        valid = o_mask & (k < K) & (p >= 0) & (p < L_pad)
        src_i = tl.minimum(tl.maximum(p - pad, 0), L_in - 1)
        xv = tl.load(x_ptr + base_x + src_i.to(tl.int64) * sx_l, mask=valid, other=0.0)
        fv = tl.load(f_ptr + k.to(tl.int64), mask=valid, other=0.0)
        acc += xv * fv

    acc = acc * ratio
    y_ptrs = (
        y_ptr + pid_b.to(tl.int64) * sy_b + pid_c.to(tl.int64) * sy_c + o_offs.to(tl.int64) * sy_l
    )
    tl.store(y_ptrs, acc, mask=o_mask)


@triton.jit
def _minimax_h3_audio_vae_upsample1d_snake_beta_ncl_kernel(
    x_ptr,
    f_ptr,
    alpha_exp_ptr,
    inv_beta_ptr,
    y_ptr,
    sx_b,
    sx_c,
    sx_l,
    sy_b,
    sy_c,
    sy_l,
    L_in,
    L_pad,
    L_out,
    pad,
    pad_left,
    ratio,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    T_MAX: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    o_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    o_mask = o_offs < L_out
    o_ct = o_offs + pad_left
    q = o_ct // STRIDE
    rem = o_ct % STRIDE

    base_x = pid_b.to(tl.int64) * sx_b + pid_c.to(tl.int64) * sx_c
    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)

    for tap in tl.static_range(T_MAX):
        k = rem + tap * STRIDE
        p = q - tap
        valid = o_mask & (k < K) & (p >= 0) & (p < L_pad)
        src_i = tl.minimum(tl.maximum(p - pad, 0), L_in - 1)
        xv = tl.load(x_ptr + base_x + src_i.to(tl.int64) * sx_l, mask=valid, other=0.0)
        fv = tl.load(f_ptr + k.to(tl.int64), mask=valid, other=0.0)
        acc += xv * fv

    u = acc * ratio
    a_val = tl.load(alpha_exp_ptr + pid_c)
    ib_val = tl.load(inv_beta_ptr + pid_c)
    s = tl.math.sin(u * a_val)
    y_val = u + ib_val * (s * s)

    y_ptrs = (
        y_ptr + pid_b.to(tl.int64) * sy_b + pid_c.to(tl.int64) * sy_c + o_offs.to(tl.int64) * sy_l
    )
    tl.store(y_ptrs, y_val, mask=o_mask)


@triton.jit
def _minimax_h3_audio_vae_lowpass1d_ncl_kernel(
    x_ptr,
    f_ptr,
    y_ptr,
    sx_b,
    sx_c,
    sx_l,
    sy_b,
    sy_c,
    sy_l,
    L_in,
    L_out,
    pad_left,
    DO_PAD: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    o_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    o_mask = o_offs < L_out
    base_x = pid_b.to(tl.int64) * sx_b + pid_c.to(tl.int64) * sx_c
    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)

    for tap in tl.static_range(K):
        p = o_offs * STRIDE + tap
        if DO_PAD:
            src_i = tl.minimum(tl.maximum(p - pad_left, 0), L_in - 1)
        else:
            src_i = p
        fk = tl.load(f_ptr + tap)
        xv = tl.load(x_ptr + base_x + src_i.to(tl.int64) * sx_l, mask=o_mask, other=0.0)
        acc += xv * fk

    y_ptrs = (
        y_ptr + pid_b.to(tl.int64) * sy_b + pid_c.to(tl.int64) * sy_c + o_offs.to(tl.int64) * sy_l
    )
    tl.store(y_ptrs, acc, mask=o_mask)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_audio_vae_upsample1d_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _audio_vae_upsample1d_op(
    x: torch.Tensor,
    filt: torch.Tensor,
    ratio: float,
    stride: int,
    pad: int,
    pad_left: int,
    pad_right: int,
) -> torch.Tensor:
    batch, channels, l_in = x.shape
    f_1d = filt.reshape(-1).contiguous()
    k_len = int(f_1d.numel())
    l_pad = l_in + 2 * pad
    l_ct = (l_pad - 1) * stride + k_len
    l_out = l_ct - pad_left - pad_right
    x_c = x if x.stride(2) == 1 else x.contiguous()
    out = torch.empty((batch, channels, l_out), dtype=x.dtype, device=x.device)
    t_max = (k_len + stride - 1) // stride

    block_l = 256
    grid = (triton.cdiv(l_out, block_l), channels, batch)
    _minimax_h3_audio_vae_upsample1d_ncl_kernel[grid](
        x_c,
        f_1d,
        out,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        l_in,
        l_pad,
        l_out,
        pad,
        pad_left,
        float(ratio),
        K=k_len,
        STRIDE=stride,
        T_MAX=t_max,
        BLOCK_L=block_l,
        num_warps=4,
    )
    return out


@_audio_vae_upsample1d_op.register_fake
def _(
    x: torch.Tensor,
    filt: torch.Tensor,
    ratio: float,
    stride: int,
    pad: int,
    pad_left: int,
    pad_right: int,
) -> torch.Tensor:
    del ratio
    batch, channels, l_in = x.shape
    k_len = int(filt.shape[-1])
    l_out = (l_in + 2 * pad - 1) * stride + k_len - pad_left - pad_right
    return torch.empty((batch, channels, l_out), dtype=x.dtype, device=x.device)


def apply_audio_vae_upsample1d(
    x: torch.Tensor,
    filt: torch.Tensor,
    *,
    ratio: float,
    stride: int,
    pad: int,
    pad_left: int,
    pad_right: int,
) -> torch.Tensor:
    """Fused FP32 Triton replicate-pad + scaled depthwise ConvTranspose1d + crop (NCL)."""
    return torch.ops.trtllm.minimax_h3_v2_audio_vae_upsample1d_u2(
        x, filt, float(ratio), int(stride), int(pad), int(pad_left), int(pad_right)
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_audio_vae_upsample1d_snake_beta_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _audio_vae_upsample1d_snake_beta_op(
    x: torch.Tensor,
    filt: torch.Tensor,
    alpha_exp: torch.Tensor,
    inv_beta: torch.Tensor,
    ratio: float,
    stride: int,
    pad: int,
    pad_left: int,
    pad_right: int,
) -> torch.Tensor:
    batch, channels, l_in = x.shape
    f_1d = filt.reshape(-1).contiguous()
    a_1d = alpha_exp.reshape(-1).contiguous()
    ib_1d = inv_beta.reshape(-1).contiguous()
    k_len = int(f_1d.numel())
    l_pad = l_in + 2 * pad
    l_ct = (l_pad - 1) * stride + k_len
    l_out = l_ct - pad_left - pad_right
    x_c = x if x.stride(2) == 1 else x.contiguous()
    out = torch.empty((batch, channels, l_out), dtype=x.dtype, device=x.device)
    t_max = (k_len + stride - 1) // stride

    block_l = 256
    grid = (triton.cdiv(l_out, block_l), channels, batch)
    _minimax_h3_audio_vae_upsample1d_snake_beta_ncl_kernel[grid](
        x_c,
        f_1d,
        a_1d,
        ib_1d,
        out,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        l_in,
        l_pad,
        l_out,
        pad,
        pad_left,
        float(ratio),
        K=k_len,
        STRIDE=stride,
        T_MAX=t_max,
        BLOCK_L=block_l,
        num_warps=4,
    )
    return out


@_audio_vae_upsample1d_snake_beta_op.register_fake
def _(
    x: torch.Tensor,
    filt: torch.Tensor,
    alpha_exp: torch.Tensor,
    inv_beta: torch.Tensor,
    ratio: float,
    stride: int,
    pad: int,
    pad_left: int,
    pad_right: int,
) -> torch.Tensor:
    del alpha_exp, inv_beta, ratio
    batch, channels, l_in = x.shape
    k_len = int(filt.shape[-1])
    l_out = (l_in + 2 * pad - 1) * stride + k_len - pad_left - pad_right
    return torch.empty((batch, channels, l_out), dtype=x.dtype, device=x.device)


def apply_audio_vae_upsample1d_snake_beta(
    x: torch.Tensor,
    filt: torch.Tensor,
    alpha_exp: torch.Tensor,
    inv_beta: torch.Tensor,
    *,
    ratio: float,
    stride: int,
    pad: int,
    pad_left: int,
    pad_right: int,
) -> torch.Tensor:
    """Fused FP32 Triton UpSample1d + SnakeBeta activation (NCL)."""
    return torch.ops.trtllm.minimax_h3_v2_audio_vae_upsample1d_snake_beta_u2(
        x,
        filt,
        alpha_exp,
        inv_beta,
        float(ratio),
        int(stride),
        int(pad),
        int(pad_left),
        int(pad_right),
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_audio_vae_lowpass1d_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _audio_vae_lowpass1d_op(
    x: torch.Tensor,
    filt: torch.Tensor,
    stride: int,
    pad_left: int,
    pad_right: int,
    do_pad: bool,
) -> torch.Tensor:
    batch, channels, l_in = x.shape
    f_1d = filt.reshape(-1).contiguous()
    k_len = int(f_1d.numel())
    l_eff = (l_in + pad_left + pad_right) if do_pad else l_in
    l_out = (l_eff - k_len) // stride + 1
    x_c = x if x.stride(2) == 1 else x.contiguous()
    out = torch.empty((batch, channels, l_out), dtype=x.dtype, device=x.device)

    block_l = 256
    grid = (triton.cdiv(l_out, block_l), channels, batch)
    _minimax_h3_audio_vae_lowpass1d_ncl_kernel[grid](
        x_c,
        f_1d,
        out,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        l_in,
        l_out,
        pad_left,
        DO_PAD=bool(do_pad),
        K=k_len,
        STRIDE=stride,
        BLOCK_L=block_l,
        num_warps=4,
    )
    return out


@_audio_vae_lowpass1d_op.register_fake
def _(
    x: torch.Tensor,
    filt: torch.Tensor,
    stride: int,
    pad_left: int,
    pad_right: int,
    do_pad: bool,
) -> torch.Tensor:
    batch, channels, l_in = x.shape
    k_len = int(filt.shape[-1])
    l_eff = (l_in + pad_left + pad_right) if do_pad else l_in
    l_out = (l_eff - k_len) // stride + 1
    return torch.empty((batch, channels, l_out), dtype=x.dtype, device=x.device)


def apply_audio_vae_lowpass1d(
    x: torch.Tensor,
    filt: torch.Tensor,
    *,
    stride: int,
    pad_left: int,
    pad_right: int,
    do_pad: bool,
) -> torch.Tensor:
    """Fused FP32 Triton optional replicate-pad + depthwise Conv1d low-pass filter (NCL)."""
    return torch.ops.trtllm.minimax_h3_v2_audio_vae_lowpass1d_u2(
        x, filt, int(stride), int(pad_left), int(pad_right), bool(do_pad)
    )
