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
import os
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

# =============================================================================
# Optional Blackwell SM100 CuTe-DSL Runtime Setup
# =============================================================================

_CUTE_DSL_AVAILABLE = False
cute = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cuda.bindings.driver as cuda_drv
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as cute_pipeline
        import tvm_ffi  # noqa: F401
        from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.pipeline import NamedBarrier
        from cutlass.utils import SmemAllocator, TmemAllocator
        from cutlass.utils import blackwell_helpers as bw

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False

_CUTE_NORM_D = 2048
_CUTE_NORM_THREADS = 128  # 4 warps, 16 elems/thread -> exact 256-bit v8 loads/stores!
_CUTE_NORM_V2_P256_THREADS = 256  # 8 warps, 8 elems/thread -> L2-aware persistent v2_p256
_CUTE_NORM_PF_GRP = 8
_CUTE_NORM_PF_DIST = 64

_ATTN_M = 128
_ATTN_PAIR_M = 256
_ATTN_N = 128
_ATTN_D = 64
_ATTN_KV_STAGES = 4
_ATTN_ROW_THREADS = 128
_ATTN_BLOCK_THREADS = 384
_ATTN_CLUSTER = (2, 1, 1)
_ATTN_CLUSTER_1CTA = (1, 1, 1)
_ATTN_WEIGHT_CHUNK = 16
_ATTN_RESCALE_THRESH = 8.0
_ATTN_EVICT_FIRST = 0x12F0000000000000
_ATTN_EVICT_LAST = 0x14F0000000000000

_compiled_cute_norm: dict[tuple[int, str, bool, bool], object] = {}
_compiled_cute_attn: dict[tuple[int, bool, int, int], object] = {}
_compiled_cute_attn_v2: dict[tuple[int, bool, int, int, bool, bool, int], object] = {}


def _vae_fma_pair_mask(fma_pairs: int) -> tuple[bool, ...]:
    """Spread ``fma_pairs`` (0..8) across the 8 pairs of a 16-elem chunk, starting with SFU."""
    k = max(0, min(8, int(fma_pairs)))
    masks: tuple[tuple[bool, ...], ...] = (
        (False, False, False, False, False, False, False, False),
        (False, False, False, False, True, False, False, False),
        (False, False, True, False, False, False, True, False),
        (False, True, False, False, True, False, False, True),
        (False, True, False, True, False, True, False, True),
        (False, True, True, False, True, True, False, True),
        (False, True, True, True, False, True, True, True),
        (False, True, True, True, True, True, True, True),
        (True, True, True, True, True, True, True, True),
    )
    return masks[k]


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


def resolve_vae_norm_backend(backend: str | None = None, *, default: str = "triton") -> str:
    """Resolve ``TRTLLM_H3_VAE_NORM_BACKEND`` (default ``triton`` unless opted in)."""
    raw = os.environ.get("TRTLLM_H3_VAE_NORM_BACKEND", default) if backend is None else backend
    key = raw.strip().lower()
    resolved = _NORM_BACKEND_ALIASES.get(key)
    if resolved is None:
        raise ValueError(
            f"Unknown TRTLLM_H3_VAE_NORM_BACKEND={raw!r}; expected one of "
            f"{sorted(set(_NORM_BACKEND_ALIASES.values()))}."
        )
    if resolved.startswith("cute") and not vae_scale_resid_rmsnorm_cute_available():
        return "triton"
    return resolved


def vae_scale_resid_rmsnorm_cute_available() -> bool:
    """Return True when the 256-bit SM100 CuTe-DSL ``scale_resid_rmsnorm`` kernel can run."""
    return _CUTE_DSL_AVAILABLE and torch.cuda.is_available() and get_sm_version() in (100, 103)


def vae_attn_cute_2cta_available() -> bool:
    """Return True when the SM100 2-CTA CuTe-DSL ``D=64`` VAE attention kernel can run."""
    return _CUTE_DSL_AVAILABLE and torch.cuda.is_available() and get_sm_version() in (100, 103)


def vae_attn_cute_available() -> bool:
    """Return True when the unified SM100 1-CTA/2-CTA CuTe-DSL ``D=64`` VAE attention kernel can run."""
    return _CUTE_DSL_AVAILABLE and torch.cuda.is_available() and get_sm_version() in (100, 103)


def _use_cute_norm_default() -> bool:
    return resolve_vae_norm_backend().startswith("cute")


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

    # -------------------------------------------------------------------------
    # A. 256-bit PTX Helpers & CuTe-DSL Scale-Resid + RMSNorm Kernel (D=2048)
    # -------------------------------------------------------------------------

    @dsl_user_op
    def _ld_v8_u32_stream(addr: Int64, *, loc=None, ip=None):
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
    def _st_v8_u32_stream(addr: Int64, v, *, loc=None, ip=None):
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
    def _prefetch_l2(addr: Int64, nbytes: Int32, *, loc=None, ip=None):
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

    class _VaeScaleResRmsNormRunner:
        """256-bit SM100 CuTe-DSL ``x1 = x + a * scale; m = rmsnorm(x1, w, eps)`` for ``D=2048``."""

        def __init__(self, a_is_bf16: bool, out_is_bf16: bool) -> None:
            self.a_is_bf16 = a_is_bf16
            self.out_is_bf16 = out_is_bf16

        @cute.kernel
        def vae_scale_res_rmsnorm_256b_kernel(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mScale: cute.Tensor,
            mW: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            eps: Float32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            row, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()

            smem = SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
            red_base = red.iterator.toint()

            row_bytes_f32 = Int64(_CUTE_NORM_D * 4)  # 8192 B
            row_bytes_16 = Int64(_CUTE_NORM_D * 2)  # 4096 B

            if tidx == 0:
                if row % _CUTE_NORM_PF_GRP == 0:
                    rp = row + _CUTE_NORM_PF_DIST
                    nrow = cutlass.min(mX.shape[0] - rp, _CUTE_NORM_PF_GRP)
                    if nrow > 0:
                        _prefetch_l2(
                            mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
                            + Int64(rp) * row_bytes_f32,
                            Int32(nrow * (_CUTE_NORM_D * 4)),
                        )
                        _prefetch_l2(
                            mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
                            + Int64(rp) * row_bytes_16,
                            Int32(nrow * (_CUTE_NORM_D * 2)),
                        )

            off_16 = Int64(tidx * 32)
            off_f0 = Int64(tidx * 64)
            off_f1 = Int64(tidx * 64 + 32)

            x_p = (
                mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(row) * row_bytes_f32
            )
            a_p = (
                mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(row) * row_bytes_16
            )
            x1_p = (
                mX1.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(row) * row_bytes_f32
            )
            m_p = (
                mM.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(row) * row_bytes_16
            )
            s_p = mScale.iterator.toint()  # pyrefly: ignore[missing-attribute]
            w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]

            # 16 elements per thread: 1 x 256b load for a, 2 x 256b loads for x and scale.
            av_u32 = _ld_v8_u32_stream(a_p + off_16)
            xv0 = _ld_v8_f32_stream(x_p + off_f0)
            xv1 = _ld_v8_f32_stream(x_p + off_f1)
            sv0 = _ld_v8_f32_keep(s_p + off_f0)
            sv1 = _ld_v8_f32_keep(s_p + off_f1)

            x1_vals: list[Float32] = []
            acc0 = (Float32(0.0), Float32(0.0))
            acc1 = (Float32(0.0), Float32(0.0))

            for q in cutlass.range_constexpr(8):
                if cutlass.const_expr(self.a_is_bf16):
                    ap = _unpack_bf16x2(av_u32[q])
                else:
                    ap = _unpack_fp16x2(av_u32[q])
                if cutlass.const_expr(q < 4):
                    xp = (xv0[2 * q], xv0[2 * q + 1])
                    sp = (sv0[2 * q], sv0[2 * q + 1])
                else:
                    j = q - 4
                    xp = (xv1[2 * j], xv1[2 * j + 1])
                    sp = (sv1[2 * j], sv1[2 * j + 1])
                x1p = _fma2_f32(ap, sp, xp)
                x1_vals.append(x1p[0])
                x1_vals.append(x1p[1])
                if cutlass.const_expr(q % 2 == 0):
                    acc0 = _fma2_f32(x1p, x1p, acc0)
                else:
                    acc1 = _fma2_f32(x1p, x1p, acc1)

            _st_v8_f32_stream(x1_p + off_f0, x1_vals[0:8])
            _st_v8_f32_stream(x1_p + off_f1, x1_vals[8:16])

            ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
            ss = cute.arch.warp_reduction_sum(ss)
            if lane == 0:
                red[warp] = ss
            cute.arch.barrier()
            r = _ld_shared_v4f(red_base)
            tot = (r[0] + r[1]) + (r[2] + r[3])
            rstd = cute.math.rsqrt(tot * Float32(1.0 / float(_CUTE_NORM_D)) + eps, fastmath=True)
            rs2 = (rstd, rstd)

            wv0 = _ld_v8_f32_keep(w_p + off_f0)
            wv1 = _ld_v8_f32_keep(w_p + off_f1)

            out_u32: list[Uint32] = []
            for q in cutlass.range_constexpr(8):
                x1p = (x1_vals[2 * q], x1_vals[2 * q + 1])
                if cutlass.const_expr(q < 4):
                    wp = (wv0[2 * q], wv0[2 * q + 1])
                else:
                    j = q - 4
                    wp = (wv1[2 * j], wv1[2 * j + 1])
                mp = _mul2_f32(_mul2_f32(x1p, rs2), wp)
                if cutlass.const_expr(self.out_is_bf16):
                    out_u32.append(_pack_bf16x2(mp[0], mp[1]))
                else:
                    out_u32.append(_pack_fp16x2(mp[0], mp[1]))

            _st_v8_u32_stream(m_p + off_16, out_u32)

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
            num_rows = mX.shape[0]
            self.vae_scale_res_rmsnorm_256b_kernel(mX, mA, mScale, mW, mX1, mM, eps).launch(
                grid=[num_rows, 1, 1],
                block=[_CUTE_NORM_THREADS, 1, 1],
                min_blocks_per_mp=8,
                preferred_smem_carveout=0,
                stream=stream,
            )

    _VaeScaleResRmsNormRunner.vae_scale_res_rmsnorm_256b_kernel.set_name_prefix(
        _VaeScaleResRmsNormRunner.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class _VaeScaleResRmsNormV2P256Runner:
        """L2-aware persistent 256-thread (8-warp) 256-bit CuTe-DSL ``scale_resid_rmsnorm`` (``D=2048``).

        Streaming ``L2::evict_first`` 256-bit ``v8.u32`` on FP32 ``x``/``x1``, L2-warm 128-bit
        ``v4.u32`` on BF16/FP16 ``a``/``m`` (preserving downstream GEMM L2 hits), persistent
        register-cached ``scale``/``weight``, and race-free double-buffered 8-warp SMEM reduction.
        """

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

            row_bytes_f32 = Int64(_CUTE_NORM_D * 4)  # 8192 B
            row_bytes_16 = Int64(_CUTE_NORM_D * 2)  # 4096 B

            off_16 = Int64(tidx * 16)
            off_f = Int64(tidx * 32)

            x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
            a_base = mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
            x1_base = mX1.iterator.toint()  # pyrefly: ignore[missing-attribute]
            m_base = mM.iterator.toint()  # pyrefly: ignore[missing-attribute]
            s_p = mScale.iterator.toint()  # pyrefly: ignore[missing-attribute]
            w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]

            # Register-cache scale and weight ONCE per persistent CTA across all rows.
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

    def _get_compiled_cute_norm(
        device: torch.device,
        a_is_bf16: bool,
        out_is_bf16: bool,
        variant: str = "cute_v2_p256",
    ):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (dev_idx, variant, a_is_bf16, out_is_bf16)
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
                if variant == "cute_v1":
                    runner = _VaeScaleResRmsNormRunner(a_is_bf16=a_is_bf16, out_is_bf16=out_is_bf16)
                elif variant == "cute_v2_p256":
                    num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
                    runner = _VaeScaleResRmsNormV2P256Runner(
                        a_is_bf16=a_is_bf16,
                        out_is_bf16=out_is_bf16,
                        grid_cap=max(1, num_sms * 4),
                    )
                else:
                    raise ValueError(f"Unknown CuTe-DSL norm variant {variant!r}.")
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

    # -------------------------------------------------------------------------
    # B. SM100 2-CTA CuTe-DSL D=64 Lossless Dense Attention (BF16 & FP16)
    # -------------------------------------------------------------------------

    @dsl_user_op
    def _tmem_after_wait(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "tcgen05.fence::after_thread_sync;",
            "",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _tmem_before_arrive(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "tcgen05.fence::before_thread_sync;",
            "",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _mask_oob_score(val: Float32, col: Int32, limit: Int32, *, loc=None, ip=None):
        res = _asm(
            T.f32(),
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Int32(col).ir_value(loc=loc, ip=ip),
                Int32(limit).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\n.reg .f32 ninf;\n"
            "mov.f32 ninf, 0fFF800000;\n"
            "setp.lt.s32 p, $2, $3;\n"
            "selp.f32 $0, $1, ninf, p;\n}",
            "=f,f,r,r",
            loc=loc,
            ip=ip,
        )
        return Float32(res)

    @cute.jit
    def _attn_upload(
        atom,
        src,
        dst,
        ready,
        leader,
        byte_count: cutlass.Constexpr,
        cache_policy: cutlass.Constexpr,
    ):
        if leader:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(ready, byte_count)
        cute.copy(atom, src, dst, tma_bar_ptr=ready, cache_policy=Int64(cache_policy))

    @cute.jit
    def _attn_commit_mma(event):
        with cute.arch.elect_one():
            tcgen05.commit(event, 3, tcgen05.CtaGroup.TWO)

    @cute.jit
    def _attn_arrive_warp(event):
        _tmem_before_arrive()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(event, 0)

    @cute.jit
    def _attn_drain_ring(empty, count):
        for offset in cutlass.range_constexpr(_ATTN_KV_STAGES):
            next_tile = count + offset
            if next_tile >= _ATTN_KV_STAGES:
                slot = next_tile % _ATTN_KV_STAGES
                phase = ((next_tile // _ATTN_KV_STAGES) & 1) ^ 1
                cute.arch.mbarrier_wait(empty + slot, phase)

    @cute.jit
    def _attn_multiply(mma, lhs, rhs, out, accumulate):
        mma = mma.__new_from_mlir_values__(mma.__extract_mlir_values__())
        for depth in cutlass.range_constexpr(cute.size(lhs, mode=[2])):
            mma.set(tcgen05.Field.ACCUMULATE, accumulate if depth == 0 else True)
            cute.gemm(mma, out, lhs[None, None, depth], rhs[None, None, depth], out)

    class _VaeAttn2CtaRunner:
        """SM100 2-CTA CuTe-DSL lossless dense BSHD attention for ``D=64`` (BF16 or FP16)."""

        def __init__(self, is_bf16: bool) -> None:
            self.is_bf16 = is_bf16
            self.elem_ty = BFloat16 if is_bf16 else Float16

        @cute.jit
        def _update_rows(
            self,
            tid,
            parts,
            last_cols,
            scale_log2: Float32,
            load_score,
            store_prob,
            load_out,
            store_out,
            scores,
            probs,
            out,
            epilogue,
            score_ready,
            score_free,
            prob_ready,
            out_ready,
        ):
            elem_ty = self.elem_ty
            score_copy = tcgen05.make_tmem_copy(load_score, scores).get_slice(tid)
            prob_copy = tcgen05.make_tmem_copy(store_prob, probs).get_slice(tid)
            out_copy = tcgen05.make_tmem_copy(load_out, out).get_slice(tid)
            src_scores = score_copy.partition_S(scores)
            dst_probs = prob_copy.partition_D(probs)
            src_out = out_copy.partition_S(out)
            score_shape = score_copy.partition_D(scores).shape
            prob_shape = prob_copy.partition_S(probs).shape
            out_shape = out_copy.partition_D(out).shape

            anchor = -Float32.inf
            total = Float32(0.0)
            full_tiles = parts - 1

            for tile in cutlass.range(full_tiles, unroll=1):
                phase = tile & 1
                cute.arch.mbarrier_wait(score_ready, phase)
                _tmem_after_wait()
                r_score = cute.make_rmem_tensor(score_shape, Float32)
                cute.copy(load_score, src_scores, r_score)
                cute.arch.fence_view_async_tmem_load()
                _attn_arrive_warp(score_free)

                scores_flat = cute.composition(r_score, cute.make_layout((_ATTN_N,))).load()
                tile_max = scores_flat.reduce(cute.ReductionOp.MAX, anchor, reduction_profile=0)
                new_anchor = anchor
                if tile == 0 or tile_max > anchor:
                    new_anchor = tile_max
                shifted = (scores_flat - new_anchor) * scale_log2
                weights = cute.math.exp2(shifted, fastmath=True)

                r_weights = cute.make_rmem_tensor(prob_shape, elem_ty)
                cute.composition(r_weights, cute.make_layout((_ATTN_N,))).store(weights.to(elem_ty))
                tile_sum = weights.reduce(cute.ReductionOp.ADD, Float32(0.0), reduction_profile=0)

                if tile > 0:
                    cute.arch.mbarrier_wait(out_ready, phase ^ 1)
                    _tmem_after_wait()
                cute.copy(store_prob, r_weights, dst_probs)

                alpha = Float32(1.0)
                if tile > 0 and new_anchor > anchor:
                    alpha = cute.math.exp2((anchor - new_anchor) * scale_log2, fastmath=True)
                if cute.arch.vote_any_sync(alpha != Float32(1.0)):
                    r_out = cute.make_rmem_tensor(out_shape, Float32)
                    cute.copy(load_out, src_out, r_out)
                    cute.arch.fence_view_async_tmem_load()
                    r_out.store(r_out.load() * alpha)
                    cute.copy(store_out, r_out, src_out)
                cute.arch.fence_view_async_tmem_store()
                _attn_arrive_warp(prob_ready)

                total = tile_sum + total * alpha
                anchor = new_anchor

            # Peeled final key tile with branchless register-only OOB masking.
            last_phase = full_tiles & 1
            cute.arch.mbarrier_wait(score_ready, last_phase)
            _tmem_after_wait()
            r_score_last = cute.make_rmem_tensor(score_shape, Float32)
            cute.copy(load_score, src_scores, r_score_last)
            cute.arch.fence_view_async_tmem_load()
            _attn_arrive_warp(score_free)

            score_row_last = cute.composition(r_score_last, cute.make_layout((_ATTN_N,)))
            if last_cols < _ATTN_N:
                chunk_layout = cute.make_layout((_ATTN_WEIGHT_CHUNK, _ATTN_N // _ATTN_WEIGHT_CHUNK))
                score_chunks = cute.composition(score_row_last, chunk_layout)
                for chunk in cutlass.range_constexpr(_ATTN_N // _ATTN_WEIGHT_CHUNK):
                    vals = score_chunks[None, chunk].load()
                    masked = cute.make_rmem_tensor((_ATTN_WEIGHT_CHUNK,), Float32)
                    for c in cutlass.range_constexpr(_ATTN_WEIGHT_CHUNK):
                        masked[c] = _mask_oob_score(
                            vals[c], Int32(chunk * _ATTN_WEIGHT_CHUNK + c), last_cols
                        )
                    score_chunks[None, chunk].store(masked.load())

            scores_flat_last = score_row_last.load()
            tile_max_last = scores_flat_last.reduce(
                cute.ReductionOp.MAX, anchor, reduction_profile=0
            )
            new_anchor_last = anchor
            if tile_max_last > anchor:
                new_anchor_last = tile_max_last
            shifted_last = (scores_flat_last - new_anchor_last) * scale_log2
            weights_last = cute.math.exp2(shifted_last, fastmath=True)

            r_weights_last = cute.make_rmem_tensor(prob_shape, elem_ty)
            cute.composition(r_weights_last, cute.make_layout((_ATTN_N,))).store(
                weights_last.to(elem_ty)
            )
            tile_sum_last = weights_last.reduce(
                cute.ReductionOp.ADD, Float32(0.0), reduction_profile=0
            )

            cute.arch.mbarrier_wait(out_ready, last_phase ^ 1)
            _tmem_after_wait()
            cute.copy(store_prob, r_weights_last, dst_probs)

            alpha_last = Float32(1.0)
            if new_anchor_last > anchor:
                alpha_last = cute.math.exp2((anchor - new_anchor_last) * scale_log2, fastmath=True)
            if cute.arch.vote_any_sync(alpha_last != Float32(1.0)):
                r_out_last = cute.make_rmem_tensor(out_shape, Float32)
                cute.copy(load_out, src_out, r_out_last)
                cute.arch.fence_view_async_tmem_load()
                r_out_last.store(r_out_last.load() * alpha_last)
                cute.copy(store_out, r_out_last, src_out)
            cute.arch.fence_view_async_tmem_store()
            _attn_arrive_warp(prob_ready)

            total = tile_sum_last + total * alpha_last

            cute.arch.mbarrier_wait(out_ready, (parts - 1) & 1)
            _tmem_after_wait()
            final = cute.make_rmem_tensor(out_shape, Float32)
            cute.copy(load_out, src_out, final)
            cute.arch.fence_view_async_tmem_load()

            out_vec = cute.make_rmem_tensor((_ATTN_D,), elem_ty)
            values = cute.composition(final, cute.make_layout((_ATTN_D,))).load()
            out_vec.store((values * cute.arch.rcp_approx(total)).to(elem_ty))
            cute.autovec_copy(out_vec, epilogue[tid, None])
            cute.arch.fence_proxy("async.shared", space="cta")

        @cute.kernel
        def vae_attn_2cta_d64_kernel(
            self,
            qk: cute.TiledMma,
            pv: cute.TiledMma,
            cluster_layout: cute.Layout,
            tq,
            tk,
            tv,
            to,
            heads: cutlass.Constexpr,
            seq_len: cutlass.Constexpr,
            group_tiles: cutlass.Constexpr,
            scale_log2: Float32,
        ):
            elem_ty = self.elem_ty
            bx, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            warp = cute.arch.make_warp_uniform(tid // 32)
            cid = bx // 2
            peer = bx % 2
            leader = peer == 0

            # L2-friendly scheduling: consecutive clusters share (b, h) -> 460 KB K+V stays L2-hot.
            pair_idx = cid % group_tiles
            bh = cid // group_tiles
            b = bh // heads
            h = bh % heads

            s = Int32(seq_len)
            n_tiles = (seq_len + (_ATTN_N - 1)) // _ATTN_N
            last_cols = Int32(seq_len - (n_tiles - 1) * _ATTN_N)

            q_tile0 = pair_idx * 2
            q_tile1 = q_tile0 + 1
            has_q1 = q_tile1 * _ATTN_PAIR_M < s
            out_tile0 = q_tile0 * 2 + peer
            out_tile1 = q_tile1 * 2 + peer

            if warp == 10:
                cpasync.prefetch_descriptor(tq.atom)
                cpasync.prefetch_descriptor(tk.atom)
            elif warp == 11:
                cpasync.prefetch_descriptor(tv.atom)
                cpasync.prefetch_descriptor(to.atom)

            arena = SmemAllocator()
            base = arena.allocate_array(Int32, 1)
            free_bar = arena.allocate_array(Int64, 1)
            q_ready = arena.allocate_array(Int64, 2)
            k_ready = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            k_empty = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            v_ready = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            v_empty = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            score_ready = arena.allocate_array(Int64, 2)
            score_free = arena.allocate_array(Int64, 2)
            prob_ready = arena.allocate_array(Int64, 2)
            out_ready = arena.allocate_array(Int64, 2)

            if warp == 0:
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(2):
                        cute.arch.mbarrier_init(q_ready + i, 1)
                        cute.arch.mbarrier_init(score_ready + i, 1)
                        cute.arch.mbarrier_init(score_free + i, 8)
                        cute.arch.mbarrier_init(prob_ready + i, 8)
                        cute.arch.mbarrier_init(out_ready + i, 1)
                    for i in cutlass.range_constexpr(_ATTN_KV_STAGES):
                        cute.arch.mbarrier_init(k_ready + i, 1)
                        cute.arch.mbarrier_init(k_empty + i, 1)
                        cute.arch.mbarrier_init(v_ready + i, 1)
                        cute.arch.mbarrier_init(v_empty + i, 1)

            allocator = TmemAllocator(
                base,
                barrier_for_retrieve=NamedBarrier(2, _ATTN_BLOCK_THREADS),
                allocator_warp_id=8,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=free_bar,
            )
            cute_pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)

            sq = arena.allocate_tensor(elem_ty, tq.smem_layout.outer, 1024, tq.smem_layout.inner)
            sk = arena.allocate_tensor(elem_ty, tk.smem_layout.outer, 1024, tk.smem_layout.inner)
            sv = arena.allocate_tensor(elem_ty, tv.smem_layout.outer, 1024, tv.smem_layout.inner)
            so0 = cute.make_tensor(
                cute.recast_ptr(sq.iterator, to.smem_layout.inner, elem_ty),
                to.smem_layout.outer,
            )
            so1 = cute.make_tensor(
                cute.recast_ptr(sq[None, None, None, 1].iterator, to.smem_layout.inner, elem_ty),
                to.smem_layout.outer,
            )
            cute_pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

            allocator.allocate(512)
            allocator.wait_for_alloc()
            tmem = allocator.retrieve_ptr(Float32)

            qk_thr = qk.get_slice(peer)
            pv_thr = pv.get_slice(peer)
            c_layout = qk.make_fragment_C(qk.partition_shape_C((_ATTN_PAIR_M, _ATTN_N))).layout
            p_layout = pv.make_fragment_A(pv.partition_shape_A((_ATTN_PAIR_M, _ATTN_N))).layout
            o_layout = pv.make_fragment_C(pv.partition_shape_C((_ATTN_PAIR_M, _ATTN_D))).layout

            # Double-buffered score0 (128) + score1 (128) + prob0 (64) + prob1 (64) + out0 (64) + out1 (64) = 512 cols!
            score0 = cute.make_tensor(tmem, c_layout)
            score1 = cute.make_tensor(tmem + _ATTN_N, c_layout)
            prob0 = cute.make_tensor(cute.recast_ptr(tmem + 2 * _ATTN_N, dtype=elem_ty), p_layout)
            prob1 = cute.make_tensor(
                cute.recast_ptr(tmem + 2 * _ATTN_N + _ATTN_N // 2, dtype=elem_ty), p_layout
            )
            out0 = cute.make_tensor(tmem + 3 * _ATTN_N, o_layout)
            out1 = cute.make_tensor(tmem + 3 * _ATTN_N + _ATTN_D, o_layout)

            if warp >= 8:
                cute.arch.setmaxregister_decrease(40)
                if warp == 10:
                    gq0 = cute.local_tile(
                        tq.tma_tensor, (_ATTN_PAIR_M, _ATTN_D), (q_tile0, 0, h, b)
                    )
                    gk = cute.local_tile(tk.tma_tensor, (_ATTN_N, _ATTN_D), (None, 0, h, b))
                    single = cute.make_layout(1)
                    sq_tma, gq0_tma = cpasync.tma_partition(
                        tq.atom,
                        0,
                        single,
                        cute.group_modes(sq, 0, 3),
                        cute.group_modes(qk_thr.partition_A(gq0), 0, 3),
                    )
                    sk_tma, gk_tma = cpasync.tma_partition(
                        tk.atom,
                        0,
                        single,
                        cute.group_modes(sk, 0, 3),
                        cute.group_modes(qk_thr.partition_B(gk), 0, 3),
                    )
                    # Overlap q0 -> k[0] -> q1 so Warp 8 launches Q0 @ K0 immediately.
                    _attn_upload(
                        tq.atom,
                        gq0_tma,
                        sq_tma[None, 0],
                        q_ready,
                        leader,
                        _ATTN_PAIR_M * _ATTN_D * 2,
                        _ATTN_EVICT_FIRST,
                    )
                    _attn_upload(
                        tk.atom,
                        gk_tma[None, 0],
                        sk_tma[None, 0],
                        k_ready,
                        leader,
                        _ATTN_N * _ATTN_D * 2,
                        _ATTN_EVICT_LAST,
                    )
                    if has_q1:
                        gq1 = cute.local_tile(
                            tq.tma_tensor, (_ATTN_PAIR_M, _ATTN_D), (q_tile1, 0, h, b)
                        )
                        _, gq1_tma = cpasync.tma_partition(
                            tq.atom,
                            0,
                            single,
                            cute.group_modes(sq, 0, 3),
                            cute.group_modes(qk_thr.partition_A(gq1), 0, 3),
                        )
                        _attn_upload(
                            tq.atom,
                            gq1_tma,
                            sq_tma[None, 1],
                            q_ready + 1,
                            leader,
                            _ATTN_PAIR_M * _ATTN_D * 2,
                            _ATTN_EVICT_FIRST,
                        )
                    for tile in cutlass.range(1, n_tiles, unroll=1):
                        slot = tile % _ATTN_KV_STAGES
                        phase = (tile // _ATTN_KV_STAGES) & 1
                        if tile >= _ATTN_KV_STAGES:
                            cute.arch.mbarrier_wait(k_empty + slot, phase ^ 1)
                        _attn_upload(
                            tk.atom,
                            gk_tma[None, tile],
                            sk_tma[None, slot],
                            k_ready + slot,
                            leader,
                            _ATTN_N * _ATTN_D * 2,
                            _ATTN_EVICT_LAST,
                        )
                    _attn_drain_ring(k_empty, n_tiles)

                elif warp == 11:
                    single = cute.make_layout(1)
                    gv = cute.local_tile(tv.tma_tensor, (_ATTN_D, _ATTN_N), (0, None, h, b))
                    sv_tma, gv_tma = cpasync.tma_partition(
                        tv.atom,
                        0,
                        single,
                        cute.group_modes(sv, 0, 3),
                        cute.group_modes(pv_thr.partition_B(gv), 0, 3),
                    )
                    for tile in cutlass.range(n_tiles, unroll=1):
                        slot = tile % _ATTN_KV_STAGES
                        phase = (tile // _ATTN_KV_STAGES) & 1
                        if tile >= _ATTN_KV_STAGES:
                            cute.arch.mbarrier_wait(v_empty + slot, phase ^ 1)
                        _attn_upload(
                            tv.atom,
                            gv_tma[None, tile],
                            sv_tma[None, slot],
                            v_ready + slot,
                            leader,
                            _ATTN_N * _ATTN_D * 2,
                            _ATTN_EVICT_LAST,
                        )
                    _attn_drain_ring(v_empty, n_tiles)

                    NamedBarrier(1, 288).arrive_and_wait()
                    if out_tile0 * _ATTN_M < s:
                        go0 = cute.local_tile(
                            to.tma_tensor, (_ATTN_M, _ATTN_D), (out_tile0, 0, h, b)
                        )
                        so0_tma, go0_tma = cpasync.tma_partition(
                            to.atom,
                            0,
                            single,
                            cute.group_modes(so0, 0, 2),
                            cute.group_modes(go0, 0, 2),
                        )
                        cute.copy(to.atom, so0_tma, go0_tma, cache_policy=Int64(_ATTN_EVICT_FIRST))
                    if out_tile1 * _ATTN_M < s:
                        go1 = cute.local_tile(
                            to.tma_tensor, (_ATTN_M, _ATTN_D), (out_tile1, 0, h, b)
                        )
                        so1_tma, go1_tma = cpasync.tma_partition(
                            to.atom,
                            0,
                            single,
                            cute.group_modes(so1, 0, 2),
                            cute.group_modes(go1, 0, 2),
                        )
                        cute.copy(to.atom, so1_tma, go1_tma, cache_policy=Int64(_ATTN_EVICT_FIRST))
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0)

                elif warp == 8 and leader:
                    aq = qk_thr.make_fragment_A(sq)
                    bk = qk_thr.make_fragment_B(sk)
                    q0 = aq[None, None, None, 0]
                    q1 = aq[None, None, None, 1]
                    cute.arch.mbarrier_wait(q_ready, 0)
                    for tile in cutlass.range(n_tiles, unroll=1):
                        slot = tile % _ATTN_KV_STAGES
                        kv_phase = (tile // _ATTN_KV_STAGES) & 1
                        phase = tile & 1
                        cute.arch.mbarrier_wait(k_ready + slot, kv_phase)
                        ki = bk[None, None, None, slot]
                        if tile > 0:
                            cute.arch.mbarrier_wait(score_free, phase ^ 1)
                            _tmem_after_wait()
                        _attn_multiply(qk, q0, ki, score0, False)
                        _attn_commit_mma(score_ready)
                        if has_q1:
                            if tile == 0:
                                cute.arch.mbarrier_wait(q_ready + 1, 0)
                            else:
                                cute.arch.mbarrier_wait(score_free + 1, phase ^ 1)
                                _tmem_after_wait()
                            _attn_multiply(qk, q1, ki, score1, False)
                            _attn_commit_mma(score_ready + 1)
                        _attn_commit_mma(k_empty + slot)
                    cute.arch.mbarrier_wait(score_free, (n_tiles - 1) & 1)
                    if has_q1:
                        cute.arch.mbarrier_wait(score_free + 1, (n_tiles - 1) & 1)

                elif warp == 9 and leader:
                    bv = pv_thr.make_fragment_B(sv)
                    for tile in cutlass.range(n_tiles, unroll=1):
                        slot = tile % _ATTN_KV_STAGES
                        kv_phase = (tile // _ATTN_KV_STAGES) & 1
                        phase = tile & 1
                        cute.arch.mbarrier_wait(v_ready + slot, kv_phase)
                        vi = bv[None, None, None, slot]
                        cute.arch.mbarrier_wait(prob_ready, phase)
                        _tmem_after_wait()
                        _attn_multiply(pv, prob0, vi, out0, tile > 0)
                        _attn_commit_mma(out_ready)
                        if has_q1:
                            cute.arch.mbarrier_wait(prob_ready + 1, phase)
                            _tmem_after_wait()
                            _attn_multiply(pv, prob1, vi, out1, tile > 0)
                            _attn_commit_mma(out_ready + 1)
                        _attn_commit_mma(v_empty + slot)
            else:
                cute.arch.setmaxregister_increase(232)
                load_score = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(_ATTN_N)), Float32
                )
                store_prob = cute.make_copy_atom(
                    tcgen05.St32x32bOp(tcgen05.Repetition(_ATTN_N // 2)), elem_ty
                )
                load_out = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(_ATTN_D)), Float32
                )
                store_out = cute.make_copy_atom(
                    tcgen05.St32x32bOp(tcgen05.Repetition(_ATTN_D)), Float32
                )
                if warp < 4:
                    self._update_rows(
                        tid,
                        n_tiles,
                        last_cols,
                        scale_log2,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score0,
                        prob0,
                        out0,
                        so0,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                    )
                elif has_q1:
                    self._update_rows(
                        tid - _ATTN_ROW_THREADS,
                        n_tiles,
                        last_cols,
                        scale_log2,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score1,
                        prob1,
                        out1,
                        so1,
                        score_ready + 1,
                        score_free + 1,
                        prob_ready + 1,
                        out_ready + 1,
                    )
                NamedBarrier(1, 288).arrive()

            cute.arch.sync_threads()
            allocator.relinquish_alloc_permit()
            allocator.free(tmem)

        @cute.jit
        def __call__(
            self,
            q: cute.Tensor,
            k: cute.Tensor,
            v: cute.Tensor,
            out: cute.Tensor,
            scale_log2: Float32,
            stream: cuda_drv.CUstream,
            seq_len: cutlass.Constexpr,
            heads: cutlass.Constexpr,
        ):
            elem_ty = self.elem_ty
            qk = bw.make_trivial_tiled_mma(
                elem_ty,
                elem_ty,
                OperandMajorMode.K,
                OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.TWO,
                (_ATTN_PAIR_M, _ATTN_N),
                tcgen05.OperandSource.SMEM,
            )
            pv = bw.make_trivial_tiled_mma(
                elem_ty,
                elem_ty,
                OperandMajorMode.K,
                OperandMajorMode.MN,
                Float32,
                tcgen05.CtaGroup.TWO,
                (_ATTN_PAIR_M, _ATTN_D),
                tcgen05.OperandSource.TMEM,
            )
            cluster_layout = cute.tiled_divide(cute.make_layout(_ATTN_CLUSTER), (qk.thr_id,))
            qsk = bw.make_smem_layout_a(qk, (_ATTN_PAIR_M, _ATTN_N, _ATTN_D), elem_ty, 2)
            ksk = bw.make_smem_layout_b(
                qk, (_ATTN_PAIR_M, _ATTN_N, _ATTN_D), elem_ty, _ATTN_KV_STAGES
            )
            vsk = bw.make_smem_layout_b(
                pv, (_ATTN_PAIR_M, _ATTN_D, _ATTN_N), elem_ty, _ATTN_KV_STAGES
            )
            osk = cute.tile_to_shape(
                bw.make_smem_layout_atom(
                    bw.get_smem_layout_atom_ab(OperandMajorMode.K, elem_ty, (_ATTN_M, _ATTN_D)),
                    elem_ty,
                ),
                (_ATTN_M, _ATTN_D),
                order=(0, 1),
            )
            # q/k/v/out are 4D [B_sym, S, H, D] with static strides (S*H*D, H*D, D, 1).
            mq = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[1, 3, 2, 0]))
            mk = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[1, 3, 2, 0]))
            mv = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[3, 1, 2, 0]))
            mo = cute.make_tensor(out.iterator, cute.select(out.layout, mode=[1, 3, 2, 0]))
            load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
            tq = cute.nvgpu.make_tiled_tma_atom_A(
                load, mq, qsk, (_ATTN_PAIR_M, _ATTN_N, _ATTN_D), qk, cluster_layout.shape
            )
            tk = cute.nvgpu.make_tiled_tma_atom_B(
                load, mk, ksk, (_ATTN_PAIR_M, _ATTN_N, _ATTN_D), qk, cluster_layout.shape
            )
            tv = cute.nvgpu.make_tiled_tma_atom_B(
                load, mv, vsk, (_ATTN_PAIR_M, _ATTN_D, _ATTN_N), pv, cluster_layout.shape
            )
            to = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), mo, osk, (_ATTN_M, _ATTN_D)
            )

            batch = q.shape[0]
            group_tiles = (seq_len + (2 * _ATTN_PAIR_M - 1)) // (2 * _ATTN_PAIR_M)
            total_clusters = batch * heads * group_tiles
            self.vae_attn_2cta_d64_kernel(
                qk,
                pv,
                cluster_layout,
                tq,
                tk,
                tv,
                to,
                heads,
                seq_len,
                group_tiles,
                scale_log2,
            ).launch(
                grid=(2 * total_clusters, 1, 1),
                block=(_ATTN_BLOCK_THREADS, 1, 1),
                cluster=_ATTN_CLUSTER,
                stream=stream,
                min_blocks_per_mp=1,
            )

    _VaeAttn2CtaRunner.vae_attn_2cta_d64_kernel.set_name_prefix(
        _VaeAttn2CtaRunner.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    def _get_compiled_cute_attn(device: torch.device, is_bf16: bool, seq_len: int, heads: int):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (dev_idx, is_bf16, seq_len, heads)
        fn = _compiled_cute_attn.get(key)
        if fn is None:
            with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
                b_sym = cute.sym_int()
                elem_ty = BFloat16 if is_bf16 else Float16
                strides = (seq_len * heads * _ATTN_D, heads * _ATTN_D, _ATTN_D, 1)
                q_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                k_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                v_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                o_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                runner = _VaeAttn2CtaRunner(is_bf16=is_bf16)
                fn = cute.compile(
                    runner,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    Float32((1.0 / math.sqrt(_ATTN_D)) * math.log2(math.e)),
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    seq_len,
                    heads,
                    options="--enable-tvm-ffi",
                )
                _compiled_cute_attn[key] = fn
        return fn

    @dsl_user_op
    def _vae_fmax_f32(lhs: Float32, rhs: Float32, *, loc=None, ip=None):
        res = _asm(
            T.f32(),
            [Float32(lhs).ir_value(loc=loc, ip=ip), Float32(rhs).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
        return Float32(res)

    @dsl_user_op
    def _vae_scale_exp2_pair_poly(
        val_lo: Float32, val_hi: Float32, scale_log2: Float32, *, loc=None, ip=None
    ):
        # For weightless QK-RMSNorm (|(q.k)*scale_log2| <= 11.75), scaled exponents stay strictly normal.
        f32 = Float32.mlir_type
        result = _asm(
            llvm.StructType.get_literal([f32, f32]),
            [
                Float32(val_lo).ir_value(loc=loc, ip=ip),
                Float32(val_hi).ir_value(loc=loc, ip=ip),
                Float32(scale_log2).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b64 input, scaled, sc, rounded, fraction, poly, bias, c0, c1, c2, c3;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                mov.b64 input, {$2, $3};
                mov.b64 sc, {$4, $4};
                mul.rn.f32x2 scaled, input, sc;
                mov.b64 bias, 0x4b4000004b400000;
                mov.b64 c3, 0x3d650e813d650e81;
                mov.b64 c2, 0x3e7876a43e7876a4;
                mov.b64 c1, 0x3f3170613f317061;
                mov.b64 c0, 0x3f7ffb0d3f7ffb0d;
                add.rn.f32x2 rounded, scaled, bias;
                sub.rn.f32x2 fraction, rounded, bias;
                sub.rn.f32x2 fraction, scaled, fraction;
                fma.rn.f32x2 poly, c3, fraction, c2;
                fma.rn.f32x2 poly, poly, fraction, c1;
                fma.rn.f32x2 poly, poly, fraction, c0;
                mov.b64 {exp_lo, exp_hi}, rounded;
                mov.b64 {bits_lo, bits_hi}, poly;
                shl.b32 exp_lo, exp_lo, 23;
                shl.b32 exp_hi, exp_hi, 23;
                add.s32 bits_lo, bits_lo, exp_lo;
                add.s32 bits_hi, bits_hi, exp_hi;
                mov.b32 $0, bits_lo;
                mov.b32 $1, bits_hi;
            }
            """,
            "=f,=f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _vae_shift_clamped_exp2_pair_poly(
        val_lo: Float32,
        val_hi: Float32,
        scale_log2: Float32,
        neg_anchor_scaled: Float32,
        *,
        loc=None,
        ip=None,
    ):
        # Lossless deferred-rescaling online softmax guarantees scaled <= +8.0; clamp below at -120.0.
        f32 = Float32.mlir_type
        result = _asm(
            llvm.StructType.get_literal([f32, f32]),
            [
                Float32(val_lo).ir_value(loc=loc, ip=ip),
                Float32(val_hi).ir_value(loc=loc, ip=ip),
                Float32(scale_log2).ir_value(loc=loc, ip=ip),
                Float32(neg_anchor_scaled).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b64 input, scaled, sc, neg_anc, rounded, fraction, poly, bias, c0, c1, c2, c3;
                .reg .f32 flr, s_lo, s_hi;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                mov.b64 input, {$2, $3};
                mov.b64 sc, {$4, $4};
                mov.b64 neg_anc, {$5, $5};
                fma.rn.f32x2 scaled, input, sc, neg_anc;
                mov.b64 {s_lo, s_hi}, scaled;
                mov.f32 flr, 0fC2F00000;
                max.f32 s_lo, s_lo, flr;
                max.f32 s_hi, s_hi, flr;
                mov.b64 scaled, {s_lo, s_hi};
                mov.b64 bias, 0x4b4000004b400000;
                mov.b64 c3, 0x3d650e813d650e81;
                mov.b64 c2, 0x3e7876a43e7876a4;
                mov.b64 c1, 0x3f3170613f317061;
                mov.b64 c0, 0x3f7ffb0d3f7ffb0d;
                add.rn.f32x2 rounded, scaled, bias;
                sub.rn.f32x2 fraction, rounded, bias;
                sub.rn.f32x2 fraction, scaled, fraction;
                fma.rn.f32x2 poly, c3, fraction, c2;
                fma.rn.f32x2 poly, poly, fraction, c1;
                fma.rn.f32x2 poly, poly, fraction, c0;
                mov.b64 {exp_lo, exp_hi}, rounded;
                mov.b64 {bits_lo, bits_hi}, poly;
                shl.b32 exp_lo, exp_lo, 23;
                shl.b32 exp_hi, exp_hi, 23;
                add.s32 bits_lo, bits_lo, exp_lo;
                add.s32 bits_hi, bits_hi, exp_hi;
                mov.b32 $0, bits_lo;
                mov.b32 $1, bits_hi;
            }
            """,
            "=f,=f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    @cute.jit
    def _attn_commit_mma_ex(event, two_cta: cutlass.Constexpr):
        with cute.arch.elect_one():
            if cutlass.const_expr(two_cta):
                tcgen05.commit(event, 3, tcgen05.CtaGroup.TWO)
            else:
                tcgen05.commit(event)

    @cute.jit
    def _attn_arrive_warp_ex(event, two_cta: cutlass.Constexpr):
        _tmem_before_arrive()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            if cutlass.const_expr(two_cta):
                cute.arch.mbarrier_arrive(event, 0)
            else:
                cute.arch.mbarrier_arrive(event)

    class _VaeAttnCuteRunner:
        """Unified SM100 1-CTA/2-CTA 2-warpgroup ping-pong CuTe-DSL D=64 attention.

        Key physics upgrades over ``_VaeAttn2CtaRunner``:
          1. Optional 1-CTA (``CtaGroup.ONE``, ``M=128``, 256 rows/CTA) eliminating 2-CTA padding
             waste on ``S=1797`` (15 vs 16 row-tiles = -6.25% FLOPs/SFU/ALU) and cluster sync.
          2. Chunked (``WEIGHT_CHUNK=16``) pair-wise interleaved hybrid clamped FMA-poly + SFU
             ``exp2`` keeping live consumer registers below 232 (zero local-memory spills).
          3. Deferred TMEM rescaling (``(tile_max - anchor) * scale_log2 > 8.0``) in lossless
             online mode and zero-rescale fixed-anchor path for verified weightless QK-RMSNorm.
          4. Packed ``f32x2`` scaling, running sums, TMEM rescaling, and epilogue normalization.
          5. Compile-time OOB chunk skip on the peeled final key tile (skips 7/8 chunks for ``S=1797``).
        """

        def __init__(
            self,
            is_bf16: bool,
            *,
            two_cta: bool = False,
            bounded_qk: bool = False,
            fma_pairs: int = 4,
        ) -> None:
            self.is_bf16 = bool(is_bf16)
            self.elem_ty = BFloat16 if is_bf16 else Float16
            self.two_cta = bool(two_cta)
            self.bounded_qk = bool(bounded_qk)
            self.fma_pairs = max(0, min(8, int(fma_pairs)))
            self.fma_mask = _vae_fma_pair_mask(self.fma_pairs)

        @cute.jit
        def _compute_chunk_weights_bounded(
            self, vals, scale_log2: Float32, sum_lo: Float32, sum_hi: Float32
        ):
            w_chunk = cute.make_rmem_tensor((_ATTN_WEIGHT_CHUNK,), Float32)
            scale_pair = (scale_log2, scale_log2)
            for pair in cutlass.range_constexpr(_ATTN_WEIGHT_CHUNK // 2):
                col = pair * 2
                if cutlass.const_expr(self.fma_mask[pair]):
                    lo, hi = _vae_scale_exp2_pair_poly(vals[col], vals[col + 1], scale_log2)
                else:
                    sx, sy = cute.arch.mul_packed_f32x2((vals[col], vals[col + 1]), scale_pair)
                    lo = cute.math.exp2(sx, fastmath=True)
                    hi = cute.math.exp2(sy, fastmath=True)
                w_chunk[col] = lo
                w_chunk[col + 1] = hi
                sum_lo, sum_hi = cute.arch.add_packed_f32x2((sum_lo, sum_hi), (lo, hi))
            return w_chunk.load(), sum_lo, sum_hi

        @cute.jit
        def _compute_chunk_weights_online(
            self,
            vals,
            scale_log2: Float32,
            neg_anchor_scaled: Float32,
            sum_lo: Float32,
            sum_hi: Float32,
        ):
            w_chunk = cute.make_rmem_tensor((_ATTN_WEIGHT_CHUNK,), Float32)
            scale_pair = (scale_log2, scale_log2)
            neg_anc_pair = (neg_anchor_scaled, neg_anchor_scaled)
            for pair in cutlass.range_constexpr(_ATTN_WEIGHT_CHUNK // 2):
                col = pair * 2
                if cutlass.const_expr(self.fma_mask[pair]):
                    lo, hi = _vae_shift_clamped_exp2_pair_poly(
                        vals[col], vals[col + 1], scale_log2, neg_anchor_scaled
                    )
                else:
                    sx, sy = cute.arch.fma_packed_f32x2(
                        (vals[col], vals[col + 1]), scale_pair, neg_anc_pair
                    )
                    lo = cute.math.exp2(sx, fastmath=True)
                    hi = cute.math.exp2(sy, fastmath=True)
                w_chunk[col] = lo
                w_chunk[col + 1] = hi
                sum_lo, sum_hi = cute.arch.add_packed_f32x2((sum_lo, sum_hi), (lo, hi))
            return w_chunk.load(), sum_lo, sum_hi

        @cute.jit
        def _rescale_tmem_out(self, load_out, store_out, src_out, out_shape, alpha: Float32):
            r_out = cute.make_rmem_tensor(out_shape, Float32)
            cute.copy(load_out, src_out, r_out)
            cute.arch.fence_view_async_tmem_load()
            out_flat = cute.composition(r_out, cute.make_layout((_ATTN_D,)))
            vals = out_flat.load()
            scaled = cute.make_rmem_tensor((_ATTN_D,), Float32)
            alpha_pair = (alpha, alpha)
            for pair in cutlass.range_constexpr(_ATTN_D // 2):
                col = pair * 2
                lo, hi = cute.arch.mul_packed_f32x2((vals[col], vals[col + 1]), alpha_pair)
                scaled[col] = lo
                scaled[col + 1] = hi
            out_flat.store(scaled.load())
            cute.copy(store_out, r_out, src_out)

        @cute.jit
        def _update_rows(
            self,
            tid,
            parts: cutlass.Constexpr,
            last_cols_const: cutlass.Constexpr,
            scale_log2: Float32,
            load_score,
            store_prob,
            load_out,
            store_out,
            scores,
            probs,
            out,
            epilogue,
            score_ready,
            score_free,
            prob_ready,
            out_ready,
        ):
            elem_ty = self.elem_ty
            two_cta = self.two_cta
            bounded_qk = self.bounded_qk
            score_copy = tcgen05.make_tmem_copy(load_score, scores).get_slice(tid)
            prob_copy = tcgen05.make_tmem_copy(store_prob, probs).get_slice(tid)
            out_copy = tcgen05.make_tmem_copy(load_out, out).get_slice(tid)
            src_scores = score_copy.partition_S(scores)
            dst_probs = prob_copy.partition_D(probs)
            src_out = out_copy.partition_S(out)
            score_shape = score_copy.partition_D(scores).shape
            prob_shape = prob_copy.partition_S(probs).shape
            out_shape = out_copy.partition_D(out).shape
            chunk_layout = cute.make_layout((_ATTN_WEIGHT_CHUNK, _ATTN_N // _ATTN_WEIGHT_CHUNK))

            anchor = -Float32.inf
            total = Float32(0.0)
            full_tiles = parts - 1

            if cutlass.const_expr(full_tiles > 0):
                for tile in cutlass.range(full_tiles, unroll=1):
                    phase = tile & 1
                    cute.arch.mbarrier_wait(score_ready, phase)
                    _tmem_after_wait()
                    r_score = cute.make_rmem_tensor(score_shape, Float32)
                    cute.copy(load_score, src_scores, r_score)
                    cute.arch.fence_view_async_tmem_load()
                    _attn_arrive_warp_ex(score_free, two_cta)

                    score_row = cute.composition(r_score, cute.make_layout((_ATTN_N,)))
                    score_chunks = cute.composition(score_row, chunk_layout)
                    r_weights = cute.make_rmem_tensor(prob_shape, elem_ty)
                    prob_row = cute.composition(r_weights, cute.make_layout((_ATTN_N,)))
                    prob_chunks = cute.composition(prob_row, chunk_layout)

                    sum_lo = Float32(0.0)
                    sum_hi = Float32(0.0)

                    if cutlass.const_expr(bounded_qk):
                        for chunk in cutlass.range_constexpr(_ATTN_N // _ATTN_WEIGHT_CHUNK):
                            vals = score_chunks[None, chunk].load()
                            w_vec, sum_lo, sum_hi = self._compute_chunk_weights_bounded(
                                vals, scale_log2, sum_lo, sum_hi
                            )
                            prob_chunks[None, chunk].store(w_vec.to(elem_ty))
                        tile_sum = sum_lo + sum_hi
                        if tile > 0:
                            cute.arch.mbarrier_wait(out_ready, phase ^ 1)
                            _tmem_after_wait()
                        cute.copy(store_prob, r_weights, dst_probs)
                        cute.arch.fence_view_async_tmem_store()
                        _attn_arrive_warp_ex(prob_ready, two_cta)
                        total = total + tile_sum
                    else:
                        scores_flat = score_row.load()
                        tile_max = scores_flat.reduce(
                            cute.ReductionOp.MAX, anchor, reduction_profile=0
                        )
                        new_anchor = anchor
                        if tile == 0:
                            new_anchor = tile_max
                        else:
                            if (tile_max - anchor) * scale_log2 > Float32(_ATTN_RESCALE_THRESH):
                                new_anchor = tile_max
                        neg_anchor_scaled = -(new_anchor * scale_log2)
                        for chunk in cutlass.range_constexpr(_ATTN_N // _ATTN_WEIGHT_CHUNK):
                            vals = score_chunks[None, chunk].load()
                            w_vec, sum_lo, sum_hi = self._compute_chunk_weights_online(
                                vals, scale_log2, neg_anchor_scaled, sum_lo, sum_hi
                            )
                            prob_chunks[None, chunk].store(w_vec.to(elem_ty))
                        tile_sum = sum_lo + sum_hi

                        if tile > 0:
                            cute.arch.mbarrier_wait(out_ready, phase ^ 1)
                            _tmem_after_wait()
                        cute.copy(store_prob, r_weights, dst_probs)

                        alpha = Float32(1.0)
                        if tile > 0 and new_anchor > anchor:
                            alpha = cute.math.exp2(
                                (anchor - new_anchor) * scale_log2, fastmath=True
                            )
                        if cute.arch.vote_any_sync(alpha != Float32(1.0)):
                            self._rescale_tmem_out(load_out, store_out, src_out, out_shape, alpha)
                        cute.arch.fence_view_async_tmem_store()
                        _attn_arrive_warp_ex(prob_ready, two_cta)

                        total = tile_sum + total * alpha
                        anchor = new_anchor

            # Peeled final key tile with compile-time OOB chunk skip.
            last_phase = full_tiles & 1
            cute.arch.mbarrier_wait(score_ready, last_phase)
            _tmem_after_wait()
            r_score_last = cute.make_rmem_tensor(score_shape, Float32)
            cute.copy(load_score, src_scores, r_score_last)
            cute.arch.fence_view_async_tmem_load()
            _attn_arrive_warp_ex(score_free, two_cta)

            score_row_last = cute.composition(r_score_last, cute.make_layout((_ATTN_N,)))
            score_chunks_last = cute.composition(score_row_last, chunk_layout)
            r_weights_last = cute.make_rmem_tensor(prob_shape, elem_ty)
            prob_row_last = cute.composition(r_weights_last, cute.make_layout((_ATTN_N,)))
            prob_chunks_last = cute.composition(prob_row_last, chunk_layout)

            sum_lo_last = Float32(0.0)
            sum_hi_last = Float32(0.0)

            if cutlass.const_expr(bounded_qk):
                for chunk in cutlass.range_constexpr(_ATTN_N // _ATTN_WEIGHT_CHUNK):
                    chunk_start = chunk * _ATTN_WEIGHT_CHUNK
                    if cutlass.const_expr(chunk_start >= last_cols_const):
                        zeros = cute.make_rmem_tensor((_ATTN_WEIGHT_CHUNK,), Float32)
                        for col_i in cutlass.range_constexpr(_ATTN_WEIGHT_CHUNK):
                            zeros[col_i] = Float32(0.0)
                        prob_chunks_last[None, chunk].store(zeros.load().to(elem_ty))
                    elif cutlass.const_expr(chunk_start + _ATTN_WEIGHT_CHUNK <= last_cols_const):
                        vals = score_chunks_last[None, chunk].load()
                        w_vec, sum_lo_last, sum_hi_last = self._compute_chunk_weights_bounded(
                            vals, scale_log2, sum_lo_last, sum_hi_last
                        )
                        prob_chunks_last[None, chunk].store(w_vec.to(elem_ty))
                    else:
                        vals = score_chunks_last[None, chunk].load()
                        w_part = cute.make_rmem_tensor((_ATTN_WEIGHT_CHUNK,), Float32)
                        for col_i in cutlass.range_constexpr(_ATTN_WEIGHT_CHUNK):
                            if cutlass.const_expr(chunk_start + col_i < last_cols_const):
                                w_val = cute.math.exp2(vals[col_i] * scale_log2, fastmath=True)
                                w_part[col_i] = w_val
                                sum_lo_last = sum_lo_last + w_val
                            else:
                                w_part[col_i] = Float32(0.0)
                        prob_chunks_last[None, chunk].store(w_part.load().to(elem_ty))
                tile_sum_last = sum_lo_last + sum_hi_last
                if cutlass.const_expr(full_tiles > 0):
                    cute.arch.mbarrier_wait(out_ready, last_phase ^ 1)
                    _tmem_after_wait()
                cute.copy(store_prob, r_weights_last, dst_probs)
                cute.arch.fence_view_async_tmem_store()
                _attn_arrive_warp_ex(prob_ready, two_cta)
                total = total + tile_sum_last
            else:
                if cutlass.const_expr(last_cols_const == _ATTN_N):
                    scores_flat_last = score_row_last.load()
                    tile_max_last = scores_flat_last.reduce(
                        cute.ReductionOp.MAX, anchor, reduction_profile=0
                    )
                else:
                    tile_max_last = anchor
                    for chunk in cutlass.range_constexpr(_ATTN_N // _ATTN_WEIGHT_CHUNK):
                        chunk_start = chunk * _ATTN_WEIGHT_CHUNK
                        if cutlass.const_expr(chunk_start < last_cols_const):
                            vals_m = score_chunks_last[None, chunk].load()
                            for col_i in cutlass.range_constexpr(_ATTN_WEIGHT_CHUNK):
                                if cutlass.const_expr(chunk_start + col_i < last_cols_const):
                                    tile_max_last = _vae_fmax_f32(tile_max_last, vals_m[col_i])

                new_anchor_last = anchor
                if cutlass.const_expr(full_tiles == 0):
                    new_anchor_last = tile_max_last
                else:
                    if (tile_max_last - anchor) * scale_log2 > Float32(_ATTN_RESCALE_THRESH):
                        new_anchor_last = tile_max_last
                neg_anchor_last = -(new_anchor_last * scale_log2)

                for chunk in cutlass.range_constexpr(_ATTN_N // _ATTN_WEIGHT_CHUNK):
                    chunk_start = chunk * _ATTN_WEIGHT_CHUNK
                    if cutlass.const_expr(chunk_start >= last_cols_const):
                        zeros = cute.make_rmem_tensor((_ATTN_WEIGHT_CHUNK,), Float32)
                        for col_i in cutlass.range_constexpr(_ATTN_WEIGHT_CHUNK):
                            zeros[col_i] = Float32(0.0)
                        prob_chunks_last[None, chunk].store(zeros.load().to(elem_ty))
                    elif cutlass.const_expr(chunk_start + _ATTN_WEIGHT_CHUNK <= last_cols_const):
                        vals = score_chunks_last[None, chunk].load()
                        w_vec, sum_lo_last, sum_hi_last = self._compute_chunk_weights_online(
                            vals, scale_log2, neg_anchor_last, sum_lo_last, sum_hi_last
                        )
                        prob_chunks_last[None, chunk].store(w_vec.to(elem_ty))
                    else:
                        vals = score_chunks_last[None, chunk].load()
                        w_part = cute.make_rmem_tensor((_ATTN_WEIGHT_CHUNK,), Float32)
                        for col_i in cutlass.range_constexpr(_ATTN_WEIGHT_CHUNK):
                            if cutlass.const_expr(chunk_start + col_i < last_cols_const):
                                w_val = cute.math.exp2(
                                    vals[col_i] * scale_log2 + neg_anchor_last, fastmath=True
                                )
                                w_part[col_i] = w_val
                                sum_lo_last = sum_lo_last + w_val
                            else:
                                w_part[col_i] = Float32(0.0)
                        prob_chunks_last[None, chunk].store(w_part.load().to(elem_ty))
                tile_sum_last = sum_lo_last + sum_hi_last

                if cutlass.const_expr(full_tiles > 0):
                    cute.arch.mbarrier_wait(out_ready, last_phase ^ 1)
                    _tmem_after_wait()
                cute.copy(store_prob, r_weights_last, dst_probs)

                alpha_last = Float32(1.0)
                if cutlass.const_expr(full_tiles > 0):
                    if new_anchor_last > anchor:
                        alpha_last = cute.math.exp2(
                            (anchor - new_anchor_last) * scale_log2, fastmath=True
                        )
                    if cute.arch.vote_any_sync(alpha_last != Float32(1.0)):
                        self._rescale_tmem_out(load_out, store_out, src_out, out_shape, alpha_last)
                cute.arch.fence_view_async_tmem_store()
                _attn_arrive_warp_ex(prob_ready, two_cta)

                total = tile_sum_last + total * alpha_last

            cute.arch.mbarrier_wait(out_ready, (parts - 1) & 1)
            _tmem_after_wait()
            final = cute.make_rmem_tensor(out_shape, Float32)
            cute.copy(load_out, src_out, final)
            cute.arch.fence_view_async_tmem_load()

            inv_total = cute.arch.rcp_approx(total)
            inv_pair = (inv_total, inv_total)
            values = cute.composition(final, cute.make_layout((_ATTN_D,))).load()
            norm_f32 = cute.make_rmem_tensor((_ATTN_D,), Float32)
            for pair in cutlass.range_constexpr(_ATTN_D // 2):
                col = pair * 2
                lo, hi = cute.arch.mul_packed_f32x2((values[col], values[col + 1]), inv_pair)
                norm_f32[col] = lo
                norm_f32[col + 1] = hi
            out_vec = cute.make_rmem_tensor((_ATTN_D,), elem_ty)
            out_vec.store(norm_f32.load().to(elem_ty))
            cute.autovec_copy(out_vec, epilogue[tid, None])
            cute.arch.fence_proxy("async.shared", space="cta")

        @cute.kernel
        def vae_attn_d64_kernel(
            self,
            qk: cute.TiledMma,
            pv: cute.TiledMma,
            cluster_layout: cute.Layout,
            tq,
            tk,
            tv,
            to,
            heads: cutlass.Constexpr,
            seq_len: cutlass.Constexpr,
            group_tiles: cutlass.Constexpr,
            scale_log2: Float32,
        ):
            elem_ty = self.elem_ty
            two_cta = self.two_cta
            mma_m = _ATTN_PAIR_M if two_cta else _ATTN_M
            q_bytes = mma_m * _ATTN_D * 2
            kv_bytes = _ATTN_N * _ATTN_D * 2
            warp_arrivals = 8 if two_cta else 4

            bx, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            warp = cute.arch.make_warp_uniform(tid // 32)
            if cutlass.const_expr(two_cta):
                cid = bx // 2
                peer = bx % 2
                leader = peer == 0
            else:
                cid = bx
                peer = 0
                leader = True

            pair_idx = cid % group_tiles
            bh = cid // group_tiles
            b = bh // heads
            h = bh % heads

            s = Int32(seq_len)
            n_tiles = (seq_len + (_ATTN_N - 1)) // _ATTN_N
            last_cols_const = seq_len - (n_tiles - 1) * _ATTN_N

            q_tile0 = pair_idx * 2
            q_tile1 = q_tile0 + 1
            has_q1 = q_tile1 * mma_m < s
            if cutlass.const_expr(two_cta):
                out_tile0 = q_tile0 * 2 + peer
                out_tile1 = q_tile1 * 2 + peer
            else:
                out_tile0 = q_tile0
                out_tile1 = q_tile1

            if warp == 10:
                cpasync.prefetch_descriptor(tq.atom)
                cpasync.prefetch_descriptor(tk.atom)
            elif warp == 11:
                cpasync.prefetch_descriptor(tv.atom)
                cpasync.prefetch_descriptor(to.atom)

            arena = SmemAllocator()
            base = arena.allocate_array(Int32, 1)
            free_bar = arena.allocate_array(Int64, 1)
            q_ready = arena.allocate_array(Int64, 2)
            k_ready = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            k_empty = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            v_ready = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            v_empty = arena.allocate_array(Int64, _ATTN_KV_STAGES)
            score_ready = arena.allocate_array(Int64, 2)
            score_free = arena.allocate_array(Int64, 2)
            prob_ready = arena.allocate_array(Int64, 2)
            out_ready = arena.allocate_array(Int64, 2)

            if warp == 0:
                with cute.arch.elect_one():
                    for idx in cutlass.range_constexpr(2):
                        cute.arch.mbarrier_init(q_ready + idx, 1)
                        cute.arch.mbarrier_init(score_ready + idx, 1)
                        cute.arch.mbarrier_init(score_free + idx, warp_arrivals)
                        cute.arch.mbarrier_init(prob_ready + idx, warp_arrivals)
                        cute.arch.mbarrier_init(out_ready + idx, 1)
                    for idx in cutlass.range_constexpr(_ATTN_KV_STAGES):
                        cute.arch.mbarrier_init(k_ready + idx, 1)
                        cute.arch.mbarrier_init(k_empty + idx, 1)
                        cute.arch.mbarrier_init(v_ready + idx, 1)
                        cute.arch.mbarrier_init(v_empty + idx, 1)

            if cutlass.const_expr(two_cta):
                allocator = TmemAllocator(
                    base,
                    barrier_for_retrieve=NamedBarrier(2, _ATTN_BLOCK_THREADS),
                    allocator_warp_id=8,
                    is_two_cta=True,
                    two_cta_tmem_dealloc_mbar_ptr=free_bar,
                )
                cute_pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)
            else:
                allocator = TmemAllocator(
                    base,
                    barrier_for_retrieve=NamedBarrier(2, _ATTN_BLOCK_THREADS),
                    allocator_warp_id=8,
                    is_two_cta=False,
                )

            sq = arena.allocate_tensor(elem_ty, tq.smem_layout.outer, 1024, tq.smem_layout.inner)
            sk = arena.allocate_tensor(elem_ty, tk.smem_layout.outer, 1024, tk.smem_layout.inner)
            sv = arena.allocate_tensor(elem_ty, tv.smem_layout.outer, 1024, tv.smem_layout.inner)
            so0 = cute.make_tensor(
                cute.recast_ptr(sq.iterator, to.smem_layout.inner, elem_ty),
                to.smem_layout.outer,
            )
            so1 = cute.make_tensor(
                cute.recast_ptr(sq[None, None, None, 1].iterator, to.smem_layout.inner, elem_ty),
                to.smem_layout.outer,
            )

            if cutlass.const_expr(two_cta):
                cute_pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
            else:
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()

            allocator.allocate(512)
            allocator.wait_for_alloc()
            tmem = allocator.retrieve_ptr(Float32)

            qk_thr = qk.get_slice(peer)
            pv_thr = pv.get_slice(peer)
            c_layout = qk.make_fragment_C(qk.partition_shape_C((mma_m, _ATTN_N))).layout
            p_layout = pv.make_fragment_A(pv.partition_shape_A((mma_m, _ATTN_N))).layout
            o_layout = pv.make_fragment_C(pv.partition_shape_C((mma_m, _ATTN_D))).layout

            score0 = cute.make_tensor(tmem, c_layout)
            score1 = cute.make_tensor(tmem + _ATTN_N, c_layout)
            prob0 = cute.make_tensor(cute.recast_ptr(tmem + 2 * _ATTN_N, dtype=elem_ty), p_layout)
            prob1 = cute.make_tensor(
                cute.recast_ptr(tmem + 2 * _ATTN_N + _ATTN_N // 2, dtype=elem_ty), p_layout
            )
            out0 = cute.make_tensor(tmem + 3 * _ATTN_N, o_layout)
            out1 = cute.make_tensor(tmem + 3 * _ATTN_N + _ATTN_D, o_layout)

            if warp >= 8:
                cute.arch.setmaxregister_decrease(40)
                if warp == 10:
                    gq0 = cute.local_tile(tq.tma_tensor, (mma_m, _ATTN_D), (q_tile0, 0, h, b))
                    gk = cute.local_tile(tk.tma_tensor, (_ATTN_N, _ATTN_D), (None, 0, h, b))
                    single = cute.make_layout(1)
                    sq_tma, gq0_tma = cpasync.tma_partition(
                        tq.atom,
                        0,
                        single,
                        cute.group_modes(sq, 0, 3),
                        cute.group_modes(qk_thr.partition_A(gq0), 0, 3),
                    )
                    sk_tma, gk_tma = cpasync.tma_partition(
                        tk.atom,
                        0,
                        single,
                        cute.group_modes(sk, 0, 3),
                        cute.group_modes(qk_thr.partition_B(gk), 0, 3),
                    )
                    _attn_upload(
                        tq.atom,
                        gq0_tma,
                        sq_tma[None, 0],
                        q_ready,
                        leader,
                        q_bytes,
                        _ATTN_EVICT_FIRST,
                    )
                    _attn_upload(
                        tk.atom,
                        gk_tma[None, 0],
                        sk_tma[None, 0],
                        k_ready,
                        leader,
                        kv_bytes,
                        _ATTN_EVICT_LAST,
                    )
                    if has_q1:
                        gq1 = cute.local_tile(tq.tma_tensor, (mma_m, _ATTN_D), (q_tile1, 0, h, b))
                        _, gq1_tma = cpasync.tma_partition(
                            tq.atom,
                            0,
                            single,
                            cute.group_modes(sq, 0, 3),
                            cute.group_modes(qk_thr.partition_A(gq1), 0, 3),
                        )
                        _attn_upload(
                            tq.atom,
                            gq1_tma,
                            sq_tma[None, 1],
                            q_ready + 1,
                            leader,
                            q_bytes,
                            _ATTN_EVICT_FIRST,
                        )
                    for tile in cutlass.range(1, n_tiles, unroll=1):
                        slot = tile % _ATTN_KV_STAGES
                        phase = (tile // _ATTN_KV_STAGES) & 1
                        if tile >= _ATTN_KV_STAGES:
                            cute.arch.mbarrier_wait(k_empty + slot, phase ^ 1)
                        _attn_upload(
                            tk.atom,
                            gk_tma[None, tile],
                            sk_tma[None, slot],
                            k_ready + slot,
                            leader,
                            kv_bytes,
                            _ATTN_EVICT_LAST,
                        )
                    _attn_drain_ring(k_empty, n_tiles)

                elif warp == 11:
                    single = cute.make_layout(1)
                    gv = cute.local_tile(tv.tma_tensor, (_ATTN_D, _ATTN_N), (0, None, h, b))
                    sv_tma, gv_tma = cpasync.tma_partition(
                        tv.atom,
                        0,
                        single,
                        cute.group_modes(sv, 0, 3),
                        cute.group_modes(pv_thr.partition_B(gv), 0, 3),
                    )
                    for tile in cutlass.range(n_tiles, unroll=1):
                        slot = tile % _ATTN_KV_STAGES
                        phase = (tile // _ATTN_KV_STAGES) & 1
                        if tile >= _ATTN_KV_STAGES:
                            cute.arch.mbarrier_wait(v_empty + slot, phase ^ 1)
                        _attn_upload(
                            tv.atom,
                            gv_tma[None, tile],
                            sv_tma[None, slot],
                            v_ready + slot,
                            leader,
                            kv_bytes,
                            _ATTN_EVICT_LAST,
                        )
                    _attn_drain_ring(v_empty, n_tiles)

                    NamedBarrier(1, 288).arrive_and_wait()
                    if out_tile0 * _ATTN_M < s:
                        go0 = cute.local_tile(
                            to.tma_tensor, (_ATTN_M, _ATTN_D), (out_tile0, 0, h, b)
                        )
                        so0_tma, go0_tma = cpasync.tma_partition(
                            to.atom,
                            0,
                            single,
                            cute.group_modes(so0, 0, 2),
                            cute.group_modes(go0, 0, 2),
                        )
                        cute.copy(to.atom, so0_tma, go0_tma, cache_policy=Int64(_ATTN_EVICT_FIRST))
                    if out_tile1 * _ATTN_M < s:
                        go1 = cute.local_tile(
                            to.tma_tensor, (_ATTN_M, _ATTN_D), (out_tile1, 0, h, b)
                        )
                        so1_tma, go1_tma = cpasync.tma_partition(
                            to.atom,
                            0,
                            single,
                            cute.group_modes(so1, 0, 2),
                            cute.group_modes(go1, 0, 2),
                        )
                        cute.copy(to.atom, so1_tma, go1_tma, cache_policy=Int64(_ATTN_EVICT_FIRST))
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0)

                elif warp == 8 and leader:
                    aq = qk_thr.make_fragment_A(sq)
                    bk = qk_thr.make_fragment_B(sk)
                    q0 = aq[None, None, None, 0]
                    q1 = aq[None, None, None, 1]
                    cute.arch.mbarrier_wait(q_ready, 0)
                    for tile in cutlass.range(n_tiles, unroll=1):
                        slot = tile % _ATTN_KV_STAGES
                        kv_phase = (tile // _ATTN_KV_STAGES) & 1
                        phase = tile & 1
                        cute.arch.mbarrier_wait(k_ready + slot, kv_phase)
                        ki = bk[None, None, None, slot]
                        if tile > 0:
                            cute.arch.mbarrier_wait(score_free, phase ^ 1)
                            _tmem_after_wait()
                        _attn_multiply(qk, q0, ki, score0, False)
                        _attn_commit_mma_ex(score_ready, two_cta)
                        if has_q1:
                            if tile == 0:
                                cute.arch.mbarrier_wait(q_ready + 1, 0)
                            else:
                                cute.arch.mbarrier_wait(score_free + 1, phase ^ 1)
                                _tmem_after_wait()
                            _attn_multiply(qk, q1, ki, score1, False)
                            _attn_commit_mma_ex(score_ready + 1, two_cta)
                        _attn_commit_mma_ex(k_empty + slot, two_cta)
                    cute.arch.mbarrier_wait(score_free, (n_tiles - 1) & 1)
                    if has_q1:
                        cute.arch.mbarrier_wait(score_free + 1, (n_tiles - 1) & 1)

                elif warp == 9 and leader:
                    bv = pv_thr.make_fragment_B(sv)
                    for tile in cutlass.range(n_tiles, unroll=1):
                        slot = tile % _ATTN_KV_STAGES
                        kv_phase = (tile // _ATTN_KV_STAGES) & 1
                        phase = tile & 1
                        cute.arch.mbarrier_wait(v_ready + slot, kv_phase)
                        vi = bv[None, None, None, slot]
                        cute.arch.mbarrier_wait(prob_ready, phase)
                        _tmem_after_wait()
                        _attn_multiply(pv, prob0, vi, out0, tile > 0)
                        _attn_commit_mma_ex(out_ready, two_cta)
                        if has_q1:
                            cute.arch.mbarrier_wait(prob_ready + 1, phase)
                            _tmem_after_wait()
                            _attn_multiply(pv, prob1, vi, out1, tile > 0)
                            _attn_commit_mma_ex(out_ready + 1, two_cta)
                        _attn_commit_mma_ex(v_empty + slot, two_cta)
            else:
                cute.arch.setmaxregister_increase(232)
                load_score = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(_ATTN_N)), Float32
                )
                store_prob = cute.make_copy_atom(
                    tcgen05.St32x32bOp(tcgen05.Repetition(_ATTN_N // 2)), elem_ty
                )
                load_out = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(_ATTN_D)), Float32
                )
                store_out = cute.make_copy_atom(
                    tcgen05.St32x32bOp(tcgen05.Repetition(_ATTN_D)), Float32
                )
                if warp < 4:
                    self._update_rows(
                        tid,
                        n_tiles,
                        last_cols_const,
                        scale_log2,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score0,
                        prob0,
                        out0,
                        so0,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                    )
                elif has_q1:
                    self._update_rows(
                        tid - _ATTN_ROW_THREADS,
                        n_tiles,
                        last_cols_const,
                        scale_log2,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score1,
                        prob1,
                        out1,
                        so1,
                        score_ready + 1,
                        score_free + 1,
                        prob_ready + 1,
                        out_ready + 1,
                    )
                NamedBarrier(1, 288).arrive()

            cute.arch.sync_threads()
            allocator.relinquish_alloc_permit()
            allocator.free(tmem)

        @cute.jit
        def __call__(
            self,
            q: cute.Tensor,
            k: cute.Tensor,
            v: cute.Tensor,
            out: cute.Tensor,
            scale_log2: Float32,
            stream: cuda_drv.CUstream,
            seq_len: cutlass.Constexpr,
            heads: cutlass.Constexpr,
        ):
            elem_ty = self.elem_ty
            two_cta = self.two_cta
            cta_group = tcgen05.CtaGroup.TWO if two_cta else tcgen05.CtaGroup.ONE
            mma_m = _ATTN_PAIR_M if two_cta else _ATTN_M
            cluster_shape = _ATTN_CLUSTER if two_cta else _ATTN_CLUSTER_1CTA

            qk = bw.make_trivial_tiled_mma(
                elem_ty,
                elem_ty,
                OperandMajorMode.K,
                OperandMajorMode.K,
                Float32,
                cta_group,
                (mma_m, _ATTN_N),
                tcgen05.OperandSource.SMEM,
            )
            pv = bw.make_trivial_tiled_mma(
                elem_ty,
                elem_ty,
                OperandMajorMode.K,
                OperandMajorMode.MN,
                Float32,
                cta_group,
                (mma_m, _ATTN_D),
                tcgen05.OperandSource.TMEM,
            )
            cluster_layout = cute.tiled_divide(cute.make_layout(cluster_shape), (qk.thr_id,))
            qsk = bw.make_smem_layout_a(qk, (mma_m, _ATTN_N, _ATTN_D), elem_ty, 2)
            ksk = bw.make_smem_layout_b(qk, (mma_m, _ATTN_N, _ATTN_D), elem_ty, _ATTN_KV_STAGES)
            vsk = bw.make_smem_layout_b(pv, (mma_m, _ATTN_D, _ATTN_N), elem_ty, _ATTN_KV_STAGES)
            osk = cute.tile_to_shape(
                bw.make_smem_layout_atom(
                    bw.get_smem_layout_atom_ab(OperandMajorMode.K, elem_ty, (_ATTN_M, _ATTN_D)),
                    elem_ty,
                ),
                (_ATTN_M, _ATTN_D),
                order=(0, 1),
            )
            mq = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[1, 3, 2, 0]))
            mk = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[1, 3, 2, 0]))
            mv = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[3, 1, 2, 0]))
            mo = cute.make_tensor(out.iterator, cute.select(out.layout, mode=[1, 3, 2, 0]))
            load = cpasync.CopyBulkTensorTileG2SOp(cta_group)
            tq = cute.nvgpu.make_tiled_tma_atom_A(
                load, mq, qsk, (mma_m, _ATTN_N, _ATTN_D), qk, cluster_layout.shape
            )
            tk = cute.nvgpu.make_tiled_tma_atom_B(
                load, mk, ksk, (mma_m, _ATTN_N, _ATTN_D), qk, cluster_layout.shape
            )
            tv = cute.nvgpu.make_tiled_tma_atom_B(
                load, mv, vsk, (mma_m, _ATTN_D, _ATTN_N), pv, cluster_layout.shape
            )
            to = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), mo, osk, (_ATTN_M, _ATTN_D)
            )

            batch = q.shape[0]
            group_tiles = (seq_len + (2 * mma_m - 1)) // (2 * mma_m)
            total_clusters = batch * heads * group_tiles
            kernel_call = self.vae_attn_d64_kernel(
                qk,
                pv,
                cluster_layout,
                tq,
                tk,
                tv,
                to,
                heads,
                seq_len,
                group_tiles,
                scale_log2,
            )
            if cutlass.const_expr(two_cta):
                kernel_call.launch(
                    grid=(2 * total_clusters, 1, 1),
                    block=(_ATTN_BLOCK_THREADS, 1, 1),
                    cluster=_ATTN_CLUSTER,
                    stream=stream,
                    min_blocks_per_mp=1,
                )
            else:
                kernel_call.launch(
                    grid=(total_clusters, 1, 1),
                    block=(_ATTN_BLOCK_THREADS, 1, 1),
                    stream=stream,
                    min_blocks_per_mp=1,
                )

    _VaeAttnCuteRunner.vae_attn_d64_kernel.set_name_prefix(
        _VaeAttnCuteRunner.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    def _get_compiled_cute_attn_v2(
        device: torch.device,
        is_bf16: bool,
        seq_len: int,
        heads: int,
        two_cta: bool,
        bounded_qk: bool,
        fma_pairs: int,
    ):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        clamped_fma = max(0, min(8, int(fma_pairs)))
        key = (
            dev_idx,
            bool(is_bf16),
            int(seq_len),
            int(heads),
            bool(two_cta),
            bool(bounded_qk),
            clamped_fma,
        )
        fn = _compiled_cute_attn_v2.get(key)
        if fn is None:
            with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
                b_sym = cute.sym_int()
                elem_ty = BFloat16 if is_bf16 else Float16
                strides = (seq_len * heads * _ATTN_D, heads * _ATTN_D, _ATTN_D, 1)
                q_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                k_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                v_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                o_f = make_fake_tensor(
                    elem_ty, (b_sym, seq_len, heads, _ATTN_D), stride=strides, assumed_align=32
                )
                runner = _VaeAttnCuteRunner(
                    is_bf16=is_bf16,
                    two_cta=two_cta,
                    bounded_qk=bounded_qk,
                    fma_pairs=clamped_fma,
                )
                fn = cute.compile(
                    runner,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    Float32((1.0 / math.sqrt(_ATTN_D)) * math.log2(math.e)),
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    seq_len,
                    heads,
                    options="--enable-tvm-ffi",
                )
                _compiled_cute_attn_v2[key] = fn
        return fn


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
    *,
    variant: str | None = None,
) -> None:
    """Launch 256-bit SM100 CuTe-DSL ``scale_resid_rmsnorm`` (``D=2048``)."""
    resolved = (
        resolve_vae_norm_backend(variant) if variant is not None else resolve_vae_norm_backend()
    )
    if not resolved.startswith("cute"):
        resolved = "cute_v2_p256"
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
        variant=resolved,
    )
    fn(x_c, a_c, s_c, w_c, x1_c, m_c, float(eps))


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


def _dispatch_vae_scale_resid_rmsnorm(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    x1: torch.Tensor,
    m: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    *,
    use_cute_norm: bool = False,
) -> None:
    _validate_vae_scale_resid_rmsnorm_inputs(x, a, scale, weight)
    backend = resolve_vae_norm_backend(default="cute_v2_p256" if use_cute_norm else "triton")
    if backend.startswith("cute") and _can_use_cute_norm(x, a, scale, weight, out_dtype):
        launch_vae_scale_resid_rmsnorm_cute(x, a, scale, weight, x1, m, eps, variant=backend)
        return
    launch_vae_scale_resid_rmsnorm_triton(x, a, scale, weight, x1, m, eps)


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
    _dispatch_vae_scale_resid_rmsnorm(
        x, a, scale, weight, x1, m, eps, out_dtype, use_cute_norm=True
    )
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


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_attn_cute_2cta_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_attn_cute_2cta_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    if (
        not q.is_cuda
        or q.ndim != 4
        or q.shape != k.shape
        or q.shape != v.shape
        or q.shape[-1] != _ATTN_D
        or q.dtype not in (torch.float16, torch.bfloat16)
        or q.dtype != k.dtype
        or q.dtype != v.dtype
    ):
        raise ValueError(
            "vae_attn_cute_2cta requires matching CUDA BSHD [B, S, H, 64] fp16/bf16 Q/K/V"
        )
    batch, seq_len, heads, _ = q.shape
    if seq_len <= _ATTN_N or not vae_attn_cute_2cta_available():
        return _vae_cudnn_sdpa_impl(q, k, v, softmax_scale)
    q_c = _ensure_aligned_32(q)
    k_c = _ensure_aligned_32(k)
    v_c = _ensure_aligned_32(v)
    out = torch.empty_like(q_c)
    fn = _get_compiled_cute_attn(q_c.device, q_c.dtype == torch.bfloat16, seq_len, heads)
    scale_log2 = float(softmax_scale) * math.log2(math.e)
    fn(q_c, k_c, v_c, out, scale_log2)
    return out


@_vae_attn_cute_2cta_op.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    del k, v, softmax_scale
    return torch.empty_like(q)


def apply_vae_attn_cute_2cta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """SM100 2-CTA CuTe-DSL lossless dense BSHD attention for ``D=64`` (BF16 & FP16)."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise ValueError("MiniMax-H3 CuTe-DSL 2-CTA VAE attention does not support autograd")
    scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
    return torch.ops.trtllm.minimax_h3_v2_vae_attn_cute_2cta_u2(q, k, v, scale)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_attn_cute_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_attn_cute_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    two_cta: bool,
    bounded_qk: bool,
    fma_pairs: int,
) -> torch.Tensor:
    if (
        not q.is_cuda
        or q.ndim != 4
        or q.shape != k.shape
        or q.shape != v.shape
        or q.shape[-1] != _ATTN_D
        or q.dtype not in (torch.float16, torch.bfloat16)
        or q.dtype != k.dtype
        or q.dtype != v.dtype
    ):
        raise ValueError("vae_attn_cute requires matching CUDA BSHD [B, S, H, 64] fp16/bf16 Q/K/V")
    _, seq_len, heads, _ = q.shape
    if seq_len <= 0 or not vae_attn_cute_available():
        return _vae_cudnn_sdpa_impl(q, k, v, softmax_scale)
    q_c = _ensure_aligned_32(q)
    k_c = _ensure_aligned_32(k)
    v_c = _ensure_aligned_32(v)
    out = torch.empty_like(q_c)
    fn = _get_compiled_cute_attn_v2(
        q_c.device,
        q_c.dtype == torch.bfloat16,
        seq_len,
        heads,
        two_cta,
        bounded_qk,
        fma_pairs,
    )
    scale_log2 = float(softmax_scale) * math.log2(math.e)
    fn(q_c, k_c, v_c, out, scale_log2)
    return out


@_vae_attn_cute_op.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    two_cta: bool,
    bounded_qk: bool,
    fma_pairs: int,
) -> torch.Tensor:
    del k, v, softmax_scale, two_cta, bounded_qk, fma_pairs
    return torch.empty_like(q)


def apply_vae_attn_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    two_cta: bool = False,
    bounded_qk: bool = False,
    fma_pairs: int = 4,
) -> torch.Tensor:
    """Unified SM100 1-CTA/2-CTA 2-warpgroup ping-pong CuTe-DSL D=64 VAE attention."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise ValueError("MiniMax-H3 CuTe-DSL VAE attention does not support autograd")
    scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
    clamped_fma = max(0, min(8, int(fma_pairs)))
    return torch.ops.trtllm.minimax_h3_v2_vae_attn_cute_u2(
        q, k, v, scale, bool(two_cta), bool(bounded_qk), clamped_fma
    )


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

try:
    import flashinfer as _flashinfer  # type: ignore[import-not-found]
except Exception:  # noqa: BLE001
    _flashinfer = None

_FLASHINFER_WORKSPACE_BYTES = 128 * 1024 * 1024
_FLASHINFER_WORKSPACES: dict[tuple[int, int, str], torch.Tensor] = {}
_FLASHINFER_PLANS: dict[tuple, tuple[object, bool]] = {}
_FLASHINFER_ACTIVE_PLAN_KEY: dict[tuple[int, int, str], tuple] = {}


def vae_flashinfer_available() -> bool:
    """Return True if FlashInfer ragged batch prefill is importable on CUDA."""
    return (
        _flashinfer is not None
        and hasattr(_flashinfer, "BatchPrefillWithRaggedKVCacheWrapper")
        and torch.cuda.is_available()
    )


def _resolve_flashinfer_backend(backend: str | None = None) -> str:
    raw = (
        backend
        if backend is not None
        else os.environ.get("TRTLLM_H3_VAE_FLASHINFER_BACKEND", "auto")
    )
    return raw.strip().lower() or "auto"


def _get_flashinfer_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    softmax_scale: float,
    backend: str,
) -> tuple[object, bool]:
    import inspect

    assert _flashinfer is not None
    batch, seq_q, num_heads, head_dim = q.shape
    seq_kv = k.shape[1]
    num_kv_heads = k.shape[2]
    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(q.device)
    stream_id = int(stream.cuda_stream)

    ws_key = (dev_idx, stream_id, backend)
    plan_key = (
        dev_idx,
        stream_id,
        batch,
        seq_q,
        seq_kv,
        num_heads,
        num_kv_heads,
        head_dim,
        q.dtype,
        k.dtype,
        round(float(softmax_scale), 12),
        backend,
    )
    cached = _FLASHINFER_PLANS.get(plan_key)
    if cached is not None and _FLASHINFER_ACTIVE_PLAN_KEY.get(ws_key) == plan_key:
        return cached

    workspace = _FLASHINFER_WORKSPACES.get(ws_key)
    if workspace is None:
        workspace = torch.empty(_FLASHINFER_WORKSPACE_BYTES, dtype=torch.uint8, device=q.device)
        _FLASHINFER_WORKSPACES[ws_key] = workspace

    if cached is not None:
        wrapper, run_takes_sm_scale = cached
    else:
        if backend != "auto":
            try:
                wrapper = _flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
                    workspace, "NHD", backend=backend
                )
            except TypeError:
                wrapper = _flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD")
        else:
            wrapper = _flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD")
        try:
            run_params = inspect.signature(wrapper.run).parameters
            run_takes_sm_scale = "sm_scale" in run_params
        except (TypeError, ValueError):
            run_takes_sm_scale = False

    try:
        plan_params = inspect.signature(wrapper.plan).parameters
    except (TypeError, ValueError):
        plan_params = {}

    plan_kwargs: dict[str, object] = {
        "causal": False,
        "q_data_type": q.dtype,
        "kv_data_type": k.dtype,
    }
    if "sm_scale" in plan_params:
        plan_kwargs["sm_scale"] = float(softmax_scale)
    if "o_data_type" in plan_params:
        plan_kwargs["o_data_type"] = q.dtype

    qo_indptr = torch.arange(batch + 1, dtype=torch.int32, device=q.device) * seq_q
    kv_indptr = torch.arange(batch + 1, dtype=torch.int32, device=q.device) * seq_kv
    stream.synchronize()
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_heads,
        num_kv_heads,
        head_dim,
        **plan_kwargs,
    )
    entry = (wrapper, run_takes_sm_scale)
    if len(_FLASHINFER_PLANS) >= 64:
        _FLASHINFER_PLANS.clear()
    _FLASHINFER_PLANS[plan_key] = entry
    _FLASHINFER_ACTIVE_PLAN_KEY[ws_key] = plan_key
    return entry


def _vae_flashinfer_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    backend: str = "auto",
) -> torch.Tensor:
    if not vae_flashinfer_available():
        return _vae_cudnn_sdpa_impl(q, k, v, softmax_scale)
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    batch, seq_q, num_heads, head_dim = q_c.shape
    num_kv_heads = k_c.shape[2]
    wrapper, run_takes_sm_scale = _get_flashinfer_wrapper(q_c, k_c, softmax_scale, backend)
    q_2d = q_c.view(-1, num_heads, head_dim)
    k_2d = k_c.view(-1, num_kv_heads, head_dim)
    v_2d = v_c.view(-1, num_kv_heads, head_dim)
    if run_takes_sm_scale:
        res = wrapper.run(q_2d, k_2d, v_2d, sm_scale=float(softmax_scale))
    else:
        res = wrapper.run(q_2d, k_2d, v_2d)
    out = res[0] if isinstance(res, tuple) else res
    return out.view(batch, seq_q, num_heads, head_dim)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_flashinfer_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_flashinfer_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    backend: str,
) -> torch.Tensor:
    return _vae_flashinfer_impl(q, k, v, softmax_scale, backend=backend)


@_vae_flashinfer_op.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    backend: str,
) -> torch.Tensor:
    del k, v, softmax_scale, backend
    return torch.empty_like(q)


def apply_vae_flashinfer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    backend: str | None = None,
) -> torch.Tensor:
    """Fullgraph ``torch.compile``-safe FlashInfer dense BSHD attention (BF16 & FP16)."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise ValueError("MiniMax-H3 FlashInfer VAE attention does not support autograd")
    scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
    resolved_backend = _resolve_flashinfer_backend(backend)
    return torch.ops.trtllm.minimax_h3_v2_vae_flashinfer_u2(q, k, v, scale, resolved_backend)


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


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_rmsnorm_bf16_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_rmsnorm_bf16_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("x must be a CUDA FP32, FP16, or BF16 tensor")
    if weight.device != x.device or weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight must be a 1D tensor matching x.shape[-1] on x.device")
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    launch_vae_rmsnorm_fp16(x, weight, out, eps)
    return out


@_vae_rmsnorm_bf16_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x.new_empty(x.shape, dtype=torch.bfloat16)


def apply_vae_rmsnorm_fp16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute FP32 RMSNorm of FP32/FP16/BF16 ``x`` and emit contiguous FP16 output."""
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise ValueError("MiniMax-H3 fused Video VAE RMSNorm does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_rmsnorm_fp16_u2(x, weight, float(eps))


def apply_vae_rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute FP32 RMSNorm of FP32/FP16/BF16 ``x`` and emit contiguous BF16 output."""
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise ValueError("MiniMax-H3 fused Video VAE RMSNorm does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_rmsnorm_bf16_u2(x, weight, float(eps))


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
    _dispatch_vae_scale_resid_rmsnorm(
        x, a, scale, weight, x1, m, eps, torch.float16, use_cute_norm=False
    )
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


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_resid_rmsnorm_bf16_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_scale_resid_rmsnorm_bf16_op(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_vae_scale_resid_rmsnorm_inputs(x, a, scale, weight)
    x1 = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    m = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    _dispatch_vae_scale_resid_rmsnorm(
        x, a, scale, weight, x1, m, eps, torch.bfloat16, use_cute_norm=False
    )
    return x1, m


@_vae_scale_resid_rmsnorm_bf16_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), x.new_empty(x.shape, dtype=torch.bfloat16)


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


def apply_vae_scale_resid_rmsnorm_bf16(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    use_cute_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``x1 = x + a * scale`` and BF16 ``rmsnorm(x1, weight, eps)`` in one pass."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, scale, weight)):
        raise ValueError(
            "MiniMax-H3 fused Video VAE scaled-residual RMSNorm does not support autograd"
        )
    if use_cute_norm:
        return apply_vae_scale_resid_rmsnorm_cute(
            x, a, scale, weight, eps, out_dtype=torch.bfloat16
        )
    return torch.ops.trtllm.minimax_h3_v2_vae_scale_resid_rmsnorm_bf16_u2(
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
