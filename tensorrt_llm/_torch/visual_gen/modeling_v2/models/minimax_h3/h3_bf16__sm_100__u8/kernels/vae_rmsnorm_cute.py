# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for 8-GPU (Ulysses=8) SM100 BF16 ragged-delegation / direct-P2P path.

"""Blackwell SM100+ CuTe-DSL memory-bandwidth kernels for MiniMax-H3 Video ViT VAE decoder.

Provides four SM100-optimized CuTe-DSL kernels targeting the Video ViT VAE decoder (``D = 2048``)
using 256-bit global streaming vector loads/stores (``ld/st.global...v8.u32``), SM100 packed
``fma.rn.f32x2`` / ``mul.rn.f32x2`` arithmetic, single-instruction ``cvt.rn.f16x2.f32`` (``F2FP``)
packing, and hardware TMA bulk L2 prefetch (``cp.async.bulk.prefetch.L2``):

1. ``vae_scale_resid_rmsnorm_fp16_cute`` (71 calls/decode, ``~1.10 GB``/call at ``B = 25``):
   Single-pass ``x1 = x + fp32(a) * scale`` (FP32) + ``m = fp16(rmsnorm(x1, weight, eps))`` (FP16).
   Supports four launch variants via ``TLLM_H3_VAE_RMSNORM_VARIANT`` for GB200 characterization:
   ``nonpers_t128`` (default, 100% 256-bit ``v8.u32`` on all 6 streams + TMA L2 prefetch),
   ``pers_t128`` (persistent register-resident ``scale``/``weight``, double-buffered SMEM reduction),
   ``nonpers_t256`` (8-warp 256-thread non-persistent), and ``pers_t256`` (8-warp persistent).
2. ``vae_rmsnorm_fp16_cute``:
   Standalone FP32 -> FP16 RMSNorm (``D = 2048``) for non-fused Block 0 / standalone callers.
3. ``vae_proj_in_pad_rmsnorm_fp16_cute`` (1 call/decode, collapses 6 kernels -> 1):
   Fuses ``proj_in.bias`` (bit-exact ``add.rn.f16x2``) + ``register_tokens`` + zero ``cls_token``
   padding + FP16 -> FP32 promotion + Block 0 ``norm1`` RMSNorm -> ``(x_fp32, m_fp16)``.
4. ``vae_scale_resid_layernorm_slice_fp16_cute`` (1 call/decode, collapses 3 kernels -> 1, 3x traffic cut):
   Fuses Block 35 ``scale_resid_add`` + two-pass centered FP32 ``norm_out`` LayerNorm +
   FP32 -> FP16 cast + ``[:, :num_patches, :]`` slice directly into contiguous ``[B, P, 2048]`` FP16.
5. ``vae_unpatchify_fp16_cute`` (1 call/decode, bit-exact 256-bit SMEM-coalesced 8D transpose):
   Replaces PyTorch's unvectorized ``permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()`` for ``patch_size = 16``.

All compiled executables use dynamic symbolic row/batch dimensions (``cute.sym_int()``) with
``make_fake_stream(use_tvm_ffi_env_stream=True)`` and ``options="--enable-tvm-ffi"``, so a single
compiled cubin per device handles every dynamic tile-batch size (``B = 1, 4, 21..26, ...``) with
zero recompilation and full ``torch.compile(fullgraph=True)`` + CUDA-graph compatibility.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

cute = None
dsl_user_op = None
try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from cutlass.cutlass_dsl import T, dsl_user_op

    _CUTE_AVAILABLE = True
except ImportError:
    _CUTE_AVAILABLE = False

VAE_RMSNORM_HIDDEN_DIM = 2048
VAE_UNPATCHIFY_PATCH_SIZE = 16

_D = VAE_RMSNORM_HIDDEN_DIM
_INV_D = 1.0 / _D
_F32_ROW_BYTES = _D * 4  # 8192 bytes (256-byte aligned)
_F16_ROW_BYTES = _D * 2  # 4096 bytes (256-byte aligned)

# TMA bulk L2 prefetch cadence for non-persistent 1-row/CTA grids.
_PF_GRP = 4
_PF_DIST = 1024

_STREAM = ".L1::no_allocate"
_KEEP = ".L1::evict_last"

_VALID_VARIANTS = ("nonpers_t128", "pers_t128", "nonpers_t256", "pers_t256")


def vae_rmsnorm_cute_variant() -> str:
    """Return active SM100 CuTe-DSL scale-resid-RMSNorm variant (default ``nonpers_t128``)."""
    raw = os.environ.get("TLLM_H3_VAE_RMSNORM_VARIANT", "nonpers_t128").strip().lower()
    if raw not in _VALID_VARIANTS:
        return "nonpers_t128"
    return raw


def vae_extra_fusions_enabled() -> bool:
    """Return True when entry/exit/unpatchify CuTe-DSL VAE fusions are enabled."""
    raw = os.environ.get("TLLM_H3_VAE_EXTRA_FUSIONS", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


_SM100_CACHE: dict[int, bool] = {}


def vae_rmsnorm_cute_available(device: torch.device | None = None) -> bool:
    """Return True when Blackwell SM100+ CuTe-DSL Video VAE kernels are usable on ``device``."""
    if not _CUTE_AVAILABLE or not torch.cuda.is_available():
        return False
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cached = _SM100_CACHE.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_capability(idx)[0] >= 10
        _SM100_CACHE[idx] = cached
    return cached


def _ensure_aligned_32(t: torch.Tensor) -> torch.Tensor:
    """Ensure ``t`` is contiguous and 32-byte aligned for 256-bit ``ld/st.v8.u32`` instructions."""
    if not t.is_contiguous():
        t = t.contiguous()
    if t.data_ptr() % 32 != 0:
        t = t.clone()
    return t


if _CUTE_AVAILABLE and cute is not None and dsl_user_op is not None:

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
    def _u32_to_f32(u: Uint32, *, loc=None, ip=None) -> Float32:
        return Float32(llvm.bitcast(T.f32(), Uint32(u).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))

    @dsl_user_op
    def _f32_to_u32(f: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(llvm.bitcast(T.i32(), Float32(f).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))

    @dsl_user_op
    def ld_v8_u32(addr: Int64, hint: str, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc" + hint + ".v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def st_v8_u32_stream(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.L2::evict_first.v8.u32 "
            "[$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
            "l,r,r,r,r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_v4_u32_stream(addr: Int64, *, loc=None, ip=None):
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
    def st_v4_u32_stream(addr: Int64, v, *, loc=None, ip=None):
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
    def ld_shared_v4f(addr: Int32, *, loc=None, ip=None):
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
    def st_shared_f32(addr: Int32, v: Float32, *, loc=None, ip=None):
        _asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
            "st.shared.f32 [$0], $1;",
            "r,f",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_shared_v4u(addr: Int32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def st_shared_v4u(addr: Int32, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def prefetch_l2(addr: Int64, nbytes: Int32, *, loc=None, ip=None):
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
    def unpack_f16x2(v: Uint32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [Uint32(v).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 l, h;\nmov.b32 {l, h}, $2;\ncvt.f32.f16 $0, l;\ncvt.f32.f16 $1, h;\n}",
            "=f,=f,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def pack_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
        """Pack two FP32 values into one f16x2 word (``lo`` in low 16 bits) via one ``F2FP``."""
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
    def add_f16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
                "add.rn.f16x2 $0, $1, $2;",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def fma2(a, b, c, *, loc=None, ip=None):
        """Packed SM100 ``(a0, a1) * (b0, b1) + (c0, c1)`` via one ``FFMA2``."""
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
    def mul2(a, b, *, loc=None, ip=None):
        """Packed SM100 ``(a0 * b0, a1 * b1)`` via one ``FMUL2``."""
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

    @cute.jit
    def _ld_v8_f32(addr: Int64, hint: cutlass.Constexpr):
        raw = ld_v8_u32(addr, hint + (".L2::evict_first" if hint == _STREAM else ""))
        return tuple(_u32_to_f32(raw[i]) for i in range(8))

    @cute.jit
    def _st_v8_f32_stream(addr: Int64, vals):
        st_v8_u32_stream(addr, [_f32_to_u32(vals[i]) for i in range(8)])

    @cute.jit
    def _reduce_and_emit_rmsnorm_t128(
        y0,
        y1,
        x1_p: Int64,
        m_p: Int64,
        w_p: Int64,
        off_f32_0: Int64,
        off_f32_1: Int64,
        off_f16: Int64,
        red_slot: Int32,
        lane: Int32,
        warp: Int32,
        eps: Float32,
    ):
        """Store ``x1``, reduce sum-of-squares across 4 warps, load ``w``, and store FP16 ``m``."""
        _st_v8_f32_stream(x1_p + off_f32_0, y0)
        _st_v8_f32_stream(x1_p + off_f32_1, y1)

        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        for k in cutlass.range_constexpr(4):
            p0 = (y0[2 * k], y0[2 * k + 1])
            p1 = (y1[2 * k], y1[2 * k + 1])
            acc0 = fma2(p0, p0, acc0)
            acc1 = fma2(p1, p1, acc1)
        ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            st_shared_f32(red_slot + warp * Int32(4), ss)
        cute.arch.barrier()
        r = ld_shared_v4f(red_slot)
        tot = (r[0] + r[1]) + (r[2] + r[3])
        rstd = cute.math.rsqrt(tot * Float32(_INV_D) + eps, fastmath=True)
        rs2 = (rstd, rstd)

        w0 = _ld_v8_f32(w_p + off_f32_0, _KEEP)
        w1 = _ld_v8_f32(w_p + off_f32_1, _KEEP)
        out_w = []
        for k in cutlass.range_constexpr(4):
            t = mul2(mul2((y0[2 * k], y0[2 * k + 1]), rs2), (w0[2 * k], w0[2 * k + 1]))
            out_w.append(pack_f16x2(t[0], t[1]))
        for k in cutlass.range_constexpr(4):
            t = mul2(mul2((y1[2 * k], y1[2 * k + 1]), rs2), (w1[2 * k], w1[2 * k + 1]))
            out_w.append(pack_f16x2(t[0], t[1]))
        st_v8_u32_stream(m_p + off_f16, out_w)

    # =========================================================================
    # 1. Core 71-call kernel: vae_scale_resid_rmsnorm_fp16 (4 launch variants)
    # =========================================================================

    @cute.kernel
    def h3_vae_scale_resid_rmsnorm_fp16_cute(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mS: cute.Tensor,
        mW: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        eps: Float32,
    ):
        """Non-persistent 128-thread (4-warp) SM100 scale-resid + FP16 RMSNorm (100% 256-bit v8)."""
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        red_base = red.iterator.toint()

        x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
        a_base = mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
        if tidx == 0:
            if row % _PF_GRP == 0:
                rp = row + _PF_DIST
                nrow = cutlass.min(mX.shape[0] - rp, _PF_GRP)
                if nrow > 0:
                    prefetch_l2(x_base + Int64(rp) * _F32_ROW_BYTES, nrow * _F32_ROW_BYTES)
                    prefetch_l2(a_base + Int64(rp) * _F16_ROW_BYTES, nrow * _F16_ROW_BYTES)

        off_f32_0 = Int64(tidx * 64)
        off_f32_1 = off_f32_0 + Int64(32)
        off_f16 = Int64(tidx * 32)
        f32_row = Int64(row) * _F32_ROW_BYTES
        f16_row = Int64(row) * _F16_ROW_BYTES

        x0 = _ld_v8_f32(x_base + f32_row + off_f32_0, _STREAM)
        x1_in = _ld_v8_f32(x_base + f32_row + off_f32_1, _STREAM)
        aw = ld_v8_u32(a_base + f16_row + off_f16, _STREAM + ".L2::evict_first")
        s_base = mS.iterator.toint()  # pyrefly: ignore[missing-attribute]
        s0 = _ld_v8_f32(s_base + off_f32_0, _KEEP)
        s1 = _ld_v8_f32(s_base + off_f32_1, _KEEP)

        y0 = []
        y1 = []
        for k in cutlass.range_constexpr(4):
            af = unpack_f16x2(aw[k])
            p = fma2(af, (s0[2 * k], s0[2 * k + 1]), (x0[2 * k], x0[2 * k + 1]))
            y0.append(p[0])
            y0.append(p[1])
        for k in cutlass.range_constexpr(4):
            af = unpack_f16x2(aw[4 + k])
            p = fma2(af, (s1[2 * k], s1[2 * k + 1]), (x1_in[2 * k], x1_in[2 * k + 1]))
            y1.append(p[0])
            y1.append(p[1])

        _reduce_and_emit_rmsnorm_t128(
            y0,
            y1,
            mX1.iterator.toint() + f32_row,  # pyrefly: ignore[missing-attribute]
            mM.iterator.toint() + f16_row,  # pyrefly: ignore[missing-attribute]
            mW.iterator.toint(),  # pyrefly: ignore[missing-attribute]
            off_f32_0,
            off_f32_1,
            off_f16,
            red_base,
            lane,
            warp,
            eps,
        )

    @cute.kernel
    def h3_vae_scale_resid_rmsnorm_fp16_cute_pers_t128(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mS: cute.Tensor,
        mW: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        eps: Float32,
    ):
        """Persistent 128-thread SM100 scale-resid + FP16 RMSNorm (register-resident scale/weight)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        # Double-buffered 4-float reduction slots eliminate a second barrier per row.
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        off_f32_0 = Int64(tidx * 64)
        off_f32_1 = off_f32_0 + Int64(32)
        off_f16 = Int64(tidx * 32)

        s_base = mS.iterator.toint()  # pyrefly: ignore[missing-attribute]
        w_base = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
        s0 = _ld_v8_f32(s_base + off_f32_0, _KEEP)
        s1 = _ld_v8_f32(s_base + off_f32_1, _KEEP)
        w0 = _ld_v8_f32(w_base + off_f32_0, _KEEP)
        w1 = _ld_v8_f32(w_base + off_f32_1, _KEEP)

        x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
        a_base = mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
        x1_base = mX1.iterator.toint()  # pyrefly: ignore[missing-attribute]
        m_base = mM.iterator.toint()  # pyrefly: ignore[missing-attribute]
        num_rows = mX.shape[0]

        row = Int32(bidx)
        parity = Int32(0)
        while row < num_rows:
            next_row = row + Int32(gdim)
            if tidx == 0:
                if next_row < num_rows:
                    prefetch_l2(x_base + Int64(next_row) * _F32_ROW_BYTES, Int32(_F32_ROW_BYTES))
                    prefetch_l2(a_base + Int64(next_row) * _F16_ROW_BYTES, Int32(_F16_ROW_BYTES))

            f32_row = Int64(row) * _F32_ROW_BYTES
            f16_row = Int64(row) * _F16_ROW_BYTES

            x0 = _ld_v8_f32(x_base + f32_row + off_f32_0, _STREAM)
            x1_in = _ld_v8_f32(x_base + f32_row + off_f32_1, _STREAM)
            aw = ld_v8_u32(a_base + f16_row + off_f16, _STREAM + ".L2::evict_first")

            y0 = []
            y1 = []
            acc0 = (Float32(0.0), Float32(0.0))
            acc1 = (Float32(0.0), Float32(0.0))
            for k in cutlass.range_constexpr(4):
                af = unpack_f16x2(aw[k])
                p = fma2(af, (s0[2 * k], s0[2 * k + 1]), (x0[2 * k], x0[2 * k + 1]))
                y0.append(p[0])
                y0.append(p[1])
                acc0 = fma2(p, p, acc0)
            for k in cutlass.range_constexpr(4):
                af = unpack_f16x2(aw[4 + k])
                p = fma2(af, (s1[2 * k], s1[2 * k + 1]), (x1_in[2 * k], x1_in[2 * k + 1]))
                y1.append(p[0])
                y1.append(p[1])
                acc1 = fma2(p, p, acc1)

            _st_v8_f32_stream(x1_base + f32_row + off_f32_0, y0)
            _st_v8_f32_stream(x1_base + f32_row + off_f32_1, y1)

            ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
            ss = cute.arch.warp_reduction_sum(ss)
            red_slot = red_base + parity * Int32(16)
            if lane == 0:
                st_shared_f32(red_slot + warp * Int32(4), ss)
            cute.arch.barrier()
            r = ld_shared_v4f(red_slot)
            tot = (r[0] + r[1]) + (r[2] + r[3])
            rstd = cute.math.rsqrt(tot * Float32(_INV_D) + eps, fastmath=True)
            rs2 = (rstd, rstd)

            out_w = []
            for k in cutlass.range_constexpr(4):
                t = mul2(mul2((y0[2 * k], y0[2 * k + 1]), rs2), (w0[2 * k], w0[2 * k + 1]))
                out_w.append(pack_f16x2(t[0], t[1]))
            for k in cutlass.range_constexpr(4):
                t = mul2(mul2((y1[2 * k], y1[2 * k + 1]), rs2), (w1[2 * k], w1[2 * k + 1]))
                out_w.append(pack_f16x2(t[0], t[1]))
            st_v8_u32_stream(m_base + f16_row + off_f16, out_w)

            parity = Int32(1) - parity
            row = next_row

    @cute.kernel
    def h3_vae_scale_resid_rmsnorm_fp16_cute_nonpers_t256(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mS: cute.Tensor,
        mW: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        eps: Float32,
    ):
        """Non-persistent 256-thread (8-warp) SM100 scale-resid + FP16 RMSNorm."""
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
        a_base = mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
        if tidx == 0:
            if row % _PF_GRP == 0:
                rp = row + _PF_DIST
                nrow = cutlass.min(mX.shape[0] - rp, _PF_GRP)
                if nrow > 0:
                    prefetch_l2(x_base + Int64(rp) * _F32_ROW_BYTES, nrow * _F32_ROW_BYTES)
                    prefetch_l2(a_base + Int64(rp) * _F16_ROW_BYTES, nrow * _F16_ROW_BYTES)

        off_f32 = Int64(tidx * 32)
        off_f16 = Int64(tidx * 16)
        f32_row = Int64(row) * _F32_ROW_BYTES
        f16_row = Int64(row) * _F16_ROW_BYTES

        x0 = _ld_v8_f32(x_base + f32_row + off_f32, _STREAM)
        aw = ld_v4_u32_stream(a_base + f16_row + off_f16)
        s0 = _ld_v8_f32(
            mS.iterator.toint() + off_f32,  # pyrefly: ignore[missing-attribute]
            _KEEP,
        )

        y0 = []
        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        for k in cutlass.range_constexpr(4):
            af = unpack_f16x2(aw[k])
            p = fma2(af, (s0[2 * k], s0[2 * k + 1]), (x0[2 * k], x0[2 * k + 1]))
            y0.append(p[0])
            y0.append(p[1])
            if k % 2 == 0:
                acc0 = fma2(p, p, acc0)
            else:
                acc1 = fma2(p, p, acc1)

        _st_v8_f32_stream(
            mX1.iterator.toint() + f32_row + off_f32,  # pyrefly: ignore[missing-attribute]
            y0,
        )

        ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            st_shared_f32(red_base + warp * Int32(4), ss)
        cute.arch.barrier()
        r0 = ld_shared_v4f(red_base)
        r1 = ld_shared_v4f(red_base + Int32(16))
        tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
        rstd = cute.math.rsqrt(tot * Float32(_INV_D) + eps, fastmath=True)
        rs2 = (rstd, rstd)

        w0 = _ld_v8_f32(
            mW.iterator.toint() + off_f32,  # pyrefly: ignore[missing-attribute]
            _KEEP,
        )
        out_w = []
        for k in cutlass.range_constexpr(4):
            t = mul2(mul2((y0[2 * k], y0[2 * k + 1]), rs2), (w0[2 * k], w0[2 * k + 1]))
            out_w.append(pack_f16x2(t[0], t[1]))
        st_v4_u32_stream(
            mM.iterator.toint() + f16_row + off_f16,  # pyrefly: ignore[missing-attribute]
            out_w,
        )

    @cute.kernel
    def h3_vae_scale_resid_rmsnorm_fp16_cute_pers_t256(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mS: cute.Tensor,
        mW: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        eps: Float32,
    ):
        """Persistent 256-thread (8-warp) SM100 scale-resid + FP16 RMSNorm."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((16,)), byte_alignment=16)
        red_base = red.iterator.toint()

        off_f32 = Int64(tidx * 32)
        off_f16 = Int64(tidx * 16)
        s0 = _ld_v8_f32(
            mS.iterator.toint() + off_f32,  # pyrefly: ignore[missing-attribute]
            _KEEP,
        )
        w0 = _ld_v8_f32(
            mW.iterator.toint() + off_f32,  # pyrefly: ignore[missing-attribute]
            _KEEP,
        )

        x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
        a_base = mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
        x1_base = mX1.iterator.toint()  # pyrefly: ignore[missing-attribute]
        m_base = mM.iterator.toint()  # pyrefly: ignore[missing-attribute]
        num_rows = mX.shape[0]

        row = Int32(bidx)
        parity = Int32(0)
        while row < num_rows:
            next_row = row + Int32(gdim)
            if tidx == 0:
                if next_row < num_rows:
                    prefetch_l2(x_base + Int64(next_row) * _F32_ROW_BYTES, Int32(_F32_ROW_BYTES))
                    prefetch_l2(a_base + Int64(next_row) * _F16_ROW_BYTES, Int32(_F16_ROW_BYTES))

            f32_row = Int64(row) * _F32_ROW_BYTES
            f16_row = Int64(row) * _F16_ROW_BYTES

            x0 = _ld_v8_f32(x_base + f32_row + off_f32, _STREAM)
            aw = ld_v4_u32_stream(a_base + f16_row + off_f16)

            y0 = []
            acc0 = (Float32(0.0), Float32(0.0))
            acc1 = (Float32(0.0), Float32(0.0))
            for k in cutlass.range_constexpr(4):
                af = unpack_f16x2(aw[k])
                p = fma2(af, (s0[2 * k], s0[2 * k + 1]), (x0[2 * k], x0[2 * k + 1]))
                y0.append(p[0])
                y0.append(p[1])
                if k % 2 == 0:
                    acc0 = fma2(p, p, acc0)
                else:
                    acc1 = fma2(p, p, acc1)

            _st_v8_f32_stream(x1_base + f32_row + off_f32, y0)

            ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
            ss = cute.arch.warp_reduction_sum(ss)
            red_slot = red_base + parity * Int32(32)
            if lane == 0:
                st_shared_f32(red_slot + warp * Int32(4), ss)
            cute.arch.barrier()
            r0 = ld_shared_v4f(red_slot)
            r1 = ld_shared_v4f(red_slot + Int32(16))
            tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
            rstd = cute.math.rsqrt(tot * Float32(_INV_D) + eps, fastmath=True)
            rs2 = (rstd, rstd)

            out_w = []
            for k in cutlass.range_constexpr(4):
                t = mul2(mul2((y0[2 * k], y0[2 * k + 1]), rs2), (w0[2 * k], w0[2 * k + 1]))
                out_w.append(pack_f16x2(t[0], t[1]))
            st_v4_u32_stream(m_base + f16_row + off_f16, out_w)

            parity = Int32(1) - parity
            row = next_row

    # =========================================================================
    # 2. Standalone RMSNorm (D = 2048, FP32 -> FP16)
    # =========================================================================

    @cute.kernel
    def h3_vae_rmsnorm_fp16_cute(
        mX: cute.Tensor,
        mW: cute.Tensor,
        mM: cute.Tensor,
        eps: Float32,
    ):
        """128-thread SM100 FP32 -> FP16 RMSNorm (100% 256-bit v8.u32)."""
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        red_base = red.iterator.toint()

        x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
        if tidx == 0:
            if row % _PF_GRP == 0:
                rp = row + _PF_DIST
                nrow = cutlass.min(mX.shape[0] - rp, _PF_GRP)
                if nrow > 0:
                    prefetch_l2(x_base + Int64(rp) * _F32_ROW_BYTES, nrow * _F32_ROW_BYTES)

        off_f32_0 = Int64(tidx * 64)
        off_f32_1 = off_f32_0 + Int64(32)
        off_f16 = Int64(tidx * 32)
        f32_row = Int64(row) * _F32_ROW_BYTES
        f16_row = Int64(row) * _F16_ROW_BYTES

        x0 = _ld_v8_f32(x_base + f32_row + off_f32_0, _STREAM)
        x1_in = _ld_v8_f32(x_base + f32_row + off_f32_1, _STREAM)

        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        for k in cutlass.range_constexpr(4):
            p0 = (x0[2 * k], x0[2 * k + 1])
            p1 = (x1_in[2 * k], x1_in[2 * k + 1])
            acc0 = fma2(p0, p0, acc0)
            acc1 = fma2(p1, p1, acc1)
        ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            st_shared_f32(red_base + warp * Int32(4), ss)
        cute.arch.barrier()
        r = ld_shared_v4f(red_base)
        tot = (r[0] + r[1]) + (r[2] + r[3])
        rstd = cute.math.rsqrt(tot * Float32(_INV_D) + eps, fastmath=True)
        rs2 = (rstd, rstd)

        w_base = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
        w0 = _ld_v8_f32(w_base + off_f32_0, _KEEP)
        w1 = _ld_v8_f32(w_base + off_f32_1, _KEEP)
        out_w = []
        for k in cutlass.range_constexpr(4):
            t = mul2(mul2((x0[2 * k], x0[2 * k + 1]), rs2), (w0[2 * k], w0[2 * k + 1]))
            out_w.append(pack_f16x2(t[0], t[1]))
        for k in cutlass.range_constexpr(4):
            t = mul2(mul2((x1_in[2 * k], x1_in[2 * k + 1]), rs2), (w1[2 * k], w1[2 * k + 1]))
            out_w.append(pack_f16x2(t[0], t[1]))
        st_v8_u32_stream(
            mM.iterator.toint() + f16_row + off_f16,  # pyrefly: ignore[missing-attribute]
            out_w,
        )

    # =========================================================================
    # 3. Fused Decoder Entry: proj_in.bias + pad(reg, cls) + Block 0 norm1
    # =========================================================================

    @cute.kernel
    def h3_vae_proj_in_pad_rmsnorm_fp16_cute(
        mY: cute.Tensor,
        mBias: cute.Tensor,
        mReg: cute.Tensor,
        mW: cute.Tensor,
        mXOut: cute.Tensor,
        mMOut: cute.Tensor,
        num_patches: Int32,
        num_reg: Int32,
        seq_len: Int32,
        eps: Float32,
    ):
        """Fused proj_in bias add (bit-exact f16x2) + reg/cls cat + FP32 cast + Block-0 RMSNorm."""
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        red_base = red.iterator.toint()

        b = row // seq_len
        t = row - b * seq_len

        off_f32_0 = Int64(tidx * 64)
        off_f32_1 = off_f32_0 + Int64(32)
        off_f16 = Int64(tidx * 32)
        x_out_p = (
            mXOut.iterator.toint()  # pyrefly: ignore[missing-attribute]
            + Int64(row) * _F32_ROW_BYTES
        )
        m_out_p = (
            mMOut.iterator.toint()  # pyrefly: ignore[missing-attribute]
            + Int64(row) * _F16_ROW_BYTES
        )
        w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]

        if t < num_patches:
            in_row = b * num_patches + t
            y_base = mY.iterator.toint()  # pyrefly: ignore[missing-attribute]
            if tidx == 0:
                if row % _PF_GRP == 0:
                    rp = in_row + _PF_DIST
                    nrow = cutlass.min(mY.shape[0] - rp, _PF_GRP)
                    if nrow > 0:
                        prefetch_l2(y_base + Int64(rp) * _F16_ROW_BYTES, nrow * _F16_ROW_BYTES)

            yw = ld_v8_u32(
                y_base + Int64(in_row) * _F16_ROW_BYTES + off_f16, _STREAM + ".L2::evict_first"
            )
            bw = ld_v8_u32(
                mBias.iterator.toint() + off_f16,  # pyrefly: ignore[missing-attribute]
                _KEEP,
            )
            x0 = []
            x1_v = []
            for k in cutlass.range_constexpr(4):
                yb = add_f16x2(yw[k], bw[k])
                p = unpack_f16x2(yb)
                x0.append(p[0])
                x0.append(p[1])
            for k in cutlass.range_constexpr(4):
                yb = add_f16x2(yw[4 + k], bw[4 + k])
                p = unpack_f16x2(yb)
                x1_v.append(p[0])
                x1_v.append(p[1])

            _reduce_and_emit_rmsnorm_t128(
                x0,
                x1_v,
                x_out_p,
                m_out_p,
                w_p,
                off_f32_0,
                off_f32_1,
                off_f16,
                red_base,
                lane,
                warp,
                eps,
            )
        elif t < num_patches + num_reg:
            r_idx = t - num_patches
            reg_p = (
                mReg.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(r_idx) * _F32_ROW_BYTES
            )
            x0 = _ld_v8_f32(reg_p + off_f32_0, _KEEP)
            x1_v = _ld_v8_f32(reg_p + off_f32_1, _KEEP)
            _reduce_and_emit_rmsnorm_t128(
                x0,
                x1_v,
                x_out_p,
                m_out_p,
                w_p,
                off_f32_0,
                off_f32_1,
                off_f16,
                red_base,
                lane,
                warp,
                eps,
            )
        else:
            zf = [Float32(0.0) for _ in range(8)]
            zu = [Uint32(0) for _ in range(8)]
            _st_v8_f32_stream(x_out_p + off_f32_0, zf)
            _st_v8_f32_stream(x_out_p + off_f32_1, zf)
            st_v8_u32_stream(m_out_p + off_f16, zu)

    # =========================================================================
    # 4. Fused Decoder Exit: Block-35 scale_resid + norm_out LayerNorm + slice
    # =========================================================================

    @cute.kernel
    def h3_vae_scale_resid_layernorm_slice_fp16_cute(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mS: cute.Tensor,
        mW: cute.Tensor,
        mB: cute.Tensor,
        mOut: cute.Tensor,
        num_patches: Int32,
        seq_len: Int32,
        eps: Float32,
    ):
        """Fused Block-35 scale_resid_add + 2-pass FP32 LayerNorm + FP16 cast + [:, :P, :] slice."""
        tidx, _, _ = cute.arch.thread_idx()
        out_row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        # Slot 0 (+0..+15B): sum for mean; Slot 1 (+16..+31B): sum-sq for variance.
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        b = out_row // num_patches
        t = out_row - b * num_patches
        in_row = b * seq_len + t

        x_base = mX.iterator.toint()  # pyrefly: ignore[missing-attribute]
        a_base = mA.iterator.toint()  # pyrefly: ignore[missing-attribute]
        if tidx == 0:
            if out_row % _PF_GRP == 0:
                rp = in_row + _PF_DIST
                nrow = cutlass.min(mX.shape[0] - rp, _PF_GRP)
                if nrow > 0:
                    prefetch_l2(x_base + Int64(rp) * _F32_ROW_BYTES, nrow * _F32_ROW_BYTES)
                    prefetch_l2(a_base + Int64(rp) * _F16_ROW_BYTES, nrow * _F16_ROW_BYTES)

        off_f32_0 = Int64(tidx * 64)
        off_f32_1 = off_f32_0 + Int64(32)
        off_f16 = Int64(tidx * 32)
        f32_in = Int64(in_row) * _F32_ROW_BYTES
        f16_in = Int64(in_row) * _F16_ROW_BYTES

        x0 = _ld_v8_f32(x_base + f32_in + off_f32_0, _STREAM)
        x1_in = _ld_v8_f32(x_base + f32_in + off_f32_1, _STREAM)
        aw = ld_v8_u32(a_base + f16_in + off_f16, _STREAM + ".L2::evict_first")
        s_base = mS.iterator.toint()  # pyrefly: ignore[missing-attribute]
        s0 = _ld_v8_f32(s_base + off_f32_0, _KEEP)
        s1 = _ld_v8_f32(s_base + off_f32_1, _KEEP)

        y0 = []
        y1 = []
        s_sum0 = Float32(0.0)
        s_sum1 = Float32(0.0)
        for k in cutlass.range_constexpr(4):
            af = unpack_f16x2(aw[k])
            p = fma2(af, (s0[2 * k], s0[2 * k + 1]), (x0[2 * k], x0[2 * k + 1]))
            y0.append(p[0])
            y0.append(p[1])
            s_sum0 = s_sum0 + p[0] + p[1]
        for k in cutlass.range_constexpr(4):
            af = unpack_f16x2(aw[4 + k])
            p = fma2(af, (s1[2 * k], s1[2 * k + 1]), (x1_in[2 * k], x1_in[2 * k + 1]))
            y1.append(p[0])
            y1.append(p[1])
            s_sum1 = s_sum1 + p[0] + p[1]

        # Pass 1: exact mean across 4 warps.
        part_sum = cute.arch.warp_reduction_sum(s_sum0 + s_sum1)
        if lane == 0:
            st_shared_f32(red_base + warp * Int32(4), part_sum)
        cute.arch.barrier()
        rm = ld_shared_v4f(red_base)
        mean = ((rm[0] + rm[1]) + (rm[2] + rm[3])) * Float32(_INV_D)

        # Pass 2: centered variance (in registers, zero extra memory traffic, no cancellation).
        d0 = []
        d1 = []
        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        for k in cutlass.range_constexpr(4):
            c0 = y0[2 * k] - mean
            c1 = y0[2 * k + 1] - mean
            d0.append(c0)
            d0.append(c1)
            acc0 = fma2((c0, c1), (c0, c1), acc0)
        for k in cutlass.range_constexpr(4):
            c0 = y1[2 * k] - mean
            c1 = y1[2 * k + 1] - mean
            d1.append(c0)
            d1.append(c1)
            acc1 = fma2((c0, c1), (c0, c1), acc1)

        part_sq = cute.arch.warp_reduction_sum((acc0[0] + acc1[0]) + (acc0[1] + acc1[1]))
        if lane == 0:
            st_shared_f32(red_base + Int32(16) + warp * Int32(4), part_sq)
        cute.arch.barrier()
        rv = ld_shared_v4f(red_base + Int32(16))
        var = ((rv[0] + rv[1]) + (rv[2] + rv[3])) * Float32(_INV_D)
        rstd = cute.math.rsqrt(var + eps, fastmath=True)
        rs2 = (rstd, rstd)

        w_base = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
        b_base = mB.iterator.toint()  # pyrefly: ignore[missing-attribute]
        w0 = _ld_v8_f32(w_base + off_f32_0, _KEEP)
        w1 = _ld_v8_f32(w_base + off_f32_1, _KEEP)
        b0 = _ld_v8_f32(b_base + off_f32_0, _KEEP)
        b1 = _ld_v8_f32(b_base + off_f32_1, _KEEP)

        out_w = []
        for k in cutlass.range_constexpr(4):
            t2 = fma2(
                mul2((d0[2 * k], d0[2 * k + 1]), rs2),
                (w0[2 * k], w0[2 * k + 1]),
                (b0[2 * k], b0[2 * k + 1]),
            )
            out_w.append(pack_f16x2(t2[0], t2[1]))
        for k in cutlass.range_constexpr(4):
            t2 = fma2(
                mul2((d1[2 * k], d1[2 * k + 1]), rs2),
                (w1[2 * k], w1[2 * k + 1]),
                (b1[2 * k], b1[2 * k + 1]),
            )
            out_w.append(pack_f16x2(t2[0], t2[1]))

        st_v8_u32_stream(
            mOut.iterator.toint()  # pyrefly: ignore[missing-attribute]
            + Int64(out_row) * _F16_ROW_BYTES
            + off_f16,  # pyrefly: ignore[missing-attribute]
            out_w,
        )  # pyrefly: ignore[missing-attribute]

    # =========================================================================
    # 5. Bit-Exact Coalesced 256-bit SMEM Unpatchify (patch_size = 16, FP16)
    # =========================================================================

    @cute.kernel
    def h3_vae_unpatchify_fp16_cute(
        mIn: cute.Tensor,
        mOut: cute.Tensor,
        f_lat: Int32,
        h_lat: Int32,
        w_lat: Int32,
        channels: Int32,
        pt: Int32,
        w_blks: Int32,
    ):
        """Bit-exact 8D permute (0,4,1,5,2,6,3,7) for patch_size=16 via 256-bit v8 + 0-conflict SMEM."""
        tidx, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()

        # 16x17 strips, 12 u32 words (48B) per strip -> gcd(12,32)=4 and (17*12)%32=12 -> 0 bank conflicts.
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Uint32, cute.make_layout((16 * 17 * 12,)), byte_alignment=16)
        smem_base = buf.iterator.toint()

        rem = tile
        w_blk = rem % w_blks
        rem = rem // w_blks
        tp = rem % pt
        rem = rem // pt
        c = rem % channels
        rem = rem // channels
        h = rem % h_lat
        rem = rem // h_lat
        f = rem % f_lat
        b = rem // f_lat

        w0 = w_blk * Int32(16)

        # Read phase: r_yp varies along contiguous warp lanes -> 512B contiguous v8 global loads.
        r_yp = tidx % Int32(16)
        r_wl = tidx // Int32(16)
        w_in = w0 + r_wl
        if w_in < w_lat:
            in_w_stride = channels * pt * Int32(16)
            in_patch0 = (((b * f_lat + f) * h_lat + h) * w_lat + w0) * in_w_stride
            in_strip = in_patch0 + r_wl * in_w_stride + (c * pt + tp) * Int32(16) + r_yp
            v = ld_v8_u32(
                mIn.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(in_strip) * Int64(32),
                _STREAM + ".L2::evict_first",
            )
            s_off = (r_wl * Int32(17) + r_yp) * Int32(48)
            st_shared_v4u(smem_base + s_off, [v[0], v[1], v[2], v[3]])
            st_shared_v4u(smem_base + s_off + Int32(16), [v[4], v[5], v[6], v[7]])

        cute.arch.barrier()

        # Write phase: w_wl varies along contiguous warp lanes -> 512B contiguous v8 global stores.
        w_wl = tidx % Int32(16)
        w_yp = tidx // Int32(16)
        w_out = w0 + w_wl
        if w_out < w_lat:
            s_off = (w_wl * Int32(17) + w_yp) * Int32(48)
            v0 = ld_shared_v4u(smem_base + s_off)
            v1 = ld_shared_v4u(smem_base + s_off + Int32(16))
            out_row0 = (
                ((((b * channels + c) * f_lat + f) * pt + tp) * h_lat + h) * Int32(16)
            ) * w_lat
            out_strip = out_row0 + w_yp * w_lat + w_out
            st_v8_u32_stream(
                mOut.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(out_strip) * Int64(32),
                [v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]],
            )

    # =========================================================================
    # JIT Launch Wrappers & TVM-FFI Compilation Caches
    # =========================================================================

    @cute.jit
    def _launch_scale_resid_rmsnorm_nonpers_t128(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mS: cute.Tensor,
        mW: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        h3_vae_scale_resid_rmsnorm_fp16_cute(mX, mA, mS, mW, mX1, mM, eps).launch(
            grid=[mX.shape[0], 1, 1],
            block=[128, 1, 1],
            min_blocks_per_mp=6,
            preferred_smem_carveout=0,
            stream=stream,
        )

    @cute.jit
    def _launch_scale_resid_rmsnorm_pers_t128(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mS: cute.Tensor,
        mW: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        max_ctas: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        n_ctas = cutlass.min(mX.shape[0], max_ctas)
        h3_vae_scale_resid_rmsnorm_fp16_cute_pers_t128(mX, mA, mS, mW, mX1, mM, eps).launch(
            grid=[n_ctas, 1, 1],
            block=[128, 1, 1],
            min_blocks_per_mp=6,
            preferred_smem_carveout=0,
            stream=stream,
        )

    @cute.jit
    def _launch_scale_resid_rmsnorm_nonpers_t256(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mS: cute.Tensor,
        mW: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        h3_vae_scale_resid_rmsnorm_fp16_cute_nonpers_t256(mX, mA, mS, mW, mX1, mM, eps).launch(
            grid=[mX.shape[0], 1, 1],
            block=[256, 1, 1],
            min_blocks_per_mp=4,
            preferred_smem_carveout=0,
            stream=stream,
        )

    @cute.jit
    def _launch_scale_resid_rmsnorm_pers_t256(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mS: cute.Tensor,
        mW: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        max_ctas: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        n_ctas = cutlass.min(mX.shape[0], max_ctas)
        h3_vae_scale_resid_rmsnorm_fp16_cute_pers_t256(mX, mA, mS, mW, mX1, mM, eps).launch(
            grid=[n_ctas, 1, 1],
            block=[256, 1, 1],
            min_blocks_per_mp=4,
            preferred_smem_carveout=0,
            stream=stream,
        )

    @cute.jit
    def _launch_rmsnorm(
        mX: cute.Tensor,
        mW: cute.Tensor,
        mM: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        h3_vae_rmsnorm_fp16_cute(mX, mW, mM, eps).launch(
            grid=[mX.shape[0], 1, 1],
            block=[128, 1, 1],
            min_blocks_per_mp=6,
            preferred_smem_carveout=0,
            stream=stream,
        )

    @cute.jit
    def _launch_proj_in_pad_rmsnorm(
        mY: cute.Tensor,
        mBias: cute.Tensor,
        mReg: cute.Tensor,
        mW: cute.Tensor,
        mXOut: cute.Tensor,
        mMOut: cute.Tensor,
        num_patches: Int32,
        num_reg: Int32,
        seq_len: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        h3_vae_proj_in_pad_rmsnorm_fp16_cute(
            mY, mBias, mReg, mW, mXOut, mMOut, num_patches, num_reg, seq_len, eps
        ).launch(
            grid=[mXOut.shape[0], 1, 1],
            block=[128, 1, 1],
            min_blocks_per_mp=6,
            preferred_smem_carveout=0,
            stream=stream,
        )

    @cute.jit
    def _launch_scale_resid_layernorm_slice(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mS: cute.Tensor,
        mW: cute.Tensor,
        mB: cute.Tensor,
        mOut: cute.Tensor,
        num_patches: Int32,
        seq_len: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        h3_vae_scale_resid_layernorm_slice_fp16_cute(
            mX, mA, mS, mW, mB, mOut, num_patches, seq_len, eps
        ).launch(
            grid=[mOut.shape[0], 1, 1],
            block=[128, 1, 1],
            min_blocks_per_mp=6,
            preferred_smem_carveout=0,
            stream=stream,
        )

    @cute.jit
    def _launch_unpatchify(
        mIn: cute.Tensor,
        mOut: cute.Tensor,
        batch_size: Int32,
        f_lat: Int32,
        h_lat: Int32,
        w_lat: Int32,
        channels: Int32,
        pt: Int32,
        stream: cuda.CUstream,
    ):
        w_blks = (w_lat + Int32(15)) // Int32(16)
        total_tiles = batch_size * f_lat * h_lat * channels * pt * w_blks
        h3_vae_unpatchify_fp16_cute(mIn, mOut, f_lat, h_lat, w_lat, channels, pt, w_blks).launch(
            grid=[total_tiles, 1, 1],
            block=[256, 1, 1],
            min_blocks_per_mp=4,
            stream=stream,
        )

    _compiled_scale_resid: dict[tuple[int, str], object] = {}
    _compiled_rmsnorm: dict[int, object] = {}
    _compiled_proj_in_pad: dict[int, object] = {}
    _compiled_layernorm_slice: dict[int, object] = {}
    _compiled_unpatchify: dict[int, object] = {}
    _sm_count_cache: dict[int, int] = {}

    def _get_sm_count(device_idx: int) -> int:
        count = _sm_count_cache.get(device_idx)
        if count is None:
            count = int(torch.cuda.get_device_properties(device_idx).multi_processor_count)
            _sm_count_cache[device_idx] = count
        return count

    def _get_compiled_scale_resid(device_idx: int, variant: str):
        key = (device_idx, variant)
        fn = _compiled_scale_resid.get(key)
        if fn is None:
            s = cute.sym_int()
            f32 = cutlass.Float32
            f16 = cutlass.Float16
            fx = make_fake_tensor(f32, (s, _D), stride=(_D, 1), assumed_align=32)
            fa = make_fake_tensor(f16, (s, _D), stride=(_D, 1), assumed_align=32)
            fs = make_fake_tensor(f32, (_D,), stride=(1,), assumed_align=32)
            fw = make_fake_tensor(f32, (_D,), stride=(1,), assumed_align=32)
            fx1 = make_fake_tensor(f32, (s, _D), stride=(_D, 1), assumed_align=32)
            fm = make_fake_tensor(f16, (s, _D), stride=(_D, 1), assumed_align=32)
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            if variant == "pers_t128":
                fn = cute.compile(
                    _launch_scale_resid_rmsnorm_pers_t128,
                    fx,
                    fa,
                    fs,
                    fw,
                    fx1,
                    fm,
                    Int32(888),
                    Float32(1e-6),
                    stream,
                    options="--enable-tvm-ffi",
                )
            elif variant == "nonpers_t256":
                fn = cute.compile(
                    _launch_scale_resid_rmsnorm_nonpers_t256,
                    fx,
                    fa,
                    fs,
                    fw,
                    fx1,
                    fm,
                    Float32(1e-6),
                    stream,
                    options="--enable-tvm-ffi",
                )
            elif variant == "pers_t256":
                fn = cute.compile(
                    _launch_scale_resid_rmsnorm_pers_t256,
                    fx,
                    fa,
                    fs,
                    fw,
                    fx1,
                    fm,
                    Int32(592),
                    Float32(1e-6),
                    stream,
                    options="--enable-tvm-ffi",
                )
            else:
                fn = cute.compile(
                    _launch_scale_resid_rmsnorm_nonpers_t128,
                    fx,
                    fa,
                    fs,
                    fw,
                    fx1,
                    fm,
                    Float32(1e-6),
                    stream,
                    options="--enable-tvm-ffi",
                )
            _compiled_scale_resid[key] = fn
        return fn

    def _get_compiled_rmsnorm(device_idx: int):
        fn = _compiled_rmsnorm.get(device_idx)
        if fn is None:
            s = cute.sym_int()
            f32 = cutlass.Float32
            f16 = cutlass.Float16
            fx = make_fake_tensor(f32, (s, _D), stride=(_D, 1), assumed_align=32)
            fw = make_fake_tensor(f32, (_D,), stride=(1,), assumed_align=32)
            fm = make_fake_tensor(f16, (s, _D), stride=(_D, 1), assumed_align=32)
            fn = cute.compile(
                _launch_rmsnorm,
                fx,
                fw,
                fm,
                Float32(1e-6),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_rmsnorm[device_idx] = fn
        return fn

    def _get_compiled_proj_in_pad(device_idx: int):
        fn = _compiled_proj_in_pad.get(device_idx)
        if fn is None:
            s_in = cute.sym_int()
            s_reg = cute.sym_int()
            s_out = cute.sym_int()
            f32 = cutlass.Float32
            f16 = cutlass.Float16
            fy = make_fake_tensor(f16, (s_in, _D), stride=(_D, 1), assumed_align=32)
            fb = make_fake_tensor(f16, (_D,), stride=(1,), assumed_align=32)
            freg = make_fake_tensor(f32, (s_reg, _D), stride=(_D, 1), assumed_align=32)
            fw = make_fake_tensor(f32, (_D,), stride=(1,), assumed_align=32)
            fx_out = make_fake_tensor(f32, (s_out, _D), stride=(_D, 1), assumed_align=32)
            fm_out = make_fake_tensor(f16, (s_out, _D), stride=(_D, 1), assumed_align=32)
            fn = cute.compile(
                _launch_proj_in_pad_rmsnorm,
                fy,
                fb,
                freg,
                fw,
                fx_out,
                fm_out,
                Int32(1792),
                Int32(4),
                Int32(1797),
                Float32(1e-6),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_proj_in_pad[device_idx] = fn
        return fn

    def _get_compiled_layernorm_slice(device_idx: int):
        fn = _compiled_layernorm_slice.get(device_idx)
        if fn is None:
            s_in = cute.sym_int()
            s_out = cute.sym_int()
            f32 = cutlass.Float32
            f16 = cutlass.Float16
            fx = make_fake_tensor(f32, (s_in, _D), stride=(_D, 1), assumed_align=32)
            fa = make_fake_tensor(f16, (s_in, _D), stride=(_D, 1), assumed_align=32)
            fs = make_fake_tensor(f32, (_D,), stride=(1,), assumed_align=32)
            fw = make_fake_tensor(f32, (_D,), stride=(1,), assumed_align=32)
            fb = make_fake_tensor(f32, (_D,), stride=(1,), assumed_align=32)
            fout = make_fake_tensor(f16, (s_out, _D), stride=(_D, 1), assumed_align=32)
            fn = cute.compile(
                _launch_scale_resid_layernorm_slice,
                fx,
                fa,
                fs,
                fw,
                fb,
                fout,
                Int32(1792),
                Int32(1797),
                Float32(1e-6),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_layernorm_slice[device_idx] = fn
        return fn

    def _get_compiled_unpatchify(device_idx: int):
        fn = _compiled_unpatchify.get(device_idx)
        if fn is None:
            n_strips = cute.sym_int()
            f16 = cutlass.Float16
            fin = make_fake_tensor(f16, (n_strips, 16), stride=(16, 1), assumed_align=32)
            fout = make_fake_tensor(f16, (n_strips, 16), stride=(16, 1), assumed_align=32)
            fn = cute.compile(
                _launch_unpatchify,
                fin,
                fout,
                Int32(1),
                Int32(7),
                Int32(16),
                Int32(16),
                Int32(3),
                Int32(4),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_unpatchify[device_idx] = fn
        return fn


# =============================================================================
# Public Eligibility Helpers & Launchers
# =============================================================================


def vae_scale_resid_rmsnorm_cute_can_use(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    """Return True when ``(x, a, scale, weight)`` match the SM100 CuTe-DSL FP32/FP16 D=2048 path."""
    return (
        x.is_cuda
        and vae_rmsnorm_cute_available(x.device)
        and x.dtype == torch.float32
        and a.dtype == torch.float16
        and scale.dtype == torch.float32
        and weight.dtype == torch.float32
        and x.shape[-1] == _D
        and a.shape == x.shape
        and scale.ndim == 1
        and scale.shape[0] == _D
        and weight.ndim == 1
        and weight.shape[0] == _D
        and a.device == x.device
        and scale.device == x.device
        and weight.device == x.device
    )


def vae_rmsnorm_cute_can_use(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Return True when ``(x, weight)`` match the SM100 CuTe-DSL FP32 -> FP16 D=2048 RMSNorm."""
    return (
        x.is_cuda
        and vae_rmsnorm_cute_available(x.device)
        and x.dtype == torch.float32
        and weight.dtype == torch.float32
        and x.shape[-1] == _D
        and weight.ndim == 1
        and weight.shape[0] == _D
        and weight.device == x.device
    )


def launch_vae_scale_resid_rmsnorm_fp16_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    x1_out: torch.Tensor,
    m_out: torch.Tensor,
    eps: float,
    *,
    variant: Optional[str] = None,
) -> None:
    """Launch SM100 CuTe-DSL ``x1 = x + fp32(a) * scale`` + ``m = fp16(rmsnorm(x1, w, eps))``."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    x2 = _ensure_aligned_32(x.reshape(-1, _D))
    rows = x2.shape[0]
    if rows == 0:
        return
    a2 = _ensure_aligned_32(a.reshape(-1, _D))
    s1 = _ensure_aligned_32(scale)
    w1 = _ensure_aligned_32(weight)
    x1_2 = x1_out.reshape(-1, _D)
    m_2 = m_out.reshape(-1, _D)
    if not x1_2.is_contiguous() or x1_2.data_ptr() % 32 != 0:
        raise ValueError("x1_out must be contiguous and 32-byte aligned")
    if not m_2.is_contiguous() or m_2.data_ptr() % 32 != 0:
        raise ValueError("m_out must be contiguous and 32-byte aligned")

    sel = variant if variant in _VALID_VARIANTS else vae_rmsnorm_cute_variant()
    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        fn = _get_compiled_scale_resid(device_idx, sel)
        if sel == "pers_t128":
            max_ctas = _get_sm_count(device_idx) * 6
            fn(x2, a2, s1, w1, x1_2, m_2, int(max_ctas), float(eps))
        elif sel == "pers_t256":
            max_ctas = _get_sm_count(device_idx) * 4
            fn(x2, a2, s1, w1, x1_2, m_2, int(max_ctas), float(eps))
        else:
            fn(x2, a2, s1, w1, x1_2, m_2, float(eps))


def launch_vae_rmsnorm_fp16_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    m_out: torch.Tensor,
    eps: float,
) -> None:
    """Launch SM100 CuTe-DSL FP32 -> FP16 RMSNorm (``D = 2048``)."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    x2 = _ensure_aligned_32(x.reshape(-1, _D))
    rows = x2.shape[0]
    if rows == 0:
        return
    w1 = _ensure_aligned_32(weight)
    m_2 = m_out.reshape(-1, _D)
    if not m_2.is_contiguous() or m_2.data_ptr() % 32 != 0:
        raise ValueError("m_out must be contiguous and 32-byte aligned")
    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_rmsnorm(device_idx)(x2, w1, m_2, float(eps))


# =============================================================================
# Custom Ops (torch.compile fullgraph + CUDA-graph safe)
# =============================================================================


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_resid_rmsnorm_fp16_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_scale_resid_rmsnorm_fp16_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if x.dtype != torch.float32 or a.dtype != torch.float16 or x.shape[-1] != _D:
        raise ValueError(
            f"Expected FP32 x [..., {_D}] and FP16 a matching x, "
            f"got x={tuple(x.shape)} {x.dtype}, a={tuple(a.shape)} {a.dtype}"
        )
    if a.shape != x.shape or a.device != x.device:
        raise ValueError("a must match x.shape and x.device")
    x1 = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    m = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    launch_vae_scale_resid_rmsnorm_fp16_cute(x, a, scale, weight, x1, m, eps)
    return x1, m


@_vae_scale_resid_rmsnorm_fp16_cute_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del a, scale, weight, eps
    return x.new_empty(x.shape, dtype=torch.float32), x.new_empty(x.shape, dtype=torch.float16)


def apply_vae_scale_resid_rmsnorm_fp16_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL ``x1 = x + fp32(a) * scale`` + FP16 ``rmsnorm(x1, w, eps)``."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, scale, weight)):
        raise ValueError(
            "MiniMax-H3 CuTe-DSL Video VAE scaled-residual RMSNorm does not support autograd"
        )
    return torch.ops.trtllm.minimax_h3_v2_vae_scale_resid_rmsnorm_fp16_cute_u8(
        x, a, scale, weight, float(eps)
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_rmsnorm_fp16_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_rmsnorm_fp16_cute_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if x.dtype != torch.float32 or x.shape[-1] != _D:
        raise ValueError(f"Expected FP32 x [..., {_D}], got {tuple(x.shape)} {x.dtype}")
    m = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    launch_vae_rmsnorm_fp16_cute(x, weight, m, eps)
    return m


@_vae_rmsnorm_fp16_cute_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    del weight, eps
    return x.new_empty(x.shape, dtype=torch.float16)


def apply_vae_rmsnorm_fp16_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Blackwell SM100+ CuTe-DSL FP32 -> FP16 RMSNorm (``D = 2048``)."""
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise ValueError("MiniMax-H3 CuTe-DSL Video VAE RMSNorm does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_rmsnorm_fp16_cute_u8(x, weight, float(eps))


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_proj_in_pad_rmsnorm_fp16_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_proj_in_pad_rmsnorm_fp16_cute_op(
    y_raw: torch.Tensor,
    bias: torch.Tensor,
    reg_tokens: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if y_raw.ndim != 3 or y_raw.shape[2] != _D or y_raw.dtype != torch.float16:
        raise ValueError(
            f"Expected FP16 y_raw [B, P, {_D}], got {tuple(y_raw.shape)} {y_raw.dtype}"
        )
    batch, num_patches, _ = y_raw.shape
    if reg_tokens.ndim == 3:
        if reg_tokens.shape[0] != 1:
            raise ValueError(f"Expected reg_tokens [1, R, {_D}], got {tuple(reg_tokens.shape)}")
        reg_2d = reg_tokens.squeeze(0)
    else:
        reg_2d = reg_tokens
    if reg_2d.ndim != 2 or reg_2d.shape[1] != _D or reg_2d.dtype != torch.float32:
        raise ValueError(f"Expected FP32 reg_tokens [R, {_D}], got {tuple(reg_tokens.shape)}")
    num_reg = reg_2d.shape[0]
    seq_len = num_patches + num_reg + 1

    x_out = torch.empty((batch, seq_len, _D), dtype=torch.float32, device=y_raw.device)
    m_out = torch.empty((batch, seq_len, _D), dtype=torch.float16, device=y_raw.device)
    if batch == 0 or seq_len == 0:
        return x_out, m_out

    y2 = _ensure_aligned_32(y_raw.reshape(-1, _D))
    b1 = _ensure_aligned_32(bias)
    r2 = _ensure_aligned_32(reg_2d)
    w1 = _ensure_aligned_32(weight)
    device_idx = y2.device.index if y2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(y2.device):
        _get_compiled_proj_in_pad(device_idx)(
            y2,
            b1,
            r2,
            w1,
            x_out.reshape(-1, _D),
            m_out.reshape(-1, _D),
            int(num_patches),
            int(num_reg),
            int(seq_len),
            float(eps),
        )
    return x_out, m_out


@_vae_proj_in_pad_rmsnorm_fp16_cute_op.register_fake
def _(
    y_raw: torch.Tensor,
    bias: torch.Tensor,
    reg_tokens: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del bias, weight, eps
    batch, num_patches, dim = y_raw.shape
    num_reg = reg_tokens.shape[1] if reg_tokens.ndim == 3 else reg_tokens.shape[0]
    seq_len = num_patches + num_reg + 1
    return (
        y_raw.new_empty((batch, seq_len, dim), dtype=torch.float32),
        y_raw.new_empty((batch, seq_len, dim), dtype=torch.float16),
    )


def apply_vae_proj_in_pad_rmsnorm_fp16_cute(
    y_raw: torch.Tensor,
    bias: torch.Tensor,
    reg_tokens: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``proj_in.bias`` + ``cat([h, reg, cls])`` + Block-0 RMSNorm -> ``(x_fp32, m_fp16)``."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (y_raw, bias, reg_tokens, weight)):
        raise ValueError("MiniMax-H3 CuTe-DSL proj_in+pad+RMSNorm does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_proj_in_pad_rmsnorm_fp16_cute_u8(
        y_raw, bias, reg_tokens, weight, float(eps)
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_scale_resid_layernorm_slice_fp16_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_scale_resid_layernorm_slice_fp16_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    num_patches: int,
) -> torch.Tensor:
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if x.ndim != 3 or x.shape[2] != _D or x.dtype != torch.float32:
        raise ValueError(f"Expected FP32 x [B, T, {_D}], got {tuple(x.shape)} {x.dtype}")
    if a.shape != x.shape or a.dtype != torch.float16 or a.device != x.device:
        raise ValueError(
            f"Expected FP16 a matching x {tuple(x.shape)}, got {tuple(a.shape)} {a.dtype}"
        )
    batch, seq_len, _ = x.shape
    if num_patches < 0 or num_patches > seq_len:
        raise ValueError(f"num_patches={num_patches} out of range [0, {seq_len}]")

    out = torch.empty((batch, num_patches, _D), dtype=torch.float16, device=x.device)
    if batch == 0 or num_patches == 0:
        return out

    x2 = _ensure_aligned_32(x.reshape(-1, _D))
    a2 = _ensure_aligned_32(a.reshape(-1, _D))
    s1 = _ensure_aligned_32(scale)
    w1 = _ensure_aligned_32(weight)
    b1 = _ensure_aligned_32(bias)
    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_layernorm_slice(device_idx)(
            x2,
            a2,
            s1,
            w1,
            b1,
            out.reshape(-1, _D),
            int(num_patches),
            int(seq_len),
            float(eps),
        )
    return out


@_vae_scale_resid_layernorm_slice_fp16_cute_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    num_patches: int,
) -> torch.Tensor:
    del a, scale, weight, bias, eps
    return x.new_empty((x.shape[0], num_patches, x.shape[2]), dtype=torch.float16)


def apply_vae_scale_resid_layernorm_slice_fp16_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    num_patches: int,
) -> torch.Tensor:
    """Fused Block-35 ``x + a*scale`` + LayerNorm + FP16 cast + ``[:, :num_patches, :]`` slice."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, scale, weight, bias)):
        raise ValueError(
            "MiniMax-H3 CuTe-DSL scale_resid+LayerNorm+slice does not support autograd"
        )
    return torch.ops.trtllm.minimax_h3_v2_vae_scale_resid_layernorm_slice_fp16_cute_u8(
        x, a, scale, weight, bias, float(eps), int(num_patches)
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_unpatchify_fp16_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_unpatchify_fp16_cute_op(
    hidden_states: torch.Tensor,
    batch_size: int,
    num_frames: int,
    height: int,
    width: int,
    out_channels: int,
    patch_size_t: int,
    patch_size: int,
) -> torch.Tensor:
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if not hidden_states.is_cuda or hidden_states.dtype != torch.float16:
        raise ValueError(f"Expected CUDA FP16 hidden_states, got {hidden_states.dtype}")
    if patch_size != VAE_UNPATCHIFY_PATCH_SIZE:
        raise ValueError(f"Expected patch_size={VAE_UNPATCHIFY_PATCH_SIZE}, got {patch_size}")
    expected_numel = (
        batch_size
        * num_frames
        * height
        * width
        * out_channels
        * patch_size_t
        * patch_size
        * patch_size
    )
    if hidden_states.numel() != expected_numel:
        raise ValueError(
            f"hidden_states numel {hidden_states.numel()} != expected {expected_numel}"
        )

    out = torch.empty(
        (
            batch_size,
            out_channels,
            num_frames * patch_size_t,
            height * patch_size,
            width * patch_size,
        ),
        dtype=torch.float16,
        device=hidden_states.device,
    )
    if expected_numel == 0:
        return out

    inp = _ensure_aligned_32(hidden_states).reshape(-1, VAE_UNPATCHIFY_PATCH_SIZE)
    out_2d = out.reshape(-1, VAE_UNPATCHIFY_PATCH_SIZE)
    device_idx = inp.device.index if inp.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(inp.device):
        _get_compiled_unpatchify(device_idx)(
            inp,
            out_2d,
            int(batch_size),
            int(num_frames),
            int(height),
            int(width),
            int(out_channels),
            int(patch_size_t),
        )
    return out


@_vae_unpatchify_fp16_cute_op.register_fake
def _(
    hidden_states: torch.Tensor,
    batch_size: int,
    num_frames: int,
    height: int,
    width: int,
    out_channels: int,
    patch_size_t: int,
    patch_size: int,
) -> torch.Tensor:
    return hidden_states.new_empty(
        (
            batch_size,
            out_channels,
            num_frames * patch_size_t,
            height * patch_size,
            width * patch_size,
        ),
        dtype=torch.float16,
    )


def apply_vae_unpatchify_fp16_cute(
    hidden_states: torch.Tensor,
    batch_size: int,
    num_frames: int,
    height: int,
    width: int,
    out_channels: int,
    patch_size_t: int,
    patch_size: int,
) -> torch.Tensor:
    """Bit-exact SM100 CuTe-DSL 8D unpatchify ``(0,4,1,5,2,6,3,7)`` for FP16 ``patch_size=16``."""
    if torch.is_grad_enabled() and hidden_states.requires_grad:
        raise ValueError("MiniMax-H3 CuTe-DSL unpatchify does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_vae_unpatchify_fp16_cute_u8(
        hidden_states,
        int(batch_size),
        int(num_frames),
        int(height),
        int(width),
        int(out_channels),
        int(patch_size_t),
        int(patch_size),
    )


__all__ = [
    "VAE_RMSNORM_HIDDEN_DIM",
    "VAE_UNPATCHIFY_PATCH_SIZE",
    "apply_vae_proj_in_pad_rmsnorm_fp16_cute",
    "apply_vae_rmsnorm_fp16_cute",
    "apply_vae_scale_resid_layernorm_slice_fp16_cute",
    "apply_vae_scale_resid_rmsnorm_fp16_cute",
    "apply_vae_unpatchify_fp16_cute",
    "launch_vae_rmsnorm_fp16_cute",
    "launch_vae_scale_resid_rmsnorm_fp16_cute",
    "vae_extra_fusions_enabled",
    "vae_rmsnorm_cute_available",
    "vae_rmsnorm_cute_can_use",
    "vae_rmsnorm_cute_variant",
    "vae_scale_resid_rmsnorm_cute_can_use",
]
