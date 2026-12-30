# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 (GB300) Hardware NVLS Multimem Prefill Collectives in CuTe DSL (TVM-FFI).

Provides drop-in NVSwitch-5 / NVLS replacements for Step-5 prefill Lamport IPC collectives:
  1. ``Step5NvlsPrefillArRmsNormCute``:
       2-stage hardware NVLS Reduce-Scatter (``multimem.ld_reduce.add.acc::f32.v4.bf16x2``)
       + Multicast AllGather (``multimem.st.weak.global.v4.f32``)
       + optional Shared-Expert (pre-AR partial or post-AR replicated)
       + Residual Add (FP32 or BF16)
       + Zero-Centered RMSNorm (``(1 + w) * h * rsqrt(mean(h^2) + eps)``)
       + optional inline NVFP4 Quantize (linear or 128x4 swizzled E4M3FN scales).
  2. ``Step5NvlsPrefillRsRmsNormCute``:
       1-stage hardware NVLS Reduce-Scatter (``multimem.ld_reduce.add.acc::f32.v4.bf16x2``)
       + optional rank-local Shared-Expert
       + Residual Add (FP32 or BF16)
       + Zero-Centered RMSNorm
       + optional inline NVFP4 Quantize.
  3. ``Step5NvlsPrefillRuntime``:
       Workspace & compiled-kernel manager supporting both PyTorch ``_symmetric_memory``
       (standalone multi-GPU) and TRT-LLM ``McastGPUBuffer`` (``MnnvlMemory`` / ``Mapping``).

Architecture (Asymmetric SM-Specialized Load-Balanced L2-Hot Engine):
  - On GB300 (152 SMs, NVLink-5 900 GB/s/dir, ~715 GB/s sustained NVSwitch-5 SOL), only
    P=32 dedicated CTAs (21% of SMs) fully saturate NVSwitch-5 multimem bandwidth.
  - Remaining 120 SMs host RW*P Memory-Worker CTAs (2 CTAs/SM, 512 threads/CTA) that
    software-pipeline Stage(chunk c+1) and 1-sync double-buffered Epilogue(chunk c)
    completely underneath NVLink-5, using streaming ``.cs`` cache hints on HBM tensors
    so the S=2 symmetric ring buffers stay pinned in L2 cache.
  - Zero global grid barriers (independent per-producer flags), zero Lamport sentinels,
    arbitrary ``rows >= 1`` (no ``rows % world == 0`` restriction or tensor padding),
    parameterized over ``world in (4, 8, 16)``, and 100% CUDA Graph capture/replay safe
    via device-side monotonic epoch counters.
"""

from __future__ import annotations

from typing import Any, Optional

import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.memory import SmemAllocator

HIDDEN = 4096
ROW_BYTES_BF16 = HIDDEN * 2
ROW_BYTES_FP32 = HIDDEN * 4
ROW_BYTES_FP4 = HIDDEN // 2
SF_BLOCKS_PER_ROW = HIDDEN // 16  # 256
SUPPORTED_WORLDS = (4, 8, 16)

THREADS = 512
WARPS = THREADS // 32  # 16
NUM_SLOTS = 2
FLAG_SLOT_STRIDE = 128  # 1 cache line per slot to avoid false sharing
# Dedicated per-producer flag slots: 0..NUM_SLOTS-1 = ring slots, NUM_SLOTS = ZC entry/exit
FLAG_SLOTS_PER_PROD = NUM_SLOTS + 1
_SPIN_LIMIT = 2_000_000_000

# Default SM-specialized geometry: 24 * (1 + 5) = 144 CTAs <= 148 SMs (1 CTA/SM -> 100% deadlock-free
# even under CUPTI/Kineto, concurrent side-stream kernels, or high register pressure; beats 32x4 by 40 us)
DEFAULT_AR_PRODS = 24
DEFAULT_AR_RW = 5  # 24 NVLS + 120 Workers = 144 CTAs
DEFAULT_RS_PRODS = 24
DEFAULT_RS_RW = 5  # 24 NVLS + 120 Workers = 144 CTAs

# Constant group rows across world in (4, 8, 16) so workspace stays L2-friendly & invariant
AR_STAGED_MAX_GROUP_ROWS = 128  # 32 * 2 * 128 * 8KB = 67.1 MB per half (134.2 MB total)
AR_ZC_MAX_GROUP_ROWS = 64  # 32 * 2 * 64 * 8KB = 33.6 MB uc_out
RS_STAGED_MAX_GROUP_ROWS = 128  # 32 * 2 * 128 * 8KB = 67.1 MB uc_in

_DEV_ANCHORS: dict[int, torch.Tensor] = {}


def _dev_anchor(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _DEV_ANCHORS.get(idx)
    if t is None:
        t = torch.empty((1,), dtype=torch.int32, device=device)
        _DEV_ANCHORS[idx] = t
    return t


# ---------------------------------------------------------------------------
# PTX Inline-Assembly Primitives (SM103 NVLS Multimem + Streaming HBM + FP4)
# ---------------------------------------------------------------------------


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _asm(ret_ty, args, ptx, constraints, loc, ip, side_effects: bool = True):
    return _llvm.inline_asm(
        ret_ty,
        args,
        ptx,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _struct(n: int, elem_ty):
    return _llvm.StructType.get_literal([elem_ty] * n)


def _unpack(res, n: int, wrap_cls, elem_ty, loc, ip):
    return tuple(wrap_cls(_llvm.extractvalue(elem_ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ld_cs_v4_u32(addr: Int64, *, loc=None, ip=None):
    i32 = T.i32()
    res = _asm(
        _struct(4, i32),
        [_v(addr, loc, ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side_effects=False,
    )
    return _unpack(res, 4, Int32, i32, loc, ip)


@dsl_user_op
def _ld_cg_v4_u32(addr: Int64, *, loc=None, ip=None):
    i32 = T.i32()
    res = _asm(
        _struct(4, i32),
        [_v(addr, loc, ip)],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, i32, loc, ip)


@dsl_user_op
def _ld_cs_v4_f32(addr: Int64, *, loc=None, ip=None):
    f32 = T.f32()
    res = _asm(
        _struct(4, f32),
        [_v(addr, loc, ip)],
        "ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l,~{memory}",
        loc,
        ip,
    )
    return _unpack(res, 4, Float32, f32, loc, ip)


@dsl_user_op
def _ldg_v4_f32(addr: Int64, *, loc=None, ip=None):
    f32 = T.f32()
    res = _asm(
        _struct(4, f32),
        [_v(addr, loc, ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
        side_effects=False,
    )
    return _unpack(res, 4, Float32, f32, loc, ip)


@dsl_user_op
def _ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(addr, loc, ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _st_v4_u32(
    addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(w0, loc, ip), _v(w1, loc, ip), _v(w2, loc, ip), _v(w3, loc, ip)],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _st_cs_v4_u32(
    addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(w0, loc, ip), _v(w1, loc, ip), _v(w2, loc, ip), _v(w3, loc, ip)],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _st_cs_v4_f32(
    addr: Int64, f0: Float32, f1: Float32, f2: Float32, f3: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(f0, loc, ip), _v(f1, loc, ip), _v(f2, loc, ip), _v(f3, loc, ip)],
        "st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _st_cs_u32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.global.cs.u32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _mld_reduce_bf16_f32acc(addr: Int64, *, loc=None, ip=None):
    """SM103 NVSwitch-5 in-switch FP32-accumulated BF16x8 reduction load."""
    i32 = T.i32()
    res = _asm(
        _struct(4, i32),
        [_v(addr, loc, ip)],
        "multimem.ld_reduce.weak.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, i32, loc, ip)


@dsl_user_op
def _mst_v4(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None) -> None:
    """SM103 NVSwitch-5 16-byte multicast broadcast store."""
    _asm(
        None,
        [_v(addr, loc, ip), _v(w0, loc, ip), _v(w1, loc, ip), _v(w2, loc, ip), _v(w3, loc, ip)],
        "multimem.st.weak.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _mred_add_rel_sys(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "multimem.red.release.sys.global.add.u32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _atom_add_rel_gpu(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(addr, loc, ip), _v(val, loc, ip)],
            "atom.release.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_rel_gpu_u32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _fence_acq_gpu(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acquire.gpu;", "~{memory}", loc, ip)


@dsl_user_op
def _wait_ge_acq_sys(
    addr: Int64, target: Int32, tag: cutlass.Constexpr[str] = "WS", *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(target, loc, ip)],
        "{\n"
        ".reg .u32 v, sp;\n"
        ".reg .pred p, pt;\n"
        "mov.u32 sp, 0;\n"
        f"S5_NVLS_{tag}:\n"
        "ld.acquire.sys.global.u32 v, [$0];\n"
        "setp.lt.u32 p, v, $1;\n"
        f"@!p bra S5_NVLS_{tag}_D;\n"
        f"add.u32 sp, sp, 1; setp.gt.u32 pt, sp, {_SPIN_LIMIT}; @pt trap;\n"
        f"bra S5_NVLS_{tag};\n"
        f"S5_NVLS_{tag}_D:\n"
        "}\n",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _wait_ge_acq_gpu(
    addr: Int64, target: Int32, tag: cutlass.Constexpr[str] = "WG", *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(target, loc, ip)],
        "{\n"
        ".reg .u32 v, sp;\n"
        ".reg .pred p, pt;\n"
        "mov.u32 sp, 0;\n"
        f"S5_NVLS_{tag}:\n"
        "ld.acquire.gpu.global.u32 v, [$0];\n"
        "setp.lt.u32 p, v, $1;\n"
        f"@!p bra S5_NVLS_{tag}_D;\n"
        f"add.u32 sp, sp, 1; setp.gt.u32 pt, sp, {_SPIN_LIMIT}; @pt trap;\n"
        f"bra S5_NVLS_{tag};\n"
        f"S5_NVLS_{tag}_D:\n"
        "}\n",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ld_u32_vol(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(addr, loc, ip)],
            "ld.volatile.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_u32_vol(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.volatile.global.u32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _bf16x2_to_f32x2(packed: Int32, *, loc=None, ip=None):
    f32 = T.f32()
    res = _asm(
        _struct(2, f32),
        [_v(packed, loc, ip)],
        "{\n"
        ".reg .b32 lo, hi;\n"
        "shl.b32 lo, $2, 16;\n"
        "and.b32 hi, $2, 0xFFFF0000;\n"
        "mov.b32 $0, lo;\n"
        "mov.b32 $1, hi;\n"
        "}\n",
        "=f,=f,r",
        loc,
        ip,
        side_effects=False,
    )
    return _unpack(res, 2, Float32, f32, loc, ip)


@dsl_user_op
def _f32x2_to_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(a, loc, ip), _v(b, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _add_bf16x2_f32acc(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    """Exact FP32-accumulated BF16x2 addition for pre-AR shared-expert partial fusion."""
    return Int32(
        _asm(
            T.i32(),
            [_v(a, loc, ip), _v(b, loc, ip)],
            "{\n"
            ".reg .b32 al, ah, bl, bh;\n"
            ".reg .f32 fal, fah, fbl, fbh, sl, sh;\n"
            "shl.b32 al, $1, 16; and.b32 ah, $1, 0xFFFF0000;\n"
            "shl.b32 bl, $2, 16; and.b32 bh, $2, 0xFFFF0000;\n"
            "mov.b32 fal, al; mov.b32 fah, ah;\n"
            "mov.b32 fbl, bl; mov.b32 fbh, bh;\n"
            "add.rn.f32 sl, fal, fbl; add.rn.f32 sh, fah, fbh;\n"
            "cvt.rn.bf16x2.f32 $0, sh, sl;\n"
            "}\n",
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
            [_v(val, loc, ip), _v(mask, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _shfl_xor_i32(val: Int32, mask: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(val, loc, ip), _v(mask, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _rsqrt_exact_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(x, loc, ip)],
            "{ .reg .f32 s; sqrt.rn.f32 s, $1; div.rn.f32 $0, 0f3f800000, s; }",
            "=f,f",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _rcp_approx_ftz(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(x, loc, ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _abs_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_v(x, loc, ip)], "abs.f32 $0, $1;", "=f,f", loc, ip, side_effects=False)
    )


@dsl_user_op
def _max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(a, loc, ip), _v(b, loc, ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _f32_to_e4m3_byte_and_f32(val: Float32, *, loc=None, ip=None):
    """Non-negative FP32 -> (saturating E4M3FN byte in u32, exact FP32 value)."""
    res = _asm(
        _llvm.StructType.get_literal([T.i32(), T.f32()]),
        [_v(val, loc, ip)],
        "{ .reg .b16 e2; .reg .b32 h2; .reg .b16 h0, h1; "
        "cvt.rn.satfinite.e4m3x2.f32 e2, $2, $2; "
        "cvt.u32.u16 $0, e2; "
        "and.b32 $0, $0, 0xFF; "
        "cvt.rn.f16x2.e4m3x2 h2, e2; "
        "mov.b32 {h0, h1}, h2; "
        "cvt.f32.f16 $1, h0; }",
        "=r,=f,f",
        loc,
        ip,
        side_effects=False,
    )
    return (
        Int32(_llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(_llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f32x8_to_e2m1x8_u32(
    f0: Float32,
    f1: Float32,
    f2: Float32,
    f3: Float32,
    f4: Float32,
    f5: Float32,
    f6: Float32,
    f7: Float32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """SM103 hardware FP4 quantization: 8 FP32 -> 8 packed E2M1 nibbles in 1 u32."""
    return Int32(
        _asm(
            T.i32(),
            [_v(x, loc, ip) for x in (f0, f1, f2, f3, f4, f5, f6, f7)],
            "{ .reg .b8 b0, b1, b2, b3; "
            "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; "
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; "
            "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5; "
            "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7; "
            "mov.b32 $0, {b0, b1, b2, b3}; }",
            "=r,f,f,f,f,f,f,f,f",
            loc,
            ip,
            side_effects=False,
        )
    )


# ---------------------------------------------------------------------------
# Shared Modular Helpers (Stage Row & 1-Sync 512-Thread Epilogue + NVFP4)
# ---------------------------------------------------------------------------


@cute.jit
def _load_stage_bf16x8(
    row: Int32,
    b_off: Int64,
    inp_base: Int64,
    shared_base: Int64,
    add_shared_pre: cutlass.Constexpr[bool],
):
    off = Int64(row) * Int64(ROW_BYTES_BF16) + b_off
    a0, a1, a2, a3 = _ld_cs_v4_u32(inp_base + off)
    if const_expr(add_shared_pre):
        s0, s1, s2, s3 = _ld_cs_v4_u32(shared_base + off)
        a0 = _add_bf16x2_f32acc(a0, s0)
        a1 = _add_bf16x2_f32acc(a1, s1)
        a2 = _add_bf16x2_f32acc(a2, s2)
        a3 = _add_bf16x2_f32acc(a3, s3)
    return a0, a1, a2, a3


@cute.jit
def _epilogue_row_512t(
    row: Int32,
    sb_idx: Int32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    b_off: Int64,
    w_off: Int64,
    s_sums,
    m0: Int32,
    m1: Int32,
    m2: Int32,
    m3: Int32,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
    w4: Float32,
    w5: Float32,
    w6: Float32,
    w7: Float32,
    gs_val: Float32,
    shared_base: Int64,
    res_in_base: Int64,
    res_out_base: Int64,
    norm_out_base: Int64,
    out_fp4_base: Int64,
    out_sf_base: Int64,
    eps: Float32,
    add_shared_after: cutlass.Constexpr[bool],
    res_fp32: cutlass.Constexpr[bool],
    write_bf16: cutlass.Constexpr[bool],
    write_fp4: cutlass.Constexpr[bool],
    is_swizzled: cutlass.Constexpr[bool],
) -> None:
    """1-sync double-buffered 512-thread Residual + Zero-Centered RMSNorm (+ optional NVFP4)."""
    s0, s1 = _bf16x2_to_f32x2(m0)
    s2, s3 = _bf16x2_to_f32x2(m1)
    s4, s5 = _bf16x2_to_f32x2(m2)
    s6, s7 = _bf16x2_to_f32x2(m3)

    row_bf16_off = Int64(row) * Int64(ROW_BYTES_BF16) + b_off

    if const_expr(add_shared_after):
        sh0, sh1, sh2, sh3 = _ld_cs_v4_u32(shared_base + row_bf16_off)
        a0, a1 = _bf16x2_to_f32x2(sh0)
        a2, a3 = _bf16x2_to_f32x2(sh1)
        a4, a5 = _bf16x2_to_f32x2(sh2)
        a6, a7 = _bf16x2_to_f32x2(sh3)
        s0, s1, s2, s3 = s0 + a0, s1 + a1, s2 + a2, s3 + a3
        s4, s5, s6, s7 = s4 + a4, s5 + a5, s6 + a6, s7 + a7

    if const_expr(res_fp32):
        r_off = Int64(row) * Int64(ROW_BYTES_FP32) + w_off
        b0, b1, b2, b3 = _ld_cs_v4_f32(res_in_base + r_off)
        b4, b5, b6, b7 = _ld_cs_v4_f32(res_in_base + r_off + Int64(16))
        h0, h1, h2, h3 = s0 + b0, s1 + b1, s2 + b2, s3 + b3
        h4, h5, h6, h7 = s4 + b4, s5 + b5, s6 + b6, s7 + b7
        _st_cs_v4_f32(res_out_base + r_off, h0, h1, h2, h3)
        _st_cs_v4_f32(res_out_base + r_off + Int64(16), h4, h5, h6, h7)
    else:
        rb0, rb1, rb2, rb3 = _ld_cs_v4_u32(res_in_base + row_bf16_off)
        b0, b1 = _bf16x2_to_f32x2(rb0)
        b2, b3 = _bf16x2_to_f32x2(rb1)
        b4, b5 = _bf16x2_to_f32x2(rb2)
        b6, b7 = _bf16x2_to_f32x2(rb3)
        h0, h1, h2, h3 = s0 + b0, s1 + b1, s2 + b2, s3 + b3
        h4, h5, h6, h7 = s4 + b4, s5 + b5, s6 + b6, s7 + b7
        _st_cs_v4_u32(
            res_out_base + row_bf16_off,
            _f32x2_to_bf16x2(h0, h1),
            _f32x2_to_bf16x2(h2, h3),
            _f32x2_to_bf16x2(h4, h5),
            _f32x2_to_bf16x2(h6, h7),
        )

    sq = h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3 + h4 * h4 + h5 * h5 + h6 * h6 + h7 * h7
    sq = sq + _shfl_xor_f32(sq, Int32(16))
    sq = sq + _shfl_xor_f32(sq, Int32(8))
    sq = sq + _shfl_xor_f32(sq, Int32(4))
    sq = sq + _shfl_xor_f32(sq, Int32(2))
    sq = sq + _shfl_xor_f32(sq, Int32(1))

    sb_base = (sb_idx & Int32(1)) * Int32(16)
    if lane == Int32(0):
        s_sums[sb_base + warp] = sq
    cute.arch.sync_threads()

    tot = Float32(0.0)
    for ww in cutlass.range_constexpr(WARPS):
        tot = tot + s_sums[sb_base + Int32(ww)]
    inv_rms = _rsqrt_exact_f32(tot * Float32(1.0 / HIDDEN) + eps)

    # w0..w7 are preloaded as (1.0 + norm_w) before the row loop!
    p0 = _f32x2_to_bf16x2(h0 * inv_rms * w0, h1 * inv_rms * w1)
    p1 = _f32x2_to_bf16x2(h2 * inv_rms * w2, h3 * inv_rms * w3)
    p2 = _f32x2_to_bf16x2(h4 * inv_rms * w4, h5 * inv_rms * w5)
    p3 = _f32x2_to_bf16x2(h6 * inv_rms * w6, h7 * inv_rms * w7)

    if const_expr(write_bf16):
        _st_cs_v4_u32(norm_out_base + row_bf16_off, p0, p1, p2, p3)

    if const_expr(write_fp4):
        # Quantize from BF16-rounded norm values for 100% bit-exact match with fp4_quantize(norm_out)!
        q0, q1 = _bf16x2_to_f32x2(p0)
        q2, q3 = _bf16x2_to_f32x2(p1)
        q4, q5 = _bf16x2_to_f32x2(p2)
        q6, q7 = _bf16x2_to_f32x2(p3)

        m01 = _max_f32(_abs_f32(q0), _abs_f32(q1))
        m23 = _max_f32(_abs_f32(q2), _abs_f32(q3))
        m45 = _max_f32(_abs_f32(q4), _abs_f32(q5))
        m67 = _max_f32(_abs_f32(q6), _abs_f32(q7))
        lmax = _max_f32(_max_f32(m01, m23), _max_f32(m45, m67))
        vecmax = _max_f32(lmax, _shfl_xor_f32(lmax, Int32(1)))

        # Exact TRT-LLM quantization.cuh recipe (bit-identical E4M3FN scales & E2M1 nibbles)
        sf_raw = gs_val * (vecmax * _rcp_approx_ftz(Float32(6.0)))
        sf_u8, sf_f32 = _f32_to_e4m3_byte_and_f32(sf_raw)
        out_scale = cutlass.select_(
            (vecmax > Float32(0.0)) & (sf_f32 > Float32(0.0)),
            _rcp_approx_ftz(sf_f32 * _rcp_approx_ftz(gs_val)),
            Float32(0.0),
        )

        packed_u32 = _f32x8_to_e2m1x8_u32(
            q0 * out_scale,
            q1 * out_scale,
            q2 * out_scale,
            q3 * out_scale,
            q4 * out_scale,
            q5 * out_scale,
            q6 * out_scale,
            q7 * out_scale,
        )
        fp4_addr = out_fp4_base + Int64(row) * Int64(ROW_BYTES_FP4) + Int64(tid) * Int64(4)
        _st_cs_u32(fp4_addr, packed_u32)

        # Pack 4 consecutive E4M3FN scale bytes -> 1 aligned u32 store
        sf_p2 = _shfl_xor_i32(sf_u8, Int32(2))
        pair_u16 = sf_u8 | (sf_p2 << Int32(8))
        pair_p4 = _shfl_xor_i32(pair_u16, Int32(4))
        quad_u32 = pair_u16 | (pair_p4 << Int32(16))
        if (lane & Int32(7)) == Int32(0):
            c_blk = tid >> 1  # multiple of 4 in [0, 252]
            if const_expr(is_swizzled):
                idx = (
                    Int64(c_blk >> 2) * Int64(512)
                    + Int64(row & Int32(31)) * Int64(16)
                    + Int64((row & Int32(127)) >> 5) * Int64(4)
                    + Int64(row >> 7) * Int64(128 * SF_BLOCKS_PER_ROW)
                )
                _st_cs_u32(out_sf_base + idx, quad_u32)
            else:
                _st_cs_u32(
                    out_sf_base + Int64(row) * Int64(SF_BLOCKS_PER_ROW) + Int64(c_blk), quad_u32
                )


# ---------------------------------------------------------------------------
# Kernel 1: Hardware NVLS 2-Stage AllReduce + Residual + RMSNorm (+ NVFP4)
# ---------------------------------------------------------------------------


class Step5NvlsPrefillArRmsNormCute:
    """SM103 NVLS 2-Stage AR + optional Shared + Residual + Zero-Centered RMSNorm (+ NVFP4).

    Parameterized over ``world in (4, 8, 16)`` and supports arbitrary ``rows >= 1``.
    Uses Asymmetric SM-Specialized Load-Balanced Engine:
      - ``num_prods`` dedicated NVLS Producer CTAs (512t) run ``multimem.ld_reduce -> multimem.st``.
      - ``num_prods * workers_per_prod`` Memory-Worker CTAs (512t) software-pipeline
        ``Stage(c+1)`` and ``Epilogue(c)`` behind NVLink-5.
    """

    def __init__(
        self,
        rank: int,
        world: int = 4,
        *,
        num_prods: int = DEFAULT_AR_PRODS,
        workers_per_prod: int = DEFAULT_AR_RW,
        zero_copy_in: bool = False,
        with_shared: bool = False,
        shared_is_partial: bool = True,
        res_fp32: bool = True,
        write_bf16: bool = True,
        write_fp4: bool = False,
        is_swizzled: bool = False,
    ):
        assert world in SUPPORTED_WORLDS, f"world={world} not in {SUPPORTED_WORLDS}"
        assert 0 <= rank < world
        assert not (zero_copy_in and with_shared and shared_is_partial), (
            "zero_copy_in cannot fuse pre-AR partial shared (use staged path)"
        )
        self.rank = int(rank)
        self.world = int(world)
        self.num_prods = int(num_prods)
        self.workers_per_prod = int(workers_per_prod)
        self.zero_copy_in = bool(zero_copy_in)
        self.max_group_rows = AR_ZC_MAX_GROUP_ROWS if zero_copy_in else AR_STAGED_MAX_GROUP_ROWS
        self.add_shared_pre = bool(with_shared and shared_is_partial)
        self.add_shared_after = bool(with_shared and not shared_is_partial)
        self.res_fp32 = bool(res_fp32)
        self.write_bf16 = bool(write_bf16)
        self.write_fp4 = bool(write_fp4)
        self.is_swizzled = bool(is_swizzled)

    @cute.jit
    def run_tvm_ffi(
        self,
        anchor: cute.Tensor,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        out_fp4_base: Int64,
        out_sf_base: Int64,
        fp4_scale_ptr: Int64,
        uc_in_base: Int64,
        mc_in_base: Int64,
        uc_out_base: Int64,
        mc_out_base: Int64,
        uc_flag_base: Int64,
        mc_flag_base: Int64,
        loc_arr_base: Int64,
        ep_base: Int64,
        rows: Int32,
        eps: Float32,
        stream,
    ) -> None:
        _ = anchor
        self.kernel(
            inp_base,
            shared_base,
            res_in_base,
            res_out_base,
            norm_w_base,
            norm_out_base,
            out_fp4_base,
            out_sf_base,
            fp4_scale_ptr,
            uc_in_base,
            mc_in_base,
            uc_out_base,
            mc_out_base,
            uc_flag_base,
            mc_flag_base,
            loc_arr_base,
            ep_base,
            rows,
            eps,
        ).launch(
            grid=[self.num_prods * (1 + self.workers_per_prod), 1, 1],
            block=[THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        out_fp4_base: Int64,
        out_sf_base: Int64,
        fp4_scale_ptr: Int64,
        uc_in_base: Int64,
        mc_in_base: Int64,
        uc_out_base: Int64,
        mc_out_base: Int64,
        uc_flag_base: Int64,
        mc_flag_base: Int64,
        loc_arr_base: Int64,
        ep_base: Int64,
        rows: Int32,
        eps: Float32,
    ) -> None:
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> 5
        lane = tid & 31
        smem = SmemAllocator()
        s_sums = smem.allocate_tensor(Float32, cute.make_layout((2 * WARPS,)), byte_alignment=16)

        W: cutlass.Constexpr = self.world
        RANK: cutlass.Constexpr = self.rank
        P: cutlass.Constexpr = self.num_prods
        RW: cutlass.Constexpr = self.workers_per_prod
        S: cutlass.Constexpr = NUM_SLOTS
        ZC: cutlass.Constexpr = self.zero_copy_in
        MAX_GR: cutlass.Constexpr = self.max_group_rows
        SLOT_BYTES: cutlass.Constexpr = MAX_GR * ROW_BYTES_BF16
        PAIR_BUF_BYTES: cutlass.Constexpr = S * SLOT_BYTES
        F_STRIDE: cutlass.Constexpr = FLAG_SLOT_STRIDE
        PAIR_FLAG_BYTES: cutlass.Constexpr = FLAG_SLOTS_PER_PROD * F_STRIDE
        ZC_FLAG_OFF: cutlass.Constexpr = S * F_STRIDE

        b_off = Int64(tid) * Int64(16)
        w_off = Int64(tid) * Int64(32)

        # Balanced partition of arbitrary `rows >= 1` across P Producers (<= 1 row skew!)
        base_r = rows // Int32(P)
        rem_r = rows - base_r * Int32(P)

        if bid < Int32(P):
            # ==================== DEDICATED NVLS PRODUCER CTA ====================
            pid = bid
            p_rs = Int32(0)
            p_cnt = Int32(0)
            if pid < rem_r:
                p_rs = pid * (base_r + Int32(1))
                p_cnt = base_r + Int32(1)
            else:
                p_rs = rem_r * (base_r + Int32(1)) + (pid - rem_r) * base_r
                p_cnt = base_r
            nc = (p_cnt + Int32(MAX_GR - 1)) // Int32(MAX_GR)

            ep_addr = ep_base + Int64(pid) * Int64(4)
            base_ep = _ld_u32_vol(ep_addr)
            my_mc_in = mc_in_base + Int64(pid) * Int64(PAIR_BUF_BYTES)
            my_mc_out = mc_out_base + Int64(pid) * Int64(PAIR_BUF_BYTES)
            my_uf = uc_flag_base + Int64(pid) * Int64(PAIR_FLAG_BYTES)
            my_mf = mc_flag_base + Int64(pid) * Int64(PAIR_FLAG_BYTES)

            # In ZC mode, ONE dedicated entry barrier per Producer (zero collision with ring slots!)
            if const_expr(ZC):
                if nc > Int32(0):
                    call_addr = ep_base + Int64(P * (1 + RW) + pid) * Int64(4)
                    call_ep = _ld_u32_vol(call_addr)
                    c_tgt = (call_ep + Int32(1)) * Int32(W)
                    if tid == Int32(0):
                        _mred_add_rel_sys(my_mf + Int64(ZC_FLAG_OFF), Int32(1))
                        _wait_ge_acq_sys(my_uf + Int64(ZC_FLAG_OFF), c_tgt, tag="ARZE")
                        _st_u32_vol(call_addr, call_ep + Int32(1))
                    cute.arch.sync_threads()

            c = Int32(0)
            while c < nc:
                ep = base_ep + c
                s = ep % Int32(S)
                rnd = ep // Int32(S)
                prev_w = rnd * Int32(W)
                cur_w = (rnd + Int32(1)) * Int32(W)
                f_off = Int64(s) * Int64(F_STRIDE)

                c_rs = p_rs + c * Int32(MAX_GR)
                c_cnt = p_cnt - c * Int32(MAX_GR)
                if c_cnt > Int32(MAX_GR):
                    c_cnt = Int32(MAX_GR)

                if tid == Int32(0):
                    if const_expr(not ZC):
                        _wait_ge_acq_sys(my_uf + f_off, cur_w, tag="ARPI")
                    if prev_w > Int32(0):
                        _wait_ge_acq_sys(my_uf + f_off + Int64(8), prev_w, tag="ARPD")
                cute.arch.sync_threads()

                # Split arbitrary c_cnt (even c_cnt < W or c_cnt % W != 0) across W ranks
                r_per_w = (c_cnt + Int32(W - 1)) // Int32(W)
                loc_rs = Int32(RANK) * r_per_w
                loc_re = loc_rs + r_per_w
                if loc_re > c_cnt:
                    loc_re = c_cnt

                slot_mo = my_mc_out + Int64(s) * Int64(SLOT_BYTES)
                if const_expr(ZC):
                    src_base = mc_in_base + Int64(c_rs) * Int64(ROW_BYTES_BF16) + b_off
                else:
                    src_base = my_mc_in + Int64(s) * Int64(SLOT_BYTES) + b_off
                dst_base = slot_mo + b_off

                rr = loc_rs
                while rr + Int32(3) < loc_re:
                    o0 = Int64(rr) * Int64(ROW_BYTES_BF16)
                    o1 = Int64(rr + Int32(1)) * Int64(ROW_BYTES_BF16)
                    o2 = Int64(rr + Int32(2)) * Int64(ROW_BYTES_BF16)
                    o3 = Int64(rr + Int32(3)) * Int64(ROW_BYTES_BF16)
                    a0, a1, a2, a3 = _mld_reduce_bf16_f32acc(src_base + o0)
                    b0, b1, b2, b3 = _mld_reduce_bf16_f32acc(src_base + o1)
                    c0, c1, c2, c3 = _mld_reduce_bf16_f32acc(src_base + o2)
                    d0, d1, d2, d3 = _mld_reduce_bf16_f32acc(src_base + o3)
                    _mst_v4(dst_base + o0, a0, a1, a2, a3)
                    _mst_v4(dst_base + o1, b0, b1, b2, b3)
                    _mst_v4(dst_base + o2, c0, c1, c2, c3)
                    _mst_v4(dst_base + o3, d0, d1, d2, d3)
                    rr = rr + Int32(4)
                while rr < loc_re:
                    o0 = Int64(rr) * Int64(ROW_BYTES_BF16)
                    a0, a1, a2, a3 = _mld_reduce_bf16_f32acc(src_base + o0)
                    _mst_v4(dst_base + o0, a0, a1, a2, a3)
                    rr = rr + Int32(1)

                cute.arch.sync_threads()
                if tid == Int32(0):
                    _mred_add_rel_sys(my_mf + f_off + Int64(4), Int32(1))
                c = c + Int32(1)

            # In ZC mode, ensure all ranks finished reading mc_in before returning so caller can reuse it!
            if const_expr(ZC):
                if nc > Int32(0):
                    exit_addr = ep_base + Int64(P * (1 + RW) + P + pid) * Int64(4)
                    exit_ep = _ld_u32_vol(exit_addr)
                    e_tgt = (exit_ep + Int32(1)) * Int32(W)
                    if tid == Int32(0):
                        _mred_add_rel_sys(my_mf + Int64(ZC_FLAG_OFF + 4), Int32(1))
                        _wait_ge_acq_sys(my_uf + Int64(ZC_FLAG_OFF + 4), e_tgt, tag="ARZX")
                        _st_u32_vol(exit_addr, exit_ep + Int32(1))

            if tid == Int32(0):
                _st_u32_vol(ep_addr, base_ep + nc)
        else:
            # ==================== MEMORY-WORKER CTA (STAGE + EPILOGUE) ====================
            w_idx = bid - Int32(P)
            pid = w_idx // Int32(RW)
            sub = w_idx - pid * Int32(RW)

            p_rs = Int32(0)
            p_cnt = Int32(0)
            if pid < rem_r:
                p_rs = pid * (base_r + Int32(1))
                p_cnt = base_r + Int32(1)
            else:
                p_rs = rem_r * (base_r + Int32(1)) + (pid - rem_r) * base_r
                p_cnt = base_r
            nc = (p_cnt + Int32(MAX_GR - 1)) // Int32(MAX_GR)

            ep_addr = ep_base + Int64(P + w_idx) * Int64(4)
            base_ep = _ld_u32_vol(ep_addr)
            my_uc_in = uc_in_base + Int64(pid) * Int64(PAIR_BUF_BYTES)
            my_uc_out = uc_out_base + Int64(pid) * Int64(PAIR_BUF_BYTES)
            my_uf = uc_flag_base + Int64(pid) * Int64(PAIR_FLAG_BYTES)
            my_mf = mc_flag_base + Int64(pid) * Int64(PAIR_FLAG_BYTES)
            my_la = loc_arr_base + Int64(pid) * Int64(PAIR_FLAG_BYTES)

            # Preload (1 + norm_w) and fp4 global scale ONCE into registers!
            w0, w1, w2, w3 = _ldg_v4_f32(norm_w_base + w_off)
            w4, w5, w6, w7 = _ldg_v4_f32(norm_w_base + w_off + Int64(16))
            one = Float32(1.0)
            w0, w1, w2, w3 = one + w0, one + w1, one + w2, one + w3
            w4, w5, w6, w7 = one + w4, one + w5, one + w6, one + w7
            gs_val = Float32(1.0)
            if const_expr(self.write_fp4):
                gs_val = _ldg_f32(fp4_scale_ptr)

            # Prologue: stage chunk 0
            if const_expr(not ZC):
                if nc > Int32(0):
                    ep0 = base_ep
                    s0 = ep0 % Int32(S)
                    rnd0 = ep0 // Int32(S)
                    prev_w0 = rnd0 * Int32(W)
                    cur_rw0 = (rnd0 + Int32(1)) * Int32(RW)
                    f0 = Int64(s0) * Int64(F_STRIDE)
                    if prev_w0 > Int32(0):
                        if tid == Int32(0):
                            _wait_ge_acq_sys(my_uf + f0 + Int64(4), prev_w0, tag="ARW0")
                        cute.arch.sync_threads()
                    slot_ui0 = my_uc_in + Int64(s0) * Int64(SLOT_BYTES)
                    c0_cnt = p_cnt
                    if c0_cnt > Int32(MAX_GR):
                        c0_cnt = Int32(MAX_GR)
                    ri = sub
                    while ri + Int32(RW) < c0_cnt:
                        a0, a1, a2, a3 = _load_stage_bf16x8(
                            p_rs + ri, b_off, inp_base, shared_base, self.add_shared_pre
                        )
                        b0, b1, b2, b3 = _load_stage_bf16x8(
                            p_rs + ri + Int32(RW),
                            b_off,
                            inp_base,
                            shared_base,
                            self.add_shared_pre,
                        )
                        _st_v4_u32(
                            slot_ui0 + Int64(ri) * Int64(ROW_BYTES_BF16) + b_off, a0, a1, a2, a3
                        )
                        _st_v4_u32(
                            slot_ui0 + Int64(ri + Int32(RW)) * Int64(ROW_BYTES_BF16) + b_off,
                            b0,
                            b1,
                            b2,
                            b3,
                        )
                        ri = ri + Int32(2 * RW)
                    if ri < c0_cnt:
                        a0, a1, a2, a3 = _load_stage_bf16x8(
                            p_rs + ri, b_off, inp_base, shared_base, self.add_shared_pre
                        )
                        _st_v4_u32(
                            slot_ui0 + Int64(ri) * Int64(ROW_BYTES_BF16) + b_off, a0, a1, a2, a3
                        )
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        old = _atom_add_rel_gpu(my_la + f0, Int32(1))
                        if old == cur_rw0 - Int32(1):
                            _fence_acq_gpu()
                            _mred_add_rel_sys(my_mf + f0, Int32(1))

            c = Int32(0)
            while c < nc:
                # 1. Software-pipelined Stage(c + 1) overlapped behind Producer's NVLS(c)
                if const_expr(not ZC):
                    cn = c + Int32(1)
                    if cn < nc:
                        ep_n = base_ep + cn
                        sn = ep_n % Int32(S)
                        rnd_n = ep_n // Int32(S)
                        prev_wn = rnd_n * Int32(W)
                        cur_rwn = (rnd_n + Int32(1)) * Int32(RW)
                        fn = Int64(sn) * Int64(F_STRIDE)
                        if prev_wn > Int32(0):
                            if tid == Int32(0):
                                _wait_ge_acq_sys(my_uf + fn + Int64(4), prev_wn, tag="ARWN")
                            cute.arch.sync_threads()
                        slot_uin = my_uc_in + Int64(sn) * Int64(SLOT_BYTES)
                        cn_rs = p_rs + cn * Int32(MAX_GR)
                        cn_cnt = p_cnt - cn * Int32(MAX_GR)
                        if cn_cnt > Int32(MAX_GR):
                            cn_cnt = Int32(MAX_GR)
                        ri = sub
                        while ri + Int32(RW) < cn_cnt:
                            a0, a1, a2, a3 = _load_stage_bf16x8(
                                cn_rs + ri, b_off, inp_base, shared_base, self.add_shared_pre
                            )
                            b0, b1, b2, b3 = _load_stage_bf16x8(
                                cn_rs + ri + Int32(RW),
                                b_off,
                                inp_base,
                                shared_base,
                                self.add_shared_pre,
                            )
                            _st_v4_u32(
                                slot_uin + Int64(ri) * Int64(ROW_BYTES_BF16) + b_off,
                                a0,
                                a1,
                                a2,
                                a3,
                            )
                            _st_v4_u32(
                                slot_uin + Int64(ri + Int32(RW)) * Int64(ROW_BYTES_BF16) + b_off,
                                b0,
                                b1,
                                b2,
                                b3,
                            )
                            ri = ri + Int32(2 * RW)
                        if ri < cn_cnt:
                            a0, a1, a2, a3 = _load_stage_bf16x8(
                                cn_rs + ri, b_off, inp_base, shared_base, self.add_shared_pre
                            )
                            _st_v4_u32(
                                slot_uin + Int64(ri) * Int64(ROW_BYTES_BF16) + b_off,
                                a0,
                                a1,
                                a2,
                                a3,
                            )
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            old = _atom_add_rel_gpu(my_la + fn, Int32(1))
                            if old == cur_rwn - Int32(1):
                                _fence_acq_gpu()
                                _mred_add_rel_sys(my_mf + fn, Int32(1))

                # 2. Wait NVLS multicast output for chunk c -> 1-sync Epilogue (+ optional NVFP4)
                ep = base_ep + c
                s = ep % Int32(S)
                rnd = ep // Int32(S)
                cur_w = (rnd + Int32(1)) * Int32(W)
                cur_rw = (rnd + Int32(1)) * Int32(RW)
                f_off = Int64(s) * Int64(F_STRIDE)
                c_rs = p_rs + c * Int32(MAX_GR)
                c_cnt = p_cnt - c * Int32(MAX_GR)
                if c_cnt > Int32(MAX_GR):
                    c_cnt = Int32(MAX_GR)

                if tid == Int32(0):
                    _wait_ge_acq_sys(my_uf + f_off + Int64(4), cur_w, tag="ARCO")
                cute.arch.sync_threads()

                slot_uo = my_uc_out + Int64(s) * Int64(SLOT_BYTES)
                ri = sub
                sb_i = Int32(0)
                while ri < c_cnt:
                    src_o = slot_uo + Int64(ri) * Int64(ROW_BYTES_BF16) + b_off
                    m0, m1, m2, m3 = _ld_cg_v4_u32(src_o)
                    _epilogue_row_512t(
                        c_rs + ri,
                        sb_i,
                        tid,
                        warp,
                        lane,
                        b_off,
                        w_off,
                        s_sums,
                        m0,
                        m1,
                        m2,
                        m3,
                        w0,
                        w1,
                        w2,
                        w3,
                        w4,
                        w5,
                        w6,
                        w7,
                        gs_val,
                        shared_base,
                        res_in_base,
                        res_out_base,
                        norm_out_base,
                        out_fp4_base,
                        out_sf_base,
                        eps,
                        self.add_shared_after,
                        self.res_fp32,
                        self.write_bf16,
                        self.write_fp4,
                        self.is_swizzled,
                    )
                    sb_i = sb_i + Int32(1)
                    ri = ri + Int32(RW)

                cute.arch.sync_threads()
                if tid == Int32(0):
                    old = _atom_add_rel_gpu(my_la + f_off + Int64(8), Int32(1))
                    if old == cur_rw - Int32(1):
                        _fence_acq_gpu()
                        _mred_add_rel_sys(my_mf + f_off + Int64(8), Int32(1))
                c = c + Int32(1)

            if tid == Int32(0):
                _st_u32_vol(ep_addr, base_ep + nc)


Step5NvlsPrefillArRmsNormCute.kernel.set_name_prefix(
    Step5NvlsPrefillArRmsNormCute.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ---------------------------------------------------------------------------
# Kernel 2: Hardware NVLS 1-Stage Reduce-Scatter + Shared + Residual + RMSNorm
# ---------------------------------------------------------------------------


class Step5NvlsPrefillRsRmsNormCute:
    """SM103 NVLS 1-Stage Reduce-Scatter + rank-local Shared + Residual + RMSNorm (+ NVFP4).

    Parameterized over ``world in (4, 8, 16)`` (DEP4 / DEP8 / DEP16).
    Supports arbitrary ``local_rows >= 1`` and heterogeneous ``0 <= valid_rows <= local_rows``.
    Uses Decoupled Local-L2 Asymmetric Engine:
      - ``num_prods`` dedicated RS Producer CTAs run 4-row unrolled ``multimem.ld_reduce``
        into a tiny local-GPU L2 ring (zero ``multimem.st``, zero cross-GPU ``out`` barrier!).
      - ``num_prods * workers_per_prod`` Memory-Worker CTAs pipeline ``Stage(c+1)`` and
        ``Epilogue(c)`` using fast local GPU-scope L2 flags.
    """

    def __init__(
        self,
        rank: int,
        world: int = 4,
        *,
        num_prods: int = DEFAULT_RS_PRODS,
        workers_per_prod: int = DEFAULT_RS_RW,
        zero_copy_in: bool = False,
        with_shared: bool = False,
        res_fp32: bool = True,
        write_bf16: bool = True,
        write_fp4: bool = False,
        is_swizzled: bool = False,
    ):
        assert world in SUPPORTED_WORLDS, f"world={world} not in {SUPPORTED_WORLDS}"
        assert 0 <= rank < world
        self.rank = int(rank)
        self.world = int(world)
        self.num_prods = int(num_prods)
        self.workers_per_prod = int(workers_per_prod)
        self.zero_copy_in = bool(zero_copy_in)
        self.k_chunk = RS_STAGED_MAX_GROUP_ROWS // self.world
        self.with_shared = bool(with_shared)
        self.res_fp32 = bool(res_fp32)
        self.write_bf16 = bool(write_bf16)
        self.write_fp4 = bool(write_fp4)
        self.is_swizzled = bool(is_swizzled)

    @cute.jit
    def run_tvm_ffi(
        self,
        anchor: cute.Tensor,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        out_fp4_base: Int64,
        out_sf_base: Int64,
        fp4_scale_ptr: Int64,
        uc_in_base: Int64,
        mc_in_base: Int64,
        loc_out_base: Int64,
        uc_flag_base: Int64,
        mc_flag_base: Int64,
        loc_arr_base: Int64,
        ep_base: Int64,
        local_rows: Int32,
        valid_rows: Int32,
        eps: Float32,
        stream,
    ) -> None:
        _ = anchor
        self.kernel(
            inp_base,
            shared_base,
            res_in_base,
            res_out_base,
            norm_w_base,
            norm_out_base,
            out_fp4_base,
            out_sf_base,
            fp4_scale_ptr,
            uc_in_base,
            mc_in_base,
            loc_out_base,
            uc_flag_base,
            mc_flag_base,
            loc_arr_base,
            ep_base,
            local_rows,
            valid_rows,
            eps,
        ).launch(
            grid=[self.num_prods * (1 + self.workers_per_prod), 1, 1],
            block=[THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        out_fp4_base: Int64,
        out_sf_base: Int64,
        fp4_scale_ptr: Int64,
        uc_in_base: Int64,
        mc_in_base: Int64,
        loc_out_base: Int64,
        uc_flag_base: Int64,
        mc_flag_base: Int64,
        loc_arr_base: Int64,
        ep_base: Int64,
        local_rows: Int32,
        valid_rows: Int32,
        eps: Float32,
    ) -> None:
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> 5
        lane = tid & 31
        smem = SmemAllocator()
        s_sums = smem.allocate_tensor(Float32, cute.make_layout((2 * WARPS,)), byte_alignment=16)

        W: cutlass.Constexpr = self.world
        RANK: cutlass.Constexpr = self.rank
        P: cutlass.Constexpr = self.num_prods
        RW: cutlass.Constexpr = self.workers_per_prod
        K: cutlass.Constexpr = self.k_chunk
        S: cutlass.Constexpr = NUM_SLOTS
        ZC: cutlass.Constexpr = self.zero_copy_in
        IN_SLOT_BYTES: cutlass.Constexpr = W * K * ROW_BYTES_BF16
        OUT_SLOT_BYTES: cutlass.Constexpr = K * ROW_BYTES_BF16
        PAIR_IN_BYTES: cutlass.Constexpr = S * IN_SLOT_BYTES
        PAIR_OUT_BYTES: cutlass.Constexpr = S * OUT_SLOT_BYTES
        F_STRIDE: cutlass.Constexpr = FLAG_SLOT_STRIDE
        PAIR_FLAG_BYTES: cutlass.Constexpr = FLAG_SLOTS_PER_PROD * F_STRIDE
        ZC_FLAG_OFF: cutlass.Constexpr = S * F_STRIDE

        b_off = Int64(tid) * Int64(16)
        w_off = Int64(tid) * Int64(32)

        # Balanced partition of `local_rows` (identical on all W ranks!)
        base_r = local_rows // Int32(P)
        rem_r = local_rows - base_r * Int32(P)

        if bid < Int32(P):
            # ==================== DEDICATED NVLS-RS PRODUCER CTA ====================
            pid = bid
            p_rs = Int32(0)
            p_cnt = Int32(0)
            if pid < rem_r:
                p_rs = pid * (base_r + Int32(1))
                p_cnt = base_r + Int32(1)
            else:
                p_rs = rem_r * (base_r + Int32(1)) + (pid - rem_r) * base_r
                p_cnt = base_r
            nc = (p_cnt + Int32(K - 1)) // Int32(K)

            ep_addr = ep_base + Int64(pid) * Int64(4)
            base_ep = _ld_u32_vol(ep_addr)
            my_mc_in = mc_in_base + Int64(pid) * Int64(PAIR_IN_BYTES)
            my_out = loc_out_base + Int64(pid) * Int64(PAIR_OUT_BYTES)
            my_uf = uc_flag_base + Int64(pid) * Int64(PAIR_FLAG_BYTES)
            my_mf = mc_flag_base + Int64(pid) * Int64(PAIR_FLAG_BYTES)
            my_la = loc_arr_base + Int64(pid) * Int64(PAIR_FLAG_BYTES)

            if const_expr(ZC):
                if nc > Int32(0):
                    call_addr = ep_base + Int64(P * (1 + RW) + pid) * Int64(4)
                    call_ep = _ld_u32_vol(call_addr)
                    c_tgt = (call_ep + Int32(1)) * Int32(W)
                    if tid == Int32(0):
                        _mred_add_rel_sys(my_mf + Int64(ZC_FLAG_OFF), Int32(1))
                        _wait_ge_acq_sys(my_uf + Int64(ZC_FLAG_OFF), c_tgt, tag="RSZE")
                        _st_u32_vol(call_addr, call_ep + Int32(1))
                    cute.arch.sync_threads()

            rank_base_row = Int32(RANK) * local_rows
            c = Int32(0)
            while c < nc:
                ep = base_ep + c
                s = ep % Int32(S)
                rnd = ep // Int32(S)
                cur_w = (rnd + Int32(1)) * Int32(W)
                prev_rw = rnd * Int32(RW)
                f_off = Int64(s) * Int64(F_STRIDE)

                if tid == Int32(0):
                    if const_expr(not ZC):
                        _wait_ge_acq_sys(my_uf + f_off, cur_w, tag="RSPI")
                    if prev_rw > Int32(0):
                        _wait_ge_acq_gpu(my_la + f_off + Int64(8), prev_rw, tag="RSOD")
                cute.arch.sync_threads()

                c_rs = p_rs + c * Int32(K)
                c_cnt = p_cnt - c * Int32(K)
                if c_cnt > Int32(K):
                    c_cnt = Int32(K)
                v_cnt = valid_rows - c_rs
                if v_cnt < Int32(0):
                    v_cnt = Int32(0)
                if v_cnt > c_cnt:
                    v_cnt = c_cnt

                if const_expr(ZC):
                    src_mc = (
                        mc_in_base + Int64(rank_base_row + c_rs) * Int64(ROW_BYTES_BF16) + b_off
                    )
                else:
                    src_mc = (
                        my_mc_in
                        + Int64(s) * Int64(IN_SLOT_BYTES)
                        + Int64(RANK * K) * Int64(ROW_BYTES_BF16)
                        + b_off
                    )
                dst_loc = my_out + Int64(s) * Int64(OUT_SLOT_BYTES) + b_off

                rr = Int32(0)
                while rr + Int32(3) < v_cnt:
                    o0 = Int64(rr) * Int64(ROW_BYTES_BF16)
                    o1 = Int64(rr + Int32(1)) * Int64(ROW_BYTES_BF16)
                    o2 = Int64(rr + Int32(2)) * Int64(ROW_BYTES_BF16)
                    o3 = Int64(rr + Int32(3)) * Int64(ROW_BYTES_BF16)
                    a0, a1, a2, a3 = _mld_reduce_bf16_f32acc(src_mc + o0)
                    b0, b1, b2, b3 = _mld_reduce_bf16_f32acc(src_mc + o1)
                    c0, c1, c2, c3 = _mld_reduce_bf16_f32acc(src_mc + o2)
                    d0, d1, d2, d3 = _mld_reduce_bf16_f32acc(src_mc + o3)
                    _st_v4_u32(dst_loc + o0, a0, a1, a2, a3)
                    _st_v4_u32(dst_loc + o1, b0, b1, b2, b3)
                    _st_v4_u32(dst_loc + o2, c0, c1, c2, c3)
                    _st_v4_u32(dst_loc + o3, d0, d1, d2, d3)
                    rr = rr + Int32(4)
                while rr < v_cnt:
                    o0 = Int64(rr) * Int64(ROW_BYTES_BF16)
                    a0, a1, a2, a3 = _mld_reduce_bf16_f32acc(src_mc + o0)
                    _st_v4_u32(dst_loc + o0, a0, a1, a2, a3)
                    rr = rr + Int32(1)

                cute.arch.sync_threads()
                if tid == Int32(0):
                    # Signal LOCAL workers via L2 store (zero NVLink traffic!)
                    _st_rel_gpu_u32(my_la + f_off + Int64(4), rnd + Int32(1))
                    if const_expr(not ZC):
                        _mred_add_rel_sys(my_mf + f_off + Int64(4), Int32(1))
                c = c + Int32(1)

            if const_expr(ZC):
                if nc > Int32(0):
                    exit_addr = ep_base + Int64(P * (1 + RW) + P + pid) * Int64(4)
                    exit_ep = _ld_u32_vol(exit_addr)
                    e_tgt = (exit_ep + Int32(1)) * Int32(W)
                    if tid == Int32(0):
                        _mred_add_rel_sys(my_mf + Int64(ZC_FLAG_OFF + 4), Int32(1))
                        _wait_ge_acq_sys(my_uf + Int64(ZC_FLAG_OFF + 4), e_tgt, tag="RSZX")
                        _st_u32_vol(exit_addr, exit_ep + Int32(1))

            if tid == Int32(0):
                _st_u32_vol(ep_addr, base_ep + nc)
        else:
            # ==================== MEMORY-WORKER CTA (STAGE + LOCAL L2 EPILOGUE) ====================
            w_idx = bid - Int32(P)
            pid = w_idx // Int32(RW)
            sub = w_idx - pid * Int32(RW)

            p_rs = Int32(0)
            p_cnt = Int32(0)
            if pid < rem_r:
                p_rs = pid * (base_r + Int32(1))
                p_cnt = base_r + Int32(1)
            else:
                p_rs = rem_r * (base_r + Int32(1)) + (pid - rem_r) * base_r
                p_cnt = base_r
            nc = (p_cnt + Int32(K - 1)) // Int32(K)

            ep_addr = ep_base + Int64(P + w_idx) * Int64(4)
            base_ep = _ld_u32_vol(ep_addr)
            my_uc_in = uc_in_base + Int64(pid) * Int64(PAIR_IN_BYTES)
            my_out = loc_out_base + Int64(pid) * Int64(PAIR_OUT_BYTES)
            my_uf = uc_flag_base + Int64(pid) * Int64(PAIR_FLAG_BYTES)
            my_mf = mc_flag_base + Int64(pid) * Int64(PAIR_FLAG_BYTES)
            my_la = loc_arr_base + Int64(pid) * Int64(PAIR_FLAG_BYTES)

            w0, w1, w2, w3 = _ldg_v4_f32(norm_w_base + w_off)
            w4, w5, w6, w7 = _ldg_v4_f32(norm_w_base + w_off + Int64(16))
            one = Float32(1.0)
            w0, w1, w2, w3 = one + w0, one + w1, one + w2, one + w3
            w4, w5, w6, w7 = one + w4, one + w5, one + w6, one + w7
            gs_val = Float32(1.0)
            if const_expr(self.write_fp4):
                gs_val = _ldg_f32(fp4_scale_ptr)

            # Prologue: stage chunk 0 (all W ranks' slices!)
            if const_expr(not ZC):
                if nc > Int32(0):
                    ep0 = base_ep
                    s0 = ep0 % Int32(S)
                    rnd0 = ep0 // Int32(S)
                    prev_w0 = rnd0 * Int32(W)
                    cur_rw0 = (rnd0 + Int32(1)) * Int32(RW)
                    f0 = Int64(s0) * Int64(F_STRIDE)
                    if prev_w0 > Int32(0):
                        if tid == Int32(0):
                            _wait_ge_acq_sys(my_uf + f0 + Int64(4), prev_w0, tag="RSW0")
                        cute.arch.sync_threads()
                    c0_cnt = p_cnt
                    if c0_cnt > Int32(K):
                        c0_cnt = Int32(K)
                    slot_ui0 = my_uc_in + Int64(s0) * Int64(IN_SLOT_BYTES)
                    for rr_w in cutlass.range_constexpr(W):
                        sw_base = Int32(rr_w) * local_rows + p_rs
                        dw_base = slot_ui0 + Int64(rr_w * K) * Int64(ROW_BYTES_BF16) + b_off
                        ri = sub
                        while ri + Int32(RW) < c0_cnt:
                            a0, a1, a2, a3 = _ld_cs_v4_u32(
                                inp_base + Int64(sw_base + ri) * Int64(ROW_BYTES_BF16) + b_off
                            )
                            b0, b1, b2, b3 = _ld_cs_v4_u32(
                                inp_base
                                + Int64(sw_base + ri + Int32(RW)) * Int64(ROW_BYTES_BF16)
                                + b_off
                            )
                            _st_v4_u32(dw_base + Int64(ri) * Int64(ROW_BYTES_BF16), a0, a1, a2, a3)
                            _st_v4_u32(
                                dw_base + Int64(ri + Int32(RW)) * Int64(ROW_BYTES_BF16),
                                b0,
                                b1,
                                b2,
                                b3,
                            )
                            ri = ri + Int32(2 * RW)
                        if ri < c0_cnt:
                            a0, a1, a2, a3 = _ld_cs_v4_u32(
                                inp_base + Int64(sw_base + ri) * Int64(ROW_BYTES_BF16) + b_off
                            )
                            _st_v4_u32(dw_base + Int64(ri) * Int64(ROW_BYTES_BF16), a0, a1, a2, a3)
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        old = _atom_add_rel_gpu(my_la + f0, Int32(1))
                        if old == cur_rw0 - Int32(1):
                            _fence_acq_gpu()
                            _mred_add_rel_sys(my_mf + f0, Int32(1))

            c = Int32(0)
            while c < nc:
                # 1. Stage chunk c + 1 overlapped behind Producer's multimem.ld_reduce(c)
                if const_expr(not ZC):
                    cn = c + Int32(1)
                    if cn < nc:
                        ep_n = base_ep + cn
                        sn = ep_n % Int32(S)
                        rnd_n = ep_n // Int32(S)
                        prev_wn = rnd_n * Int32(W)
                        cur_rwn = (rnd_n + Int32(1)) * Int32(RW)
                        fn = Int64(sn) * Int64(F_STRIDE)
                        if prev_wn > Int32(0):
                            if tid == Int32(0):
                                _wait_ge_acq_sys(my_uf + fn + Int64(4), prev_wn, tag="RSWN")
                            cute.arch.sync_threads()
                        cn_rs = p_rs + cn * Int32(K)
                        cn_cnt = p_cnt - cn * Int32(K)
                        if cn_cnt > Int32(K):
                            cn_cnt = Int32(K)
                        slot_uin = my_uc_in + Int64(sn) * Int64(IN_SLOT_BYTES)
                        for rr_w in cutlass.range_constexpr(W):
                            sw_base = Int32(rr_w) * local_rows + cn_rs
                            dw_base = slot_uin + Int64(rr_w * K) * Int64(ROW_BYTES_BF16) + b_off
                            ri = sub
                            while ri + Int32(RW) < cn_cnt:
                                a0, a1, a2, a3 = _ld_cs_v4_u32(
                                    inp_base + Int64(sw_base + ri) * Int64(ROW_BYTES_BF16) + b_off
                                )
                                b0, b1, b2, b3 = _ld_cs_v4_u32(
                                    inp_base
                                    + Int64(sw_base + ri + Int32(RW)) * Int64(ROW_BYTES_BF16)
                                    + b_off
                                )
                                _st_v4_u32(
                                    dw_base + Int64(ri) * Int64(ROW_BYTES_BF16), a0, a1, a2, a3
                                )
                                _st_v4_u32(
                                    dw_base + Int64(ri + Int32(RW)) * Int64(ROW_BYTES_BF16),
                                    b0,
                                    b1,
                                    b2,
                                    b3,
                                )
                                ri = ri + Int32(2 * RW)
                            if ri < cn_cnt:
                                a0, a1, a2, a3 = _ld_cs_v4_u32(
                                    inp_base + Int64(sw_base + ri) * Int64(ROW_BYTES_BF16) + b_off
                                )
                                _st_v4_u32(
                                    dw_base + Int64(ri) * Int64(ROW_BYTES_BF16), a0, a1, a2, a3
                                )
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            old = _atom_add_rel_gpu(my_la + fn, Int32(1))
                            if old == cur_rwn - Int32(1):
                                _fence_acq_gpu()
                                _mred_add_rel_sys(my_mf + fn, Int32(1))

                # 2. Wait LOCAL L2 out_ready for chunk c -> 1-sync Epilogue (+ optional Shared & NVFP4)
                ep = base_ep + c
                s = ep % Int32(S)
                rnd = ep // Int32(S)
                f_off = Int64(s) * Int64(F_STRIDE)
                c_rs = p_rs + c * Int32(K)
                c_cnt = p_cnt - c * Int32(K)
                if c_cnt > Int32(K):
                    c_cnt = Int32(K)
                v_cnt = valid_rows - c_rs
                if v_cnt < Int32(0):
                    v_cnt = Int32(0)
                if v_cnt > c_cnt:
                    v_cnt = c_cnt

                if tid == Int32(0):
                    _wait_ge_acq_gpu(my_la + f_off + Int64(4), rnd + Int32(1), tag="RSWO")
                cute.arch.sync_threads()

                slot_o = my_out + Int64(s) * Int64(OUT_SLOT_BYTES)
                ri = sub
                sb_i = Int32(0)
                while ri < v_cnt:
                    src_o = slot_o + Int64(ri) * Int64(ROW_BYTES_BF16) + b_off
                    m0, m1, m2, m3 = _ld_cg_v4_u32(src_o)
                    _epilogue_row_512t(
                        c_rs + ri,
                        sb_i,
                        tid,
                        warp,
                        lane,
                        b_off,
                        w_off,
                        s_sums,
                        m0,
                        m1,
                        m2,
                        m3,
                        w0,
                        w1,
                        w2,
                        w3,
                        w4,
                        w5,
                        w6,
                        w7,
                        gs_val,
                        shared_base,
                        res_in_base,
                        res_out_base,
                        norm_out_base,
                        out_fp4_base,
                        out_sf_base,
                        eps,
                        self.with_shared,
                        self.res_fp32,
                        self.write_bf16,
                        self.write_fp4,
                        self.is_swizzled,
                    )
                    sb_i = sb_i + Int32(1)
                    ri = ri + Int32(RW)

                cute.arch.sync_threads()
                if tid == Int32(0):
                    _atom_add_rel_gpu(my_la + f_off + Int64(8), Int32(1))
                c = c + Int32(1)

            if tid == Int32(0):
                _st_u32_vol(ep_addr, base_ep + nc)


Step5NvlsPrefillRsRmsNormCute.kernel.set_name_prefix(
    Step5NvlsPrefillRsRmsNormCute.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ---------------------------------------------------------------------------
# Runtime & MNNVL / Symmetric-Memory Workspace Manager
# ---------------------------------------------------------------------------


class Step5NvlsPrefillRuntime:
    """Manages NVLS multicast workspace, local L2 rings, epoch buffers, and TVM-FFI kernel cache.

    Supports both:
      - ``from_process_group(group=..., zc_max_rows=...)`` via PyTorch ``_symmetric_memory``
      - ``from_mapping(mapping, zc_max_rows=...)`` via TRT-LLM ``McastGPUBuffer`` (``MnnvlMemory``)

    Memory layout inside single contiguous multicast allocation:
      - ``[0, in_bytes)``: symmetric ``buf_in`` (serves BOTH Staged ring AND Zero-Copy input!)
      - ``[in_bytes, in_bytes + out_bytes)``: symmetric ``buf_out`` (for AR multicast AllGather)
      - ``[in_bytes + out_bytes, +ar_flag_bytes)``: AR cross-GPU flags (per-producer, S+1 slots)
      - ``[+ar_flag_bytes, +rs_flag_bytes)``: RS cross-GPU flags (per-producer, S+1 slots)
    AR and RS have completely disjoint flag/epoch/local-arrival arrays so AR, RS, Staged, and
    Zero-Copy calls can be interleaved arbitrarily, including inside CUDA Graphs.
    """

    def __init__(
        self,
        *,
        rank: int,
        world: int,
        device: torch.device,
        uc_base_ptr: int,
        mc_base_ptr: int,
        in_bytes: int,
        out_bytes: int,
        zc_bytes: int,
        ar_flag_bytes: int,
        rs_flag_bytes: int,
        backing_ref: Any,
        uc_tensor: torch.Tensor,
        ar_prods: int = DEFAULT_AR_PRODS,
        ar_rw: int = DEFAULT_AR_RW,
        rs_prods: int = DEFAULT_RS_PRODS,
        rs_rw: int = DEFAULT_RS_RW,
    ):
        assert world in SUPPORTED_WORLDS, f"world={world} not in {SUPPORTED_WORLDS}"
        self.rank = int(rank)
        self.world = int(world)
        self.device = device
        self._backing_ref = backing_ref
        self._uc_tensor = uc_tensor

        self.ar_prods = int(ar_prods)
        self.ar_rw = int(ar_rw)
        self.rs_prods = int(rs_prods)
        self.rs_rw = int(rs_rw)

        self.in_bytes = int(in_bytes)
        self.out_bytes = int(out_bytes)
        self.zc_bytes = int(zc_bytes)
        self.zc_max_rows = self.zc_bytes // ROW_BYTES_BF16

        self.uc_in_ptr = int(uc_base_ptr)
        self.mc_in_ptr = int(mc_base_ptr)
        self.uc_out_ptr = self.uc_in_ptr + self.in_bytes
        self.mc_out_ptr = self.mc_in_ptr + self.in_bytes
        self.uc_zc_in_ptr = self.uc_out_ptr + self.out_bytes
        self.mc_zc_in_ptr = self.mc_out_ptr + self.out_bytes

        flag_off = self.in_bytes + self.out_bytes + self.zc_bytes
        # Four completely disjoint cross-GPU flag slices: AR_Staged, AR_ZC, RS_Staged, RS_ZC
        self.ar_st_uc_flag_ptr = self.uc_in_ptr + flag_off
        self.ar_st_mc_flag_ptr = self.mc_in_ptr + flag_off
        self.ar_zc_uc_flag_ptr = self.ar_st_uc_flag_ptr + ar_flag_bytes
        self.ar_zc_mc_flag_ptr = self.ar_st_mc_flag_ptr + ar_flag_bytes
        self.rs_st_uc_flag_ptr = self.ar_zc_uc_flag_ptr + ar_flag_bytes
        self.rs_st_mc_flag_ptr = self.ar_zc_mc_flag_ptr + ar_flag_bytes
        self.rs_zc_uc_flag_ptr = self.rs_st_uc_flag_ptr + rs_flag_bytes
        self.rs_zc_mc_flag_ptr = self.rs_st_mc_flag_ptr + rs_flag_bytes

        # Local-only GPU buffers (zero multicast footprint!)
        rs_k = RS_STAGED_MAX_GROUP_ROWS // self.world
        rs_loc_out_bytes = self.rs_prods * NUM_SLOTS * rs_k * ROW_BYTES_BF16
        self._rs_loc_out_buf = torch.empty((rs_loc_out_bytes,), dtype=torch.uint8, device=device)
        ar_la_n = self.ar_prods * FLAG_SLOTS_PER_PROD * (FLAG_SLOT_STRIDE // 4)
        rs_la_n = self.rs_prods * FLAG_SLOTS_PER_PROD * (FLAG_SLOT_STRIDE // 4)
        self._ar_st_loc_arr = torch.zeros((ar_la_n,), dtype=torch.int32, device=device)
        self._ar_zc_loc_arr = torch.zeros((ar_la_n,), dtype=torch.int32, device=device)
        self._rs_st_loc_arr = torch.zeros((rs_la_n,), dtype=torch.int32, device=device)
        self._rs_zc_loc_arr = torch.zeros((rs_la_n,), dtype=torch.int32, device=device)
        # Disjoint epoch counters for Staged vs ZC so calls can interleave in ANY order!
        ar_ep_n = self.ar_prods * (1 + self.ar_rw) + 2 * self.ar_prods
        rs_ep_n = self.rs_prods * (1 + self.rs_rw) + 2 * self.rs_prods
        self._ar_st_ep = torch.zeros((ar_ep_n,), dtype=torch.int32, device=device)
        self._ar_zc_ep = torch.zeros((ar_ep_n,), dtype=torch.int32, device=device)
        self._rs_st_ep = torch.zeros((rs_ep_n,), dtype=torch.int32, device=device)
        self._rs_zc_ep = torch.zeros((rs_ep_n,), dtype=torch.int32, device=device)

        self._cache: dict[tuple, Any] = {}

    @staticmethod
    def _compute_sizes(
        ar_prods: int, rs_prods: int, zc_max_rows: int
    ) -> tuple[int, int, int, int, int, int]:
        ar_ring_bytes = ar_prods * NUM_SLOTS * AR_STAGED_MAX_GROUP_ROWS * ROW_BYTES_BF16
        rs_ring_bytes = rs_prods * NUM_SLOTS * RS_STAGED_MAX_GROUP_ROWS * ROW_BYTES_BF16
        in_bytes = max(ar_ring_bytes, rs_ring_bytes)
        out_bytes = ar_ring_bytes
        zc_bytes = zc_max_rows * ROW_BYTES_BF16
        ar_flag_bytes = ar_prods * FLAG_SLOTS_PER_PROD * FLAG_SLOT_STRIDE
        rs_flag_bytes = rs_prods * FLAG_SLOTS_PER_PROD * FLAG_SLOT_STRIDE
        # Align total to 2 MiB for clean MNNVL / fabric mapping (disjoint staged & ZC buffers)
        raw_total = in_bytes + out_bytes + zc_bytes + 2 * ar_flag_bytes + 2 * rs_flag_bytes
        total_bytes = ((raw_total + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
        return in_bytes, out_bytes, zc_bytes, ar_flag_bytes, rs_flag_bytes, total_bytes

    @classmethod
    def from_process_group(
        cls,
        group: Optional[dist.ProcessGroup] = None,
        *,
        zc_max_rows: int = 16384,
        ar_prods: int = DEFAULT_AR_PRODS,
        ar_rw: int = DEFAULT_AR_RW,
        rs_prods: int = DEFAULT_RS_PRODS,
        rs_rw: int = DEFAULT_RS_RW,
    ) -> "Step5NvlsPrefillRuntime":
        """Create runtime backed by PyTorch ``torch.distributed._symmetric_memory``."""
        import torch.distributed._symmetric_memory as symm_mem

        pg = dist.group.WORLD if group is None else group
        rank = dist.get_rank(pg)
        world = dist.get_world_size(pg)
        device = torch.device(f"cuda:{torch.cuda.current_device()}")

        in_b, out_b, zc_b, ar_fb, rs_fb, total_b = cls._compute_sizes(
            ar_prods, rs_prods, zc_max_rows
        )
        sym_buf = symm_mem.empty((total_b,), dtype=torch.uint8, device=device)
        sym_buf.zero_()
        hdl = symm_mem.rendezvous(sym_buf, group=pg)
        mc_ptr = int(hdl.multicast_ptr)
        if mc_ptr == 0:
            raise RuntimeError("NVLS multicast_ptr is 0 (multicast unsupported on this topology)")
        uc_ptr = int(hdl.buffer_ptrs[rank])
        torch.cuda.synchronize(device)
        dist.barrier(group=pg)
        return cls(
            rank=rank,
            world=world,
            device=device,
            uc_base_ptr=uc_ptr,
            mc_base_ptr=mc_ptr,
            in_bytes=in_b,
            out_bytes=out_b,
            zc_bytes=zc_b,
            ar_flag_bytes=ar_fb,
            rs_flag_bytes=rs_fb,
            backing_ref=(sym_buf, hdl),
            uc_tensor=sym_buf,
            ar_prods=ar_prods,
            ar_rw=ar_rw,
            rs_prods=rs_prods,
            rs_rw=rs_rw,
        )

    @classmethod
    def from_mapping(
        cls,
        mapping: Any,
        *,
        zc_max_rows: int = 16384,
        ar_prods: int = DEFAULT_AR_PRODS,
        ar_rw: int = DEFAULT_AR_RW,
        rs_prods: int = DEFAULT_RS_PRODS,
        rs_rw: int = DEFAULT_RS_RW,
    ) -> Optional["Step5NvlsPrefillRuntime"]:
        """Create runtime backed by TRT-LLM ``McastGPUBuffer`` (``MnnvlMemory``), or ``None``."""
        try:
            from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
            from tensorrt_llm._torch.distributed.ops import (
                _get_mnnvl_workspace_comm,
                _make_mnnvl_mcast_buffer,
                _mnnvl_device_index,
                _mnnvl_workspace_all_succeeded,
                use_mnnvl_fabric_handle,
            )
        except Exception:
            return None

        if not MnnvlMemory.supports_mnnvl():
            return None

        world = int(mapping.tp_size)
        rank = int(mapping.tp_rank)
        if world not in SUPPORTED_WORLDS:
            return None

        dev_idx = _mnnvl_device_index(mapping)
        device = torch.device(f"cuda:{dev_idx}")
        in_b, out_b, zc_b, ar_fb, rs_fb, total_b = cls._compute_sizes(
            ar_prods, rs_prods, zc_max_rows
        )
        comm = _get_mnnvl_workspace_comm(mapping)
        mcast_buf = _make_mnnvl_mcast_buffer(
            comm, total_b, mapping, use_mnnvl_fabric_handle(mapping)
        )
        uc_f32 = mcast_buf.get_uc_buffer(rank, (total_b // 4,), torch.float32, 0)
        mc_f32 = mcast_buf.get_mc_buffer((total_b // 4,), torch.float32, 0)
        uc_tensor = uc_f32.view(torch.uint8)
        uc_tensor.zero_()
        uc_ptr = int(uc_f32.data_ptr())
        mc_ptr = int(mc_f32.data_ptr())
        torch.cuda.synchronize(device)
        if not _mnnvl_workspace_all_succeeded(comm, mc_ptr != 0):
            return None
        return cls(
            rank=rank,
            world=world,
            device=device,
            uc_base_ptr=uc_ptr,
            mc_base_ptr=mc_ptr,
            in_bytes=in_b,
            out_bytes=out_b,
            zc_bytes=zc_b,
            ar_flag_bytes=ar_fb,
            rs_flag_bytes=rs_fb,
            backing_ref=(mcast_buf, uc_f32, mc_f32, comm),
            uc_tensor=uc_tensor,
            ar_prods=ar_prods,
            ar_rw=ar_rw,
            rs_prods=rs_prods,
            rs_rw=rs_rw,
        )

    def get_input_buffer(self, rows: int) -> torch.Tensor:
        """Return a zero-copy symmetric BF16 ``[rows, 4096]`` view backed by dedicated ``zc_in``."""
        if rows < 1 or rows > self.zc_max_rows:
            raise ValueError(f"rows={rows} outside zero-copy capacity [1, {self.zc_max_rows}]")
        off = self.in_bytes + self.out_bytes
        n_bytes = rows * ROW_BYTES_BF16
        return self._uc_tensor[off : off + n_bytes].view(torch.bfloat16).view(rows, HIDDEN)

    def _get_ar_fn(
        self,
        *,
        zero_copy_in: bool,
        with_shared: bool,
        shared_is_partial: bool,
        res_fp32: bool,
        write_bf16: bool,
        write_fp4: bool,
        is_swizzled: bool,
    ):
        key = (
            "ar",
            zero_copy_in,
            with_shared,
            shared_is_partial,
            res_fp32,
            write_bf16,
            write_fp4,
            is_swizzled,
        )
        fn = self._cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"Warm up Step5NvlsPrefillArRmsNormCute{key} before capture")
            kern = Step5NvlsPrefillArRmsNormCute(
                self.rank,
                self.world,
                num_prods=self.ar_prods,
                workers_per_prod=self.ar_rw,
                zero_copy_in=zero_copy_in,
                with_shared=with_shared,
                shared_is_partial=shared_is_partial,
                res_fp32=res_fp32,
                write_bf16=write_bf16,
                write_fp4=write_fp4,
                is_swizzled=is_swizzled,
            )
            fn = cute.compile(
                kern.run_tvm_ffi,
                from_dlpack(_dev_anchor(self.device), assumed_align=4),
                *[Int64(0)] * 17,
                Int32(1),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--opt-level 2 --enable-tvm-ffi",
            )
            self._cache[key] = fn
        return fn

    def _get_rs_fn(
        self,
        *,
        zero_copy_in: bool,
        with_shared: bool,
        res_fp32: bool,
        write_bf16: bool,
        write_fp4: bool,
        is_swizzled: bool,
    ):
        key = ("rs", zero_copy_in, with_shared, res_fp32, write_bf16, write_fp4, is_swizzled)
        fn = self._cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"Warm up Step5NvlsPrefillRsRmsNormCute{key} before capture")
            kern = Step5NvlsPrefillRsRmsNormCute(
                self.rank,
                self.world,
                num_prods=self.rs_prods,
                workers_per_prod=self.rs_rw,
                zero_copy_in=zero_copy_in,
                with_shared=with_shared,
                res_fp32=res_fp32,
                write_bf16=write_bf16,
                write_fp4=write_fp4,
                is_swizzled=is_swizzled,
            )
            fn = cute.compile(
                kern.run_tvm_ffi,
                from_dlpack(_dev_anchor(self.device), assumed_align=4),
                *[Int64(0)] * 16,
                Int32(1),
                Int32(1),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--opt-level 2 --enable-tvm-ffi",
            )
            self._cache[key] = fn
        return fn

    def warmup(
        self,
        *,
        ar: bool = True,
        rs: bool = True,
        zero_copy_in: bool = False,
        with_shared: bool = False,
        shared_is_partial: bool = True,
        res_fp32: bool = True,
        write_bf16: bool = True,
        write_fp4: bool = False,
        is_swizzled: bool = False,
    ) -> None:
        """Pre-compile TVM-FFI CuTe kernels before CUDA Graph capture."""
        if ar:
            zc = zero_copy_in and not (with_shared and shared_is_partial)
            self._get_ar_fn(
                zero_copy_in=zc,
                with_shared=with_shared,
                shared_is_partial=shared_is_partial,
                res_fp32=res_fp32,
                write_bf16=write_bf16,
                write_fp4=write_fp4,
                is_swizzled=is_swizzled,
            )
        if rs:
            self._get_rs_fn(
                zero_copy_in=zero_copy_in,
                with_shared=with_shared,
                res_fp32=res_fp32,
                write_bf16=write_bf16,
                write_fp4=write_fp4,
                is_swizzled=is_swizzled,
            )

    def ar_rmsnorm(
        self,
        inp: torch.Tensor,
        res_in: torch.Tensor,
        norm_w: torch.Tensor,
        *,
        shared_expert: Optional[torch.Tensor] = None,
        shared_is_partial: bool = True,
        eps: float = 1e-5,
        out_norm: Optional[torch.Tensor] = None,
        out_res: Optional[torch.Tensor] = None,
        out_fp4: Optional[torch.Tensor] = None,
        out_sf: Optional[torch.Tensor] = None,
        fp4_scale: Optional[torch.Tensor] = None,
        is_swizzled: bool = False,
        write_bf16: bool = True,
    ) -> tuple[
        Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]
    ]:
        """NVLS 2-stage AllReduce + optional Shared + Residual + RMSNorm (+ optional NVFP4).

        Supports ANY ``rows >= 1`` (no divisibility requirement on ``rows``!).
        Automatically engages Zero-Copy mode when ``inp`` is backed by ``get_input_buffer()``
        and ``not (with_shared and shared_is_partial)``.

        Returns ``(out_norm, out_res, out_fp4, out_sf)``.
        """
        rows, h = inp.shape
        assert h == HIDDEN and rows >= 1
        assert inp.dtype == torch.bfloat16 and inp.is_contiguous()
        assert res_in.shape == (rows, HIDDEN) and res_in.is_contiguous()
        assert (
            norm_w.shape == (HIDDEN,) and norm_w.dtype == torch.float32 and norm_w.is_contiguous()
        )

        with_shared = shared_expert is not None
        if with_shared:
            assert (
                shared_expert.shape == (rows, HIDDEN)
                and shared_expert.dtype == torch.bfloat16
                and shared_expert.is_contiguous()
            )
        res_fp32 = res_in.dtype == torch.float32
        write_fp4 = fp4_scale is not None or out_fp4 is not None
        assert write_bf16 or write_fp4, "Must enable at least one of write_bf16 or write_fp4"

        if write_bf16 and out_norm is None:
            out_norm = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=self.device)
        if out_res is None:
            out_res = res_in
        if write_fp4:
            assert fp4_scale is not None and fp4_scale.dtype == torch.float32
            if out_fp4 is None:
                out_fp4 = torch.empty((rows, ROW_BYTES_FP4), dtype=torch.uint8, device=self.device)
            if out_sf is None:
                if is_swizzled:
                    padded_r = ((rows + 127) // 128) * 128
                    out_sf = torch.empty(
                        (padded_r * SF_BLOCKS_PER_ROW,), dtype=torch.uint8, device=self.device
                    )
                else:
                    out_sf = torch.empty(
                        (rows, SF_BLOCKS_PER_ROW), dtype=torch.uint8, device=self.device
                    )

        zc = (
            inp.data_ptr() == self.uc_zc_in_ptr
            and rows <= self.zc_max_rows
            and not (with_shared and shared_is_partial)
        )

        fn = self._get_ar_fn(
            zero_copy_in=zc,
            with_shared=with_shared,
            shared_is_partial=shared_is_partial,
            res_fp32=res_fp32,
            write_bf16=write_bf16,
            write_fp4=write_fp4,
            is_swizzled=is_swizzled,
        )
        fn(
            _dev_anchor(self.device),
            inp.data_ptr(),
            shared_expert.data_ptr() if with_shared else 0,
            res_in.data_ptr(),
            out_res.data_ptr(),
            norm_w.data_ptr(),
            out_norm.data_ptr() if write_bf16 else 0,
            out_fp4.data_ptr() if write_fp4 else 0,
            out_sf.data_ptr() if write_fp4 else 0,
            fp4_scale.data_ptr() if write_fp4 else 0,
            self.uc_zc_in_ptr if zc else self.uc_in_ptr,
            self.mc_zc_in_ptr if zc else self.mc_in_ptr,
            self.uc_out_ptr,
            self.mc_out_ptr,
            self.ar_zc_uc_flag_ptr if zc else self.ar_st_uc_flag_ptr,
            self.ar_zc_mc_flag_ptr if zc else self.ar_st_mc_flag_ptr,
            (self._ar_zc_loc_arr if zc else self._ar_st_loc_arr).data_ptr(),
            (self._ar_zc_ep if zc else self._ar_st_ep).data_ptr(),
            rows,
            float(eps),
        )
        return out_norm, out_res, out_fp4, out_sf

    def rs_rmsnorm(
        self,
        inp: torch.Tensor,
        res_in: torch.Tensor,
        norm_w: torch.Tensor,
        *,
        shared_expert: Optional[torch.Tensor] = None,
        eps: float = 1e-5,
        local_rows: Optional[int] = None,
        valid_rows: Optional[int] = None,
        out_norm: Optional[torch.Tensor] = None,
        out_res: Optional[torch.Tensor] = None,
        out_fp4: Optional[torch.Tensor] = None,
        out_sf: Optional[torch.Tensor] = None,
        fp4_scale: Optional[torch.Tensor] = None,
        is_swizzled: bool = False,
        write_bf16: bool = True,
    ) -> tuple[
        Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]
    ]:
        """NVLS 1-stage Reduce-Scatter + rank-local Shared + Residual + RMSNorm (+ optional NVFP4).

        Supports arbitrary ``local_rows >= 1`` and ``0 <= valid_rows <= local_rows`` (including
        heterogeneous ``valid_rows`` across DP ranks and ``valid_rows == 0``).
        """
        t_total, h = inp.shape
        assert h == HIDDEN and t_total % self.world == 0
        assert inp.dtype == torch.bfloat16 and inp.is_contiguous()
        t_local = t_total // self.world if local_rows is None else int(local_rows)
        assert t_total == self.world * t_local and t_local >= 1
        v_rows = res_in.shape[0] if valid_rows is None else int(valid_rows)
        assert 0 <= v_rows <= t_local
        assert res_in.shape[0] >= v_rows and res_in.shape[1] == HIDDEN and res_in.is_contiguous()
        assert (
            norm_w.shape == (HIDDEN,) and norm_w.dtype == torch.float32 and norm_w.is_contiguous()
        )

        with_shared = shared_expert is not None
        if with_shared:
            assert (
                shared_expert.shape[0] >= v_rows
                and shared_expert.shape[1] == HIDDEN
                and shared_expert.dtype == torch.bfloat16
                and shared_expert.is_contiguous()
            )
        res_fp32 = res_in.dtype == torch.float32
        write_fp4 = fp4_scale is not None or out_fp4 is not None
        assert write_bf16 or write_fp4, "Must enable at least one of write_bf16 or write_fp4"

        if write_bf16 and out_norm is None:
            out_norm = torch.empty((v_rows, HIDDEN), dtype=torch.bfloat16, device=self.device)
        if out_res is None:
            out_res = res_in
        if write_fp4:
            assert fp4_scale is not None and fp4_scale.dtype == torch.float32
            if out_fp4 is None:
                out_fp4 = torch.empty(
                    (v_rows, ROW_BYTES_FP4), dtype=torch.uint8, device=self.device
                )
            if out_sf is None:
                if is_swizzled:
                    padded_r = ((max(v_rows, 1) + 127) // 128) * 128
                    out_sf = torch.empty(
                        (padded_r * SF_BLOCKS_PER_ROW,), dtype=torch.uint8, device=self.device
                    )
                else:
                    out_sf = torch.empty(
                        (v_rows, SF_BLOCKS_PER_ROW), dtype=torch.uint8, device=self.device
                    )

        zc = inp.data_ptr() == self.uc_zc_in_ptr and t_total <= self.zc_max_rows

        fn = self._get_rs_fn(
            zero_copy_in=zc,
            with_shared=with_shared,
            res_fp32=res_fp32,
            write_bf16=write_bf16,
            write_fp4=write_fp4,
            is_swizzled=is_swizzled,
        )
        fn(
            _dev_anchor(self.device),
            inp.data_ptr(),
            shared_expert.data_ptr() if with_shared else 0,
            res_in.data_ptr(),
            out_res.data_ptr(),
            norm_w.data_ptr(),
            out_norm.data_ptr() if write_bf16 else 0,
            out_fp4.data_ptr() if write_fp4 else 0,
            out_sf.data_ptr() if write_fp4 else 0,
            fp4_scale.data_ptr() if write_fp4 else 0,
            self.uc_zc_in_ptr if zc else self.uc_in_ptr,
            self.mc_zc_in_ptr if zc else self.mc_in_ptr,
            self._rs_loc_out_buf.data_ptr(),
            self.rs_zc_uc_flag_ptr if zc else self.rs_st_uc_flag_ptr,
            self.rs_zc_mc_flag_ptr if zc else self.rs_st_mc_flag_ptr,
            (self._rs_zc_loc_arr if zc else self._rs_st_loc_arr).data_ptr(),
            (self._rs_zc_ep if zc else self._rs_st_ep).data_ptr(),
            t_local,
            v_rows,
            float(eps),
        )
        return out_norm, out_res, out_fp4, out_sf


__all__ = [
    "HIDDEN",
    "SUPPORTED_WORLDS",
    "Step5NvlsPrefillArRmsNormCute",
    "Step5NvlsPrefillRsRmsNormCute",
    "Step5NvlsPrefillRuntime",
]
