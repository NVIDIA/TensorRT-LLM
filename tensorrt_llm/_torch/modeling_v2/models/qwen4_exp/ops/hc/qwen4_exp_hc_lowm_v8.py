# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave-2 Track W2-A: Ultra-low-M (M = 1..8) SM103 256-bit register-streaming PDL
hyper-connection kernels (`TRTLLM_QWEN4_EXP_HC_LOWM_V8=1`, default OFF).

Targets Qwen3.8-Flash-Next NVFP4 decode sites (`C = 4` streams, `H = 2560`, `WIDTH = 10240`,
`RANK = 320`, `n_cols in {320, 324}`) on GB300 / SM103 (152 SMs):

1. **First2 (`_First2ClusterV8Direct`)**:
   - Pre-PDL-wait streams ALL static `W_first` chunks directly into registers via 256-bit
     `ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32` + exact 4-BF16/thread `norm_weight`
     (ZERO `sW` SMEM, ZERO `cp.async`, ZERO `ldmatrix`, ZERO `sNw` SMEM).
   - Post-wait issues batched all-M L2 activation loads (`hc`, `block_out`, `shared`, `inject`,
     `gate_logits`) anchored to a `griddepcontrol.wait` zero-token so LLVM never hoists them
     above the wait while scheduling all loads in ONE L2 round trip.
   - Zero-DRAM-latency register-direct `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
     (N_PER = 24 or 32 columns/CTA across an 8-CTA `[2, 4, 1]` cluster: 14 or 11 clusters,
     spreading across 112 or 88 distinct SMs with `smem_floor=115 KiB` so 2x+ `Mix2` CTAs
     co-reside under PDL).
   - Direct register-to-DSMEM `st.async.shared::cluster` push from Warp 0 (cols 0..15 + ss)
     and Warp 1 (cols 16..23/31) with ZERO `sAcc` SMEM and ZERO third `sync_threads`,
     acquired via relaxed cluster-scope `mbarrier_try_wait_parity` + `fence_sync_restrict`.

2. **Mix2 (`_Mix2V8Reg5Kernel`)**:
   - Pre-PDL-wait loads ALL 5 K-chunks (320 BF16 = 640 B/row) of `W_up` directly into
     registers via 256-bit `ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32` (ZERO `sU`
     SMEM, ZERO `cp.async`, ZERO `ldmatrix`).
   - 4-column-per-warp layout (`s_lo = r // 4`, `s_hi = s_lo + 2`, `c = r % 4`) keeps all 4
     streams of each column in the same warp, computing the stream mean via ONE
     `shfl.sync.bfly.b32(..., 16)` with:
       * `plain (fp4=False)`: **0 bytes SMEM**, **0 `sync_threads()`**!
       * `fp4 (fp4=True)`: **512 bytes SMEM** (`sMix`), **1 `sync_threads()`**, SM103 native
         `cvt.rn.satfinite.{e4m3x2,e2m1x2}.f32` + coalesced 64-bit `xq` store (bitwise
         identical to `fp4_quantize(mixed, global_scale, 16, False, False)`).

SA Compliance: 100% same-condition (BF16 activations & weights, FP32 MMA accumulation,
exact NVFP4 quantization on rounded BF16 `mixed`, default-OFF behind `HC_LOWM_V8_ENV`).
"""

from __future__ import annotations

import functools
import os
from typing import Optional, Tuple

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

try:
    from cutlass.memory import SmemAllocator as _SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator as _SmemAllocator

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc import (
    qwen4_exp_hc_decode_rows_tc as _fallback_tc,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_decode_rows_tc import (
    _mbar_init_tx,
    _st_async_f32,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_inject_norm import _mapa

#: Default-OFF opt-in environment switch for SM103 ultra-low-M (M <= 8) 256b-v8 HC kernels.
HC_LOWM_V8_ENV = "TRTLLM_QWEN4_EXP_HC_LOWM_V8"

HIDDEN = 2560
HC_COUNT = 4
WIDTH = HIDDEN * HC_COUNT
RANK = 320
MAX_ROWS = 8
_FIRST2_SMEM_FLOOR = 115 * 1024


def hc_lowm_v8_enabled() -> bool:
    """Whether `TRTLLM_QWEN4_EXP_HC_LOWM_V8` is opted in (default OFF)."""
    return os.environ.get(HC_LOWM_V8_ENV, "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


@functools.lru_cache(maxsize=None)
def _is_sm103(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (10, 3)


def first2_plan(rows: int) -> Tuple[int, int, int]:
    """Return `(n_per, smem_floor, maxrregcount)` tuned on GB300 SM103 per row count.

    - `rows == 1`: `n_per=24` (14 clusters = 112 CTAs, `smem_floor=115 KiB`, `maxr=96`) beats the
      1-row CuTe GEMV pair (`decode_first_cute + decode_mix_fp4_cute`) by +88.7 us on 98 sites.
    - `2 <= rows <= 8`: `n_per=32` (11 clusters = 88 CTAs, `smem_floor=0` -> only ~20-34 KiB SMEM,
      `maxr=96`) wins at both M=4 (447 us vs 575 us T2 / 621 us Stock) and M=8 (543 us vs 638 us
      T2 / 709 us Stock) while leaving 64 SMs and >190 KiB SMEM/SM free for PDL overlap.
    """
    if rows == 1:
        return 24, _FIRST2_SMEM_FLOOR, 96
    return 32, 0, 96


def mix2_plan(rows: int, fp4: bool) -> Tuple[int, int, int]:
    """Return `(warps, min_blocks_per_mp, maxrregcount)` tuned on GB300 SM103."""
    return 4, 4, 128


# =============================================================================
# Inline PTX Primitives (SM103 256b-v8, MMA, Native NVFP4, PDL Wait Token)
# =============================================================================


def _asm(
    res, operands, text: str, constraints: str, side_effects: bool = True, *, loc=None, ip=None
):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i32(x, loc=None, ip=None):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _i64(x, loc=None, ip=None):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _f32(x, loc=None, ip=None):
    return Float32(x).ir_value(loc=loc, ip=ip)


def _struct_i32(n: int):
    return llvm.StructType.get_literal([T.i32()] * n)


def _struct_f32(n: int):
    return llvm.StructType.get_literal([T.f32()] * n)


def _unpack_i32(out, n: int, loc=None, ip=None):
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(n))


def _unpack_f32(out, n: int, loc=None, ip=None):
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _smem_addr(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(ptr.toint(loc=loc, ip=ip))


@dsl_user_op
def _gdc_wait(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", True, loc=loc, ip=ip)


@dsl_user_op
def _gdc_wait_token(*, loc=None, ip=None) -> Int32:
    """`griddepcontrol.wait` returning a compiler-opaque 0 token to anchor pure post-wait loads."""
    return Int32(
        _asm(
            T.i32(), [], "griddepcontrol.wait; mov.u32 $0, 0;", "=r,~{memory}", True, loc=loc, ip=ip
        )
    )


@dsl_user_op
def _gdc_launch_dependents(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", True, loc=loc, ip=ip)


@dsl_user_op
def _ld_v8_evict(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(8),
        [_i64(addr, loc, ip)],
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 8, loc, ip)


@dsl_user_op
def _ld_v8_ca(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(8),
        [_i64(addr, loc, ip)],
        "ld.global.ca.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 8, loc, ip)


@dsl_user_op
def _ld_v2_nc(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(2),
        [_i64(addr, loc, ip)],
        "ld.global.nc.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 2, loc, ip)


@dsl_user_op
def _ld_v2_ca_after_wait(addr: Int64, dep_token: Int32, *, loc=None, ip=None):
    """64-bit L1-cached load anchored to `_gdc_wait_token()` (never hoisted, fully batchable)."""
    out = _asm(
        _struct_i32(2),
        [_i64(addr, loc, ip), _i32(dep_token, loc, ip)],
        "{ .reg .u64 p; cvt.u64.u32 p, $3; add.u64 p, $2, p; ld.global.ca.v2.b32 {$0, $1}, [p]; }",
        "=r,=r,l,r",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 2, loc, ip)


@dsl_user_op
def _ld_bf16_ca_after_wait(addr: Int64, dep_token: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip), _i32(dep_token, loc, ip)],
            "{ .reg .u64 p; .reg .u16 h; .reg .u32 u; cvt.u64.u32 p, $2; add.u64 p, $1, p; "
            "ld.global.ca.u16 h, [p]; cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,l,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_bf16_nc_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip)],
            "{ .reg .u16 h; .reg .u32 u; ld.global.nc.u16 h, [$1]; "
            "cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,l",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_bf16_ca_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip)],
            "{ .reg .u16 h; .reg .u32 u; ld.global.ca.u16 h, [$1]; "
            "cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_f32_ca(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip)],
            "ld.global.ca.f32 $0, [$1];",
            "=f,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_f32_nc(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_i32_ca(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "ld.global.ca.s32 $0, [$1];",
            "=r,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _unpack_bf16x2(w: Int32, *, loc=None, ip=None):
    out = _asm(
        _struct_f32(2),
        [_i32(w, loc, ip)],
        "{ .reg .u32 lo, hi; shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; "
        "mov.b32 $0, lo; mov.b32 $1, hi; }",
        "=f,=f,r",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_f32(out, 2, loc, ip)


@dsl_user_op
def _pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_f32(hi, loc, ip), _f32(lo, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_bf16_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _f32(val, loc, ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.u16 [$0], h; }",
        "l,f,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _f32(val, loc, ip)],
        "st.global.f32 [$0], $1;",
        "l,f,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v2_u32(addr: Int64, a: Int32, b: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_u8(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(val, loc, ip)],
        "{ .reg .u8 b; cvt.u8.u32 b, $1; st.global.u8 [$0], b; }",
        "l,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_u64(addr: Int64, lo: Int32, hi: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(lo, loc, ip), _i32(hi, loc, ip)],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_v2_u32(addr: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)],
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_u32(addr: Int32, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(4),
        [_i32(addr, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 4, loc, ip)


@dsl_user_op
def _st_shared_v4_f32(
    addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [
            _i32(addr, loc, ip),
            _f32(a, loc, ip),
            _f32(b, loc, ip),
            _f32(c, loc, ip),
            _f32(d, loc, ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_f32(addr: Int32, *, loc=None, ip=None):
    out = _asm(
        _struct_f32(4),
        [_i32(addr, loc, ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack_f32(out, 4, loc, ip)


@dsl_user_op
def _st_shared_f32(addr: Int32, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _f32(val, loc, ip)],
        "st.shared.f32 [$0], $1;",
        "r,f,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(), [_i32(addr, loc, ip)], "ld.shared.f32 $0, [$1];", "=f,r", True, loc=loc, ip=ip
        )
    )


@dsl_user_op
def _st_shared_i32(addr: Int32, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(val, loc, ip)],
        "st.shared.u32 [$0], $1;",
        "r,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_i32(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(), [_i32(addr, loc, ip)], "ld.shared.u32 $0, [$1];", "=r,r", True, loc=loc, ip=ip
        )
    )


@dsl_user_op
def _st_shared_bf16_f32(addr: Int32, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _f32(val, loc, ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.shared.u16 [$0], h; }",
        "r,f,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_bf16_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i32(addr, loc, ip)],
            "{ .reg .u16 h; .reg .u32 u; ld.shared.u16 h, [$1]; "
            "cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,r",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mma_bf16_m16n8k16(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    out = _asm(
        _struct_f32(4),
        [_i32(v, loc, ip) for v in (a0, a1, a2, a3, b0, b1)]
        + [_f32(v, loc, ip) for v in (c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_f32(out, 4, loc, ip)


@dsl_user_op
def _shfl_bfly_f32(val: Float32, offset: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(val, loc, ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_down_f32(val: Float32, offset: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(val, loc, ip)],
            f"shfl.sync.down.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_down_i32(val: Int32, offset: int, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(val, loc, ip)],
            f"shfl.sync.down.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_max16_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(val, loc, ip)],
            "{\n\t.reg .f32 v, y;\n\tmov.f32 v, $1;\n\t"
            "shfl.sync.bfly.b32 y, v, 8, 0x1f, 0xffffffff; max.f32 v, v, y;\n\t"
            "shfl.sync.bfly.b32 y, v, 4, 0x1f, 0xffffffff; max.f32 v, v, y;\n\t"
            "shfl.sync.bfly.b32 y, v, 2, 0x1f, 0xffffffff; max.f32 v, v, y;\n\t"
            "shfl.sync.bfly.b32 y, v, 1, 0x1f, 0xffffffff; max.f32 v, v, y;\n\t"
            "mov.f32 $0, v;\n\t}",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_sum32_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(val, loc, ip)],
            "{\n\t.reg .f32 v, y;\n\tmov.f32 v, $1;\n\t"
            "shfl.sync.bfly.b32 y, v, 16, 0x1f, 0xffffffff; add.f32 v, v, y;\n\t"
            "shfl.sync.bfly.b32 y, v, 8, 0x1f, 0xffffffff; add.f32 v, v, y;\n\t"
            "shfl.sync.bfly.b32 y, v, 4, 0x1f, 0xffffffff; add.f32 v, v, y;\n\t"
            "shfl.sync.bfly.b32 y, v, 2, 0x1f, 0xffffffff; add.f32 v, v, y;\n\t"
            "shfl.sync.bfly.b32 y, v, 1, 0x1f, 0xffffffff; add.f32 v, v, y;\n\t"
            "mov.f32 $0, v;\n\t}",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_ge0_f32(cond_i32: Int32, val_true: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i32(cond_i32, loc, ip), _f32(val_true, loc, ip)],
            "{ .reg .pred p; setp.ge.s32 p, $1, 0; selp.f32 $0, $2, 0f00000000, p; }",
            "=f,r,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fast_sigmoid(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(x, loc, ip)],
            "{ .reg .f32 t; mul.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
            "add.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_e2m1x2_f32(hi: Float32, lo: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_f32(hi, loc, ip), _f32(lo, loc, ip)],
            "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, $1, $2; cvt.u32.u8 $0, q; }",
            "=r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3_scale(amax: Float32, gs: Float32, rcp6: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_f32(amax, loc, ip), _f32(gs, loc, ip), _f32(rcp6, loc, ip)],
            "{ .reg .f32 t; .reg .b16 h; mul.rn.f32 t, $1, $3; mul.rn.f32 t, $2, t; "
            "cvt.rn.satfinite.e4m3x2.f32 h, 0f00000000, t; cvt.u32.u16 $0, h; }",
            "=r,f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e2m1_out_scale(sf: Int32, rcp_gs: Float32, amax: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i32(sf, loc, ip), _f32(rcp_gs, loc, ip), _f32(amax, loc, ip)],
            "{ .reg .b16 h, lo, hi; .reg .b32 f2; .reg .f32 s, t; .reg .pred p; "
            "cvt.u16.u32 h, $1; cvt.rn.f16x2.e4m3x2 f2, h; mov.b32 {lo, hi}, f2; "
            "cvt.f32.f16 s, lo; mul.rn.f32 t, s, $2; rcp.approx.ftz.f32 t, t; "
            "setp.neu.f32 p, $3, 0f00000000; selp.f32 $0, t, 0f00000000, p; }",
            "=f,r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


# =============================================================================
# Kernel 1: _First2ClusterV8Direct (256b-v8 Reg-Preload + Direct Reg->DSMEM)
# =============================================================================


class _First2ClusterV8Direct:
    """First half of an ultra-low-M (1 <= M <= 8) hyper-connection site on SM103."""

    def __init__(
        self,
        *,
        rows: int,
        n_cols: int,
        n_per: int = 24,
        inject: bool = True,
        combine: bool = False,
        topk: int = 0,
        pdl: bool = True,
        early_launch: bool = True,
        smem_floor: int = _FIRST2_SMEM_FLOOR,
    ):
        assert 1 <= rows <= MAX_ROWS
        assert n_per in (16, 24, 32)
        self.kh = 2
        self.cl = 8
        self.k_cta = HIDDEN // 2  # 1280
        self.warps = 10
        self.threads = 320
        self.ch_w = (self.k_cta // 64) // self.warps  # 2
        self.rows = rows
        self.n_cols = n_cols
        self.n_per = n_per
        self.n_tiles = (n_cols + n_per - 1) // n_per
        self.has_sub2 = n_per >= 24
        self.has_hi2 = n_per == 32
        self.inject = inject
        self.combine = combine
        self.topk = topk
        self.pdl = pdl
        self.early_launch = early_launch
        self.smem_floor = smem_floor
        self.ld_y = self.k_cta + 16
        self.rld = n_per + 4

    def smem_bytes(self) -> int:
        def r128(x):
            return -(-x // 128) * 128

        sy = r128(self.rows * self.ld_y * 2)
        n_sred = 2 if self.has_sub2 else 1
        sred = r128(n_sred * self.warps * 32 * 4 * 4)
        sss = r128(self.warps * 8 * 4)
        sdsmem = r128(self.cl * self.rld * 4)
        stop = (2 * r128(self.rows * self.topk * 4)) if self.topk > 0 else 0
        return max(sy + sred + sss + sdsmem + stop + 256, self.smem_floor)

    @cute.jit
    def __call__(
        self,
        hc_ptr: Int64,
        hc_stride: Int32,
        blk_ptr: Int64,
        blk_stride: Int32,
        inj_ptr: Int64,
        sh_ptr: Int64,
        gate_ptr: Int64,
        gate_stride: Int32,
        topw_ptr: Int64,
        topr_ptr: Int64,
        norm_ptr: Int64,
        w_ptr: Int64,
        hc_out_ptr: Int64,
        low_ptr: Int64,
        inj_out_ptr: Int64,
        rstd_ptr: Int64,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(
            hc_ptr,
            hc_stride,
            blk_ptr,
            blk_stride,
            inj_ptr,
            sh_ptr,
            gate_ptr,
            gate_stride,
            topw_ptr,
            topr_ptr,
            norm_ptr,
            w_ptr,
            hc_out_ptr,
            low_ptr,
            inj_out_ptr,
            rstd_ptr,
            eps,
        ).launch(
            grid=[self.kh, HC_COUNT, self.n_tiles],
            block=[self.threads, 1, 1],
            cluster=[self.kh, HC_COUNT, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        hc_ptr: Int64,
        hc_stride: Int32,
        blk_ptr: Int64,
        blk_stride: Int32,
        inj_ptr: Int64,
        sh_ptr: Int64,
        gate_ptr: Int64,
        gate_stride: Int32,
        topw_ptr: Int64,
        topr_ptr: Int64,
        norm_ptr: Int64,
        w_ptr: Int64,
        hc_out_ptr: Int64,
        low_ptr: Int64,
        inj_out_ptr: Int64,
        rstd_ptr: Int64,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        kh_i, s, n_tile = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        r = lane // 4
        q = lane % 4

        M: cutlass.Constexpr = self.rows
        NCOLS: cutlass.Constexpr = self.n_cols
        KH: cutlass.Constexpr = self.kh
        CL: cutlass.Constexpr = self.cl
        K_CTA: cutlass.Constexpr = self.k_cta
        LD_Y: cutlass.Constexpr = self.ld_y
        WARPS: cutlass.Constexpr = self.warps
        THREADS: cutlass.Constexpr = self.threads
        CH_W: cutlass.Constexpr = self.ch_w
        NPER: cutlass.Constexpr = self.n_per
        HAS_SUB2: cutlass.Constexpr = self.has_sub2
        HAS_HI2: cutlass.Constexpr = self.has_hi2
        RLD: cutlass.Constexpr = self.rld
        TOPK: cutlass.Constexpr = self.topk

        me = kh_i + Int32(KH) * s
        k0 = kh_i * Int32(K_CTA)
        col0 = s * Int32(HIDDEN) + k0
        n0 = n_tile * Int32(NPER)
        c_start = warp * Int32(CH_W)

        smem = _SmemAllocator()
        s_y = smem.allocate_tensor(Int32, cute.make_layout((M * LD_Y // 2,)), byte_alignment=128)
        sy_base = _smem_addr(s_y.iterator)
        n_sred: cutlass.Constexpr = 2 if HAS_SUB2 else 1
        s_red = smem.allocate_tensor(
            Float32, cute.make_layout((n_sred * WARPS * 32 * 4,)), byte_alignment=128
        )
        sred_base = _smem_addr(s_red.iterator)
        s_ss = smem.allocate_tensor(Float32, cute.make_layout((WARPS * 8,)), byte_alignment=128)
        sss_base = _smem_addr(s_ss.iterator)
        s_dsmem = smem.allocate_tensor(Float32, cute.make_layout((CL * RLD,)), byte_alignment=128)
        sdsmem_base = _smem_addr(s_dsmem.iterator)
        s_bar = smem.allocate_tensor(Int64, cute.make_layout((1,)), byte_alignment=8)
        rbar = _smem_addr(s_bar.iterator)
        rbar_ptr = s_bar.iterator
        if const_expr(TOPK > 0):
            s_topr = smem.allocate_tensor(Int32, cute.make_layout((M * TOPK,)), byte_alignment=128)
            stopr_base = _smem_addr(s_topr.iterator)
            s_topw = smem.allocate_tensor(
                Float32, cute.make_layout((M * TOPK,)), byte_alignment=128
            )
            stopw_base = _smem_addr(s_topw.iterator)

        r_cnt = Int32(0)
        if me < Int32(M):
            r_cnt = Int32(1)
        if tidx == Int32(0):
            _mbar_init_tx(rbar, r_cnt * Int32(CL * (NPER + 1) * 4))
        cute.arch.cluster_arrive()

        # 1. Pre-PDL-wait: ONLY static weights (`w_ptr`, `norm_ptr`). Zero activations touched!
        k_byte = Int64((col0 + c_start * Int32(64) + q * Int32(16)) * Int32(2))
        row0_lo = cutlass.min(n0 + r, Int32(NCOLS - 1))
        row0_hi = cutlass.min(n0 + r + Int32(8), Int32(NCOLS - 1))
        p0_lo = w_ptr + Int64(row0_lo) * Int64(WIDTH * 2) + k_byte
        p0_hi = w_ptr + Int64(row0_hi) * Int64(WIDTH * 2) + k_byte
        w0_l = []
        w0_h = []
        for ci in cutlass.range_constexpr(CH_W):
            w0_l.append(_ld_v8_evict(p0_lo + Int64(ci * 128)))
            w0_h.append(_ld_v8_evict(p0_hi + Int64(ci * 128)))
        w1_l = []
        w1_h = []
        if const_expr(HAS_SUB2):
            row1_lo = cutlass.min(n0 + Int32(16) + r, Int32(NCOLS - 1))
            p1_lo = w_ptr + Int64(row1_lo) * Int64(WIDTH * 2) + k_byte
            for ci in cutlass.range_constexpr(CH_W):
                w1_l.append(_ld_v8_evict(p1_lo + Int64(ci * 128)))
            if const_expr(HAS_HI2):
                row1_hi = cutlass.min(n0 + Int32(24) + r, Int32(NCOLS - 1))
                p1_hi = w_ptr + Int64(row1_hi) * Int64(WIDTH * 2) + k_byte
                for ci in cutlass.range_constexpr(CH_W):
                    w1_h.append(_ld_v8_evict(p1_hi + Int64(ci * 128)))

        k_off = tidx * Int32(4)
        nw_w0, nw_w1 = _ld_v2_nc(norm_ptr + Int64((col0 + k_off) * Int32(2)))
        n0f, n1f = _unpack_bf16x2(nw_w0)
        n2f, n3f = _unpack_bf16x2(nw_w1)
        nw0 = Float32(1.0) + n0f
        nw1 = Float32(1.0) + n1f
        nw2 = Float32(1.0) + n2f
        nw3 = Float32(1.0) + n3f

        dep = Int32(0)
        if const_expr(self.pdl):
            if const_expr(self.early_launch):
                _gdc_launch_dependents()
            dep = _gdc_wait_token()

        # 2. Post-wait: batched all-M L2 activation loads + inject/combine/fold + ss + y -> sY
        if const_expr(TOPK > 0):
            n_top: cutlass.Constexpr = M * TOPK
            for ti in cutlass.range_constexpr(-(-n_top // THREADS)):
                ci = tidx + Int32(ti * THREADS)
                if ci < Int32(n_top):
                    _st_shared_i32(
                        stopr_base + ci * Int32(4), _ld_i32_ca(topr_ptr + Int64(ci * Int32(4)))
                    )
                    _st_shared_f32(
                        stopw_base + ci * Int32(4), _ld_bf16_ca_f32(topw_ptr + Int64(ci * Int32(2)))
                    )
            cute.arch.sync_threads()

        stopr_b = stopr_base if const_expr(TOPK > 0) else Int32(0)
        stopw_b = stopw_base if const_expr(TOPK > 0) else Int32(0)

        grp: cutlass.Constexpr = 4 if TOPK > 0 else M
        ss_local = []
        for mb in cutlass.range_constexpr(0, M, grp):
            gn: cutlass.Constexpr = min(grp, M - mb)
            hc_loads = []
            blk_loads = []
            sh_loads = []
            inj_loads = []
            gate_loads = []
            for gi in cutlass.range_constexpr(gn):
                m_i: cutlass.Constexpr = mb + gi
                hc_loads.append(
                    _ld_v2_ca_after_wait(
                        hc_ptr + Int64(Int32(m_i) * hc_stride + col0 + k_off) * Int64(2), dep
                    )
                )
                if const_expr(self.inject):
                    inj_loads.append(
                        _ld_bf16_ca_after_wait(
                            inj_ptr + Int64((Int32(m_i * 4) + s) * Int32(2)), dep
                        )
                    )
                    if const_expr(TOPK == 0):
                        blk_loads.append(
                            _ld_v2_ca_after_wait(
                                blk_ptr + Int64(Int32(m_i) * blk_stride + k0 + k_off) * Int64(2),
                                dep,
                            )
                        )
                    if const_expr(self.combine):
                        sh_loads.append(
                            _ld_v2_ca_after_wait(
                                sh_ptr + Int64(Int32(m_i * HIDDEN) + k0 + k_off) * Int64(2),
                                dep,
                            )
                        )
                        gate_loads.append(
                            _ld_bf16_ca_after_wait(
                                gate_ptr + Int64(Int32(m_i) * gate_stride) * Int64(2), dep
                            )
                        )

            for gi in cutlass.range_constexpr(gn):
                m_i: cutlass.Constexpr = mb + gi
                xw0, xw1 = hc_loads[gi]
                x0, x1 = _unpack_bf16x2(xw0)
                x2, x3 = _unpack_bf16x2(xw1)
                if const_expr(self.inject):
                    if const_expr(TOPK > 0):
                        b0 = Float32(0.0)
                        b1 = Float32(0.0)
                        b2 = Float32(0.0)
                        b3 = Float32(0.0)
                        for tk in cutlass.range_constexpr(TOPK):
                            tr = _ld_shared_i32(stopr_b + Int32((m_i * TOPK + tk) * 4))
                            if tr >= Int32(0):
                                tw = _ld_shared_f32(stopw_b + Int32((m_i * TOPK + tk) * 4))
                                fw0, fw1 = _ld_v2_ca_after_wait(
                                    blk_ptr + Int64(tr * blk_stride + k0 + k_off) * Int64(2),
                                    dep,
                                )
                                f0, f1 = _unpack_bf16x2(fw0)
                                f2, f3 = _unpack_bf16x2(fw1)
                                b0 = cute.math.fma(f0, tw, b0)
                                b1 = cute.math.fma(f1, tw, b1)
                                b2 = cute.math.fma(f2, tw, b2)
                                b3 = cute.math.fma(f3, tw, b3)
                        b0, b1 = _unpack_bf16x2(_pack_bf16x2(b0, b1))
                        b2, b3 = _unpack_bf16x2(_pack_bf16x2(b2, b3))
                    else:
                        bw0, bw1 = blk_loads[gi]
                        b0, b1 = _unpack_bf16x2(bw0)
                        b2, b3 = _unpack_bf16x2(bw1)

                    if const_expr(self.combine):
                        sw0, sw1 = sh_loads[gi]
                        s0, s1 = _unpack_bf16x2(sw0)
                        s2, s3 = _unpack_bf16x2(sw1)
                        sg = Float32(1.0) / (Float32(1.0) + cute.math.exp(-gate_loads[gi]))
                        b0, b1 = _unpack_bf16x2(
                            _pack_bf16x2(cute.math.fma(sg, s0, b0), cute.math.fma(sg, s1, b1))
                        )
                        b2, b3 = _unpack_bf16x2(
                            _pack_bf16x2(cute.math.fma(sg, s2, b2), cute.math.fma(sg, s3, b3))
                        )

                    ig = inj_loads[gi]
                    ow0 = _pack_bf16x2(cute.math.fma(b0, ig, x0), cute.math.fma(b1, ig, x1))
                    ow1 = _pack_bf16x2(cute.math.fma(b2, ig, x2), cute.math.fma(b3, ig, x3))
                    if n_tile == Int32(0):
                        _st_global_v2_u32(
                            hc_out_ptr + Int64(Int32(m_i * WIDTH) + col0 + k_off) * Int64(2),
                            ow0,
                            ow1,
                        )
                    x0, x1 = _unpack_bf16x2(ow0)
                    x2, x3 = _unpack_bf16x2(ow1)

                ss_local.append(
                    cute.math.fma(x3, x3, cute.math.fma(x2, x2, cute.math.fma(x1, x1, x0 * x0)))
                )
                yw0 = _pack_bf16x2(x0 * nw0, x1 * nw1)
                yw1 = _pack_bf16x2(x2 * nw2, x3 * nw3)
                _st_shared_v2_u32(sy_base + Int32(m_i * LD_Y * 2) + k_off * Int32(2), yw0, yw1)

        for m_i in cutlass.range_constexpr(M):
            ws = _warp_sum32_f32(ss_local[m_i])
            if lane == Int32(0):
                _st_shared_f32(sss_base + (warp * Int32(8) + Int32(m_i)) * Int32(4), ws)
        cute.arch.sync_threads()

        # 3. Zero-DRAM-latency register-direct mma.m16n8k16
        m_clamp = cutlass.min(r, Int32(M - 1))
        y_base = (
            sy_base + m_clamp * Int32(LD_Y * 2) + (c_start * Int32(64) + q * Int32(16)) * Int32(2)
        )
        c0 = Float32(0.0)
        c1 = Float32(0.0)
        c2 = Float32(0.0)
        c3 = Float32(0.0)
        d0 = Float32(0.0)
        d1 = Float32(0.0)
        d2 = Float32(0.0)
        d3 = Float32(0.0)
        for ci in cutlass.range_constexpr(CH_W):
            y0, y1, y2, y3 = _ld_shared_v4_u32(y_base + Int32(ci * 128))
            y4, y5, y6, y7 = _ld_shared_v4_u32(y_base + Int32(ci * 128 + 16))
            wl = w0_l[ci]
            wh = w0_h[ci]
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl[0], wh[0], wl[1], wh[1], y0, y1, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl[2], wh[2], wl[3], wh[3], y2, y3, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl[4], wh[4], wl[5], wh[5], y4, y5, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl[6], wh[6], wl[7], wh[7], y6, y7, c0, c1, c2, c3)
            if const_expr(HAS_SUB2):
                wl1 = w1_l[ci]
                wh1 = w1_h[ci] if const_expr(HAS_HI2) else wl1
                d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                    wl1[0], wh1[0], wl1[1], wh1[1], y0, y1, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                    wl1[2], wh1[2], wl1[3], wh1[3], y2, y3, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                    wl1[4], wh1[4], wl1[5], wh1[5], y4, y5, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_bf16_m16n8k16(
                    wl1[6], wh1[6], wl1[7], wh1[7], y6, y7, d0, d1, d2, d3
                )

        _st_shared_v4_f32(sred_base + (warp * Int32(32) + lane) * Int32(16), c0, c1, c2, c3)
        if const_expr(HAS_SUB2):
            _st_shared_v4_f32(
                sred_base + ((Int32(WARPS) + warp) * Int32(32) + lane) * Int32(16), d0, d1, d2, d3
            )
        cute.arch.sync_threads()
        cute.arch.cluster_wait()

        # 4. Direct register-to-DSMEM push (ZERO sAcc, ZERO 3rd sync_threads) + cluster acquire
        if warp == Int32(0):
            self._push_subtile0_direct(me, lane, r, q, sred_base, sss_base, sdsmem_base, rbar)
        if const_expr(HAS_SUB2):
            if warp == Int32(1):
                self._push_subtile1_direct(me, lane, r, q, sred_base, sdsmem_base, rbar)

        while not prims.mbarrier_try_wait_parity(
            rbar_ptr, 0, scope=prims.MBarrierScope.CLUSTER, order=prims.MemOrder.RELAXED
        ):
            pass
        prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)

        # 5. Rank me (< M) writes row `me` of low, inject_out, and rstd
        if me < Int32(M):
            if tidx < Int32(NPER):
                self._finish_col(tidx, me, n0, sdsmem_base, low_ptr, inj_out_ptr, eps)
            if n_tile == Int32(0) and tidx < Int32(4):
                self._finish_rstd(tidx, me, sdsmem_base, rstd_ptr, eps)

    @cute.jit
    def _push_subtile0_direct(self, me, lane, r, q, sred_base, sss_base, sdsmem_base, rbar):
        M: cutlass.Constexpr = self.rows
        WARPS: cutlass.Constexpr = self.warps
        RLD: cutlass.Constexpr = self.rld
        a0, a1, a2, a3 = _ld_shared_v4_f32(sred_base + lane * Int32(16))
        for w_i in cutlass.range_constexpr(1, WARPS):
            u0, u1, u2, u3 = _ld_shared_v4_f32(sred_base + (Int32(w_i * 32) + lane) * Int32(16))
            a0 = a0 + u0
            a1 = a1 + u1
            a2 = a2 + u2
            a3 = a3 + u3
        m0 = q * Int32(2)
        m1 = m0 + Int32(1)
        base_me = sdsmem_base + me * Int32(RLD * 4)
        if m0 < Int32(M):
            _st_async_f32(_mapa(base_me + r * Int32(4), m0), a0, _mapa(rbar, m0))
            _st_async_f32(_mapa(base_me + (r + Int32(8)) * Int32(4), m0), a2, _mapa(rbar, m0))
        if m1 < Int32(M):
            _st_async_f32(_mapa(base_me + r * Int32(4), m1), a1, _mapa(rbar, m1))
            _st_async_f32(_mapa(base_me + (r + Int32(8)) * Int32(4), m1), a3, _mapa(rbar, m1))
        if lane < Int32(M):
            self._push_ss_direct(lane, sss_base, base_me, rbar)

    @cute.jit
    def _push_ss_direct(self, lane, sss_base, base_me, rbar):
        WARPS: cutlass.Constexpr = self.warps
        NPER: cutlass.Constexpr = self.n_per
        ss_tot = Float32(0.0)
        for w_i in cutlass.range_constexpr(WARPS):
            ss_tot = ss_tot + _ld_shared_f32(sss_base + (Int32(w_i * 8) + lane) * Int32(4))
        _st_async_f32(_mapa(base_me + Int32(NPER * 4), lane), ss_tot, _mapa(rbar, lane))

    @cute.jit
    def _push_subtile1_direct(self, me, lane, r, q, sred_base, sdsmem_base, rbar):
        M: cutlass.Constexpr = self.rows
        WARPS: cutlass.Constexpr = self.warps
        RLD: cutlass.Constexpr = self.rld
        HAS_HI2: cutlass.Constexpr = self.has_hi2
        base_s = sred_base + Int32(WARPS * 32 * 16)
        a0, a1, a2, a3 = _ld_shared_v4_f32(base_s + lane * Int32(16))
        for w_i in cutlass.range_constexpr(1, WARPS):
            u0, u1, u2, u3 = _ld_shared_v4_f32(base_s + (Int32(w_i * 32) + lane) * Int32(16))
            a0 = a0 + u0
            a1 = a1 + u1
            a2 = a2 + u2
            a3 = a3 + u3
        m0 = q * Int32(2)
        m1 = m0 + Int32(1)
        base_me = sdsmem_base + me * Int32(RLD * 4)
        if m0 < Int32(M):
            _st_async_f32(_mapa(base_me + (r + Int32(16)) * Int32(4), m0), a0, _mapa(rbar, m0))
            if const_expr(HAS_HI2):
                _st_async_f32(_mapa(base_me + (r + Int32(24)) * Int32(4), m0), a2, _mapa(rbar, m0))
        if m1 < Int32(M):
            _st_async_f32(_mapa(base_me + (r + Int32(16)) * Int32(4), m1), a1, _mapa(rbar, m1))
            if const_expr(HAS_HI2):
                _st_async_f32(_mapa(base_me + (r + Int32(24)) * Int32(4), m1), a3, _mapa(rbar, m1))

    @cute.jit
    def _finish_col(self, nn, rm, n0, sdsmem_base, low_ptr, inj_out_ptr, eps):
        NCOLS: cutlass.Constexpr = self.n_cols
        col = n0 + nn
        if col < Int32(NCOLS):
            self._finish_col_inner(nn, rm, col, sdsmem_base, low_ptr, inj_out_ptr, eps)

    @cute.jit
    def _finish_col_inner(self, nn, rm, col, sdsmem_base, low_ptr, inj_out_ptr, eps):
        NPER: cutlass.Constexpr = self.n_per
        RLD: cutlass.Constexpr = self.rld
        z = Float32(0.0)
        for st in cutlass.range_constexpr(4):
            ss_s = _ld_shared_f32(sdsmem_base + Int32((2 * st * RLD + NPER) * 4)) + _ld_shared_f32(
                sdsmem_base + Int32(((2 * st + 1) * RLD + NPER) * 4)
            )
            ps = _ld_shared_f32(
                sdsmem_base + (Int32(2 * st * RLD) + nn) * Int32(4)
            ) + _ld_shared_f32(sdsmem_base + (Int32((2 * st + 1) * RLD) + nn) * Int32(4))
            rs = cute.math.rsqrt(ss_s * Float32(1.0 / HIDDEN) + eps)
            z = cute.math.fma(ps, rs, z)
        z = z * Float32(0.25)
        sig = Float32(1.0) / (Float32(1.0) + cute.math.exp(-z))
        if col < Int32(RANK):
            _st_global_bf16_f32(low_ptr + Int64(rm * Int32(RANK) + col) * Int64(2), z * sig)
        else:
            _st_global_bf16_f32(
                inj_out_ptr + Int64(rm * Int32(4) + (col - Int32(RANK))) * Int64(2),
                Float32(2.0) * sig,
            )

    @cute.jit
    def _finish_rstd(self, st, rm, sdsmem_base, rstd_ptr, eps):
        NPER: cutlass.Constexpr = self.n_per
        RLD: cutlass.Constexpr = self.rld
        ss_s = _ld_shared_f32(
            sdsmem_base + ((Int32(2) * st) * Int32(RLD) + Int32(NPER)) * Int32(4)
        ) + _ld_shared_f32(
            sdsmem_base + ((Int32(2) * st + Int32(1)) * Int32(RLD) + Int32(NPER)) * Int32(4)
        )
        _st_global_f32(
            rstd_ptr + Int64(rm * Int32(4) + st) * Int64(4),
            cute.math.rsqrt(ss_s * Float32(1.0 / HIDDEN) + eps),
        )


# =============================================================================
# Kernel 2: _Mix2V8Reg5Kernel (All-5-Chunk 256b-v8 Reg-Preload + In-Warp Mean)
# =============================================================================


class _Mix2V8Reg5Kernel:
    """Second half of an ultra-low-M (1 <= M <= 8) hyper-connection site on SM103."""

    def __init__(
        self,
        *,
        rows: int,
        fp4: bool,
        pdl: bool,
        warps: int = 4,
        early_launch: bool = True,
        min_bpmp: int = 4,
    ):
        assert 1 <= rows <= MAX_ROWS
        assert warps in (2, 4)
        assert (not fp4) or (warps == 4)
        self.rows = rows
        self.fp4 = fp4
        self.pdl = pdl
        self.warps = warps
        self.threads = warps * 32
        self.cols_per_cta = warps * 4
        self.grid = HIDDEN // self.cols_per_cta
        self.early_launch = early_launch
        self.min_bpmp = min_bpmp

    def smem_bytes(self) -> int:
        return 512 if self.fp4 else 0

    @cute.jit
    def __call__(
        self,
        low_ptr: Int64,
        rstd_ptr: Int64,
        up_ptr: Int64,
        hc_ptr: Int64,
        hc_stride: Int32,
        norm_ptr: Int64,
        gs_ptr: Int64,
        mixed_ptr: Int64,
        xq_ptr: Int64,
        xsf_ptr: Int64,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(
            low_ptr,
            rstd_ptr,
            up_ptr,
            hc_ptr,
            hc_stride,
            norm_ptr,
            gs_ptr,
            mixed_ptr,
            xq_ptr,
            xsf_ptr,
        ).launch(
            grid=[self.grid, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=self.min_bpmp,
        )

    @cute.kernel
    def kernel(
        self,
        low_ptr: Int64,
        rstd_ptr: Int64,
        up_ptr: Int64,
        hc_ptr: Int64,
        hc_stride: Int32,
        norm_ptr: Int64,
        gs_ptr: Int64,
        mixed_ptr: Int64,
        xq_ptr: Int64,
        xsf_ptr: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        r = lane // 4
        q = lane % 4
        s_lo = r // 4
        s_hi = s_lo + Int32(2)
        c = r % 4

        M: cutlass.Constexpr = self.rows
        COLS_CTA: cutlass.Constexpr = self.cols_per_cta

        if const_expr(self.fp4):
            smem = _SmemAllocator()
            s_mix = smem.allocate_tensor(Int32, cute.make_layout((128,)), byte_alignment=128)
            smix_base = _smem_addr(s_mix.iterator)

        cta_col0 = bidx * Int32(COLS_CTA)
        col = cta_col0 + warp * Int32(4) + c
        row_lo = s_lo * Int32(HIDDEN) + col
        row_hi = s_hi * Int32(HIDDEN) + col

        # 1. Pre-PDL-wait: ONLY static weights (`up_ptr`, `norm_ptr`, `gs_ptr`). Zero activations!
        p_lo = up_ptr + Int64(row_lo) * Int64(RANK * 2) + Int64(q * 32)
        p_hi = up_ptr + Int64(row_hi) * Int64(RANK * 2) + Int64(q * 32)
        w0_l = _ld_v8_evict(p_lo)
        w0_h = _ld_v8_evict(p_hi)
        w1_l = _ld_v8_evict(p_lo + Int64(128))
        w1_h = _ld_v8_evict(p_hi + Int64(128))
        w2_l = _ld_v8_evict(p_lo + Int64(256))
        w2_h = _ld_v8_evict(p_hi + Int64(256))
        w3_l = _ld_v8_evict(p_lo + Int64(384))
        w3_h = _ld_v8_evict(p_hi + Int64(384))
        w4_l = _ld_v8_evict(p_lo + Int64(512))
        w4_h = _ld_v8_evict(p_hi + Int64(512))

        gam_lo = Float32(1.0) + _ld_bf16_nc_f32(norm_ptr + Int64(row_lo * Int32(2)))
        gam_hi = Float32(1.0) + _ld_bf16_nc_f32(norm_ptr + Int64(row_hi * Int32(2)))
        gs = Float32(0.0)
        rcp_gs = Float32(0.0)
        rcp6 = Float32(0.0)
        if const_expr(self.fp4):
            gs = _ld_f32_nc(gs_ptr)
            rcp_gs = cute.arch.rcp_approx(gs)
            rcp6 = cute.arch.rcp_approx(Float32(6.0))

        if const_expr(self.pdl):
            if const_expr(self.early_launch):
                _gdc_launch_dependents()
            _gdc_wait()

        # 2. Post-wait: L1-cached `low`, `rstd`, `hc_out` + 20 register-direct MMAs
        m_clamp = cutlass.min(r, Int32(M - 1))
        x_lane = low_ptr + Int64(m_clamp) * Int64(RANK * 2) + Int64(q * 32)
        m0 = q * Int32(2)
        m1 = m0 + Int32(1)
        m0_c = cutlass.min(m0, Int32(M - 1))
        m1_c = cutlass.min(m1, Int32(M - 1))

        rs_lo_0 = _ld_f32_ca(rstd_ptr + Int64((m0_c * Int32(4) + s_lo) * Int32(4)))
        rs_hi_0 = _ld_f32_ca(rstd_ptr + Int64((m0_c * Int32(4) + s_hi) * Int32(4)))
        x_lo_0 = _ld_bf16_ca_f32(hc_ptr + Int64(m0_c * hc_stride + row_lo) * Int64(2))
        x_hi_0 = _ld_bf16_ca_f32(hc_ptr + Int64(m0_c * hc_stride + row_hi) * Int64(2))
        rs_lo_1 = Float32(0.0)
        rs_hi_1 = Float32(0.0)
        x_lo_1 = Float32(0.0)
        x_hi_1 = Float32(0.0)
        if const_expr(M > 1):
            rs_lo_1 = _ld_f32_ca(rstd_ptr + Int64((m1_c * Int32(4) + s_lo) * Int32(4)))
            rs_hi_1 = _ld_f32_ca(rstd_ptr + Int64((m1_c * Int32(4) + s_hi) * Int32(4)))
            x_lo_1 = _ld_bf16_ca_f32(hc_ptr + Int64(m1_c * hc_stride + row_lo) * Int64(2))
            x_hi_1 = _ld_bf16_ca_f32(hc_ptr + Int64(m1_c * hc_stride + row_hi) * Int64(2))

        c0 = Float32(0.0)
        c1 = Float32(0.0)
        c2 = Float32(0.0)
        c3 = Float32(0.0)
        w_all_l = (w0_l, w1_l, w2_l, w3_l, w4_l)
        w_all_h = (w0_h, w1_h, w2_h, w3_h, w4_h)
        for ci in cutlass.range_constexpr(5):
            x0, x1, x2, x3, x4, x5, x6, x7 = _ld_v8_ca(x_lane + Int64(ci * 128))
            wl = w_all_l[ci]
            wh = w_all_h[ci]
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl[0], wh[0], wl[1], wh[1], x0, x1, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl[2], wh[2], wl[3], wh[3], x2, x3, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl[4], wh[4], wl[5], wh[5], x4, x5, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl[6], wh[6], wl[7], wh[7], x6, x7, c0, c1, c2, c3)

        # 3. Gate x normed + in-warp stream mean via ONE shfl.bfly(16)
        sum0 = _fast_sigmoid(c0) * (x_lo_0 * rs_lo_0 * gam_lo) + _fast_sigmoid(c2) * (
            x_hi_0 * rs_hi_0 * gam_hi
        )
        peer0 = _shfl_bfly_f32(sum0, 16)
        mean0 = (sum0 + peer0) * Float32(0.25)
        mean1 = Float32(0.0)
        if const_expr(M > 1):
            sum1 = _fast_sigmoid(c1) * (x_lo_1 * rs_lo_1 * gam_lo) + _fast_sigmoid(c3) * (
                x_hi_1 * rs_hi_1 * gam_hi
            )
            peer1 = _shfl_bfly_f32(sum1, 16)
            mean1 = (sum1 + peer1) * Float32(0.25)

        if const_expr(not self.fp4):
            if r < Int32(4):
                if m0 < Int32(M):
                    _st_global_bf16_f32(
                        mixed_ptr + Int64(m0 * Int32(HIDDEN) + col) * Int64(2), mean0
                    )
                if const_expr(M > 1):
                    if m1 < Int32(M):
                        _st_global_bf16_f32(
                            mixed_ptr + Int64(m1 * Int32(HIDDEN) + col) * Int64(2), mean1
                        )
        else:
            if r < Int32(4):
                if m0 < Int32(M):
                    _st_shared_bf16_f32(
                        smix_base + Int32((m0 * Int32(16) + warp * Int32(4) + c) * Int32(2)), mean0
                    )
                if const_expr(M > 1):
                    if m1 < Int32(M):
                        _st_shared_bf16_f32(
                            smix_base + Int32((m1 * Int32(16) + warp * Int32(4) + c) * Int32(2)),
                            mean1,
                        )
            cute.arch.sync_threads()
            half_w = lane // Int32(16)
            col16 = lane % Int32(16)
            row_e = warp * Int32(2) + half_w
            row_safe = cutlass.min(row_e, Int32(M - 1))
            mval = _ld_shared_bf16_f32(smix_base + Int32((row_safe * Int32(16) + col16) * Int32(2)))
            if row_e < Int32(M):
                _st_global_bf16_f32(
                    mixed_ptr + Int64(row_e * Int32(HIDDEN) + cta_col0 + col16) * Int64(2), mval
                )
            amax = _warp_max16_f32(cute.math.abs(mval))
            sf_u32 = _e4m3_scale(amax, gs, rcp6)
            osc = _e2m1_out_scale(sf_u32, rcp_gs, amax)
            sv = mval * osc
            sv_hi = _shfl_down_f32(sv, 1)
            q_byte = _cvt_e2m1x2_f32(sv_hi, sv)
            q_b1 = _shfl_down_i32(q_byte, 2)
            q_b2 = _shfl_down_i32(q_byte, 4)
            q_b3 = _shfl_down_i32(q_byte, 6)
            q_u32 = q_byte | (q_b1 << Int32(8)) | (q_b2 << Int32(16)) | (q_b3 << Int32(24))
            q_u32_hi = _shfl_down_i32(q_u32, 8)
            if row_e < Int32(M) and col16 == Int32(0):
                _st_global_u64(
                    xq_ptr + Int64(row_e * Int32(HIDDEN // 2) + cta_col0 // Int32(2)),
                    q_u32,
                    q_u32_hi,
                )
                _st_global_u8(xsf_ptr + Int64(row_e * Int32(HIDDEN // 16) + bidx), sf_u32)


# =============================================================================
# Compilation Caches & Launch Entry Points
# =============================================================================


@functools.lru_cache(maxsize=None)
def _compiled_first_v8(
    dev_idx: int,
    rows: int,
    n_cols: int,
    n_per: int,
    inject: bool,
    combine: bool,
    topk: int,
    pdl: bool,
    early_launch: bool,
    smem_floor: int,
    maxr: int,
):
    kern = _First2ClusterV8Direct(
        rows=rows,
        n_cols=n_cols,
        n_per=n_per,
        inject=inject,
        combine=combine,
        topk=topk,
        pdl=pdl,
        early_launch=early_launch,
        smem_floor=smem_floor,
    )
    with torch.cuda.device(dev_idx):
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
        z64 = Int64(0)
        z32 = Int32(0)
        return cute_ext.compile(
            kern,
            z64,
            z32,
            z64,
            z32,
            z64,
            z64,
            z64,
            z32,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            Float32(1e-6),
            stream,
            options=f"--ptxas-options -maxrregcount={maxr}",
        )


@functools.lru_cache(maxsize=None)
def _compiled_mix_v8(
    dev_idx: int,
    rows: int,
    fp4: bool,
    pdl: bool,
    warps: int,
    early_launch: bool,
    min_bpmp: int,
    maxr: int,
):
    kern = _Mix2V8Reg5Kernel(
        rows=rows,
        fp4=fp4,
        pdl=pdl,
        warps=warps,
        early_launch=early_launch,
        min_bpmp=min_bpmp,
    )
    with torch.cuda.device(dev_idx):
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
        z64 = Int64(0)
        z32 = Int32(0)
        return cute_ext.compile(
            kern,
            z64,
            z64,
            z64,
            z64,
            z32,
            z64,
            z64,
            z64,
            z64,
            z64,
            stream,
            options=f"--ptxas-options -maxrregcount={maxr}",
        )


def can_use_first_v8(
    hyper_input: torch.Tensor,
    block_out: Optional[torch.Tensor],
    inject: Optional[torch.Tensor],
    norm_weight: torch.Tensor,
    first: torch.Tensor,
    hc_count: int,
    n_cols: int,
    shared: Optional[torch.Tensor] = None,
    gate_logits: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    topk_rows: Optional[torch.Tensor] = None,
    rank: int = RANK,
    groups: int = 1,
) -> bool:
    """Return True iff operands satisfy all SM103 256b-v8 alignment and geometry preconditions."""
    if not hyper_input.is_cuda or not _is_sm103(hyper_input.device.index):
        return False
    dev = hyper_input.device
    for t in (
        block_out,
        inject,
        norm_weight,
        first,
        shared,
        gate_logits,
        topk_weights,
        topk_rows,
    ):
        if t is not None and t.device != dev:
            return False
    rows, width = hyper_input.shape
    if (
        groups != 1
        or not (1 <= rows <= MAX_ROWS)
        or hc_count != HC_COUNT
        or width != WIDTH
        or rank != RANK
        or n_cols not in (RANK, RANK + HC_COUNT)
        or hyper_input.dtype != torch.bfloat16
        or hyper_input.stride(1) != 1
        or (hyper_input.data_ptr() % 8 != 0)
        or (rows > 1 and (hyper_input.stride(0) % 4 != 0))
    ):
        return False
    w_t = first.t()
    if (
        w_t.dtype != torch.bfloat16
        or not w_t.is_contiguous()
        or w_t.shape[0] < n_cols
        or w_t.shape[1] != WIDTH
        or (w_t.data_ptr() % 32 != 0)
    ):
        return False
    if (
        norm_weight.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
        or norm_weight.shape != (WIDTH,)
        or (norm_weight.data_ptr() % 8 != 0)
    ):
        return False
    if block_out is not None:
        if (
            inject is None
            or block_out.dim() != 2
            or block_out.shape[1] != HIDDEN
            or (topk_rows is None and block_out.shape[0] != rows)
            or block_out.dtype != torch.bfloat16
            or block_out.stride(1) != 1
            or (block_out.data_ptr() % 8 != 0)
            or (block_out.shape[0] > 1 and (block_out.stride(0) % 4 != 0))
            or inject.dtype != torch.bfloat16
            or not inject.is_contiguous()
            or inject.shape != (rows, HC_COUNT)
        ):
            return False
    if shared is not None:
        if (
            gate_logits is None
            or shared.dtype != torch.bfloat16
            or not shared.is_contiguous()
            or shared.shape != (rows, HIDDEN)
            or (shared.data_ptr() % 8 != 0)
            or gate_logits.dtype != torch.bfloat16
            or tuple(gate_logits.shape) not in ((rows,), (rows, 1))
        ):
            return False
    if topk_rows is not None:
        if (
            topk_weights is None
            or shared is None
            or topk_rows.dtype != torch.int32
            or not topk_rows.is_contiguous()
            or topk_weights.dtype != torch.bfloat16
            or not topk_weights.is_contiguous()
            or topk_rows.shape != topk_weights.shape
            or topk_rows.shape[0] != rows
        ):
            return False
    return True


def can_use_mix_v8(
    low: torch.Tensor,
    rstd: torch.Tensor,
    up: torch.Tensor,
    hc_out: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
    global_scale: Optional[torch.Tensor] = None,
) -> bool:
    """Return True iff operands satisfy all SM103 256b-v8 Mix2 preconditions."""
    if not hc_out.is_cuda or not _is_sm103(hc_out.device.index):
        return False
    dev = hc_out.device
    for t in (low, rstd, up, norm_weight, global_scale):
        if t is not None and t.device != dev:
            return False
    rows, width = hc_out.shape
    up_t = up.t()
    if (
        not (1 <= rows <= MAX_ROWS)
        or hc_count != HC_COUNT
        or width != WIDTH
        or up.shape != (RANK, WIDTH)
        or hc_out.dtype != torch.bfloat16
        or hc_out.stride(1) != 1
        or low.dtype != torch.bfloat16
        or low.shape != (rows, RANK)
        or not low.is_contiguous()
        or (low.data_ptr() % 32 != 0)
        or rstd.dtype != torch.float32
        or rstd.shape != (rows, HC_COUNT)
        or not rstd.is_contiguous()
        or up_t.dtype != torch.bfloat16
        or not up_t.is_contiguous()
        or (up_t.data_ptr() % 32 != 0)
        or norm_weight.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
        or norm_weight.shape != (WIDTH,)
    ):
        return False
    if global_scale is not None:
        if global_scale.dtype != torch.float32 or global_scale.numel() != 1:
            return False
    return True


def first_rows_v8(
    hyper_input: torch.Tensor,
    block_out: Optional[torch.Tensor],
    inject: Optional[torch.Tensor],
    norm_weight: torch.Tensor,
    first: torch.Tensor,
    hc_count: int,
    n_cols: int,
    eps: float,
    shared: Optional[torch.Tensor] = None,
    gate_logits: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    topk_rows: Optional[torch.Tensor] = None,
    rank: int = RANK,
    groups: int = 1,
):
    """Drop-in SM103 256b-v8 replacement for `qwen4_exp_hc_decode_rows_tc.first_rows`.
    Returns `(hc_out, low, inject_out, rstd)` with automatic fallback for unsupported shapes."""
    rows, width = hyper_input.shape
    dev, dt = hyper_input.device, hyper_input.dtype
    if rows == 0:
        hc_out = (
            torch.empty((0, width), dtype=dt, device=dev) if block_out is not None else hyper_input
        )
        low = torch.empty((0, rank), dtype=dt, device=dev)
        inj_out = torch.empty((0, hc_count), dtype=dt, device=dev) if n_cols > rank else None
        rstd = torch.empty((0, hc_count), dtype=torch.float32, device=dev)
        return hc_out, low, inj_out, rstd

    if not can_use_first_v8(
        hyper_input,
        block_out,
        inject,
        norm_weight,
        first,
        hc_count,
        n_cols,
        shared,
        gate_logits,
        topk_weights,
        topk_rows,
        rank,
        groups,
    ):
        return _fallback_tc.first_rows(
            hyper_input,
            block_out,
            inject,
            norm_weight,
            first,
            hc_count,
            n_cols,
            eps,
            shared,
            gate_logits,
            topk_weights,
            topk_rows,
            rank=rank,
            groups=groups,
        )

    has_inject = block_out is not None
    has_shared = shared is not None
    topk = topk_rows.shape[1] if topk_rows is not None else 0
    hc_out = torch.empty((rows, width), dtype=dt, device=dev) if has_inject else hyper_input
    low = torch.empty((rows, RANK), dtype=dt, device=dev)
    inj_out = torch.empty((rows, hc_count), dtype=dt, device=dev) if n_cols > RANK else None
    rstd = torch.empty((rows, hc_count), dtype=torch.float32, device=dev)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    pdl = bool(get_env_enable_pdl())
    w_t = first.t()
    gate = (
        (gate_logits.squeeze(-1) if gate_logits.dim() == 2 else gate_logits) if has_shared else None
    )
    gate_stride = (gate.stride(0) if rows > 1 else 1) if has_shared else 1
    n_per, smem_floor, maxr = first2_plan(rows)
    fn = _compiled_first_v8(
        dev_idx, rows, n_cols, n_per, has_inject, has_shared, topk, pdl, True, smem_floor, maxr
    )
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(
        Int64(hyper_input.data_ptr()),
        Int32(hyper_input.stride(0)),
        Int64(block_out.data_ptr() if has_inject else 0),
        Int32(block_out.stride(0) if has_inject else HIDDEN),
        Int64(inject.data_ptr() if has_inject else 0),
        Int64(shared.data_ptr() if has_shared else 0),
        Int64(gate.data_ptr() if has_shared else 0),
        Int32(gate_stride),
        Int64(topk_weights.data_ptr() if topk > 0 else 0),
        Int64(topk_rows.data_ptr() if topk > 0 else 0),
        Int64(norm_weight.data_ptr()),
        Int64(w_t.data_ptr()),
        Int64(hc_out.data_ptr()),
        Int64(low.data_ptr()),
        Int64(inj_out.data_ptr() if inj_out is not None else 0),
        Int64(rstd.data_ptr()),
        Float32(eps),
        stream,
    )
    return hc_out, low, inj_out, rstd


def mix_rows_v8(
    low: torch.Tensor,
    rstd: torch.Tensor,
    up: torch.Tensor,
    hc_out: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
    global_scale: Optional[torch.Tensor] = None,
):
    """Drop-in SM103 256b-v8 replacement for `qwen4_exp_hc_decode_rows_tc.mix_rows`.
    Returns `(mixed, xq, xsf)` with automatic fallback for unsupported shapes."""
    rows, width = hc_out.shape
    hidden = width // hc_count
    dev, dt = hc_out.device, hc_out.dtype
    fp4 = global_scale is not None
    if rows == 0:
        mixed = torch.empty((0, hidden), dtype=dt, device=dev)
        xq = torch.empty((0, hidden // 2), dtype=torch.uint8, device=dev) if fp4 else None
        xsf = torch.empty((0,), dtype=torch.uint8, device=dev) if fp4 else None
        return mixed, xq, xsf

    if not can_use_mix_v8(low, rstd, up, hc_out, norm_weight, hc_count, global_scale):
        return _fallback_tc.mix_rows(low, rstd, up, hc_out, norm_weight, hc_count, global_scale)

    mixed = torch.empty((rows, hidden), dtype=dt, device=dev)
    xq = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=dev) if fp4 else None
    xsf = torch.empty((rows * (hidden // 16),), dtype=torch.uint8, device=dev) if fp4 else None
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    pdl = bool(get_env_enable_pdl())
    warps, min_bpmp, maxr = mix2_plan(rows, fp4)
    fn = _compiled_mix_v8(dev_idx, rows, fp4, pdl, warps, True, min_bpmp, maxr)
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(
        Int64(low.data_ptr()),
        Int64(rstd.data_ptr()),
        Int64(up.t().data_ptr()),
        Int64(hc_out.data_ptr()),
        Int32(hc_out.stride(0)),
        Int64(norm_weight.data_ptr()),
        Int64(global_scale.data_ptr() if fp4 else 0),
        Int64(mixed.data_ptr()),
        Int64(xq.data_ptr() if fp4 else 0),
        Int64(xsf.data_ptr() if fp4 else 0),
        stream,
    )
    return mixed, xq, xsf


def hc_site_lowm_v8(
    hc: torch.Tensor,
    block_out: Optional[torch.Tensor],
    inject: Optional[torch.Tensor],
    norm: torch.Tensor,
    first: torch.Tensor,
    up: torch.Tensor,
    hc_count: int,
    with_inject: bool,
    eps: float,
    shared: Optional[torch.Tensor] = None,
    gate_logits: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    topk_rows: Optional[torch.Tensor] = None,
    global_scale: Optional[torch.Tensor] = None,
    groups: int = 1,
):
    """End-to-end HC site entry point gated on `TRTLLM_QWEN4_EXP_HC_LOWM_V8=1` (default OFF).

    Returns `(hc_out, mixed, inject_out, (xq, xsf) if global_scale is not None else None)`.
    When `HC_LOWM_V8_ENV` is OFF (or operands fall outside M=1..8 SM103 preconditions),
    transparently delegates to `qwen4_exp_hc_decode_rows_tc.{first_rows, mix_rows}`.
    """
    n_cols = RANK + (hc_count if with_inject else 0)
    if hc_lowm_v8_enabled():
        hc_out, low, inject_out, rstd = first_rows_v8(
            hc,
            block_out,
            inject,
            norm,
            first,
            hc_count,
            n_cols,
            eps,
            shared,
            gate_logits,
            topk_weights,
            topk_rows,
            groups=groups,
        )
        mixed, xq, xsf = mix_rows_v8(low, rstd, up, hc_out, norm, hc_count, global_scale)
    else:
        hc_out, low, inject_out, rstd = _fallback_tc.first_rows(
            hc,
            block_out,
            inject,
            norm,
            first,
            hc_count,
            n_cols,
            eps,
            shared,
            gate_logits,
            topk_weights,
            topk_rows,
            groups=groups,
        )
        mixed, xq, xsf = _fallback_tc.mix_rows(low, rstd, up, hc_out, norm, hc_count, global_scale)
    fp4_out = (xq, xsf) if global_scale is not None else None
    return hc_out, mixed, inject_out, fp4_out


def precompile_lowm_v8(
    rows_list: Tuple[int, ...] = (1, 2, 4, 8),
    *,
    include_fold: bool = False,
    topk: int = 10,
    device: Optional[torch.device | int] = None,
) -> None:
    """Eagerly compile SM103 CuTe-DSL variants before CUDA-graph capture."""
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, int):
        dev_idx = device
    else:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    pdl = bool(get_env_enable_pdl())
    for rows in rows_list:
        if not (1 <= rows <= MAX_ROWS):
            continue
        n_per, smem_floor, f_maxr = first2_plan(rows)
        for n_cols, inject, combine, tk in (
            (RANK + HC_COUNT, False, False, 0),
            (RANK, False, False, 0),
            (RANK + HC_COUNT, True, False, 0),
            (RANK, True, False, 0),
            (RANK + HC_COUNT, True, True, 0),
            (RANK, True, True, 0),
        ):
            _compiled_first_v8(
                dev_idx, rows, n_cols, n_per, inject, combine, tk, pdl, True, smem_floor, f_maxr
            )
        if include_fold:
            for n_cols in (RANK, RANK + HC_COUNT):
                _compiled_first_v8(
                    dev_idx, rows, n_cols, n_per, True, True, topk, pdl, True, smem_floor, f_maxr
                )
        for fp4 in (False, True):
            warps, min_bpmp, m_maxr = mix2_plan(rows, fp4)
            _compiled_mix_v8(dev_idx, rows, fp4, pdl, warps, True, min_bpmp, m_maxr)


# =============================================================================
# OpWrapper Definitions (Catalog Parity with qwen4_exp_hc_decode_rows_tc)
# =============================================================================


class Qwen4ExpHcLowMV8First(OpWrapper):
    """SM103 256b-v8 register-preloaded First2 HC kernel for 1..8 decode rows."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="M=4 MTP3 verify inject site", spec=dict(rows=4, site="inject")),
        Cell(why="M=4 MTP3 verify combine site", spec=dict(rows=4, site="combine")),
        Cell(why="M=4 MTP3 verify fold site", spec=dict(rows=4, site="fold")),
        Cell(why="M=4 stack-final / MTP-head norm site (320 cols)", spec=dict(rows=4, site="norm")),
        Cell(why="M=8 b=2 MTP3 verify combine site", spec=dict(rows=8, site="combine")),
    )

    def __call__(
        self,
        hyper_input,
        block_out,
        inject,
        norm_weight,
        first,
        hc_count,
        n_cols,
        eps,
        shared=None,
        gate_logits=None,
        topk_weights=None,
        topk_rows=None,
        groups=1,
    ):
        return first_rows_v8(
            hyper_input,
            block_out,
            inject,
            norm_weight,
            first,
            hc_count,
            n_cols,
            eps,
            shared,
            gate_logits,
            topk_weights,
            topk_rows,
            groups=groups,
        )

    def reference(
        self,
        hyper_input,
        block_out,
        inject,
        norm_weight,
        first,
        hc_count,
        n_cols,
        eps,
        shared=None,
        gate_logits=None,
        topk_weights=None,
        topk_rows=None,
        groups=1,
    ):
        return _fallback_tc._reference_first(
            hyper_input,
            block_out,
            inject,
            norm_weight,
            first,
            hc_count,
            n_cols,
            eps,
            shared,
            gate_logits,
            topk_weights,
            topk_rows,
        )

    def is_valid(
        self,
        hyper_input,
        block_out,
        inject,
        norm_weight,
        first,
        hc_count,
        n_cols,
        eps,
        shared=None,
        gate_logits=None,
        topk_weights=None,
        topk_rows=None,
        groups=1,
    ) -> None:
        _fallback_tc.qwen4_exp_hc_decode_rows_first.is_valid(
            hyper_input,
            block_out,
            inject,
            norm_weight,
            first,
            hc_count,
            n_cols,
            eps,
            shared,
            gate_logits,
            topk_weights,
            topk_rows,
            groups=groups,
        )


class Qwen4ExpHcLowMV8Mix(OpWrapper):
    """SM103 256b-v8 all-5-chunk register-preloaded Mix2 HC kernel for 1..8 decode rows."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="M=4 MoE site with NVFP4 output", spec=dict(rows=4, fp4=True)),
        Cell(why="M=4 plain BF16 site", spec=dict(rows=4, fp4=False)),
        Cell(why="M=8 MoE site with NVFP4 output", spec=dict(rows=8, fp4=True)),
    )

    def __call__(self, low, rstd, up, hc_out, norm_weight, hc_count, global_scale=None):
        return mix_rows_v8(low, rstd, up, hc_out, norm_weight, hc_count, global_scale)

    def reference(self, low, rstd, up, hc_out, norm_weight, hc_count, global_scale=None):
        rows, width = hc_out.shape
        hidden = width // hc_count
        gate = torch.sigmoid(low.double() @ up.double())
        x = hc_out.double().unflatten(-1, (hc_count, hidden)) * rstd.double().unsqueeze(-1)
        normed = x.flatten(-2) * (1.0 + norm_weight.double())
        mixed = (gate * normed).unflatten(-1, (hc_count, hidden)).mean(-2).to(hc_out.dtype)
        if global_scale is None:
            return mixed, None, None
        xq, xsf = fp4_quantize.reference(mixed, global_scale, 16, False, False)
        return mixed, xq, xsf

    def is_valid(self, low, rstd, up, hc_out, norm_weight, hc_count, global_scale=None) -> None:
        _fallback_tc.qwen4_exp_hc_decode_rows_mix.is_valid(
            low, rstd, up, hc_out, norm_weight, hc_count, global_scale
        )


qwen4_exp_hc_lowm_v8_first = Qwen4ExpHcLowMV8First()
qwen4_exp_hc_lowm_v8_mix = Qwen4ExpHcLowMV8Mix()
