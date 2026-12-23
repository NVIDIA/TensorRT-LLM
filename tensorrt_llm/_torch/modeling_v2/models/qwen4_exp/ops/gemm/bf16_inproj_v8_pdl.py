# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 256-bit ld.v8 Register-Direct BF16 Trunk ``in_proj`` PDL GEMV (M = 1..8).

Tier 5 (CuTe DSL written for GB300 / SM103). Replaces FlashInfer's tcgen05 ``SplitKDenseGemm``
on the 48-layer Qwen3.8-Flash-Next NVFP4 decode trunk input projections at low batch (``M = 1..8``,
primarily ``M = 4`` b=1 MTP-3 verify and ``M = 8`` b=2 MTP-3 verify):

* TEP8 (36L GDN ``(2064, 2560)`` + 12L Attn ``(2816, 2560)``)
* TEP4 (36L GDN ``(4120, 2560)`` + 12L Attn ``(4352, 2560)``)

Architecture:

* **Pre-wait 256-bit static weight preload**: before ``griddepcontrol.wait``, every CTA preloads
  static BF16 weight chunks directly into registers via
  ``ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32`` (32 B / 16 BF16 per thread, 100%
  coalesced 128 B cache lines, zero SMEM weight staging) so HBM weight reads overlap with the
  preceding kernel's tail under CUDA PDL.
* **L1-cached activations**: because weights use ``L1::no_allocate``, the tiny ``[M, K]``
  activation (20-40 KB) stays hot in SM103's 256 KB L1 cache and is read strictly after
  ``griddepcontrol.wait`` via ``ld.global.ca.v8.b32``.
* **Register-direct Tensor Core ``m16n8k16``**: K-permuted 64-element chunks feed four
  ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` instructions per 16 (or 8) output
  columns (FP32 accumulation), split-K reduced across ``split_k`` warps in SMEM with vectorized
  128-bit ``st.global.v4.b32`` row-major BF16 stores (with scalar fallback for ``N % 8 != 0``).
* **Stateless & CUDA-graph safe**: zero scratch buffers; default-off behind
  ``TRTLLM_QWEN4_EXP_INPROJ_V8_GEMV=1``.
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

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

try:
    from cutlass.memory import SmemAllocator as _SmemAllocator
except ImportError:  # older CuTe DSL
    from cutlass.utils import SmemAllocator as _SmemAllocator

#: Default-off opt-in switch for routing trunk ``in_proj`` (M <= 8) to this kernel.
INPROJ_V8_GEMV_ENV = "TRTLLM_QWEN4_EXP_INPROJ_V8_GEMV"


@functools.lru_cache(maxsize=None)
def _is_sm103(dev_idx: int) -> bool:
    return torch.cuda.get_device_capability(dev_idx) == (10, 3)


#: Largest row count served by one launch (single m16n8k16 n=8 tile).
MAX_ROWS = 8

#: Certified Qwen3.8-Flash-Next NVFP4 trunk ``in_proj`` ``(N, K)`` geometries (TEP8 & TEP4).
CERTIFIED_SHAPES: frozenset[Tuple[int, int]] = frozenset(
    {
        (2064, 2560),  # TEP8 GDN in_proj (36L)
        (2816, 2560),  # TEP8 Attn in_proj (12L)
        (4120, 2560),  # TEP4 GDN in_proj (36L)
        (4352, 2560),  # TEP4 Attn in_proj (12L)
    }
)


def inproj_v8_gemv_enabled() -> bool:
    """Return True iff ``TRTLLM_QWEN4_EXP_INPROJ_V8_GEMV`` is explicitly enabled (default OFF)."""
    raw = os.environ.get(INPROJ_V8_GEMV_ENV, "0").strip().lower()
    return raw not in ("", "0", "off", "false", "no")


def supports_inproj_v8(m: int, n: int, k: int) -> bool:
    """Return True iff ``(m, n, k)`` is a certified SM103 trunk ``in_proj`` shape."""
    return 1 <= m <= MAX_ROWS and (n, k) in CERTIFIED_SHAPES


# =============================================================================
# Inline PTX primitives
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
def _gdc_wait(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _gdc_launch_dependents(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _warp_sync(*, loc=None, ip=None) -> None:
    _asm(None, [], "bar.warp.sync 0xffffffff;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _smem_addr(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(ptr.toint(loc=loc, ip=ip))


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
def _ld_v8_evict_pinned(addr: Int64, *, loc=None, ip=None):
    """side_effects=True prevents LLVM from sinking static weight preload past griddepcontrol.wait."""
    out = _asm(
        _struct_i32(8),
        [_i64(addr, loc, ip)],
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 8, loc, ip)


@dsl_user_op
def _ld_v8_ca(addr: Int64, *, loc=None, ip=None):
    """side_effects=True prevents LLVM from hoisting activation loads above griddepcontrol.wait."""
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
def _st_shared_bf16_from_f32(addr: Int32, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _f32(val, loc, ip)],
        "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tst.shared.b16 [$0], h;\n\t}",
        "r,f,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_b32(addr: Int32, *, loc=None, ip=None):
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
def _st_global_v4_b32(
    addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [
            _i64(addr, loc, ip),
            _i32(a, loc, ip),
            _i32(b, loc, ip),
            _i32(c, loc, ip),
            _i32(d, loc, ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_b16_st_global_b16(saddr: Int32, gaddr: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(saddr, loc, ip), _i64(gaddr, loc, ip)],
        "{\n\t.reg .b16 h;\n\tld.shared.b16 h, [$0];\n\tst.global.b16 [$1], h;\n\t}",
        "r,l,~{memory}",
        loc=loc,
        ip=ip,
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


# =============================================================================
# Kernel implementation
# =============================================================================


class _Bf16InProjV8PdlKernel:
    """Register-direct 256-bit ld.v8 SM103 PDL GEMV for ``M in 1..8``, ``n_tile in {8, 16, 32}``,
    ``K % (64 * split_k) == 0``, with pre-wait static weight preload and optional 2-stage tree
    reduction."""

    def __init__(
        self,
        *,
        m: int,
        k: int,
        n_tile: int,
        split_k: int,
        preload_chunks: int,
        pdl: bool = True,
        early_pdl: str = "before_wait",
        tree_red: bool = False,
    ) -> None:
        assert 1 <= m <= MAX_ROWS
        assert n_tile in (8, 16, 32)
        assert k % (64 * split_k) == 0 and split_k >= 1
        assert early_pdl in ("before_wait", "after_wait", "none")
        self.m = m
        self.k = k
        self.n_tile = n_tile
        self.sub_tiles = 2 if n_tile == 32 else 1
        assert split_k >= self.sub_tiles, "split_k must be >= sub_tiles"
        self.split_k = split_k
        self.threads = split_k * 32
        self.chunks_per_warp = (k // 64) // split_k
        self.preload_chunks = min(preload_chunks, self.chunks_per_warp)
        self.pdl = pdl
        self.early_pdl = early_pdl
        self.tree_red = bool(tree_red and split_k in (8, 10, 20) and self.sub_tiles == 1)

    def smem_bytes(self) -> int:
        sk_bytes = self.sub_tiles * self.split_k * 32 * 4 * 4 if self.split_k > 1 else 0
        out_bytes = self.sub_tiles * 8 * 16 * 2
        return -(-sk_bytes // 128) * 128 + -(-out_bytes // 128) * 128 + 128

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        n_rows: Int32,
        stream: cuda_drv.CUstream,
    ) -> None:
        grid_x = (n_rows + Int32(self.n_tile - 1)) // Int32(self.n_tile)
        self.kernel(x_ptr, w_ptr, out_ptr, n_rows).launch(
            grid=[grid_x, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(self, x_ptr: Int64, w_ptr: Int64, out_ptr: Int64, n_rows: Int32) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        r = lane // 4
        q = lane % 4

        M: cutlass.Constexpr = self.m
        K: cutlass.Constexpr = self.k
        NT: cutlass.Constexpr = self.n_tile
        SUB: cutlass.Constexpr = self.sub_tiles
        SK: cutlass.Constexpr = self.split_k
        CH_W: cutlass.Constexpr = self.chunks_per_warp
        PRE: cutlass.Constexpr = self.preload_chunks
        ROW_BYTES: cutlass.Constexpr = K * 2
        c_start = warp * CH_W

        smem = _SmemAllocator()
        if const_expr(SK > 1):
            s_sk = smem.allocate_tensor(
                Float32, cute.make_layout((SUB * SK * 32 * 4,)), byte_alignment=128
            )
            ssk_base = _smem_addr(s_sk.iterator)
        else:
            ssk_base = Int32(0)
        s_out = smem.allocate_tensor(Int32, cute.make_layout((SUB * 64,)), byte_alignment=128)
        sout_base = _smem_addr(s_out.iterator)

        m_clamp = cutlass.min(r, Int32(M - 1))
        x_lane_base = x_ptr + Int64(m_clamp) * Int64(ROW_BYTES) + Int64(c_start * 128 + q * 32)
        zero_i32 = Int32(0)

        row0 = bidx * Int32(NT)
        p_lo0 = (
            w_ptr
            + Int64(cutlass.min(row0 + r, n_rows - Int32(1))) * Int64(ROW_BYTES)
            + Int64(c_start * 128 + q * 32)
        )
        p_hi0 = (
            w_ptr
            + Int64(cutlass.min(row0 + r + Int32(8), n_rows - Int32(1))) * Int64(ROW_BYTES)
            + Int64(c_start * 128 + q * 32)
        )
        if const_expr(SUB == 2):
            p_lo1 = (
                w_ptr
                + Int64(cutlass.min(row0 + r + Int32(16), n_rows - Int32(1))) * Int64(ROW_BYTES)
                + Int64(c_start * 128 + q * 32)
            )
            p_hi1 = (
                w_ptr
                + Int64(cutlass.min(row0 + r + Int32(24), n_rows - Int32(1))) * Int64(ROW_BYTES)
                + Int64(c_start * 128 + q * 32)
            )

        # Static weight preload strictly BEFORE griddepcontrol.wait
        pre_lo0 = []
        pre_hi0 = []
        pre_lo1 = []
        pre_hi1 = []
        if const_expr(PRE > 0):
            for ci in cutlass.range_constexpr(PRE):
                off: cutlass.Constexpr = ci * 128
                pre_lo0.append(_ld_v8_evict_pinned(p_lo0 + Int64(off)))
                if const_expr(NT >= 16):
                    pre_hi0.append(_ld_v8_evict_pinned(p_hi0 + Int64(off)))
                if const_expr(SUB == 2):
                    pre_lo1.append(_ld_v8_evict_pinned(p_lo1 + Int64(off)))
                    pre_hi1.append(_ld_v8_evict_pinned(p_hi1 + Int64(off)))

        if const_expr(self.pdl):
            if const_expr(self.early_pdl == "before_wait"):
                _gdc_launch_dependents()
            _gdc_wait()
            if const_expr(self.early_pdl == "after_wait"):
                _gdc_launch_dependents()

        c0 = Float32(0.0)
        c1 = Float32(0.0)
        c2 = Float32(0.0)
        c3 = Float32(0.0)
        d0 = Float32(0.0)
        d1 = Float32(0.0)
        d2 = Float32(0.0)
        d3 = Float32(0.0)

        if const_expr(PRE == CH_W):
            for ci in cutlass.range_constexpr(CH_W):
                wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = pre_lo0[ci]
                x0, x1, x2, x3, x4, x5, x6, x7 = _ld_v8_ca(x_lane_base + Int64(ci * 128))
                if const_expr(NT >= 16):
                    wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = pre_hi0[ci]
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl0, wh0, wl1, wh1, x0, x1, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl2, wh2, wl3, wh3, x2, x3, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl4, wh4, wl5, wh5, x4, x5, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl6, wh6, wl7, wh7, x6, x7, c0, c1, c2, c3)
                else:
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(
                        wl0, zero_i32, wl1, zero_i32, x0, x1, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(
                        wl2, zero_i32, wl3, zero_i32, x2, x3, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(
                        wl4, zero_i32, wl5, zero_i32, x4, x5, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(
                        wl6, zero_i32, wl7, zero_i32, x6, x7, c0, c1, c2, c3
                    )
                if const_expr(SUB == 2):
                    ql0, ql1, ql2, ql3, ql4, ql5, ql6, ql7 = pre_lo1[ci]
                    qh0, qh1, qh2, qh3, qh4, qh5, qh6, qh7 = pre_hi1[ci]
                    d0, d1, d2, d3 = _mma_bf16_m16n8k16(ql0, qh0, ql1, qh1, x0, x1, d0, d1, d2, d3)
                    d0, d1, d2, d3 = _mma_bf16_m16n8k16(ql2, qh2, ql3, qh3, x2, x3, d0, d1, d2, d3)
                    d0, d1, d2, d3 = _mma_bf16_m16n8k16(ql4, qh4, ql5, qh5, x4, x5, d0, d1, d2, d3)
                    d0, d1, d2, d3 = _mma_bf16_m16n8k16(ql6, qh6, ql7, qh7, x6, x7, d0, d1, d2, d3)
        else:
            if const_expr(PRE > 0):
                wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = pre_lo0[0]
                if const_expr(NT >= 16):
                    wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = pre_hi0[0]
                if const_expr(SUB == 2):
                    ql0, ql1, ql2, ql3, ql4, ql5, ql6, ql7 = pre_lo1[0]
                    qh0, qh1, qh2, qh3, qh4, qh5, qh6, qh7 = pre_hi1[0]
            else:
                wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = _ld_v8_evict(p_lo0)
                if const_expr(NT >= 16):
                    wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = _ld_v8_evict(p_hi0)
                if const_expr(SUB == 2):
                    ql0, ql1, ql2, ql3, ql4, ql5, ql6, ql7 = _ld_v8_evict(p_lo1)
                    qh0, qh1, qh2, qh3, qh4, qh5, qh6, qh7 = _ld_v8_evict(p_hi1)

            for ci in cutlass.range_constexpr(CH_W):
                if const_expr(ci + 1 < CH_W):
                    if const_expr(ci + 1 < PRE):
                        nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7 = pre_lo0[ci + 1]
                        if const_expr(NT >= 16):
                            nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7 = pre_hi0[ci + 1]
                        if const_expr(SUB == 2):
                            nql0, nql1, nql2, nql3, nql4, nql5, nql6, nql7 = pre_lo1[ci + 1]
                            nqh0, nqh1, nqh2, nqh3, nqh4, nqh5, nqh6, nqh7 = pre_hi1[ci + 1]
                    else:
                        off_n: cutlass.Constexpr = (ci + 1) * 128
                        nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7 = _ld_v8_evict(p_lo0 + Int64(off_n))
                        if const_expr(NT >= 16):
                            nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7 = _ld_v8_evict(
                                p_hi0 + Int64(off_n)
                            )
                        if const_expr(SUB == 2):
                            nql0, nql1, nql2, nql3, nql4, nql5, nql6, nql7 = _ld_v8_evict(
                                p_lo1 + Int64(off_n)
                            )
                            nqh0, nqh1, nqh2, nqh3, nqh4, nqh5, nqh6, nqh7 = _ld_v8_evict(
                                p_hi1 + Int64(off_n)
                            )
                x0, x1, x2, x3, x4, x5, x6, x7 = _ld_v8_ca(x_lane_base + Int64(ci * 128))
                if const_expr(NT >= 16):
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl0, wh0, wl1, wh1, x0, x1, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl2, wh2, wl3, wh3, x2, x3, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl4, wh4, wl5, wh5, x4, x5, c0, c1, c2, c3)
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl6, wh6, wl7, wh7, x6, x7, c0, c1, c2, c3)
                else:
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(
                        wl0, zero_i32, wl1, zero_i32, x0, x1, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(
                        wl2, zero_i32, wl3, zero_i32, x2, x3, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(
                        wl4, zero_i32, wl5, zero_i32, x4, x5, c0, c1, c2, c3
                    )
                    c0, c1, c2, c3 = _mma_bf16_m16n8k16(
                        wl6, zero_i32, wl7, zero_i32, x6, x7, c0, c1, c2, c3
                    )
                if const_expr(SUB == 2):
                    d0, d1, d2, d3 = _mma_bf16_m16n8k16(ql0, qh0, ql1, qh1, x0, x1, d0, d1, d2, d3)
                    d0, d1, d2, d3 = _mma_bf16_m16n8k16(ql2, qh2, ql3, qh3, x2, x3, d0, d1, d2, d3)
                    d0, d1, d2, d3 = _mma_bf16_m16n8k16(ql4, qh4, ql5, qh5, x4, x5, d0, d1, d2, d3)
                    d0, d1, d2, d3 = _mma_bf16_m16n8k16(ql6, qh6, ql7, qh7, x6, x7, d0, d1, d2, d3)
                if const_expr(ci + 1 < CH_W):
                    wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7
                    if const_expr(NT >= 16):
                        wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = (
                            nh0,
                            nh1,
                            nh2,
                            nh3,
                            nh4,
                            nh5,
                            nh6,
                            nh7,
                        )
                    if const_expr(SUB == 2):
                        ql0, ql1, ql2, ql3, ql4, ql5, ql6, ql7 = (
                            nql0,
                            nql1,
                            nql2,
                            nql3,
                            nql4,
                            nql5,
                            nql6,
                            nql7,
                        )
                        qh0, qh1, qh2, qh3, qh4, qh5, qh6, qh7 = (
                            nqh0,
                            nqh1,
                            nqh2,
                            nqh3,
                            nqh4,
                            nqh5,
                            nqh6,
                            nqh7,
                        )

        if const_expr(SK > 1):
            _st_shared_v4_f32(ssk_base + Int32((warp * 32 + lane) * 16), c0, c1, c2, c3)
            if const_expr(SUB == 2):
                _st_shared_v4_f32(ssk_base + Int32(((SK + warp) * 32 + lane) * 16), d0, d1, d2, d3)
            cute.arch.sync_threads()

        if const_expr(self.tree_red):
            G1: cutlass.Constexpr = 5 if SK == 20 else 2
            F1: cutlass.Constexpr = SK // G1
            if warp < G1:
                t0, t1, t2, t3 = _ld_shared_v4_f32(ssk_base + Int32((warp * 32 + lane) * 16))
                for j in cutlass.range_constexpr(F1 - 1):
                    u0, u1, u2, u3 = _ld_shared_v4_f32(
                        ssk_base + Int32(((warp + (j + 1) * G1) * 32 + lane) * 16)
                    )
                    t0 = t0 + u0
                    t1 = t1 + u1
                    t2 = t2 + u2
                    t3 = t3 + u3
                _st_shared_v4_f32(ssk_base + Int32((warp * 32 + lane) * 16), t0, t1, t2, t3)
            cute.arch.sync_threads()
            RED_N: cutlass.Constexpr = G1
        else:
            RED_N: cutlass.Constexpr = SK

        if warp < SUB:
            sub_idx = warp
            sk_off = sub_idx * Int32(SK * 32 * 16)
            out_smem = sout_base + sub_idx * Int32(256)
            if const_expr(SK > 1):
                s0, s1, s2, s3 = _ld_shared_v4_f32(ssk_base + sk_off + Int32(lane * 16))
                for k_i in cutlass.range_constexpr(RED_N - 1):
                    u0, u1, u2, u3 = _ld_shared_v4_f32(
                        ssk_base + sk_off + Int32(((k_i + 1) * 32 + lane) * 16)
                    )
                    s0 = s0 + u0
                    s1 = s1 + u1
                    s2 = s2 + u2
                    s3 = s3 + u3
            else:
                s0, s1, s2, s3 = c0, c1, c2, c3

            if (2 * q) < M:
                _st_shared_bf16_from_f32(out_smem + Int32(((2 * q) * 16 + r) * 2), s0)
                if const_expr(NT >= 16):
                    _st_shared_bf16_from_f32(out_smem + Int32(((2 * q) * 16 + r + 8) * 2), s2)
            if (2 * q + 1) < M:
                _st_shared_bf16_from_f32(out_smem + Int32(((2 * q + 1) * 16 + r) * 2), s1)
                if const_expr(NT >= 16):
                    _st_shared_bf16_from_f32(out_smem + Int32(((2 * q + 1) * 16 + r + 8) * 2), s3)
            _warp_sync()

            tile_col0 = row0 + sub_idx * Int32(16)
            if const_expr(NT >= 16):
                if lane < Int32(2 * M):
                    m_row = lane // Int32(2)
                    half = lane % Int32(2)
                    col_off = half * Int32(8)
                    g_col = tile_col0 + col_off
                    if (n_rows & Int32(7)) == Int32(0) and (g_col + Int32(8)) <= n_rows:
                        v0, v1, v2, v3 = _ld_shared_v4_b32(
                            out_smem + Int32((m_row * Int32(16) + col_off) * 2)
                        )
                        _st_global_v4_b32(
                            out_ptr + Int64((m_row * n_rows + g_col) * Int32(2)), v0, v1, v2, v3
                        )
                    else:
                        cc = Int32(0)
                        while cc < Int32(8):
                            if (g_col + cc) < n_rows:
                                _ld_shared_b16_st_global_b16(
                                    out_smem + Int32((m_row * Int32(16) + col_off + cc) * 2),
                                    out_ptr + Int64((m_row * n_rows + g_col + cc) * Int32(2)),
                                )
                            cc = cc + Int32(1)
            else:
                if lane < Int32(M):
                    m_row = lane
                    if (n_rows & Int32(7)) == Int32(0) and (tile_col0 + Int32(8)) <= n_rows:
                        v0, v1, v2, v3 = _ld_shared_v4_b32(
                            out_smem + Int32((m_row * Int32(16)) * 2)
                        )
                        _st_global_v4_b32(
                            out_ptr + Int64((m_row * n_rows + tile_col0) * Int32(2)), v0, v1, v2, v3
                        )
                    else:
                        cc = Int32(0)
                        while cc < Int32(8):
                            if (tile_col0 + cc) < n_rows:
                                _ld_shared_b16_st_global_b16(
                                    out_smem + Int32((m_row * Int32(16) + cc) * 2),
                                    out_ptr + Int64((m_row * n_rows + tile_col0 + cc) * Int32(2)),
                                )
                            cc = cc + Int32(1)


# =============================================================================
# Dispatch table & compilation cache
# =============================================================================


def plan_inproj_v8(m: int, n: int, k: int) -> Tuple[int, int, int, int, str, bool]:
    """Return ``(n_tile, split_k, preload_chunks, maxrregcount, early_pdl, tree_red)``
    tuned on GB300 (SM103, 152 SMs, 48-layer cold-L2 chained & interleaved PDL=1 ABBA).

    Every certified Qwen3.8 trunk ``in_proj`` shape fits in ONE single resident wave (<= 136 CTAs
    <= 152 SMs) with 100% of static K-weights preloaded into registers before ``griddepcontrol.wait``:
      - ``(2064, 2560)`` (TEP8 GDN, 36L): ``nt=16, sk=8, pre=5, mr=96`` (129 CTAs, 2.15/2.22 us/L)
      - ``(2816, 2560)`` (TEP8 Attn, 12L): ``nt=32, sk=20, pre=2, mr=64`` (88 CTAs, 2.48/2.56 us/L)
      - ``(4120, 2560)`` (TEP4 GDN, 36L): ``nt=32, sk=20, pre=2, mr=64`` (129 CTAs, 3.55/3.58 us/L)
      - ``(4352, 2560)`` (TEP4 Attn, 12L): ``nt=32, sk=20, pre=2, mr=64`` (136 CTAs, 3.75/3.82 us/L)
    """
    if k == 2560:
        if n <= 2432:
            return (16, 8, 5, 96, "before_wait", False)
        return (32, 20, 2, 64, "before_wait", False)
    # General K % 64 == 0 fallback
    chunks = k // 64
    for sk in (8, 5, 4, 2, 1):
        if chunks % sk == 0:
            pre = min(2, chunks // sk)
            return (16, sk, pre, 64, "before_wait", False)
    return (16, 1, 1, 64, "before_wait", False)


@functools.lru_cache(maxsize=None)
def _compiled_inproj_v8(
    dev_idx: int,
    m: int,
    k: int,
    n_tile: int,
    split_k: int,
    preload_chunks: int,
    pdl: bool,
    early_pdl: str,
    tree_red: bool,
    maxr: int,
):
    kern = _Bf16InProjV8PdlKernel(
        m=m,
        k=k,
        n_tile=n_tile,
        split_k=split_k,
        preload_chunks=preload_chunks,
        pdl=pdl,
        early_pdl=early_pdl,
        tree_red=tree_red,
    )
    with torch.cuda.device(dev_idx):
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
        z64 = Int64(0)
        return cute_ext.compile(
            kern,
            z64,
            z64,
            z64,
            Int32(0),
            stream,
            options=f"--ptxas-options -maxrregcount={maxr}",
        )


def _align_mat_a(x: torch.Tensor) -> torch.Tensor:
    if (
        not x.is_contiguous()
        or x.data_ptr() % 32 != 0
        or (x.shape[0] > 1 and (x.stride(0) * x.element_size()) % 32 != 0)
    ):
        return x.clone(memory_format=torch.contiguous_format)
    return x


def bf16_inproj_v8_pdl(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    pdl: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ``mat_a @ mat_b`` in BF16 (FP32 accumulation) with SM103 256-bit ld.v8 PDL GEMV.

    Drop-in for ``low_m_bf16_mm`` at ``1 <= M <= 8``: ``mat_a`` is row-major ``[M, K]`` BF16,
    ``mat_b`` is column-major ``[K, N]`` BF16 (``weight.t()`` of a contiguous ``[N, K]`` weight).
    """
    assert mat_a.dtype == torch.bfloat16 and mat_b.dtype == torch.bfloat16, "bf16 operands only"
    assert mat_a.dim() == 2 and mat_b.dim() == 2
    assert mat_a.is_cuda and mat_b.is_cuda and mat_a.device == mat_b.device, (
        "operands must be on the same CUDA device"
    )
    m, k = mat_a.shape
    k_b, n = mat_b.shape
    assert k == k_b and k % 64 == 0 and 0 <= m <= MAX_ROWS and n >= 1
    assert mat_b.stride(0) == 1 and mat_b.stride(1) == k, "mat_b must be dense col-major [K, N]"
    assert mat_b.data_ptr() % 32 == 0, "mat_b must be 32-byte aligned"

    dev = mat_a.device
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    else:
        assert (
            out.shape == (m, n)
            and out.dtype == torch.bfloat16
            and out.is_contiguous()
            and out.device == dev
        )
        assert out.data_ptr() % 16 == 0, "out must be 16-byte aligned"
    if m == 0:
        return out

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if not _is_sm103(dev_idx):
        raise RuntimeError(
            f"bf16_inproj_v8_pdl requires SM103, got {torch.cuda.get_device_capability(dev_idx)}"
        )
    mat_a = _align_mat_a(mat_a)
    use_pdl = bool(pdl and get_env_enable_pdl())
    n_tile, split_k, preload_chunks, maxr, early_pdl, tree_red = plan_inproj_v8(m, n, k)
    fn = _compiled_inproj_v8(
        dev_idx, m, k, n_tile, split_k, preload_chunks, use_pdl, early_pdl, tree_red, maxr
    )
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(
        Int64(mat_a.data_ptr()),
        Int64(mat_b.data_ptr()),
        Int64(out.data_ptr()),
        Int32(n),
        stream,
    )
    return out


def precompile_inproj_v8(
    rows: Tuple[int, ...] = (4, 8),
    shapes: Tuple[Tuple[int, int], ...] = (
        (2064, 2560),
        (2816, 2560),
        (4120, 2560),
        (4352, 2560),
    ),
    pdl: bool = True,
    device: Optional[torch.device | int] = None,
) -> None:
    """Warm the CuTe DSL compilation cache before CUDA-graph capture."""
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, int):
        dev_idx = device
    else:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    use_pdl = bool(pdl and get_env_enable_pdl())
    for n, k in shapes:
        for m in rows:
            n_tile, split_k, preload_chunks, maxr, early_pdl, tree_red = plan_inproj_v8(m, n, k)
            _compiled_inproj_v8(
                dev_idx, m, k, n_tile, split_k, preload_chunks, use_pdl, early_pdl, tree_red, maxr
            )


def _cell(why: str, m: int, n: int, k: int, pdl: bool = True) -> Cell:
    return Cell(why=why, spec=dict(m=m, n=n, k=k, pdl=pdl))


class Bf16InProjV8Pdl(OpWrapper):
    """SM103 256-bit ld.v8 register-direct BF16 trunk ``in_proj`` PDL GEMV (M = 1..8)."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        _cell("TEP8 GDN in_proj M=4 (b=1 MTP-3 verify), PDL on", 4, 2064, 2560),
        _cell("TEP8 GDN in_proj M=8 (b=2 MTP-3 verify), PDL on", 8, 2064, 2560),
        _cell("TEP8 Attn in_proj M=4 (b=1 MTP-3 verify), PDL on", 4, 2816, 2560),
        _cell("TEP8 Attn in_proj M=8 (b=2 MTP-3 verify), PDL on", 8, 2816, 2560),
        _cell("TEP4 GDN in_proj M=4 (4120 % 16 == 8 tail), PDL on", 4, 4120, 2560),
        _cell("TEP4 GDN in_proj M=8 (4120 % 16 == 8 tail), PDL on", 8, 4120, 2560),
        _cell("TEP4 Attn in_proj M=4 (b=1 MTP-3 verify), PDL on", 4, 4352, 2560),
        _cell("TEP4 Attn in_proj M=8 (b=2 MTP-3 verify), PDL on", 8, 4352, 2560),
        _cell("TEP8 GDN in_proj M=1 (single-row decode), PDL on", 1, 2064, 2560),
        _cell("TEP4 GDN in_proj M=4, PDL off", 4, 4120, 2560, pdl=False),
    )

    note = """
    Drop-in for ``low_m_bf16_mm`` on the 48-layer Qwen3.8 trunk ``in_proj`` projections at
    ``1 <= M <= 8`` on SM103 (GB300). Gated behind default-off
    ``TRTLLM_QWEN4_EXP_INPROJ_V8_GEMV=1``. Preloads static weights into registers via 256-bit
    ``ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32`` prior to ``griddepcontrol.wait``;
    reads ``mat_a`` and writes ``out`` strictly after ``griddepcontrol.wait``.
    """

    def __call__(self, mat_a: torch.Tensor, mat_b: torch.Tensor, pdl: bool = True) -> torch.Tensor:
        return bf16_inproj_v8_pdl(mat_a, mat_b, pdl=pdl)

    def reference(self, mat_a: torch.Tensor, mat_b: torch.Tensor, pdl: bool = True) -> torch.Tensor:
        with true_fp32_matmul():
            return (mat_a.float() @ mat_b.float()).to(mat_a.dtype)

    def is_valid(self, mat_a: torch.Tensor, mat_b: torch.Tensor, pdl: bool = True) -> None:
        assert mat_a.dtype == torch.bfloat16 and mat_b.dtype == torch.bfloat16, "bf16 operands only"
        assert mat_a.dim() == 2 and mat_b.dim() == 2
        assert mat_a.is_contiguous(), "mat_a must be dense row-major [M, K]"
        assert 1 <= mat_a.shape[0] <= MAX_ROWS, f"M={mat_a.shape[0]} outside 1..{MAX_ROWS}"
        assert mat_b.shape[0] == mat_a.shape[1], "inner dimensions differ"
        assert mat_a.shape[1] % 64 == 0, f"K={mat_a.shape[1]} must be a multiple of 64"
        assert mat_b.stride(0) == 1 and mat_b.stride(1) == mat_b.shape[0], (
            "mat_b must be dense column-major [K, N] (e.g. weight.t())"
        )
        assert mat_b.data_ptr() % 32 == 0 and mat_b.shape[1] >= 1


bf16_inproj_v8_pdl_op = Bf16InProjV8Pdl()


__all__ = [
    "Bf16InProjV8Pdl",
    "CERTIFIED_SHAPES",
    "INPROJ_V8_GEMV_ENV",
    "MAX_ROWS",
    "bf16_inproj_v8_pdl",
    "bf16_inproj_v8_pdl_op",
    "inproj_v8_gemv_enabled",
    "plan_inproj_v8",
    "precompile_inproj_v8",
    "supports_inproj_v8",
]
