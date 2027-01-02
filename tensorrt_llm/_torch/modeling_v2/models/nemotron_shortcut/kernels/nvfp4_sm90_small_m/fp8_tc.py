# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibrated FP8 projections of few tokens on Hopper (SM90), in one CuTe DSL kernel.

The kernel computes, for BF16 ``x`` ``[M, K]`` and up to three E4M3 weights ``W_s``
``[N_s, K]`` with scalar FP32 scales ``s_x`` (input) and ``s_w`` (weight) each:

    out[:, rows of s] = bf16(e4m3(x * (1 / s_x)) @ W_s.T * s_x * s_w)

and writes the segments side by side into one BF16 ``[M, sum N_s]`` output. The activation
quantization is the one of ``static_quantize_e4m3_per_tensor``: ``1 / s_x`` rounded once,
the FP32 product rounded once to E4M3 with ``cvt.rn.satfinite``. The kernel does it in
registers, so the step runs one launch instead of a quantization kernel and a GEMM.

Each CTA computes 16 output columns (weight rows) of one segment for all M tokens. Its warps
divide K in steps of 64. Each lane loads 16 contiguous E4M3 weights of two rows and 16
contiguous BF16 activations of each token row it holds, decodes both to FP16 exactly and
multiplies them with ``mma.sync.m16n8k16`` (``A`` = weights, ``B`` = activations), so the
products are exact and the sum is in FP32. The weights and the activations of one lane use
the same order of K inside the MMA fragments, so the K order needs no shuffle. Shared memory
adds the FP32 partial sums of the warps in a fixed order, and one thread writes each output
element: the kernel has no atomics, and two calls on the same input give the same bits.

`precompile` compiles the variants at load, before CUDA graph capture. `run` raises
RuntimeError for a variant that `precompile` did not compile.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:  # Earlier CuTe DSL releases have the allocator in cutlass.utils.
    from cutlass.utils import SmemAllocator

__all__ = ["MAX_SEGMENTS", "TILE_N", "precompile", "run"]

#: Weights that one launch reads, each with its own scales.
MAX_SEGMENTS = 3
#: Output columns (weight rows) of one CTA: the M of one m16n8k16 MMA.
TILE_N = 16
#: K of one warp step: four MMAs of K=16 over 16 contiguous values of each of 4 lanes.
_WARP_K = 64
#: Row stride of the FP32 partial sums in shared memory, in elements. 20 keeps the MMA stores
#: of one warp on 32 different banks.
_PART_STRIDE = 20
#: Compile options of the kernel.
_COMPILE_OPTIONS = "--opt-level 3 --gpu-arch sm_90a"
#: Compiled launchers, keyed by (m_tiles, num_warps).
_COMPILED: dict[tuple[int, int], Any] = {}


@dsl_user_op
def _ld_v4_u32(addr: Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [Uint64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _ld_f32(addr: Uint64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Uint64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _div_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE round-to-nearest ``a / b``, as ``1.0f / s`` of the native quantization kernel."""
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3x4_to_f16x2_pair(w4: Uint32, *, loc=None, ip=None):
    """Four E4M3 bytes to (f16x2 of bytes 0 and 1, f16x2 of bytes 2 and 3), exactly.

    Every finite E4M3 value, subnormals included, is exact in FP16. The lower byte goes to
    the lower half.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type, Uint32.mlir_type]),
        [Uint32(w4).ir_value(loc=loc, ip=ip)],
        """{
        .reg .b16 lo, hi;
        mov.b32 {lo, hi}, $2;
        cvt.rn.f16x2.e4m3x2 $0, lo;
        cvt.rn.f16x2.e4m3x2 $1, hi;
        }""",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _quantize_bf16x2_to_f16x2(x2: Uint32, factor: Float32, *, loc=None, ip=None) -> Uint32:
    """Two BF16 activations to the f16x2 of ``e4m3(x * factor)``, as the native quantization.

    Each BF16 value widens to FP32 exactly, the product rounds once to FP32 and then once to
    E4M3 with saturation to +-448 (NaN stays NaN). The E4M3 value is exact in FP16. The
    lower half stays the lower half.
    """
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Uint32(x2).ir_value(loc=loc, ip=ip), Float32(factor).ir_value(loc=loc, ip=ip)],
            """{
            .reg .b32 lo, hi;
            .reg .b16 q;
            shl.b32 lo, $1, 16;
            and.b32 hi, $1, 0xffff0000;
            mul.rn.f32 lo, lo, $2;
            mul.rn.f32 hi, hi, $2;
            cvt.rn.satfinite.e4m3x2.f32 q, hi, lo;
            cvt.rn.f16x2.e4m3x2 $0, q;
            }""",
            "=r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mma_m16n8k16_f16(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Float32.mlir_type] * 4),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _st_bf16(addr: Uint64, v: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint64(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tst.global.b16 [$0], h;\n\t}",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Fp8SmallMTcKernel:
    """One CTA for each 16 weight rows of one segment, for ``8 * m_tiles`` or fewer tokens.

    ``num_warps`` warps divide K in steps of 64; shared memory adds their partial sums.
    """

    def __init__(self, m_tiles: int, num_warps: int) -> None:
        self.m_tiles = m_tiles
        self.num_warps = num_warps
        self.bm = 8 * m_tiles

    @cute.kernel
    def kernel(
        self,
        x_ptr: Uint64,
        out_ptr: Uint64,
        w0_ptr: Uint64,
        w1_ptr: Uint64,
        w2_ptr: Uint64,
        si0_ptr: Uint64,
        si1_ptr: Uint64,
        si2_ptr: Uint64,
        sw0_ptr: Uint64,
        sw1_ptr: Uint64,
        sw2_ptr: Uint64,
        end0: Int32,
        end1: Int32,
        m_dim: Int32,
        n_total: Int32,
        k_dim: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid // Int32(32)
        lane = tid & Int32(31)
        gid = lane // Int32(4)
        tid4 = lane & Int32(3)

        smem = SmemAllocator()
        # Partial sums [num_warps, bm, _PART_STRIDE]; columns 0..15 hold the 16 weight rows.
        part = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.num_warps * self.bm * _PART_STRIDE,)),
            byte_alignment=16,
        )

        # Segment s holds the output columns [end_{s-1}, end_s); each is a multiple of 16, so
        # the 16 columns of this CTA lie in one segment.
        row0 = cta * Int32(TILE_N)
        w_ptr = w0_ptr
        si_ptr = si0_ptr
        sw_ptr = sw0_ptr
        seg_row0 = Int32(0)
        if row0 >= end0:
            w_ptr = w1_ptr
            si_ptr = si1_ptr
            sw_ptr = sw1_ptr
            seg_row0 = end0
        if row0 >= end1:
            w_ptr = w2_ptr
            si_ptr = si2_ptr
            sw_ptr = sw2_ptr
            seg_row0 = end1
        in_scale = _ld_f32(si_ptr)
        w_scale = _ld_f32(sw_ptr)
        factor = _div_rn_f32(Float32(1.0), in_scale)

        k_u64 = Uint64(k_dim)
        w_lo_base = w_ptr + Uint64(row0 - seg_row0 + gid) * k_u64
        w_hi_base = w_lo_base + Uint64(8) * k_u64
        x_row_bytes = k_u64 * Uint64(2)
        x_row_base = []
        for mt in cutlass.range_constexpr(self.m_tiles):
            x_row_base.append(x_ptr + Uint64(Int32(mt * 8) + gid) * x_row_bytes)

        c0 = [Float32(0.0) for _ in range(self.m_tiles)]
        c1 = [Float32(0.0) for _ in range(self.m_tiles)]
        c2 = [Float32(0.0) for _ in range(self.m_tiles)]
        c3 = [Float32(0.0) for _ in range(self.m_tiles)]

        # K % 64 == 0, so the loop condition is the same for the 32 lanes of a warp, as the
        # MMAs need.
        k_step = Int32(self.num_warps * _WARP_K)
        k_col = warp * Int32(_WARP_K) + tid4 * Int32(16)
        while k_col < k_dim:
            wl0, wl1, wl2, wl3 = _ld_v4_u32(w_lo_base + Uint64(k_col))
            wh0, wh1, wh2, wh3 = _ld_v4_u32(w_hi_base + Uint64(k_col))
            wl = (wl0, wl1, wl2, wl3)
            wh = (wh0, wh1, wh2, wh3)

            # Token rows at or past M load nothing; their zeros give output columns that the
            # epilogue does not store.
            xs = []
            for mt in cutlass.range_constexpr(self.m_tiles):
                xa0, xa1, xa2, xa3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                xb0, xb1, xb2, xb3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if Int32(mt * 8) + gid < m_dim:
                    x_addr = x_row_base[mt] + Uint64(k_col) * Uint64(2)
                    xa0, xa1, xa2, xa3 = _ld_v4_u32(x_addr)
                    xb0, xb1, xb2, xb3 = _ld_v4_u32(x_addr + Uint64(16))
                xs.append((xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3))

            # MMA j covers K = k_col + 4j .. k_col + 4j + 3 of each lane: the A fragment
            # pairs (a0, a2) hold weight bytes 4j..4j+3 of the lower row and (a1, a3) of the
            # upper row; the B pair (b0, b1) holds activations 4j..4j+3 of the lane's token.
            for j in cutlass.range_constexpr(4):
                a0, a2 = _e4m3x4_to_f16x2_pair(wl[j])
                a1, a3 = _e4m3x4_to_f16x2_pair(wh[j])
                for mt in cutlass.range_constexpr(self.m_tiles):
                    b0 = _quantize_bf16x2_to_f16x2(xs[mt][2 * j], factor)
                    b1 = _quantize_bf16x2_to_f16x2(xs[mt][2 * j + 1], factor)
                    c0[mt], c1[mt], c2[mt], c3[mt] = _mma_m16n8k16_f16(
                        a0, a1, a2, a3, b0, b1, c0[mt], c1[mt], c2[mt], c3[mt]
                    )
            k_col = k_col + k_step

        # C fragment: c0/c1 are weight row gid for tokens tid4*2 and tid4*2+1, c2/c3 row gid+8.
        for mt in cutlass.range_constexpr(self.m_tiles):
            m0 = Int32(mt * 8) + tid4 * Int32(2)
            base = (warp * Int32(self.bm) + m0) * Int32(_PART_STRIDE) + gid
            part[base] = c0[mt]
            part[base + Int32(_PART_STRIDE)] = c1[mt]
            part[base + Int32(8)] = c2[mt]
            part[base + Int32(_PART_STRIDE + 8)] = c3[mt]

        cute.arch.sync_threads()

        # One thread for each (token, column): the warps' partial sums in a fixed order, then
        # the two scales in the order of the reference. Consecutive threads write consecutive
        # columns of one output row.
        n_threads = Int32(self.num_warps * 32)
        elem = tid
        while elem < Int32(self.bm * TILE_N):
            ml = elem // Int32(TILE_N)
            rl = elem % Int32(TILE_N)
            if ml < m_dim:
                total = Float32(0.0)
                for w_i in cutlass.range_constexpr(self.num_warps):
                    total = total + part[(Int32(w_i * self.bm) + ml) * Int32(_PART_STRIDE) + rl]
                value = total * in_scale
                value = value * w_scale
                _st_bf16(
                    out_ptr + (Uint64(ml) * Uint64(n_total) + Uint64(row0 + rl)) * Uint64(2),
                    value,
                )
            elem = elem + n_threads

    @cute.jit
    def __call__(
        self,
        x_ptr: Uint64,
        out_ptr: Uint64,
        w0_ptr: Uint64,
        w1_ptr: Uint64,
        w2_ptr: Uint64,
        si0_ptr: Uint64,
        si1_ptr: Uint64,
        si2_ptr: Uint64,
        sw0_ptr: Uint64,
        sw1_ptr: Uint64,
        sw2_ptr: Uint64,
        end0: Int32,
        end1: Int32,
        m_dim: Int32,
        n_total: Int32,
        k_dim: Int32,
        grid_n: Int32,
        stream: cuda_driver.CUstream,
    ) -> None:
        self.kernel(
            x_ptr,
            out_ptr,
            w0_ptr,
            w1_ptr,
            w2_ptr,
            si0_ptr,
            si1_ptr,
            si2_ptr,
            sw0_ptr,
            sw1_ptr,
            sw2_ptr,
            end0,
            end1,
            m_dim,
            n_total,
            k_dim,
        ).launch(grid=(grid_n, 1, 1), block=(self.num_warps * 32, 1, 1), stream=stream)


Fp8SmallMTcKernel.kernel.set_name_prefix(
    Fp8SmallMTcKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def precompile(device: torch.device, configs: Iterable[tuple[int, int]]) -> None:
    """Compile the ``(m_tiles, num_warps)`` variants in ``configs`` on ``device``.

    Call this at load, before CUDA graph capture. A variant that is already compiled is not
    compiled again.
    """
    with torch.cuda.device(device):
        stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
        for m_tiles, num_warps in sorted(set(configs)):
            if (m_tiles, num_warps) in _COMPILED:
                continue
            _COMPILED[m_tiles, num_warps] = cute.compile(
                Fp8SmallMTcKernel(m_tiles, num_warps),
                *(Uint64(0),) * 11,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(1),
                stream,
                options=_COMPILE_OPTIONS,
            )


def run(
    config: tuple[int, int],
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    input_scales: Sequence[torch.Tensor],
    weight_scales: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Return the BF16 ``[M, sum N_s]`` projection of the module docstring.

    ``x`` is a contiguous, 16-byte aligned BF16 ``[M, K]`` with ``M <= 8 * m_tiles``; each
    weight a contiguous, 16-byte aligned E4M3 ``[N_s, K]`` with ``N_s % 16 == 0``; K % 64 == 0;
    each scale an FP32 tensor with one element. The op of ``ops/gemm`` checks these.
    """
    launcher = _COMPILED.get(config)
    if launcher is None:
        raise RuntimeError(
            f"the FP8 small-M kernel variant {config} is not compiled; call precompile() at load"
        )
    rows, k = x.shape
    n_rows = [weight.shape[0] for weight in weights]
    n_total = sum(n_rows)
    # Segment ends; the ends of absent segments are n_total, so no CTA selects them.
    ends = [sum(n_rows[: s + 1]) for s in range(len(n_rows))]
    ends += [n_total] * (MAX_SEGMENTS - len(ends))
    missing = MAX_SEGMENTS - len(n_rows)
    w_ptrs = [Uint64(t.data_ptr()) for t in weights] + [Uint64(0)] * missing
    si_ptrs = [Uint64(t.data_ptr()) for t in input_scales] + [Uint64(0)] * missing
    sw_ptrs = [Uint64(t.data_ptr()) for t in weight_scales] + [Uint64(0)] * missing
    out = torch.empty((rows, n_total), dtype=torch.bfloat16, device=x.device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    launcher(
        Uint64(x.data_ptr()),
        Uint64(out.data_ptr()),
        *w_ptrs,
        *si_ptrs,
        *sw_ptrs,
        Int32(ends[0]),
        Int32(ends[1]),
        Int32(rows),
        Int32(n_total),
        Int32(k),
        Int32(n_total // TILE_N),
        stream,
    )
    return out
