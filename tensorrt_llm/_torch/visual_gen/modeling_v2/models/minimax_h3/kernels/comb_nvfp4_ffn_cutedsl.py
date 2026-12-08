# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 Blackwell SM100 CuTe-DSL fused NVFP4 gate_up + SwiGLU + static NVFP4 quant kernel.

Built on Kernel Factory ``comb-nvfp4-ffn`` Round 2 (``minimax_h3_n224_double_sfa_bank``,
``candidate_id=32e36dc252180d01234c555a3e6d9b87b52c7bd0bf0564724400ea1935f371e0``,
``source_hash=8bb77b07bfb5902c15a83e80cdeb17a26950bbb992e97a197fe42729f20ae1ae``,
``1.7682 ms`` on B200, ``41/41`` correct):
- Preserves the full Round 2 ``tcgen05`` 2-CTA ``256x224x256`` mainloop (non-overlapping
  2-stage TMEM accumulators at ``ACC_STRIDE=224``, double-banked SFA in TMEM ``SF_START=448``,
  dedicated SFB multicast producer warp, pair-credited 6-stage A/B ring, persistent 74-cluster
  ``M_RASTER_GROUP=37`` schedule with register-carried coalesced 32-bit ``out_sf`` writes).
- Upgrades ONLY the epilogue math to live-PTX stock-matched instructions so E2E 49-step
  diffusion matches stock numerics without LPIPS drift:
  1. Multiply raw FP32 TMEM accumulators ``rG, rU`` by ``alpha`` and round to BF16
     (matching stock ``nvfp4_gemm(..., torch.bfloat16)`` output) before SwiGLU.
  2. Compute SwiGLU via verbatim stock Triton ``_swiglu_kernel.ptx``:
     ``mul.rn.f32x2(g, 0fBFB8AA3B) -> ex2.approx.f32 -> add.rn.f32x2(e, 1.0) ->
     div.full.f32(1.0, d) -> mul.rn.f32x2(g, s) -> mul.rn.f32x2(p, u) -> cvt.rn.bf16x2.f32``.
  3. Compute NVFP4 block scale & E2M1 pack via verbatim TRT-LLM ``quantization.cuh:499-534``:
     ``rcp6 = rcp.approx.ftz.f32(6.0f)``, ``rcp_gs = rcp.approx.ftz.f32(gs)``,
     ``sf = cvt.rn.satfinite.e4m3x2.f32(0.0f, gs * (vmax * rcp6))``,
     ``os = (vmax != 0) ? rcp.approx.ftz.f32(sff * rcp_gs) : 0.0f``,
     ``mul.rn.f32x2`` + ``cvt.rn.satfinite.e2m1x2.f32``.

Wrapped in an opaque ``torch.library.custom_op("trtllm::minimax_h3_v2_comb_nvfp4_ffn_cutedsl")``
with ``register_fake`` and ``torch.Tag.needs_fixed_stride_order`` for ``torch.compile`` and
CUDA-graph compatibility.
"""

import threading

import torch

from tensorrt_llm._utils import is_blackwell_datacenter

try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100
    import cutlass.utils.blockscaled_layout as scales
    from cutlass._mlir.dialects import arith, llvm
    from cutlass.cute.nvgpu import tcgen05
    from cutlass.cute.runtime import from_dlpack, make_fake_stream
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.experimental import cuda as tensor_map

    _CUTE_AVAILABLE = True
except ImportError:
    _CUTE_AVAILABLE = False

try:
    _IS_SM100_DATACENTER: bool = bool(
        _CUTE_AVAILABLE and torch.cuda.is_available() and is_blackwell_datacenter()
    )
except Exception:
    _IS_SM100_DATACENTER = False

# Fixed MiniMax-H3 FFN geometry and r02 2-CTA tile configuration
K = 5376
K_HALF = K // 2  # 2688
PROJECTION_N = 14336
N2 = 2 * PROJECTION_N  # 28672
SF_VEC = 16
SF_K = K // SF_VEC  # 336
OSF_K = PROJECTION_N // SF_VEC  # 896
OUT_ROW_BYTES = PROJECTION_N // 2  # 7168
SF_B_LEN = N2 * SF_K  # 9,633,792

PANEL_ROWS = 128
PAIR_N = 112
N_TILES = PROJECTION_N // PAIR_N  # 128
assert PROJECTION_N % PAIR_N == 0
TILE_K = 256
TILE = (256, 2 * PAIR_N, TILE_K)  # (256, 224, 256)
K_STAGES = K // TILE_K  # 21
CLUSTER = (2, 1, 1)
AB_STAGES = 6
PAIR_STAGES = AB_STAGES // 2  # 3
ACC_STAGES = 2
M_RASTER_GROUP = 37
PERSISTENT_CLUSTERS = 74
SFA_COLS = (TILE_K // 64) * 4  # 16
SFB_COLS = (TILE_K // 64) * 8  # 32
ACC_STRIDE = TILE[1]  # 224
SF_START = ACC_STAGES * ACC_STRIDE  # 448
assert SF_START + 2 * SFA_COLS + SFB_COLS <= 512

A_BYTES = PANEL_ROWS * (TILE_K // 2)  # 16,384
B_BYTES = PAIR_N * (TILE_K // 2)  # 14,336
SF_ATOM_BYTES = 512
SF_ATOMS_PER_PANEL = K // 64  # 84
SF_ATOMS_PER_COPY = TILE_K // 64  # 4
SF_BYTES = SF_ATOM_BYTES * SF_ATOMS_PER_COPY  # 2,048
# Each peer contributes A, B and SFA. The paired SFB transfer reaches both peers.
STAGE_TX_BYTES = 2 * (A_BYTES + B_BYTES + 3 * SF_BYTES)

# Panel preparation constants (from r02 normalize_panels.py)
ROWS_PER_SIDE = PANEL_ROWS
PREP_THREADS = 256
ROWS_B = N2
SCALE_BYTES_PER_SIDE = ROWS_PER_SIDE * SF_K  # 43,008
FP4_BYTES_PER_ROW = K_HALF  # 2,688
CHUNKS_PER_ROW = FP4_BYTES_PER_ROW // 16  # 168
GATE_ROWS = PROJECTION_N
GATE_TILE = PAIR_N  # 112
PAIRED_TILE = 2 * GATE_TILE  # 224
PACKED_PANEL_ROWS = 256
SF_ATOM_COUNT = SF_ATOMS_PER_PANEL  # 84
PACKED_SB_BYTES = 2 * N_TILES * SF_ATOM_BYTES * SF_ATOMS_PER_PANEL  # 11,010,048


def _pad_up(v: int, m: int) -> int:
    return ((v + m - 1) // m) * m


if _CUTE_AVAILABLE:
    FP4 = cutlass.Float4E2M1FN
    SF = cutlass.Float8E4M3FN

    # ----------------------------------------------------------------------------------------------
    # Live-PTX Stock-Matched Epilogue Helpers (v3: native NVVM div.full.f32 + unroll=1, 0 spills)
    # ----------------------------------------------------------------------------------------------
    @dsl_user_op
    def _rcp_approx_ftz(val, *, loc=None, ip=None):
        """Live hardware ``rcp.approx.ftz.f32`` matching TRT-LLM ``quantization.cuh:499-506``."""
        return cutlass.Float32(
            llvm.inline_asm(
                T.f32(),
                [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
                "rcp.approx.ftz.f32 $0, $1;",
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _stock_nvfp4_scale(vmax, gs, rcp6, rcp_gs, *, loc=None, ip=None):
        """Verbatim TRT-LLM ``quantization.cuh:499-506`` scale byte and inverse ``outputScale``.

        Computes:
          sf_in = mul.rn.f32(gs, mul.rn.f32(vmax, rcp6))
          sf    = cvt.rn.satfinite.e4m3x2.f32(0.0f, sf_in)
          os    = (vmax != 0.0f) ? rcp.approx.ftz.f32(mul.rn.f32(float(sf), rcp_gs)) : 0.0f
        """
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32(), T.f32()]),
            [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (vmax, gs, rcp6, rcp_gs)],
            """{
                .reg .f32 t, sf_in, sff, denom, os;
                .reg .b16 sf16, hl, hh;
                .reg .b32 h2;
                .reg .pred p_nz;
                mul.rn.f32 t, $2, $4;
                mul.rn.f32 sf_in, $3, t;
                cvt.rn.satfinite.e4m3x2.f32 sf16, 0f00000000, sf_in;
                cvt.rn.f16x2.e4m3x2 h2, sf16;
                mov.b32 {hl, hh}, h2;
                cvt.f32.f16 sff, hl;
                mul.rn.f32 denom, sff, $5;
                rcp.approx.ftz.f32 os, denom;
                setp.neu.f32 p_nz, $2, 0f00000000;
                selp.f32 $1, os, 0f00000000, p_nz;
                cvt.u32.u16 $0, sf16;
            }""",
            "=&r,=&f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _pack_e2m1(v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None):
        """Pack 8 scaled FP32 values into 8 E2M1 nibbles (v0 in low nibble)."""
        return cutlass.Uint32(
            llvm.inline_asm(
                T.i32(),
                [
                    cutlass.Float32(v).ir_value(loc=loc, ip=ip)
                    for v in (v0, v1, v2, v3, v4, v5, v6, v7)
                ],
                """{
                    .reg .b8 q<4>;
                    cvt.rn.satfinite.e2m1x2.f32 q0, $2, $1;
                    cvt.rn.satfinite.e2m1x2.f32 q1, $4, $3;
                    cvt.rn.satfinite.e2m1x2.f32 q2, $6, $5;
                    cvt.rn.satfinite.e2m1x2.f32 q3, $8, $7;
                    mov.b32 $0, {q0, q1, q2, q3};
                }""",
                "=r,f,f,f,f,f,f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _quantize_block(gate, up, values, alpha, gs, rcp6, rcp_gs):
        one = cutlass.Float32(1.0)
        neg_log2e = cutlass.Float32(-1.4426950216293335)  # exact 0fBFB8AA3B
        mul2 = cute.arch.mul_packed_f32x2
        add2 = cute.arch.add_packed_f32x2
        peak = cutlass.Float32(0.0)

        for i in cutlass.range_constexpr(0, 16, 2):
            # 1. Multiply raw FP32 TMEM acc by alpha, then round to BF16 (matching stock nvfp4_gemm).
            g0, g1 = mul2((gate[i], gate[i + 1]), (alpha, alpha))
            g0 = g0.to(cutlass.BFloat16).to(cutlass.Float32)
            g1 = g1.to(cutlass.BFloat16).to(cutlass.Float32)
            u0, u1 = mul2((up[i], up[i + 1]), (alpha, alpha))
            u0 = u0.to(cutlass.BFloat16).to(cutlass.Float32)
            u1 = u1.to(cutlass.BFloat16).to(cutlass.Float32)

            # 2. Verbatim stock Triton _swiglu_kernel.ptx via native NVVM intrinsics:
            #    mul.rn.f32x2(g, 0fBFB8AA3B) -> ex2.approx.f32 -> add.rn.f32x2(e, 1.0)
            #    -> div.full.f32(1.0, d) -> mul.rn.f32x2(g, s) -> mul.rn.f32x2(p, u) -> cvt.rn.bf16
            x0, x1 = mul2((g0, g1), (neg_log2e, neg_log2e))
            e0 = cute.math.exp2(x0, approx=True, ftz=False)
            e1 = cute.math.exp2(x1, approx=True, ftz=False)
            d0, d1 = add2((e0, e1), (one, one))
            s0 = cute.math.div(one, d0, full=True)
            s1 = cute.math.div(one, d1, full=True)
            p0, p1 = mul2((g0, g1), (s0, s1))
            y0, y1 = mul2((p0, p1), (u0, u1))
            y0 = y0.to(cutlass.BFloat16).to(cutlass.Float32)
            y1 = y1.to(cutlass.BFloat16).to(cutlass.Float32)
            values[i] = y0
            values[i + 1] = y1

            pair_peak = cute.arch.fmax(cute.math.abs(y0), cute.math.abs(y1), nan=True)
            peak = cute.arch.fmax(peak, pair_peak, nan=True)

        # 3. Verbatim TRT-LLM quantization.cuh:499-534 scale + E2M1 pack.
        scale_u32, inv = _stock_nvfp4_scale(peak, gs, rcp6, rcp_gs)
        for i in cutlass.range_constexpr(0, 16, 2):
            v0, v1 = mul2((values[i], values[i + 1]), (inv, inv))
            values[i] = v0
            values[i + 1] = v1
        lower = _pack_e2m1(
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            values[5],
            values[6],
            values[7],
        )
        upper = _pack_e2m1(
            values[8],
            values[9],
            values[10],
            values[11],
            values[12],
            values[13],
            values[14],
            values[15],
        )
        return lower, upper, scale_u32

    @dsl_user_op
    def _store_packed_block(dst, lower, upper, *, loc=None, ip=None):
        address = dst.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
        llvm.inline_asm(
            None,
            [address, lower.ir_value(loc=loc, ip=ip), upper.ir_value(loc=loc, ip=ip)],
            "st.global.L1::no_allocate.v2.b32 [$0], {$1, $2};",
            "l,r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _shift_scale_words(low, high, shift, *, loc=None, ip=None):
        """Shift seven packed scale bytes left into three 32-bit words."""
        result = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32(), T.i32(), T.i32()]),
            [x.ir_value(loc=loc, ip=ip) for x in (low, high, shift)],
            """{
                .reg .b32 first, middle, last;
                shl.b32 first, $3, $5;
                shf.l.clamp.b32 middle, $3, $4, $5;
                shf.l.clamp.b32 last, $4, 0, $5;
                mov.b32 $0, first;
                mov.b32 $1, middle;
                mov.b32 $2, last;
            }""",
            "=r,=r,=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            cutlass.Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
            cutlass.Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
            cutlass.Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        )

    @cute.jit
    def _store_tile_scales(
        out_sf,
        scale_row,
        scale_col,
        low,
        high,
        scale_carry,
        carry_ok,
        next_continues,
    ):
        # Four scales of a row share one aligned word. Consecutive words of
        # that row lie in separate 512-byte swizzle atoms.
        phase = scale_col % 4
        first, middle, last = _shift_scale_words(low, high, phase * 8)
        first = first | scale_carry
        word_index = scale_row + (scale_col // 4) * 128
        words = cute.make_tensor(
            cute.recast_ptr(out_sf.iterator, dtype=cutlass.Uint32),
            cute.make_layout(cute.size(out_sf, mode=[0]) // 4),
        )
        if (phase == 0) | carry_ok:
            words[word_index] = first
        else:
            # This run started within a word. Its predecessor owns the prefix.
            for byte in cutlass.range_constexpr(1, 4):
                if byte >= phase:
                    out_sf[word_index * 4 + byte] = (first >> (8 * byte)).to(cutlass.Uint8)

        trailing = middle
        trailing_count = cutlass.Int32(3)
        trailing_index = word_index + 128
        if phase != 0:
            words[word_index + 128] = middle
            trailing = last
            trailing_count = phase - 1
            trailing_index = word_index + 256

        carry = cutlass.Uint32(0)
        if next_continues:
            carry = trailing
        else:
            # The next tile is on another row run. Write our suffix now.
            for byte in cutlass.range_constexpr(3):
                if byte < trailing_count:
                    out_sf[trailing_index * 4 + byte] = (trailing >> (8 * byte)).to(cutlass.Uint8)
        return carry

    @cute.jit
    def _store_tile(
        acc_ptr,
        out_words,
        out_sf,
        row_base,
        col_base,
        thread_idx,
        alpha,
        output_scale,
        rcp6,
        rcp_gs,
        ready,
        scale_carry,
        carry_ok,
        next_continues,
    ):
        """Drain a gate/up tile and return scales owned by its next run tile."""
        carry = cutlass.Uint32(0)
        rows = cute.size(out_words, mode=[0])
        row = row_base + thread_idx
        if row_base < rows:
            projection = 112
            block = 16
            blocks = projection // block
            shape = (128, projection)
            layout = cute.make_layout(shape, stride=(1 << 16, 1))
            page = (128, block)
            gate_pages = cute.flat_divide(cute.make_tensor(acc_ptr, layout), page)
            up_pages = cute.flat_divide(cute.make_tensor(acc_ptr + projection, layout), page)
            atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), cutlass.Float32)
            load = tcgen05.make_tmem_copy(atom, gate_pages[None, None, 0, 0])
            thread = load.get_slice(thread_idx)
            gate_pages = thread.partition_S(gate_pages)
            up_pages = thread.partition_S(up_pages)
            registers = thread.partition_D(cute.make_identity_tensor(page)).shape
            gate = cute.make_rmem_tensor(registers, cutlass.Float32)
            up = cute.make_rmem_tensor(registers, cutlass.Float32)
            values = cute.make_rmem_tensor(block, cutlass.Float32)

            dst = out_words.iterator + cutlass.Int64(row) * 1792 + col_base // 8
            scale_row = cutlass.Int64(row_base) * 224 + (thread_idx % 32) * 4 + thread_idx // 32
            scale_low = cutlass.Uint32(0)
            scale_high = cutlass.Uint32(0)
            # Runtime unroll=1 loop keeps only 16 div.full.f32 instances (~5.5 KB, 100% L1 I-cache resident).
            for group in cutlass.range(blocks, unroll=1):
                cute.copy(load, gate_pages[None, None, None, 0, group], gate)
                cute.copy(load, up_pages[None, None, None, 0, group], up)
                if group == blocks - 1:
                    # Both final fragments are in registers before the buffer
                    # can be reused. Activation and stores follow.
                    cute.arch.fence_view_async_tmem_load()
                    ready.release()
                scale = cutlass.Uint32(0)
                if row < rows:
                    lower, upper, scale = _quantize_block(
                        gate, up, values, alpha, output_scale, rcp6, rcp_gs
                    )
                    _store_packed_block(dst + group * 2, lower, upper)
                if group < 4:
                    scale_low = scale_low | (
                        scale << (cutlass.Int32(group).to(cutlass.Uint32) * cutlass.Uint32(8))
                    )
                else:
                    scale_high = scale_high | (
                        scale << (cutlass.Int32(group - 4).to(cutlass.Uint32) * cutlass.Uint32(8))
                    )
            carry = _store_tile_scales(
                out_sf,
                scale_row,
                col_base // block,
                scale_low,
                scale_high,
                scale_carry,
                carry_ok,
                next_continues,
            )
        else:
            ready.release()
        return carry

    # ----------------------------------------------------------------------------------------------
    # Panel Preparation (verbatim from r02 normalize_panels.py)
    # ----------------------------------------------------------------------------------------------
    @cute.jit
    def _scan_scale_side(scales_buf, tile, tid, bits):
        vector = cute.make_layout(4)
        words = cute.make_rmem_tensor(vector, cutlass.Uint32)
        ptr = cute.recast_ptr(scales_buf.iterator, dtype=cutlass.Uint32)
        copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Uint32,
            num_bits_per_copy=128,
        )
        tile_byte = cutlass.Int64(tile) * SCALE_BYTES_PER_SIDE
        for chunk in cutlass.range(tid, SCALE_BYTES_PER_SIDE // 16, PREP_THREADS, unroll=4):
            offset = cute.assume(tile_byte // 4 + chunk * 4, 4)
            source = cute.make_tensor(ptr + offset, vector)
            cute.copy(copy, source, words)
            bits = bits | words[0] | words[1] | words[2] | words[3]
        return bits

    @cute.jit
    def _normalize_side(fp4, scales_buf, norm_fp4, norm_scales, tile, rows, tid):
        vector = cute.make_layout(4)
        words = cute.make_rmem_tensor(vector, cutlass.Uint32)
        scalar = cute.make_layout(1)
        copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Uint32,
            num_bits_per_copy=128,
        )
        fp4_src = cute.recast_ptr(fp4.iterator, dtype=cutlass.Uint32)
        fp4_dst = cute.recast_ptr(norm_fp4.iterator, dtype=cutlass.Uint32)
        sf_src = cute.recast_ptr(scales_buf.iterator, dtype=cutlass.Uint16)
        sf_dst = cute.recast_ptr(norm_scales.iterator, dtype=cutlass.Uint16)
        tile_byte = cutlass.Int64(tile) * SCALE_BYTES_PER_SIDE

        for chunk in cutlass.range(tid, ROWS_PER_SIDE * CHUNKS_PER_ROW, PREP_THREADS):
            tile_row = chunk // CHUNKS_PER_ROW
            row = tile * ROWS_PER_SIDE + tile_row
            row_chunk = chunk % CHUNKS_PER_ROW
            scale_group = row_chunk * 2
            scale_byte = (
                tile_byte
                + (tile_row % 32) * 16
                + (tile_row // 32) * 4
                + (scale_group // 4) * 512
                + scale_group % 4
            )
            scale_out = cute.make_tensor(sf_dst + scale_byte // 2, scalar)
            if row < rows:
                # The normal form preserves the original row-major data and swizzled scale layouts.
                q_byte = cutlass.Int64(row) * FP4_BYTES_PER_ROW + row_chunk * 16
                q_word = cute.assume(q_byte // 4, 4)
                src = cute.make_tensor(fp4_src + q_word, vector)
                dst = cute.make_tensor(fp4_dst + q_word, vector)
                scale_in = cute.make_tensor(sf_src + scale_byte // 2, scalar)
                codes = scale_in[0].to(cutlass.Uint32)
                scale_out[0] = (codes & cutlass.Uint32(0x7F7F)).to(cutlass.Uint16)
                cute.copy(copy, src, words)
                for pair in cutlass.range_constexpr(2):
                    sign = (codes >> (4 + pair * 8)) & cutlass.Uint32(8)
                    mask = sign * cutlass.Uint32(0x11111111)
                    words[2 * pair] = words[2 * pair] ^ mask
                    words[2 * pair + 1] = words[2 * pair + 1] ^ mask
                cute.copy(copy, words, dst)
            else:
                # The raw FP4 descriptor clips rows beyond M. Its scale map includes the padding.
                scale_out[0] = cutlass.Uint16(0)
                if cutlass.const_expr(cute.size(fp4, mode=[0]) == 1):
                    if row == 1:
                        dst_word = (FP4_BYTES_PER_ROW + row_chunk * 16) // 4
                        dst = cute.make_tensor(fp4_dst + cute.assume(dst_word, 4), vector)
                        words.fill(0)
                        cute.copy(copy, words, dst)

    @cute.jit
    def _prepare_activation(a, a_sf, norm_a, norm_sa, flags, panel, tid):
        rows = cute.size(a, mode=[0])
        a_side = panel * 2
        a_sides = cute.ceil_div(rows, ROWS_PER_SIDE)
        bits = _scan_scale_side(a_sf, a_side, tid, cutlass.Uint32(0))
        if a_side + 1 < a_sides:
            bits = _scan_scale_side(a_sf, a_side + 1, tid, bits)

        smem = utils.SmemAllocator()
        warp_flags = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(PREP_THREADS // 32))
        warp_has_sign = cute.arch.vote_any_sync((bits & cutlass.Uint32(0x80808080)) != 0)
        if cute.arch.lane_idx() == 0:
            warp_flags[tid // 32] = cutlass.Uint8(warp_has_sign)
        cute.arch.sync_threads()

        has_sign = cutlass.Uint8(0)
        for warp in cutlass.range_constexpr(PREP_THREADS // 32):
            has_sign = has_sign | warp_flags[warp]
        use_normalized = (has_sign != 0) | (rows == 1)
        if tid == 0:
            flags[panel] = cutlass.Uint8(use_normalized)
        if use_normalized:
            _normalize_side(a, a_sf, norm_a, norm_sa, a_side, rows, tid)
            if a_side + 1 < a_sides:
                _normalize_side(a, a_sf, norm_a, norm_sa, a_side + 1, rows, tid)

    @cute.jit
    def _pack_weight_panels(b, b_sf, norm_b, packed_sb, flags, a_panels, pair, tid):
        sf_src = cute.recast_ptr(b_sf.iterator, dtype=cutlass.Uint32)
        sf_dst = cute.recast_ptr(packed_sb.iterator, dtype=cutlass.Uint32)
        packet = tid % 64
        lane = packet % 32
        panel = packet // 32
        first_row = panel * ROWS_PER_SIDE + lane
        local_atom = tid // 64
        vector = cute.make_layout(4)
        copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Uint32,
            num_bits_per_copy=128,
        )
        packet_codes = cute.make_rmem_tensor(vector, cutlass.Uint32)
        bits = cutlass.Uint32(0)
        for stage in cutlass.range(SF_ATOM_COUNT // 4):
            atom = stage * 4 + local_atom
            for group in cutlass.range_constexpr(4):
                n_local = first_row + group * 32
                codes = cutlass.Uint32(0)
                if n_local < PAIRED_TILE:
                    source_row = (
                        pair * GATE_TILE + n_local % GATE_TILE + (n_local // GATE_TILE) * GATE_ROWS
                    )
                    scale_src = (
                        (source_row // ROWS_PER_SIDE) * (SCALE_BYTES_PER_SIDE // 4)
                        + (source_row % 32) * 4
                        + (source_row % ROWS_PER_SIDE) // 32
                    )
                    codes = sf_src[scale_src + atom * 128].to(cutlass.Uint32)
                bits = bits | codes
                packet_codes[group] = codes & cutlass.Uint32(0x7F7F7F7F)
            scale_dst = cute.assume(
                (pair * 2 + panel) * (SCALE_BYTES_PER_SIDE // 4) + atom * 128 + lane * 4,
                4,
            )
            cute.copy(copy, packet_codes, cute.make_tensor(sf_dst + scale_dst, vector))

        n_local = tid
        source_row = pair * GATE_TILE + n_local % GATE_TILE + (n_local // GATE_TILE) * GATE_ROWS
        scale_src = (
            (source_row // ROWS_PER_SIDE) * (SCALE_BYTES_PER_SIDE // 4)
            + (source_row % 32) * 4
            + (source_row % ROWS_PER_SIDE) // 32
        )
        smem = utils.SmemAllocator()
        warp_signs = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(PREP_THREADS // 32))
        warp_signed = cute.arch.vote_any_sync((bits & cutlass.Uint32(0x80808080)) != 0)
        if cute.arch.lane_idx() == 0:
            warp_signs[n_local // 32] = cutlass.Uint8(warp_signed)
        cute.arch.sync_threads()
        tile_signed = cutlass.Uint8(0)
        for warp in cutlass.range_constexpr(PREP_THREADS // 32):
            tile_signed = tile_signed | warp_signs[warp]
        if n_local == 0:
            flags[a_panels + pair] = tile_signed

        if (tile_signed != 0) & (n_local < PAIRED_TILE):
            vector = cute.make_layout(4)
            copy = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.Uint32,
                num_bits_per_copy=128,
            )
            words = cute.make_rmem_tensor(vector, cutlass.Uint32)
            packed_src = cute.recast_ptr(b.iterator, dtype=cutlass.Uint32)
            packed_dst = cute.recast_ptr(norm_b.iterator, dtype=cutlass.Uint32)
            for k_atom in cutlass.range(SF_ATOM_COUNT):
                codes = sf_src[scale_src + k_atom * 128].to(cutlass.Uint32)
                row_word = cute.assume(
                    cutlass.Int64(source_row) * (FP4_BYTES_PER_ROW // 4) + k_atom * 8,
                    4,
                )
                for half in cutlass.range_constexpr(2):
                    address = cute.assume(row_word + half * 4, 4)
                    src = cute.make_tensor(packed_src + address, vector)
                    dst = cute.make_tensor(packed_dst + address, vector)
                    cute.copy(copy, src, words)
                    for i in cutlass.range_constexpr(2):
                        sign = (codes >> (7 + (2 * half + i) * 8)) & cutlass.Uint32(1)
                        mask = sign * cutlass.Uint32(0x88888888)
                        words[2 * i] ^= mask
                        words[2 * i + 1] ^= mask
                    cute.copy(copy, words, dst)

    @cute.kernel
    def h3_comb_nvfp4_ffn_cutedsl_prepare_kernel(
        a, a_sf, b, b_sf, norm_a, norm_sa, norm_b, packed_sb, flags
    ):
        tid, _, _ = cute.arch.thread_idx()
        panel, _, _ = cute.arch.block_idx()
        a_panels = cute.ceil_div(cute.size(a, mode=[0]), 2 * ROWS_PER_SIDE)
        if panel < a_panels:
            _prepare_activation(a, a_sf, norm_a, norm_sa, flags, panel, tid)
        else:
            _pack_weight_panels(
                b,
                b_sf,
                norm_b,
                packed_sb,
                flags,
                a_panels,
                panel - a_panels,
                tid,
            )

    @cute.jit
    def _prepare_panels(a, a_sf, b, b_sf, norm_a, norm_sa, norm_b, packed_sb, flags, stream):
        a_panels = cute.ceil_div(cute.size(a, mode=[0]), 2 * ROWS_PER_SIDE)
        h3_comb_nvfp4_ffn_cutedsl_prepare_kernel(
            a, a_sf, b, b_sf, norm_a, norm_sa, norm_b, packed_sb, flags
        ).launch(
            grid=(a_panels + GATE_ROWS // GATE_TILE, 1, 1),
            block=(PACKED_PANEL_ROWS, 1, 1),
            stream=stream,
        )

    # ----------------------------------------------------------------------------------------------
    # SM100 2-CTA tcgen05 Double-SFA-Bank Mainloop (verbatim from r02 kernel.py)
    # ----------------------------------------------------------------------------------------------
    @cute.jit
    def _map_fp4(data, rows, tile_rows: cutlass.Constexpr):
        return tensor_map.create_tensor_map_tiled(
            global_address=data.iterator.toint(),
            dtype=cutlass.Uint8,
            global_dims=(K // 2, rows),
            global_strides=(K // 32,),
            box_dims=(TILE_K // 2, tile_rows),
            swizzle=tensor_map.TensorMapSwizzle.s128b,
        )

    @cute.jit
    def _map_scale(data, panels):
        return tensor_map.create_tensor_map_tiled(
            global_address=data.iterator.toint(),
            dtype=cutlass.Uint16,
            global_dims=(SF_ATOM_BYTES // 2, SF_ATOMS_PER_PANEL, panels),
            global_strides=(SF_ATOM_BYTES // 16, SF_ATOM_BYTES * SF_ATOMS_PER_PANEL // 16),
            box_dims=(SF_ATOM_BYTES // 2, SF_ATOMS_PER_COPY, 1),
        )

    @cute.jit
    def _map_scale_pair(data):
        # Both 128-row panels of a logical N224 tile are adjacent and the
        # last 32 rows pad the rounded SFB layout.
        return tensor_map.create_tensor_map_tiled(
            global_address=data.iterator.toint(),
            dtype=cutlass.Uint16,
            global_dims=(SF_ATOM_BYTES // 2, SF_ATOMS_PER_PANEL, 2 * N_TILES),
            global_strides=(SF_ATOM_BYTES // 16, SF_ATOM_BYTES * SF_ATOMS_PER_PANEL // 16),
            box_dims=(SF_ATOM_BYTES // 2, SF_ATOMS_PER_COPY, 2),
        )

    @dsl_user_op
    def _map_address(raw_map, normalized_map, use_normalized, *, loc=None, ip=None):
        raw = raw_map.get_ptr(loc=loc, ip=ip).toint(loc=loc, ip=ip)
        norm = normalized_map.get_ptr(loc=loc, ip=ip).toint(loc=loc, ip=ip)
        return cutlass.Int64(
            arith.select(
                cutlass.Boolean(use_normalized).ir_value(loc=loc, ip=ip),
                norm.ir_value(loc=loc, ip=ip),
                raw.ir_value(loc=loc, ip=ip),
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _copy_ab(a_dst, b_dst, barrier, a_map, b_map, col, a_row, b_row, *, loc=None, ip=None):
        args = (a_dst.toint(), b_dst.toint(), barrier, a_map, b_map, col, a_row, b_row)
        llvm.inline_asm(
            None,
            [value.ir_value(loc=loc, ip=ip) for value in args],
            """
            cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes
                [$0], [$3, {$5, $6}], [$2];
            cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes
                [$1], [$4, {$5, $7}], [$2];
            """,
            "r,r,r,l,l,r,r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _copy_sfa(dst, barrier, scale_map, kg, panel, *, loc=None, ip=None):
        args = (dst.toint(), barrier, scale_map, kg, panel, cutlass.Int32(0))
        llvm.inline_asm(
            None,
            [value.ir_value(loc=loc, ip=ip) for value in args],
            """
            cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes
                [$0], [$2, {$5, $3, $4}], [$1];
            """,
            "r,r,l,r,r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _copy_sfb_pair(dst, barrier, scale_map, kg, panel, *, loc=None, ip=None):
        args = (dst.toint(), barrier, scale_map, kg, panel, cutlass.Int32(0))
        llvm.inline_asm(
            None,
            [value.ir_value(loc=loc, ip=ip) for value in args],
            """{
            .reg .b16 pair_mask;
            mov.b16 pair_mask, 3;
            cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster
                [$0], [$2, {$5, $3, $4}], [$1], pair_mask;
            }""",
            "r,r,l,r,r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _tile_coordinates(job, m_clusters, cluster_coord):
        n_clusters = N_TILES // CLUSTER[1]
        band_jobs = M_RASTER_GROUP * n_clusters
        band_start = (job // band_jobs) * M_RASTER_GROUP
        within_band = job % band_jobs
        m_tile = band_start + within_band % M_RASTER_GROUP
        scheduled_n = within_band // M_RASTER_GROUP
        # A step of 74 jobs advances scheduled_n by two. Each cluster
        # therefore traverses one half of N in increasing order.
        n_tile = (scheduled_n % 2) * (n_clusters // 2) + scheduled_n // 2
        tail = m_clusters % M_RASTER_GROUP
        if cutlass.const_expr(tail != 0):
            if band_start == m_clusters - tail:
                m_tile = band_start + within_band % tail
                n_tile = within_band // tail
        return (
            m_tile * (CLUSTER[0] // 2) + cluster_coord[1],
            n_tile * CLUSTER[1] + cluster_coord[2],
        )

    @cute.jit
    def _scale_copy(shared, tensor_memory):
        source = cute.filter_zeros(shared)
        destination = cute.filter_zeros(tensor_memory)
        atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.TWO), SF)
        tiled = tcgen05.make_s2t_copy(atom, destination)
        thread = tiled.get_slice(0)
        source = tcgen05.get_s2t_smem_desc_tensor(tiled, thread.partition_S(source))
        return tiled, source, thread.partition_D(destination)

    @dsl_user_op
    def _order_scale_overwrite(*, loc=None, ip=None):
        # Order the earlier MMA scale reads before the following S2T copy.
        llvm.inline_asm(
            None,
            [],
            "tcgen05.fence::before_thread_sync;",
            "~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _produce_tiles(
        ta,
        tb,
        tsa,
        na,
        nb,
        nsa,
        s_a,
        s_b,
        s_sa,
        flags,
        full,
        pair_empty,
        m_clusters,
        cluster_coord,
        peer,
        first_job,
        total_jobs,
        jobs_stride,
    ):
        a_bytes = cute.recast_ptr(s_a.iterator, dtype=cutlass.Uint8)
        b_bytes = cute.recast_ptr(s_b.iterator, dtype=cutlass.Uint8)
        sa_bytes = s_sa.iterator
        load = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, AB_STAGES)
        job = cutlass.Int32(first_job)
        while job < total_jobs:
            mi, ni = _tile_coordinates(job, m_clusters, cluster_coord)
            a_panel = mi * 2 + peer
            a_row = a_panel * PANEL_ROWS
            b_row = ni * PAIR_N + peer * PROJECTION_N
            use_a = flags[mi] != 0
            map_a = _map_address(ta, na, use_a)
            map_sa = _map_address(tsa, nsa, use_a)
            map_b = _map_address(tb, nb, flags[m_clusters + ni] != 0)
            for k_step in cutlass.range(K_STAGES):
                ab_index = load.index
                if ab_index % 2 == 0:
                    cute.arch.mbarrier_wait(pair_empty + ab_index // 2, load.phase)
                stage_full = full + ab_index
                # The TMA transaction count lives in the leading CTA.
                leader_barrier = stage_full.toint().to(cutlass.Uint32) & cutlass.Uint32(0xFEFFFFFF)
                with cute.arch.elect_one():
                    if peer == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(stage_full, STAGE_TX_BYTES)
                    _copy_ab(
                        a_bytes + ab_index * A_BYTES,
                        b_bytes + ab_index * B_BYTES,
                        leader_barrier,
                        map_a,
                        map_b,
                        k_step * (TILE_K // 2),
                        a_row,
                        b_row,
                    )
                    _copy_sfa(
                        sa_bytes + ab_index * SF_BYTES,
                        leader_barrier,
                        map_sa,
                        k_step * SF_ATOMS_PER_COPY,
                        a_panel,
                    )
                load.advance()
            job += jobs_stride
        # Wait for the last A/B pair commit, including a final lone even stage.
        last_index = (load.index + AB_STAGES - 1) % AB_STAGES
        last_phase = load.phase ^ cutlass.Int32(load.index == 0)
        cute.arch.mbarrier_wait(pair_empty + last_index // 2, last_phase ^ 1)

    @cute.jit
    def _produce_sfb_tiles(
        tsb,
        s_sb,
        full,
        pair_empty,
        m_clusters,
        cluster_coord,
        first_job,
        total_jobs,
        jobs_stride,
    ):
        sb_bytes = s_sb.iterator
        map_sb = tsb.get_ptr().toint()
        load = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, AB_STAGES)
        job = cutlass.Int32(first_job)
        while job < total_jobs:
            _, ni = _tile_coordinates(job, m_clusters, cluster_coord)
            for k_step in cutlass.range(K_STAGES):
                ab_index = load.index
                # SFB follows the six-slot A/B ring. Its old slot is protected by
                # the same pair credit, including when the pair spans two jobs.
                if ab_index % 2 == 0:
                    cute.arch.mbarrier_wait(pair_empty + ab_index // 2, load.phase)
                stage_full = full + ab_index
                leader_barrier = stage_full.toint().to(cutlass.Uint32) & cutlass.Uint32(0xFEFFFFFF)
                with cute.arch.elect_one():
                    _copy_sfb_pair(
                        sb_bytes + ab_index * (2 * SF_BYTES),
                        leader_barrier,
                        map_sb,
                        k_step * SF_ATOMS_PER_COPY,
                        2 * ni,
                    )
                load.advance()
            job += jobs_stride
        # The final MMA explicitly retires a lone even stage, so the last paired
        # SFB multicast and its use are complete before the producer can exit.
        last_index = (load.index + AB_STAGES - 1) % AB_STAGES
        last_phase = load.phase ^ cutlass.Int32(load.index == 0)
        cute.arch.mbarrier_wait(pair_empty + last_index // 2, last_phase ^ 1)

    @cute.jit
    def _retire_pair(pair_empty, index):
        with cute.arch.elect_one():
            tcgen05.commit(pair_empty + index // 2, 3, tcgen05.CtaGroup.TWO)

    @cute.jit
    def _stage_scales(
        ptr, index, sa_copy, sa_src, sa_layout, sa_dst_layout, sb_copy, sb_src, sb_dst
    ):
        source = (None, None, None, None, index)
        sa_ptr = cute.recast_ptr(ptr + SF_START + (index % 2) * SFA_COLS, dtype=SF)
        # A uses its alternate bank while the preceding MMA still uses B.
        # The fence from the intervening stage has already ordered the prior bank
        # reader. B continues to use a single guarded bank.
        cute.copy(sa_copy, sa_src[source], cute.make_tensor(sa_ptr, sa_dst_layout))
        _order_scale_overwrite()
        cute.copy(sb_copy, sb_src[source], sb_dst)
        return cute.make_tensor(sa_ptr, sa_layout)

    @cute.jit
    def _consume_tiles(
        mma,
        s_a,
        s_b,
        s_sa,
        s_sb,
        ptr,
        full,
        pair_empty,
        acc_write,
        first_job,
        total_jobs,
        jobs_stride,
    ):
        acc_shape = mma.partition_shape_C(TILE[:2])
        acc_layout = mma.make_fragment_C(acc_shape).layout
        sa_layout = scales.make_tmem_layout_sfa(
            mma, TILE, 16, cute.select(s_sa.layout, mode=[0, 1, 2])
        )
        sb_layout = scales.make_tmem_layout_sfb(
            mma, TILE, 16, cute.select(s_sb.layout, mode=[0, 1, 2])
        )
        sa_tmem = cute.make_tensor(cute.recast_ptr(ptr + SF_START, dtype=SF), sa_layout)
        sb_tmem = cute.make_tensor(
            cute.recast_ptr(ptr + SF_START + 2 * SFA_COLS, dtype=SF), sb_layout
        )
        sa_copy, sa_src, sa_dst = _scale_copy(s_sa, sa_tmem)
        sb_copy, sb_src, sb_dst = _scale_copy(s_sb, sb_tmem)
        a_fragment = mma.make_fragment_A(s_a)
        b_fragment = mma.make_fragment_B(s_b)
        read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, AB_STAGES)
        slot = cutlass.Int32(0)
        job = cutlass.Int32(first_job)
        while job < total_jobs:
            acc = cute.make_tensor(ptr + slot * ACC_STRIDE, acc_layout)
            # Stage the first scales while waiting for an accumulator slot.
            first_index = read.index
            cute.arch.mbarrier_wait(full + first_index, read.phase)
            stage_sa = _stage_scales(
                ptr,
                first_index,
                sa_copy,
                sa_src,
                sa_layout,
                sa_dst.layout,
                sb_copy,
                sb_src,
                sb_dst,
            )
            acc_empty = acc_write.acquire_and_advance()
            coords = (None, None, None, first_index)
            mma.set(tcgen05.Field.ACCUMULATE, False)
            cute.gemm(
                mma,
                acc,
                [a_fragment[coords], stage_sa],
                [b_fragment[coords], sb_tmem],
                acc,
            )
            if first_index % 2 == 1:
                _retire_pair(pair_empty, first_index)
            read.advance()

            mma.set(tcgen05.Field.ACCUMULATE, True)
            for k_step in cutlass.range(1, K_STAGES - 1):
                ab_index = read.index
                cute.arch.mbarrier_wait(full + ab_index, read.phase)
                stage_sa = _stage_scales(
                    ptr,
                    ab_index,
                    sa_copy,
                    sa_src,
                    sa_layout,
                    sa_dst.layout,
                    sb_copy,
                    sb_src,
                    sb_dst,
                )
                ab_coords = (None, None, None, ab_index)
                cute.gemm(
                    mma,
                    acc,
                    [a_fragment[ab_coords], stage_sa],
                    [b_fragment[ab_coords], sb_tmem],
                    acc,
                )
                if ab_index % 2 == 1:
                    _retire_pair(pair_empty, ab_index)
                read.advance()

            # A final even stage retires on its own when no next tile exists.
            last_index = read.index
            cute.arch.mbarrier_wait(full + last_index, read.phase)
            stage_sa = _stage_scales(
                ptr,
                last_index,
                sa_copy,
                sa_src,
                sa_layout,
                sa_dst.layout,
                sb_copy,
                sb_src,
                sb_dst,
            )

            job += jobs_stride
            ab_coords = (None, None, None, last_index)
            cute.gemm(
                mma,
                acc,
                [a_fragment[ab_coords], stage_sa],
                [b_fragment[ab_coords], sb_tmem],
                acc,
            )
            if last_index % 2 == 1 or job >= total_jobs:
                _retire_pair(pair_empty, last_index)
            read.advance()
            acc_empty.commit()
            slot ^= 1
        acc_write.tail()

    @cute.jit
    def _epi_tiles(
        ptr,
        out_words,
        out_sf,
        alpha_value,
        scale_value,
        rcp6,
        rcp_gs,
        first_job,
        m_clusters,
        cluster_coord,
        peer,
        tid,
        acc_read,
        total_jobs,
        jobs_stride,
    ):
        slot = cutlass.Int32(0)
        job = cutlass.Int32(first_job)
        scale_carry = cutlass.Uint32(0)
        carry_ok = cutlass.Boolean(False)
        while job < total_jobs:
            store_m, store_n = _tile_coordinates(job, m_clusters, cluster_coord)
            next_job = job + jobs_stride
            next_continues = cutlass.Boolean(False)
            if next_job < total_jobs:
                next_m, next_n = _tile_coordinates(next_job, m_clusters, cluster_coord)
                next_continues = (next_m == store_m) & (next_n == store_n + 1)
            row = store_m * TILE[0] + peer * 128
            acc_ready = acc_read.wait_and_advance()
            acc_ptr = ptr + slot * ACC_STRIDE
            col = store_n * PAIR_N
            scale_carry = _store_tile(
                acc_ptr,
                out_words,
                out_sf,
                row,
                col,
                tid,
                alpha_value,
                scale_value,
                rcp6,
                rcp_gs,
                acc_ready,
                scale_carry,
                carry_ok,
                next_continues,
            )
            carry_ok = next_continues
            slot ^= 1
            job = next_job

    @cute.kernel
    def h3_comb_nvfp4_ffn_cutedsl_kernel(
        mma,
        cluster_layout,
        ta: cutlass.GridConstant[tensor_map.TensorMap],
        tb: cutlass.GridConstant[tensor_map.TensorMap],
        tsa: cutlass.GridConstant[tensor_map.TensorMap],
        tsb: cutlass.GridConstant[tensor_map.TensorMap],
        na: cutlass.GridConstant[tensor_map.TensorMap],
        nb: cutlass.GridConstant[tensor_map.TensorMap],
        nsa: cutlass.GridConstant[tensor_map.TensorMap],
        a_layout,
        b_layout,
        sa_layout,
        sb_layout,
        alpha,
        output_scale,
        out_words,
        out_sf,
        flags,
        total_jobs: cutlass.Constexpr,
        jobs_stride: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, _, _ = cute.arch.block_idx()
        rank = cute.arch.block_idx_in_cluster()
        cluster_coord = cluster_layout.get_flat_coord(rank)
        peer = bx % 2
        m_clusters = cute.ceil_div(cute.size(out_words, mode=[0]), TILE[0])
        first_job = bx // CLUSTER[0]

        @cute.struct
        class Storage:
            full: cute.struct.MemRange[cutlass.Int64, AB_STAGES]
            pair_empty: cute.struct.MemRange[cutlass.Int64, PAIR_STAGES]
            acc_barriers: cute.struct.MemRange[cutlass.Int64, 2 * ACC_STAGES]
            free: cutlass.Int64
            tmem: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(Storage)
        full = storage.full.data_ptr()
        pair_empty = storage.pair_empty.data_ptr()
        s_a = smem.allocate_tensor(FP4, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
        s_b = smem.allocate_tensor(FP4, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner)
        s_sa = smem.allocate_tensor(SF, sa_layout, byte_alignment=128)
        s_sb = smem.allocate_tensor(SF, sb_layout, byte_alignment=128)
        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(AB_STAGES):
                    cute.arch.mbarrier_init(full + i, 1)
                for i in cutlass.range_constexpr(PAIR_STAGES):
                    cute.arch.mbarrier_init(pair_empty + i, 1)
        acc_write, acc_read = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_barriers.data_ptr(),
            num_stages=ACC_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, 8),
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        ).make_participants()
        tmem = utils.TmemAllocator(
            storage.tmem.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=224),
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.free.ptr,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=CLUSTER[:2], is_relaxed=True)
        pipeline.pipeline_init_wait(cluster_shape_mn=CLUSTER[:2])
        tmem.allocate(512)
        tmem.wait_for_alloc()

        if warp == 5:
            _produce_tiles(
                ta,
                tb,
                tsa,
                na,
                nb,
                nsa,
                s_a,
                s_b,
                s_sa,
                flags,
                full,
                pair_empty,
                m_clusters,
                cluster_coord,
                peer,
                first_job,
                total_jobs,
                jobs_stride,
            )

        if warp == 6 and peer == 1:
            _produce_sfb_tiles(
                tsb,
                s_sb,
                full,
                pair_empty,
                m_clusters,
                cluster_coord,
                first_job,
                total_jobs,
                jobs_stride,
            )

        if warp == 4 and peer == 0:
            _consume_tiles(
                mma,
                s_a,
                s_b,
                s_sa,
                s_sb,
                tmem.retrieve_ptr(cutlass.Float32),
                full,
                pair_empty,
                acc_write,
                first_job,
                total_jobs,
                jobs_stride,
            )

        if warp < 4:
            ptr = tmem.retrieve_ptr(cutlass.Float32)
            alpha_value = alpha[0]
            scale_value = output_scale[0]
            rcp6 = _rcp_approx_ftz(cutlass.Float32(6.0))
            rcp_gs = _rcp_approx_ftz(scale_value)
            _epi_tiles(
                ptr,
                out_words,
                out_sf,
                alpha_value,
                scale_value,
                rcp6,
                rcp_gs,
                first_job,
                m_clusters,
                cluster_coord,
                peer,
                tid,
                acc_read,
                total_jobs,
                jobs_stride,
            )
            pipeline.NamedBarrier(barrier_id=2, num_threads=128).arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(ptr)

    @cute.jit
    def _launch(
        a,
        a_sf,
        b,
        b_sf,
        alpha,
        output_scale,
        out,
        out_sf,
        norm_a,
        norm_sa,
        norm_b,
        packed_sb,
        flags,
        stream,
    ):
        m = cute.size(a, mode=[0])
        a_panels = cute.ceil_div(m, PANEL_ROWS)
        b_rows = PROJECTION_N * 2
        if cutlass.const_expr(m == 1):
            # Preparation always fills the two-row A scratch and selects it for M=1.
            ta = _map_fp4(norm_a, 2, PANEL_ROWS)
            na = ta
        else:
            ta = _map_fp4(a, m, PANEL_ROWS)
            na = _map_fp4(norm_a, m, PANEL_ROWS)
        tb = _map_fp4(b, b_rows, PAIR_N)
        nb = _map_fp4(norm_b, b_rows, PAIR_N)
        tsa = _map_scale(a_sf, a_panels)
        nsa = _map_scale(norm_sa, a_panels)
        tsb = _map_scale_pair(packed_sb)

        out_words = cute.make_tensor(
            cute.recast_ptr(out.iterator, dtype=cutlass.Uint32),
            cute.make_layout((m, PROJECTION_N // 8), stride=(PROJECTION_N // 8, 1)),
        )
        mma = cute.make_tiled_mma(
            tcgen05.MmaMXF4NVF4Op(
                SF,
                (TILE[0], TILE[1], 64),
                tcgen05.CtaGroup.TWO,
                tcgen05.OperandSource.SMEM,
            )
        )
        cluster_layout = cute.tiled_divide(cute.make_layout(CLUSTER), (mma.thr_id.shape,))
        a_layout = sm100.make_smem_layout_a(mma, TILE, FP4, AB_STAGES)
        b_layout = sm100.make_smem_layout_b(mma, TILE, FP4, AB_STAGES)
        sa_layout = scales.make_smem_layout_sfa(mma, TILE, 16, AB_STAGES)
        sb_layout = scales.make_smem_layout_sfb(mma, TILE, 16, AB_STAGES)
        assert cute.size_in_bytes(FP4, cute.select(a_layout, mode=[0, 1, 2])) == A_BYTES
        assert cute.size_in_bytes(FP4, cute.select(b_layout, mode=[0, 1, 2])) == B_BYTES
        assert cute.size_in_bytes(SF, cute.select(sa_layout, mode=[0, 1, 2])) == SF_BYTES
        assert cute.size_in_bytes(SF, cute.select(sb_layout, mode=[0, 1, 2])) == 2 * SF_BYTES

        _prepare_panels(a, a_sf, b, b_sf, norm_a, norm_sa, norm_b, packed_sb, flags, stream)
        total_jobs = cute.ceil_div(m, TILE[0]) * N_TILES
        clusters = min(total_jobs, PERSISTENT_CLUSTERS)
        h3_comb_nvfp4_ffn_cutedsl_kernel(
            mma,
            cluster_layout,
            ta,
            tb,
            tsa,
            tsb,
            na,
            nb,
            nsa,
            a_layout,
            b_layout,
            sa_layout,
            sb_layout,
            alpha,
            output_scale,
            out_words,
            out_sf,
            flags,
            total_jobs,
            clusters,
        ).launch(
            grid=(clusters * CLUSTER[0], 1, 1),
            block=(224, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    _COMPILE_LOCK = threading.Lock()
    _COMPILED: dict[tuple[int, int], object] = {}

    def _get_compiled(device_idx: int, rows: int, tensors: tuple[torch.Tensor, ...]):
        key = (rows, device_idx)
        fn = _COMPILED.get(key)
        if fn is not None:
            return fn
        with _COMPILE_LOCK:
            fn = _COMPILED.get(key)
            if fn is None:
                views = tuple(
                    from_dlpack(
                        t,
                        assumed_align=(4 if idx in (4, 5) else 16),
                        enable_tvm_ffi=True,
                    )
                    for idx, t in enumerate(tensors)
                )
                stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                fn = cute.compile(_launch, *views, stream, options="--enable-tvm-ffi")
                _COMPILED[key] = fn
        return fn


def comb_nvfp4_ffn_cutedsl_available(device: torch.device | None = None) -> bool:
    """Return True when SM100 Blackwell CuTe-DSL NVFP4 gate_up+SwiGLU+NVFP4 kernel is usable."""
    if not _IS_SM100_DATACENTER:
        return False
    if device is not None and device.type != "cuda":
        return False
    return True


def comb_nvfp4_ffn_cutedsl_weight_shape_ok(b_shape: tuple[int, ...], b_sf_numel: int) -> bool:
    """Return True when packed gate_up weight/scale match the fixed H3 geometry."""
    return tuple(b_shape) == (N2, K_HALF) and int(b_sf_numel) == SF_B_LEN


def comb_nvfp4_ffn_cutedsl_shape_ok(
    a_shape: tuple[int, ...],
    a_sf_numel: int,
    b_shape: tuple[int, ...],
    b_sf_numel: int,
) -> bool:
    """Return True when all operand shapes match the compiled SM100 kernel contract."""
    if len(a_shape) != 2 or a_shape[1] != K_HALF:
        return False
    if not comb_nvfp4_ffn_cutedsl_weight_shape_ok(b_shape, b_sf_numel):
        return False
    return int(a_sf_numel) == _pad_up(int(a_shape[0]), 128) * SF_K


def _ensure_aligned_16(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    if t.data_ptr() % 16 != 0:
        t = t.clone()
    return t


def _ensure_fp32_scalar(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.float32:
        t = t.float()
    if t.ndim != 1 or t.shape[0] != 1 or not t.is_contiguous():
        t = t.reshape(1).contiguous()
    return t


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_comb_nvfp4_ffn_cutedsl",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _comb_nvfp4_ffn_cutedsl_op(
    a_fp4: torch.Tensor,
    a_sf: torch.Tensor,
    b_fp4: torch.Tensor,
    b_sf: torch.Tensor,
    alpha: torch.Tensor,
    out_input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque Blackwell SM100 CuTe-DSL custom op for fused NVFP4 gate_up + SwiGLU + NVFP4 quant."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if not (
        a_fp4.is_cuda
        and a_sf.device == a_fp4.device
        and b_fp4.device == a_fp4.device
        and b_sf.device == a_fp4.device
        and alpha.device == a_fp4.device
        and out_input_scale.device == a_fp4.device
    ):
        raise ValueError("All operands must reside on the same CUDA device")
    if a_fp4.dtype != torch.uint8 or b_fp4.dtype != torch.uint8:
        raise ValueError(
            f"Expected uint8 packed FP4 inputs, got a_fp4={a_fp4.dtype}, b_fp4={b_fp4.dtype}"
        )
    if a_sf.dtype not in (torch.uint8, torch.float8_e4m3fn) or b_sf.dtype not in (
        torch.uint8,
        torch.float8_e4m3fn,
    ):
        raise ValueError(
            f"Expected uint8/float8_e4m3fn scales, got a_sf={a_sf.dtype}, b_sf={b_sf.dtype}"
        )
    if alpha.numel() != 1 or out_input_scale.numel() != 1:
        raise ValueError(
            f"Expected 1-element alpha and out_input_scale, got "
            f"alpha.numel()={alpha.numel()}, out_input_scale.numel()={out_input_scale.numel()}"
        )
    if not comb_nvfp4_ffn_cutedsl_shape_ok(
        tuple(a_fp4.shape), a_sf.numel(), tuple(b_fp4.shape), b_sf.numel()
    ):
        raise ValueError(
            f"Unsupported shapes for minimax_h3_v2_comb_nvfp4_ffn_cutedsl: "
            f"a_fp4={tuple(a_fp4.shape)}, a_sf={tuple(a_sf.shape)}, "
            f"b_fp4={tuple(b_fp4.shape)}, b_sf={tuple(b_sf.shape)}"
        )

    rows = a_fp4.shape[0]
    m_pad = _pad_up(rows, 128)
    out_fp4 = torch.empty((rows, OUT_ROW_BYTES), dtype=torch.uint8, device=a_fp4.device)
    out_sf = torch.empty((m_pad * OSF_K,), dtype=torch.uint8, device=a_fp4.device)
    if rows == 0:
        return out_fp4, out_sf

    a_c = _ensure_aligned_16(a_fp4)
    b_c = _ensure_aligned_16(b_fp4)
    a_sf_c = _ensure_aligned_16(a_sf.reshape(-1))
    if a_sf_c.dtype == torch.float8_e4m3fn:
        a_sf_c = a_sf_c.view(torch.uint8)
    b_sf_c = _ensure_aligned_16(b_sf.reshape(-1))
    if b_sf_c.dtype == torch.float8_e4m3fn:
        b_sf_c = b_sf_c.view(torch.uint8)
    alpha_c = _ensure_fp32_scalar(alpha)
    gs_c = _ensure_fp32_scalar(out_input_scale)

    a_tiles = (rows + TILE[0] - 1) // TILE[0]
    tensors = (
        a_c,
        a_sf_c,
        b_c,
        b_sf_c,
        alpha_c,
        gs_c,
        out_fp4,
        out_sf,
        a_c.new_empty((max(rows, 2), K_HALF)),
        a_sf_c.new_empty(a_sf_c.shape),
        b_c.new_empty(b_c.shape),
        b_sf_c.new_empty((PACKED_SB_BYTES,)),
        a_sf_c.new_empty((a_tiles + N_TILES,)),
    )

    device_idx = a_c.device.index if a_c.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(a_c.device):
        fn = _get_compiled(device_idx, rows, tensors)
        fn(*tensors)
    return out_fp4, out_sf


@_comb_nvfp4_ffn_cutedsl_op.register_fake
def _(
    a_fp4: torch.Tensor,
    a_sf: torch.Tensor,
    b_fp4: torch.Tensor,
    b_sf: torch.Tensor,
    alpha: torch.Tensor,
    out_input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del a_sf, b_fp4, b_sf, alpha, out_input_scale
    rows = a_fp4.shape[0]
    m_pad = ((rows + 127) // 128) * 128
    return (
        a_fp4.new_empty((rows, OUT_ROW_BYTES), dtype=torch.uint8),
        a_fp4.new_empty((m_pad * OSF_K,), dtype=torch.uint8),
    )


def nvfp4_gate_up_swiglu_nvfp4_cutedsl(
    a_fp4: torch.Tensor,
    a_sf: torch.Tensor,
    b_fp4: torch.Tensor,
    b_sf: torch.Tensor,
    alpha: torch.Tensor,
    out_input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100 CuTe-DSL fused NVFP4 gate_up GEMM + SwiGLU + static NVFP4 quant."""
    if torch.is_grad_enabled() and (
        a_fp4.requires_grad
        or b_fp4.requires_grad
        or alpha.requires_grad
        or out_input_scale.requires_grad
    ):
        raise ValueError("MiniMax-H3 CuTe-DSL NVFP4 gate_up+SwiGLU+NVFP4 does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_comb_nvfp4_ffn_cutedsl(
        a_fp4, a_sf, b_fp4, b_sf, alpha, out_input_scale
    )
