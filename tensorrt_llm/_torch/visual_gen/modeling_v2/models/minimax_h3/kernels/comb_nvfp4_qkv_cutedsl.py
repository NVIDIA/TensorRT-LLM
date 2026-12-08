# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 Blackwell SM100 CuTe-DSL fused NVFP4 QKV + QK-RMSNorm + Partial RoPE kernel.

Built on Kernel Factory ``comb-nvfp4-qkv`` Round 2 (``nvfp4_qkv_compact_rope_four_warps``,
``candidate_id=23f5c233ab7534ccba35b7759129a2e3ed6fd90c763909456d89252ad328ceb2``,
``source_hash=9a4ced6e2fc1d956f65e887784c4b959c1de322ed686005e25930f104a82932a``,
``1.5198 ms`` on B200, ``38/38`` correct):
- Preserves Round 2's persistent SM100 ``tcgen05`` 2-CTA ``256x256x256`` mainloop
  (``cluster=(2, 1)``, ``AB_STAGES=5``, ``M_STRIP=16``, overlapped TMEM accumulators at
  ``ACC_OFFSET=192``, dynamic ``max_clusters = sm_count // 2`` = 76 clusters on 152-SM GB200)
  and compact 32-row rotary panel prepass with ``bar.red.or.pred`` half-equality detection
  (halving rotary GMEM loads when ``cos[:, :48] == cos[:, 48:]`` and ``sin[:, :48] == sin[:, 48:]``).
- Upgrades the epilogue to live-PTX stock-matched instructions (proven ``LPIPS=0.0000`` on
  ``bf16-qkv-rope-cute-v3``):
  1. Single BF16 round of ``alpha * acc`` (matching stock ``nvfp4_gemm(..., torch.bfloat16)``)
     for Q, K, and V — removing Round 2's extra pre-alpha BF16 rounding.
  2. Exact 128-element stock Triton ``_minimax_h3_qk_norm_rope_kernel.ptx`` ``sum_sq`` reduction
     tree: per-8-element ``((e0^2+e2^2)+(e4^2+e6^2)) + ((e1^2+e3^2)+(e5^2+e7^2))`` via packed
     ``mul.rn.f32x2`` / ``add.rn.f32x2``, per-16-element ``c_j = r_lo + r_hi``, and fixed
     phase-independent tree ``((c0+c4)+(c2+c6)) + ((c1+c5)+(c3+c7))``.
  3. Exact ``div.full.f32(ss, 128.0) + add.rn.f32(eps) + rsqrt.approx.ftz.f32``.
  4. Exact norm multiply order ``(x * inv_rms) * w`` and RoPE FMA order:
     ``mul.rn.f32x2(rot_b, sin)`` FIRST, then ``fma.rn.f32x2(y, cos, tmp)``.
- Caches per-``(device_idx, stream_id)`` scratch buffers (``a_folded``, ``sa_folded``, ``b_folded``,
  ``sb_folded``, ``a_flags``, ``b_flags``, ``angles``, 128B-aligned ``descriptors``) and their
  ``make_ptr`` handles outside CUDA graph capture to eliminate ~208 MB/call eager allocator churn
  while staying 100% safe under CUDA graph capture and multi-stream execution.
- Caches SM100 datacenter detection at import time for zero Dynamo graph breaks.

Wrapped in an opaque ``torch.library.custom_op("trtllm::minimax_h3_v2_comb_nvfp4_qkv_cutedsl")``
with ``register_fake`` and ``torch.Tag.needs_fixed_stride_order``.
"""

import threading
from typing import NamedTuple

import torch

from tensorrt_llm._utils import is_blackwell_datacenter

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cute.runtime import make_ptr
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from cutlass.utils import blackwell_helpers as sm100
    from cutlass.utils import blockscaled_layout as scales

    _CUTE_AVAILABLE = True
except ImportError:
    _CUTE_AVAILABLE = False

try:
    _IS_SM100_DATACENTER: bool = bool(
        _CUTE_AVAILABLE and torch.cuda.is_available() and is_blackwell_datacenter()
    )
except Exception:
    _IS_SM100_DATACENTER = False

K_DIM = 5376
K_HALF = K_DIM // 2  # 2688
N_QKV = 21504
NUM_HEADS = 56
HEAD_DIM = 128
PROJECTION = NUM_HEADS * HEAD_DIM  # 7168
ROT = 96
EPS = 1e-5
SF_VEC = 16
SF_K = K_DIM // SF_VEC  # 336
SF_B_LEN = N_QKV * SF_K  # 7225344

PACKED_ROW_BYTES = K_HALF
SCALE_ROW_BYTES = SF_K
ROWS_PER_ATOM = 128
K_ATOMS = SCALE_ROW_BYTES // 4  # 84
ROW_TILE = 256
SCAN_WORDS_PER_THREAD = 4

PREPACK_THREADS = 256
ROTARY_PANEL_ROWS = 32
ROTARY_QUARTETS = 12
ROTARY_RECORD_FLOATS = 8
ROTARY_PANEL_RECORDS = ROTARY_PANEL_ROWS * ROTARY_QUARTETS  # 384
ROTARY_PLANE_FLOATS = ROTARY_PANEL_RECORDS * ROTARY_RECORD_FLOATS  # 3072
# A 32-byte record at the end keeps the next panel vector-aligned and stores the distinct flag.
ROTARY_PANEL_FLOATS = 2 * ROTARY_PLANE_FLOATS + ROTARY_RECORD_FLOATS  # 6152
DESCRIPTOR_BYTES = 128
OPERANDS = 4
DESCRIPTOR_COUNT = 2 * OPERANDS  # 8
DESCRIPTOR_SCRATCH_BYTES = DESCRIPTOR_COUNT * DESCRIPTOR_BYTES  # 1024

TILE_M = 256
TILE_N = 256
TILE_K = 256
SCALE_VECTOR = 16
K_STEPS = K_DIM // TILE_K  # 21
AB_STAGES = 5
CLUSTER = (2, 1)
M_STRIP = 16
ACC_OFFSET = 192
SF_OFFSET = 448
SFA_COLS = 16
AB_STAGE_BYTES = (TILE_M // 2) * (TILE_K // 2)
# Dense M256,N256,K64 with E2M1, UE4M3 scales, and K-major operands.
MMA_DESCRIPTOR = (1 << 7) | (1 << 10) | ((TILE_N // 8) << 17) | ((TILE_M // 128) << 27)


def _pad_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


if _CUTE_AVAILABLE:
    FP4 = cutlass.Float4E2M1FN
    SF = cutlass.Float8E4M3FN
    F32 = cutlass.Float32
    BF16 = cutlass.BFloat16
    I32 = cutlass.Int32
    I64 = cutlass.Int64
    U32 = cutlass.Uint32
    U8 = cutlass.Uint8
    _RN = cute.math.RoundingMode.NEAREST_EVEN

    # =========================================================================
    # 1. Signed E4M3 scale scan & fold (from KF r02 signed_scales_scan_unroll)
    # =========================================================================

    @dsl_user_op
    def _fold_fp4_word(src, dst, scale_word, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                src.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
                dst.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
                scale_word.ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b64 value<4>;
                .reg .b32 sign;
                .reg .pred negative;
                ld.global.v4.b64 {value0, value1, value2, value3}, [$0];
                and.b32 sign, $2, 0x00000080;
                setp.ne.u32 negative, sign, 0;
                @negative xor.b64 value0, value0, 0x8888888888888888;
                and.b32 sign, $2, 0x00008000;
                setp.ne.u32 negative, sign, 0;
                @negative xor.b64 value1, value1, 0x8888888888888888;
                and.b32 sign, $2, 0x00800000;
                setp.ne.u32 negative, sign, 0;
                @negative xor.b64 value2, value2, 0x8888888888888888;
                and.b32 sign, $2, 0x80000000;
                setp.ne.u32 negative, sign, 0;
                @negative xor.b64 value3, value3, 0x8888888888888888;
                st.global.v4.b64 [$1], {value0, value1, value2, value3};
            }""",
            "l,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _fold_scale_atom(fp4, sf, fp4_folded, sf_folded, row, row_count, sf_word, k_atom):
        word = U32(0)
        if row < row_count:
            word = cute.arch.load(sf + sf_word, U32)
            fp4_byte = I64(row) * PACKED_ROW_BYTES + k_atom * 32
            # Four little-endian bytes describe four consecutive eight-byte FP4 groups.
            _fold_fp4_word(fp4 + fp4_byte, fp4_folded + fp4_byte, word)
        cute.arch.store(sf_folded + sf_word, word & U32(0x7F7F7F7F))

    @dsl_user_op
    def _load_scale_word_union(source, *, loc=None, ip=None):
        return U32(
            llvm.inline_asm(
                U32.mlir_type,
                [source.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
                """{
                    .reg .b32 word<4>;
                    ld.global.v4.b32 {word0, word1, word2, word3}, [$1];
                    lop3.b32 word0, word0, word1, word2, 0xfe;
                    or.b32 $0, word0, word3;
                }""",
                "=r,l",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _block_has_signed_scale(word_union, *, loc=None, ip=None):
        return I32(
            llvm.inline_asm(
                I32.mlir_type,
                [word_union.ir_value(loc=loc, ip=ip)],
                """{
                    .reg .b32 signs;
                    .reg .pred local_sign, tile_sign;
                    and.b32 signs, $1, 0x80808080;
                    setp.ne.u32 local_sign, signs, 0;
                    bar.red.or.pred tile_sign, 0, local_sign;
                    selp.b32 $0, 1, 0, tile_sign;
                }""",
                "=r,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _scan_and_fold(fp4, sf, fp4_folded, sf_folded, flags, row_count, tile, thread):
        padded_rows = cute.ceil_div(row_count, ROWS_PER_ATOM) * ROWS_PER_ATOM
        rows_in_tile = cutlass.min(padded_rows - tile * ROW_TILE, ROW_TILE)
        words_in_tile = rows_in_tile * K_ATOMS
        first_word = I64(tile) * ROW_TILE * K_ATOMS
        scan_step = ROW_TILE * SCAN_WORDS_PER_THREAD
        word_union = U32(0)
        for group in cutlass.range(cute.ceil_div(words_in_tile, scan_step), unroll=4):
            word = group * scan_step + thread * SCAN_WORDS_PER_THREAD
            if word < words_in_tile:
                word_union |= _load_scale_word_union(sf + first_word + word)

        transform = _block_has_signed_scale(word_union)
        if thread == 0:
            cute.arch.store(flags + tile, transform)

        if transform != 0:
            atom = thread // ROWS_PER_ATOM
            atom_row = tile * (ROW_TILE // ROWS_PER_ATOM) + atom
            if atom * ROWS_PER_ATOM < rows_in_tile:
                lane = thread % ROWS_PER_ATOM
                row = atom_row * ROWS_PER_ATOM + lane // 4 + (lane % 4) * 32
                base = I64(atom_row) * K_ATOMS * ROWS_PER_ATOM + lane
                for k_atom in cutlass.range(K_ATOMS, unroll=4):
                    _fold_scale_atom(
                        fp4,
                        sf,
                        fp4_folded,
                        sf_folded,
                        row,
                        row_count,
                        base + k_atom * ROWS_PER_ATOM,
                        k_atom,
                    )

    # =========================================================================
    # 2. Fused TMA descriptor + scale scan + compact rotary panel prepass (KF r02)
    # =========================================================================

    @cute.jit
    def _packed_vector(base, width: cutlass.Constexpr):
        ptr = cute.make_ptr(F32, base.toint(), cute.AddressSpace.gmem, assumed_align=4 * width)
        return cute.make_tensor(ptr, cute.make_layout(width))

    @dsl_user_op
    def _panel_needs_both_halves(difference, *, loc=None, ip=None):
        return U32(
            llvm.inline_asm(
                U32.mlir_type,
                [difference.ir_value(loc=loc, ip=ip)],
                """{
                    .reg .pred local_difference, panel_difference;
                    setp.ne.b32 local_difference, $1, 0;
                    bar.red.or.pred panel_difference, 0, local_difference;
                    selp.b32 $0, 1, 0, panel_difference;
                }""",
                "=r,r,~{memory}",
                has_side_effects=True,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _pack_rotary_record(cos, sin, panel_base, m, row_base, record):
        # One record stores four cosines followed by four sines.
        row = row_base + record % ROTARY_PANEL_ROWS
        quartet = record // ROTARY_PANEL_ROWS
        low = cute.make_rmem_tensor(ROTARY_RECORD_FLOATS, F32)
        high = cute.make_rmem_tensor(ROTARY_RECORD_FLOATS, F32)
        if row < m:
            first = I64(row) * ROT + 4 * quartet
            for plane in cutlass.range_constexpr(2):
                source = (cos, sin)[plane]
                low4 = cute.make_tensor(low.iterator + 4 * plane, cute.make_layout(4))
                high4 = cute.make_tensor(high.iterator + 4 * plane, cute.make_layout(4))
                cute.autovec_copy(_packed_vector(source + first, 4), low4)
                cute.autovec_copy(_packed_vector(source + first + 48, 4), high4)
        else:
            low.fill(0.0)
            high.fill(0.0)

        difference = U32(0)
        for i in cutlass.range_constexpr(ROTARY_RECORD_FLOATS):
            difference |= low[i].bitcast(U32) ^ high[i].bitcast(U32)
        left_record = panel_base + record * ROTARY_RECORD_FLOATS
        right_record = left_record + ROTARY_PLANE_FLOATS
        cute.autovec_copy(low, _packed_vector(left_record, ROTARY_RECORD_FLOATS))
        cute.autovec_copy(high, _packed_vector(right_record, ROTARY_RECORD_FLOATS))
        return difference

    @cute.jit
    def _pack_rotary_panel(cos, sin, packed, m, panel, thread):
        base = packed + I64(panel) * ROTARY_PANEL_FLOATS
        row_base = panel * ROTARY_PANEL_ROWS
        difference = _pack_rotary_record(cos, sin, base, m, row_base, thread)
        if thread < ROTARY_PANEL_RECORDS - PREPACK_THREADS:
            difference |= _pack_rotary_record(cos, sin, base, m, row_base, thread + PREPACK_THREADS)
        distinct = _panel_needs_both_halves(difference)
        if thread == 0:
            flag = cute.recast_ptr(base + 2 * ROTARY_PLANE_FLOATS, dtype=U32)
            cute.arch.store(flag, distinct)

    @cute.kernel
    def h3_comb_nvfp4_qkv_cutedsl_prepass(
        m,
        n,
        a,
        sa,
        b,
        sb,
        a_out,
        sa_out,
        b_out,
        sb_out,
        a_flags,
        b_flags,
        cos,
        sin,
        packed,
        a_tiles,
        scale_tiles,
        descriptors,
        descriptor_atoms,
    ):
        block, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        if block == 0:
            if thread == 0:
                manager = utils.TensorMapManager(utils.TensorMapUpdateMode.GMEM, DESCRIPTOR_BYTES)
                for slot in cutlass.range_constexpr(DESCRIPTOR_COUNT):
                    dest = manager.get_tensormap_ptr(descriptors + slot * DESCRIPTOR_BYTES)
                    cpasync.copy_tensormap(descriptor_atoms[slot], dest)
                cpasync.fence_tma_desc_release()
        else:
            tile = block - 1
            if tile < a_tiles:
                _scan_and_fold(a, sa, a_out, sa_out, a_flags, m, tile, thread)
            elif tile < scale_tiles:
                _scan_and_fold(b, sb, b_out, sb_out, b_flags, n, tile - a_tiles, thread)
            else:
                _pack_rotary_panel(cos, sin, packed, m, tile - scale_tiles, thread)

    @cute.jit
    def _prepack_rotary_signed_desc(
        m,
        n,
        a,
        sa,
        b,
        sb,
        a_out,
        sa_out,
        b_out,
        sb_out,
        a_flags,
        b_flags,
        cos,
        sin,
        packed,
        descriptors,
        descriptor_atoms,
        stream: cuda.CUstream,
    ):
        a_tiles = cute.ceil_div(m, ROW_TILE)
        scale_tiles = a_tiles + cute.ceil_div(n, ROW_TILE)
        rotary_blocks = cute.ceil_div(m, ROTARY_PANEL_ROWS)
        h3_comb_nvfp4_qkv_cutedsl_prepass(
            m,
            n,
            a,
            sa,
            b,
            sb,
            a_out,
            sa_out,
            b_out,
            sb_out,
            a_flags,
            b_flags,
            cos,
            sin,
            packed,
            a_tiles,
            scale_tiles,
            descriptors,
            descriptor_atoms,
        ).launch(
            grid=(1 + scale_tiles + rotary_blocks, 1, 1),
            block=(PREPACK_THREADS, 1, 1),
            stream=stream,
        )

    # =========================================================================
    # 3. Live-PTX stock-matched Q/K RMSNorm + Partial RoPE & V Streaming Epilogue
    # =========================================================================

    @dsl_user_op
    def _pack_bf16(pair, *, loc=None, ip=None):
        return U32(
            llvm.inline_asm(
                U32.mlir_type,
                [pair[1].ir_value(loc=loc, ip=ip), pair[0].ir_value(loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $1, $2;",
                "=r,f,f",
                has_side_effects=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _unpack(word):
        lo = (word << 16).bitcast(F32)
        hi = (word & U32(0xFFFF0000)).bitcast(F32)
        return lo, hi

    @dsl_user_op
    def _load_angles(pointer, *, loc=None, ip=None):
        fp32 = F32.mlir_type
        pairs = llvm.inline_asm(
            llvm.StructType.get_literal([fp32] * 8),
            [pointer.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b64 c_lo, s_lo, c_hi, s_hi;
                ld.global.v4.b64 {c_lo, s_lo, c_hi, s_hi}, [$8];
                mov.b64 {$0, $1}, c_lo;
                mov.b64 {$2, $3}, s_lo;
                mov.b64 {$4, $5}, c_hi;
                mov.b64 {$6, $7}, s_hi;
            }""",
            "=f,=f,=f,=f,=f,=f,=f,=f,l",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        vals = tuple(F32(llvm.extractvalue(fp32, pairs, [i], loc=loc, ip=ip)) for i in range(8))
        return (vals[0], vals[1]), (vals[2], vals[3]), (vals[4], vals[5]), (vals[6], vals[7])

    @dsl_user_op
    def _load_weights(pointer, *, loc=None, ip=None):
        fp32 = F32.mlir_type
        loaded = llvm.inline_asm(
            llvm.StructType.get_literal([fp32] * 4),
            [pointer.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,r,~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        vals = tuple(F32(llvm.extractvalue(fp32, loaded, [i], loc=loc, ip=ip)) for i in range(4))
        return (vals[0], vals[1]), (vals[2], vals[3])

    @dsl_user_op
    def _store_words(pointer, words, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [pointer.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)]
            + [word.ir_value(loc=loc, ip=ip) for word in words]
            + [I64(0x12F0000000000000).ir_value(loc=loc, ip=ip)],
            "st.global.L2::cache_hint.v8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8}, $9;",
            "l,r,r,r,r,r,r,r,r,l",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _sum8_sq_words(w0, w1, w2, w3):
        # Bit-exact match to stock Triton _minimax_h3_qk_norm_rope_kernel.ptx:
        # ((e0^2 + e2^2) + (e4^2 + e6^2)) + ((e1^2 + e3^2) + (e5^2 + e7^2))
        u0 = _unpack(w0)
        u1 = _unpack(w1)
        u2 = _unpack(w2)
        u3 = _unpack(w3)
        q0 = cute.arch.mul_packed_f32x2(u0, u0)
        q1 = cute.arch.mul_packed_f32x2(u1, u1)
        q2 = cute.arch.mul_packed_f32x2(u2, u2)
        q3 = cute.arch.mul_packed_f32x2(u3, u3)
        s02_13 = cute.arch.add_packed_f32x2(q0, q1)
        s46_57 = cute.arch.add_packed_f32x2(q2, q3)
        even, odd = cute.arch.add_packed_f32x2(s02_13, s46_57)
        return cute.math.add(even, odd, rounding=_RN)

    @cute.jit
    def _load_chunk(
        t2r, lane_load, chunks, fragment, head: cutlass.Constexpr, column_chunk: cutlass.Constexpr
    ):
        source = lane_load.partition_S(chunks[(None, None, 0, 2 * head + column_chunk)])
        cute.copy(t2r, source, fragment)

    @cute.jit
    def _scale_chunk(fragment, words, sums, alpha, column_chunk: cutlass.Constexpr):
        scale = (alpha, alpha)
        for sub in cutlass.range_constexpr(4):
            base_pair = 8 * sub
            for k in cutlass.range_constexpr(8):
                pair = base_pair + k
                val = (fragment[(2 * pair, 0, 0)], fragment[(2 * pair + 1, 0, 0)])
                # Single BF16 round of alpha * acc (matches stock nvfp4_gemm(..., torch.bfloat16)).
                words[32 * column_chunk + pair] = _pack_bf16(cute.arch.mul_packed_f32x2(val, scale))
            if cutlass.const_expr(sums is not None):
                wbase = 32 * column_chunk + base_pair
                r_lo = _sum8_sq_words(
                    words[wbase + 0],
                    words[wbase + 1],
                    words[wbase + 2],
                    words[wbase + 3],
                )
                r_hi = _sum8_sq_words(
                    words[wbase + 4],
                    words[wbase + 5],
                    words[wbase + 6],
                    words[wbase + 7],
                )
                sums[4 * column_chunk + sub] = cute.math.add(r_lo, r_hi, rounding=_RN)

    @cute.jit
    def _drain_overlap(
        t2r,
        lane_load,
        chunks,
        fragment,
        words,
        sums,
        alpha,
        head: cutlass.Constexpr,
        first_chunk: cutlass.Constexpr,
        acc_pipe,
        acs,
    ):
        _load_chunk(t2r, lane_load, chunks, fragment, head, first_chunk)
        cute.arch.fence_view_async_tmem_load()
        acc_pipe.consumer_release(acs)
        _scale_chunk(fragment, words, sums, alpha, first_chunk)

    @cute.jit
    def _drain_chunks(
        t2r,
        lane_load,
        chunks,
        fragment,
        words,
        sums,
        alpha,
        head: cutlass.Constexpr,
        start: cutlass.Constexpr,
        end: cutlass.Constexpr,
    ):
        for chunk in cutlass.range_constexpr(start, end):
            _load_chunk(t2r, lane_load, chunks, fragment, head, chunk)
            _scale_chunk(fragment, words, sums, alpha, chunk)

    @cute.jit
    def _inverse_rms(sums):
        # Exact stock Triton _minimax_h3_qk_norm_rope_kernel.ptx reduction & rsqrt:
        # ((c0 + c4) + (c2 + c6)) + ((c1 + c5) + (c3 + c7)), div.full(128.0), add(eps), rsqrt.approx.ftz
        s04 = cute.math.add(sums[0], sums[4], rounding=_RN)
        s26 = cute.math.add(sums[2], sums[6], rounding=_RN)
        s15 = cute.math.add(sums[1], sums[5], rounding=_RN)
        s37 = cute.math.add(sums[3], sums[7], rounding=_RN)
        ss = cute.math.add(
            cute.math.add(s04, s26, rounding=_RN),
            cute.math.add(s15, s37, rounding=_RN),
            rounding=_RN,
        )
        mean = cute.math.div(ss, F32(float(HEAD_DIM)), full=True)
        mean_eps = cute.math.add(mean, F32(EPS), rounding=_RN)
        return cute.math.rsqrt(mean_eps, approx=True, ftz=True)

    @cute.jit
    def _apply_weight(word, weight, norm):
        # Exact stock Triton norm multiply order: (x * inv_rms) * w.
        scaled = cute.arch.mul_packed_f32x2(_unpack(word), (norm, norm))
        return cute.arch.mul_packed_f32x2(scaled, weight)

    @cute.jit
    def _rotate_pair(words, pair: cutlass.Constexpr, norm, lw, rw, lc, ls, rc, rs):
        left = _apply_weight(words[pair], lw, norm)
        right = _apply_weight(words[pair + 24], rw, norm)
        # Exact stock Triton RoPE FMA order: mul(rot_b, sin) FIRST, then fma(y, cos, tmp).
        tmp_l = cute.arch.mul_packed_f32x2((-right[0], -right[1]), ls)
        tmp_r = cute.arch.mul_packed_f32x2(left, rs)
        words[pair] = _pack_bf16(cute.arch.fma_packed_f32x2(left, lc, tmp_l))
        words[pair + 24] = _pack_bf16(cute.arch.fma_packed_f32x2(right, rc, tmp_r))

    @cute.jit
    def _store_chunk(dest, words, chunk: cutlass.Constexpr):
        i = chunk * 8
        _store_words(
            dest + chunk * 16,
            (
                words[i],
                words[i + 1],
                words[i + 2],
                words[i + 3],
                words[i + 4],
                words[i + 5],
                words[i + 6],
                words[i + 7],
            ),
        )

    @cute.jit
    def _normalize_and_store(words0, words1, sums0, sums1, weight, angles, row, dest0, dest1):
        norm0 = _inverse_rms(sums0)
        norm1 = _inverse_rms(sums1)
        weights = weight.iterator
        panel = angles.iterator + I64(row // ROTARY_PANEL_ROWS) * ROTARY_PANEL_FLOATS
        flag = cute.recast_ptr(panel + 2 * ROTARY_PLANE_FLOATS, dtype=U32)
        distinct = cute.arch.load(flag, U32)
        base_angles = panel + (row % ROTARY_PANEL_ROWS) * ROTARY_RECORD_FLOATS
        for chunk in cutlass.range_constexpr(3):
            for group in cutlass.range_constexpr(4):
                quartet = chunk * 4 + group
                pair = 2 * quartet
                record = base_angles + (ROTARY_PANEL_ROWS * ROTARY_RECORD_FLOATS) * quartet
                lc0, lc1, ls0, ls1 = _load_angles(record)
                rc0, rc1, rs0, rs1 = lc0, lc1, ls0, ls1
                if distinct != 0:
                    rc0, rc1, rs0, rs1 = _load_angles(record + ROTARY_PLANE_FLOATS)
                lw0, lw1 = _load_weights(weights + 4 * quartet)
                rw0, rw1 = _load_weights(weights + 4 * quartet + 48)
                _rotate_pair(words0, pair, norm0, lw0, rw0, lc0, ls0, rc0, rs0)
                _rotate_pair(words1, pair, norm1, lw0, rw0, lc0, ls0, rc0, rs0)
                _rotate_pair(words0, pair + 1, norm0, lw1, rw1, lc1, ls1, rc1, rs1)
                _rotate_pair(words1, pair + 1, norm1, lw1, rw1, lc1, ls1, rc1, rs1)
            _store_chunk(dest0, words0, chunk)
            _store_chunk(dest1, words1, chunk)
            _store_chunk(dest0, words0, chunk + 3)
            _store_chunk(dest1, words1, chunk + 3)

        for chunk in cutlass.range_constexpr(6, 8):
            for group in cutlass.range_constexpr(4):
                quartet = chunk * 4 + group
                pair = 2 * quartet
                w0, w1 = _load_weights(weights + quartet * 4)
                words0[pair] = _pack_bf16(_apply_weight(words0[pair], w0, norm0))
                words1[pair] = _pack_bf16(_apply_weight(words1[pair], w0, norm1))
                words0[pair + 1] = _pack_bf16(_apply_weight(words0[pair + 1], w1, norm0))
                words1[pair + 1] = _pack_bf16(_apply_weight(words1[pair + 1], w1, norm1))
            _store_chunk(dest0, words0, chunk)
            _store_chunk(dest1, words1, chunk)

    @cute.jit
    def _store_projection(
        acc,
        out,
        scale,
        weight,
        packed,
        row_cta,
        local_tile,
        tid,
        acc_pipe,
        acs,
        normalize: cutlass.Constexpr,
    ):
        chunks = cute.flat_divide(acc, (128, 64))
        atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), F32)
        t2r = tcgen05.make_tmem_copy(atom, chunks[(None, None, 0, 0)])
        lane_load = t2r.get_slice(tid)
        coords = lane_load.partition_D(cute.make_identity_tensor((128, 64)))
        fragment = cute.make_rmem_tensor(coords.shape, F32)
        words0 = cute.make_rmem_tensor(64, U32)
        words1 = cute.make_rmem_tensor(64, U32)
        sums0 = None
        sums1 = None
        if cutlass.const_expr(normalize):
            sums0 = cute.make_rmem_tensor(8, F32)
            sums1 = cute.make_rmem_tensor(8, F32)
            sums0.fill(0.0)
            sums1.fill(0.0)

        # Read the overlapping suffix or prefix before releasing the accumulator.
        if acs.phase == 0:
            _drain_overlap(
                t2r, lane_load, chunks, fragment, words1, sums1, scale, 1, 1, acc_pipe, acs
            )
            _drain_chunks(t2r, lane_load, chunks, fragment, words1, sums1, scale, 1, 0, 1)
            _drain_chunks(t2r, lane_load, chunks, fragment, words0, sums0, scale, 0, 0, 2)
        else:
            _drain_overlap(
                t2r, lane_load, chunks, fragment, words0, sums0, scale, 0, 0, acc_pipe, acs
            )
            _drain_chunks(t2r, lane_load, chunks, fragment, words0, sums0, scale, 0, 1, 2)
            _drain_chunks(t2r, lane_load, chunks, fragment, words1, sums1, scale, 1, 0, 2)

        local_row, _ = coords[(0, 0, 0)]
        row = row_cta + local_row
        if row < out.shape[0]:
            head0 = out.iterator + (I64(row) * PROJECTION + local_tile * 256)
            head1 = head0 + 128
            if cutlass.const_expr(normalize):
                _normalize_and_store(
                    words0, words1, sums0, sums1, weight, packed, row, head0, head1
                )
            else:
                for chunk in cutlass.range_constexpr(8):
                    _store_chunk(head0, words0, chunk)
                    _store_chunk(head1, words1, chunk)
        cute.arch.fence_view_async_tmem_load()

    @cute.jit
    def _write_value_chunk(fragment, scale, pointer, row_valid):
        words = cute.make_rmem_tensor(16, U32)
        for pair in cutlass.range_constexpr(16):
            projected = (fragment[(2 * pair, 0, 0)], fragment[(2 * pair + 1, 0, 0)])
            # Single BF16 round of alpha * acc (matches stock nvfp4_gemm(..., torch.bfloat16)).
            words[pair] = _pack_bf16(cute.arch.mul_packed_f32x2(projected, (scale, scale)))
        if row_valid:
            for group in cutlass.range_constexpr(2):
                start = 8 * group
                _store_words(
                    pointer + 16 * group,
                    (
                        words[start],
                        words[start + 1],
                        words[start + 2],
                        words[start + 3],
                        words[start + 4],
                        words[start + 5],
                        words[start + 6],
                        words[start + 7],
                    ),
                )

    @cute.jit
    def _stream_value(acc, out, scale, row_cta, local_tile, tid, acc_pipe, acs):
        chunks = cute.flat_divide(acc, (128, 32))
        atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), F32)
        t2r = tcgen05.make_tmem_copy(atom, chunks[(None, None, 0, 0)])
        lane_load = t2r.get_slice(tid)
        coords = lane_load.partition_D(cute.make_identity_tensor((128, 32)))
        fragment = cute.make_rmem_tensor(coords.shape, F32)
        next_fragment = cute.make_rmem_tensor(coords.shape, F32)
        local_row, _ = coords[(0, 0, 0)]
        row = row_cta + local_row
        valid = row < out.shape[0]
        dest = out.iterator + I64(row) * PROJECTION + local_tile * 256

        seam = 6 * (1 - acs.phase)
        first = lane_load.partition_S(chunks[(None, None, 0, seam)])
        second = lane_load.partition_S(chunks[(None, None, 0, seam + 1)])
        cute.copy(t2r, first, fragment)
        cute.copy(t2r, second, next_fragment)
        cute.arch.fence_view_async_tmem_load()
        acc_pipe.consumer_release(acs)
        _write_value_chunk(fragment, scale, dest + 32 * seam, valid)
        _write_value_chunk(next_fragment, scale, dest + 32 * (seam + 1), valid)

        # The other six 32-column fragments are disjoint from the next window.
        for index in cutlass.range_constexpr(6):
            column = index + 2 * acs.phase
            source = lane_load.partition_S(chunks[(None, None, 0, column)])
            cute.copy(t2r, source, fragment)
            _write_value_chunk(fragment, scale, dest + 32 * column, valid)
        cute.arch.fence_view_async_tmem_load()

    @cute.jit
    def _store_tile(
        acc,
        q,
        k,
        v,
        alpha,
        weight_q,
        weight_k,
        packed,
        row_cta,
        col_tile,
        tid,
        acc_pipe,
        acs,
    ):
        scale = alpha[0]
        if col_tile >= 56:
            _stream_value(acc, v, scale, row_cta, col_tile - 56, tid, acc_pipe, acs)
        else:
            out = q
            weight = weight_q
            tile = col_tile
            if col_tile >= 28:
                out = k
                weight = weight_k
                tile = col_tile - 28
            _store_projection(
                acc, out, scale, weight, packed, row_cta, tile, tid, acc_pipe, acs, True
            )

    # =========================================================================
    # 4. Persistent SM100 tcgen05 2-CTA block-scaled NVFP4 QKV GEMM (KF r02)
    # =========================================================================

    @cute.jit
    def _operand_descriptor(pointer):
        # K_SW128 uses a 1024-byte stride between eight-row groups.
        fields = (2 << 61) | (1 << 46) | (64 << 32) | (1 << 16)
        return I64(pointer.toint() >> 4) | I64(fields)

    @cute.jit
    def _scale_descriptor(pointer):
        # Each swizzled scale atom stores eight 16-byte lanes per core matrix.
        fields = (1 << 46) | (8 << 32) | (1 << 16)
        return I64(pointer.toint() >> 4) | I64(fields)

    @dsl_user_op
    def _mma_stage(
        acc,
        a_desc,
        b_desc,
        sa_desc,
        sb_desc,
        sfa,
        sfb,
        accumulate,
        first_prefetched,
        *,
        loc=None,
        ip=None,
    ):
        scale_copies = []
        multiplications = []
        for micro in range(4):
            copies = f"""
                add.u64 source, $3, {32 * micro};
                add.u32 target, $5, {4 * micro};
                tcgen05.cp.cta_group::2.32x128b.warpx4 [target], source;
                add.u64 source, $4, {32 * micro};
                add.u32 target, $6, {8 * micro};
                tcgen05.cp.cta_group::2.32x128b.warpx4 [target], source;
                add.u64 source, source, 128;
                add.u32 target, target, 4;
                tcgen05.cp.cta_group::2.32x128b.warpx4 [target], source;
            """
            predicate = "use_d" if micro == 0 else "after_first"
            multiply = f"""
                add.u64 a_slice, $1, {2 * micro};
                add.u64 b_slice, $2, {2 * micro};
                add.u32 sa_slice, $5, {4 * micro};
                add.u32 sb_slice, $6, {8 * micro};
                tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16
                  [$0], a_slice, b_slice, $7, [sa_slice], [sb_slice], {predicate};
            """
            if first_prefetched and micro == 0:
                copies = ""
                multiply = multiply.replace("$5, 0", "$5, 48").replace("$6, 0", "$6, 40")
            scale_copies.append(copies)
            multiplications.append(multiply)
        commands = [command for pair in zip(scale_copies, multiplications) for command in pair]
        body = (
            """{
            .reg .b64 source, a_slice, b_slice;
            .reg .b32 target, sa_slice, sb_slice;
            .reg .pred use_d, after_first;
            setp.ne.b32 use_d, $8, 0;
            setp.eq.b32 after_first, $8, $8;
        """
            + "".join(commands)
            + "}"
        )
        operands = (
            acc,
            a_desc,
            b_desc,
            sa_desc,
            sb_desc,
            sfa,
            sfb,
            I32(MMA_DESCRIPTOR),
            accumulate,
        )
        llvm.inline_asm(
            None,
            [operand.ir_value(loc=loc, ip=ip) for operand in operands],
            body,
            "r,l,l,l,l,r,r,r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _preload_first_scales(tmem, sa_desc, sb_desc, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [operand.ir_value(loc=loc, ip=ip) for operand in (tmem, sa_desc, sb_desc)],
            """{
                .reg .b32 slot;
                .reg .b64 second_half;
                add.u32 slot, $0, 496;
                tcgen05.cp.cta_group::2.32x128b.warpx4 [slot], $1;
                add.u32 slot, slot, 8;
                tcgen05.cp.cta_group::2.32x128b.warpx4 [slot], $2;
                add.u32 slot, slot, 4;
                add.u64 second_half, $2, 128;
                tcgen05.cp.cta_group::2.32x128b.warpx4 [slot], second_half;
            }""",
            "r,l,l,~{memory}",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _mma(mn: cutlass.Constexpr, group: cutlass.Constexpr):
        return sm100.make_blockscaled_trivial_tiled_mma(
            FP4,
            FP4,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            SF,
            SCALE_VECTOR,
            group,
            mn,
        )

    @cute.jit
    def _partition_load(
        atom,
        gmem,
        smem,
        tile_mk: cutlass.Constexpr,
        mma_slice,
        coord,
        layout,
        is_a: cutlass.Constexpr,
        is_scale: cutlass.Constexpr,
    ):
        tiles = cute.local_tile(gmem, tile_mk, (None, None, None))
        if cutlass.const_expr(is_a):
            mapped = mma_slice.partition_A(tiles)
        else:
            mapped = mma_slice.partition_B(tiles)
        dest, source = cpasync.tma_partition(
            atom, coord, layout, cute.group_modes(smem, 0, 3), cute.group_modes(mapped, 0, 3)
        )
        if cutlass.const_expr(is_scale):
            dest = cute.filter_zeros(dest)
            source = cute.filter_zeros(source)
        return dest, source

    @cute.jit
    def _tile_index(work: I32, m_clusters: I32, strip_tail: cutlass.Constexpr):
        n_tiles = N_QKV // TILE_N
        strip_capacity = M_STRIP * n_tiles
        strip_base = (work // strip_capacity) * M_STRIP
        inside = work % strip_capacity
        tm = strip_base + inside % M_STRIP
        tn = inside // M_STRIP
        if cutlass.const_expr(strip_tail != 0):
            if strip_base == m_clusters - strip_tail:
                tm = strip_base + inside % strip_tail
                tn = inside // strip_tail
        return tm, tn

    @cute.kernel
    def h3_comb_nvfp4_qkv_cutedsl_kernel(
        mma: cute.TiledMma,
        mma_scale_b: cute.TiledMma,
        vmnk: cute.Layout,
        vmnk_scale_b: cute.Layout,
        load_a: cute.CopyAtom,
        ga: cute.Tensor,
        a_layout: cute.ComposedLayout,
        load_b: cute.CopyAtom,
        gb: cute.Tensor,
        b_layout: cute.ComposedLayout,
        load_sa: cute.CopyAtom,
        gsa: cute.Tensor,
        sa_layout: cute.Layout,
        load_sb: cute.CopyAtom,
        gsb: cute.Tensor,
        sb_layout: cute.Layout,
        bytes_per_step: cutlass.Constexpr,
        descriptors: cute.Pointer,
        a_flags: cute.Tensor,
        b_flags: cute.Tensor,
        out_q: cute.Tensor,
        out_k: cute.Tensor,
        out_v: cute.Tensor,
        alpha: cute.Tensor,
        wq: cute.Tensor,
        wk: cute.Tensor,
        angles: cute.Tensor,
        m_tiles: I32,
        m_clusters: I32,
        resident: I32,
        strip_tail: cutlass.Constexpr,
    ):
        @cute.struct
        class Barriers:
            ab: cute.struct.MemRange[I64, 2 * AB_STAGES]
            acc: cute.struct.MemRange[I64, 2]
            dealloc: I64
            tmem_ptr: I32

        tid = cute.arch.thread_idx()[0]
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cluster_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        coord = vmnk.get_flat_coord(cluster_rank)
        coord_sb = vmnk_scale_b.get_flat_coord(cluster_rank)
        peer = coord[0]
        leader = peer == 0
        cluster_id = cute.arch.block_idx()[0] // CLUSTER[0]
        total = m_clusters * (N_QKV // TILE_N // CLUSTER[1])

        alloc = utils.SmemAllocator()
        bars = alloc.allocate(Barriers)
        a = alloc.allocate_tensor(FP4, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
        b = alloc.allocate_tensor(FP4, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner)
        sa = alloc.allocate_tensor(SF, sa_layout, byte_alignment=128)
        sb = alloc.allocate_tensor(SF, sb_layout, byte_alignment=128)
        weights = alloc.allocate_tensor(F32, cute.make_layout((128, 2)), byte_alignment=32)

        thread = pipeline.Agent.Thread
        prod = pipeline.CooperativeGroup(thread)
        ab_cons = pipeline.CooperativeGroup(thread, CLUSTER[0] // 2 + CLUSTER[1] - 1)
        ab = pipeline.PipelineTmaUmma.create(
            num_stages=AB_STAGES,
            producer_group=prod,
            consumer_group=ab_cons,
            tx_count=bytes_per_step,
            barrier_storage=bars.ab.data_ptr(),
            cta_layout_vmnk=vmnk,
            defer_sync=True,
        )
        acc_cons = pipeline.CooperativeGroup(thread, 256)
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=prod,
            consumer_group=acc_cons,
            barrier_storage=bars.acc.data_ptr(),
            cta_layout_vmnk=vmnk,
            defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            bars.tmem_ptr.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=160),
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=bars.dealloc.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=CLUSTER, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=CLUSTER)
        if warp < 4:
            weights[(tid, 0)] = wq[tid].to(F32)
            weights[(tid, 1)] = wk[tid].to(F32)
        tmem.allocate(512)
        if warp < 5:
            # The epilogue threads also publish their CTA-local weights here.
            tmem.wait_for_alloc()

        if warp == 5:
            manager = utils.TensorMapManager(utils.TensorMapUpdateMode.GMEM, DESCRIPTOR_BYTES)
            for slot in cutlass.range_constexpr(DESCRIPTOR_COUNT):
                acquire_desc = manager.get_tensormap_ptr(descriptors + slot * DESCRIPTOR_BYTES)
                cpasync.fence_tma_desc_acquire(acquire_desc)
            a_coord = cute.make_layout(cute.slice_(vmnk, (0, 0, None, 0)).shape)
            b_coord = cute.make_layout(cute.slice_(vmnk, (0, None, 0, 0)).shape)
            sb_coord = cute.make_layout(cute.slice_(vmnk_scale_b, (0, None, 0, 0)).shape)
            mma_slice = mma.get_slice(peer)
            mma_sb_slice = mma_scale_b.get_slice(0)
            da, xa = _partition_load(
                load_a, ga, a, (TILE_M, TILE_K), mma_slice, coord[2], a_coord, True, False
            )
            db, xb = _partition_load(
                load_b, gb, b, (TILE_N, TILE_K), mma_slice, coord[1], b_coord, False, False
            )
            dsa, xsa = _partition_load(
                load_sa, gsa, sa, (TILE_M, TILE_K), mma_slice, coord[2], a_coord, True, True
            )
            dsb, xsb = _partition_load(
                load_sb, gsb, sb, (TILE_N, TILE_K), mma_sb_slice, coord_sb[1], sb_coord, False, True
            )
            a_mask = cpasync.create_tma_multicast_mask(vmnk, coord, mcast_mode=2)
            b_mask = cpasync.create_tma_multicast_mask(vmnk, coord, mcast_mode=1)
            sb_mask = cpasync.create_tma_multicast_mask(vmnk_scale_b, coord_sb, mcast_mode=1)
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, AB_STAGES)
            for work in cutlass.range(cluster_id, total, resident, unroll=1):
                tm, tn = _tile_index(work, m_clusters, strip_tail)
                # A padded multi-M cluster runs the same pipeline on a valid input tile.
                tm = cutlass.min(tm, m_tiles - 1)
                a_side = cute.arch.make_warp_uniform(a_flags[tm]) * (OPERANDS * DESCRIPTOR_BYTES)
                b_side = cute.arch.make_warp_uniform(b_flags[tn]) * (OPERANDS * DESCRIPTOR_BYTES)
                generic = cute.AddressSpace.generic
                a_desc = manager.get_tensormap_ptr(descriptors + a_side, generic)
                b_desc = manager.get_tensormap_ptr(descriptors + b_side + DESCRIPTOR_BYTES, generic)
                sa_desc = manager.get_tensormap_ptr(
                    descriptors + a_side + 2 * DESCRIPTOR_BYTES, generic
                )
                sb_desc = manager.get_tensormap_ptr(
                    descriptors + b_side + 3 * DESCRIPTOR_BYTES, generic
                )
                ready = ab.producer_try_acquire(state)
                for step in cutlass.range(K_STEPS, unroll=1):
                    ab.producer_acquire(state, ready)
                    ptr = ab.producer_get_barrier(state)
                    stage = state.index
                    cute.copy(
                        load_a,
                        xa[(None, tm, step, 0)],
                        da[(None, stage)],
                        tma_bar_ptr=ptr,
                        mcast_mask=a_mask,
                        tma_desc_ptr=a_desc,
                    )
                    cute.copy(
                        load_b,
                        xb[(None, tn, step, 0)],
                        db[(None, stage)],
                        tma_bar_ptr=ptr,
                        mcast_mask=b_mask,
                        tma_desc_ptr=b_desc,
                    )
                    cute.copy(
                        load_sa,
                        xsa[(None, tm, step, 0)],
                        dsa[(None, stage)],
                        tma_bar_ptr=ptr,
                        mcast_mask=a_mask,
                        tma_desc_ptr=sa_desc,
                    )
                    cute.copy(
                        load_sb,
                        xsb[(None, tn, step, 0)],
                        dsb[(None, stage)],
                        tma_bar_ptr=ptr,
                        mcast_mask=sb_mask,
                        tma_desc_ptr=sb_desc,
                    )
                    state.advance()
                    ready = ab.producer_try_acquire(state)
            ab.producer_tail(state)

        frag = mma.make_fragment_C(mma.partition_shape_C((TILE_M, TILE_N)))
        accum_layout = cute.make_layout(
            (*frag.shape, 2), stride=(*frag.stride, ACC_OFFSET * frag.stride[0][1])
        )
        if warp == 4:
            tmem_addr = tmem.retrieve_ptr(F32).toint()
            desc_a = _operand_descriptor(a.iterator)
            desc_b = _operand_descriptor(b.iterator)
            desc_sa = _scale_descriptor(sa.iterator)
            desc_sb = _scale_descriptor(sb.iterator)
            bs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, AB_STAGES)
            aps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            for work in cutlass.range(cluster_id, total, resident, unroll=1):
                if leader:
                    ab.consumer_wait(bs, ab.consumer_try_wait(bs))
                    stage = bs.index
                    sa_desc_step = desc_sa + 128 * stage
                    sb_desc_step = desc_sb + 256 * stage
                    with cute.arch.elect_one():
                        _preload_first_scales(tmem_addr, sa_desc_step, sb_desc_step)
                    acc_pipe.producer_acquire(aps)
                    acc_addr = tmem_addr + (aps.phase ^ 1) * ACC_OFFSET
                    stage_units = stage * (AB_STAGE_BYTES // 16)
                    with cute.arch.elect_one():
                        _mma_stage(
                            acc_addr,
                            desc_a + stage_units,
                            desc_b + stage_units,
                            sa_desc_step,
                            sb_desc_step,
                            tmem_addr + SF_OFFSET,
                            tmem_addr + SF_OFFSET + SFA_COLS,
                            I32(0),
                            True,
                        )
                    ab.consumer_release(bs)
                    bs.advance()
                    ready = ab.consumer_try_wait(bs)
                    for step in cutlass.range(1, K_STEPS, unroll=1):
                        ab.consumer_wait(bs, ready)
                        stage = bs.index
                        stage_units = stage * (AB_STAGE_BYTES // 16)
                        with cute.arch.elect_one():
                            _mma_stage(
                                acc_addr,
                                desc_a + stage_units,
                                desc_b + stage_units,
                                desc_sa + 128 * stage,
                                desc_sb + 256 * stage,
                                tmem_addr + SF_OFFSET,
                                tmem_addr + SF_OFFSET + SFA_COLS,
                                I32(1),
                                False,
                            )
                        ab.consumer_release(bs)
                        bs.advance()
                        ready = ab.consumer_try_wait(bs)
                    acc_pipe.producer_commit(aps)
                aps.advance()
            acc_pipe.producer_tail(aps)

        if warp < 4:
            base = tmem.retrieve_ptr(F32)
            accumulators = cute.make_tensor(base, accum_layout)
            acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            for work in cutlass.range(cluster_id, total, resident, unroll=1):
                tm, tn = _tile_index(work, m_clusters, strip_tail)
                acc_pipe.consumer_wait(acs)
                if tm < m_tiles:
                    accumulator = accumulators[((None, None), 0, 0, acs.phase)]
                    _store_tile(
                        accumulator,
                        out_q,
                        out_k,
                        out_v,
                        alpha,
                        weights[(None, 0)],
                        weights[(None, 1)],
                        angles,
                        tm * TILE_M + peer * 128,
                        tn,
                        tid,
                        acc_pipe,
                        acs,
                    )
                else:
                    acc_pipe.consumer_release(acs)
                acs.advance()
            tmem.relinquish_alloc_permit()
            pipeline.NamedBarrier(barrier_id=2, num_threads=128).arrive_and_wait()
            tmem.free(base)

    @cute.jit
    def _launch(
        m: I32,
        a: cute.Pointer,
        sfa: cute.Pointer,
        b: cute.Pointer,
        sfb: cute.Pointer,
        a_folded: cute.Pointer,
        sfa_folded: cute.Pointer,
        b_folded: cute.Pointer,
        sfb_folded: cute.Pointer,
        a_flag_ptr: cute.Pointer,
        b_flag_ptr: cute.Pointer,
        alpha: cute.Pointer,
        weight_q: cute.Pointer,
        weight_k: cute.Pointer,
        cosine: cute.Pointer,
        sine: cute.Pointer,
        packed: cute.Pointer,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        descriptors: cute.Pointer,
        max_clusters: cutlass.Constexpr,
        strip_tail: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        mma = _mma((TILE_M, TILE_N), tcgen05.CtaGroup.TWO)
        mma_scale_b = _mma((TILE_M // 2, TILE_N), tcgen05.CtaGroup.ONE)
        tile = (TILE_M, TILE_N, TILE_K)
        tile_scale_b = (TILE_M // 2, TILE_N, TILE_K)
        cluster = cute.make_layout((*CLUSTER, 1))
        vmnk = cute.tiled_divide(cluster, (mma.thr_id.shape,))
        vmnk_scale_b = cute.tiled_divide(cluster, (mma_scale_b.thr_id.shape,))

        a_global = cute.make_tensor(a, cute.make_layout((m, K_DIM, 1), stride=(K_DIM, 1, 0)))
        b_global = cute.make_tensor(b, cute.make_layout((N_QKV, K_DIM, 1), stride=(K_DIM, 1, 0)))
        sa_global = cute.make_tensor(
            sfa, scales.tile_atom_to_shape_SF(a_global.shape, SCALE_VECTOR)
        )
        sb_global = cute.make_tensor(
            sfb, scales.tile_atom_to_shape_SF(b_global.shape, SCALE_VECTOR)
        )
        a_shared = sm100.make_smem_layout_a(mma, tile, FP4, AB_STAGES)
        b_shared = sm100.make_smem_layout_b(mma, tile, FP4, AB_STAGES)
        sa_shared = scales.make_smem_layout_sfa(mma, tile, SCALE_VECTOR, AB_STAGES)
        sb_shared = scales.make_smem_layout_sfb(mma, tile, SCALE_VECTOR, AB_STAGES)
        a_stage = cute.slice_(a_shared, (None, None, None, 0))
        b_stage = cute.slice_(b_shared, (None, None, None, 0))
        sa_stage = cute.slice_(sa_shared, (None, None, None, 0))
        sb_stage = cute.slice_(sb_shared, (None, None, None, 0))
        load_a, ga = cute.nvgpu.make_tiled_tma_atom_A(
            sm100.cluster_shape_to_tma_atom_A(CLUSTER, mma.thr_id),
            a_global,
            a_stage,
            tile,
            mma,
            vmnk.shape,
        )
        load_b, gb = cute.nvgpu.make_tiled_tma_atom_B(
            sm100.cluster_shape_to_tma_atom_B(CLUSTER, mma.thr_id),
            b_global,
            b_stage,
            tile,
            mma,
            vmnk.shape,
        )
        load_sa, gsa = cute.nvgpu.make_tiled_tma_atom_A(
            sm100.cluster_shape_to_tma_atom_A(CLUSTER, mma.thr_id),
            sa_global,
            sa_stage,
            tile,
            mma,
            vmnk.shape,
            internal_type=cutlass.Int16,
        )
        load_sb, gsb = cute.nvgpu.make_tiled_tma_atom_B(
            sm100.cluster_shape_to_tma_atom_SFB(CLUSTER, mma.thr_id),
            sb_global,
            sb_stage,
            tile_scale_b,
            mma_scale_b,
            vmnk_scale_b.shape,
            internal_type=cutlass.Int16,
        )
        load_a_folded, _ = cute.nvgpu.make_tiled_tma_atom_A(
            sm100.cluster_shape_to_tma_atom_A(CLUSTER, mma.thr_id),
            cute.make_tensor(a_folded, a_global.layout),
            a_stage,
            tile,
            mma,
            vmnk.shape,
        )
        load_b_folded, _ = cute.nvgpu.make_tiled_tma_atom_B(
            sm100.cluster_shape_to_tma_atom_B(CLUSTER, mma.thr_id),
            cute.make_tensor(b_folded, b_global.layout),
            b_stage,
            tile,
            mma,
            vmnk.shape,
        )
        load_sa_folded, _ = cute.nvgpu.make_tiled_tma_atom_A(
            sm100.cluster_shape_to_tma_atom_A(CLUSTER, mma.thr_id),
            cute.make_tensor(sfa_folded, sa_global.layout),
            sa_stage,
            tile,
            mma,
            vmnk.shape,
            internal_type=cutlass.Int16,
        )
        load_sb_folded, _ = cute.nvgpu.make_tiled_tma_atom_B(
            sm100.cluster_shape_to_tma_atom_SFB(CLUSTER, mma.thr_id),
            cute.make_tensor(sfb_folded, sb_global.layout),
            sb_stage,
            tile_scale_b,
            mma_scale_b,
            vmnk_scale_b.shape,
            internal_type=cutlass.Int16,
        )
        bytes_per_step = 2 * (
            cute.size_in_bytes(FP4, a_stage)
            + cute.size_in_bytes(FP4, b_stage)
            + cute.size_in_bytes(SF, sa_stage)
            + cute.size_in_bytes(SF, sb_stage)
        )
        out_layout = cute.make_layout((m, PROJECTION), stride=(PROJECTION, 1))
        out_q = cute.make_tensor(q, out_layout)
        out_k = cute.make_tensor(k, out_layout)
        out_v = cute.make_tensor(v, out_layout)
        angle_panels = cute.ceil_div(m, ROTARY_PANEL_ROWS)
        angles = cute.make_tensor(packed, cute.make_layout(angle_panels * ROTARY_PANEL_FLOATS))
        aqkv = cute.make_tensor(alpha, cute.make_layout(1))
        wq = cute.make_tensor(weight_q, cute.make_layout(HEAD_DIM))
        wk = cute.make_tensor(weight_k, cute.make_layout(HEAD_DIM))

        m_tiles = cute.ceil_div(m, TILE_M)
        a_flags = cute.make_tensor(a_flag_ptr, cute.make_layout(m_tiles))
        b_flags = cute.make_tensor(b_flag_ptr, cute.make_layout(N_QKV // TILE_N))
        m_clusters = cute.ceil_div(m_tiles, CLUSTER[0] // 2)
        n_clusters = N_QKV // TILE_N // CLUSTER[1]
        resident = cutlass.min(m_clusters * n_clusters, max_clusters)
        _prepack_rotary_signed_desc(
            m,
            I32(N_QKV),
            cute.recast_ptr(a, dtype=U8),
            cute.recast_ptr(sfa, dtype=U32),
            cute.recast_ptr(b, dtype=U8),
            cute.recast_ptr(sfb, dtype=U32),
            cute.recast_ptr(a_folded, dtype=U8),
            cute.recast_ptr(sfa_folded, dtype=U32),
            cute.recast_ptr(b_folded, dtype=U8),
            cute.recast_ptr(sfb_folded, dtype=U32),
            a_flag_ptr,
            b_flag_ptr,
            cosine,
            sine,
            packed,
            descriptors,
            (
                load_a,
                load_b,
                load_sa,
                load_sb,
                load_a_folded,
                load_b_folded,
                load_sa_folded,
                load_sb_folded,
            ),
            stream,
        )
        h3_comb_nvfp4_qkv_cutedsl_kernel(
            mma,
            mma_scale_b,
            vmnk,
            vmnk_scale_b,
            load_a,
            ga,
            a_shared,
            load_b,
            gb,
            b_shared,
            load_sa,
            gsa,
            sa_shared,
            load_sb,
            gsb,
            sb_shared,
            bytes_per_step,
            descriptors,
            a_flags,
            b_flags,
            out_q,
            out_k,
            out_v,
            aqkv,
            wq,
            wk,
            angles,
            m_tiles,
            m_clusters,
            resident,
            strip_tail,
        ).launch(
            grid=(resident * CLUSTER[0], CLUSTER[1], 1),
            cluster=(*CLUSTER, 1),
            block=(192, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    def _arg(tensor: torch.Tensor, dtype, alignment: int = 32):
        return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=alignment)

    # =========================================================================
    # 5. Per-(device, stream) scratch buffer cache & compile cache
    # =========================================================================

    class _ScratchBuffers(NamedTuple):
        max_rows: int
        a_folded: torch.Tensor
        sa_folded: torch.Tensor
        b_folded: torch.Tensor
        sb_folded: torch.Tensor
        a_flags: torch.Tensor
        b_flags: torch.Tensor
        angles: torch.Tensor
        descriptors: torch.Tensor
        a_folded_ptr: object
        sa_folded_ptr: object
        b_folded_ptr: object
        sb_folded_ptr: object
        a_flags_ptr: object
        b_flags_ptr: object
        angles_ptr: object
        descriptors_ptr: object

    def _alloc_aligned_bytes(nbytes: int, align: int, device: torch.device) -> torch.Tensor:
        buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
        if buf.data_ptr() % align == 0:
            return buf
        padded = torch.empty(nbytes + align, dtype=torch.uint8, device=device)
        offset = (align - (padded.data_ptr() % align)) % align
        return padded[offset : offset + nbytes]

    def _alloc_scratch(
        rows: int, device: torch.device, existing: _ScratchBuffers | None = None
    ) -> _ScratchBuffers:
        a_folded = torch.empty((rows, K_HALF), dtype=torch.uint8, device=device)
        sa_folded = torch.empty((_pad_up(rows, 128) * SF_K,), dtype=torch.uint8, device=device)
        a_flags = torch.empty(
            ((rows + ROW_TILE - 1) // ROW_TILE,), dtype=torch.int32, device=device
        )
        panels = (rows + ROTARY_PANEL_ROWS - 1) // ROTARY_PANEL_ROWS
        angles = torch.empty((panels, ROTARY_PANEL_FLOATS), dtype=torch.float32, device=device)
        if existing is not None:
            b_folded = existing.b_folded
            sb_folded = existing.sb_folded
            b_flags = existing.b_flags
            descriptors = existing.descriptors
            b_folded_ptr = existing.b_folded_ptr
            sb_folded_ptr = existing.sb_folded_ptr
            b_flags_ptr = existing.b_flags_ptr
            descriptors_ptr = existing.descriptors_ptr
        else:
            b_folded = torch.empty((N_QKV, K_HALF), dtype=torch.uint8, device=device)
            sb_folded = torch.empty((SF_B_LEN,), dtype=torch.uint8, device=device)
            b_flags = torch.empty((N_QKV // ROW_TILE,), dtype=torch.int32, device=device)
            descriptors = _alloc_aligned_bytes(DESCRIPTOR_SCRATCH_BYTES, DESCRIPTOR_BYTES, device)
            b_folded_ptr = _arg(b_folded, FP4)
            sb_folded_ptr = _arg(sb_folded, SF)
            b_flags_ptr = _arg(b_flags, I32)
            descriptors_ptr = _arg(descriptors, U8, DESCRIPTOR_BYTES)
        return _ScratchBuffers(
            max_rows=rows,
            a_folded=a_folded,
            sa_folded=sa_folded,
            b_folded=b_folded,
            sb_folded=sb_folded,
            a_flags=a_flags,
            b_flags=b_flags,
            angles=angles,
            descriptors=descriptors,
            a_folded_ptr=_arg(a_folded, FP4),
            sa_folded_ptr=_arg(sa_folded, SF),
            b_folded_ptr=b_folded_ptr,
            sb_folded_ptr=sb_folded_ptr,
            a_flags_ptr=_arg(a_flags, I32),
            b_flags_ptr=b_flags_ptr,
            angles_ptr=_arg(angles, F32),
            descriptors_ptr=descriptors_ptr,
        )

    _SCRATCH_LOCK = threading.Lock()
    _SCRATCH_CACHE: dict[tuple[int, int], _ScratchBuffers] = {}

    def _get_scratch(
        device_idx: int, stream_id: int, rows: int, device: torch.device
    ) -> _ScratchBuffers:
        # Never cache graph-pool allocations made during CUDA graph capture.
        if torch.cuda.is_current_stream_capturing():
            return _alloc_scratch(rows, device)
        key = (device_idx, stream_id)
        entry = _SCRATCH_CACHE.get(key)
        if entry is not None and entry.max_rows >= rows:
            return entry
        with _SCRATCH_LOCK:
            entry = _SCRATCH_CACHE.get(key)
            if entry is not None and entry.max_rows >= rows:
                return entry
            entry = _alloc_scratch(rows, device, existing=entry)
            _SCRATCH_CACHE[key] = entry
            return entry

    _COMPILE_LOCK = threading.Lock()
    _COMPILED: dict[tuple[int, int], object] = {}

    def _get_compiled(device_idx: int, strip_tail: int, stream):
        key = (device_idx, strip_tail)
        fn = _COMPILED.get(key)
        if fn is not None:
            return fn
        with _COMPILE_LOCK:
            fn = _COMPILED.get(key)
            if fn is None:
                sm_count = torch.cuda.get_device_properties(device_idx).multi_processor_count
                max_clusters = max(1, sm_count // (CLUSTER[0] * CLUSTER[1]))
                dtypes = (
                    FP4,
                    SF,
                    FP4,
                    SF,
                    FP4,
                    SF,
                    FP4,
                    SF,
                    I32,
                    I32,
                    F32,
                    BF16,
                    BF16,
                    F32,
                    F32,
                    F32,
                    BF16,
                    BF16,
                    BF16,
                )
                pointers = tuple(
                    make_ptr(
                        dtype,
                        0,
                        cute.AddressSpace.gmem,
                        assumed_align=(4 if idx == 10 else 32),
                    )
                    for idx, dtype in enumerate(dtypes)
                )
                descriptor_ptr = make_ptr(
                    U8, 0, cute.AddressSpace.gmem, assumed_align=DESCRIPTOR_BYTES
                )
                fn = cute.compile(
                    _launch,
                    I32(1),
                    *pointers,
                    descriptor_ptr,
                    max_clusters,
                    strip_tail,
                    stream,
                )
                _COMPILED[key] = fn
            return fn


# =========================================================================
# 6. Availability, shape checks, opaque custom_op + register_fake
# =========================================================================


def comb_nvfp4_qkv_cutedsl_available(device: torch.device | None = None) -> bool:
    """Return True when SM100/SM103 Blackwell CuTe-DSL fused NVFP4 QKV kernel is usable."""
    if not _IS_SM100_DATACENTER:
        return False
    if device is not None and device.type != "cuda":
        return False
    return True


def comb_nvfp4_qkv_cutedsl_weight_shape_ok(b_shape: tuple[int, ...], b_sf_numel: int) -> bool:
    """Return True when packed qkv_proj weight/scale match the fixed H3 geometry."""
    return tuple(b_shape) == (N_QKV, K_HALF) and int(b_sf_numel) == SF_B_LEN


def comb_nvfp4_qkv_cutedsl_shape_ok(
    a_shape: tuple[int, ...],
    a_sf_numel: int,
    b_shape: tuple[int, ...],
    b_sf_numel: int,
    wq_shape: tuple[int, ...],
    wk_shape: tuple[int, ...],
    cos_shape: tuple[int, ...],
    sin_shape: tuple[int, ...],
) -> bool:
    """Return True when all operand shapes match the compiled SM100 kernel contract."""
    if len(a_shape) != 2 or a_shape[1] != K_HALF:
        return False
    if not comb_nvfp4_qkv_cutedsl_weight_shape_ok(b_shape, b_sf_numel):
        return False
    rows = int(a_shape[0])
    if int(a_sf_numel) != _pad_up(rows, 128) * SF_K:
        return False
    if tuple(wq_shape) != (HEAD_DIM,) or tuple(wk_shape) != (HEAD_DIM,):
        return False
    return tuple(cos_shape) == (rows, ROT) and tuple(sin_shape) == (rows, ROT)


def _ensure_aligned_32(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    if t.data_ptr() % 32 != 0:
        t = t.clone()
    return t


def _ensure_fp32_scalar(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.float32:
        t = t.float()
    if t.ndim != 1 or t.shape[0] != 1 or not t.is_contiguous():
        t = t.reshape(1).contiguous()
    return t


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_comb_nvfp4_qkv_cutedsl",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _comb_nvfp4_qkv_cutedsl_op(
    a_fp4: torch.Tensor,
    a_sf: torch.Tensor,
    b_fp4: torch.Tensor,
    b_sf: torch.Tensor,
    alpha: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque Blackwell SM100 CuTe-DSL custom op for fused NVFP4 QKV + QK-Norm + RoPE."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if not (
        a_fp4.is_cuda
        and a_sf.device == a_fp4.device
        and b_fp4.device == a_fp4.device
        and b_sf.device == a_fp4.device
        and alpha.device == a_fp4.device
        and weight_q.device == a_fp4.device
        and weight_k.device == a_fp4.device
        and cos.device == a_fp4.device
        and sin.device == a_fp4.device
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
    if alpha.numel() != 1:
        raise ValueError(f"Expected 1-element alpha, got alpha.numel()={alpha.numel()}")
    if weight_q.dtype != torch.bfloat16 or weight_k.dtype != torch.bfloat16:
        raise ValueError(
            f"Expected bfloat16 Q/K norm weights, got weight_q={weight_q.dtype}, weight_k={weight_k.dtype}"
        )
    if cos.dtype not in (torch.float32, torch.bfloat16) or sin.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        raise ValueError(f"Expected float32/bfloat16 cos/sin, got cos={cos.dtype}, sin={sin.dtype}")
    if not comb_nvfp4_qkv_cutedsl_shape_ok(
        tuple(a_fp4.shape),
        a_sf.numel(),
        tuple(b_fp4.shape),
        b_sf.numel(),
        tuple(weight_q.shape),
        tuple(weight_k.shape),
        tuple(cos.shape),
        tuple(sin.shape),
    ):
        raise ValueError(
            f"Unsupported shapes for minimax_h3_v2_comb_nvfp4_qkv_cutedsl: "
            f"a_fp4={tuple(a_fp4.shape)}, a_sf={tuple(a_sf.shape)}, "
            f"b_fp4={tuple(b_fp4.shape)}, b_sf={tuple(b_sf.shape)}, "
            f"weight_q={tuple(weight_q.shape)}, weight_k={tuple(weight_k.shape)}, "
            f"cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )

    rows = a_fp4.shape[0]
    q_out = torch.empty((rows, PROJECTION), dtype=torch.bfloat16, device=a_fp4.device)
    k_out = torch.empty((rows, PROJECTION), dtype=torch.bfloat16, device=a_fp4.device)
    v_out = torch.empty((rows, PROJECTION), dtype=torch.bfloat16, device=a_fp4.device)
    if rows == 0:
        return q_out, k_out, v_out

    a_c = _ensure_aligned_32(a_fp4)
    b_c = _ensure_aligned_32(b_fp4)
    a_sf_c = _ensure_aligned_32(a_sf.reshape(-1))
    if a_sf_c.dtype == torch.float8_e4m3fn:
        a_sf_c = a_sf_c.view(torch.uint8)
    b_sf_c = _ensure_aligned_32(b_sf.reshape(-1))
    if b_sf_c.dtype == torch.float8_e4m3fn:
        b_sf_c = b_sf_c.view(torch.uint8)
    alpha_c = _ensure_fp32_scalar(alpha)
    wq_c = _ensure_aligned_32(weight_q)
    wk_c = _ensure_aligned_32(weight_k)
    cos_c = _ensure_aligned_32(cos if cos.dtype == torch.float32 else cos.float())
    sin_c = _ensure_aligned_32(sin if sin.dtype == torch.float32 else sin.float())

    padded_rows = _pad_up(rows, TILE_M)
    strip_tail = (padded_rows // TILE_M) % M_STRIP
    device_idx = a_c.device.index if a_c.device.index is not None else torch.cuda.current_device()

    with torch.cuda.device(a_c.device):
        raw_stream = torch.cuda.current_stream(a_c.device).cuda_stream
        stream = cuda.CUstream(raw_stream)
        scratch = _get_scratch(device_idx, raw_stream, rows, a_c.device)
        fn = _get_compiled(device_idx, strip_tail, stream)
        fn(
            I32(rows),
            _arg(a_c, FP4),
            _arg(a_sf_c, SF),
            _arg(b_c, FP4),
            _arg(b_sf_c, SF),
            scratch.a_folded_ptr,
            scratch.sa_folded_ptr,
            scratch.b_folded_ptr,
            scratch.sb_folded_ptr,
            scratch.a_flags_ptr,
            scratch.b_flags_ptr,
            _arg(alpha_c, F32, 4),
            _arg(wq_c, BF16),
            _arg(wk_c, BF16),
            _arg(cos_c, F32),
            _arg(sin_c, F32),
            scratch.angles_ptr,
            _arg(q_out, BF16),
            _arg(k_out, BF16),
            _arg(v_out, BF16),
            scratch.descriptors_ptr,
            stream,
        )
    return q_out, k_out, v_out


@_comb_nvfp4_qkv_cutedsl_op.register_fake
def _(
    a_fp4: torch.Tensor,
    a_sf: torch.Tensor,
    b_fp4: torch.Tensor,
    b_sf: torch.Tensor,
    alpha: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del a_sf, b_fp4, b_sf, alpha, weight_q, weight_k, cos, sin
    rows = a_fp4.shape[0]
    return (
        a_fp4.new_empty((rows, PROJECTION), dtype=torch.bfloat16),
        a_fp4.new_empty((rows, PROJECTION), dtype=torch.bfloat16),
        a_fp4.new_empty((rows, PROJECTION), dtype=torch.bfloat16),
    )


def nvfp4_qkv_qk_norm_rope_cutedsl(
    a_fp4: torch.Tensor,
    a_sf: torch.Tensor,
    b_fp4: torch.Tensor,
    b_sf: torch.Tensor,
    alpha: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blackwell SM100 CuTe-DSL fused NVFP4 QKV GEMM + live-PTX QK-RMSNorm + partial RoPE."""
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (a_fp4, b_fp4, alpha, weight_q, weight_k, cos, sin)
    ):
        raise ValueError("MiniMax-H3 CuTe-DSL NVFP4 QKV+QK-Norm+RoPE does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_comb_nvfp4_qkv_cutedsl(
        a_fp4, a_sf, b_fp4, b_sf, alpha, weight_q, weight_k, cos, sin
    )
