# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The polled top-k reduce of the SM107 generation-phase NVFP4 combine wire (``fc2_wire_nvfp4``): E2M1 pairs (zero
sent as -0, so every byte marks arrival) and BF16 group amaxes per 128-value segment, decoded as code * amax / 6."""

from typing import ClassVar, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, dsl_user_op

from ..quant_def import CombineFormat
from .constants import Nvfp4E2M1RcpLimit
from .ptx_helpers import nanosleep
from .topk_reduce import ld_relaxed_sys_v2_b64

# Wire geometry per 128-hidden segment (in its 256-byte bf16 slot).
NVFP4_WIRE_SEGMENT_HIDDEN = 128
NVFP4_WIRE_CODE_BYTES = 64


@dsl_user_op
def cvt_e2m1_word_to_f32x8_bf16x2(word: Int32, *, loc=None, ip=None):
    """Decode 8 packed E2M1 nibbles via native ``cvt.rn.bf16x2.e2m1x2`` + bit-shift widen to 8 exact FP32s."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [Int32(word).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b8  b0, b1, b2, b3;\n"
        "  .reg .b32 p0, p1, p2, p3, f0, f1, f2, f3, f4, f5, f6, f7;\n"
        "  mov.b32 {b0, b1, b2, b3}, $8;\n"
        "  cvt.rn.bf16x2.e2m1x2 p0, b0;\n"
        "  cvt.rn.bf16x2.e2m1x2 p1, b1;\n"
        "  cvt.rn.bf16x2.e2m1x2 p2, b2;\n"
        "  cvt.rn.bf16x2.e2m1x2 p3, b3;\n"
        "  shl.b32 f0, p0, 16;  and.b32 f1, p0, 0xFFFF0000;\n"
        "  shl.b32 f2, p1, 16;  and.b32 f3, p1, 0xFFFF0000;\n"
        "  shl.b32 f4, p2, 16;  and.b32 f5, p2, 0xFFFF0000;\n"
        "  shl.b32 f6, p3, 16;  and.b32 f7, p3, 0xFFFF0000;\n"
        "  mov.b32 $0, f0; mov.b32 $1, f1;\n"
        "  mov.b32 $2, f2; mov.b32 $3, f3;\n"
        "  mov.b32 $4, f4; mov.b32 $5, f5;\n"
        "  mov.b32 $6, f6; mov.b32 $7, f7;\n"
        "}",
        "=f,=f,=f,=f,=f,=f,=f,=f,r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i])) for i in range(8))


@dsl_user_op
def unpack_bf16x2_to_f32x2(word: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int32(word).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 f0, f1;\n"
        "  shl.b32 f0, $2, 16;\n"
        "  and.b32 f1, $2, 0xFFFF0000;\n"
        "  mov.b32 $0, f0;\n"
        "  mov.b32 $1, f1;\n"
        "}",
        "=f,=f,r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Float32(llvm.extractvalue(T.f32(), res, [0])), Float32(
        llvm.extractvalue(T.f32(), res, [1])
    )


@dsl_user_op
def pack_f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def stg_na_v8_b32(
    address: Int64,
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    w4: Int32,
    w5: Int32,
    w6: Int32,
    w7: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip)]
        + [Int32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3, w4, w5, w6, w7)],
        "st.global.L1::no_allocate.v8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "l,r,r,r,r,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _ld_relaxed_sys_b32(address):
    """One strong 4-byte load; never hoisted out of a polling loop."""
    res = llvm.inline_asm(
        T.i32(),
        [address.ir_value()],
        "ld.relaxed.sys.global.b32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )
    return Int32(res)


@cute.jit
def _st_zero_na_v2_b64(address):
    llvm.inline_asm(
        None,
        [address.ir_value()],
        "{\n  .reg .b64 z;\n  mov.b64 z, 0;\n  st.global.L1::no_allocate.v2.b64 [$0], {z, z};\n}",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )


@cute.jit
def _st_zero_na_b32(address):
    llvm.inline_asm(
        None,
        [address.ir_value()],
        "{\n  .reg .b32 z;\n  mov.b32 z, 0;\n  st.global.L1::no_allocate.b32 [$0], z;\n}",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )


@cute.jit
def _zero_byte_mask(word):
    """Nonzero exactly when one of the eight bytes of an Int64 is zero."""
    return (word - Int64(0x0101010101010101)) & (word ^ Int64(-1)) & Int64(-0x7F7F7F7F7F7F7F80)


@cute.jit
def _zero_half_mask_b32(word):
    """Nonzero exactly when one of the two 16-bit halves of an Int32 is zero."""
    return (word - Int32(0x00010001)) & (word ^ Int32(-1)) & Int32(-0x7FFF8000)


class TopkReduceNvfp4Wire:
    """Decode a token's top-k FP4 returns in slot order and write one BF16 output row (``num_experts``: the
    kernel's slot count, the bound of the routed slot ids)."""

    _threads: ClassVar[int] = 128
    hidden_per_thread: ClassVar[int] = 32

    def __init__(self, hidden: int, num_topk: int, *, num_experts: int) -> None:
        self.hidden = int(hidden)
        self.num_topk = int(num_topk)
        self.num_experts = int(num_experts)
        self.combine_format = CombineFormat.parse("16e2m1xbf16")
        self.ll_encoded = True
        self.early_clear = False  # as on TopkReduce; this reduce has no early-clear form
        if (
            self.hidden % NVFP4_WIRE_SEGMENT_HIDDEN
            or not 1 <= self.num_topk <= 31
            or self.num_experts <= 0
        ):
            raise ValueError(
                "The NVFP4 wire reduce needs whole 128-hidden segments and 1..31 top-k slots."
            )
        self.hidden_tiles = self.hidden // self.hidden_per_thread
        self.require_predicate = self.hidden_tiles % self._threads != 0

    @cute.jit
    def __call__(
        self,
        combine_quant: cute.Tensor,
        combine_sf: Optional[cute.Tensor],
        reduced_output: cute.Tensor,
        topk_score: Optional[cute.Tensor],
        stream: cuda.CUstream,
        topk_indices: Optional[cute.Tensor] = None,
        shared_term: Optional[cute.Tensor] = None,
        shared_live_word: Optional[Int64] = None,
        shared_rows: Optional[Int32] = None,
    ):
        if cutlass.const_expr(
            topk_indices is None
            or topk_score is not None
            or combine_sf is not None
            or shared_term is not None
        ):
            raise ValueError(
                "The NVFP4 wire reduce needs top-k weights at FC1 and a separate shared expert."
            )
        combine_quant = cute.make_tensor(
            combine_quant.iterator,
            cute.make_layout(
                (combine_quant.shape[0], self.num_topk, self.hidden), stride=combine_quant.stride
            ),
        )
        reduced_output = cute.make_tensor(
            reduced_output.iterator,
            cute.make_layout((reduced_output.shape[0], self.hidden), stride=reduced_output.stride),
        )
        total_workers = reduced_output.shape[0] * self.hidden_tiles
        grid = [(total_workers + self._threads - 1) // self._threads, 1, 1]
        self._reduce_nvfp4_wire(combine_quant, reduced_output, topk_indices).launch(
            grid=grid, block=[self._threads, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def _reduce_nvfp4_wire(
        self, combine_output: cute.Tensor, reduced_output: cute.Tensor, topk_indices: cute.Tensor
    ):
        """Poll, decode, reduce and zero one 32-value quarter of a segment per worker, without ``griddepcontrol.wait``
        (a cell is final once nonzero); all loads issue before any test and only stale cells reload."""
        threads = self._threads
        hidden_tiles = self.hidden_tiles
        num_topk: cutlass.Constexpr[int] = self.num_topk

        worker_idx = cute.arch.block_idx()[0] * Int32(threads) + cute.arch.thread_idx()[0]
        token_idx = worker_idx // hidden_tiles
        chunk_idx = worker_idx % hidden_tiles
        segment_idx = chunk_idx // Int32(4)
        quarter_idx = chunk_idx % Int32(4)

        if (not self.require_predicate) or token_idx < reduced_output.shape[0]:
            # Byte offsets of this worker's code cell and scale word in a slot's row.
            row_base = cute.make_rmem_tensor((num_topk,), Int64)
            code_offset = Int64(segment_idx) * Int64(2 * NVFP4_WIRE_SEGMENT_HIDDEN) + Int64(
                quarter_idx
            ) * Int64(16)
            scale_offset = (
                Int64(segment_idx) * Int64(2 * NVFP4_WIRE_SEGMENT_HIDDEN)
                + Int64(NVFP4_WIRE_CODE_BYTES)
                + Int64(quarter_idx) * Int64(4)
            )
            for k in cutlass.range_constexpr(num_topk):
                row_base[k] = combine_output[token_idx, Int32(k), None].iterator.toint()

            codes = cute.make_rmem_tensor((num_topk * 2,), Int64)
            scales = cute.make_rmem_tensor((num_topk,), Int32)
            for k in cutlass.range_constexpr(num_topk):
                low, high = ld_relaxed_sys_v2_b64(row_base[k] + code_offset)
                codes[2 * k] = low
                codes[2 * k + 1] = high
                scales[k] = _ld_relaxed_sys_b32(row_base[k] + scale_offset)

            # Bit k set: slot k routes to a real expert (no producer writes the cells of dropped routes).
            if cutlass.const_expr(hidden_tiles % 32 == 0):
                lane_idx = cute.arch.lane_idx()
                lane_valid = cutlass.Boolean(False)
                if lane_idx < Int32(num_topk):
                    index = topk_indices[token_idx, lane_idx]
                    if cutlass.const_expr(topk_indices.element_type is cutlass.Int32):
                        lane_valid = cutlass.Uint32(index) < cutlass.Uint32(self.num_experts)
                    else:
                        lane_valid = cutlass.Uint64(index) < cutlass.Uint64(self.num_experts)
                valid_slots = Int32(cute.arch.vote_ballot_sync(lane_valid))
            else:
                valid_slots = Int32(0)
                for k in cutlass.range_constexpr(num_topk):
                    index = topk_indices[token_idx, Int32(k)]
                    if cutlass.const_expr(topk_indices.element_type is cutlass.Int32):
                        slot_valid = cutlass.Uint32(index) < cutlass.Uint32(self.num_experts)
                    else:
                        slot_valid = cutlass.Uint64(index) < cutlass.Uint64(self.num_experts)
                    if slot_valid:
                        valid_slots = valid_slots | Int32(1 << k)
            # A dropped slot decodes as -0 codes with a zero scale and is never waited for.
            for k in cutlass.range_constexpr(num_topk):
                if (valid_slots >> Int32(k)) & Int32(1) == Int32(0):
                    codes[2 * k] = Int64(-0x7777777777777778)  # 0x8888888888888888
                    codes[2 * k + 1] = Int64(-0x7777777777777778)
                    scales[k] = Int32(-0x7FFF8000)  # 0x80008000
            stale = Int64(0)
            for k in cutlass.range_constexpr(num_topk):
                stale = (
                    stale
                    | _zero_byte_mask(codes[2 * k])
                    | _zero_byte_mask(codes[2 * k + 1])
                    | Int64(_zero_half_mask_b32(scales[k]))
                )
            while stale != Int64(0):
                nanosleep(128)
                for k in cutlass.range_constexpr(num_topk):
                    if (
                        _zero_byte_mask(codes[2 * k])
                        | _zero_byte_mask(codes[2 * k + 1])
                        | Int64(_zero_half_mask_b32(scales[k]))
                    ) != Int64(0):
                        low, high = ld_relaxed_sys_v2_b64(row_base[k] + code_offset)
                        codes[2 * k] = low
                        codes[2 * k + 1] = high
                        scales[k] = _ld_relaxed_sys_b32(row_base[k] + scale_offset)
                stale = Int64(0)
                for k in cutlass.range_constexpr(num_topk):
                    stale = (
                        stale
                        | _zero_byte_mask(codes[2 * k])
                        | _zero_byte_mask(codes[2 * k + 1])
                        | Int64(_zero_half_mask_b32(scales[k]))
                    )

            acc = cute.make_rmem_tensor((self.hidden_per_thread,), Float32)
            rcp_limit = Float32(Nvfp4E2M1RcpLimit)
            dst_address = reduced_output[token_idx, None].iterator.toint() + Int64(
                chunk_idx
            ) * Int64(self.hidden_per_thread * 2)
            code_words = cute.recast_tensor(codes, Int32)
            for k in cutlass.range_constexpr(num_topk):
                masked = scales[k] & Int32(0x7FFF7FFF)
                s0, s1 = unpack_bf16x2_to_f32x2(masked)
                s0, s1 = cute.arch.mul_packed_f32x2((s0, s1), (rcp_limit, rcp_limit))
                if (valid_slots >> Int32(k)) & Int32(1) == Int32(0):
                    s0 = Float32(0.0)
                    s1 = Float32(0.0)
                for half in cutlass.range_constexpr(2):
                    sc = s0 if cutlass.const_expr(half == 0) else s1
                    for wi in cutlass.range_constexpr(2):
                        v = cvt_e2m1_word_to_f32x8_bf16x2(code_words[k * 4 + half * 2 + wi])
                        bi: cutlass.Constexpr[int] = half * 16 + wi * 8
                        for j in cutlass.range_constexpr(0, 8, 2):
                            d0, d1 = cute.arch.mul_packed_f32x2((v[j], v[j + 1]), (sc, sc))
                            if cutlass.const_expr(k != 0):
                                acc[bi + j], acc[bi + j + 1] = cute.arch.add_packed_f32x2(
                                    (acc[bi + j], acc[bi + j + 1]), (d0, d1)
                                )
                            else:
                                acc[bi + j], acc[bi + j + 1] = cute.arch.add_packed_f32x2(
                                    (d0, d1), (Float32(0.0), Float32(0.0))
                                )

            out_words = cute.make_rmem_tensor((self.hidden_per_thread // 2,), Int32)
            for p in cutlass.range_constexpr(self.hidden_per_thread // 2):
                out_words[p] = pack_f32x2_to_bf16x2(acc[2 * p], acc[2 * p + 1])

            for sb in cutlass.range_constexpr(2):
                bi: cutlass.Constexpr[int] = sb * 8
                stg_na_v8_b32(
                    dst_address + Int64(sb * 32),
                    out_words[bi],
                    out_words[bi + 1],
                    out_words[bi + 2],
                    out_words[bi + 3],
                    out_words[bi + 4],
                    out_words[bi + 5],
                    out_words[bi + 6],
                    out_words[bi + 7],
                )
            cute.arch.griddepcontrol_launch_dependents()

            for k in cutlass.range_constexpr(num_topk):
                if (valid_slots >> Int32(k)) & Int32(1) != Int32(0):
                    _st_zero_na_v2_b64(row_base[k] + code_offset)
                    _st_zero_na_b32(row_base[k] + scale_offset)


TopkReduceNvfp4Wire._reduce_nvfp4_wire.set_name_prefix(
    TopkReduceNvfp4Wire.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
