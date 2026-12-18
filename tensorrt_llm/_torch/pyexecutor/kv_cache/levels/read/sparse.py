# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-level sparse MLA read path (DSA / DeepSeek-V4) over native level 0 and encoded level 1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import NO_PAGE, CacheLevelsReader
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import (
    DSV4_RECORD_BYTES,
    DSV4_RECORDS,
    DSV4_ROW_DIM,
    DSV4_SCALE_OFFSET,
    FP8ROPE,
    INDEXER_ROLE,
    NOPE_DIM,
    RECORD_RESIDUAL_DIM,
    RECORD_ROPE_OFFSET,
    RECORD_SCALE_OFFSET,
    ROPE_DIM,
    RecordFormat,
    _e2m1_table,
    decode_dsv4_records,
)
from tensorrt_llm._utils import get_sm_version, prefer_pinned

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.metadata import (
        DeepseekV4TrtllmAttentionMetadata,
    )
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

_GATHER_MIN_COOP_PAIRS = 8192
_GATHER_WARPS_PER_BLOCK = 8
_GATHER_BLOCKS_PER_SM = 8
_GATHER_COOP_TILE_PAIRS = 8
_FMHA_SELECTION_PAD_ROWS = 4
_FALLBACK_CHUNK_ROWS = 8192
_SOURCE_NONE = 0
_SOURCE_LEVEL0 = 1
_SOURCE_LEVEL1 = 2

_cutlass: Any = None
_cute: Any = None
_cute_dsl_available: Optional[bool] = None
_sparse_gather_kernel_cls: Optional[type] = None
_sparse_gather_kernel_cache: dict[tuple[str, bool, int, int], Callable[..., None]] = {}

# SM100 PTX: decode 16 packed E2M1 nibbles (two uint32 words) + one E4M3 block scale into 16 E4M3 bytes.
_DEQUANTIZE_E2M1X16_TO_FP8_PTX = (
    "{\n"
    "  .reg .b8  b0, b1, b2, b3, b4, b5, b6, b7;\n"
    "  .reg .b16 sc16, r0, r1, r2, r3, r4, r5, r6, r7;\n"
    "  .reg .b32 scdup, sc2, h0, h1, h2, h3, h4, h5, h6, h7;\n"
    "  shl.b32 scdup, $6, 8; or.b32 scdup, scdup, $6; cvt.u16.u32 sc16, scdup;\n"
    "  cvt.rn.f16x2.e4m3x2 sc2, sc16;\n"
    "  mov.b32 {b0, b1, b2, b3}, $4; mov.b32 {b4, b5, b6, b7}, $5;\n"
    + "".join(
        f"  cvt.rn.f16x2.e2m1x2 h{i}, b{i}; mul.rn.f16x2 h{i}, h{i}, sc2;"
        f" cvt.rn.satfinite.e4m3x2.f16x2 r{i}, h{i};\n"
        for i in range(8)
    )
    + "".join(f"  mov.b32 ${i}, {{r{2 * i}, r{2 * i + 1}}};\n" for i in range(4))
    + "}"
)


def _load_sparse_gather_kernel_class() -> Optional[type]:
    """Lazily define the Blackwell persistent two-level sparse KV gather kernel (CuTe DSL)."""
    global _cutlass, _cute, _cute_dsl_available, _sparse_gather_kernel_cls
    if _cute_dsl_available is False:
        return None
    if _sparse_gather_kernel_cls is not None:
        return _sparse_gather_kernel_cls
    try:
        import cutlass  # pyrefly: ignore[missing-import]
        import cutlass.cute as cute  # pyrefly: ignore[missing-import]
        from cutlass._mlir.dialects import llvm  # pyrefly: ignore[missing-import]
        from cutlass.cutlass_dsl import T, dsl_user_op  # pyrefly: ignore[missing-import]
    except Exception:
        _cute_dsl_available = False
        return None

    _cutlass, _cute = cutlass, cute
    asm_dialect = llvm.AsmDialect.AD_ATT
    Int32, Int64, Uint32 = cutlass.Int32, cutlass.Int64, cutlass.Uint32

    def inline_ptx(
        result_type, operands, ptx_body, constraints, has_side_effects=True, loc=None, ip=None
    ):
        return llvm.inline_asm(
            result_type,
            [op.ir_value(loc=loc, ip=ip) for op in operands],
            ptx_body,
            constraints,
            has_side_effects=has_side_effects,
            is_align_stack=False,
            asm_dialect=asm_dialect,
            loc=loc,
            ip=ip,
        )

    def unpack_uint32_tuple(struct_val, count, loc, ip):
        return tuple(
            Uint32(llvm.extractvalue(T.i32(), struct_val, [i], loc=loc, ip=ip))
            for i in range(count)
        )

    @dsl_user_op
    def load_global_int32(addr, *, loc=None, ip=None):
        return Int32(
            inline_ptx(T.i32(), [Int64(addr)], "ld.global.nc.s32 $0, [$1];", "=r,l", False, loc, ip)
        )

    @dsl_user_op
    def load_global_uint8(addr, *, loc=None, ip=None):
        ptx = "{ .reg .u16 t; ld.global.nc.u8 t, [$1]; cvt.u32.u16 $0, t; }"
        return Uint32(inline_ptx(T.i32(), [Int64(addr)], ptx, "=r,l", False, loc, ip))

    @dsl_user_op
    def load_global_uint32x2(addr, *, loc=None, ip=None):
        struct_val = inline_ptx(
            llvm.StructType.get_literal([T.i32()] * 2),
            [Int64(addr)],
            "ld.global.nc.v2.u32 {$0, $1}, [$2];",
            "=r,=r,l",
            False,
            loc,
            ip,
        )
        return unpack_uint32_tuple(struct_val, 2, loc, ip)

    @dsl_user_op
    def load_global_uint32x4(addr, *, loc=None, ip=None):
        struct_val = inline_ptx(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr)],
            "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            False,
            loc,
            ip,
        )
        return unpack_uint32_tuple(struct_val, 4, loc, ip)

    @dsl_user_op
    def store_global_uint32x4(addr, word0, word1, word2, word3, *, loc=None, ip=None):
        inline_ptx(
            None,
            [Int64(addr), Uint32(word0), Uint32(word1), Uint32(word2), Uint32(word3)],
            "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            True,
            loc,
            ip,
        )

    @dsl_user_op
    def store_global_int32(addr, value, *, loc=None, ip=None):
        inline_ptx(
            None, [Int64(addr), Int32(value)], "st.global.s32 [$0], $1;", "l,r", True, loc, ip
        )

    @dsl_user_op
    def dequantize_16_e2m1_to_fp8(packed_lo, packed_hi, scale_u32, *, loc=None, ip=None):
        struct_val = inline_ptx(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Uint32(packed_lo), Uint32(packed_hi), Uint32(scale_u32)],
            _DEQUANTIZE_E2M1X16_TO_FP8_PTX,
            "=r,=r,=r,=r,r,r,r",
            False,
            loc,
            ip,
        )
        return unpack_uint32_tuple(struct_val, 4, loc, ip)

    class TwoLevelSparseGatherKernel:
        """Persistent warp-per-row gather: copies level-0 FP8 rows or decodes level-1 NVFP4 records into scratch."""

        def __init__(
            self,
            has_level1: bool,
            rope_dim: int,
            record_bytes: int,
            rope_offset: int,
            scale_offset: int,
            swizzled_scales: bool,
            tile_pairs: int,
            num_sms: int,
        ):
            self.has_level1 = has_level1
            self.rope_dim = rope_dim
            self.row_dim = NOPE_DIM + rope_dim
            self.record_bytes = record_bytes
            self.rope_offset = rope_offset
            self.scale_offset = scale_offset
            self.swizzled_scales = swizzled_scales
            self.tile_pairs = tile_pairs
            self.warps_per_block = _GATHER_WARPS_PER_BLOCK
            self.blocks_per_sm = _GATHER_BLOCKS_PER_SM
            self.threads_per_block = self.warps_per_block * 32
            self.max_grid_blocks = num_sms * self.blocks_per_sm

        @cute.jit
        def __call__(
            self,
            requests: _cute.Tensor,
            topk_indices: _cute.Tensor,
            level0_table: _cute.Tensor,
            level1_table: _cute.Tensor,
            level0_pool: _cute.Tensor,
            level1_pool: _cute.Tensor,
            scratch: _cute.Tensor,
            compact_indices: _cute.Tensor,
            index_row_stride: _cutlass.Int64,
            index_col_stride: _cutlass.Int64,
            level0_table_row_stride: _cutlass.Int64,
            level0_table_col_stride: _cutlass.Int64,
            level0_table_cols: _cutlass.Int32,
            level0_page_row_stride: _cutlass.Int64,
            level0_layer_row_offset: _cutlass.Int64,
            level0_pool_rows: _cutlass.Int64,
            level1_table_row_stride: _cutlass.Int64,
            level1_table_col_stride: _cutlass.Int64,
            level1_table_cols: _cutlass.Int32,
            level1_page_row_stride: _cutlass.Int64,
            level1_layer_row_offset: _cutlass.Int64,
            level1_pool_rows: _cutlass.Int64,
            compact_row_stride: _cutlass.Int64,
            compact_col_offset: _cutlass.Int32,
            num_pairs: _cutlass.Int32,
            topk_width: _cutlass.Int32,
            rows_per_block: _cutlass.Int32,
            stream,
        ):
            work_tiles = (num_pairs + Int32(self.tile_pairs - 1)) // Int32(self.tile_pairs)
            grid_blocks = (work_tiles + Int32(self.warps_per_block - 1)) // Int32(
                self.warps_per_block
            )
            if grid_blocks > Int32(self.max_grid_blocks):
                grid_blocks = Int32(self.max_grid_blocks)
            if grid_blocks < Int32(1):
                grid_blocks = Int32(1)
            self.kernel(
                requests,
                topk_indices,
                level0_table,
                level1_table,
                level0_pool,
                level1_pool,
                scratch,
                compact_indices,
                index_row_stride,
                index_col_stride,
                level0_table_row_stride,
                level0_table_col_stride,
                level0_table_cols,
                level0_page_row_stride,
                level0_layer_row_offset,
                level0_pool_rows,
                level1_table_row_stride,
                level1_table_col_stride,
                level1_table_cols,
                level1_page_row_stride,
                level1_layer_row_offset,
                level1_pool_rows,
                compact_row_stride,
                compact_col_offset,
                num_pairs,
                topk_width,
                rows_per_block,
            ).launch(
                grid=(grid_blocks, 1, 1),
                block=(self.threads_per_block, 1, 1),
                min_blocks_per_mp=self.blocks_per_sm,
                stream=stream,
            )

        @cute.jit
        def _resolve_pair_source(
            self,
            pair_idx,
            requests_addr,
            indices_addr,
            level0_table_addr,
            level1_table_addr,
            compact_addr,
            index_row_stride,
            index_col_stride,
            level0_table_rows,
            level0_table_row_stride,
            level0_table_col_stride,
            level0_table_cols,
            level0_page_row_stride,
            level0_layer_row_offset,
            level0_pool_rows,
            level1_table_rows,
            level1_table_row_stride,
            level1_table_col_stride,
            level1_table_cols,
            level1_page_row_stride,
            level1_layer_row_offset,
            level1_pool_rows,
            compact_row_stride,
            compact_col_offset,
            topk_width,
            rows_per_block,
        ):
            """Map one (query_row, topk_col) pair to (source_level, row_low32, row_high32) and store compact index."""
            query_row = pair_idx // topk_width
            col = pair_idx - query_row * topk_width
            out_compact_addr = compact_addr + (
                Int64(query_row) * compact_row_stride + Int64(compact_col_offset + col)
            ) * Int64(4)
            token_pos = load_global_int32(
                indices_addr
                + (Int64(query_row) * index_row_stride + Int64(col) * index_col_stride) * Int64(4)
            )
            req_idx = load_global_int32(requests_addr + Int64(query_row) * Int64(4))
            source_level, global_row, compact_value = Int32(_SOURCE_NONE), Int64(0), Int32(-1)
            if (token_pos >= Int32(0)) & (req_idx >= Int32(0)):
                block_idx = token_pos // rows_per_block
                block_offset = token_pos - block_idx * rows_per_block
                slot0 = (
                    load_global_int32(
                        level0_table_addr
                        + (
                            Int64(req_idx) * level0_table_row_stride
                            + Int64(block_idx) * level0_table_col_stride
                        )
                        * Int64(4)
                    )
                    if (req_idx < level0_table_rows) & (block_idx < level0_table_cols)
                    else Int32(-1)
                )
                slot1 = Int32(-1)
                if cutlass.const_expr(self.has_level1):
                    if (req_idx < level1_table_rows) & (block_idx < level1_table_cols):
                        slot1 = load_global_int32(
                            level1_table_addr
                            + (
                                Int64(req_idx) * level1_table_row_stride
                                + Int64(block_idx) * level1_table_col_stride
                            )
                            * Int64(4)
                        )
                if slot0 >= Int32(0):
                    row0 = (
                        Int64(slot0) * level0_page_row_stride
                        + level0_layer_row_offset
                        + Int64(block_offset)
                    )
                    if row0 < level0_pool_rows:
                        source_level, global_row, compact_value = (
                            Int32(_SOURCE_LEVEL0),
                            row0,
                            pair_idx,
                        )
                elif cutlass.const_expr(self.has_level1):
                    if slot1 >= Int32(0):
                        row1 = (
                            Int64(slot1) * level1_page_row_stride
                            + level1_layer_row_offset
                            + Int64(block_offset)
                        )
                        if row1 < level1_pool_rows:
                            source_level, global_row, compact_value = (
                                Int32(_SOURCE_LEVEL1),
                                row1,
                                pair_idx,
                            )
            store_global_int32(out_compact_addr, compact_value)
            return source_level, Int32(global_row), Int32(global_row >> Int64(32))

        @cute.jit
        def _copy_or_dequantize_row(
            self,
            from_encoded_level: bool,
            pool_addr,
            scratch_addr,
            source_row_idx,
            pair_idx,
            lane_id,
            lane_byte_offset_8,
            lane_byte_offset_16,
            scale_byte_offset,
        ):
            dst_row_addr = scratch_addr + Int64(pair_idx) * Int64(self.row_dim)
            packed_lo = packed_hi = scale_byte = Uint32(0)
            out0 = out1 = out2 = out3 = Uint32(0)
            if cutlass.const_expr(from_encoded_level):
                src_row_addr = pool_addr + source_row_idx * Int64(self.record_bytes)
                packed_lo, packed_hi = load_global_uint32x2(src_row_addr + lane_byte_offset_8)
                scale_byte = load_global_uint8(src_row_addr + scale_byte_offset)
                rope_src_addr = src_row_addr + Int64(self.rope_offset) + lane_byte_offset_16
            else:
                src_row_addr = pool_addr + source_row_idx * Int64(self.row_dim)
                out0, out1, out2, out3 = load_global_uint32x4(src_row_addr + lane_byte_offset_16)
                rope_src_addr = src_row_addr + Int64(NOPE_DIM) + lane_byte_offset_16
            rope0 = rope1 = rope2 = rope3 = Uint32(0)
            if cutlass.const_expr(self.rope_dim > 0):
                if lane_id < Int32(self.rope_dim // 16):
                    rope0, rope1, rope2, rope3 = load_global_uint32x4(rope_src_addr)
            if cutlass.const_expr(from_encoded_level):
                out0, out1, out2, out3 = dequantize_16_e2m1_to_fp8(packed_lo, packed_hi, scale_byte)
            store_global_uint32x4(dst_row_addr + lane_byte_offset_16, out0, out1, out2, out3)
            if cutlass.const_expr(self.rope_dim > 0):
                if lane_id < Int32(self.rope_dim // 16):
                    store_global_uint32x4(
                        dst_row_addr + Int64(NOPE_DIM) + lane_byte_offset_16,
                        rope0,
                        rope1,
                        rope2,
                        rope3,
                    )

        @cute.kernel
        def kernel(
            self,
            requests: _cute.Tensor,
            topk_indices: _cute.Tensor,
            level0_table: _cute.Tensor,
            level1_table: _cute.Tensor,
            level0_pool: _cute.Tensor,
            level1_pool: _cute.Tensor,
            scratch: _cute.Tensor,
            compact_indices: _cute.Tensor,
            index_row_stride: _cutlass.Int64,
            index_col_stride: _cutlass.Int64,
            level0_table_row_stride: _cutlass.Int64,
            level0_table_col_stride: _cutlass.Int64,
            level0_table_cols: _cutlass.Int32,
            level0_page_row_stride: _cutlass.Int64,
            level0_layer_row_offset: _cutlass.Int64,
            level0_pool_rows: _cutlass.Int64,
            level1_table_row_stride: _cutlass.Int64,
            level1_table_col_stride: _cutlass.Int64,
            level1_table_cols: _cutlass.Int32,
            level1_page_row_stride: _cutlass.Int64,
            level1_layer_row_offset: _cutlass.Int64,
            level1_pool_rows: _cutlass.Int64,
            compact_row_stride: _cutlass.Int64,
            compact_col_offset: _cutlass.Int32,
            num_pairs: _cutlass.Int32,
            topk_width: _cutlass.Int32,
            rows_per_block: _cutlass.Int32,
        ):
            thread_idx, _, _ = cute.arch.thread_idx()
            block_idx, _, _ = cute.arch.block_idx()
            grid_dim, _, _ = cute.arch.grid_dim()
            lane_id = thread_idx & Int32(31)
            warp_id = thread_idx >> Int32(5)

            requests_addr = requests.iterator.toint()
            indices_addr = topk_indices.iterator.toint()
            level0_table_addr = level0_table.iterator.toint()
            level1_table_addr = level1_table.iterator.toint()
            level0_pool_addr = level0_pool.iterator.toint()
            level1_pool_addr = level1_pool.iterator.toint()
            scratch_addr = scratch.iterator.toint()
            compact_addr = compact_indices.iterator.toint()

            lane_byte_offset_8 = Int64(lane_id) * Int64(8)
            lane_byte_offset_16 = Int64(lane_id) * Int64(16)
            scale_byte_offset = (
                Int64(self.scale_offset + Int32(8) * (lane_id & Int32(3)) + (lane_id >> Int32(2)))
                if cutlass.const_expr(self.swizzled_scales)
                else Int64(self.scale_offset + lane_id)
            )

            tile_start = (block_idx * Int32(self.warps_per_block) + warp_id) * Int32(
                self.tile_pairs
            )
            tile_stride = grid_dim * Int32(self.warps_per_block) * Int32(self.tile_pairs)
            while tile_start < num_pairs:
                lane_source_level, lane_row_low, lane_row_high = Int32(0), Int32(0), Int32(0)
                if lane_id < Int32(self.tile_pairs):
                    lane_pair_idx = tile_start + lane_id
                    if lane_pair_idx < num_pairs:
                        lane_source_level, lane_row_low, lane_row_high = self._resolve_pair_source(
                            lane_pair_idx,
                            requests_addr,
                            indices_addr,
                            level0_table_addr,
                            level1_table_addr,
                            compact_addr,
                            index_row_stride,
                            index_col_stride,
                            Int32(level0_table.shape[0]),
                            level0_table_row_stride,
                            level0_table_col_stride,
                            level0_table_cols,
                            level0_page_row_stride,
                            level0_layer_row_offset,
                            level0_pool_rows,
                            Int32(level1_table.shape[0]),
                            level1_table_row_stride,
                            level1_table_col_stride,
                            level1_table_cols,
                            level1_page_row_stride,
                            level1_layer_row_offset,
                            level1_pool_rows,
                            compact_row_stride,
                            compact_col_offset,
                            topk_width,
                            rows_per_block,
                        )
                for offset_in_tile in cutlass.range_constexpr(self.tile_pairs):
                    source_level = cute.arch.shuffle_sync(lane_source_level, offset_in_tile)
                    row_low = cute.arch.shuffle_sync(lane_row_low, offset_in_tile)
                    row_high = cute.arch.shuffle_sync(lane_row_high, offset_in_tile)
                    source_row_idx = (Int64(row_high) << Int64(32)) | (
                        Int64(row_low) & Int64(0xFFFFFFFF)
                    )
                    pair_idx = tile_start + Int32(offset_in_tile)
                    if source_level == Int32(_SOURCE_LEVEL0):
                        self._copy_or_dequantize_row(
                            False,
                            level0_pool_addr,
                            scratch_addr,
                            source_row_idx,
                            pair_idx,
                            lane_id,
                            lane_byte_offset_8,
                            lane_byte_offset_16,
                            scale_byte_offset,
                        )
                    elif source_level == Int32(_SOURCE_LEVEL1):
                        if cutlass.const_expr(self.has_level1):
                            self._copy_or_dequantize_row(
                                True,
                                level1_pool_addr,
                                scratch_addr,
                                source_row_idx,
                                pair_idx,
                                lane_id,
                                lane_byte_offset_8,
                                lane_byte_offset_16,
                                scale_byte_offset,
                            )
                tile_start += tile_stride

    _sparse_gather_kernel_cls = TwoLevelSparseGatherKernel
    _cute_dsl_available = True
    return _sparse_gather_kernel_cls


def _compile_sparse_gather_kernel(
    record_format: RecordFormat, has_level1: bool, tile_pairs: int, num_sms: int
) -> Optional[Callable[..., None]]:
    if _cute_dsl_available is False:
        return None
    cache_key = (record_format.name, has_level1, tile_pairs, num_sms)
    compiled = _sparse_gather_kernel_cache.get(cache_key)
    if compiled is not None:
        return compiled
    kernel_cls = _load_sparse_gather_kernel_class()
    if kernel_cls is None:
        return None
    from cutlass.cute.runtime import (  # pyrefly: ignore[missing-import]
        make_fake_stream,
        make_fake_tensor,
    )

    is_dsa_fp8rope = record_format is FP8ROPE
    kernel_instance = kernel_cls(
        has_level1=has_level1,
        rope_dim=ROPE_DIM if is_dsa_fp8rope else 0,
        record_bytes=record_format.record_bytes,
        rope_offset=RECORD_ROPE_OFFSET if is_dsa_fp8rope else DSV4_SCALE_OFFSET,
        scale_offset=RECORD_SCALE_OFFSET if is_dsa_fp8rope else DSV4_SCALE_OFFSET,
        swizzled_scales=is_dsa_fp8rope,
        tile_pairs=tile_pairs,
        num_sms=num_sms,
    )
    Int32, Int64, sym = _cutlass.Int32, _cutlass.Int64, _cute.sym_int64

    def fake_int32_1d():
        return make_fake_tensor(Int32, (sym(),), (1,), assumed_align=4)

    def fake_int32_2d():
        return make_fake_tensor(Int32, (sym(), sym()), (sym(), sym()), assumed_align=4)

    def fake_uint8_1d():
        return make_fake_tensor(_cutlass.Uint8, (sym(),), (1,), assumed_align=16)

    zero_i32, zero_i64 = Int32(0), Int64(0)
    compiled = _cute.compile(
        kernel_instance,
        fake_int32_1d(),
        fake_int32_2d(),
        fake_int32_2d(),
        fake_int32_2d(),
        fake_uint8_1d(),
        fake_uint8_1d(),
        fake_uint8_1d(),
        fake_int32_2d(),
        zero_i64,
        zero_i64,
        zero_i64,
        zero_i64,
        zero_i32,
        zero_i64,
        zero_i64,
        zero_i64,
        zero_i64,
        zero_i64,
        zero_i32,
        zero_i64,
        zero_i64,
        zero_i64,
        zero_i64,
        zero_i32,
        zero_i32,
        zero_i32,
        zero_i32,
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _sparse_gather_kernel_cache[cache_key] = compiled
    return compiled


def cache_levels_of(metadata: object) -> Optional["CacheLevelsBatch"]:
    state = getattr(metadata, "cache_levels", None)
    if not isinstance(state, CacheLevelsBatch):
        return None
    return state if getattr(metadata, "kv_cache_manager", None) is state.manager else None


def _copy_rows_by_index(src_rows: torch.Tensor, pool: torch.Tensor, out: torch.Tensor) -> None:
    num_rows = src_rows.shape[0]
    if num_rows == 0:
        return
    row_width = pool.shape[-1]
    pool_2d = pool.view(torch.uint8).view(-1, row_width)
    if pool_2d.shape[0] == 0:
        return
    out_2d = out.view(torch.uint8).view(-1, row_width)[:num_rows]
    max_row_idx = pool_2d.shape[0] - 1
    for start in range(0, num_rows, _FALLBACK_CHUNK_ROWS):
        end = min(start + _FALLBACK_CHUNK_ROWS, num_rows)
        src_chunk, out_chunk = src_rows[start:end], out_2d[start:end]
        valid = (src_chunk >= 0) & (src_chunk <= max_row_idx)
        torch.where(
            valid.unsqueeze(1),
            pool_2d[src_chunk.clamp(0, max_row_idx).long()],
            out_chunk,
            out=out_chunk,
        )


def _alloc_dsv4_scratch(num_rows: int, device: torch.device) -> torch.Tensor:
    from tensorrt_llm._torch.attention.backends.sparse.offload import NVFP4_SCRATCH_TAIL_ROWS

    scratch = torch.empty(
        (num_rows + NVFP4_SCRATCH_TAIL_ROWS, DSV4_ROW_DIM), dtype=torch.float8_e4m3fn, device=device
    )
    scratch[num_rows:].zero_()
    return scratch


class CacheLevelsBatch:
    """Per-metadata two-level read state for sparse MLA (DSA / GLM-5.2 / Kimi K3.1)."""

    _cache_name = "cache_levels_block_table"

    def __init__(self, metadata: "DSAtrtllmAttentionMetadata", reader: CacheLevelsReader) -> None:
        self.manager = reader.manager
        self.reader = reader
        self._is_cuda_graph = bool(metadata.is_cuda_graph)
        max_seqs = metadata.max_num_sequences * metadata.beam_width
        self.block_table = metadata.get_empty(
            metadata.cuda_graph_buffers,
            (max_seqs, self.manager.max_blocks_per_seq),
            cache_name=self._cache_name,
            dtype=torch.int32,
            capture_graph=metadata.is_cuda_graph,
        )
        self.block_table.fill_(NO_PAGE)
        self.host_block_table = torch.full_like(
            self.block_table, NO_PAGE, device="cpu", pin_memory=prefer_pinned()
        )
        self.unit_scale = torch.ones(1, dtype=torch.float32, device=self.block_table.device)
        self._gen_decode_cache: Optional[dict[tuple, torch.Tensor]] = None
        self.ctx_has_level1 = self.gen_has_level1 = False
        self.ctx_key_mapping_fp8 = self.ctx_key_mapping_scale = self.ctx_keys_in_level1 = None

    def prepare(
        self,
        metadata: object,
        kv_lens: Optional[torch.Tensor] = None,
        table0: Optional[torch.Tensor] = None,
    ) -> None:
        num_seqs = metadata.num_seqs if table0 is None else table0.shape[0]
        width = self.host_block_table.shape[1] if table0 is None else table0.shape[1]
        level1 = self.reader.level1_table(list(metadata.request_ids[:num_seqs]), width)
        in_level1 = level1 >= 0
        if table0 is not None:
            table0.numpy()[in_level1] = NO_PAGE
        host_slice = self.host_block_table[:num_seqs]
        host_slice.fill_(NO_PAGE)
        host_slice[:, :width] = torch.from_numpy(level1)
        self.block_table[:num_seqs].copy_(host_slice, non_blocking=True)
        num_contexts = metadata.num_contexts
        self.ctx_has_level1 = bool(in_level1[:num_contexts].any())
        self.gen_has_level1 = bool(in_level1[num_contexts:].any())
        self.ctx_key_mapping_fp8 = self.ctx_key_mapping_scale = self.ctx_keys_in_level1 = None
        self._gen_decode_cache = {}

    def _reads_level1(self, has_level1: bool) -> bool:
        return has_level1 or self._is_cuda_graph or torch.cuda.is_current_stream_capturing()

    def needs_gather(self, is_generation: bool) -> bool:
        return self._reads_level1(self.gen_has_level1 if is_generation else self.ctx_has_level1)

    def _gather_generation_rows(
        self,
        requests: torch.Tensor,
        indices: torch.Tensor,
        rows_per_block: int,
        level0_table: torch.Tensor,
        level0_page_row_stride: int,
        level0_layer_block_offset: int,
        level0_pool: torch.Tensor,
        level1_table: torch.Tensor,
        level1_layer_row_offset: int,
        scratch: torch.Tensor,
        compact_indices: torch.Tensor,
        compact_col_offset: int,
        has_level1: bool,
        record_format: RecordFormat,
    ) -> None:
        num_rows, topk_width = indices.shape
        num_pairs = num_rows * topk_width
        if num_pairs == 0:
            return
        level0_bytes = level0_pool.view(torch.uint8)
        level1_pool_bytes = self.reader.pool_bytes().view(torch.uint8)
        scratch_bytes = scratch.view(torch.uint8)
        if (
            get_sm_version() >= 100
            and level0_bytes.is_contiguous()
            and level1_pool_bytes.is_contiguous()
            and scratch_bytes.is_contiguous()
            and compact_indices.stride(1) == 1
        ):
            if _load_sparse_gather_kernel_class() is not None:
                device_sms = int(
                    torch.cuda.get_device_properties(indices.device).multi_processor_count
                )
                tile_pairs = _GATHER_COOP_TILE_PAIRS if num_pairs >= _GATHER_MIN_COOP_PAIRS else 1
                compiled = _compile_sparse_gather_kernel(
                    record_format, has_level1, tile_pairs, device_sms
                )
            else:
                compiled = None
            if compiled is not None:
                compiled(
                    requests,
                    indices,
                    level0_table,
                    level1_table,
                    level0_bytes.view(-1),
                    level1_pool_bytes.view(-1),
                    scratch_bytes.view(-1),
                    compact_indices,
                    indices.stride(0),
                    indices.stride(1),
                    level0_table.stride(0),
                    level0_table.stride(1),
                    level0_table.shape[1],
                    level0_page_row_stride,
                    level0_layer_block_offset * rows_per_block,
                    level0_bytes.numel() // record_format.row_dim,
                    level1_table.stride(0),
                    level1_table.stride(1),
                    level1_table.shape[1],
                    self.reader.layout.rows_per_page,
                    level1_layer_row_offset,
                    level1_pool_bytes.numel() // record_format.record_bytes,
                    compact_indices.stride(0),
                    compact_col_offset,
                    num_pairs,
                    topk_width,
                    rows_per_block,
                )
                return
        rows0, rows1 = self._source_rows(
            requests,
            indices,
            rows_per_block,
            (level0_table, level0_page_row_stride, level0_layer_block_offset),
            (level1_table, level1_layer_row_offset),
            has_level1,
        )
        level0_pool_rows = level0_bytes.numel() // level0_pool.shape[-1]
        flat_rows0 = rows0.reshape(-1)
        valid = (indices.reshape(-1) >= 0) & (flat_rows0 >= 0) & (flat_rows0 < level0_pool_rows)
        if rows1 is not None:
            flat_rows1 = rows1.reshape(-1)
            self._decode_level1(
                rows1,
                scratch.view(-1, level0_pool.shape[-1])[:num_pairs].view(num_rows, topk_width, -1),
            )
            valid |= (
                (indices.reshape(-1) >= 0)
                & (flat_rows1 >= 0)
                & (flat_rows1 < self.reader.layout.num_pool_rows)
            )
        _copy_rows_by_index(flat_rows0, level0_pool, scratch)
        pair_ids = torch.arange(num_pairs, dtype=torch.int32, device=indices.device).view(
            num_rows, topk_width
        )
        compact_indices[:, compact_col_offset : compact_col_offset + topk_width] = torch.where(
            valid.view(num_rows, topk_width), pair_ids, -1
        )

    def gather_rows(
        self,
        attention: "TrtllmAttention",
        metadata: "DSAtrtllmAttentionMetadata",
        topk_indices: torch.Tensor,
        forward_args: AttentionForwardArgs,
        is_generation: bool,
    ) -> torch.Tensor:
        manager = metadata.kv_cache_manager
        metadata._ensure_pool_view_cached()
        pool = metadata._cached_pool_view
        local_layer = attention.get_local_layer_idx(metadata)
        tokens_per_block = metadata._cached_tokens_per_block
        page_scale, layer_offset = manager.get_primary_pool_page_index_params(local_layer)
        num_rows, topk_width = topk_indices.shape
        num_contexts = metadata.num_contexts
        if is_generation:
            scratch, compact = metadata.nvfp4_mla_fp8_scratch, metadata.nvfp4_mla_compact_indices
            if (
                scratch is None
                or compact is None
                or num_rows > scratch.shape[0]
                or topk_width != scratch.shape[1]
            ):
                raise RuntimeError(f"Generation scratch mismatch for {(num_rows, topk_width)}")
            compact = compact[:num_rows]
            self._gather_generation_rows(
                metadata._cached_req_idx_gen,
                topk_indices,
                tokens_per_block,
                metadata._cached_block_table_gen,
                page_scale * tokens_per_block,
                layer_offset,
                pool,
                self.block_table[num_contexts : metadata.num_seqs],
                self.reader.layout.row_offsets[local_layer],
                scratch[:num_rows],
                compact,
                0,
                self._reads_level1(self.gen_has_level1),
                FP8ROPE,
            )
        else:
            metadata.nvfp4_mla_context_fp8_scratch = None
            rows0, rows1 = self._source_rows(
                metadata._cached_req_idx_ctx,
                topk_indices,
                tokens_per_block,
                (metadata._cached_block_table_ctx, page_scale * tokens_per_block, layer_offset),
                (self.block_table[:num_contexts], self.reader.layout.row_offsets[local_layer]),
                self.ctx_has_level1,
            )
            compact, scratch = self._fill_selected(
                rows0,
                rows1,
                pool,
                topk_indices,
                metadata._cached_req_idx_ctx,
                metadata.ctx_kv_indptr[: num_contexts + 1],
                metadata.num_ctx_mla_kv_tokens,
                lambda rows: torch.empty(
                    (rows, 1, pool.shape[-1]), dtype=pool.dtype, device=pool.device
                ),
            )
            metadata.nvfp4_mla_context_fp8_scratch = scratch
        forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
        return compact

    def _decode_level1(self, rows1: torch.Tensor, scratch: torch.Tensor) -> None:
        pointers, mapping = self.reader.key_pool_pointers()
        torch.ops.trtllm.nvfp4_mla_kv_cache_gather(
            pointers,
            mapping,
            rows1,
            scratch,
            torch.empty_like(rows1),
            self.unit_scale,
            0,
            RECORD_RESIDUAL_DIM,
            self.reader.layout.num_pool_rows,
        )

    def _source_rows(
        self,
        requests: torch.Tensor,
        indices: torch.Tensor,
        rows_per_block: int,
        level0_spec: tuple,
        level1_spec: tuple,
        has_level1: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        convert, topk_width = torch.ops.trtllm.convert_req_index_to_global, indices.shape[1]
        table0, stride0, offset0 = level0_spec
        safe_requests = requests.clamp(0, max(0, table0.shape[0] - 1))
        invalid_request = ((requests < 0) | (requests >= table0.shape[0])).unsqueeze(1)
        rows0 = torch.where(
            invalid_request,
            -1,
            convert(safe_requests, table0, indices, rows_per_block, topk_width, stride0, offset0),
        )
        if not self._reads_level1(has_level1):
            return rows0, None
        table1, row_offset = level1_spec
        invalid_level1_request = ((requests < 0) | (requests >= table1.shape[0])).unsqueeze(1)
        rows1 = convert(
            requests.clamp(0, max(0, table1.shape[0] - 1)),
            table1,
            indices,
            rows_per_block,
            topk_width,
            self.reader.layout.rows_per_page,
            row_offset // rows_per_block,
        )
        return rows0, torch.where(invalid_level1_request, -1, rows1)

    def _fill_selected(
        self,
        rows0: torch.Tensor,
        rows1: Optional[torch.Tensor],
        level0_pool: torch.Tensor,
        indices: torch.Tensor,
        requests: torch.Tensor,
        starts: torch.Tensor,
        total_rows: int,
        alloc: Callable[[int], torch.Tensor],
        pad_rows: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device, topk_width = indices.device, indices.shape[1]
        capacity = max(topk_width, min(total_rows, indices.numel()) + pad_rows)
        scratch = alloc(capacity)
        if total_rows <= 0:
            return torch.full(indices.shape, -1, dtype=torch.int32, device=device), scratch
        num_requests = starts.shape[0] - 1
        starts = starts.to(torch.int64)
        request_ids, token_positions = requests.long().clamp(0, num_requests - 1), indices.long()
        valid = (
            (token_positions >= 0)
            & (token_positions < (starts[1:] - starts[:-1])[request_ids].unsqueeze(1))
            & ((requests >= 0) & (requests < num_requests)).unsqueeze(1)
        )
        if total_rows <= indices.numel():
            compact = torch.where(
                valid, (starts[request_ids].unsqueeze(1) + token_positions).to(torch.int32), -1
            )
        else:
            packed = torch.where(
                valid, starts[request_ids].unsqueeze(1) + token_positions, total_rows
            ).view(-1)
            flags = torch.zeros(total_rows + 1, dtype=torch.int32, device=device)
            flags.scatter_(0, packed, 1)
            flags[total_rows] = 0
            offsets = torch.cumsum(flags, 0, dtype=torch.int32) - flags
            compact = torch.where(valid, offsets[packed].view_as(valid), -1)
        scratch_row = torch.where(valid, compact, capacity).view(-1).long()
        src0 = torch.full((capacity + 1,), -1, dtype=torch.int32, device=device)
        src0.scatter_(0, scratch_row, rows0.view(-1))
        found = (src0 >= 0) & (
            src0 < level0_pool.view(torch.uint8).numel() // level0_pool.shape[-1]
        )
        if rows1 is not None:
            src1 = torch.full_like(src0, -1)
            src1.scatter_(0, scratch_row, rows1.view(-1))
            self._decode_level1(src1[:capacity].view(capacity, 1), scratch)
            found |= (src1 >= 0) & (src1 < self.reader.layout.num_pool_rows)
        _copy_rows_by_index(src0[:capacity], level0_pool, scratch)
        return torch.where(found[scratch_row].view_as(valid), compact, -1), scratch

    def indexer_key_view(
        self, indexer: "Indexer", metadata: "DSAtrtllmAttentionMetadata"
    ) -> torch.Tensor:
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role

        manager = metadata.kv_cache_manager
        local_layer = manager.layer_offsets[indexer.layer_idx]
        return self.reader.buffer_view(
            local_layer,
            str(Role.INDEX_KEY),
            manager.get_layer_bytes_per_token(local_layer, Role.INDEX_KEY),
        )

    def _key_rows_per_block(self, metadata: object) -> int:
        return self.reader.layout.tokens_per_block

    def decode_logits(
        self,
        indexer: "Indexer",
        metadata: "DSAtrtllmAttentionMetadata",
        run_logits: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        k_cache: torch.Tensor,
        block_table: torch.Tensor,
        run_dual_logits: Optional[
            Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
        ] = None,
    ) -> torch.Tensor:
        if not self._reads_level1(self.gen_has_level1):
            return run_logits(k_cache, block_table)
        num_generations, kernel_rows = metadata.num_generations, block_table.shape[0]
        level1_table = self.block_table[metadata.num_contexts : metadata.num_seqs]
        row_requests = (
            metadata.row_req_idx_cuda[:kernel_rows] if metadata.is_ragged_verify else None
        )

        def expand_by_request(table: torch.Tensor, rows: int) -> torch.Tensor:
            if row_requests is not None:
                return table.index_select(0, row_requests)
            return (
                table
                if rows == num_generations
                else table.repeat_interleave(rows // num_generations, dim=0)
            )

        cache = self._gen_decode_cache if self._gen_decode_cache is not None else {}
        cache_key = (
            kernel_rows,
            metadata.num_contexts,
            metadata.num_seqs,
            bool(metadata.is_ragged_verify),
            bool(torch.cuda.is_current_stream_capturing()),
        )
        if run_dual_logits is not None:
            width = block_table.shape[1]
            dual_cache_key = (
                "dual",
                cache_key,
                width,
                block_table.data_ptr(),
                level1_table.data_ptr(),
            )
            merged_block_table = cache.get(dual_cache_key)
            if merged_block_table is None:
                if level1_table.shape[1] >= width:
                    aligned_level1_table = level1_table[:, :width]
                else:
                    aligned_level1_table = torch.full(
                        (level1_table.shape[0], width),
                        NO_PAGE,
                        dtype=level1_table.dtype,
                        device=level1_table.device,
                    )
                    aligned_level1_table[:, : level1_table.shape[1]] = level1_table
                expanded_level1_table = expand_by_request(aligned_level1_table, kernel_rows)
                merged_block_table = cache[dual_cache_key] = torch.where(
                    expanded_level1_table >= 0,
                    expanded_level1_table.clamp(min=0) | 0x40000000,
                    block_table.clamp(min=0),
                )
            return run_dual_logits(
                k_cache, self.indexer_key_view(indexer, metadata), merged_block_table
            )
        level1_block_table = cache.get(cache_key)
        if level1_block_table is None:
            level1_block_table = cache[cache_key] = expand_by_request(
                level1_table.clamp(min=0), kernel_rows
            )
        level1_logits = run_logits(self.indexer_key_view(indexer, metadata), level1_block_table)
        if getattr(indexer, "use_cute_dsl_paged_mqa_logits", True):
            level1_logits = level1_logits.clone()
        logits = run_logits(k_cache, block_table)
        mask_cache_key = (cache_key, *logits.shape)
        expanded_in_level1 = cache.get(mask_cache_key)
        if expanded_in_level1 is None:
            block_indices = torch.arange(
                logits.shape[1], device=logits.device
            ) // self._key_rows_per_block(metadata)
            in_level1 = (
                level1_table[:, block_indices.clamp(max=level1_table.shape[1] - 1)] >= 0
            ) & (block_indices < level1_table.shape[1])
            expanded_in_level1 = cache[mask_cache_key] = expand_by_request(
                in_level1, logits.shape[0]
            )
        return torch.where(expanded_in_level1, level1_logits, logits, out=logits)

    def split_context_key_mappings(
        self,
        metadata: "DSAtrtllmAttentionMetadata",
        kv_positions: torch.Tensor,
        req_indices: torch.Tensor,
        fp8_indices: torch.Tensor,
        scale_indices: torch.Tensor,
        compute_mappings: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        on_device = kv_positions.is_cuda
        level1_table = self.block_table if on_device else self.host_block_table
        in_level1 = (
            level1_table[req_indices, kv_positions // self._key_rows_per_block(metadata)] >= 0
        )
        if not self._reads_level1(self.ctx_has_level1) or (
            not on_device and not bool(in_level1.any())
        ):
            self.ctx_key_mapping_fp8 = self.ctx_key_mapping_scale = self.ctx_keys_in_level1 = None
            return fp8_indices, scale_indices

        def to_device(tensor: torch.Tensor) -> torch.Tensor:
            if on_device:
                return tensor
            pinned_host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=prefer_pinned())
            pinned_host.copy_(tensor)
            return pinned_host.to(self.block_table.device, non_blocking=True)

        minus_one = torch.full_like(fp8_indices, -1)
        level1_fp8, level1_scale = compute_mappings(level1_table)
        self.ctx_key_mapping_fp8 = to_device(torch.where(in_level1, level1_fp8, minus_one))
        self.ctx_key_mapping_scale = to_device(torch.where(in_level1, level1_scale, minus_one))
        self.ctx_keys_in_level1 = to_device(in_level1)
        return torch.where(in_level1, minus_one, fp8_indices), torch.where(
            in_level1, minus_one, scale_indices
        )

    def merge_context_keys(
        self,
        indexer: "Indexer",
        metadata: "DSAtrtllmAttentionMetadata",
        k_fp8: torch.Tensor,
        k_scale: torch.Tensor,
        k_token_start: int,
        num_k_tokens: int,
        gather_head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ctx_keys_in_level1 is None:
            return k_fp8, k_scale
        level1_fp8, level1_scale = torch.ops.trtllm.indexer_k_cache_gather_op(
            self.indexer_key_view(indexer, metadata),
            self.ctx_key_mapping_fp8,
            self.ctx_key_mapping_scale,
            k_token_start,
            num_k_tokens,
            gather_head_dim,
        )
        in_level1 = self.ctx_keys_in_level1[k_token_start : k_token_start + num_k_tokens].unsqueeze(
            1
        )
        merged_fp8 = torch.where(
            in_level1, level1_fp8.view(torch.uint8), k_fp8.view(torch.uint8)
        ).view(k_fp8.dtype)
        return merged_fp8, torch.where(in_level1, level1_scale, k_scale)


class Dsv4CacheLevelsBatch(CacheLevelsBatch):
    """Per-metadata two-level read state for DeepSeek-V4 compressed sparse MLA."""

    _cache_name = "dsv4_cache_levels_block_table"

    def __init__(
        self, metadata: "DeepseekV4TrtllmAttentionMetadata", reader: CacheLevelsReader
    ) -> None:
        super().__init__(metadata, reader)
        self._generation_scratches: dict[int, torch.Tensor] = {}
        _e2m1_table(self.block_table.device)

    def gather_rows(
        self,
        attention: "TrtllmAttention",
        metadata: "DeepseekV4TrtllmAttentionMetadata",
        local_indices: torch.Tensor,
        requests: torch.Tensor,
        global_indices: torch.Tensor,
        forward_args: AttentionForwardArgs,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
            DeepseekV4AttentionType,
        )

        manager, layout = metadata.kv_cache_manager, self.reader.layout
        layer_idx, compress_ratio = attention.layer_idx, getattr(attention, "compress_ratio")
        layer_id = int(manager._layer_attn_to_layer_id[layer_idx, DeepseekV4AttentionType.COMPRESS])
        rows_per_block = layout.rows_per_block[layer_id]
        num_rows, topk_width = local_indices.shape
        local_indices, requests = local_indices.contiguous(), requests.contiguous()
        input_type = forward_args.attention_input_type
        is_generation = input_type == AttentionInputType.generation_only
        has_level1 = (self.gen_has_level1 and input_type != AttentionInputType.context_only) or (
            self.ctx_has_level1 and not is_generation
        )
        if not self._reads_level1(has_level1):
            return global_indices
        view_key = ("level0", int(layer_idx))
        level0_pool = self.reader.views.get(view_key)
        if level0_pool is None:
            layer_buffer = manager.get_buffers(layer_idx, DeepseekV4AttentionType.COMPRESS)
            if layer_buffer.shape[-1] != DSV4_ROW_DIM or layer_buffer.element_size() != 1:
                raise NotImplementedError(
                    f"Expected 512-byte FP8 compressed rows, got {tuple(layer_buffer.shape)} {layer_buffer.dtype}"
                )
            level0_pool = self.reader.views[view_key] = layer_buffer.view(torch.uint8).view(
                -1, DSV4_ROW_DIM
            )
        metadata.nvfp4_compress_fp8_scratch = None
        if is_generation:
            from tensorrt_llm._torch.attention.backends.sparse.offload import (
                NVFP4_SCRATCH_TAIL_ROWS,
            )

            scratches = self._generation_scratches
            scratch = scratches.get(compress_ratio)
            if (
                scratch is None
                or scratch.shape[0] < num_rows * topk_width + NVFP4_SCRATCH_TAIL_ROWS
            ):
                scratch = _alloc_dsv4_scratch(num_rows * topk_width, local_indices.device)
                if not torch.cuda.is_current_stream_capturing():
                    scratches[compress_ratio] = scratch
            self._gather_generation_rows(
                requests,
                local_indices,
                rows_per_block,
                metadata.compress_block_tables[compress_ratio],
                rows_per_block,
                0,
                level0_pool,
                self.block_table,
                layout.row_offsets[layer_id],
                scratch,
                global_indices,
                global_indices.shape[1] - topk_width,
                True,
                DSV4_RECORDS,
            )
        else:
            request_count = (
                metadata.num_contexts
                if input_type == AttentionInputType.context_only
                else metadata.num_seqs
            )
            total_raw_tokens = int(metadata.host_total_kv_lens[0].item()) + (
                int(metadata.host_total_kv_lens[1].item())
                if request_count != metadata.num_contexts
                else 0
            )
            lengths = metadata.compressed_kv_lens_cuda[compress_ratio][:request_count].to(
                torch.int64
            )
            starts = torch.zeros(request_count + 1, dtype=torch.int64, device=lengths.device)
            starts[1:] = torch.cumsum(lengths, 0)
            rows0, rows1 = self._source_rows(
                requests,
                local_indices,
                rows_per_block,
                (metadata.compress_block_tables[compress_ratio], rows_per_block, 0),
                (self.block_table, layout.row_offsets[layer_id]),
                has_level1,
            )
            compact, scratch = self._fill_selected(
                rows0,
                rows1,
                level0_pool,
                local_indices,
                requests,
                starts,
                total_raw_tokens // compress_ratio,
                lambda rows: _alloc_dsv4_scratch(rows, local_indices.device),
                _FMHA_SELECTION_PAD_ROWS,
            )
            global_indices[:, -topk_width:] = compact
        metadata.nvfp4_compress_fp8_scratch = scratch
        forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
        return global_indices

    def _decode_level1(self, rows1: torch.Tensor, scratch: torch.Tensor) -> None:
        flat_rows = rows1.reshape(-1)
        pool = self.reader.pool_bytes().view(-1, DSV4_RECORD_BYTES)
        num_rows = flat_rows.numel()
        if num_rows == 0 or pool.shape[0] == 0:
            return
        out_rows = scratch.view(torch.uint8).view(-1, DSV4_ROW_DIM)[:num_rows]
        max_row_idx = pool.shape[0] - 1
        for start in range(0, num_rows, _FALLBACK_CHUNK_ROWS):
            end = min(start + _FALLBACK_CHUNK_ROWS, num_rows)
            row_chunk, out_chunk = flat_rows[start:end], out_rows[start:end]
            valid = (row_chunk >= 0) & (row_chunk <= max_row_idx)
            torch.where(
                valid.unsqueeze(1),
                decode_dsv4_records(pool[row_chunk.clamp(0, max_row_idx).long()]),
                out_chunk,
                out=out_chunk,
            )

    def indexer_key_view(
        self, indexer: "Indexer", metadata: "DeepseekV4TrtllmAttentionMetadata"
    ) -> torch.Tensor:
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
            DeepseekV4AttentionType,
        )

        manager = metadata.kv_cache_manager
        layer_id = int(
            manager._layer_attn_to_layer_id[
                indexer.layer_idx, DeepseekV4AttentionType.INDEXER_COMPRESS
            ]
        )
        return self.reader.buffer_view(
            layer_id, INDEXER_ROLE, manager._indexer_data_size + manager._indexer_scale_size
        )

    def _key_rows_per_block(self, metadata: object) -> int:
        return int(metadata._tokens_per_block)
