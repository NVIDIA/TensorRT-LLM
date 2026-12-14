# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: the sparse read path over two GPU cache levels, one for GLM-5.2's DSA family and DeepSeek-V4.

After top-k, every selected row gets an FP8 scratch row read from the level its block is in: the bytes of a level-0
row, or the decode of a gpu.lo record. The unchanged sparse MLA kernel reads the scratch rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.backends.mixed_precision_rows import copy_rows
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import NO_PAGE, CacheLevelsRead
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

_COPY_BLOCK_ROWS = 32
_COPY_BLOCK_WIDTH = 128
_DECODE_BLOCK_ROWS = 4
_GATHER_GEN_BLOCK_PAIRS = 4
_GATHER_CTX_BLOCK_KV = 4
_GATHER_CTX_BLOCK_PAIRS = 1024
_CUTE_GATHER_MIN_COOP_PAIRS = 8192
_CUTE_GATHER_WARPS_PER_BLOCK = 8
_CUTE_GATHER_BLOCKS_PER_SM = 8
_CUTE_GATHER_COOP_TILE_P = 8
#: Rows DeepSeek-V4's prefill scratch keeps behind its last numbered row, beyond the tail of one KV tile.
_FMHA_SELECTION_PAD_ROWS = 4

_cutlass: Any = None
_cute: Any = None
_cute_dsl_available: Optional[bool] = None
_cute_gather_cls: Optional[type] = None
_cute_gather_cache: dict[tuple[str, bool, int, int], Callable[..., None]] = {}
_device_sm_counts: dict[int, int] = {}


def _has_sm100_ptx() -> bool:
    """Whether the current CUDA device supports SM100 E2M1/E4M3 PTX conversions."""
    return get_sm_version() >= 100


def _get_sm_count(device: torch.device) -> int:
    """Return the cached multiprocessor count for a CUDA device."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _device_sm_counts.get(idx)
    if sms is None:
        sms = _device_sm_counts[idx] = int(
            torch.cuda.get_device_properties(idx).multi_processor_count
        )
    return sms


def _load_cute_gather_cls() -> Optional[type]:
    """Lazily import CuTe DSL and build the SM100 persistent two-level gather kernel class."""
    global _cutlass, _cute, _cute_dsl_available, _cute_gather_cls
    if _cute_dsl_available is False:
        return None
    if _cute_gather_cls is not None:
        return _cute_gather_cls
    try:
        import cutlass  # pyrefly: ignore[missing-import]
        import cutlass.cute as cute  # pyrefly: ignore[missing-import]
        from cutlass._mlir.dialects import llvm  # pyrefly: ignore[missing-import]
        from cutlass.cutlass_dsl import T, dsl_user_op  # pyrefly: ignore[missing-import]
    except Exception:
        _cute_dsl_available = False
        return None

    _cutlass = cutlass
    _cute = cute
    att = llvm.AsmDialect.AD_ATT
    Int32 = cutlass.Int32
    Int64 = cutlass.Int64
    Uint32 = cutlass.Uint32

    def _asm(result, args, body, constraints, side_effects=True, loc=None, ip=None):
        return llvm.inline_asm(
            result,
            [a.ir_value(loc=loc, ip=ip) for a in args],
            body,
            constraints,
            has_side_effects=side_effects,
            is_align_stack=False,
            asm_dialect=att,
            loc=loc,
            ip=ip,
        )

    def _fields(out, n, ty, wrap, loc, ip):
        return tuple(wrap(llvm.extractvalue(ty, out, [i], loc=loc, ip=ip)) for i in range(n))

    @dsl_user_op
    def _ldg_s32(addr, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [Int64(addr)],
                "ld.global.nc.s32 $0, [$1];",
                "=r,l",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ldg_u8(addr, *, loc=None, ip=None):
        return Uint32(
            _asm(
                T.i32(),
                [Int64(addr)],
                "{ .reg .u16 t; ld.global.nc.u8 t, [$1]; cvt.u32.u16 $0, t; }",
                "=r,l",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ldg_v2_u32(addr, *, loc=None, ip=None):
        out = _asm(
            llvm.StructType.get_literal([T.i32()] * 2),
            [Int64(addr)],
            "ld.global.nc.v2.u32 {$0, $1}, [$2];",
            "=r,=r,l",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return _fields(out, 2, T.i32(), Uint32, loc, ip)

    @dsl_user_op
    def _ldg_v4_u32(addr, *, loc=None, ip=None):
        out = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr)],
            "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return _fields(out, 4, T.i32(), Uint32, loc, ip)

    @dsl_user_op
    def _stg_v4_u32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)],
            "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _stg_s32(addr, val, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr), Int32(val)],
            "st.global.s32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _cvt_e2m1x16_scale_to_e4m3x16(p0, p1, sc_u32, *, loc=None, ip=None):
        """Decode 16 packed E2M1 nibbles with one E4M3 scale byte into 16 E4M3 bytes."""
        out = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Uint32(p0), Uint32(p1), Uint32(sc_u32)],
            "{\n"
            "  .reg .b8  b0, b1, b2, b3, b4, b5, b6, b7;\n"
            "  .reg .b16 sc16, r0, r1, r2, r3, r4, r5, r6, r7;\n"
            "  .reg .b32 scdup, sc2, h0, h1, h2, h3, h4, h5, h6, h7;\n"
            "  shl.b32 scdup, $6, 8;\n"
            "  or.b32 scdup, scdup, $6;\n"
            "  cvt.u16.u32 sc16, scdup;\n"
            "  cvt.rn.f16x2.e4m3x2 sc2, sc16;\n"
            "  mov.b32 {b0, b1, b2, b3}, $4;\n"
            "  mov.b32 {b4, b5, b6, b7}, $5;\n"
            "  cvt.rn.f16x2.e2m1x2 h0, b0;\n"
            "  cvt.rn.f16x2.e2m1x2 h1, b1;\n"
            "  cvt.rn.f16x2.e2m1x2 h2, b2;\n"
            "  cvt.rn.f16x2.e2m1x2 h3, b3;\n"
            "  cvt.rn.f16x2.e2m1x2 h4, b4;\n"
            "  cvt.rn.f16x2.e2m1x2 h5, b5;\n"
            "  cvt.rn.f16x2.e2m1x2 h6, b6;\n"
            "  cvt.rn.f16x2.e2m1x2 h7, b7;\n"
            "  mul.rn.f16x2 h0, h0, sc2;\n"
            "  mul.rn.f16x2 h1, h1, sc2;\n"
            "  mul.rn.f16x2 h2, h2, sc2;\n"
            "  mul.rn.f16x2 h3, h3, sc2;\n"
            "  mul.rn.f16x2 h4, h4, sc2;\n"
            "  mul.rn.f16x2 h5, h5, sc2;\n"
            "  mul.rn.f16x2 h6, h6, sc2;\n"
            "  mul.rn.f16x2 h7, h7, sc2;\n"
            "  cvt.rn.satfinite.e4m3x2.f16x2 r0, h0;\n"
            "  cvt.rn.satfinite.e4m3x2.f16x2 r1, h1;\n"
            "  cvt.rn.satfinite.e4m3x2.f16x2 r2, h2;\n"
            "  cvt.rn.satfinite.e4m3x2.f16x2 r3, h3;\n"
            "  cvt.rn.satfinite.e4m3x2.f16x2 r4, h4;\n"
            "  cvt.rn.satfinite.e4m3x2.f16x2 r5, h5;\n"
            "  cvt.rn.satfinite.e4m3x2.f16x2 r6, h6;\n"
            "  cvt.rn.satfinite.e4m3x2.f16x2 r7, h7;\n"
            "  mov.b32 $0, {r0, r1};\n"
            "  mov.b32 $1, {r2, r3};\n"
            "  mov.b32 $2, {r4, r5};\n"
            "  mov.b32 $3, {r6, r7};\n"
            "}",
            "=r,=r,=r,=r,r,r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return _fields(out, 4, T.i32(), Uint32, loc, ip)

    class _PersistentTwoLevelGatherCute:
        """Persistent one-warp-per-row SM100 gather with warp-cooperative pair metadata prefetch."""

        def __init__(
            self,
            has_level1: bool,
            rope_dim: int,
            record_bytes: int,
            rope_offset: int,
            scale_offset: int,
            swizzled_scales: bool,
            tile_p: int,
            num_sms: int,
        ):
            self.has_level1 = has_level1
            self.rope_dim = rope_dim
            self.row_dim = NOPE_DIM + rope_dim
            self.record_bytes = record_bytes
            self.rope_offset = rope_offset
            self.scale_offset = scale_offset
            self.swizzled_scales = swizzled_scales
            self.warps_per_block = _CUTE_GATHER_WARPS_PER_BLOCK
            self.blocks_per_sm = _CUTE_GATHER_BLOCKS_PER_SM
            self.threads = self.warps_per_block * 32
            self.tile_p = tile_p
            self.max_blocks = num_sms * self.blocks_per_sm

        @cute.jit
        def __call__(
            self,
            requests: _cute.Tensor,
            indices: _cute.Tensor,
            table0: _cute.Tensor,
            table1: _cute.Tensor,
            level0: _cute.Tensor,
            pool1: _cute.Tensor,
            scratch: _cute.Tensor,
            compact: _cute.Tensor,
            ti_s0: _cutlass.Int64,
            ti_s1: _cutlass.Int64,
            bt0_s0: _cutlass.Int64,
            bt0_s1: _cutlass.Int64,
            bt0_cols: _cutlass.Int32,
            stride0: _cutlass.Int64,
            offset0_rows: _cutlass.Int64,
            pool0_rows: _cutlass.Int64,
            bt1_s0: _cutlass.Int64,
            bt1_s1: _cutlass.Int64,
            bt1_cols: _cutlass.Int32,
            stride1: _cutlass.Int64,
            offset1_rows: _cutlass.Int64,
            pool1_rows: _cutlass.Int64,
            compact_s0: _cutlass.Int64,
            compact_col_offset: _cutlass.Int32,
            num_pairs: _cutlass.Int32,
            width: _cutlass.Int32,
            rows_per_block: _cutlass.Int32,
            stream,
        ):
            work_tiles = (num_pairs + Int32(self.tile_p - 1)) // Int32(self.tile_p)
            work_blocks = (work_tiles + Int32(self.warps_per_block - 1)) // Int32(
                self.warps_per_block
            )
            grid_x = work_blocks
            if grid_x > Int32(self.max_blocks):
                grid_x = Int32(self.max_blocks)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.kernel(
                requests,
                indices,
                table0,
                table1,
                level0,
                pool1,
                scratch,
                compact,
                ti_s0,
                ti_s1,
                bt0_s0,
                bt0_s1,
                bt0_cols,
                stride0,
                offset0_rows,
                pool0_rows,
                bt1_s0,
                bt1_s1,
                bt1_cols,
                stride1,
                offset1_rows,
                pool1_rows,
                compact_s0,
                compact_col_offset,
                num_pairs,
                width,
                rows_per_block,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(self.threads, 1, 1),
                min_blocks_per_mp=self.blocks_per_sm,
                stream=stream,
            )

        @cute.jit
        def _resolve_pair(
            self,
            pair: _cutlass.Int32,
            req_base: _cutlass.Int64,
            idx_base: _cutlass.Int64,
            t0_base: _cutlass.Int64,
            t1_base: _cutlass.Int64,
            cmp_base: _cutlass.Int64,
            ti_s0: _cutlass.Int64,
            ti_s1: _cutlass.Int64,
            bt0_s0: _cutlass.Int64,
            bt0_s1: _cutlass.Int64,
            bt0_cols: _cutlass.Int32,
            stride0: _cutlass.Int64,
            offset0_rows: _cutlass.Int64,
            pool0_rows: _cutlass.Int64,
            bt1_s0: _cutlass.Int64,
            bt1_s1: _cutlass.Int64,
            bt1_cols: _cutlass.Int32,
            stride1: _cutlass.Int64,
            offset1_rows: _cutlass.Int64,
            pool1_rows: _cutlass.Int64,
            compact_s0: _cutlass.Int64,
            compact_col_offset: _cutlass.Int32,
            width: _cutlass.Int32,
            rows_per_block: _cutlass.Int32,
        ):
            """Resolve one pair into (kind, row_lo, row_hi) and write its compact index."""
            q_row = pair // width
            col = pair - q_row * width
            out_cmp_addr = cmp_base + (
                Int64(q_row) * compact_s0 + Int64(compact_col_offset + col)
            ) * Int64(4)
            tok = _ldg_s32(idx_base + (Int64(q_row) * ti_s0 + Int64(col) * ti_s1) * Int64(4))
            req = _ldg_s32(req_base + Int64(q_row) * Int64(4))

            kind = Int32(0)
            row_idx = Int64(0)
            cmp_val = Int32(-1)

            if (tok >= Int32(0)) & (req >= Int32(0)):
                blk = tok // rows_per_block
                rem = tok - blk * rows_per_block
                slot0 = Int32(-1)
                if blk < bt0_cols:
                    slot0 = _ldg_s32(
                        t0_base + (Int64(req) * bt0_s0 + Int64(blk) * bt0_s1) * Int64(4)
                    )
                # Issue the level-1 lookup concurrently with level-0 to overlap table latency.
                slot1 = Int32(-1)
                if cutlass.const_expr(self.has_level1):
                    if blk < bt1_cols:
                        slot1 = _ldg_s32(
                            t1_base + (Int64(req) * bt1_s0 + Int64(blk) * bt1_s1) * Int64(4)
                        )
                if slot0 >= Int32(0):
                    row0 = Int64(slot0) * stride0 + offset0_rows + Int64(rem)
                    if row0 < pool0_rows:
                        kind = Int32(1)
                        row_idx = row0
                        cmp_val = pair
                elif cutlass.const_expr(self.has_level1):
                    if slot1 >= Int32(0):
                        row1 = Int64(slot1) * stride1 + offset1_rows + Int64(rem)
                        if row1 < pool1_rows:
                            kind = Int32(2)
                            row_idx = row1
                            cmp_val = pair

            _stg_s32(out_cmp_addr, cmp_val)
            row_lo = Int32(row_idx)
            row_hi = Int32(row_idx >> Int64(32))
            return kind, row_lo, row_hi

        @cute.jit
        def _exec_row_l0(
            self,
            l0_base: _cutlass.Int64,
            scr_base: _cutlass.Int64,
            row0: _cutlass.Int64,
            pair: _cutlass.Int32,
            lane: _cutlass.Int32,
            lane_off16: _cutlass.Int64,
        ):
            src_row = l0_base + row0 * Int64(self.row_dim)
            dst_row = scr_base + Int64(pair) * Int64(self.row_dim)
            a0, a1, a2, a3 = _ldg_v4_u32(src_row + lane_off16)
            if cutlass.const_expr(self.rope_dim > 0):
                r0 = Uint32(0)
                r1 = Uint32(0)
                r2 = Uint32(0)
                r3 = Uint32(0)
                if lane < Int32(self.rope_dim // 16):
                    r0, r1, r2, r3 = _ldg_v4_u32(src_row + Int64(NOPE_DIM) + lane_off16)
                _stg_v4_u32(dst_row + lane_off16, a0, a1, a2, a3)
                if lane < Int32(self.rope_dim // 16):
                    _stg_v4_u32(dst_row + Int64(NOPE_DIM) + lane_off16, r0, r1, r2, r3)
            else:
                _stg_v4_u32(dst_row + lane_off16, a0, a1, a2, a3)

        @cute.jit
        def _exec_row_l1(
            self,
            p1_base: _cutlass.Int64,
            scr_base: _cutlass.Int64,
            row1: _cutlass.Int64,
            pair: _cutlass.Int32,
            lane: _cutlass.Int32,
            lane_off8: _cutlass.Int64,
            lane_off16: _cutlass.Int64,
            scale_off: _cutlass.Int64,
        ):
            rec_row = p1_base + row1 * Int64(self.record_bytes)
            dst_row = scr_base + Int64(pair) * Int64(self.row_dim)
            p0, p1 = _ldg_v2_u32(rec_row + lane_off8)
            sc = _ldg_u8(rec_row + scale_off)
            if cutlass.const_expr(self.rope_dim > 0):
                r0 = Uint32(0)
                r1 = Uint32(0)
                r2 = Uint32(0)
                r3 = Uint32(0)
                if lane < Int32(self.rope_dim // 16):
                    r0, r1, r2, r3 = _ldg_v4_u32(rec_row + Int64(self.rope_offset) + lane_off16)
                o0, o1, o2, o3 = _cvt_e2m1x16_scale_to_e4m3x16(p0, p1, sc)
                _stg_v4_u32(dst_row + lane_off16, o0, o1, o2, o3)
                if lane < Int32(self.rope_dim // 16):
                    _stg_v4_u32(dst_row + Int64(NOPE_DIM) + lane_off16, r0, r1, r2, r3)
            else:
                o0, o1, o2, o3 = _cvt_e2m1x16_scale_to_e4m3x16(p0, p1, sc)
                _stg_v4_u32(dst_row + lane_off16, o0, o1, o2, o3)

        @cute.kernel
        def kernel(
            self,
            requests: _cute.Tensor,
            indices: _cute.Tensor,
            table0: _cute.Tensor,
            table1: _cute.Tensor,
            level0: _cute.Tensor,
            pool1: _cute.Tensor,
            scratch: _cute.Tensor,
            compact: _cute.Tensor,
            ti_s0: _cutlass.Int64,
            ti_s1: _cutlass.Int64,
            bt0_s0: _cutlass.Int64,
            bt0_s1: _cutlass.Int64,
            bt0_cols: _cutlass.Int32,
            stride0: _cutlass.Int64,
            offset0_rows: _cutlass.Int64,
            pool0_rows: _cutlass.Int64,
            bt1_s0: _cutlass.Int64,
            bt1_s1: _cutlass.Int64,
            bt1_cols: _cutlass.Int32,
            stride1: _cutlass.Int64,
            offset1_rows: _cutlass.Int64,
            pool1_rows: _cutlass.Int64,
            compact_s0: _cutlass.Int64,
            compact_col_offset: _cutlass.Int32,
            num_pairs: _cutlass.Int32,
            width: _cutlass.Int32,
            rows_per_block: _cutlass.Int32,
        ):
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()
            lane = tid & Int32(31)
            warp_id = tid >> Int32(5)

            req_base = requests.iterator.toint()
            idx_base = indices.iterator.toint()
            t0_base = table0.iterator.toint()
            t1_base = table1.iterator.toint()
            l0_base = level0.iterator.toint()
            p1_base = pool1.iterator.toint()
            scr_base = scratch.iterator.toint()
            cmp_base = compact.iterator.toint()

            lane_off8 = Int64(lane) * Int64(8)
            lane_off16 = Int64(lane) * Int64(16)
            if cutlass.const_expr(self.swizzled_scales):
                scale_off = Int64(
                    self.scale_offset + Int32(8) * (lane & Int32(3)) + (lane >> Int32(2))
                )
            else:
                scale_off = Int64(self.scale_offset + lane)

            if cutlass.const_expr(self.tile_p == 1):
                pair = bid * Int32(self.warps_per_block) + warp_id
                pair_stride = gdim * Int32(self.warps_per_block)
                while pair < num_pairs:
                    k0 = Int32(0)
                    rlo = Int32(0)
                    rhi = Int32(0)
                    if lane == Int32(0):
                        k0, rlo, rhi = self._resolve_pair(
                            pair,
                            req_base,
                            idx_base,
                            t0_base,
                            t1_base,
                            cmp_base,
                            ti_s0,
                            ti_s1,
                            bt0_s0,
                            bt0_s1,
                            bt0_cols,
                            stride0,
                            offset0_rows,
                            pool0_rows,
                            bt1_s0,
                            bt1_s1,
                            bt1_cols,
                            stride1,
                            offset1_rows,
                            pool1_rows,
                            compact_s0,
                            compact_col_offset,
                            width,
                            rows_per_block,
                        )
                    kind = cute.arch.shuffle_sync(k0, 0)
                    row_lo = cute.arch.shuffle_sync(rlo, 0)
                    row_hi = cute.arch.shuffle_sync(rhi, 0)
                    row_idx = (Int64(row_hi) << Int64(32)) | (Int64(row_lo) & Int64(0xFFFFFFFF))
                    if kind == Int32(1):
                        self._exec_row_l0(l0_base, scr_base, row_idx, pair, lane, lane_off16)
                    elif kind == Int32(2):
                        if cutlass.const_expr(self.has_level1):
                            self._exec_row_l1(
                                p1_base,
                                scr_base,
                                row_idx,
                                pair,
                                lane,
                                lane_off8,
                                lane_off16,
                                scale_off,
                            )
                    pair += pair_stride
            else:
                tile_base = (bid * Int32(self.warps_per_block) + warp_id) * Int32(self.tile_p)
                tile_stride = gdim * Int32(self.warps_per_block) * Int32(self.tile_p)
                while tile_base < num_pairs:
                    my_kind = Int32(0)
                    my_rlo = Int32(0)
                    my_rhi = Int32(0)
                    if lane < Int32(self.tile_p):
                        p_mine = tile_base + lane
                        if p_mine < num_pairs:
                            my_kind, my_rlo, my_rhi = self._resolve_pair(
                                p_mine,
                                req_base,
                                idx_base,
                                t0_base,
                                t1_base,
                                cmp_base,
                                ti_s0,
                                ti_s1,
                                bt0_s0,
                                bt0_s1,
                                bt0_cols,
                                stride0,
                                offset0_rows,
                                pool0_rows,
                                bt1_s0,
                                bt1_s1,
                                bt1_cols,
                                stride1,
                                offset1_rows,
                                pool1_rows,
                                compact_s0,
                                compact_col_offset,
                                width,
                                rows_per_block,
                            )
                    for k in cutlass.range_constexpr(self.tile_p):
                        kind = cute.arch.shuffle_sync(my_kind, k)
                        rlo = cute.arch.shuffle_sync(my_rlo, k)
                        rhi = cute.arch.shuffle_sync(my_rhi, k)
                        row_idx = (Int64(rhi) << Int64(32)) | (Int64(rlo) & Int64(0xFFFFFFFF))
                        if kind == Int32(1):
                            self._exec_row_l0(
                                l0_base, scr_base, row_idx, tile_base + Int32(k), lane, lane_off16
                            )
                        elif kind == Int32(2):
                            if cutlass.const_expr(self.has_level1):
                                self._exec_row_l1(
                                    p1_base,
                                    scr_base,
                                    row_idx,
                                    tile_base + Int32(k),
                                    lane,
                                    lane_off8,
                                    lane_off16,
                                    scale_off,
                                )
                    tile_base += tile_stride

    _cute_gather_cls = _PersistentTwoLevelGatherCute
    _cute_dsl_available = True
    return _cute_gather_cls


def _compile_cute_gather(
    fmt: RecordFormat, has_level1: bool, tile_p: int, num_sms: int
) -> Optional[Callable[..., None]]:
    """Return a cached compiled CuTe DSL gather launcher for (format, has_level1, tile_p, num_sms)."""
    if _cute_dsl_available is False:
        return None
    key = (fmt.name, has_level1, tile_p, num_sms)
    compiled = _cute_gather_cache.get(key)
    if compiled is not None:
        return compiled
    cls = _load_cute_gather_cls()
    if cls is None:
        return None
    from cutlass.cute.runtime import (  # pyrefly: ignore[missing-import]
        make_fake_stream,
        make_fake_tensor,
    )

    _, rope_dim, rope_offset, scale_offset, swizzled_scales = _format_params(fmt)
    kernel_obj = cls(
        has_level1=has_level1,
        rope_dim=rope_dim,
        record_bytes=fmt.record_bytes,
        rope_offset=rope_offset,
        scale_offset=scale_offset,
        swizzled_scales=swizzled_scales,
        tile_p=tile_p,
        num_sms=num_sms,
    )
    Int32 = _cutlass.Int32
    Int64 = _cutlass.Int64

    def mk_i32_1d():
        return make_fake_tensor(Int32, (_cute.sym_int64(),), (1,), assumed_align=4)

    def mk_i32_2d():
        return make_fake_tensor(
            Int32,
            (_cute.sym_int64(), _cute.sym_int64()),
            (_cute.sym_int64(), _cute.sym_int64()),
            assumed_align=4,
        )

    def mk_u8_1d():
        return make_fake_tensor(_cutlass.Uint8, (_cute.sym_int64(),), (1,), assumed_align=16)

    z32 = Int32(0)
    z64 = Int64(0)
    compiled = _cute.compile(
        kernel_obj,
        mk_i32_1d(),
        mk_i32_2d(),
        mk_i32_2d(),
        mk_i32_2d(),
        mk_u8_1d(),
        mk_u8_1d(),
        mk_u8_1d(),
        mk_i32_2d(),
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
        z32,
        z64,
        z64,
        z64,
        z64,
        z32,
        z32,
        z32,
        z32,
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _cute_gather_cache[key] = compiled
    return compiled


def _can_use_cute_gather(
    requests: torch.Tensor,
    indices: torch.Tensor,
    table0: torch.Tensor,
    table1: torch.Tensor,
    level0_u8: torch.Tensor,
    pool1_u8: torch.Tensor,
    scratch_u8: torch.Tensor,
    compact: torch.Tensor,
    num_pairs: int,
    nope_dim: int,
    rope_dim: int,
    record_bytes: int,
    rope_offset: int,
    has_level1: bool,
) -> bool:
    """Whether all tensors meet the alignment, contiguity, and layout requirements of the CuTe kernel."""
    if (
        nope_dim != NOPE_DIM
        or (rope_dim & 15) != 0
        or (record_bytes & 15) != 0
        or (rope_offset & 15) != 0
        or num_pairs > 0x7FFFFFFF
    ):
        return False
    if (
        requests.dim() != 1
        or requests.dtype != torch.int32
        or not requests.is_contiguous()
        or indices.dim() != 2
        or indices.dtype != torch.int32
        or table0.dim() != 2
        or table0.dtype != torch.int32
        or table1.dim() != 2
        or table1.dtype != torch.int32
        or compact.dim() != 2
        or compact.dtype != torch.int32
        or compact.stride(1) != 1
    ):
        return False
    if has_level1 and table1.shape[0] < table0.shape[0]:
        return False
    if not (level0_u8.is_contiguous() and pool1_u8.is_contiguous() and scratch_u8.is_contiguous()):
        return False
    return (
        (level0_u8.data_ptr() & 15) == 0
        and (pool1_u8.data_ptr() & 15) == 0
        and (scratch_u8.data_ptr() & 15) == 0
    )


def _format_params(fmt: RecordFormat) -> tuple[int, int, int, int, bool]:
    """Return (nope_dim, rope_dim, rope_offset, scale_offset, swizzled_scales) for a record format."""
    if fmt is FP8ROPE:
        return NOPE_DIM, ROPE_DIM, RECORD_ROPE_OFFSET, RECORD_SCALE_OFFSET, True
    return DSV4_ROW_DIM, 0, DSV4_SCALE_OFFSET, DSV4_SCALE_OFFSET, False


def cache_levels_of(metadata: object) -> Optional["CacheLevelsBatch"]:
    """The two-level read state of an attention metadata; None when the forward reads one GPU level."""
    state = getattr(metadata, "cache_levels", None)
    if not isinstance(state, CacheLevelsBatch):
        return None
    return state if getattr(metadata, "kv_cache_manager", None) is state.manager else None


@triton.jit
def _copy_rows_by_index_kernel(
    src_rows_ptr,
    pool_ptr,
    pool_rows,
    out_ptr,
    num_rows,
    ROW_WIDTH: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """One program per BLOCK_R output rows: ``out[row] = pool[src_rows[row]]`` where ``src_rows[row] >= 0``."""
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    in_range = rows < num_rows
    src = tl.load(src_rows_ptr + rows, mask=in_range, other=-1)
    valid = in_range & (src >= 0) & (src < pool_rows)
    copy_rows(pool_ptr, src.to(tl.int64), out_ptr, rows, valid, pool_ptr, False, ROW_WIDTH, BLOCK_W)


def copy_level0_rows(src_rows: torch.Tensor, pool: torch.Tensor, out: torch.Tensor) -> None:
    """Copy level-0 rows into scratch rows, byte for byte (-1: the row is not copied)."""
    num_rows = src_rows.shape[0]
    if num_rows == 0:
        return
    row_width = pool.shape[-1]
    assert src_rows.dim() == 1 and src_rows.is_contiguous() and src_rows.dtype == torch.int32
    assert out.shape[-1] == row_width and out.numel() // row_width >= num_rows
    _copy_rows_by_index_kernel[(triton.cdiv(num_rows, _COPY_BLOCK_ROWS),)](
        src_rows,
        pool.view(torch.uint8),
        pool.numel() // row_width,
        out.view(torch.uint8),
        num_rows,
        ROW_WIDTH=row_width,
        BLOCK_R=_COPY_BLOCK_ROWS,
        BLOCK_W=_COPY_BLOCK_WIDTH,
    )


@triton.jit
def _decode_dsv4_records_kernel(
    src_ptr,
    pool_ptr,
    pool_rows,
    table_ptr,
    out_ptr,
    num_rows,
    ROW_WIDTH: tl.constexpr,
    RECORD: tl.constexpr,
    SCALE_OFFSET: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """One program per BLOCK_R output rows: ``out[row]`` = the FP8 row of record ``src[row]`` where ``src[row] >= 0``
    (the record's E2M1 nibble times its block's E4M3 scale, from the decode table)."""
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    in_range = rows < num_rows
    src = tl.load(src_ptr + rows, mask=in_range, other=-1)
    valid = in_range & (src >= 0) & (src < pool_rows)
    cols = tl.arange(0, ROW_WIDTH)
    mask = valid[:, None] & (cols < ROW_WIDTH)[None, :]
    record = src.to(tl.int64) * RECORD
    packed = tl.load(pool_ptr + record[:, None] + (cols // 2)[None, :], mask=mask, other=0)
    nibble = (packed.to(tl.int32) >> ((cols % 2) * 4)[None, :]) & 0xF
    scale = tl.load(
        pool_ptr + record[:, None] + SCALE_OFFSET + (cols // 16)[None, :], mask=mask, other=0
    )
    value = tl.load(table_ptr + nibble * 256 + scale.to(tl.int32), mask=mask, other=0)
    tl.store(out_ptr + rows.to(tl.int64)[:, None] * ROW_WIDTH + cols[None, :], value, mask=mask)


def decode_dsv4_rows(
    src_rows: torch.Tensor, pool: torch.Tensor, table: torch.Tensor, out: torch.Tensor
) -> None:
    """Decode the 288-byte records ``src_rows`` (counted from the pool base, -1 to skip) into FP8 rows of ``out``."""
    num_rows = src_rows.numel()
    if num_rows == 0:
        return
    assert src_rows.dtype == torch.int32 and src_rows.is_contiguous()
    out = out.view(torch.uint8).view(-1, DSV4_ROW_DIM)
    assert out.shape[0] >= num_rows and pool.dtype == table.dtype == torch.uint8
    _decode_dsv4_records_kernel[(triton.cdiv(num_rows, _DECODE_BLOCK_ROWS),)](
        src_rows,
        pool,
        pool.numel() // DSV4_RECORD_BYTES,
        table,
        out,
        num_rows,
        ROW_WIDTH=DSV4_ROW_DIM,
        RECORD=DSV4_RECORD_BYTES,
        SCALE_OFFSET=DSV4_SCALE_OFFSET,
        BLOCK_R=_DECODE_BLOCK_ROWS,
    )


def _alloc_dsv4_scratch(num_rows: int, device: torch.device) -> torch.Tensor:
    """FP8 scratch of ``num_rows`` rows plus the zeroed tail of one FMHA KV tile (see the NVFP4 scratch)."""
    from tensorrt_llm._torch.attention.backends.sparse.offload import NVFP4_SCRATCH_TAIL_ROWS

    scratch = torch.empty(
        (num_rows + NVFP4_SCRATCH_TAIL_ROWS, DSV4_ROW_DIM), dtype=torch.float8_e4m3fn, device=device
    )
    scratch[num_rows:].zero_()
    return scratch


@triton.jit
def _fused_gather_two_level_gen_kernel(
    requests_ptr,
    indices_ptr,
    ti_stride0,
    ti_stride1,
    table0_ptr,
    bt0_stride0,
    bt0_stride1,
    bt0_cols,
    stride0,
    offset0_rows,
    level0_u32_ptr,
    pool0_rows,
    table1_ptr,
    bt1_stride0,
    bt1_stride1,
    bt1_cols,
    stride1,
    offset1_rows,
    pool1_ptr,
    pool1_rows,
    decode_table_ptr,
    scratch_u16_ptr,
    scratch_u32_ptr,
    compact_ptr,
    compact_stride0,
    compact_col_offset,
    num_pairs,
    width,
    rows_per_block,
    HAS_LEVEL1: tl.constexpr,
    NOPE_DIM_C: tl.constexpr,
    ROPE_DIM_C: tl.constexpr,
    RECORD_BYTES_C: tl.constexpr,
    ROPE_OFFSET_C: tl.constexpr,
    SCALE_OFFSET_C: tl.constexpr,
    SWIZZLED_SCALES: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Vectorized fused generation gather for both sparse record formats (fp8rope and dsv4_records): processes
    BLOCK_P pairs per CTA, resolving level-0/level-1 page tables, copying level-0 FP8 rows via uint32 vectors or
    decoding level-1 NVFP4 records via single-load 256B packed + uint16 interleaved stores, and writing compact
    indices in one launch."""
    ROW_DIM_C: tl.constexpr = NOPE_DIM_C + ROPE_DIM_C
    NOPE_U32: tl.constexpr = NOPE_DIM_C // 4
    ROPE_U32: tl.constexpr = ROPE_DIM_C // 4
    ROW_U32: tl.constexpr = ROW_DIM_C // 4
    ROW_U16: tl.constexpr = ROW_DIM_C // 2
    PACKED_BYTES: tl.constexpr = NOPE_DIM_C // 2

    u32_offs = tl.arange(0, NOPE_U32)
    packed_offs = tl.arange(0, PACKED_BYTES)
    grp = packed_offs // 8
    if SWIZZLED_SCALES:
        scale_offs = SCALE_OFFSET_C + 8 * (grp & 3) + (grp >> 2)
    else:
        scale_offs = SCALE_OFFSET_C + grp

    base_pair = tl.program_id(0) * BLOCK_P
    for p_idx in range(BLOCK_P):
        pair = base_pair + p_idx
        if pair < num_pairs:
            q_row = pair // width
            col = pair - q_row * width
            out_idx_ptr = (
                compact_ptr + q_row.to(tl.int64) * compact_stride0 + (compact_col_offset + col)
            )
            tok = tl.load(
                indices_ptr + q_row.to(tl.int64) * ti_stride0 + col.to(tl.int64) * ti_stride1
            )
            req = tl.load(requests_ptr + q_row)
            valid_tok = (tok >= 0) & (req >= 0)
            if not valid_tok:
                tl.store(out_idx_ptr, -1)
            else:
                blk = tok // rows_per_block
                rem = tok - blk * rows_per_block
                slot0 = tl.load(
                    table0_ptr + req.to(tl.int64) * bt0_stride0 + blk.to(tl.int64) * bt0_stride1,
                    mask=blk < bt0_cols,
                    other=-1,
                )
                if slot0 >= 0:
                    row0 = slot0.to(tl.int64) * stride0 + offset0_rows + rem
                    if row0 < pool0_rows:
                        src0_u32 = level0_u32_ptr + row0 * ROW_U32
                        dst_u32 = scratch_u32_ptr + pair.to(tl.int64) * ROW_U32
                        tl.store(dst_u32 + u32_offs, tl.load(src0_u32 + u32_offs))
                        if ROPE_U32 > 0:
                            r_u32 = tl.arange(0, ROPE_U32)
                            tl.store(
                                dst_u32 + NOPE_U32 + r_u32,
                                tl.load(src0_u32 + NOPE_U32 + r_u32),
                            )
                        tl.store(out_idx_ptr, pair)
                    else:
                        tl.store(out_idx_ptr, -1)
                else:
                    if HAS_LEVEL1:
                        slot1 = tl.load(
                            table1_ptr
                            + req.to(tl.int64) * bt1_stride0
                            + blk.to(tl.int64) * bt1_stride1,
                            mask=blk < bt1_cols,
                            other=-1,
                        )
                        if slot1 >= 0:
                            row1 = slot1.to(tl.int64) * stride1 + offset1_rows + rem
                            if row1 < pool1_rows:
                                rec_ptr = pool1_ptr + row1 * RECORD_BYTES_C
                                packed = tl.load(rec_ptr + packed_offs).to(tl.int32)
                                lo_nib = packed & 0xF
                                hi_nib = (packed >> 4) & 0xF
                                scale = tl.load(rec_ptr + scale_offs).to(tl.int32)
                                lo_val = tl.load(decode_table_ptr + lo_nib * 256 + scale)
                                hi_val = tl.load(decode_table_ptr + hi_nib * 256 + scale)
                                pair16 = (lo_val.to(tl.uint16) | (hi_val.to(tl.uint16) << 8)).to(
                                    tl.int16, bitcast=True
                                )
                                tl.store(
                                    scratch_u16_ptr + pair.to(tl.int64) * ROW_U16 + packed_offs,
                                    pair16,
                                )
                                if ROPE_U32 > 0:
                                    r_u32 = tl.arange(0, ROPE_U32)
                                    rope_src = (rec_ptr + ROPE_OFFSET_C).to(
                                        tl.pointer_type(tl.int32)
                                    )
                                    dst_u32 = (
                                        scratch_u32_ptr + pair.to(tl.int64) * ROW_U32 + NOPE_U32
                                    )
                                    tl.store(dst_u32 + r_u32, tl.load(rope_src + r_u32))
                                tl.store(out_idx_ptr, pair)
                            else:
                                tl.store(out_idx_ptr, -1)
                        else:
                            tl.store(out_idx_ptr, -1)
                    else:
                        tl.store(out_idx_ptr, -1)


@triton.jit
def _decode_u16_to_fp8x4_ptx_sm100(p16_u32, sc_u8):
    """Decode four packed E2M1 nibbles with one E4M3 scale into four E4M3 bytes via SM100 PTX."""
    sc32 = sc_u8.to(tl.uint32)
    sc16 = (sc32 | (sc32 << 8)).to(tl.int32)
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b16 p16, sc16, r0, r1;
        .reg .b8 b0, b1;
        .reg .b32 h0, h1, sc2;
        cvt.u16.u32 p16, $1;
        cvt.u16.u32 sc16, $2;
        mov.b16 {b0, b1}, p16;
        cvt.rn.f16x2.e2m1x2 h0, b0;
        cvt.rn.f16x2.e2m1x2 h1, b1;
        cvt.rn.f16x2.e4m3x2 sc2, sc16;
        mul.rn.f16x2 h0, h0, sc2;
        mul.rn.f16x2 h1, h1, sc2;
        cvt.rn.satfinite.e4m3x2.f16x2 r0, h0;
        cvt.rn.satfinite.e4m3x2.f16x2 r1, h1;
        mov.b32 $0, {r0, r1};
        }
        """,
        constraints="=r,r,r",
        args=[p16_u32, sc16],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _fused_gather_two_level_gen_ptx_kernel(
    requests_ptr,
    indices_ptr,
    ti_stride0,
    ti_stride1,
    table0_ptr,
    bt0_stride0,
    bt0_stride1,
    bt0_cols,
    stride0,
    offset0_rows,
    level0_u32_ptr,
    pool0_rows,
    table1_ptr,
    bt1_stride0,
    bt1_stride1,
    bt1_cols,
    stride1,
    offset1_rows,
    pool1_ptr,
    pool1_rows,
    scratch_u32_ptr,
    compact_ptr,
    compact_stride0,
    compact_col_offset,
    num_pairs,
    width,
    rows_per_block,
    HAS_LEVEL1: tl.constexpr,
    NOPE_DIM_C: tl.constexpr,
    ROPE_DIM_C: tl.constexpr,
    RECORD_BYTES_C: tl.constexpr,
    ROPE_OFFSET_C: tl.constexpr,
    SCALE_OFFSET_C: tl.constexpr,
    SWIZZLED_SCALES: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """SM100 fused generation gather over level-0 FP8 rows and level-1 NVFP4 records using PTX decode."""
    ROW_DIM_C: tl.constexpr = NOPE_DIM_C + ROPE_DIM_C
    NOPE_U32: tl.constexpr = NOPE_DIM_C // 4
    ROPE_U32: tl.constexpr = ROPE_DIM_C // 4
    ROW_U32: tl.constexpr = ROW_DIM_C // 4

    u32_offs = tl.arange(0, NOPE_U32)
    grp = u32_offs >> 2
    if SWIZZLED_SCALES:
        scale_offs = SCALE_OFFSET_C + 8 * (grp & 3) + (grp >> 2)
    else:
        scale_offs = SCALE_OFFSET_C + grp

    base_pair = tl.program_id(0) * BLOCK_P
    for p_idx in range(BLOCK_P):
        pair = base_pair + p_idx
        if pair < num_pairs:
            q_row = pair // width
            col = pair - q_row * width
            out_idx_ptr = (
                compact_ptr + q_row.to(tl.int64) * compact_stride0 + (compact_col_offset + col)
            )
            tok = tl.load(
                indices_ptr + q_row.to(tl.int64) * ti_stride0 + col.to(tl.int64) * ti_stride1
            )
            req = tl.load(requests_ptr + q_row)
            if (tok < 0) | (req < 0):
                tl.store(out_idx_ptr, -1)
            else:
                blk = tok // rows_per_block
                rem = tok - blk * rows_per_block
                slot0 = tl.load(
                    table0_ptr + req.to(tl.int64) * bt0_stride0 + blk.to(tl.int64) * bt0_stride1,
                    mask=blk < bt0_cols,
                    other=-1,
                )
                if slot0 >= 0:
                    row0 = slot0.to(tl.int64) * stride0 + offset0_rows + rem
                    if row0 < pool0_rows:
                        src0_u32 = level0_u32_ptr + row0 * ROW_U32
                        dst_u32 = scratch_u32_ptr + pair.to(tl.int64) * ROW_U32
                        tl.store(dst_u32 + u32_offs, tl.load(src0_u32 + u32_offs))
                        if ROPE_U32 > 0:
                            r_u32 = tl.arange(0, ROPE_U32)
                            tl.store(
                                dst_u32 + NOPE_U32 + r_u32,
                                tl.load(src0_u32 + NOPE_U32 + r_u32),
                            )
                        tl.store(out_idx_ptr, pair)
                    else:
                        tl.store(out_idx_ptr, -1)
                else:
                    if HAS_LEVEL1:
                        slot1 = tl.load(
                            table1_ptr
                            + req.to(tl.int64) * bt1_stride0
                            + blk.to(tl.int64) * bt1_stride1,
                            mask=blk < bt1_cols,
                            other=-1,
                        )
                        if slot1 >= 0:
                            row1 = slot1.to(tl.int64) * stride1 + offset1_rows + rem
                            if row1 < pool1_rows:
                                rec_ptr = pool1_ptr + row1 * RECORD_BYTES_C
                                rec_u16 = rec_ptr.to(tl.pointer_type(tl.uint16))
                                p16 = tl.load(rec_u16 + u32_offs).to(tl.int32)
                                sc_u8 = tl.load(rec_ptr + scale_offs)
                                word32 = _decode_u16_to_fp8x4_ptx_sm100(p16, sc_u8)
                                dst_u32 = scratch_u32_ptr + pair.to(tl.int64) * ROW_U32
                                tl.store(dst_u32 + u32_offs, word32)
                                if ROPE_U32 > 0:
                                    r_u32 = tl.arange(0, ROPE_U32)
                                    rope_src = (rec_ptr + ROPE_OFFSET_C).to(
                                        tl.pointer_type(tl.int32)
                                    )
                                    tl.store(dst_u32 + NOPE_U32 + r_u32, tl.load(rope_src + r_u32))
                                tl.store(out_idx_ptr, pair)
                            else:
                                tl.store(out_idx_ptr, -1)
                        else:
                            tl.store(out_idx_ptr, -1)
                    else:
                        tl.store(out_idx_ptr, -1)


def fused_gather_two_level_gen(
    requests: torch.Tensor,
    indices: torch.Tensor,
    rows_per_block: int,
    table0: torch.Tensor,
    stride0: int,
    offset0_rows: int,
    level0: torch.Tensor,
    table1: torch.Tensor,
    stride1: int,
    offset1_rows: int,
    pool1: torch.Tensor,
    decode_table: torch.Tensor,
    scratch: torch.Tensor,
    compact: torch.Tensor,
    compact_col_offset: int,
    has_level1: bool,
    fmt: RecordFormat,
) -> None:
    """Single-kernel generation gather over level 0 (FP8) and level 1 (NVFP4 records)."""
    num_rows, width = indices.shape
    num_pairs = num_rows * width
    if num_pairs == 0:
        return
    nope_dim, rope_dim, rope_offset, scale_offset, swizzled_scales = _format_params(fmt)
    record_bytes, row_dim = fmt.record_bytes, fmt.row_dim
    level0_u8 = level0.view(torch.uint8)
    pool1_u8 = pool1.view(torch.uint8)
    scratch_u8 = scratch.view(torch.uint8)
    block_p = _GATHER_GEN_BLOCK_PAIRS
    grid = (triton.cdiv(num_pairs, block_p),)
    if _has_sm100_ptx():
        if _can_use_cute_gather(
            requests,
            indices,
            table0,
            table1,
            level0_u8,
            pool1_u8,
            scratch_u8,
            compact,
            num_pairs,
            nope_dim,
            rope_dim,
            record_bytes,
            rope_offset,
            has_level1,
        ):
            tile_p = _CUTE_GATHER_COOP_TILE_P if num_pairs >= _CUTE_GATHER_MIN_COOP_PAIRS else 1
            compiled = _compile_cute_gather(fmt, has_level1, tile_p, _get_sm_count(indices.device))
            if compiled is not None:
                compiled(
                    requests,
                    indices,
                    table0,
                    table1,
                    level0_u8.view(-1),
                    pool1_u8.view(-1),
                    scratch_u8.view(-1),
                    compact,
                    indices.stride(0),
                    indices.stride(1),
                    table0.stride(0),
                    table0.stride(1),
                    table0.shape[1],
                    stride0,
                    offset0_rows,
                    level0_u8.numel() // row_dim,
                    table1.stride(0),
                    table1.stride(1),
                    table1.shape[1],
                    stride1,
                    offset1_rows,
                    pool1_u8.numel() // record_bytes,
                    compact.stride(0),
                    compact_col_offset,
                    num_pairs,
                    width,
                    rows_per_block,
                )
                return
        _fused_gather_two_level_gen_ptx_kernel[grid](
            requests,
            indices,
            indices.stride(0),
            indices.stride(1),
            table0,
            table0.stride(0),
            table0.stride(1),
            table0.shape[1],
            stride0,
            offset0_rows,
            level0_u8.view(torch.int32),
            level0_u8.numel() // row_dim,
            table1,
            table1.stride(0),
            table1.stride(1),
            table1.shape[1],
            stride1,
            offset1_rows,
            pool1_u8,
            pool1_u8.numel() // record_bytes,
            scratch_u8.view(torch.int32),
            compact,
            compact.stride(0),
            compact_col_offset,
            num_pairs,
            width,
            rows_per_block,
            HAS_LEVEL1=has_level1,
            NOPE_DIM_C=nope_dim,
            ROPE_DIM_C=rope_dim,
            RECORD_BYTES_C=record_bytes,
            ROPE_OFFSET_C=rope_offset,
            SCALE_OFFSET_C=scale_offset,
            SWIZZLED_SCALES=swizzled_scales,
            BLOCK_P=block_p,
            num_warps=1,
        )
        return
    _fused_gather_two_level_gen_kernel[grid](
        requests,
        indices,
        indices.stride(0),
        indices.stride(1),
        table0,
        table0.stride(0),
        table0.stride(1),
        table0.shape[1],
        stride0,
        offset0_rows,
        level0_u8.view(torch.int32),
        level0_u8.numel() // row_dim,
        table1,
        table1.stride(0),
        table1.stride(1),
        table1.shape[1],
        stride1,
        offset1_rows,
        pool1_u8,
        pool1_u8.numel() // record_bytes,
        decode_table,
        scratch_u8.view(torch.int16),
        scratch_u8.view(torch.int32),
        compact,
        compact.stride(0),
        compact_col_offset,
        num_pairs,
        width,
        rows_per_block,
        HAS_LEVEL1=has_level1,
        NOPE_DIM_C=nope_dim,
        ROPE_DIM_C=rope_dim,
        RECORD_BYTES_C=record_bytes,
        ROPE_OFFSET_C=rope_offset,
        SCALE_OFFSET_C=scale_offset,
        SWIZZLED_SCALES=swizzled_scales,
        BLOCK_P=block_p,
        num_warps=1,
    )


@triton.jit
def _fused_gather_two_level_ctx_ptx_kernel(
    requests_ptr,
    indices_ptr,
    ti_stride0,
    ti_stride1,
    starts_ptr,
    num_requests,
    table0_ptr,
    bt0_stride0,
    bt0_stride1,
    bt0_cols,
    stride0,
    offset0_rows,
    level0_u32_ptr,
    pool0_rows,
    table1_ptr,
    bt1_stride0,
    bt1_stride1,
    bt1_cols,
    stride1,
    offset1_rows,
    pool1_ptr,
    pool1_rows,
    scratch_u32_ptr,
    compact_ptr,
    compact_stride0,
    compact_col_offset,
    total_kv,
    num_pairs,
    width,
    rows_per_block,
    kv_blocks,
    HAS_LEVEL1: tl.constexpr,
    NOPE_DIM_C: tl.constexpr,
    ROPE_DIM_C: tl.constexpr,
    RECORD_BYTES_C: tl.constexpr,
    ROPE_OFFSET_C: tl.constexpr,
    SCALE_OFFSET_C: tl.constexpr,
    SWIZZLED_SCALES: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_PAIR: tl.constexpr,
):
    """Single-launch SM100 context gather: KV programs fill scratch rows and pair programs write flat offsets."""
    pid = tl.program_id(0)
    if pid < kv_blocks:
        ROW_DIM_C: tl.constexpr = NOPE_DIM_C + ROPE_DIM_C
        NOPE_U32: tl.constexpr = NOPE_DIM_C // 4
        ROPE_U32: tl.constexpr = ROPE_DIM_C // 4
        ROW_U32: tl.constexpr = ROW_DIM_C // 4

        u32_offs = tl.arange(0, NOPE_U32)
        grp = u32_offs >> 2
        if SWIZZLED_SCALES:
            scale_offs = SCALE_OFFSET_C + 8 * (grp & 3) + (grp >> 2)
        else:
            scale_offs = SCALE_OFFSET_C + grp

        actual_total = tl.load(starts_ptr + num_requests).to(tl.int64)
        base_g = pid * BLOCK_KV
        for k_idx in range(BLOCK_KV):
            g = base_g + k_idx
            g_i64 = g.to(tl.int64)
            if (g < total_kv) & (g_i64 < actual_total):
                lo = 0
                hi = num_requests
                while lo + 1 < hi:
                    mid = (lo + hi) >> 1
                    if tl.load(starts_ptr + mid).to(tl.int64) <= g_i64:
                        lo = mid
                    else:
                        hi = mid
                req = lo
                tok = (g_i64 - tl.load(starts_ptr + req).to(tl.int64)).to(tl.int32)
                blk = tok // rows_per_block
                rem = tok - blk * rows_per_block
                slot0 = tl.load(
                    table0_ptr + req.to(tl.int64) * bt0_stride0 + blk.to(tl.int64) * bt0_stride1,
                    mask=blk < bt0_cols,
                    other=-1,
                )
                if slot0 >= 0:
                    row0 = slot0.to(tl.int64) * stride0 + offset0_rows + rem
                    if row0 < pool0_rows:
                        src0_u32 = level0_u32_ptr + row0 * ROW_U32
                        dst_u32 = scratch_u32_ptr + g_i64 * ROW_U32
                        tl.store(dst_u32 + u32_offs, tl.load(src0_u32 + u32_offs))
                        if ROPE_U32 > 0:
                            r_u32 = tl.arange(0, ROPE_U32)
                            tl.store(
                                dst_u32 + NOPE_U32 + r_u32,
                                tl.load(src0_u32 + NOPE_U32 + r_u32),
                            )
                else:
                    if HAS_LEVEL1:
                        slot1 = tl.load(
                            table1_ptr
                            + req.to(tl.int64) * bt1_stride0
                            + blk.to(tl.int64) * bt1_stride1,
                            mask=blk < bt1_cols,
                            other=-1,
                        )
                        if slot1 >= 0:
                            row1 = slot1.to(tl.int64) * stride1 + offset1_rows + rem
                            if row1 < pool1_rows:
                                rec_ptr = pool1_ptr + row1 * RECORD_BYTES_C
                                rec_u16 = rec_ptr.to(tl.pointer_type(tl.uint16))
                                p16 = tl.load(rec_u16 + u32_offs).to(tl.int32)
                                sc_u8 = tl.load(rec_ptr + scale_offs)
                                word32 = _decode_u16_to_fp8x4_ptx_sm100(p16, sc_u8)
                                dst_u32 = scratch_u32_ptr + g_i64 * ROW_U32
                                tl.store(dst_u32 + u32_offs, word32)
                                if ROPE_U32 > 0:
                                    r_u32 = tl.arange(0, ROPE_U32)
                                    rope_src = (rec_ptr + ROPE_OFFSET_C).to(
                                        tl.pointer_type(tl.int32)
                                    )
                                    tl.store(dst_u32 + NOPE_U32 + r_u32, tl.load(rope_src + r_u32))
    else:
        pair_pid = pid - kv_blocks
        offs = pair_pid * BLOCK_PAIR + tl.arange(0, BLOCK_PAIR)
        mask = offs < num_pairs
        q_row = offs // width
        col = offs - q_row * width
        tok = tl.load(
            indices_ptr + q_row.to(tl.int64) * ti_stride0 + col.to(tl.int64) * ti_stride1,
            mask=mask,
            other=-1,
        )
        req = tl.load(requests_ptr + q_row, mask=mask, other=-1)
        req_valid = (req >= 0) & (req < num_requests)
        safe_req = tl.where(req_valid, req, 0)
        start = tl.load(starts_ptr + safe_req, mask=mask & req_valid, other=0).to(tl.int64)
        end = tl.load(starts_ptr + safe_req + 1, mask=mask & req_valid, other=0).to(tl.int64)
        flat_idx = start + tok.to(tl.int64)
        valid = (
            mask
            & req_valid
            & (tok >= 0)
            & (tok.to(tl.int64) < (end - start))
            & (flat_idx < total_kv)
        )
        blk = tl.where(valid, tok // rows_per_block, 0)
        rem = tl.where(valid, tok - blk * rows_per_block, 0)
        slot0 = tl.load(
            table0_ptr + safe_req.to(tl.int64) * bt0_stride0 + blk.to(tl.int64) * bt0_stride1,
            mask=valid & (blk < bt0_cols),
            other=-1,
        )
        row0 = slot0.to(tl.int64) * stride0 + offset0_rows + rem
        found = (slot0 >= 0) & (row0 < pool0_rows)
        if HAS_LEVEL1:
            slot1 = tl.load(
                table1_ptr + safe_req.to(tl.int64) * bt1_stride0 + blk.to(tl.int64) * bt1_stride1,
                mask=valid & (slot0 < 0) & (blk < bt1_cols),
                other=-1,
            )
            row1 = slot1.to(tl.int64) * stride1 + offset1_rows + rem
            found = found | ((slot0 < 0) & (slot1 >= 0) & (row1 < pool1_rows))
        out_val = tl.where(valid & found, flat_idx.to(tl.int32), -1)
        tl.store(
            compact_ptr + q_row.to(tl.int64) * compact_stride0 + (compact_col_offset + col),
            out_val,
            mask=mask,
        )


def fused_gather_two_level_ctx(
    requests: torch.Tensor,
    indices: torch.Tensor,
    starts: torch.Tensor,
    total: int,
    rows_per_block: int,
    table0: torch.Tensor,
    stride0: int,
    offset0_rows: int,
    level0: torch.Tensor,
    table1: torch.Tensor,
    stride1: int,
    offset1_rows: int,
    pool1: torch.Tensor,
    scratch: torch.Tensor,
    compact: torch.Tensor,
    compact_col_offset: int,
    has_level1: bool,
    fmt: RecordFormat,
) -> None:
    """Single-kernel SM100 context gather when all logical KV rows fit in scratch."""
    num_rows, width = indices.shape
    num_pairs = num_rows * width
    num_requests = starts.shape[0] - 1
    if total <= 0 or num_requests <= 0:
        if num_pairs > 0:
            compact[:, compact_col_offset : compact_col_offset + width].fill_(-1)
        return
    nope_dim, rope_dim, rope_offset, scale_offset, swizzled_scales = _format_params(fmt)
    record_bytes, row_dim = fmt.record_bytes, fmt.row_dim
    requests = requests.contiguous()
    starts = starts.contiguous()
    level0_u8 = level0.view(torch.uint8)
    pool1_u8 = pool1.view(torch.uint8)
    scratch_u8 = scratch.view(torch.uint8)
    kv_blocks = triton.cdiv(total, _GATHER_CTX_BLOCK_KV)
    pair_blocks = triton.cdiv(num_pairs, _GATHER_CTX_BLOCK_PAIRS)
    _fused_gather_two_level_ctx_ptx_kernel[(kv_blocks + pair_blocks,)](
        requests,
        indices,
        indices.stride(0),
        indices.stride(1),
        starts,
        num_requests,
        table0,
        table0.stride(0),
        table0.stride(1),
        table0.shape[1],
        stride0,
        offset0_rows,
        level0_u8.view(torch.int32),
        level0_u8.numel() // row_dim,
        table1,
        table1.stride(0),
        table1.stride(1),
        table1.shape[1],
        stride1,
        offset1_rows,
        pool1_u8,
        pool1_u8.numel() // record_bytes,
        scratch_u8.view(torch.int32),
        compact,
        compact.stride(0),
        compact_col_offset,
        total,
        num_pairs,
        width,
        rows_per_block,
        kv_blocks,
        HAS_LEVEL1=has_level1,
        NOPE_DIM_C=nope_dim,
        ROPE_DIM_C=rope_dim,
        RECORD_BYTES_C=record_bytes,
        ROPE_OFFSET_C=rope_offset,
        SCALE_OFFSET_C=scale_offset,
        SWIZZLED_SCALES=swizzled_scales,
        BLOCK_KV=_GATHER_CTX_BLOCK_KV,
        BLOCK_PAIR=_GATHER_CTX_BLOCK_PAIRS,
        num_warps=1,
    )


class CacheLevelsBatch:
    """The two-level read state of one sparse attention metadata (the DSA family; DeepSeek-V4 in
    :class:`Dsv4CacheLevelsBatch`): the gpu.lo page table of the batch, and the gather after top-k."""

    _cache_name = "cache_levels_block_table"

    def __init__(self, metadata: "DSAtrtllmAttentionMetadata", reader: CacheLevelsRead) -> None:
        self.reader = reader
        manager = metadata.kv_cache_manager
        #: The KV cache manager whose two levels are read.
        self.manager = manager
        self._is_cuda_graph = bool(metadata.is_cuda_graph)
        #: ``[max sequences, max blocks]`` int32: the block's slot in the read-in-place level, -1 if not there.
        self.block_table = metadata.get_empty(
            metadata.cuda_graph_buffers,
            [metadata.max_num_sequences, manager.max_blocks_per_seq],
            cache_name=self._cache_name,
            dtype=torch.int32,
            capture_graph=metadata.is_cuda_graph,
        )
        self.block_table.fill_(NO_PAGE)
        self.host_block_table = torch.full_like(
            self.block_table, NO_PAGE, device="cpu", pin_memory=prefer_pinned()
        )
        self.unit_scale = torch.ones(1, dtype=torch.float32, device=self.block_table.device)
        # Made here, before any graph capture: making it copies host values to the device.
        self._decode_table = reader.decode_table(self.block_table.device)
        # Per-step cached tensors for decode_logits (enabled by prepare(), shared across all layers).
        self._gen_decode_cache: Optional[dict[tuple, torch.Tensor]] = None
        # Whether a context / generation request of the batch has a block in the read-in-place level.
        self.ctx_has_level1 = False
        self.gen_has_level1 = False
        # Prefill indexer, one pass per level: flat key positions in the read-in-place view of every context KV
        # token, -1 where the token is in level 0; None while no context token is read from that level.
        self.ctx_key_mapping_fp8: Optional[torch.Tensor] = None
        self.ctx_key_mapping_scale: Optional[torch.Tensor] = None
        self.ctx_keys_in_level1: Optional[torch.Tensor] = None
        # Indexer, one pass per level: per KV position of every request, whether its block is in the
        # read-in-place level (filled once per step by prepare; the merge of each layer reads it).
        self.level1_columns: Optional[torch.Tensor] = None

    # ---- per batch ----------------------------------------------------------------------------------------------

    def prepare(
        self, metadata: object, kv_lens: torch.Tensor, table0: Optional[torch.Tensor] = None
    ) -> None:
        """Read the batch's gpu.lo page table from the manager and copy it to the device. A block in gpu.lo leaves
        the host level-0 table ``table0`` (-1 there) when one is given: the native manager publishes a page at its
        level only."""
        num_seqs = metadata.num_seqs if table0 is None else table0.shape[0]
        width = self.host_block_table.shape[1] if table0 is None else table0.shape[1]
        request_ids = list(metadata.request_ids[:num_seqs])
        level1 = self.reader.level1_table(request_ids, width)
        in_level1 = level1 >= 0
        if table0 is not None:
            table0.numpy()[in_level1] = NO_PAGE
        host = self.host_block_table[:num_seqs]
        host.fill_(NO_PAGE)
        host[:, :width] = torch.from_numpy(level1)
        self.block_table[:num_seqs].copy_(host, non_blocking=True)
        num_contexts = metadata.num_contexts
        self.ctx_has_level1 = bool(in_level1[:num_contexts].any())
        self.gen_has_level1 = bool(in_level1[num_contexts:].any())
        self.ctx_key_mapping_fp8 = None
        self.ctx_key_mapping_scale = None
        self.ctx_keys_in_level1 = None
        self._gen_decode_cache = {}
        self._level1_columns_ready = False

    def _ensure_level1_columns(self, metadata: object) -> None:
        if not self._level1_columns_ready:
            self._prepare_level1_columns(metadata, metadata.num_seqs)
            self._level1_columns_ready = True

    def _reads_level1(self, has_level1: bool) -> bool:
        # A captured graph (and its pre-capture warmup/prepare) replays the same kernels for every later batch:
        # always read both levels there so every captured kernel warms up before capture and level1_columns stays fresh.
        return has_level1 or self._is_cuda_graph or torch.cuda.is_current_stream_capturing()

    def needs_gather(self, is_generation: bool) -> bool:
        """Whether this step needs the two-level gather path (False on all-hot eager batches)."""
        return self._reads_level1(self.gen_has_level1 if is_generation else self.ctx_has_level1)

    # ---- attention: the selected rows ---------------------------------------------------------------------------

    def gather_rows(
        self,
        attention: "TrtllmAttention",
        metadata: "DSAtrtllmAttentionMetadata",
        topk_indices: torch.Tensor,
        forward_args: AttentionForwardArgs,
        is_generation: bool,
    ) -> torch.Tensor:
        """The row index attention reads for every selected token, each from the level its block is in: every
        selected token gets an FP8 scratch row."""
        manager = metadata.kv_cache_manager
        metadata._ensure_pool_view_cached()
        pool = metadata._cached_pool_view  # [rows, 1, head_dim] FP8
        local_layer = attention.get_local_layer_idx(metadata)
        tokens_per_block = metadata._cached_tokens_per_block
        page_scale, layer_offset = manager.get_primary_pool_page_index_params(local_layer)
        num_rows, topk = topk_indices.shape
        num_contexts = metadata.num_contexts
        if is_generation:
            requests, table0 = metadata._cached_req_idx_gen, metadata._cached_block_table_gen
            table1, has_level1 = (
                self.block_table[num_contexts : metadata.num_seqs],
                self.gen_has_level1,
            )
            scratch = metadata.nvfp4_mla_fp8_scratch
            compact = metadata.nvfp4_mla_compact_indices
            if scratch is None or compact is None:
                raise RuntimeError(
                    "Cache levels read: the generation scratch rows were not allocated"
                )
            if num_rows > scratch.shape[0] or topk != scratch.shape[1]:
                raise RuntimeError(
                    f"Cache levels read: {num_rows} generation rows of {topk} entries exceed the allocated "
                    f"scratch {tuple(scratch.shape)}"
                )
            compact = compact[:num_rows]
            fused_gather_two_level_gen(
                requests,
                topk_indices,
                tokens_per_block,
                table0,
                page_scale * tokens_per_block,
                layer_offset * tokens_per_block,
                pool,
                table1,
                self.reader.layout.rows_per_page,
                self.reader.layout.row_offsets[local_layer],
                self.reader.pool_bytes(),
                self._decode_table,
                scratch[:num_rows],
                compact,
                0,
                self._reads_level1(has_level1),
                FP8ROPE,
            )
        else:
            requests, table0 = metadata._cached_req_idx_ctx, metadata._cached_block_table_ctx
            table1, has_level1 = self.block_table[:num_contexts], self.ctx_has_level1
            starts = metadata.ctx_kv_indptr[: num_contexts + 1]
            total = metadata.num_ctx_mla_kv_tokens
            # Drop the previous layer's scratch first so the allocator can reuse it.
            metadata.nvfp4_mla_context_fp8_scratch = None
            if _has_sm100_ptx() and total <= topk_indices.numel():
                capacity = max(topk, max(total, 0))
                scratch = torch.empty(
                    (capacity, 1, pool.shape[-1]), dtype=pool.dtype, device=pool.device
                )
                compact = torch.empty(
                    topk_indices.shape, dtype=torch.int32, device=topk_indices.device
                )
                fused_gather_two_level_ctx(
                    requests,
                    topk_indices,
                    starts,
                    total,
                    tokens_per_block,
                    table0,
                    page_scale * tokens_per_block,
                    layer_offset * tokens_per_block,
                    pool,
                    table1,
                    self.reader.layout.rows_per_page,
                    self.reader.layout.row_offsets[local_layer],
                    self.reader.pool_bytes(),
                    scratch,
                    compact,
                    0,
                    self._reads_level1(has_level1),
                    FP8ROPE,
                )
            else:
                rows0, rows1 = self._source_rows(
                    requests,
                    topk_indices,
                    tokens_per_block,
                    (table0, page_scale * tokens_per_block, layer_offset),
                    (table1, self.reader.layout.row_offsets[local_layer]),
                    has_level1,
                )
                compact, scratch = self._fill_selected(
                    rows0,
                    rows1,
                    pool,
                    topk_indices,
                    requests,
                    starts,
                    total,
                    lambda rows: torch.empty(
                        (rows, 1, pool.shape[-1]), dtype=pool.dtype, device=pool.device
                    ),
                )
            metadata.nvfp4_mla_context_fp8_scratch = scratch
        # Static sparse MLA treats the indices as row offsets from this pointer.
        forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
        return compact

    def _decode_level1(self, rows1: torch.Tensor, scratch: torch.Tensor) -> None:
        """Dequantize the records ``rows1`` (``[n, k]``, -1 to skip) into ``scratch`` rows ``[n, k, head_dim]`` with
        main's NVFP4 MLA gather."""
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

    # ---- the gather after top-k, shared by both record formats --------------------------------------------------

    def _source_rows(
        self,
        requests: torch.Tensor,
        indices: torch.Tensor,
        rows_per_block: int,
        level0: tuple,
        level1: tuple,
        has_level1: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The level-0 row and the gpu.lo record of every selected row (``indices`` ``[n, k]``, positions in the
        rows of request ``requests[i]``), -1 where its block is not in that level. ``level0`` is (page table, page
        stride in rows, layer offset in blocks); ``level1`` is (page table, the layer's first record in a page)."""
        convert = torch.ops.trtllm.convert_req_index_to_global
        width = indices.shape[1]
        table0, stride0, offset0 = level0
        # A block that is not in a level has -1 in that level's table, which gives row -1.
        rows0 = convert(requests, table0, indices, rows_per_block, width, stride0, offset0)
        if not self._reads_level1(has_level1):
            return rows0, None
        table1, row_offset = level1
        rows1 = convert(
            requests,
            table1,
            indices,
            rows_per_block,
            width,
            self.reader.layout.rows_per_page,
            row_offset // rows_per_block,
        )
        return rows0, rows1

    def _fill_selected(
        self,
        rows0: torch.Tensor,
        rows1: Optional[torch.Tensor],
        level0: torch.Tensor,
        indices: torch.Tensor,
        requests: torch.Tensor,
        starts: torch.Tensor,
        total: int,
        alloc: Callable[[int], torch.Tensor],
        pad_rows: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill: one scratch row per selected (request, row), shared by the query rows that selected it, in
        (request, row) order. ``starts`` ``[requests + 1]`` are the first row of every request in that order, and
        ``total`` bounds them. Returns the scratch row of every pair (-1 where it reads nothing) and the scratch."""
        device = indices.device
        width = indices.shape[1]
        capacity = max(width, min(total, indices.numel()) + pad_rows)
        scratch = alloc(capacity)
        if total <= 0:
            return torch.full(indices.shape, -1, dtype=torch.int32, device=device), scratch
        num_requests = starts.shape[0] - 1
        starts = starts.to(torch.int64)
        request = requests.long().clamp(0, num_requests - 1)
        position = indices.long()
        lengths = starts[1:] - starts[:-1]
        valid = (position >= 0) & (position < lengths[request].unsqueeze(1))
        valid &= ((requests >= 0) & (requests < num_requests)).unsqueeze(1)
        # Number the selected rows in (request, row) order; when scratch already fits every logical row, skip
        # the flag scatter, prefix-sum scan, and offset gather completely.
        if total <= indices.numel():
            compact = torch.where(
                valid, (starts[request].unsqueeze(1) + position).to(torch.int32), -1
            )
        else:
            packed = torch.where(valid, starts[request].unsqueeze(1) + position, total).view(-1)
            flags = torch.zeros(total + 1, dtype=torch.int32, device=device)
            flags.scatter_(0, packed, 1)
            flags[total] = 0
            offsets = torch.cumsum(flags, 0, dtype=torch.int32) - flags
            compact = torch.where(valid, offsets[packed].view_as(valid), -1)
        # Source row of each scratch row; pairs that share a row carry the same source.
        scratch_row = torch.where(valid, compact, capacity).view(-1).long()
        src0 = torch.full((capacity + 1,), -1, dtype=torch.int32, device=device)
        src0.scatter_(0, scratch_row, rows0.view(-1))
        found = src0 >= 0
        if rows1 is not None:
            src1 = torch.full_like(src0, -1)
            src1.scatter_(0, scratch_row, rows1.view(-1))
            self._decode_level1(src1[:capacity].view(capacity, 1), scratch)
            found |= src1 >= 0
        copy_level0_rows(src0[:capacity], level0.view(torch.uint8), scratch.view(torch.uint8))
        # A pair whose row is in neither level reads nothing.
        return torch.where(found[scratch_row].view_as(valid), compact, -1), scratch

    # ---- indexer: the keys --------------------------------------------------------------------------------------

    def indexer_key_view(
        self, indexer: "Indexer", metadata: "DSAtrtllmAttentionMetadata"
    ) -> torch.Tensor:
        """The layer's indexer keys in the read-in-place level, ``[slots, tokens_per_block, 1, bytes per token]``."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role

        manager = metadata.kv_cache_manager
        local_layer = manager.layer_offsets[indexer.layer_idx]
        return self.reader.buffer_view(
            local_layer,
            str(Role.INDEX_KEY),
            manager.get_layer_bytes_per_token(local_layer, Role.INDEX_KEY),
        )

    def _key_rows_per_block(self, metadata: object) -> int:
        """Key rows the indexer counts per block (the tokens of a block; DeepSeek-V4: its compressed rows)."""
        return self.reader.layout.tokens_per_block

    def _prepare_level1_columns(self, metadata: object, num_seqs: int) -> None:
        """Per KV position of the batch, whether its block is in the read-in-place level (one pass per level)."""
        if not self._reads_level1(self.gen_has_level1):
            return
        rows_per_block = self._key_rows_per_block(metadata)
        if self.level1_columns is None:
            self.level1_columns = metadata.get_empty(
                metadata.cuda_graph_buffers,
                [metadata.max_num_sequences, self.block_table.shape[1] * rows_per_block],
                cache_name="cache_levels_level1_columns",
                dtype=torch.bool,
                capture_graph=metadata.is_cuda_graph,
            )
            self.level1_columns.zero_()
        self.level1_columns[:num_seqs] = (self.block_table[:num_seqs] >= 0).repeat_interleave(
            rows_per_block, dim=1
        )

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
        """Score the generation rows against the keys of both levels."""
        num_generations = metadata.num_generations
        if not self._reads_level1(self.gen_has_level1):
            return run_logits(k_cache, block_table)
        rows_per_block = self._key_rows_per_block(metadata)
        table1 = self.block_table[metadata.num_contexts : metadata.num_seqs]
        kernel_rows = block_table.shape[0]
        row_requests = (
            metadata.row_req_idx_cuda[:kernel_rows] if metadata.is_ragged_verify else None
        )

        def expand_requests(table: torch.Tensor, rows: int) -> torch.Tensor:
            if row_requests is not None:
                # One row per query token, with a different count for each request.
                assert rows == kernel_rows, (rows, kernel_rows)
                return table.index_select(0, row_requests)
            if rows == num_generations:
                return table
            assert rows % num_generations == 0, (rows, num_generations)
            return table.repeat_interleave(rows // num_generations, dim=0)

        cache = self._gen_decode_cache if self._gen_decode_cache is not None else {}
        cache_key = (
            kernel_rows,
            metadata.num_contexts,
            metadata.num_seqs,
            bool(metadata.is_ragged_verify),
            bool(torch.cuda.is_current_stream_capturing()),
        )
        # Single-pass dual-pool fast path (Option B): bit 30 selects pool 1 (gpu.lo), bits [29:0] select slot.
        if run_dual_logits is not None:
            width = block_table.shape[1]
            dual_key = (
                "dual",
                cache_key,
                width,
                block_table.data_ptr(),
                table1.data_ptr(),
            )
            merged_bt = cache.get(dual_key)
            if merged_bt is None:
                if table1.shape[1] >= width:
                    t1_aligned = table1[:, :width]
                else:
                    t1_aligned = torch.full(
                        (table1.shape[0], width), NO_PAGE, dtype=table1.dtype, device=table1.device
                    )
                    t1_aligned[:, : table1.shape[1]] = table1
                expanded_t1 = expand_requests(t1_aligned, kernel_rows)
                hi_slots = block_table.clamp(min=0)
                lo_tagged = expanded_t1.clamp(min=0) | 0x40000000
                merged_bt = torch.where(expanded_t1 >= 0, lo_tagged, hi_slots)
                cache[dual_key] = merged_bt
            return run_dual_logits(k_cache, self.indexer_key_view(indexer, metadata), merged_bt)

        kernel_table1 = cache.get(cache_key)
        if kernel_table1 is None:
            kernel_table1 = expand_requests(table1.clamp(min=0), kernel_rows)
            cache[cache_key] = kernel_table1
        # CuTe DSL scorers write into a shared named arena and require cloning the first pass;
        # DeepGEMM allocates a fresh output tensor per call and can skip the clone.
        level1_logits = run_logits(self.indexer_key_view(indexer, metadata), kernel_table1)
        if getattr(indexer, "use_cute_dsl_paged_mqa_logits", True):
            level1_logits = level1_logits.clone()
        logits = run_logits(k_cache, block_table)
        rows, columns = logits.shape
        mask_key = (cache_key, rows, columns)
        expanded_in_level1 = cache.get(mask_key)
        if expanded_in_level1 is None:
            # Per KV position: whether its block is in the read-in-place level.
            if not torch.cuda.is_current_stream_capturing():
                self._ensure_level1_columns(metadata)
            if self.level1_columns is not None and columns <= self.level1_columns.shape[1]:
                in_level1 = self.level1_columns[metadata.num_contexts : metadata.num_seqs, :columns]
            else:
                block = torch.arange(columns, device=logits.device) // rows_per_block
                in_table = block < table1.shape[1]
                in_level1 = (table1[:, block.clamp(max=table1.shape[1] - 1)] >= 0) & in_table
            expanded_in_level1 = expand_requests(in_level1, rows)
            cache[mask_key] = expanded_in_level1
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
        """Prefill indexer: the flat key positions of the context KV tokens, by level (host or device tensors)."""
        rows_per_block = self._key_rows_per_block(metadata)
        on_device = kv_positions.is_cuda
        table1 = self.block_table if on_device else self.host_block_table
        in_level1 = table1[req_indices, kv_positions // rows_per_block] >= 0
        device = self.block_table.device

        def to_device(mapping: torch.Tensor) -> torch.Tensor:
            if on_device:
                return mapping
            host = torch.empty(mapping.shape, dtype=mapping.dtype, pin_memory=prefer_pinned())
            host.copy_(mapping)
            return host.to(device, non_blocking=True)

        if not bool(in_level1.any()):
            self.ctx_key_mapping_fp8 = None
            self.ctx_key_mapping_scale = None
            self.ctx_keys_in_level1 = None
            return fp8_indices, scale_indices
        minus_one = torch.full_like(fp8_indices, -1)
        level1_fp8, level1_scale = compute_mappings(table1)
        self.ctx_key_mapping_fp8 = to_device(torch.where(in_level1, level1_fp8, minus_one))
        self.ctx_key_mapping_scale = to_device(torch.where(in_level1, level1_scale, minus_one))
        self.ctx_keys_in_level1 = to_device(in_level1)
        return (
            torch.where(in_level1, minus_one, fp8_indices),
            torch.where(in_level1, minus_one, scale_indices),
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
        """Prefill indexer, one pass per level: fill in the keys of the tokens in the read-in-place level."""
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
        merged = torch.where(in_level1, level1_fp8.view(torch.uint8), k_fp8.view(torch.uint8))
        return merged.view(k_fp8.dtype), torch.where(in_level1, level1_scale, k_scale)


class Dsv4CacheLevelsBatch(CacheLevelsBatch):
    """The two-level read state of one DeepSeek-V4 metadata: the compressed rows of a layer, by compression ratio."""

    _cache_name = "dsv4_cache_levels_block_table"

    def gather_rows(
        self,
        attention: "TrtllmAttention",
        metadata: "DeepseekV4TrtllmAttentionMetadata",
        local_indices: torch.Tensor,
        requests: torch.Tensor,
        global_indices: torch.Tensor,
        forward_args: AttentionForwardArgs,
    ) -> torch.Tensor:
        """Give every selected compressed row an FP8 scratch row read from the level its block is in."""
        from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
            DeepseekV4AttentionType,
        )

        manager = metadata.kv_cache_manager
        layout = self.reader.layout
        layer_idx, ratio = attention.layer_idx, attention.compress_ratio
        layer_id = int(manager._layer_attn_to_layer_id[layer_idx, DeepseekV4AttentionType.COMPRESS])
        rows_per_block = layout.rows_per_block[layer_id]
        assert rows_per_block == manager.compressed_block_sizes[layer_idx], (
            rows_per_block,
            layer_idx,
        )
        num_rows, width = local_indices.shape
        assert global_indices.shape[0] == num_rows and global_indices.shape[1] >= width
        local_indices = local_indices.contiguous()
        requests = requests.contiguous()
        level0 = self._level0_rows(manager, layer_idx)
        input_type = forward_args.attention_input_type
        is_generation = input_type == AttentionInputType.generation_only
        has_level1 = (self.gen_has_level1 and input_type != AttentionInputType.context_only) or (
            self.ctx_has_level1 and not is_generation
        )
        if not self._reads_level1(has_level1):
            return global_indices
        # Drop the layer before's scratch first, so the allocator can reuse it (see the NVFP4 path).
        metadata.nvfp4_compress_fp8_scratch = None
        if is_generation:
            scratch = self._generation_scratch(ratio, num_rows * width, local_indices.device)
            fused_gather_two_level_gen(
                requests,
                local_indices,
                rows_per_block,
                metadata.compress_block_tables[ratio],
                rows_per_block,
                0,
                level0,
                self.block_table,
                layout.rows_per_page,
                layout.row_offsets[layer_id],
                self.reader.pool_bytes(),
                self._decode_table,
                scratch,
                global_indices,
                global_indices.shape[1] - width,
                True,
                DSV4_RECORDS,
            )
        else:
            request_count = (
                metadata.num_contexts
                if input_type == AttentionInputType.context_only
                else metadata.num_seqs
            )
            total_raw_kv_tokens = int(metadata.host_total_kv_lens[0].item())
            if request_count != metadata.num_contexts:
                total_raw_kv_tokens += int(metadata.host_total_kv_lens[1].item())
            lengths = metadata.compressed_kv_lens_cuda[ratio][:request_count].to(torch.int64)
            starts = torch.zeros(request_count + 1, dtype=torch.int64, device=lengths.device)
            starts[1:] = torch.cumsum(lengths, 0)
            total = total_raw_kv_tokens // ratio
            # Sum(floor(kv_len / ratio)) <= floor(sum(kv_len) / ratio): host-known upper bound on rows.
            if _has_sm100_ptx() and total <= local_indices.numel():
                capacity = max(width, max(total, 0) + _FMHA_SELECTION_PAD_ROWS)
                scratch = _alloc_dsv4_scratch(capacity, local_indices.device)
                fused_gather_two_level_ctx(
                    requests,
                    local_indices,
                    starts,
                    total,
                    rows_per_block,
                    metadata.compress_block_tables[ratio],
                    rows_per_block,
                    0,
                    level0,
                    self.block_table,
                    layout.rows_per_page,
                    layout.row_offsets[layer_id],
                    self.reader.pool_bytes(),
                    scratch,
                    global_indices,
                    global_indices.shape[1] - width,
                    True,
                    DSV4_RECORDS,
                )
            else:
                rows0, rows1 = self._source_rows(
                    requests,
                    local_indices,
                    rows_per_block,
                    (metadata.compress_block_tables[ratio], rows_per_block, 0),
                    (self.block_table, layout.row_offsets[layer_id]),
                    has_level1,
                )
                compact, scratch = self._fill_selected(
                    rows0,
                    rows1,
                    level0,
                    local_indices,
                    requests,
                    starts,
                    total,
                    lambda rows: _alloc_dsv4_scratch(rows, local_indices.device),
                    _FMHA_SELECTION_PAD_ROWS,
                )
                global_indices[:, -width:] = compact
        metadata.nvfp4_compress_fp8_scratch = scratch
        # Static sparse MLA treats the indices as row offsets from this pointer.
        forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
        return global_indices

    def _decode_level1(self, rows1: torch.Tensor, scratch: torch.Tensor) -> None:
        decode_dsv4_rows(rows1.reshape(-1), self.reader.pool_bytes(), self._decode_table, scratch)

    def _level0_rows(self, manager: object, layer_idx: int) -> torch.Tensor:
        """The layer's level-0 compressed rows as ``[rows, 512]`` uint8, rooted at the layer's own buffer."""
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
            DeepseekV4AttentionType,
        )

        key = ("level0", int(layer_idx))
        view = self.reader.views.get(key)
        if view is None:
            buffer = manager.get_buffers(layer_idx, DeepseekV4AttentionType.COMPRESS)
            if buffer.shape[-1] != DSV4_ROW_DIM or buffer.element_size() != 1:
                raise NotImplementedError(
                    f"Cache levels read needs FP8 compressed rows of {DSV4_ROW_DIM} bytes in level 0, got "
                    f"{tuple(buffer.shape)} {buffer.dtype}"
                )
            view = self.reader.views[key] = buffer.view(torch.uint8).view(-1, DSV4_ROW_DIM)
        return view

    def _generation_scratch(self, ratio: int, rows: int, device: torch.device) -> torch.Tensor:
        """The generation scratch of a compression ratio: kept across steps, so that a step allocates nothing."""
        from tensorrt_llm._torch.attention.backends.sparse.offload import NVFP4_SCRATCH_TAIL_ROWS

        scratches = self.__dict__.setdefault("_generation_scratches", {})
        scratch = scratches.get(ratio)
        if scratch is None or scratch.shape[0] < rows + NVFP4_SCRATCH_TAIL_ROWS:
            scratch = _alloc_dsv4_scratch(rows, device)
            if torch.cuda.is_current_stream_capturing():
                return scratch
            scratches[ratio] = scratch
        return scratch

    # ---- indexer: the keys (hooks of the shared DSA indexer) ----------------------------------------------------

    def indexer_key_view(
        self, indexer: "Indexer", metadata: "DeepseekV4TrtllmAttentionMetadata"
    ) -> torch.Tensor:
        """The layer's indexer keys in the read-in-place level, ``[slots, rows per block, 1, bytes per row]``."""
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

    def _key_rows_per_block(self, metadata: "DeepseekV4TrtllmAttentionMetadata") -> int:
        # The indexer counts in compressed rows: its block holds tokens_per_block // ratio of them.
        return int(metadata._tokens_per_block)
