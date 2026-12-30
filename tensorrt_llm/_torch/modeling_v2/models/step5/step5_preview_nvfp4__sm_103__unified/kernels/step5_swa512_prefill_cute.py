# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure SM103 CuTe DSL Native D=192 Causal Sliding-Window (W=512) Prefill Attention for Step-5.

Eliminates Step-5's 192 -> 256 head-dim zero-padding tax across all 69 SWA-512 layers:
- Native `head_dim = 192` in Q, K, V, SMEM (`24 KB/slot`, 6-stage sKV ring), TMEM (`416/512` cols),
  `tcgen05` `kind::f16` MMAs (`128x64x192` QK + `128x192x64` PV: 25% fewer MMAs than padded 256),
  and direct unpadded `[T, H_q * 192]` BF16 TMA S2G output.
- GQA-16 Row-Tile grouping (`R = 8` consecutive query rows x `G = 16` Q heads = `BLOCK_M = 128`):
  - Works natively for both TP4 (`H_q=16, H_kv=1`) and DEP4 (`H_q=64, H_kv=4`).
  - Reduces causal + SWA-512 triangle waste by 8x vs standard 128-row-per-head FlashAttention
    (union KV span <= `512 + 7 = 519` tokens -> at most 9 `BLOCK_N=64` tiles, 7/9 pure interior).
  - Interior tiles bypass per-element masking and use hardware `LdRed32x32bOp(MAX)`.
  - Boundary tiles mask invalid columns (`k_pos < max(0, q_pos - W + 1)` or `k_pos > q_pos`) to
    `-inf` BEFORE computing `tile_max` for exact IEEE softmax precision even with giant outliers.
- Zero workspace, zero atomic work counter, zero memset launch: static LPT persistent loop
  across SMs -> 1 single kernel launch, 100% CUDA Graph safe.
- Supports:
  - Contiguous KV (`[S_kv, H_kv, 192]`) AND Paged KV cache (`[num_blocks, 2, H_kv, tpb, D]` or
    separate `k_cache`/`v_cache [num_blocks, H_kv, tpb, D]`, with `D = 192` OR `256`, `tpb = 32/64`).
  - Arbitrary `past_len >= 0` (`0, 512, 4096, ...`) for chunked prefill.
  - BF16 KV copies via 16-byte cp.async instructions.
  - Optional fused head-wise sigmoid output gate (`out = attn * sigmoid(gate)`, `gate: [T, H_q]`),
    absorbed into the epilogue as inv = sigmoid(gate) / row_sum.

Profiler naming rule: `Step5Swa512PrefillKernel.kernel.set_name_prefix(...)` uses
`Step5Swa512PrefillKernel.__name__` with `remove_cutlass_symbol=True, keep_mangled_name=False`.
"""

from __future__ import annotations

from typing import Optional

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync
from cutlass.cute.runtime import from_dlpack, make_fake_stream, make_ptr
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.cute_dsl_utils import sm_reserve
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from .step5_elementwise_cute import _dev_anchor

_PDL = get_env_enable_pdl()
BF16 = cutlass.BFloat16
_LOG2_E = 1.4426950408889634
BLOCK_M = 128
BLOCK_N = 64
Q_LEAD = 3


# ==============================================================================
# Inline PTX / NVVM Helpers
# ==============================================================================


@dsl_user_op
def tcgen05_fence_before(*, loc=None, ip=None):
    _nvvm.tcgen05_fence(_nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def tcgen05_fence_after(*, loc=None, ip=None):
    _nvvm.tcgen05_fence(_nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def _ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_bf16_as_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 h; .reg .u32 u; ld.global.u16 h, [$1]; cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _gdc_wait(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.wait;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _gdc_launch(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.launch_dependents;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ==============================================================================
# Native D=192 Causal SWA-512 SM103 tcgen05 Prefill Attention Kernel
# ==============================================================================


class Step5Swa512PrefillKernel:
    """SM103 tcgen05 persistent native head_dim=192 causal sliding-window prefill attention.

    Compile-time specialized on:
      - `group_size`: GQA ratio (16 for Step-5 TP4 & DEP4)
      - `rows_per_tile`: query tokens per tile (`BLOCK_M // group_size = 8`)
      - `head_dim`: native 192 (also supports 256 for ablation)
      - `is_paged`: False (contiguous `[S_kv, H_kv, D]`) or True (paged `[num_blocks, ..., tpb, D]`)
      - `tokens_per_block`: page size when `is_paged=True` (e.g. 32 or 64)
      - `has_gate`: False (ungated) or True (fused head-wise `attn * sigmoid(gate)`)
    """

    def __init__(
        self,
        group_size: int = 16,
        rows_per_tile: int = 8,
        head_dim: int = 192,
        is_paged: bool = False,
        tokens_per_block: int = 32,
        has_gate: bool = False,
        kv_slots: int = 6,
        rescale_threshold: float = 8.0,
        use_pdl: bool = True,
    ):
        assert head_dim in (192, 256)
        assert group_size * rows_per_tile == BLOCK_M
        self.group_size = group_size
        self.rows_per_tile = rows_per_tile
        self.d = head_dim
        self.is_paged = is_paged
        self.tpb = tokens_per_block
        self.has_gate = has_gate
        self.bm = BLOCK_M
        self.bn = BLOCK_N
        self.kv_slots = kv_slots
        self.q_lead = Q_LEAD
        self.tau = rescale_threshold
        self.use_pdl = use_pdl
        self.mma_warp = 4
        self.load_warp0 = 5
        self.threads = 32 * 9  # 4 softmax + 1 mma + 4 load = 288 threads
        self.tmem_o = 0
        self.tmem_s0 = head_dim
        self.tmem_q = head_dim + 128
        self.tmem_cols = 512
        self.chunk_cols = 32

    @cute.jit
    def __call__(
        self,
        _dev_anchor: cute.Tensor,
        q: cute.Pointer,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        block_table_addr: Int64,
        gate_addr: Int64,
        out: cute.Pointer,
        rows: Int32,
        past_len: Int32,
        window_size: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
        num_ctas: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        k_stride_page: Int64,
        k_stride_head: Int64,
        k_stride_token: Int64,
        v_stride_page: Int64,
        v_stride_head: Int64,
        v_stride_token: Int64,
        gate_stride_row_bytes: Int64,
        gate_stride_head_bytes: Int64,
        out_stride_row: Int32,
        out_stride_head: Int32,
        scale_log2: Float32,
        stream: cuda_drv.CUstream,
    ):
        def qk():
            return sm100_utils.make_trivial_tiled_mma(
                BF16,
                BF16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (self.bm, self.bn),
                tcgen05.OperandSource.TMEM,
            )

        def pv():
            return sm100_utils.make_trivial_tiled_mma(
                BF16,
                BF16,
                OperandMajorMode.K,
                OperandMajorMode.MN,
                Float32,
                tcgen05.CtaGroup.ONE,
                (self.bm, self.d),
                tcgen05.OperandSource.TMEM,
            )

        qk_mma, qk_mma_acc, pv_mma, pv_mma_acc = qk(), qk(), pv(), pv()
        q_layout = sm100_utils.make_smem_layout_a(qk_mma, (self.bm, self.bn, self.d), BF16, 1)
        k_layout = sm100_utils.make_smem_layout_b(
            qk_mma, (self.bm, self.bn, self.d), BF16, self.kv_slots
        )
        v_layout = sm100_utils.make_smem_layout_b(
            pv_mma, (self.bm, self.d, self.bn), BF16, self.kv_slots
        )
        p_layout = sm100_utils.make_smem_layout_a(pv_mma, (self.bm, self.d, self.bn), BF16, 1)

        @cute.struct
        class SharedStorage:
            q_full: cute.struct.MemRange[Int64, 1]
            kv_full: cute.struct.MemRange[Int64, self.kv_slots]
            kv_empty: cute.struct.MemRange[Int64, self.kv_slots]
            s_full: cute.struct.MemRange[Int64, 2]
            p_full: cute.struct.MemRange[Int64, 2]
            o_full: cute.struct.MemRange[Int64, 1]
            o_final: cute.struct.MemRange[Int64, 1]
            qs_full: cute.struct.MemRange[Int64, 1]
            qs_empty: cute.struct.MemRange[Int64, 1]
            tmem_holding: Int32
            sKV: cute.struct.Align[cute.struct.MemRange[BF16, cute.cosize(k_layout)], 1024]
            sQ: cute.struct.Align[
                cute.struct.MemRange[BF16, self.group_size * self.rows_per_tile * self.d], 1024
            ]

        self.shared_storage = SharedStorage

        G = self.group_size
        R = self.rows_per_tile
        o_box = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, G, R), stride=(1, 64, 64 * G))
        )
        mO = cute.make_tensor(
            out,
            cute.make_layout(
                (self.d, num_kv_heads * G, rows), stride=(1, out_stride_head, out_stride_row)
            ),
        )
        tma_atom_o, tma_tensor_o = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mO, o_box, (64, G, R)
        )

        self.kernel(
            qk_mma,
            qk_mma_acc,
            pv_mma,
            pv_mma_acc,
            q_layout,
            k_layout,
            v_layout,
            p_layout,
            tma_atom_o,
            tma_tensor_o,
            q,
            k_ptr,
            v_ptr,
            block_table_addr,
            gate_addr,
            rows,
            past_len,
            window_size,
            num_groups,
            num_kv_heads,
            q_stride_row,
            q_stride_head,
            k_stride_page,
            k_stride_head,
            k_stride_token,
            v_stride_page,
            v_stride_head,
            v_stride_token,
            gate_stride_row_bytes,
            gate_stride_head_bytes,
            scale_log2,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        qk_mma: cute.TiledMma,
        qk_mma_acc: cute.TiledMma,
        pv_mma: cute.TiledMma,
        pv_mma_acc: cute.TiledMma,
        q_layout: cute.ComposedLayout,
        k_layout: cute.ComposedLayout,
        v_layout: cute.ComposedLayout,
        p_layout: cute.ComposedLayout,
        tma_atom_o: cute.CopyAtom,
        tma_tensor_o: cute.Tensor,
        q: cute.Pointer,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        block_table_addr: Int64,
        gate_addr: Int64,
        rows: Int32,
        past_len: Int32,
        window_size: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        k_stride_page: Int64,
        k_stride_head: Int64,
        k_stride_token: Int64,
        v_stride_page: Int64,
        v_stride_head: Int64,
        v_stride_token: Int64,
        gate_stride_row_bytes: Int64,
        gate_stride_head_bytes: Int64,
        scale_log2: Float32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        qk_mma.set(tcgen05.Field.ACCUMULATE, False)
        qk_mma_acc.set(tcgen05.Field.ACCUMULATE, True)
        pv_mma.set(tcgen05.Field.ACCUMULATE, False)
        pv_mma_acc.set(tcgen05.Field.ACCUMULATE, True)

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        q_full = storage.q_full.data_ptr()
        kv_full = storage.kv_full.data_ptr()
        kv_empty = storage.kv_empty.data_ptr()
        s_full = storage.s_full.data_ptr()
        p_full = storage.p_full.data_ptr()
        o_full = storage.o_full.data_ptr()
        o_final = storage.o_final.data_ptr()
        qs_full = storage.qs_full.data_ptr()
        qs_empty = storage.qs_empty.data_ptr()

        if tidx == 0:
            cute.arch.mbarrier_init(q_full, 128)
            for i in cutlass.range_constexpr(self.kv_slots):
                cute.arch.mbarrier_init(kv_full + i, 128)
                cute.arch.mbarrier_init(kv_empty + i, 1)
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(s_full + i, 1)
                cute.arch.mbarrier_init(p_full + i, 128)
            cute.arch.mbarrier_init(o_full, 1)
            cute.arch.mbarrier_init(o_final, 1)
            cute.arch.mbarrier_init(qs_full, 128)
            cute.arch.mbarrier_init(qs_empty, 1)
        cute.arch.mbarrier_init_fence()

        tmem_users = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 5)
        if warp_idx == self.mma_warp:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding.ptr)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.sync_threads()

        _gdc_wait()

        qk_thr = qk_mma.get_slice(0)
        pv_thr = pv_mma.get_slice(0)
        sK = storage.sKV.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sV = cute.make_tensor(cute.recast_ptr(sK.iterator, v_layout.inner), v_layout.outer)
        sQ = storage.sQ.data_ptr()
        sO = storage.sQ.get_tensor(
            cute.make_layout(
                (64, self.group_size, self.rows_per_tile, self.d // 64),
                stride=(1, 64, 64 * self.group_size, 64 * self.group_size * self.rows_per_tile),
            ),
            swizzle=cute.make_swizzle(3, 4, 3),
        )

        num_items = num_groups * num_kv_heads

        if warp_idx >= self.load_warp0:
            self.load_role(
                tidx - 32 * self.load_warp0,
                bidx,
                gdx,
                num_items,
                sK,
                sQ,
                q,
                k_ptr,
                v_ptr,
                block_table_addr,
                rows,
                past_len,
                window_size,
                num_groups,
                num_kv_heads,
                q_stride_row,
                q_stride_head,
                k_stride_page,
                k_stride_head,
                k_stride_token,
                v_stride_page,
                v_stride_head,
                v_stride_token,
                kv_full,
                kv_empty,
                qs_full,
                qs_empty,
            )
        else:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(
                Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding.ptr
            )
            if warp_idx == self.mma_warp:
                self.mma_role(
                    bidx,
                    gdx,
                    num_items,
                    qk_mma,
                    qk_mma_acc,
                    pv_mma,
                    pv_mma_acc,
                    qk_thr,
                    pv_thr,
                    q_layout,
                    p_layout,
                    sK,
                    sV,
                    tmem_ptr,
                    rows,
                    past_len,
                    window_size,
                    num_groups,
                    num_kv_heads,
                    q_full,
                    kv_full,
                    kv_empty,
                    s_full,
                    p_full,
                    o_full,
                    o_final,
                )
            else:
                self.softmax_role(
                    bidx,
                    gdx,
                    num_items,
                    qk_thr,
                    pv_thr,
                    tmem_ptr,
                    tidx,
                    rows,
                    past_len,
                    window_size,
                    num_groups,
                    num_kv_heads,
                    gate_addr,
                    gate_stride_row_bytes,
                    gate_stride_head_bytes,
                    scale_log2,
                    q_full,
                    s_full,
                    p_full,
                    o_full,
                    o_final,
                    qs_full,
                    qs_empty,
                    sQ,
                    sO,
                    tma_atom_o,
                    tma_tensor_o,
                )
            tmem_users.arrive_and_wait()
            if warp_idx == self.mma_warp:
                cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)
        _gdc_launch()

    @cute.jit
    def decode_item(
        self,
        item: Int32,
        rows: Int32,
        past_len: Int32,
        window_size: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
    ):
        """Static LPT mapping: longest causal windows first, grouping adjacent rows per kv_head."""
        R = self.rows_per_tile
        g_rev = item // num_kv_heads
        kv_head = item - g_rev * num_kv_heads
        group = num_groups - Int32(1) - g_rev
        row0 = group * R
        q0 = past_len + row0
        q_last = past_len + cutlass.min(row0 + R, rows) - Int32(1)
        kv_start = cutlass.max(Int32(0), q0 - (window_size - Int32(1)))
        kv_end = q_last + Int32(1)
        tiles = (kv_end - kv_start + (self.bn - 1)) // self.bn
        k_lo_max = cutlass.max(Int32(0), q_last - (window_size - Int32(1)))
        return group, kv_head, kv_start, kv_end, tiles, k_lo_max, q0

    @cute.jit
    def advance(self, ring: Int32, ring_phase: Int32):
        ring = ring + 1
        if ring == self.kv_slots:
            ring = Int32(0)
            ring_phase = ring_phase ^ 1
        return ring, ring_phase

    @cute.jit
    def box_offset(self, m, c):
        return (
            (c // 8) * (64 * self.group_size * self.rows_per_tile)
            + m * 64
            + (((c % 8) ^ (m % 8)) * 8)
        )

    @cute.jit
    def issue_q(
        self,
        lt: Int32,
        group: Int32,
        kv_head: Int32,
        rows: Int32,
        q: cute.Pointer,
        q_stride_row: Int32,
        q_stride_head: Int32,
        sQ: cute.Pointer,
    ):
        G = self.group_size
        R = self.rows_per_tile
        D = self.d
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
        )
        per_row = G * (D // 8)
        total = R * per_row
        for it in cutlass.range_constexpr((total + 127) // 128):
            x = lt + 128 * it
            local_row = x // per_row
            rem = x - local_row * per_row
            head = rem // (D // 8)
            c = rem - head * (D // 8)
            row = group * R + local_row
            if x < total and row < rows:
                m = local_row * G + head
                src = cute.make_tensor(
                    q
                    + cute.assume(
                        Int64(row) * q_stride_row
                        + Int64(kv_head * G + head) * q_stride_head
                        + c * 8,
                        divby=8,
                    ),
                    cute.make_layout((8,)),
                )
                dst = cute.make_tensor(
                    sQ + cute.assume(self.box_offset(m, c), divby=8), cute.make_layout((8,))
                )
                cute.copy(atom, src, dst)

    @cute.jit
    def issue_tile_bf16(
        self,
        atom,
        src_base: cute.Pointer,
        bases,
        sKV_c,
        ring: Int32,
        chunk: Int32,
        first_token: Int32,
    ):
        for t in cutlass.range_constexpr(4):
            n = first_token + 4 * t
            for b in cutlass.range_constexpr(self.d // 64):
                offset = cute.assume(bases[t] + Int64(b * 64 + chunk * 8), divby=8)
                src = cute.make_tensor(src_base + offset, cute.make_layout((8,)))
                dst = sKV_c[(None, (chunk, b), n, ring)]
                cute.copy(atom, src, dst)

    @cute.jit
    def load_role(
        self,
        lt: Int32,
        bidx: Int32,
        gdx: Int32,
        num_items: Int32,
        sK,
        sQ: cute.Pointer,
        q: cute.Pointer,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        block_table_addr: Int64,
        rows: Int32,
        past_len: Int32,
        window_size: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
        q_stride_row: Int32,
        q_stride_head: Int32,
        k_stride_page: Int64,
        k_stride_head: Int64,
        k_stride_token: Int64,
        v_stride_page: Int64,
        v_stride_head: Int64,
        v_stride_token: Int64,
        kv_full,
        kv_empty,
        qs_full,
        qs_empty,
    ):
        D = self.d
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
        )
        chunk = lt % 8
        sKV_c = cute.make_tensor(
            sK.iterator,
            cute.make_layout(
                (8, (8, D // 64), self.bn, self.kv_slots),
                stride=(1, (8, self.bn * 64), 64, self.bn * D),
            ),
        )
        first_token = 16 * (lt // 32) + (lt % 32) // 8
        ring = Int32(0)
        ring_phase = Int32(1)
        qs_phase = Int32(1)
        q_ready = Int32(0)
        item = bidx
        while item < num_items:
            group, kv_head, kv_start, kv_end, tiles, _, _ = self.decode_item(
                item, rows, past_len, window_size, num_groups, num_kv_heads
            )
            nitem = item + gdx
            has_next = nitem < num_items
            ngroup = Int32(0)
            nhead = Int32(0)
            if has_next:
                ngroup, nhead, _, _, _, _, _ = self.decode_item(
                    nitem, rows, past_len, window_size, num_groups, num_kv_heads
                )

            if q_ready == 0:
                cute.arch.mbarrier_wait(qs_empty, qs_phase)
                qs_phase = qs_phase ^ 1
                self.issue_q(lt, group, kv_head, rows, q, q_stride_row, q_stride_head, sQ)
                cute.arch.cp_async_mbarrier_arrive_noinc(qs_full)
            q_ready = Int32(0)
            q_at = cutlass.max(tiles - self.q_lead, Int32(0))

            k_cur = cute.make_rmem_tensor((4,), Int64)
            v_cur = cute.make_rmem_tensor((4,), Int64)
            v_prev = cute.make_rmem_tensor((4,), Int64)
            k_h_off = Int64(kv_head) * k_stride_head
            v_h_off = Int64(kv_head) * v_stride_head

            for j in cutlass.range(0, tiles, 1, unroll=1):
                k_base = kv_start + j * self.bn
                for t in cutlass.range_constexpr(4):
                    tok_idx = cutlass.min(k_base + first_token + 4 * t, kv_end - Int32(1))
                    if cutlass.const_expr(self.is_paged):
                        blk_i = tok_idx // self.tpb
                        blk_t = tok_idx - blk_i * self.tpb
                        phys = _ldg_i32(block_table_addr + Int64(blk_i) * Int64(4))
                        k_cur[t] = (
                            Int64(phys) * k_stride_page + k_h_off + Int64(blk_t) * k_stride_token
                        )
                        v_cur[t] = (
                            Int64(phys) * v_stride_page + v_h_off + Int64(blk_t) * v_stride_token
                        )
                    else:
                        k_cur[t] = k_h_off + Int64(tok_idx) * k_stride_token
                        v_cur[t] = v_h_off + Int64(tok_idx) * v_stride_token

                # K(j)
                cute.arch.mbarrier_wait(kv_empty + ring, ring_phase)
                self.issue_tile_bf16(atom, k_ptr, k_cur, sKV_c, ring, chunk, first_token)
                cute.arch.cp_async_mbarrier_arrive_noinc(kv_full + ring)
                ring, ring_phase = self.advance(ring, ring_phase)

                # V(j-1)
                if j > 0:
                    cute.arch.mbarrier_wait(kv_empty + ring, ring_phase)
                    self.issue_tile_bf16(atom, v_ptr, v_prev, sKV_c, ring, chunk, first_token)
                    cute.arch.cp_async_mbarrier_arrive_noinc(kv_full + ring)
                    ring, ring_phase = self.advance(ring, ring_phase)
                for t in cutlass.range_constexpr(4):
                    v_prev[t] = v_cur[t]

                # Prefetch Q for next item
                if j == q_at and has_next:
                    cute.arch.mbarrier_wait(qs_empty, qs_phase)
                    qs_phase = qs_phase ^ 1
                    self.issue_q(lt, ngroup, nhead, rows, q, q_stride_row, q_stride_head, sQ)
                    cute.arch.cp_async_mbarrier_arrive_noinc(qs_full)
                    q_ready = Int32(1)

            # Final V(tiles - 1)
            cute.arch.mbarrier_wait(kv_empty + ring, ring_phase)
            self.issue_tile_bf16(atom, v_ptr, v_prev, sKV_c, ring, chunk, first_token)
            cute.arch.cp_async_mbarrier_arrive_noinc(kv_full + ring)
            ring, ring_phase = self.advance(ring, ring_phase)
            item = nitem

        for _ in cutlass.range_constexpr(self.kv_slots):
            cute.arch.mbarrier_wait(kv_empty + ring, ring_phase)
            ring, ring_phase = self.advance(ring, ring_phase)

    @cute.jit
    def gemm_qk(self, first: cute.TiledMma, rest: cute.TiledMma, tSrQ, tSrK, tStS):
        for kb in cutlass.range_constexpr(cute.size(tSrQ, mode=[2])):
            if cutlass.const_expr(kb == 0):
                cute.gemm(first, tStS, tSrQ[None, None, kb], tSrK[None, None, kb], tStS)
            else:
                cute.gemm(rest, tStS, tSrQ[None, None, kb], tSrK[None, None, kb], tStS)

    @cute.jit
    def gemm_pv(self, first: cute.TiledMma, rest: cute.TiledMma, tOrP, tOrV, tOtO):
        for kb in cutlass.range_constexpr(cute.size(tOrP, mode=[2])):
            if cutlass.const_expr(kb == 0):
                cute.gemm(first, tOtO, tOrP[None, None, kb], tOrV[None, None, kb], tOtO)
            else:
                cute.gemm(rest, tOtO, tOrP[None, None, kb], tOrV[None, None, kb], tOtO)

    @cute.jit
    def mma_role(
        self,
        bidx: Int32,
        gdx: Int32,
        num_items: Int32,
        qk_mma: cute.TiledMma,
        qk_mma_acc: cute.TiledMma,
        pv_mma: cute.TiledMma,
        pv_mma_acc: cute.TiledMma,
        qk_thr,
        pv_thr,
        q_layout,
        p_layout,
        sK,
        sV,
        tmem_ptr,
        rows: Int32,
        past_len: Int32,
        window_size: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
        q_full,
        kv_full,
        kv_empty,
        s_full,
        p_full,
        o_full,
        o_final,
    ):
        tQ = cute.make_tensor(tmem_ptr + self.tmem_q, q_layout.outer)
        tSrQ = qk_thr.make_fragment_A(tQ)[None, None, None, 0]
        tSrQ = cute.make_tensor(cute.recast_ptr(tmem_ptr + self.tmem_q, dtype=BF16), tSrQ.layout)
        tSrK = qk_thr.make_fragment_B(sK)
        tOrV = pv_thr.make_fragment_B(sV)
        tStS = qk_thr.make_fragment_C(qk_thr.partition_shape_C((self.bm, self.bn)))
        tOtO_f = pv_thr.make_fragment_C(pv_thr.partition_shape_C((self.bm, self.d)))
        tOtO = cute.make_tensor(tmem_ptr + self.tmem_o, tOtO_f.layout)
        tP = cute.make_tensor(tmem_ptr + self.tmem_s0, p_layout.outer)
        tOrP = pv_thr.make_fragment_A(tP)[None, None, None, 0]

        g = Int32(0)
        nq = Int32(0)
        ring = Int32(0)
        ring_phase = Int32(0)
        item = bidx
        while item < num_items:
            _, _, _, _, tiles, _, _ = self.decode_item(
                item, rows, past_len, window_size, num_groups, num_kv_heads
            )
            cute.arch.mbarrier_wait(q_full, nq % 2)
            tcgen05_fence_after()
            buf0 = g % 2
            cute.arch.mbarrier_wait(kv_full + ring, ring_phase)
            self.gemm_qk(
                qk_mma,
                qk_mma_acc,
                tSrQ,
                tSrK[None, None, None, ring],
                cute.make_tensor(tmem_ptr + (self.tmem_s0 + buf0 * self.bn), tStS.layout),
            )
            with cute.arch.elect_one():
                tcgen05.commit(s_full + buf0)
                tcgen05.commit(kv_empty + ring)
            ring, ring_phase = self.advance(ring, ring_phase)

            for j in cutlass.range(1, tiles + 1, 1, unroll=1):
                t = g + j
                if j < tiles:
                    buf = t % 2
                    cute.arch.mbarrier_wait(kv_full + ring, ring_phase)
                    self.gemm_qk(
                        qk_mma,
                        qk_mma_acc,
                        tSrQ,
                        tSrK[None, None, None, ring],
                        cute.make_tensor(tmem_ptr + (self.tmem_s0 + buf * self.bn), tStS.layout),
                    )
                    with cute.arch.elect_one():
                        tcgen05.commit(s_full + buf)
                        tcgen05.commit(kv_empty + ring)
                    ring, ring_phase = self.advance(ring, ring_phase)
                prev = t - 1
                pbuf = prev % 2
                cute.arch.mbarrier_wait(kv_full + ring, ring_phase)
                cute.arch.mbarrier_wait(p_full + pbuf, (prev // 2) % 2)
                tcgen05_fence_after()
                tOrP_b = cute.make_tensor(
                    cute.recast_ptr(
                        tmem_ptr + (self.tmem_s0 + pbuf * self.bn), dtype=tOrP.element_type
                    ),
                    tOrP.layout,
                )
                if j == 1:
                    self.gemm_pv(pv_mma, pv_mma_acc, tOrP_b, tOrV[None, None, None, ring], tOtO)
                else:
                    self.gemm_pv(pv_mma_acc, pv_mma_acc, tOrP_b, tOrV[None, None, None, ring], tOtO)
                with cute.arch.elect_one():
                    tcgen05.commit(kv_empty + ring)
                    tcgen05.commit(o_full)
                ring, ring_phase = self.advance(ring, ring_phase)

            with cute.arch.elect_one():
                tcgen05.commit(o_final)
            g = g + tiles
            nq = nq + 1
            item = item + gdx

    @cute.jit
    def copy_q(self, m: Int32, live, sQ: cute.Pointer, store_p, tPtP0, tPcP, p_cols: int, q_full):
        D = self.d
        for c in cutlass.range_constexpr(D // (2 * p_cols)):
            rQ = cute.make_rmem_tensor(tPcP.shape, Float32)
            rQ16 = cute.make_tensor(
                cute.recast_ptr(rQ.iterator, dtype=BF16), cute.make_layout((2 * p_cols,))
            )
            if live:
                for i in cutlass.range_constexpr(2 * p_cols // 8):
                    cidx = c * (2 * p_cols // 8) + i
                    off = cute.assume(self.box_offset(m, cidx), divby=8)
                    cute.autovec_copy(
                        cute.make_tensor(sQ + off, cute.make_layout((8,))),
                        cute.make_tensor(rQ16.iterator + i * 8, cute.make_layout((8,))),
                    )
            else:
                rQ.fill(0.0)
            cute.copy(
                store_p,
                rQ,
                cute.make_tensor(
                    tPtP0.iterator + (self.tmem_q - self.tmem_s0 + c * p_cols), tPtP0.layout
                ),
            )
        cute.arch.fence_view_async_tmem_store()
        tcgen05_fence_before()
        cute.arch.mbarrier_arrive(q_full)

    @cute.jit
    def softmax_role(
        self,
        bidx: Int32,
        gdx: Int32,
        num_items: Int32,
        qk_thr,
        pv_thr,
        tmem_ptr,
        st: Int32,
        rows: Int32,
        past_len: Int32,
        window_size: Int32,
        num_groups: Int32,
        num_kv_heads: Int32,
        gate_addr: Int64,
        gate_stride_row_bytes: Int64,
        gate_stride_head_bytes: Int64,
        scale_log2: Float32,
        q_full,
        s_full,
        p_full,
        o_full,
        o_final,
        qs_full,
        qs_empty,
        sQ: cute.Pointer,
        sO,
        tma_atom_o,
        tma_tensor_o,
    ):
        G = self.group_size
        R = self.rows_per_tile
        tStS = qk_thr.make_fragment_C(qk_thr.partition_shape_C((self.bm, self.bn)))
        tStS0 = cute.make_tensor(tmem_ptr + self.tmem_s0, tStS.layout)
        tOtO_f = pv_thr.make_fragment_C(pv_thr.partition_shape_C((self.bm, self.d)))
        tOtO = cute.make_tensor(tmem_ptr + self.tmem_o, tOtO_f.layout)
        softmax_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)

        cS = cute.make_identity_tensor((self.bm, self.bn))
        tScS = qk_thr.partition_C(cS)
        load_s = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(
                    tcgen05.copy.Repetition(32), redOp=tcgen05.TmemLoadRedOp.MAX
                ),
                Float32,
            ),
            tStS0,
        )
        thr_load_s = load_s.get_slice(st)
        tLtS0 = thr_load_s.partition_S(tStS0)
        tLcS = thr_load_s.partition_D(tScS)
        p_cols = self.bn // 2
        tStP_layout = cute.composition(tStS0.layout, cute.make_layout((self.bm, p_cols)))
        tStP0 = cute.make_tensor(tStS0.iterator, tStP_layout)
        tScP = cute.make_tensor(
            tScS.iterator, cute.composition(tScS.layout, cute.make_layout((self.bm, p_cols)))
        )
        store_p = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(p_cols)), Float32),
            tStP0,
        )
        thr_store_p = store_p.get_slice(st)
        tPtP0 = thr_store_p.partition_D(tStP0)
        tPcP = thr_store_p.partition_S(tScP)

        cO = cute.make_identity_tensor((self.bm, self.d))
        tOcO = pv_thr.partition_C(cO)
        tOtO_c = cute.make_tensor(
            tOtO.iterator,
            cute.composition(tOtO.layout, cute.make_layout((self.bm, self.chunk_cols))),
        )
        tOcO_c = cute.make_tensor(
            tOcO.iterator,
            cute.composition(tOcO.layout, cute.make_layout((self.bm, self.chunk_cols))),
        )
        load_o = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.chunk_cols)), Float32
            ),
            tOtO_c,
        )
        store_o = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(self.chunk_cols)), Float32
            ),
            tOtO_c,
        )
        thr_load_o = load_o.get_slice(st)
        thr_store_o = store_o.get_slice(st)
        tLtO = thr_load_o.partition_S(tOtO_c)
        tLcO = thr_load_o.partition_D(tOcO_c)
        tStO = thr_store_o.partition_D(tOtO_c)
        n_chunks = self.d // self.chunk_cols

        gO = cute.flat_divide(tma_tensor_o, (64, G, R))
        tOsO, tOgO = cpasync.tma_partition(
            tma_atom_o,
            0,
            cute.make_layout(1),
            cute.group_modes(sO, 0, 3),
            cute.group_modes(gO, 0, 3),
        )

        m = st
        local_row = m // G
        head = m % G
        tau = Float32(self.tau)
        g = Int32(0)
        nq = Int32(0)
        qs_phase = Int32(0)
        q_ready = Int32(0)
        store_pending = Int32(0)
        item = bidx
        while item < num_items:
            group, kv_head, kv_start, kv_end, tiles, k_lo_max, q_pos_min = self.decode_item(
                item, rows, past_len, window_size, num_groups, num_kv_heads
            )
            row = group * R + local_row
            live = row < rows
            q_pos = past_len + row
            k_lo = cutlass.max(Int32(0), q_pos - (window_size - Int32(1)))

            if q_ready == 0:
                cute.arch.mbarrier_wait(qs_full, qs_phase)
                qs_phase = qs_phase ^ 1
                self.copy_q(m, live, sQ, store_p, tPtP0, tPcP, p_cols, q_full)
                if st < 32:
                    softmax_bar.arrive_and_wait()
                    if st == 0:
                        cute.arch.mbarrier_arrive(qs_empty)
                else:
                    softmax_bar.arrive()
            q_ready = Int32(0)

            row_max = -Float32.inf
            row_sum = Float32(0.0)
            for j in cutlass.range(0, tiles, 1, unroll=1):
                t = g + j
                buf = t % 2
                k_base = kv_start + j * self.bn
                is_interior = (k_base >= k_lo_max) and (k_base + (self.bn - 1) <= q_pos_min)

                cute.arch.mbarrier_wait(s_full + buf, (t // 2) % 2)
                tcgen05_fence_after()
                rS = cute.make_rmem_tensor(tLcS.shape, Float32)
                n_ld = cute.size(rS, mode=[1])
                rMax = cute.make_rmem_tensor(cute.make_layout((1, n_ld)), Float32)
                tLtS_b = cute.make_tensor(tLtS0.iterator + buf * self.bn, tLtS0.layout)
                for c in cutlass.range_constexpr(n_ld):
                    cute.copy_atom_call(
                        load_s, tLtS_b[None, c, 0, 0], (rS[None, c, 0, 0], rMax[None, c])
                    )
                cute.arch.fence_view_async_tmem_load()

                tile_max = -Float32.inf
                if is_interior:
                    # Fast path: all 64 columns are valid for every live row in this tile!
                    tile_max = rMax[0]
                    for c in cutlass.range_constexpr(1, n_ld):
                        tile_max = cute.arch.fmax(tile_max, rMax[c])
                else:
                    # Boundary tile: compute exact masked max BEFORE rescaling
                    rel_lo = k_lo - k_base
                    rel_hi = q_pos - k_base
                    if live:
                        for i in cutlass.range_constexpr(self.bn):
                            if i >= rel_lo and i <= rel_hi:
                                tile_max = cute.arch.fmax(tile_max, rS[i])

                new_max = cute.arch.fmax(row_max, tile_max)
                use_max = row_max
                factor = Float32(1.0)
                if row_max == -Float32.inf:
                    use_max = new_max
                elif (new_max - row_max) * scale_log2 > tau:
                    use_max = new_max
                    factor = cute.math.exp2((row_max - new_max) * scale_log2, fastmath=True)

                need = factor != Float32(1.0)
                if cute.arch.vote_any_sync(need):
                    cute.arch.mbarrier_wait(o_full, (t - 1) % 2)
                    tcgen05_fence_after()
                    for c in cutlass.range_constexpr(n_chunks):
                        rO = cute.make_rmem_tensor(tLcO.shape, Float32)
                        cute.copy(
                            load_o,
                            cute.make_tensor(tLtO.iterator + c * self.chunk_cols, tLtO.layout),
                            rO,
                        )
                        for i in cutlass.range_constexpr(cute.size(rO)):
                            rO[i] = rO[i] * factor
                        cute.copy(
                            store_o,
                            rO,
                            cute.make_tensor(tStO.iterator + c * self.chunk_cols, tStO.layout),
                        )
                    cute.arch.fence_view_async_tmem_store()

                row_max = use_max
                neg = -use_max * scale_log2
                rP = cute.make_rmem_tensor(tPcP.shape, Float32)
                rP16 = cute.make_tensor(cute.recast_ptr(rP.iterator, dtype=BF16), rS.layout)
                acc0 = (Float32(0.0), Float32(0.0))
                acc1 = (Float32(0.0), Float32(0.0))
                if is_interior:
                    for i in cutlass.range_constexpr(0, self.bn, 4):
                        e = cute.make_rmem_tensor((4,), Float32)
                        e[0], e[1] = cute.arch.fma_packed_f32x2(
                            (rS[i], rS[i + 1]), (scale_log2, scale_log2), (neg, neg)
                        )
                        e[2], e[3] = cute.arch.fma_packed_f32x2(
                            (rS[i + 2], rS[i + 3]), (scale_log2, scale_log2), (neg, neg)
                        )
                        for u in cutlass.range_constexpr(4):
                            rS[i + u] = (
                                cute.math.exp2(e[u], fastmath=True) if live else Float32(0.0)
                            )
                        acc0 = cute.arch.add_packed_f32x2(acc0, (rS[i], rS[i + 1]))
                        acc1 = cute.arch.add_packed_f32x2(acc1, (rS[i + 2], rS[i + 3]))
                else:
                    rel_lo = k_lo - k_base
                    rel_hi = q_pos - k_base
                    for i in cutlass.range_constexpr(0, self.bn, 4):
                        e = cute.make_rmem_tensor((4,), Float32)
                        e[0], e[1] = cute.arch.fma_packed_f32x2(
                            (rS[i], rS[i + 1]), (scale_log2, scale_log2), (neg, neg)
                        )
                        e[2], e[3] = cute.arch.fma_packed_f32x2(
                            (rS[i + 2], rS[i + 3]), (scale_log2, scale_log2), (neg, neg)
                        )
                        for u in cutlass.range_constexpr(4):
                            col = i + u
                            ok = live and (col >= rel_lo) and (col <= rel_hi)
                            rS[col] = cute.math.exp2(e[u], fastmath=True) if ok else Float32(0.0)
                        acc0 = cute.arch.add_packed_f32x2(acc0, (rS[i], rS[i + 1]))
                        acc1 = cute.arch.add_packed_f32x2(acc1, (rS[i + 2], rS[i + 3]))

                row_sum = row_sum * factor + ((acc0[0] + acc0[1]) + (acc1[0] + acc1[1]))
                rP16.store(rS.load().to(BF16))
                cute.copy(
                    store_p, rP, cute.make_tensor(tPtP0.iterator + buf * self.bn, tPtP0.layout)
                )
                cute.arch.fence_view_async_tmem_store()
                tcgen05_fence_before()
                cute.arch.mbarrier_arrive(p_full + buf)
                if j == 0 and store_pending != 0:
                    if st == 0:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        cute.arch.mbarrier_arrive(qs_empty)
                    store_pending = Int32(0)

            nitem = item + gdx
            has_next = nitem < num_items
            if has_next:
                ngroup, _, _, _, _, _, _ = self.decode_item(
                    nitem, rows, past_len, window_size, num_groups, num_kv_heads
                )
                nrow = ngroup * R + local_row
                nlive = nrow < rows
                cute.arch.mbarrier_wait(qs_full, qs_phase)
                qs_phase = qs_phase ^ 1
                self.copy_q(m, nlive, sQ, store_p, tPtP0, tPcP, p_cols, q_full)
                q_ready = Int32(1)
            else:
                softmax_bar.arrive_and_wait()

            cute.arch.mbarrier_wait(o_final, nq % 2)
            tcgen05_fence_after()

            inv = Float32(0.0)
            if live and row_sum > Float32(0.0):
                inv = Float32(1.0) / row_sum
                if cutlass.const_expr(self.has_gate):
                    g_val = _ldg_bf16_as_f32(
                        gate_addr
                        + Int64(row) * gate_stride_row_bytes
                        + Int64(kv_head * G + head) * gate_stride_head_bytes
                    )
                    sig = Float32(1.0) / (
                        Float32(1.0) + cute.math.exp2(-g_val * Float32(_LOG2_E), fastmath=False)
                    )
                    inv = inv * sig

            for c in cutlass.range_constexpr(n_chunks):
                rO = cute.make_rmem_tensor(tLcO.shape, Float32)
                cute.copy(
                    load_o,
                    cute.make_tensor(tLtO.iterator + c * self.chunk_cols, tLtO.layout),
                    rO,
                )
                for i in cutlass.range_constexpr(cute.size(rO)):
                    rO[i] = rO[i] * inv
                rB = cute.make_rmem_tensor((self.chunk_cols,), BF16)
                rB.store(rO.load().to(BF16))
                for i in cutlass.range_constexpr(self.chunk_cols // 8):
                    offset = cute.assume(
                        self.box_offset(m, c * (self.chunk_cols // 8) + i), divby=8
                    )
                    cute.autovec_copy(
                        cute.make_tensor(rB.iterator + i * 8, cute.make_layout((8,))),
                        cute.make_tensor(sQ + offset, cute.make_layout((8,))),
                    )
            cute.arch.fence_view_async_shared()
            if st < 32:
                softmax_bar.arrive_and_wait()
                if st == 0:
                    for b in cutlass.range_constexpr(self.d // 64):
                        cute.copy(tma_atom_o, tOsO[None, b], tOgO[None, b, kv_head, group])
                    cute.arch.cp_async_bulk_commit_group()
            else:
                softmax_bar.arrive()
            store_pending = Int32(1)
            if not has_next:
                if st == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                store_pending = Int32(0)

            g = g + tiles
            nq = nq + 1
            item = nitem


Step5Swa512PrefillKernel.kernel.set_name_prefix(
    Step5Swa512PrefillKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ==============================================================================
# Compilation Cache & High-Level Python API
# ==============================================================================

_COMPILED_SWA: dict = {}


_MAX_CTAS_CACHE: dict[int, int] = {}


def _get_max_ctas(dev: torch.device) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    c = _MAX_CTAS_CACHE.get(idx)
    if c is None:
        c = torch.cuda.get_device_properties(dev).multi_processor_count - sm_reserve()
        _MAX_CTAS_CACHE[idx] = c
    return c


def _get_or_compile_swa(
    group_size: int,
    rows_per_tile: int,
    head_dim: int,
    is_paged: bool,
    tokens_per_block: int,
    has_gate: bool,
    kv_slots: int,
    rescale_threshold: float,
    use_pdl: bool,
    anchor: torch.Tensor,
):
    key = (
        group_size,
        rows_per_tile,
        head_dim,
        is_paged,
        tokens_per_block,
        has_gate,
        kv_slots,
        round(rescale_threshold, 4),
        use_pdl,
    )
    fn = _COMPILED_SWA.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Warm up Step5Swa512PrefillKernel{key} before CUDA graph capture")
        gmem = cute.AddressSpace.gmem
        sample_args = (
            from_dlpack(anchor, assumed_align=4),
            make_ptr(BF16, 0, gmem, assumed_align=16),
            make_ptr(BF16, 0, gmem, assumed_align=16),
            make_ptr(BF16, 0, gmem, assumed_align=16),
            Int64(0),
            Int64(0),
            make_ptr(BF16, 0, gmem, assumed_align=16),
            Int32(1),
            Int32(0),
            Int32(512),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Int32(1),
            Float32(1.0),
            make_fake_stream(use_tvm_ffi_env_stream=True),
        )
        eng = Step5Swa512PrefillKernel(
            group_size=group_size,
            rows_per_tile=rows_per_tile,
            head_dim=head_dim,
            is_paged=is_paged,
            tokens_per_block=tokens_per_block,
            has_gate=has_gate,
            kv_slots=kv_slots,
            rescale_threshold=rescale_threshold,
            use_pdl=use_pdl,
        )
        fn = _COMPILED_SWA[key] = cute.compile(eng, *sample_args, options="--enable-tvm-ffi")
    return fn


def step5_swa512_prefill_cute(
    q: torch.Tensor,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    *,
    kv_cache: Optional[torch.Tensor] = None,
    k_cache: Optional[torch.Tensor] = None,
    v_cache: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    past_len: int = 0,
    window_size: int = 512,
    gate: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    kv_slots: Optional[int] = None,
    rescale_threshold: float = 8.0,
    use_pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Run native D=192 causal SWA-512 prefill attention in pure SM103 CuTe DSL.

    Supports contiguous and paged BF16 KV caches, arbitrary
    `past_len >= 0`, and optional fused head-wise sigmoid gate `out = attn * sigmoid(gate)`.

    Args:
        q: `[T, H_q, 192]` BF16 query tensor (may be strided view of fused QKV projection,
           `stride(2) == 1`, row/head strides multiples of 8 elements).
        k, v: Contiguous BF16 KV tensors `[S_kv, H_kv, 192]` with
              `S_kv >= past_len + T` and `stride(2) == 1`.
        kv_cache: Unified BF16 paged KV cache [num_blocks, 2, H_kv, tpb, D] (D >= 192).
        k_cache, v_cache: Separate 4D paged KV caches `[num_blocks, H_kv, tpb, D]` (`D >= 192`).
        block_table: `[max_blocks]` int32 logical-to-physical block IDs (required for paged mode).
        past_len: Number of prior KV tokens before `q[0]` (`q[i]` is at position `past_len + i`).
        window_size: Causal sliding window size (default `512`).
        gate: Optional `[T, H_q]` BF16 head-wise gate logits (arbitrary row/head strides).
        sm_scale: Softmax scale (defaults to `192**-0.5`).
        out: Optional `[T, H_q * 192]` or `[T, H_q, 192]` BF16 output tensor.

    Returns:
        `[T, H_q * 192]` BF16 unpadded output tensor (or `out` if provided).
    """
    assert q.ndim == 3 and q.dtype == torch.bfloat16 and q.stride(2) == 1
    rows, num_heads, head_dim = q.shape
    assert head_dim in (192, 256), f"Unsupported head_dim={head_dim}"
    dev = q.device

    if kv_cache is not None:
        assert block_table is not None and kv_cache.ndim == 5 and kv_cache.shape[1] == 2
        is_paged = True
        k_t = kv_cache[:, 0]
        v_t = kv_cache[:, 1]
    elif k_cache is not None and v_cache is not None:
        assert block_table is not None and k_cache.ndim == 4 and v_cache.ndim == 4
        is_paged = True
        k_t = k_cache
        v_t = v_cache
    else:
        assert k is not None and v is not None and k.ndim == 3 and v.ndim == 3
        is_paged = False
        k_t = k
        v_t = v

    if is_paged:
        _, num_kv_heads, tpb, kv_d = k_t.shape
        assert v_t.shape[1:] == (num_kv_heads, tpb, kv_d) and kv_d >= head_dim
        assert k_t.stride(3) == 1 and v_t.stride(3) == 1
        assert block_table.dtype == torch.int32 and block_table.is_contiguous()
        k_stride_page = k_t.stride(0)
        k_stride_head = k_t.stride(1)
        k_stride_token = k_t.stride(2)
        v_stride_page = v_t.stride(0)
        v_stride_head = v_t.stride(1)
        v_stride_token = v_t.stride(2)
        bt_addr = block_table.data_ptr()
    else:
        s_kv, num_kv_heads, kv_d = k_t.shape
        assert v_t.shape == (s_kv, num_kv_heads, kv_d) and kv_d >= head_dim
        assert s_kv >= past_len + rows
        assert k_t.stride(2) == 1 and v_t.stride(2) == 1
        tpb = 32
        k_stride_page = 0
        k_stride_head = k_t.stride(1)
        k_stride_token = k_t.stride(0)
        v_stride_page = 0
        v_stride_head = v_t.stride(1)
        v_stride_token = v_t.stride(0)
        bt_addr = 0

    if k_t.dtype != torch.bfloat16 or v_t.dtype != torch.bfloat16:
        raise ValueError("SWA requires BF16 key and value caches")
    assert num_heads % num_kv_heads == 0
    group_size = num_heads // num_kv_heads
    assert BLOCK_M % group_size == 0
    rows_per_tile = BLOCK_M // group_size

    if out is None:
        out = torch.empty((rows, num_heads * head_dim), dtype=torch.bfloat16, device=dev)
        out_3d = out.view(rows, num_heads, head_dim)
    else:
        if out.ndim == 2:
            assert out.shape == (rows, num_heads * head_dim)
            out_3d = out.view(rows, num_heads, head_dim)
        else:
            assert out.shape == (rows, num_heads, head_dim)
            out_3d = out
    assert out_3d.dtype == torch.bfloat16 and out_3d.stride(2) == 1

    if rows == 0:
        return out

    has_gate = gate is not None
    if has_gate:
        assert gate.ndim == 2 and gate.shape == (rows, num_heads) and gate.dtype == torch.bfloat16
        gate_addr = gate.data_ptr()
        gate_s0_b = gate.stride(0) * 2
        gate_s1_b = gate.stride(1) * 2
    else:
        gate_addr = 0
        gate_s0_b = 0
        gate_s1_b = 0

    base_scale = (head_dim**-0.5) if sm_scale is None else float(sm_scale)
    scale_log2 = float(base_scale * _LOG2_E)

    num_groups = (rows + rows_per_tile - 1) // rows_per_tile
    num_items = num_groups * num_kv_heads
    max_ctas = _get_max_ctas(dev)
    num_ctas = min(num_items, max_ctas)
    slots = kv_slots if kv_slots is not None else (6 if head_dim == 192 else 5)
    pdl = _PDL if use_pdl is None else bool(use_pdl)

    anchor = _dev_anchor(dev)

    fn = _get_or_compile_swa(
        group_size,
        rows_per_tile,
        head_dim,
        is_paged,
        tpb,
        has_gate,
        slots,
        rescale_threshold,
        pdl,
        anchor,
    )
    fn(
        anchor,
        q.data_ptr(),
        k_t.data_ptr(),
        v_t.data_ptr(),
        bt_addr,
        gate_addr,
        out_3d.data_ptr(),
        rows,
        past_len,
        window_size,
        num_groups,
        num_kv_heads,
        num_ctas,
        q.stride(0),
        q.stride(1),
        k_stride_page,
        k_stride_head,
        k_stride_token,
        v_stride_page,
        v_stride_head,
        v_stride_token,
        gate_s0_b,
        gate_s1_b,
        out_3d.stride(0),
        out_3d.stride(1),
        scale_log2,
    )
    return out


# ==============================================================================
# Incremental SWA-512 BF16 KV preparation
# ==============================================================================


def _prep_ir(x, cls, loc, ip):
    return cls(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _prep_ld_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [_prep_ir(addr, Int64, loc, ip)],
            "ld.global.nc.b32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _prep_ld_v4_u32(addr: Int64, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    out = llvm.inline_asm(
        st,
        [_prep_ir(addr, Int64, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _prep_st_v4_u32(addr: Int64, v0: Int32, v1: Int32, v2: Int32, v3: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            _prep_ir(addr, Int64, loc, ip),
            _prep_ir(v0, Int32, loc, ip),
            _prep_ir(v1, Int32, loc, ip),
            _prep_ir(v2, Int32, loc, ip),
            _prep_ir(v3, Int32, loc, ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Step5Swa512PrepareKvCute:
    """Assemble the contiguous BF16 KV window for incremental prefill.

    Read the past window before storing new tail tokens. Append the current
    chunk to produce K and V of shape [win_past + rows, H_kv, 192].
    """

    def __init__(
        self,
        num_kv_heads: int,
        tokens_per_block: int = 32,
        warps_per_cta: int = 8,
    ):
        self.num_kv_heads = num_kv_heads
        self.tpb = tokens_per_block
        self.warps_per_cta = warps_per_cta
        self.threads = warps_per_cta * 32

    @cute.jit
    def __call__(
        self,
        _dev_anchor: cute.Tensor,
        k_cache_addr: Int64,
        v_cache_addr: Int64,
        bt_addr: Int64,
        k_cur_addr: Int64,
        v_cur_addr: Int64,
        k_out_addr: Int64,
        v_out_addr: Int64,
        past_len: Int32,
        win_past: Int32,
        rows: Int32,
        kc_s_page: Int64,
        kc_s_head: Int64,
        kc_s_tok: Int64,
        vc_s_page: Int64,
        vc_s_head: Int64,
        vc_s_tok: Int64,
        kcur_s_row: Int64,
        kcur_s_head: Int64,
        vcur_s_row: Int64,
        vcur_s_head: Int64,
        num_ctas: Int32,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(
            k_cache_addr,
            v_cache_addr,
            bt_addr,
            k_cur_addr,
            v_cur_addr,
            k_out_addr,
            v_out_addr,
            past_len,
            win_past,
            rows,
            kc_s_page,
            kc_s_head,
            kc_s_tok,
            vc_s_page,
            vc_s_head,
            vc_s_tok,
            kcur_s_row,
            kcur_s_head,
            vcur_s_row,
            vcur_s_head,
        ).launch(grid=[num_ctas, 1, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        k_cache_addr: Int64,
        v_cache_addr: Int64,
        bt_addr: Int64,
        k_cur_addr: Int64,
        v_cur_addr: Int64,
        k_out_addr: Int64,
        v_out_addr: Int64,
        past_len: Int32,
        win_past: Int32,
        rows: Int32,
        kc_s_page: Int64,
        kc_s_head: Int64,
        kc_s_tok: Int64,
        vc_s_page: Int64,
        vc_s_head: Int64,
        vc_s_tok: Int64,
        kcur_s_row: Int64,
        kcur_s_head: Int64,
        vcur_s_row: Int64,
        vcur_s_head: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = tidx & Int32(31)
        warp = tidx >> Int32(5)

        Hkv = cutlass.const_expr(self.num_kv_heads)
        total_toks = win_past + rows
        item = bidx * Int32(self.warps_per_cta) + warp
        total_items = total_toks * Int32(Hkv)
        if item < total_items:
            t_out = item // Int32(Hkv)
            h = item - t_out * Int32(Hkv)
            dst_off = (Int64(t_out) * Int64(Hkv) + Int64(h)) * Int64(384)

            if t_out >= win_past:
                r = t_out - win_past
                if lane < Int32(24):
                    lo = Int64(lane) * Int64(16)
                    k0, k1, k2, k3 = _prep_ld_v4_u32(
                        k_cur_addr + Int64(r) * kcur_s_row + Int64(h) * kcur_s_head + lo
                    )
                    _prep_st_v4_u32(k_out_addr + dst_off + lo, k0, k1, k2, k3)
                    v0, v1, v2, v3 = _prep_ld_v4_u32(
                        v_cur_addr + Int64(r) * vcur_s_row + Int64(h) * vcur_s_head + lo
                    )
                    _prep_st_v4_u32(v_out_addr + dst_off + lo, v0, v1, v2, v3)
            else:
                logical = (past_len - win_past) + t_out
                blk_i = logical // Int32(self.tpb)
                blk_t = logical - blk_i * Int32(self.tpb)
                phys = Int64(_prep_ld_i32(bt_addr + Int64(blk_i) * Int64(4)))

                if lane < Int32(24):
                    lo = Int64(lane) * Int64(16)
                    if phys < Int64(0):
                        _prep_st_v4_u32(
                            k_out_addr + dst_off + lo, Int32(0), Int32(0), Int32(0), Int32(0)
                        )
                        _prep_st_v4_u32(
                            v_out_addr + dst_off + lo, Int32(0), Int32(0), Int32(0), Int32(0)
                        )
                    else:
                        k_src = (
                            k_cache_addr
                            + phys * kc_s_page
                            + Int64(h) * kc_s_head
                            + Int64(blk_t) * kc_s_tok
                            + lo
                        )
                        v_src = (
                            v_cache_addr
                            + phys * vc_s_page
                            + Int64(h) * vc_s_head
                            + Int64(blk_t) * vc_s_tok
                            + lo
                        )
                        k0, k1, k2, k3 = _prep_ld_v4_u32(k_src)
                        _prep_st_v4_u32(k_out_addr + dst_off + lo, k0, k1, k2, k3)
                        v0, v1, v2, v3 = _prep_ld_v4_u32(v_src)
                        _prep_st_v4_u32(v_out_addr + dst_off + lo, v0, v1, v2, v3)


Step5Swa512PrepareKvCute.kernel.set_name_prefix(
    Step5Swa512PrepareKvCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

_COMPILED_SWA_PREP: dict = {}


def step5_swa512_prepare_kv_cute(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    *,
    past_len: int,
    window_size: int = 512,
    k_out: Optional[torch.Tensor] = None,
    v_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Prepare contiguous BF16 `[win_past + rows, H_kv, 192]` K & V for incremental SWA-512 prefill."""
    rows, hkv, _ = k_cur.shape
    tpb = k_cache.shape[2]
    win_past = min(int(past_len), int(window_size) - 1)
    total_toks = win_past + rows
    if k_out is None:
        k_out = torch.empty((total_toks, hkv, 192), dtype=torch.bfloat16, device=k_cur.device)
    if v_out is None:
        v_out = torch.empty((total_toks, hkv, 192), dtype=torch.bfloat16, device=k_cur.device)
    if total_toks == 0:
        return k_out, v_out, win_past

    if k_cache.dtype != torch.bfloat16 or v_cache.dtype != torch.bfloat16:
        raise ValueError("SWA requires BF16 key and value caches")

    anchor = _dev_anchor(k_cur.device)
    key = (hkv, tpb)
    fn = _COMPILED_SWA_PREP.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Warm up Step5Swa512PrepareKvCute{key} before CUDA graph capture")
        fn = cute.compile(
            Step5Swa512PrepareKvCute(hkv, tpb),
            from_dlpack(anchor, assumed_align=4),
            *(Int64(0),) * 7,
            Int32(1),
            Int32(1),
            Int32(1),
            *(Int64(0),) * 10,
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _COMPILED_SWA_PREP[key] = fn

    elem_b = k_cache.element_size()
    num_ctas = (total_toks * hkv + 7) // 8
    fn(
        anchor,
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        block_table.data_ptr(),
        k_cur.data_ptr(),
        v_cur.data_ptr(),
        k_out.data_ptr(),
        v_out.data_ptr(),
        int(past_len),
        win_past,
        rows,
        k_cache.stride(0) * elem_b,
        k_cache.stride(1) * elem_b,
        k_cache.stride(2) * elem_b,
        v_cache.stride(0) * elem_b,
        v_cache.stride(1) * elem_b,
        v_cache.stride(2) * elem_b,
        k_cur.stride(0) * 2,
        k_cur.stride(1) * 2,
        v_cur.stride(0) * 2,
        v_cur.stride(1) * 2,
        num_ctas,
    )
    return k_out, v_out, win_past
