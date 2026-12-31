# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`gdp_conv_replay_materialize`: publish a request's replayed GDP state and conv window at a chosen history position
into another pool slot (prefix caching), the gdp_conv_replay counterpart of FlashInfer's Mamba-2
`flashinfer.mamba.replayssm_materialize` and GDN `gdn_prefix_materialize`.

The replay op keeps per pool slot a checkpoint S_0 and the request's history in the K / U / g history buffers. The state
after the first m history entries is

    S_m = exp(g[m-1]) S_0 + sum_{s < m} exp(g[m-1] - g[s]) sum_u U[s, u] K[s, u]^T      (S_0 when m = 0)

the decode flush's fold with m entries. This module computes S_m for selected requests and writes it to a destination
slot, in all layers of one call, reading the source state and history buffers only. It also copies the conv window: the
conv inputs of the 3 positions before that point go to rows 0..2 of the destination conv line (the op's "fresh after
prefill" form), so a request that starts from the destination with all-zero trackers continues exactly there.
Selection, skip rules and arguments: `gdp_conv_replay_materialize`; the kernel: `MaterializeKernel`.
"""

from __future__ import annotations

from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Boolean, Float16, Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.utils import blackwell_helpers as sm100_utils

from ._ptx import ex2_approx, pack_bf16x2_rs
from ._umma import U
from .conv_math import C_HEAD, DK, DV, LOG2E, NU
from .dispatch import CONV_STATE_ROWS
from .gdp_stages import RING_LAYOUTS, STATE_DTYPES, GdpStages, _private_copy, min_ring_slots
from .host import (
    SLOTS_PER_SM,
    check_rand_seed,
    compile_arch,
    compile_kernel,
    is_slot_dense,
    merge_banks,
    stochastic_rounding_enabled,
    stream_of,
)
from .ops import gload, gmem_scalar, gstore, sstore

__all__ = [
    "gdp_conv_replay_materialize",
    "gdp_conv_replay_materialize_tables",
    "MaterializeTables",
    "MAX_PREFIX",
]

# Longest history a materialization replays: hist_len <= min(16, R - T) (gdp_conv_replay's contract); the fold's K
# extent is 3 x 16 = 48.
MAX_PREFIX = 16
THREADS = 128
_K_ROWS = MAX_PREFIX * NU  # 48 fold rows j = 3 s + u
_K_CHUNKS_PER_THREAD = _K_ROWS * DK // 8 // THREADS  # 6 16-B chunks of K rows per thread
_U_CHUNKS_PER_THREAD = _K_ROWS * DV // 8 // THREADS  # 3 16-B chunks of U rows per thread
_DRAIN_KEYS = DK // 2  # accumulator values per thread: one row v, 64 adjacent keys
_TMEM_COLS = 128  # the 64 x 128 FP32 accumulator (M = 64 uses 128 columns of N = 128)
# Items in flight per CTA on the default grid (one CTA per SM): GROUPS independent 128-thread groups, each with its own
# SMEM operands, mbarrier and 128 TMEM columns. 3 groups fit the register file without a bound (3 x 128 threads x
# 168 registers); several items per SM hide the item's chain of dependent memory round trips, while the grid (and so
# the launch cost of an empty call) stays at one CTA per SM.
GROUPS = 3
_ELEM_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
_COMPILED = {}


def _conv_runs(heads):
    """(channel offset multiplier for the head, channel offset, channels) of the 7 runs of a head in the conv channel
    order V [3, H, 64] | K [3, H, 128] | Q [H, 128] (conv_math.v_run / k_run / q_run): channel = offset + head *
    mult."""
    runs = [(DV, u * heads * DV, DV) for u in range(NU)]
    runs += [(DK, NU * heads * DV + u * heads * DK, DK) for u in range(NU)]
    runs += [(DK, NU * heads * (DV + DK), DK)]
    return runs


class MaterializeKernel(GdpStages):
    """The materialization kernel: persistent, tcgen05, `groups` independent groups of 128 threads per CTA (GROUPS on
    the default grid of one CTA per SM, 1 on a larger grid), each with its own SMEM operands, mbarrier and 128 TMEM
    columns. Work items are (selected request, layer, head), grid-strided in request order over
    `active_request_indices` (group g of CTA c starts at item c + g x grid): without `num_active` a group stops at the
    first -1 it reads (Mamba-2: the list has a full -1 suffix), with it the walk covers num_active entries and skips -1
    entries (GDN). A CTA with no work allocates no TMEM and exits, so a step that publishes nothing costs one launch,
    and the cost otherwise scales with the selected requests. One item:
      1. every load at once (one memory round trip after the metadata): the thread's 64 checkpoint values (row v, keys
         k0 .. k0 + 63: the TMEM drain's layout), its 6 + 3 16-B chunks of the 16 K / U ring entries (3 rows each)
         with the g of each U chunk's entry, and its conv-window chunks;
      2. the fold's operands -> SMEM in CuTe's UMMA layouts (MN-major, 128-B swizzle): B = the K rows as stored,
         A = w_s U rounded once to FP16 (the decode fold's operand, GdpStages._build_d; an FP32 state adds the FP16 lo
         part, the decode's fold_split), zero rows past j = 3 m;
      3. the group's warp 0 issues the fold on the tensor cores, one tcgen05 MMA M64 N128 K16 per needed step (CuTe's
         MmaF16BF16Op, A and B from SMEM, FP32 accumulator in 128 TMEM columns; FP32 state: a second pass with the lo
         part), committed to the group's mbarrier; every thread drains its row (tcgen05.ld 16x32bx2), forms
         exp(g[m-1]) S_0 + acc in FP32 and rounds it once to the state's dtype (gdp_conv_replay's flush rounding:
         stochastic_rounding="shared_value", one shared random value, or to nearest; FP32 stored as is); m = 0 stores
         the loaded bytes;
      4. the conv window copy: every thread loads its rows in step 1, the group's barrier follows (on every path, m = 0
         included), and the stores come after it, so dst == src is safe (the barrier orders the threads' loads before
         any thread's stores).
    The decode flush folds the same operands on tcgen05 inside the warp-specialized replay pipeline (A in TMEM, per
    key half); the published state is close to, but not bit-identical with, the checkpoint a flush at the same
    position stores. Ring slots come from the `GdpStages` helpers of the replay kernels (`_ring_origin`, `_ring_wrap`;
    `_ring_cursor` here reduces any ring_start mod R).

    Compile-time: heads H, ring slots R, ring layout, state dtype, conv-state rows R_c, null_block_id
    (GdpStages.live_min: slots <= null_block_id are padding, as in the replay kernels), stochastic_rounding (bool: the
    decode flush's shared_value SR), has_num_active (a num_active device scalar bounds the walk), the grid and the
    groups per CTA."""

    def __init__(
        self,
        *,
        heads: int,
        ring_slots: int,
        ring_layout: str,
        state_dtype: str,
        conv_rows: int,
        null_block_id: int,
        stochastic_rounding: bool,
        has_num_active: bool,
        grid_ctas: int,
        ctas_per_sm: int = 1,
        groups: int = 1,
    ):
        self.ctas_per_sm, self.groups = ctas_per_sm, groups
        self.heads, self.ring_slots, self.ring_layout = heads, ring_slots, ring_layout
        self.state_dtype = state_dtype
        self.conv_rows, self.null_block_id, self.grid_ctas = conv_rows, null_block_id, grid_ctas
        self.stochastic_rounding = bool(stochastic_rounding) and state_dtype != "float32"
        self.has_num_active = bool(has_num_active)

    @property
    def max_prefix(self):
        """The longest prefix a row may ask for (compile-time): MAX_PREFIX (the fold's 48-row K extent), and at most the
        history's ring span, so every slot stays in the ring: canonical R (origin < R, origin + m - 1 < 2 R: one
        conditional subtract, _ring_wrap), banked S = R / 2 (S bank + m - 1 < 2 S). A row with m outside
        [0, max_prefix] is skipped (Mamba-2's count > MAX_WINDOW, GDN's count > W_RING)."""
        return min(MAX_PREFIX, self.bank_slots if self.banked else self.ring_slots)

    def _ring_cursor(self, ring_start):
        """Canonical: history entry 0's ring slot, ring_start mod R for any ring_start >= 0 (a constant-divisor modulo,
        so callers pass their cursor as is, whatever modulus it wraps at); banked: unused."""
        if cutlass.const_expr(self.banked):
            return ring_start
        return Int32(Uint32(ring_start) % Uint32(self.ring_slots))

    def _fold_mma(self):
        """The fold's tcgen05 MMA (CuTe built-in): acc [M = 64 rows v, N = 128 keys] = A [64, K] B [128, K] over
        K = j = 3 s + u, FP16 operands from SMEM, both MN-major (A = w_s U^T, v contiguous; B = K rows, keys
        contiguous: the ring rows' own order), FP32 accumulation in TMEM. The decode flush folds the same operands per
        key half with A in TMEM (GdpStages._make_tiled_mmas' tiled_mma_fold)."""
        return cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                Float16,
                Float32,
                (DV, DK),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            )
        )

    @cute.jit
    def __call__(
        self,
        state_ptrs: cute.Pointer,
        state_strides: cute.Pointer,
        k_ptrs: cute.Pointer,
        k_strides: cute.Pointer,
        u_ptrs: cute.Pointer,
        u_strides: cute.Pointer,
        g_ptrs: cute.Pointer,
        g_strides: cute.Pointer,
        conv_ptrs: cute.Pointer,
        conv_strides: cute.Pointer,
        src_slots: cute.Pointer,
        dst_slots: cute.Pointer,
        ring_start: cute.Pointer,
        prefix_len: cute.Pointer,
        active: cute.Pointer,
        num_active: cute.Pointer,
        bank: cute.Pointer,
        seed: cute.Pointer,
        layers: Int32,
        batch: Int32,
        stream,
    ):
        tables = (
            state_ptrs,
            state_strides,
            k_ptrs,
            k_strides,
            u_ptrs,
            u_strides,
            g_ptrs,
            g_strides,
            conv_ptrs,
            conv_strides,
        )
        tiled_mma = self._fold_mma()
        # one operand stage per group
        a_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, (DV, DK, _K_ROWS), Float16, self.groups
        )
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, (DV, DK, _K_ROWS), Float16, self.groups
        )
        # _operand_address applies the 128-B swizzle (FP16 MN-major with MN >= 64: CuTe's SW128 atom)
        assert str(a_layout.inner) == str(b_layout.inner) == str(cute.make_swizzle(3, 4, 3)), (
            a_layout,
            b_layout,
        )
        # A grid of more than one CTA per SM (max_ctas; one group per CTA) takes the register bound for SLOTS_PER_SM (4)
        # resident CTAs (the TMEM budget, 4 x 128 columns), so up to 4 x SMs CTAs run in one wave; the default grid (one
        # CTA of GROUPS groups per SM) takes none. preferred_smem_carveout -1 keeps the driver's default carveout and
        # spares the DSL a device query at compile time (it reads the SM's shared memory size for min_blocks_per_mp > 1
        # otherwise).
        bound = (
            dict(min_blocks_per_mp=SLOTS_PER_SM, preferred_smem_carveout=-1)
            if self.ctas_per_sm > 1
            else {}
        )
        self.kernel(
            *tables,
            src_slots,
            dst_slots,
            ring_start,
            prefix_len,
            active,
            num_active,
            bank,
            seed,
            layers,
            batch,
            tiled_mma,
            a_layout,
            b_layout,
        ).launch(
            grid=(self.grid_ctas, 1, 1), block=(THREADS * self.groups, 1, 1), stream=stream, **bound
        )

    @cute.jit
    def _table(self, ptrs, strides, layer):
        """Layer `layer`'s base address and slot stride (elements) from an int64 [L] pointer / stride table pair."""
        address = Int64(gmem_scalar(cutlass.Int64, ptrs.toint() + Int64(layer) * 8, 8)[0])
        stride = Int64(gmem_scalar(cutlass.Int64, strides.toint() + Int64(layer) * 8, 8)[0])
        return address, stride

    @cute.jit
    def _request_of(self, active, work, units, total):
        """The selected request of work unit `work` (-1 past the walk's end or at a -1 entry)."""
        request = Int32(-1)
        if work < total:
            request = Int32(gmem_scalar(Int32, active.toint() + Int64(work // units) * 4, 4)[0])
        return request

    @cute.kernel
    def kernel(
        self,
        state_ptrs: cute.Pointer,
        state_strides: cute.Pointer,
        k_ptrs: cute.Pointer,
        k_strides: cute.Pointer,
        u_ptrs: cute.Pointer,
        u_strides: cute.Pointer,
        g_ptrs: cute.Pointer,
        g_strides: cute.Pointer,
        conv_ptrs: cute.Pointer,
        conv_strides: cute.Pointer,
        src_slots: cute.Pointer,
        dst_slots: cute.Pointer,
        ring_start: cute.Pointer,
        prefix_len: cute.Pointer,
        active: cute.Pointer,
        num_active: cute.Pointer,
        bank: cute.Pointer,
        seed: cute.Pointer,
        layers: Int32,
        batch: Int32,
        tiled_mma: cute.TiledMma,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
    ):
        cta_tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cta_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # the thread's group (one item at a time) and its index / warp in the group (a group's warps are 4 g .. 4 g + 3,
        # so warp w of a group reaches TMEM lanes 32 w .. 32 w + 31, as in a 128-thread CTA)
        group = cta_warp // (THREADS // 32)
        tidx, warp_idx = cta_tidx % THREADS, cta_warp % (THREADS // 32)
        smem = utils.SmemAllocator()
        sA = smem.allocate_tensor(
            Float16, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner
        )
        sB = smem.allocate_tensor(
            Float16, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner
        )
        sA_lo = sA
        if cutlass.const_expr(self.fold_split):
            # FP32 state: the A operand's FP16 lo part (the decode flush's fold_split, GdpStages)
            sA_lo = smem.allocate_tensor(
                Float16, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner
            )
        mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout(self.groups), byte_alignment=8)
        tmem_holder = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=4)
        units = layers * self.heads
        walk = batch
        if cutlass.const_expr(self.has_num_active):
            walk = Int32(gmem_scalar(Int32, num_active.toint(), 4)[0])
            walk = cutlass.select_(walk > batch, batch, cutlass.select_(walk < 0, Int32(0), walk))
        total = walk * units
        # group 0's first work unit is the CTA's smallest, so the CTA has work iff group 0 has
        request = self._request_of(active, bidx, units, total)
        # TMEM (128 FP32 columns per group: the accumulators) only for a CTA with work: an empty call allocates nothing
        busy = bidx < total
        if cutlass.const_expr(not self.has_num_active):
            busy = request >= 0
        if busy:
            work = bidx + group * self.grid_ctas
            request = self._request_of(active, work, units, total)
            if cta_warp == 0:
                cute.arch.alloc_tmem(self.tmem_cols, tmem_holder.iterator)
                # at once, as the decode kernels do: while a CTA holds the allocation permit, no other CTA on the SM
                # can allocate (CTAs of a grid above the SM count would otherwise run one at a time)
                cute.arch.relinquish_tmem_alloc_permit()
                with cute.arch.elect_one():
                    for g in cutlass.range_constexpr(self.groups):
                        cute.arch.mbarrier_init(mbar.iterator + g, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            tmem = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holder.iterator)
            acc = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    tmem.toint() + group * _TMEM_COLS,
                    cute.AddressSpace.tmem,
                    assumed_align=16,
                ),
                tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((DV, DK))).layout,
            )
            phase = Int32(0)
            while work < total:
                if request >= 0:
                    rest = work % units
                    layer = rest // self.heads
                    head = rest - layer * self.heads
                    slot_index = Int64(layer) * Int64(batch) + Int64(request)
                    src = Int32(gmem_scalar(Int32, src_slots.toint() + slot_index * 4, 4)[0])
                    dst = Int32(gmem_scalar(Int32, dst_slots.toint() + slot_index * 4, 4)[0])
                    m = Int32(gmem_scalar(Int32, prefix_len.toint() + Int64(request) * 4, 4)[0])
                    # Skipped (nothing written): a padding slot, or a prefix outside [0, max_prefix] (Mamba-2, GDN)
                    if (
                        (src >= self.live_min)
                        & (dst >= self.live_min)
                        & (m >= 0)
                        & (m <= self.max_prefix)
                    ):
                        ring_pos = (
                            Int32(
                                gmem_scalar(Int32, ring_start.toint() + Int64(request) * 4, 4)[0]
                            ),
                            Int32(gmem_scalar(Int32, bank.toint() + Int64(request) * 4, 4)[0]),
                        )
                        tables = (
                            state_ptrs,
                            state_strides,
                            k_ptrs,
                            k_strides,
                            u_ptrs,
                            u_strides,
                            g_ptrs,
                            g_strides,
                            conv_ptrs,
                            conv_strides,
                        )
                        phase = self._item(
                            tables,
                            layer,
                            head,
                            src,
                            dst,
                            m,
                            ring_pos,
                            seed,
                            tidx,
                            warp_idx,
                            (sA, sA_lo, sB),
                            group,
                            mbar.iterator + group,
                            tiled_mma,
                            acc,
                            phase,
                        )
                # Mamba-2's walk ends at the first -1 (a full -1 suffix follows); with num_active, GDN's skips it
                stop = request < 0
                if cutlass.const_expr(self.has_num_active):
                    stop = Boolean(False)
                work = cutlass.select_(stop, total, work + self.grid_ctas * self.groups)
                request = self._request_of(active, work, units, total)
            cute.arch.sync_threads()  # every group done with its TMEM columns
            if cta_warp == 0:
                cute.arch.dealloc_tmem(tmem, self.tmem_cols)

    @property
    def tmem_cols(self):
        """The CTA's TMEM allocation: 128 columns per group, rounded up to a power of 2 (the allocation unit)."""
        return 1 << (_TMEM_COLS * self.groups - 1).bit_length()

    @cute.jit
    def _group_sync(self, group):
        """The group's barrier (named barrier 1 + group, 128 threads): the groups run their items independently."""
        cute.arch.barrier(barrier_id=1 + group, number_of_threads=THREADS)

    @cute.jit
    def _item(
        self,
        tables,
        layer,
        head,
        src,
        dst,
        m,
        ring_pos,
        seed,
        tidx,
        warp_idx,
        operands,
        group,
        mbar,
        tiled_mma,
        acc,
        phase,
    ):
        """One (request, layer, head) item of the thread's group (tidx, warp_idx: in the group; the operands' stage
        `group`; mbar: the group's mbarrier): the published state and the head's conv window copy. Returns the
        mbarrier phase for the next item."""
        (
            state_ptrs,
            state_strides,
            k_ptrs,
            k_strides,
            u_ptrs,
            u_strides,
            g_ptrs,
            g_strides,
            conv_ptrs,
            conv_strides,
        ) = tables
        R, elem = self.ring_slots, _ELEM_BYTES[self.state_dtype]
        sA, sA_lo, sB = operands
        ring_start, bank_word = ring_pos
        origin = self._ring_origin(bank_word) if self.banked else self._ring_cursor(ring_start)
        state_ptr, state_stride = self._table(state_ptrs, state_strides, layer)
        k_ptr, k_stride = self._table(k_ptrs, k_strides, layer)
        u_ptr, u_stride = self._table(u_ptrs, u_strides, layer)
        g_ptr, g_stride = self._table(g_ptrs, g_strides, layer)
        head_rows = Int64(head) * Int64(R)  # ring row of (head, slot 0)
        g_row = g_ptr + (Int64(src) * g_stride + head_rows) * 4
        # ---- 1. every load of the item, issued together (one memory round trip after the metadata)
        # the thread's epilogue values: row v, keys k0 .. k0 + 63 (the TMEM drain's layout, _drain_coords)
        v, k0 = self._drain_coords(tiled_mma, tidx)
        offset = (Int64(head) * DV + Int64(v)) * DK + Int64(k0)
        state_src = state_ptr + (Int64(src) * state_stride + offset) * elem
        state_dst = state_ptr + (Int64(dst) * state_stride + offset) * elem
        old = [gload(state_src + Int64(16 * q), 4) for q in range(_DRAIN_KEYS * elem // 16)]
        # K: 16-B chunk c = tid + 128 i (6 per thread) of the 16 entries x 3 rows x 128 keys; U: chunk c = tid + 128 i
        # (3 per thread) of the 16 entries x 3 rows x 64 values, with the g of its entry. Chunks past the m entries load
        # entry 0 (in bounds, an L1 hit after the first) and are staged as zeros (the MMA reads all 48 rows: 0 x NaN
        # would be NaN). Plain loads (ops.gload), not a predicated inline-asm load: a pure asm load could move past the
        # barrier, and a side-effecting one is slower.
        k_words, u_words, u_g = [], [], []
        for i in cutlass.range_constexpr(_K_CHUNKS_PER_THREAD):
            chunk = tidx + i * THREADS
            row = chunk // (DK // 8)
            k_slot = self._ring_wrap(origin + cutlass.select_(row < m * NU, row // NU, Int32(0)))
            k_words.append(
                gload(
                    k_ptr
                    + (
                        (
                            Int64(src) * k_stride
                            + (head_rows + Int64(k_slot)) * (NU * DK)
                            + Int64((row % NU) * DK + (chunk % (DK // 8)) * 8)
                        )
                        * 2
                    ),
                    4,
                )
            )
        for i in cutlass.range_constexpr(_U_CHUNKS_PER_THREAD):
            chunk = tidx + i * THREADS
            row = chunk // (DV // 8)
            u_slot = self._ring_wrap(origin + cutlass.select_(row < m * NU, row // NU, Int32(0)))
            u_words.append(
                gload(
                    u_ptr
                    + (
                        (
                            Int64(src) * u_stride
                            + (head_rows + Int64(u_slot)) * (NU * DV)
                            + Int64((row % NU) * DV + (chunk % (DV // 8)) * 8)
                        )
                        * 2
                    ),
                    4,
                )
            )
            u_g.append(Float32(gmem_scalar(Float32, g_row + Int64(u_slot) * 4, 4)[0]))
        g_last = Float32(
            gmem_scalar(
                Float32,
                g_row
                + Int64(self._ring_wrap(origin + cutlass.select_(m > 0, m - 1, Int32(0)))) * 4,
                4,
            )[0]
        )
        conv_ptr, conv_stride = self._table(conv_ptrs, conv_strides, layer)
        conv = self._load_conv_window(conv_ptr, conv_stride, src, dst, ring_start + m, head, tidx)
        if m > 0:
            # ---- 2. the fold's operands -> SMEM (the decode flush's, GdpStages._build_d): B = K rows as stored, A =
            # w_s U rounded once to FP16, zeros past row j = 3 m; then the MMA
            zero = Uint32(0)
            for i in cutlass.range_constexpr(_K_CHUNKS_PER_THREAD):
                chunk = tidx + i * THREADS
                row = chunk // (DK // 8)
                sstore(
                    self._operand_address(sB, (chunk % (DK // 8)) * 8, row, group),
                    [cutlass.select_(row < m * NU, w, zero) for w in k_words[i]],
                )
            for i in cutlass.range_constexpr(_U_CHUNKS_PER_THREAD):
                chunk = tidx + i * THREADS
                row = chunk // (DV // 8)
                raw = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
                for w in cutlass.range_constexpr(4):
                    raw[w] = u_words[i][w]
                weight = cutlass.select_(
                    row < m * NU, ex2_approx((g_last - u_g[i]) * Float32(LOG2E)), Float32(0.0)
                )
                product = cute.recast_tensor(raw, Float16).load().to(Float32) * weight
                hi = cute.make_rmem_tensor(cute.make_layout(8), Float16)
                hi.store(product.to(Float16))
                cute.autovec_copy(hi, self._operand_tensor(sA, (chunk % (DV // 8)) * 8, row, group))
                if cutlass.const_expr(self.fold_split):
                    lo = cute.make_rmem_tensor(cute.make_layout(8), Float16)
                    lo.store((product - hi.load().to(Float32)).to(Float16))
                    cute.autovec_copy(
                        lo, self._operand_tensor(sA_lo, (chunk % (DV // 8)) * 8, row, group)
                    )
            cute.arch.fence_view_async_shared()  # the operands -> the tensor core's async proxy
            self._group_sync(group)
            if warp_idx == 0:
                mma = _private_copy(tiled_mma)
                tCrA, tCrB = mma.make_fragment_A(sA), mma.make_fragment_B(sB)
                for k_block in cutlass.range_constexpr(_K_ROWS // 16):
                    if k_block * 16 < m * NU:  # K16 steps past row 3 m add only zeros
                        mma.set(tcgen05.Field.ACCUMULATE, k_block > 0)
                        cute.gemm(
                            mma,
                            acc,
                            tCrA[None, None, k_block, group],
                            tCrB[None, None, k_block, group],
                            acc,
                        )
                if cutlass.const_expr(self.fold_split):
                    # FP32 state: the second pass, acc += A_lo B (GdpStages._issue_fold_half_lo's role)
                    tCrA_lo = mma.make_fragment_A(sA_lo)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                    for k_block in cutlass.range_constexpr(_K_ROWS // 16):
                        if k_block * 16 < m * NU:
                            cute.gemm(
                                mma,
                                acc,
                                tCrA_lo[None, None, k_block, group],
                                tCrB[None, None, k_block, group],
                                acc,
                            )
                with cute.arch.elect_one():
                    tcgen05.commit(mbar)
            cute.arch.mbarrier_wait(mbar, phase)
            U.fence_after_sync()  # the MMA's TMEM writes before the drain's tcgen05.ld (as the decode)
            phase = phase ^ 1
            # ---- 3. drain (row v, 64 keys per thread), S_m = exp(g[m-1]) S_0 + acc in FP32, one rounding
            folded = self._drain(tiled_mma, acc, tidx)
            decay = ex2_approx(g_last * Float32(LOG2E))
            old_raw = cute.make_rmem_tensor(cute.make_layout(_DRAIN_KEYS * elem // 4), Uint32)
            for q in cutlass.range_constexpr(len(old)):
                for w in cutlass.range_constexpr(4):
                    old_raw[4 * q + w] = old[q][w]
            state_type = {"float16": Float16, "bfloat16": BFloat16, "float32": Float32}[
                self.state_dtype
            ]
            new = cute.recast_tensor(old_raw, state_type).load().to(Float32) * decay + folded.load()
            out = cute.make_rmem_tensor(cute.make_layout(_DRAIN_KEYS * elem // 4), Uint32)
            if cutlass.const_expr(self.stochastic_rounding):
                # the decode flush's shared_value scheme (the fold drain in gdp_stages): one seed word for every
                # value pair, even key rbits[15:0], odd key [31:16]; FP16 uses its 13-bit fields. CuTe has no
                # stochastic-rounding convert: U.pack_f16x2_rs (FlashInfer) / _ptx.pack_bf16x2_rs, as the decode.
                noise = Uint32(gmem_scalar(cutlass.Int64, seed.toint(), 8)[0])
                pack_rs = pack_bf16x2_rs if self.state_dtype == "bfloat16" else U.pack_f16x2_rs
                if cutlass.const_expr(self.state_dtype == "float16"):
                    noise = noise & Uint32(0x1FFF1FFF)
                for w in cutlass.range_constexpr(_DRAIN_KEYS // 2):
                    out[w] = pack_rs(new[2 * w], new[2 * w + 1], noise)
            else:
                cute.recast_tensor(out, state_type).store(
                    new.to(state_type)
                )  # round to nearest (FP32: as is)
            for q in cutlass.range_constexpr(len(old)):
                gstore(state_dst + Int64(16 * q), [out[4 * q + w] for w in range(4)])
            cute.arch.fence_view_async_tmem_op(
                "load"
            )  # the drain's tcgen05.ld complete before the next MMA
        else:
            # m = 0: an exact copy of the source values
            for q in cutlass.range_constexpr(len(old)):
                gstore(state_dst + Int64(16 * q), old[q])
        # ---- 4. the conv window copy: every thread loaded its rows in step 1; this barrier (on every path, also
        # m = 0) orders all of those loads before any thread's stores, so dst == src is safe
        self._group_sync(group)
        for live, target, words in conv:
            if live:
                gstore(target, words)
        # TMEM and SMEM reuse by the next item. CuTe has no tcgen05.fence::{before,after}_thread_sync wrapper:
        # FlashInfer's U.fence_before_sync / U.fence_after_sync.
        U.fence_before_sync()
        self._group_sync(group)
        U.fence_after_sync()
        return phase

    @cute.jit
    def _operand_tensor(self, operand, mn, k, stage):
        """The 8 MN-consecutive FP16 elements (mn .. mn + 7, k) of an operand's stage as a 16-B aligned SMEM tensor."""
        return cute.make_tensor(
            cute.make_ptr(
                Float16,
                self._operand_address(operand, mn, k, stage),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout(8),
        )

    @cute.jit
    def _operand_address(self, operand, mn, k, stage):
        """SMEM byte address of operand element (mn, k) (k = j, the fold's K index) of stage `stage` (a group's) in its
        UMMA layout (MN-major,
        128-B swizzle): the outer layout's offset, then the swizzle as a byte-address XOR (Swizzle<3,4,3> of the
        1024-B aligned buffer, as GdpStages applies it to its swizzled tiles). A 16-B chunk of 8 MN-consecutive
        elements at an 8-aligned mn stays contiguous under the swizzle."""
        raw = operand.iterator.toint() + operand.layout(((mn, k % 16), 0, k // 16, stage)) * 2
        byte_swizzle = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18)
        )
        return Int32(byte_swizzle(raw))

    def _drain_atom(self, tiled_mma):
        """The TMEM -> register copy of the 64 x 128 accumulator (CuTe built-in): tcgen05.ld 16x32bx2, x64, one row v
        and 64 adjacent keys per thread (GdpStages._drain_fold_contig's form for the decode's 64 x 64 halves)."""
        fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((DV, DK)))
        epi = cute.zipped_divide(fake, ((DV, DK),))
        return tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld16x32bx2Op(tcgen05.Repetition.x64), Float32), epi[None, 0]
        )

    @cute.jit
    def _drain_coords(self, tiled_mma, tidx):
        """(row v, first key) of the thread's drained values, and the drain's register-side partition."""
        coords = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((DV, DK)))
        tTR_c = (
            self._drain_atom(tiled_mma)
            .get_slice(tidx)
            .partition_D(cute.zipped_divide(coords, ((DV, DK),)))[None, None, 0]
        )
        return tTR_c[0]

    @cute.jit
    def _drain(self, tiled_mma, acc, tidx):
        """The thread's 64 accumulator values (FP32), after tcgen05.ld and its wait (_drain_fold_contig's sequence)."""
        copy = self._drain_atom(tiled_mma)
        thr = copy.get_slice(tidx)
        source = thr.partition_S(cute.zipped_divide(acc, ((DV, DK),)))[None, None, 0]
        coords = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((DV, DK)))
        tTR_c = thr.partition_D(cute.zipped_divide(coords, ((DV, DK),)))[None, None, 0]
        values = cute.make_rmem_tensor(tTR_c.shape, Float32)
        cute.copy(copy, source, values)
        cute.arch.fence_view_async_tmem_op("load")
        # the 64 values are keys k0 .. k0 + 63 in order (as _write_fold_contig reads the decode's 32)
        return cute.make_tensor(values.iterator, cute.make_layout(_DRAIN_KEYS))

    @cute.jit
    def _load_conv_window(self, conv_ptr, conv_stride, src, dst, position, head, tidx):
        """The thread's share of the head's conv window copy: the conv inputs of positions position + i, i = 0..2
        (rows (position + i) mod R_c of line src, history rows of the source's conv ring), destined for rows i of line
        dst, over the head's 88 16-B chunks of 8 channels per row (264, at most 3 per thread; position >= 0, a
        constant-divisor modulo). Returns [(live, destination address, loaded words)]. Every access to the head's
        channels stays in this group, and the item's barrier before the stores orders every thread's loads before any
        thread's stores, so dst == src is safe. Plain global
        loads (ops.gload, from an in-bounds address for every thread), not a predicated inline-asm load: an asm
        without side effects or a memory clobber could legally sink past the barrier."""
        H, R_c = self.heads, self.conv_rows
        channels = C_HEAD * H
        runs = _conv_runs(H)
        per_row = sum(n for _, _, n in runs) // 8  # 88
        out = []
        for i in cutlass.range_constexpr(-(-3 * per_row // THREADS)):
            index = tidx + i * THREADS
            live = index < 3 * per_row
            index = cutlass.select_(live, index, Int32(0))
            row = index // per_row
            chunk = index - row * per_row
            src_row = Int32(Uint32(position + row) % Uint32(R_c))
            # the chunk's channel: walk the runs (compile-time bounds, a short select chain)
            channel = Int32(0)
            first = 0
            for mult, offset, n in runs:
                inside = (chunk >= first // 8) & (chunk < (first + n) // 8)
                channel = cutlass.select_(
                    inside, Int32(offset) + head * mult + (chunk - first // 8) * 8, channel
                )
                first += n
            source = (
                conv_ptr
                + (Int64(src) * conv_stride + Int64(src_row) * channels + Int64(channel)) * 2
            )
            target = (
                conv_ptr + (Int64(dst) * conv_stride + Int64(row) * channels + Int64(channel)) * 2
            )
            out.append((live, target, gload(source, 4)))
        return out


MaterializeKernel.kernel.set_name_prefix(
    MaterializeKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class MaterializeTables(NamedTuple):
    """Per-layer base addresses and slot strides (elements) of the pool tensors, int64 [L] each (Mamba-2's
    `*_ptrs` / `*_slot_strides`): checkpoint, K / U / g history buffers and conv state, in
    `gdp_conv_replay_materialize`'s argument order."""

    state_ptrs: torch.Tensor
    state_slot_strides: torch.Tensor
    k_hist_ptrs: torch.Tensor
    k_hist_slot_strides: torch.Tensor
    u_hist_ptrs: torch.Tensor
    u_hist_slot_strides: torch.Tensor
    g_hist_ptrs: torch.Tensor
    g_hist_slot_strides: torch.Tensor
    conv_state_ptrs: torch.Tensor
    conv_state_slot_strides: torch.Tensor


def _i64_table(values, device):
    # uint64 pointers keep their bit pattern in an int64 tensor
    return torch.tensor(
        [v if v < (1 << 63) else v - (1 << 64) for v in values], dtype=torch.int64, device=device
    )


def gdp_conv_replay_materialize_tables(
    states, k_hists, u_hists, g_hists, conv_states
) -> MaterializeTables:
    """The pointer / stride tables of `gdp_conv_replay_materialize` from per-layer pool tensors (lists of L tensors,
    the ones gdp_conv_replay takes: state [pool, H, 64, 128] FP16 / BF16 / FP32, k_hist / u_hist / g_hist
    [pool, H, R, 3, 128] / [pool, H, R, 3, 64] FP16 / [pool, H, R] FP32 (canonical) or [pool, H, 2, S, 3, 128] /
    [pool, H, 2, S, 3, 64] / [pool, H, 2, S] (banked, adjacent banks; the layout follows from the rank), conv_state
    [lines, R_c, 704 H] BF16). Every layer must have the same H, history layout and slot count, R_c and state dtype,
    and slot-dense pools (host.is_slot_dense); the slot count and R_c at most gdp_conv_replay's maxima (S 16 / R 24,
    R_c 12). Build once at load time: the tables hold the tensors' addresses, so the
    tensors must stay allocated (and not move) while the tables are used. ValueError on a mismatch."""
    groups = [list(states), list(k_hists), list(u_hists), list(g_hists), list(conv_states)]
    layers = len(groups[0])
    if layers == 0 or any(len(g) != layers for g in groups):
        raise ValueError("one tensor per layer in every list")
    s0, k0, c0 = groups[0][0], groups[1][0], groups[4][0]
    if s0.dim() != 4:
        raise ValueError(f"state: every layer must be [pool, H, {DV}, {DK}], got {tuple(s0.shape)}")
    # banked: every history buffer as its [pool, H, 2 S, ...] view (no copy; merge_banks), then the canonical checks
    banked = k0.dim() == 6
    for i, rank in ((1, 6), (2, 6), (3, 4)) if banked else ():
        merged = [merge_banks(t) if t.dim() == rank else None for t in groups[i]]
        if any(t is None for t in merged):
            raise ValueError(
                "banked history buffers: every layer must be [pool, H, 2, S, 3, 128] / "
                "[pool, H, 2, S, 3, 64] / [pool, H, 2, S] with adjacent banks (dim 2 of size 2, its "
                "stride = S x the slot stride)"
            )
        groups[i] = merged
    heads, R = s0.shape[1], groups[1][0].shape[2] if groups[1][0].dim() == 5 else 0
    if str(s0.dtype).removeprefix("torch.") not in STATE_DTYPES:
        raise ValueError(f"state dtype: one of {STATE_DTYPES}")
    expect = [
        ((heads, DV, DK), s0.dtype),
        ((heads, R, NU, DK), torch.float16),
        ((heads, R, NU, DV), torch.float16),
        ((heads, R), torch.float32),
        ((c0.shape[1] if c0.dim() == 3 else 0, C_HEAD * heads), torch.bfloat16),
    ]
    for name, group, (shape, dtype) in zip(
        ("state", "k_hist", "u_hist", "g_hist", "conv_state"), groups, expect
    ):
        for t in group:
            if (
                tuple(t.shape[1:]) != shape
                or t.dtype != dtype
                or not t.is_cuda
                or not is_slot_dense(t)
                or t.device != s0.device
            ):
                dims = ", ".join(map(str, shape))
                raise ValueError(
                    f"{name}: every layer must be a slot-dense CUDA {dtype} [*, {dims}]"
                    f" on one device, got {t.dtype} {tuple(t.shape)} stride {tuple(t.stride())}"
                )
    max_r = min_ring_slots(8, "banked" if banked else "canonical")
    if R > max_r or c0.shape[1] > CONV_STATE_ROWS[8]:
        raise ValueError(
            f"history slots ({'banked S <= 16' if banked else 'canonical R <= 24'}, hist_slots(8)) and "
            f"conv-state rows (R_c <= {CONV_STATE_ROWS[8]}, conv_state_rows(8)): got "
            f"{'S = ' + str(R // 2) if banked else 'R = ' + str(R)}, R_c = {c0.shape[1]}"
        )
    tables = []
    for group in groups:
        tables += [
            _i64_table([t.data_ptr() for t in group], s0.device),
            _i64_table([t.stride(0) for t in group], s0.device),
        ]
    return MaterializeTables(*tables)


def _int32_vector(t, name, length=None):
    if (
        t.dtype != torch.int32
        or t.dim() != 1
        or not t.is_contiguous()
        or not t.is_cuda
        or (length is not None and t.shape[0] != length)
        or t.shape[0] == 0
    ):
        raise ValueError(
            f"{name} must be a contiguous non-empty CUDA int32 vector"
            + (f" of {length}" if length is not None else "")
        )


def gdp_conv_replay_materialize(
    state_ptrs: torch.Tensor,
    state_slot_strides: torch.Tensor,
    k_hist_ptrs: torch.Tensor,
    k_hist_slot_strides: torch.Tensor,
    u_hist_ptrs: torch.Tensor,
    u_hist_slot_strides: torch.Tensor,
    g_hist_ptrs: torch.Tensor,
    g_hist_slot_strides: torch.Tensor,
    conv_state_ptrs: torch.Tensor,
    conv_state_slot_strides: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    ring_start: torch.Tensor,
    replay_prefix_len: torch.Tensor,
    active_request_indices: torch.Tensor,
    num_active: torch.Tensor | None = None,
    *,
    num_heads: int,
    hist_slots: int,
    conv_rows: int,
    state_dtype: torch.dtype = torch.float16,
    hist_layout: str = "banked",
    hist_bank: torch.Tensor | None = None,
    null_block_id: int = -1,
    rand_seed: torch.Tensor | None = None,
    stochastic_rounding: str | None = None,
    max_ctas: int | None = None,
) -> None:
    """Materialize GDP replay states for prefix caching (the gdp_conv_replay counterpart of FlashInfer's Mamba-2
    `flashinfer.mamba.replayssm_materialize` and GDN `gdn_prefix_materialize`). For every request b selected by
    `active_request_indices`, every layer l and head h, it publishes into pool slot dst_slots[l, b] of the layer's
    pools:
      - the state after the first m = replay_prefix_len[b] history entries of source slot src_slots[l, b]: its
        checkpoint replayed through those entries, S_m = exp(g[m-1]) S_0 + sum_{s<m} exp(g[m-1] - g[s]) U_s^T K_s
        ([64, 128] = V x K, as stored; the decode flush's fold with m entries);
      - the conv window copy: the conv inputs of the 3 positions before that point, copied out of the source's conv
        ring into rows 0..2 of the destination conv line (gdp_conv_replay's "fresh after prefill" form). These are 3
        history rows gdp_conv_replay already wrote; nothing is computed. A framework's generic conv snapshot does
        not know the op's token-major conv ring, so the materializer copies it.
    A request that then starts from the destination with all-zero trackers (ring_start = hist_len = hist_bank = 0)
    continues exactly there. Sources (checkpoint, history buffers, conv rows) are only read; trackers are not touched.

    Tables (int64 [L]; `gdp_conv_replay_materialize_tables` builds them from per-layer tensors): base address and slot
    (dim-0) stride in elements of each layer's state [pool, H, 64, 128] (FP16 / BF16 / FP32), K history buffer
    [pool, H, R, 3, 128] FP16, U history [pool, H, R, 3, 64] FP16, g history [pool, H, R] FP32 (banked:
    [pool, H, 2, S, ...] with adjacent banks, the same memory as R = 2 S slots) and conv state [lines, R_c, 704 H]
    BF16. All layers share H, the slot count, R_c and the state dtype. 16-B aligned bases and strides; the tables
    themselves contiguous.

    Metadata (CUDA int32, contiguous):
      src_slots, dst_slots   [L, B], as Mamba-2's (GDN's [B] is the L = 1 case): source and destination pool slot per
                             layer and request (conv lines use the same ids).
      ring_start             [B]: the request's `ring_start` tracker after the step's tracker commit (Mamba-2's
                             ring_start; GDN: cache_base). canonical: history entry j at slot (ring_start + j)
                             mod R (wrapping); the same cursor positions the conv ring (rows mod R_c),
                             so it is the unreduced tracker in [0, M), M = ring_start_modulus(R, R_c, "canonical")
                             (= R whenever R_c divides R, e.g. R = 24, R_c = 12 (T = 8) or R = 16, R_c = 8 (T = 4)).
                             banked: it
                             positions the conv ring only; the history is at slot
                             S hist_bank + j.
      replay_prefix_len      [B]: m, as Mamba-2's (GDN: count): 0 <= m <= the source's hist_len (<= 16). 0 copies the
                             checkpoint exactly.
      active_request_indices [B], as Mamba-2's and GDN's: the selected request indices (each < B, each once, any
                             order), then -1 entries.
      num_active             optional CUDA int32 [1], GDN's device scalar: the number of selected entries (at least the
                             live ones; clamped to B). Given: the walk covers the first num_active entries and skips
                             -1 entries (GDN's contract). None: the walk ends at the first -1 (Mamba-2's contract, a
                             full -1 suffix). A call with num_active = 0 (or, without num_active, a leading -1)
                             costs one launch whose CTAs exit at once; a positive num_active walks its entries, holes
                             included.
      hist_bank              [B], banked only: the request's post-commit bank word (history entry j at slot
                             S hist_bank + j).
    Skipped rows (nothing written, no error; Mamba-2's and GDN's rule): a (request, layer) with src or dst
    <= null_block_id (the package's padding rule, gdp_conv_replay's null_block_id; Mamba-2 skips == pad_slot_id, GDN
    negative slots), and a request with m < 0 or m > min(16, R) (canonical) / min(16, S) (banked), the longest
    history the buffers hold (Mamba-2: count > max_window, GDN: count > 16). m <= the source's hist_len cannot be
    checked on the device and is the caller's contract (a larger m within those bounds publishes an unspecified
    state).

    Use the trackers that match the source's history buffers and checkpoint: after gdp_conv_replay's tracker commit
    (its ring_start / hist_len / hist_bank update), or before the step; never between a flush step's kernels and its
    commit. The conv window (positions ring_start + m + i, i = 0..2) must still be in the source's conv ring (its last
    R_c positions); after the step that appended them this holds for every m > hist_len - accepted (R_c >= T + 2), e.g.
    the block boundaries a prefix cache publishes after a step.
    Destinations must differ from every source slot of the call and from each other, except an in-place publish
    (dst == src): valid only with m == the source's post-commit hist_len, the whole history (e.g. vLLM's align
    prefix-caching lifecycle when the live block is the boundary block), after which the caller zeroes the slot's
    trackers. With m < hist_len the entries
    m..hist_len-1 would be lost: g is cumulative from the old checkpoint, the banked origin is unchanged, and conv rows
    0..2, which may be live conv-state rows, are overwritten.

    Rounding: gdp_conv_replay's checkpoint-fold options, with the same names and modes. rand_seed (CUDA int64 [1], a
    fresh value per call, e.g. the step's gdp_conv_replay rand_seed; recommended with an FP16 / BF16 state) selects
    stochastic rounding: the published FP16 / BF16 state is rounded with one 32-bit random value shared by every
    element, the 32 low bits of rand_seed; the even key of a pair takes the low half-word, the odd key the high one
    (FP16: bits 0-12 and 16-28; BF16: all 32). None (default): round to nearest. stochastic_rounding is the mode
    selector, a str or None: None (default) follows rand_seed; "shared_value" requires rand_seed with an FP16 / BF16
    state (ValueError otherwise); "none" rounds to nearest, rand_seed ignored. Philox is not supported; any other value
    raises (TypeError if not a str or None, ValueError for an unknown string). An FP32 state is never rounded
    (rand_seed ignored; the mode is still validated); m = 0 copies exactly.

    Fold: tcgen05 MMAs of FP16 operands, K as stored and w_s U rounded once to FP16 (an FP32 state adds the FP16 lo
    part, a second pass), the decode flush's operands, with FP32 accumulation, then exp(g[m-1]) S_0 + that in FP32 and
    one rounding. The published state is not bit-identical to the checkpoint a decode flush at the same position stores
    (the decode fold splits the keys into halves with A in TMEM, another accumulation order); both are within the
    package's checkpoint-fold tolerance of the FP64 replay.

    Options (compile-time; one build per combination): num_heads (H), hist_slots (the history buffers' slot count:
    R = k_hist.shape[2] canonical, S = k_hist.shape[3] per bank banked; at most gdp_conv_replay's maximum
    hist_slots(8, hist_layout), S 16 / R 24), conv_rows (R_c, at most 12),
    state_dtype,
    hist_layout ("banked" / "canonical"), null_block_id (>= -1; e.g. 0 for a framework that pads with block id 0),
    stochastic_rounding,
    whether num_active is given, max_ctas (the grid; default one CTA per SM: 148 on a B200; any grid computes every
    selected item). The grid is independent of B, L and H, so it is not a recompile trigger. One CTA per SM by default
    because every CTA of a kernel that can allocate TMEM costs launch time even if it exits at once; that CTA runs
    GROUPS (3) items at a time, one per 128-thread group, for the throughput of calls that publish many requests. A
    grid above the SM count runs one item per CTA (up to 4 CTAs per SM: a build with a register bound for 4 resident
    CTAs).

    hist_layout is the layout of the source history buffers: the one every gdp_conv_replay call on them passes.

    Graph capture: no host sync, no allocation (the grid depends on max_ctas and the device only). Warm up (compile)
    before capture. Device-side values are not checked (out-of-range slots or bank words are undefined behaviour).
    L * H * B must be below 2^31 (the kernel's int32 work counter; ValueError otherwise).
    """
    # validated for every state dtype (FP32 ignores it)
    sr_mode = stochastic_rounding_enabled(stochastic_rounding, rand_seed)
    if hist_layout not in RING_LAYOUTS:
        raise ValueError(f"hist_layout: one of {RING_LAYOUTS}")
    dtype_name = str(state_dtype).removeprefix("torch.")
    if dtype_name not in STATE_DTYPES:
        raise ValueError(f"state_dtype: one of {STATE_DTYPES}")
    banked = hist_layout == "banked"
    heads, slots, conv_rows = int(num_heads), int(hist_slots), int(conv_rows)
    max_slots, max_rows = min_ring_slots(8, hist_layout) // (2 if banked else 1), CONV_STATE_ROWS[8]
    if (
        heads < 1
        or not (1 if banked else 2) <= slots <= max_slots
        or not 3 <= conv_rows <= max_rows
    ):
        raise ValueError(
            f"num_heads >= 1, hist_slots {'1' if banked else '2'}..{max_slots} (the maximum: "
            f"hist_slots(8, {hist_layout!r})), conv_rows 3..{max_rows} (the maximum: conv_state_rows(8))"
        )
    R = (
        2 * slots if banked else slots
    )  # the kernel's ring slots (banked: both banks, bank k at S k)
    if isinstance(null_block_id, bool) or not isinstance(null_block_id, int) or null_block_id < -1:
        raise ValueError("null_block_id: an int >= -1")
    tables = [
        state_ptrs,
        state_slot_strides,
        k_hist_ptrs,
        k_hist_slot_strides,
        u_hist_ptrs,
        u_hist_slot_strides,
        g_hist_ptrs,
        g_hist_slot_strides,
        conv_state_ptrs,
        conv_state_slot_strides,
    ]
    layers = (
        state_ptrs.shape[0] if isinstance(state_ptrs, torch.Tensor) and state_ptrs.dim() == 1 else 0
    )
    for t in tables:
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.int64
            or tuple(t.shape) != (layers,)
            or not t.is_contiguous()
            or not t.is_cuda
            or layers == 0
        ):
            # (the kernel reads layer l's entry at table + 8 l)
            raise ValueError(
                "pointer / stride tables (conv state included): contiguous CUDA int64 [L] each, L >= 1"
            )
    device = state_ptrs.device
    if not isinstance(ring_start, torch.Tensor):
        raise ValueError("ring_start must be a contiguous non-empty CUDA int32 vector")
    batch = ring_start.shape[0] if ring_start.dim() == 1 else 0
    _int32_vector(ring_start, "ring_start")
    _int32_vector(replay_prefix_len, "replay_prefix_len", batch)
    _int32_vector(active_request_indices, "active_request_indices", batch)
    if num_active is not None:
        _int32_vector(num_active, "num_active", 1)
    for t, name in ((src_slots, "src_slots"), (dst_slots, "dst_slots")):
        if (
            t.dtype != torch.int32
            or tuple(t.shape) != (layers, batch)
            or not t.is_contiguous()
            or not t.is_cuda
        ):
            raise ValueError(
                f"{name} must be a contiguous CUDA int32 [L, B] = [{layers}, {batch}] tensor"
            )
    if layers * heads * batch >= 1 << 31:
        raise ValueError("L * H * B must be below 2^31 (the kernel's int32 work counter)")
    if banked:
        if hist_bank is None:
            raise ValueError("hist_layout='banked': hist_bank (int32 [B]) is required")
        _int32_vector(hist_bank, "hist_bank", batch)
    elif hist_bank is not None:
        raise ValueError("hist_bank is for hist_layout='banked' only")
    stochastic = check_rand_seed(sr_mode, rand_seed, dtype_name)
    seed = rand_seed
    if stochastic and (seed.dtype != torch.int64 or tuple(seed.shape) != (1,) or not seed.is_cuda):
        raise ValueError(
            "rand_seed must be a CUDA int64 [1] tensor (gdp_conv_replay's rand_seed; rand_seed=None rounds "
            "to nearest)"
        )
    metadata = (
        [src_slots, dst_slots, ring_start, replay_prefix_len, active_request_indices]
        + ([num_active] if num_active is not None else [])
        + ([hist_bank] if banked else [])
        + ([seed] if stochastic else [])
    )
    if any(t.device != device for t in tables + metadata):
        raise ValueError("all tensors must share one CUDA device")
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((10, 0), (10, 3), (10, 7)):
        raise ValueError("SM100/SM103/SM107 required")
    sms = torch.cuda.get_device_properties(
        device
    ).multi_processor_count  # default: one CTA per SM (see max_ctas)
    # The grid does not depend on B, L or H (grid-strided: any grid computes every item), so one compile serves every
    # batch size; CTAs past the work exit at once.
    grid = max(1, int(max_ctas) if max_ctas else sms)
    ctas_per_sm = SLOTS_PER_SM if grid > sms else 1
    groups = (
        GROUPS if grid <= sms else 1
    )  # several items per CTA on a grid of at most one CTA per SM
    key = (
        capability,
        heads,
        R,
        hist_layout,
        dtype_name,
        conv_rows,
        null_block_id,
        stochastic,
        num_active is not None,
        grid,
        ctas_per_sm,
        groups,
    )
    args = _args(
        tables,
        src_slots,
        dst_slots,
        ring_start,
        replay_prefix_len,
        active_request_indices,
        num_active if num_active is not None else ring_start,
        hist_bank if banked else ring_start,
        seed if stochastic else ring_start,
    )
    with torch.cuda.device(device):
        stm = stream_of(device)
        if key not in _COMPILED:
            kernel = MaterializeKernel(
                heads=heads,
                ring_slots=R,
                ring_layout=hist_layout,
                state_dtype=dtype_name,
                conv_rows=conv_rows,
                null_block_id=null_block_id,
                stochastic_rounding=stochastic,
                has_num_active=num_active is not None,
                grid_ctas=grid,
                ctas_per_sm=ctas_per_sm,
                groups=groups,
            )
            _COMPILED[key] = compile_kernel(
                kernel,
                compile_arch(capability),
                *args,
                Int32(layers),
                Int32(batch),
                stm,
                tvm_ffi=False,
                cache_key=("materialize", key),
            )
        _COMPILED[key](*args, Int32(layers), Int32(batch), stm)


def _args(tables, src, dst, ring_start, prefix, active, num_active, bank, seed):
    """Kernel pointers. Unused ones (num_active without the scalar, bank for canonical rings, seed without stochastic
    rounding) take ring_start's address and are never read."""
    p = lambda t, dt, align: make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)  # noqa: E731
    return (
        *(p(t, cutlass.Int64, 8) for t in tables),
        p(src, Int32, 4),
        p(dst, Int32, 4),
        p(ring_start, Int32, 4),
        p(prefix, Int32, 4),
        p(active, Int32, 4),
        p(num_active, Int32, 4),
        p(bank, Int32, 4),
        p(seed, cutlass.Int64 if seed.dtype == torch.int64 else Int32, seed.element_size()),
    )
