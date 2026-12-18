# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay GDP: the kernel behind the separate conv (conv.py), for T = 1..8.

  inputs   q      [B, T, H, 128]     FP16, normalized and scaled by the conv (the GDP applies no q scale)
           v      [B, T, H, 3, 64]   FP16
           k_ring [pool, H, R, 3, 128] FP16 normalized K ring; the conv has written this step's window tokens at slots
                                     (ring_start + P + t) mod R, t < valid_len (the GDP reads them, never writes K)
           log_alpha [B, T, H] / beta [B, T, H, 3] FP32; state [pool, H, 64, 128] FP16 / BF16 / FP32 checkpoint
           (compile-time state_dtype, gdp_stages.STATE_DTYPES); u_ring FP16,
           g_ring FP32; state_indices / hist_len (P) / ring_start / valid_len int32 [B]; seed int64 [1] (stochastic
           rounding)
  outputs  out [B, T, H, 64] BF16 (+0 in the rows of tokens >= valid_len and of padding requests), U-ring append
           (FP16, valid tokens), g-ring append, checkpoint on flush (P >= flush_min).

One CTA of 192 threads per (request, head) item. W0 loads Q and the new K window into X with TMA, stages old K and
the state, and forms the coefficient panel and the inverse. A K window that wraps the ring is loaded one token at a
time; on launches of 1-2 waves, an item with valid_len < T also loads K and Q one token at a time (see below). W1
stages old U and V and issues the tcgen05 Grams (new: TS M128 N16/N24; non-flush history: N24 on the FP16 ring rows),
R, H and the fold. Math warps 2..5 run the gates, D, the fold drain, the solve and the epilogue.

T (compile-time, from q.shape[1]) sets the TMA boxes and the panel: T <= 4 uses the compact 16-target panel (K rows
0..3T-1, Q rows from max(3T, 8): at T1 / T2 the K rows 3T..7 are padding), T >= 5 the 24 + 8-row panel; the rows of
absent tokens are zeroed once per CTA and never rewritten (gdp_stages.GdpStages documents the attributes). Buffers,
rings and metadata stay at the native T.
Rows with valid_len < T also load X by TMA. On launches of more than 2 waves they take the same boxes as full rows,
W1 zeroes the SX rows of their tokens >= valid_len after the load, V's rows of those tokens arrive as zero-filled
copies, and one solve / epilogue serves every row (only the stores see valid_len; GdpStages.short_one_copy). On 1-2
wave launches their K window and Q rows come token by token (the boxes of tokens >= valid_len are out of bounds, so
TMA writes zeros), and a masked copy of the solve and epilogue runs them.

Launch shapes (compile-time choices from B * H and the resident slots, made on the host: gdp_batch_plan; B itself is a
run-time value):
  B * H <= resident slots: one item per CTA. W0 issues the history loads (old K, checkpoint) before its PDL wait and
    item 0's X right after it.
  Larger: CLC (cluster launch control) claims items. Up to 2 waves, W0 issues the first item's history loads before
    its wait; above 2 waves, only the first item's checkpoint TMA.
  Off the one-item-per-CTA path the thread-produced per-item signals are named barriers (gdp_stages.py NBAR_*).
Options (compile-time): see prepare_gdp. W0's CLC loop top has no proxy fence, and banked rings compile no K-window
wrap test.
PDL: every role executes its own griddepcontrol.wait before its first read of a conv output. With launch_dependents
(and pdl), W0 triggers the dependents when it starts an item in the launch's last wave; otherwise they start when the
kernel finishes.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Boolean, Float16, Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync

from ._umma import U
from .gated_norm import EPILOGUE_IMPLS
from .gdp_stages import (
    DEFAULT_FLUSH_MIN,
    ITEM_END,
    MB_BASE,
    MB_HIST_LEN,
    MB_NEXT_ITEM,
    MB_OPAQUE_ZERO,
    MB_SLOT,
    MB_VALID_LEN,
    RING_LAYOUTS,
    STATE_DTYPES,
    GdpStages,
    min_ring_slots,
)
from .host import (
    SLOTS_PER_SM,
    check_gated_norm,
    check_gdp_tensors,
    compile_arch,
    compile_ffi,
    env_stream,
    is_aligned_strided,
    layout_key,
    norm_call_args,
    norm_tensors,
    one_slot_dense,
    resident_slots,
    run_time_views,
    wide_rows,
)
from .ops import sel, tma_copy

# EVICT_FIRST applies on launches of more than 2 and at most this many waves of resident CTA slots: it is faster up to
# about 17 waves and slower at 69 (B200, T8).
EVICT_FIRST_WAVES = 18
# The replay GDP's batch plan (GdpStages.batch_plan): every build choice that depends on the item count B H.
BATCH_PLAN_FIELDS = (
    "clc",
    "evict_first",
    "history_before_wait",
    "short_one_copy",
    "unified_staging",
    "wide_rows",
)


def gdp_batch_plan(items, slots, tokens=8, state_evict_first=False, wide=()):
    """The replay GDP's B-derived build choices for a launch of `items` = B H items on a device with `slots` resident
    CTA slots, as ((name, value), ...) sorted (BATCH_PLAN_FIELDS; a compile-key part, so B is a run-time value):
      clc                  items > slots: CLC claims; else the small-batch path (one item per CTA)
      history_before_wait  items <= 2 x slots: W0's history loads before its PDL wait (else only the checkpoint TMA)
      evict_first          state_evict_first and 2 x slots < items <= EVICT_FIRST_WAVES x slots
      short_one_copy       items > 2 x slots (GdpStages.short_one_copy)
      unified_staging      T < 8 (GdpReplayKernel.unified_staging) and items > SMs
      wide_rows            the batch tensors spanning >= 2^31 elements (ops.wide_index)"""
    assert 0 < items < ITEM_END, "item count out of the item loops' range (gdp_stages.ITEM_END)"
    plan = dict(
        clc=items > slots,
        history_before_wait=items <= 2 * slots,
        evict_first=bool(state_evict_first) and 2 * slots < items <= EVICT_FIRST_WAVES * slots,
        short_one_copy=items > 2 * slots,
        unified_staging=tokens < 8 and items > slots // SLOTS_PER_SM,
        wide_rows=tuple(sorted(wide)),
    )
    return tuple(sorted(plan.items()))


class GdpReplayKernel(GdpStages):
    # Output rows the kernel does not compute (padding requests, tokens >= valid_len) are stored as +0.
    zero_inactive_out = True
    mailbox_words = 0
    raw_gates = False
    # The non-flush history-Gram SC store runs on math warp 3 (GdpStages.hist_gram_warp), since warp 2 builds the
    # gate tables in this kernel.
    hist_gram_warp = 3
    w0_pdl_wait = False

    def __init__(
        self,
        ring_slots: int,
        stochastic_rounding: bool,
        write_diagnostic_fp32_u: bool = False,
        *,
        tokens: int = 8,
        batch_plan: tuple,
        resident_slots: int,
        column_inverse: bool = False,
        inverse_packed_f32x2: bool = False,
        state_evict_first: bool = False,
        min_blocks: int = 4,
        pdl: bool = False,
        ring_layout: str = "canonical",
        ring_start_modulus: int | None = None,
        inverse_branchless_select: bool = False,
        state_dtype: str = "float16",
        null_block_id: int = -1,
        gated_norm_eps: float | None = None,
        gated_norm_impl: str = "epilogue_lanes",
        launch_dependents: bool = False,
        release_qv: bool = False,
    ):
        if not 1 <= tokens <= 8:
            raise ValueError("tokens: 1 <= T <= 8")
        if (
            ring_layout not in RING_LAYOUTS
            or ring_slots < min_ring_slots(tokens, ring_layout)
            or (ring_layout == "banked" and ring_slots % 2)
        ):
            raise ValueError(
                "ring_layout: canonical with R >= 8 + 2T, or banked with R = 2 S, S >= 8 + T"
            )
        if ring_start_modulus is not None and (
            ring_layout != "canonical" or ring_start_modulus % ring_slots
        ):
            raise ValueError("ring_start_modulus: canonical only, a multiple of R")
        if state_dtype not in STATE_DTYPES:
            raise ValueError(f"state_dtype: one of {STATE_DTYPES}")
        if null_block_id < -1:
            raise ValueError("null_block_id: >= -1")
        self.null_block_id = null_block_id
        # batch_plan: the launch's B-derived build choices (gdp_batch_plan; GdpStages.batch_plan). B itself is a
        # run-time value (q.shape[0]): the grid, the item loops' bound and the batch tensors' extents.
        self.batch_plan = dict(batch_plan)
        assert set(self.batch_plan) == set(BATCH_PLAN_FIELDS), batch_plan
        # small_batch: one item per resident CTA (no CLC).
        small_batch = not self.batch_plan["clc"]
        # The epilogue's gated RMSNorm (GdpStages.gated_norm_eps / gated_norm_impl; None = off).
        self.gated_norm_eps = None if gated_norm_eps is None else float(gated_norm_eps)
        self.gated_norm_impl = gated_norm_impl
        self.launch_dependents = bool(launch_dependents)
        # GdpStages.release_qv: CLC launches only (a small-batch launch's lines are left as they are).
        self.release_qv = bool(release_qv) and not small_batch
        self.ring_layout = ring_layout
        self.ring_start_modulus = ring_start_modulus
        self.state_dtype = state_dtype
        self.ring_slots, self.write_diagnostic_fp32_u = ring_slots, write_diagnostic_fp32_u
        self.stochastic_rounding = bool(stochastic_rounding)
        self.tokens = tokens
        # Layouts set by T: the compact panel at T <= 4, the unified old-K / old-U staging at T < 8 (the forms
        # tuned at T3-7; T1 / T2 compile the T3 / T4 forms).
        self.compact_panel = tokens <= 4
        self.unified_staging = tokens < 8
        self.column_inverse = column_inverse
        self.inverse_packed_f32x2 = inverse_packed_f32x2 and column_inverse
        self.inverse_branchless_select = inverse_branchless_select and column_inverse
        # state_evict_first takes effect on > 2- and <= EVICT_FIRST_WAVES-wave launches only.
        self.state_evict_first = state_evict_first
        self.resident_slots, self.small_batch = resident_slots, small_batch
        # Short windows on launches of more than 2 waves: one solve / epilogue copy (GdpStages.short_one_copy).
        self.short_one_copy = bool(self.batch_plan["short_one_copy"])
        self.min_blocks = min_blocks
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        q,
        v,
        log_alpha,
        beta,
        state,
        state_indices,
        out,
        diagnostic_u,
        k_ring,
        u_ring,
        g_ring,
        hist_len,
        ring_start,
        valid_len,
        seed,
        flush_min: Int32,
        stream,
        norm_z=None,
        norm_w=None,
    ):
        # (float32 state: no checkpoint TMA, the math warps read and write it; the atoms are built on the state's bytes
        # viewed as FP16 only to fill the kernel's parameter list and are never used.)
        state_view = state if self.state_dtype != "float32" else cute.recast_tensor(state, Float16)
        tma_state_load = self._state_tma(state_view, cpasync.CopyBulkTensorTileG2SOp())
        tma_state_store = self._state_tma(state_view, cpasync.CopyBulkTensorTileS2GOp())
        # The K window is read straight from the FP16 K ring. k_window: box (1, 1, T, 3, 64) = T ring slots x 3
        # updates x one 64-key half over the ring's (slot, head, ring slot, update, key) modes; k_token: box
        # (1, 1, 1, 3, 64) = one token, for windows that wrap the ring. SMEM rows are 3t + u, 64 FP16 keys = 128 B per
        # row, SW128 (SX's pattern).
        T = self.tokens
        k_window_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((1, 1, T, 3, (64, 1)), stride=(0, 0, 192, 64, (1, 1536))),
        )
        k_token_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((1, 1, 1, 3, (64, 1)), stride=(0, 0, 192, 64, (1, 1536))),
        )
        q_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((1, T, 1, (64, 1)), stride=(0, 64, 0, (1, 512))),
        )
        k_ring_halves = cute.logical_divide(k_ring, (None, None, None, None, 64))
        tma_k_window = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            k_ring_halves,
            k_window_layout,
            cta_tiler=(1, 1, T, 3, 64),
        )
        tma_k_token = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            k_ring_halves,
            k_token_layout,
            cta_tiler=(1, 1, 1, 3, 64),
        )
        tma_q = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            cute.logical_divide(q, (None, None, None, 64)),
            q_layout,
            cta_tiler=(1, T, 1, 64),
        )
        # q_token: box (1, 1, 1, 64) = one query row's key half, for windows with valid_len < T.
        q_token_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((1, 1, 1, (64, 1)), stride=(0, 64, 0, (1, 512))),
        )
        tma_q_token = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            cute.logical_divide(q, (None, None, None, 64)),
            q_token_layout,
            cta_tiler=(1, 1, 1, 64),
        )
        tiled_mma_r, tiled_mma_h, tiled_mma_fold, tiled_mma_hist_gram, tiled_mma_new_gram = (
            self._make_tiled_mmas()
        )
        self.kernel(
            q,
            v,
            log_alpha,
            beta,
            state,
            state_indices,
            out,
            diagnostic_u,
            k_ring,
            u_ring,
            g_ring,
            hist_len,
            ring_start,
            valid_len,
            seed,
            flush_min,
            tma_state_load,
            tma_state_store,
            tma_k_window,
            tma_k_token,
            tma_q,
            tma_q_token,
            tiled_mma_r,
            tiled_mma_h,
            tiled_mma_fold,
            tiled_mma_hist_gram,
            tiled_mma_new_gram,
            norm_z,
            norm_w,
        ).launch(
            grid=(q.shape[0] * q.shape[2], 1, 1),
            block=(192, 1, 1),
            min_blocks_per_mp=self.min_blocks,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def _issue_x(
        self,
        sX,
        tma_k_window,
        tma_k_token,
        tma_q,
        tma_q_token,
        x_full,
        batch_idx,
        head_idx,
        slot,
        base,
        hist_len,
        valid_len,
        lane,
        opaque_zero,
        evict_first: cutlass.Constexpr = False,
        flush_min=None,
    ):
        """The item's X tile into SX by TMA: K rows 3t + u from the K-ring window (slots (base + hist_len + t) mod R,
        the conv's normalized FP16 K), Q rows from query_row (q_buf, normalized and scaled FP16), for every valid_len.

        The K and Q rows of a token t >= valid_len must be +0: the ring and q_buf hold stale (possibly non-finite)
        data there, and exact-zero panel entries multiply them in the solve's k8 blocks (dead K sources everywhere;
        the compact panel's query rows are sources of block 1), so a NaN would reach live targets. short_one_copy's
        unmasked solve also needs them +0. On launches of more
        than 2 waves (short_one_copy) the boxes do not depend on valid_len (T-slot K boxes unless the window wraps, the
        T-row Q box) and W1 zeroes the dead rows after x_full (GdpStages._zero_short_x). Otherwise a window with
        valid_len < T is issued token by token, K and Q, and a dead token's boxes start at key 64 of their 64-key half:
        the innermost tensor-map dimension (extent 64, never merged or dropped, unlike a size-1 batch or pool mode), so
        the whole box is out of bounds and TMA fills it with zeros (the full box still counts toward the transaction
        bytes). x_full counts 32 arrivals per item: lane 0 with expect_tx 1024 T bytes, 31 plain arrivals.
        """
        # SX base rebuilt from the per-item opaque zero (as W1's descriptor bases): the box destinations are SMEM
        # constants that ptxas would otherwise hoist out of the item loop (uniform-register spills).
        x_base = cute.recast_ptr(
            cute.make_ptr(
                Float16,
                sX.iterator.toint() + opaque_zero,
                cute.AddressSpace.smem,
                assumed_align=1024,
            ),
            swizzle_=cute.make_swizzle(3, 4, 3),
        )
        if cutlass.const_expr(self.small_batch):
            cpasync.prefetch_descriptor(tma_k_window.atom)
            cpasync.prefetch_descriptor(tma_q.atom)
            cpasync.prefetch_descriptor(tma_q_token.atom)
        # Off the small-batch path the K-window and Q descriptors are prefetched once per CTA, in W0's prologue.
        if lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(x_full, 1024 * self.tokens)
        else:
            cute.arch.mbarrier_arrive(x_full)
        # Window start slot: canonical (base + P) mod R, banked the append slot of the bank (never wrapping).
        window_slot0 = self._append_slot0(base, hist_len, flush_min)
        # K rows 3t + u of key half h land at SX + 2048 h + 192 t (elements); Q rows at 64 * query_row. Every box
        # destination is 128-B aligned and the SW128 swizzle is address-based, so the per-token boxes write the same
        # bytes as one T-slot box.
        # short_one_copy: every unwrapped window takes the T-slot boxes and every window the T-row Q box, whatever
        # valid_len; W1 zeroes the rows of tokens >= valid_len after x_full (GdpStages._zero_short_x). A wrapped window
        # still goes token by token, with every token's keys.
        # Banked: window_slot0 <= S + 8 and S >= 8 + T, so the window always fits (no wrap test is compiled).
        # Canonical: the window wraps when window_slot0 + T > R.
        if cutlass.const_expr(self.banked):
            window_fits = True
        else:
            window_fits = window_slot0 + self.tokens <= self.ring_slots
        if window_fits and (self.short_one_copy or valid_len == self.tokens):
            window = cute.domain_offset((0, 0, window_slot0, 0, (0, 0)), tma_k_window.tma_tensor)
            for half in cutlass.range_constexpr(2):
                tma_copy(
                    tma_k_window.atom,
                    cute.local_tile(
                        window[slot, head_idx, None, None, (None, half)],
                        (self.tokens, 3, 64),
                        (0, 0, 0),
                    ),
                    cute.make_tensor(x_base + half * 2048, tma_k_window.smem_layout.outer),
                    x_full,
                    evict_first=evict_first,
                )
        else:
            # Wrapped or short window: token by token (2T boxes of 3 x 64 FP16), a rolled loop (T iterations x 2
            # halves). A token >= valid_len reads keys 64..127 of its half: out of bounds, zero-filled.
            if cutlass.const_expr(self.small_batch):
                cpasync.prefetch_descriptor(tma_k_token.atom)
            for token in cutlass.range(self.tokens, unroll=1):
                ring_slot = self._ring_wrap(window_slot0 + token)
                dead_key = sel(token < valid_len, 0, 64, Int32)
                if cutlass.const_expr(self.short_one_copy):
                    dead_key = Int32(0)
                window = cute.domain_offset(
                    (0, 0, ring_slot, 0, (dead_key, 0)), tma_k_token.tma_tensor
                )
                for half in cutlass.range_constexpr(2):
                    tma_copy(
                        tma_k_token.atom,
                        cute.local_tile(
                            window[slot, head_idx, None, None, (None, half)], (1, 3, 64), (0, 0, 0)
                        ),
                        cute.make_tensor(
                            x_base + (half * 2048 + token * 192), tma_k_token.smem_layout.outer
                        ),
                        x_full,
                        evict_first=evict_first,
                    )
        if self.short_one_copy or valid_len == self.tokens:
            for half in cutlass.range_constexpr(2):
                tma_copy(
                    tma_q.atom,
                    tma_q.tma_tensor[batch_idx, None, head_idx, (None, half)],
                    cute.make_tensor(
                        x_base + half * 2048 + 64 * self.query_row, tma_q.smem_layout.outer
                    ),
                    x_full,
                    evict_first=evict_first,
                )
        else:
            # Short window: query rows token by token; a token >= valid_len reads keys 64..127 of its half (out of
            # bounds, zero-filled).
            for token in cutlass.range(self.tokens, unroll=1):
                dead_key = sel(token < valid_len, 0, 64, Int32)
                q_rows = cute.domain_offset((0, token, 0, (dead_key, 0)), tma_q_token.tma_tensor)
                for half in cutlass.range_constexpr(2):
                    tma_copy(
                        tma_q_token.atom,
                        cute.local_tile(
                            q_rows[batch_idx, None, head_idx, (None, half)], (1, 64), (0, 0)
                        ),
                        cute.make_tensor(
                            x_base + (half * 2048 + 64 * self.query_row + 64 * token),
                            tma_q_token.smem_layout.outer,
                        ),
                        x_full,
                        evict_first=evict_first,
                    )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        v: cute.Tensor,
        log_alpha: cute.Tensor,
        beta: cute.Tensor,
        state: cute.Tensor,
        state_indices: cute.Tensor,
        out: cute.Tensor,
        diagnostic_u: cute.Tensor,
        k_ring: cute.Tensor,
        u_ring: cute.Tensor,
        g_ring: cute.Tensor,
        hist_len: cute.Tensor,
        ring_start: cute.Tensor,
        valid_len: cute.Tensor,
        seed: cute.Tensor,
        flush_min: Int32,
        tma_state_load: cpasync.TmaInfo,
        tma_state_store: cpasync.TmaInfo,
        tma_k_window: cpasync.TmaInfo,
        tma_k_token: cpasync.TmaInfo,
        tma_q: cpasync.TmaInfo,
        tma_q_token: cpasync.TmaInfo,
        tiled_mma_r: cute.TiledMma,
        tiled_mma_h: cute.TiledMma,
        tiled_mma_fold: cute.TiledMma,
        tiled_mma_hist_gram: cute.TiledMma,
        tiled_mma_new_gram: cute.TiledMma,
        norm_z,
        norm_w,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        first_item, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(tidx // 32)
        # Linear item = batch * heads + head (a request's heads are adjacent items).
        num_heads = q.shape[2]
        # The item count B H: a run-time value (the grid; the last-wave test; the CLC loops end at ITEM_END). The
        # choices that depend on it are the batch plan's (gdp_batch_plan), made on the host.
        num_items = q.shape[0] * num_heads
        # One item per CTA on the small-batch path: the next item, item + grid, does not exist.
        item_stride = num_items
        use_clc = self._clc_enabled()
        loop_end = self._loop_end(use_clc)
        assert self.small_batch or use_clc, "a launch is one item per CTA or claims items by CLC"
        # history_before_wait (launches of at most 2 waves): W0 issues the first item's metadata, old-K and checkpoint
        # loads before its PDL wait; W1 and the math warps wait at their role entry.
        history_before_wait = (not use_clc) or bool(self.batch_plan["history_before_wait"])
        # state_before_wait (more than 2 waves): every role waits after the prologue barrier, and W0 issues only the
        # first item's checkpoint TMA before its wait.
        state_before_wait = not history_before_wait
        # EVICT_FIRST on the X-window and checkpoint TMAs of > 2-wave launches of at most EVICT_FIRST_WAVES waves.
        evict_first = (
            self.state_evict_first and state_before_wait and bool(self.batch_plan["evict_first"])
        )
        smem_plan = self._smem_plan()
        smem, sState, sX, sMailbox, item_retire, tmem_holding_buf = (
            smem_plan[n]
            for n in ("smem", "sState", "sX", "sMailbox", "item_retire", "tmem_holding_buf")
        )
        sX_rows, sX_rows_layout, x_full, state_full, r_done = (
            smem_plan[n] for n in ("sX_rows", "sX_rows_layout", "x_full", "state_full", "r_done")
        )
        clc_resp, clc_mbar = smem_plan["clc_resp"], smem_plan["clc_mbar"]
        # early_x_full (no CLC, i.e. one item per CTA): completion of item 0's early X TMA, issued in W0's prologue
        # after the PDL wait (the window slot needs item 0's ring_start and P) when item 0 is active.
        # Count 32: lane 0's expect_tx (1024 T bytes) + 31 arrivals, as on x_full's TMA path. W1 waits it (parity 0)
        # once per CTA and then completes x_full phase 0 on W0's behalf.
        early_x_full = None
        if cutlass.const_expr(not use_clc):
            early_x_full = smem.allocate_array(Int64, 1)
        ctx = dict(
            smem_plan,
            q=q,
            v=v,
            log_alpha=log_alpha,
            beta=beta,
            out=out,
            diagnostic_u=diagnostic_u,
            k_ring=k_ring,
            u_ring=u_ring,
            g_ring=g_ring,
            seed=seed,
            tma_state_load=tma_state_load,
            tma_state_store=tma_state_store,
            tma_k_window=tma_k_window,
            tma_k_token=tma_k_token,
            tma_q=tma_q,
            tma_q_token=tma_q_token,
            tiled_mma_r=tiled_mma_r,
            tiled_mma_h=tiled_mma_h,
            tiled_mma_fold=tiled_mma_fold,
            tiled_mma_hist_gram=tiled_mma_hist_gram,
            tiled_mma_new_gram=tiled_mma_new_gram,
            state_indices=state_indices,
            hist_len=hist_len,
            ring_start=ring_start,
            valid_len=valid_len,
            num_items=num_items,
            num_heads=num_heads,
            evict_first=evict_first,
        )
        if cutlass.const_expr(self.banked):
            ctx["flush_min"] = flush_min
        if cutlass.const_expr(self.state_narrowed):
            ctx["state"] = state
        if cutlass.const_expr(self.gated_norm_eps is not None):
            ctx["norm_z"], ctx["norm_w"] = norm_z, norm_w
        if cutlass.const_expr(self.small_batch):
            # The small-batch path runs exactly one item per CTA (grid == items, no CLC).
            assert not use_clc
        if warp_idx == 1:
            cute.arch.alloc_tmem(128, tmem_holding_buf)
            cute.arch.relinquish_tmem_alloc_permit()
        if warp_idx == 0:
            first_batch = first_item // num_heads
            first_slot = Int32(state_indices[first_batch])
            first_hist_len = Int32(hist_len[first_batch])
            first_base = Int32(ring_start[first_batch])
            if cutlass.const_expr(self.banked):
                # banked: the ring_start argument carries the request's bank word; the stages take the history origin.
                first_base = self._ring_origin(first_base)
            else:
                first_base = self._ring_cursor(first_base)
            first_valid_len = Int32(valid_len[first_batch])
            # The checkpoint load / store TMA descriptors are prefetched here (prefetch.tensormap only: no data, no
            # ordering), so item 0's checkpoint TMA does not start with a cold descriptor fetch. On the small-batch
            # path the K-window / Q descriptors are prefetched by the X issue (_issue_x). bfloat16: loaded by TMA,
            # stored by the fold drain (no store TMA); float32: no checkpoint TMA.
            if cutlass.const_expr(not self.state_narrowed):
                cpasync.prefetch_descriptor(tma_state_load.atom)
                cpasync.prefetch_descriptor(tma_state_store.atom)
            elif cutlass.const_expr(self.state_dtype == "bfloat16"):
                cpasync.prefetch_descriptor(tma_state_load.atom)
            if cutlass.const_expr(not self.small_batch):
                # Off the small-batch path every TMA descriptor W0 uses is prefetched once per CTA, here. The window
                # descriptors are kernel parameters (no layer data), so they are prefetched before the PDL wait.
                cpasync.prefetch_descriptor(tma_k_window.atom)
                cpasync.prefetch_descriptor(tma_k_token.atom)
                cpasync.prefetch_descriptor(tma_q.atom)
                cpasync.prefetch_descriptor(tma_q_token.atom)
            with cute.arch.elect_one():
                # x_full: 32 W0 lanes per item (the X TMA's expect_tx lane + 31 arrivals).
                self._init_barriers(smem_plan, 32, use_clc)
                if cutlass.const_expr(not use_clc):
                    cute.arch.mbarrier_init(early_x_full, 32)
                cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(history_before_wait):
                # Item 0's history loads (old K, checkpoint) before W0's griddepcontrol.wait. The conv writes only
                # q_buf, v_buf and the K-ring window slots (base + P + t) mod R, which are disjoint from the history
                # slots base .. base + P - 1 since P + T <= R. Item 0's body skips these loads (history_preissued /
                # state_preissued on the small-batch path, history_issued in the loop).
                cute.arch.sync_warp()
                if first_slot >= self.live_min:
                    self._w0_loads(
                        ctx,
                        first_hist_len >= flush_min,
                        first_item % num_heads,
                        first_slot,
                        first_base,
                        first_hist_len,
                        tidx % 32,
                    )
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not use_clc):
                # Item 0's X window, right after the PDL wait (the window slot needs base and P), for an active item
                # 0. SX has no other writer before item 0's X issue (which skips this case) and no reader before
                # x_full(0), which W1 completes after early_x_full(0).
                cute.arch.sync_warp()
                if first_slot >= self.live_min:
                    self._issue_x(
                        sX,
                        tma_k_window,
                        tma_k_token,
                        tma_q,
                        tma_q_token,
                        early_x_full,
                        first_batch,
                        first_item % num_heads,
                        first_slot,
                        first_base,
                        first_hist_len,
                        first_valid_len,
                        tidx % 32,
                        Int32(0),
                        flush_min=flush_min,
                    )
            if tidx == 0:
                sMailbox[MB_SLOT, 0] = first_slot
                sMailbox[MB_HIST_LEN, 0] = first_hist_len
                sMailbox[MB_BASE, 0] = first_base
                sMailbox[MB_VALID_LEN, 0] = first_valid_len
                sMailbox[MB_OPAQUE_ZERO, 0] = Int32(0)
                sMailbox[MB_OPAQUE_ZERO, 1] = Int32(0)
        if cutlass.const_expr(self.tokens < 8):
            if warp_idx >= 2:
                self._zero_dead_x_rows(sX_rows, sX_rows_layout, tidx - 64)
        cute.arch.barrier()
        # Loop cursor = item << 3 | phase bits, identical in every role (all per-item decisions are uniform). Phase
        # bits:
        #   bit0: parity of processed items -> every once-per-item barrier
        #   bit1: parity of processed flush items -> fold_done / fold_free / store_ready, and gram_a_ready (it
        #         completes once per flush item and twice per non-flush item)
        #   bit2: mailbox buffer of the current item
        if warp_idx == 0:
            if cutlass.const_expr(state_before_wait):
                # The first item's checkpoint TMA before W0's PDL wait (the checkpoint is not a layer output). SS has
                # no writer or reader before item 0 in a fresh CTA; a padding item 0 (slot < live_min) issues nothing.
                # Item 0's _w0_item skips it (state_issued).
                first_state_slot = sMailbox[MB_SLOT, 0]
                if first_state_slot >= self.live_min:
                    first_head = first_item % num_heads
                    self._w0_loads(
                        ctx,
                        False,
                        first_head,
                        first_state_slot,
                        Int32(0),
                        Int32(0),
                        tidx % 32,
                        False,
                        True,
                    )
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.small_batch):
                cursor = first_item << 3
                # One item per CTA (grid == items): W0's item body once, without the item loop.
                (
                    mailbox_buf,
                    item,
                    head_idx,
                    batch_idx,
                    slot,
                    item_hist_len,
                    item_base,
                    item_valid_len,
                    tid,
                    opaque_zero,
                ) = self._item_header(sMailbox, cursor, num_heads)
                self._maybe_launch_dependents(item, num_items)
                lane = tid % 32
                flush = item_hist_len >= flush_min
                # The item's X is already in flight (early_x_full): W1 completes x_full.
                next_item = item + item_stride
                next_slot = Int32(-1)
                next_hist_len = Int32(0)
                next_base = Int32(0)
                next_valid_len = Int32(0)
                if next_item < num_items:
                    next_batch = next_item // num_heads
                    next_slot = Int32(state_indices[next_batch])
                    next_hist_len = Int32(hist_len[next_batch])
                    next_base = Int32(ring_start[next_batch])
                    if cutlass.const_expr(self.banked):
                        next_base = self._ring_origin(next_base)
                    else:
                        next_base = self._ring_cursor(next_base)
                    next_valid_len = Int32(valid_len[next_batch])
                if slot >= self.live_min:
                    phase = cursor & 1
                    flush_phase = (cursor >> 1) & 1
                    # Item 0's checkpoint TMA and old-K staging were issued in W0's prologue.
                    self._w0_item(
                        ctx,
                        flush,
                        batch_idx,
                        head_idx,
                        slot,
                        item_base,
                        item_hist_len,
                        item_valid_len,
                        lane,
                        phase,
                        flush_phase,
                        state_preissued=True,
                        history_preissued=True,
                    )
                if lane == 0:
                    self._publish_next(
                        sMailbox,
                        1 - mailbox_buf,
                        next_slot,
                        next_hist_len,
                        next_base,
                        next_valid_len,
                    )
                # Orders lane 0's mailbox stores before the other W0 lanes read them.
                cute.arch.sync_warp()
                cursor = (cursor + item_stride * 8) ^ (
                    Int32(4) | sel(slot >= self.live_min, sel(flush, 3, 1, Int32), 0, Int32)
                )
            else:
                cursor = first_item << 3
                previous_active = Boolean(False)
                clc_phase = Int32(0)
                while cursor < loop_end:
                    (
                        mailbox_buf,
                        item,
                        head_idx,
                        batch_idx,
                        slot,
                        item_hist_len,
                        item_base,
                        item_valid_len,
                        tid,
                        opaque_zero,
                    ) = self._item_header(sMailbox, cursor, num_heads)
                    self._maybe_launch_dependents(item, num_items)
                    lane = tid % 32
                    flush = item_hist_len >= flush_min
                    if cursor != first_item << 3:
                        if previous_active:
                            cute.arch.mbarrier_wait(r_done[1], (cursor & 1) ^ 1)
                            U.fence_after_sync()
                            # No fence.proxy.async here: W0 makes no generic SX access. SX's async-proxy readers
                            # (W1's S2T copy, new Gram, R) reach W0 through tcgen05.commit -> r_done[1], and W1 fences
                            # its own generic SX writes (_zero_short_x) before those readers. A generic SX access by
                            # W0, or an SX reader after r_done[1], would need a fence here.
                    # X first (it needs only the mailbox words), before the next item's metadata loads. SX's last
                    # reader of the previous item is R, waited through r_done[1] above.
                    if slot >= self.live_min:
                        self._issue_x(
                            sX,
                            tma_k_window,
                            tma_k_token,
                            tma_q,
                            tma_q_token,
                            x_full,
                            batch_idx,
                            head_idx,
                            slot,
                            item_base,
                            item_hist_len,
                            item_valid_len,
                            lane,
                            opaque_zero,
                            evict_first,
                            flush_min=flush_min,
                        )
                    # The previous flush item's checkpoint TMA store has finished reading SS (returns at once after a
                    # non-flush item). Placed after this item's X issue, so X never waits on the store, and before any
                    # SS writer.
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    if cursor != first_item << 3:
                        self._retire_item(item_retire, ((cursor >> 2) & 1) ^ 1)
                    # Lane 0 asks the hardware scheduler to cancel one not-yet-launched CTA of this grid (its blockIdx
                    # becomes this CTA's next item). W0 reads the response in the middle of this item
                    # (_claim_next_item), off the critical path. The previous response was read before the last retire
                    # barrier, whose fence.proxy.async orders that read before this async-proxy write.
                    if lane == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(clc_mbar, 16)
                        cute.arch.issue_clc_query(clc_mbar, clc_resp, multicast=False)
                    next_slot = Int32(-1)
                    next_hist_len = Int32(0)
                    next_base = Int32(0)
                    next_valid_len = Int32(0)
                    if slot >= self.live_min:
                        phase = cursor & 1
                        flush_phase = (cursor >> 1) & 1
                        if cutlass.const_expr(history_before_wait):
                            next_slot, next_hist_len, next_base, next_valid_len = self._w0_item(
                                ctx,
                                flush,
                                batch_idx,
                                head_idx,
                                slot,
                                item_base,
                                item_hist_len,
                                item_valid_len,
                                lane,
                                phase,
                                flush_phase,
                                True,
                                clc_phase,
                                mailbox_buf,
                                defer_store_wait=True,
                                history_issued=cursor == first_item << 3,
                            )
                        else:
                            next_slot, next_hist_len, next_base, next_valid_len = self._w0_item(
                                ctx,
                                flush,
                                batch_idx,
                                head_idx,
                                slot,
                                item_base,
                                item_hist_len,
                                item_valid_len,
                                lane,
                                phase,
                                flush_phase,
                                True,
                                clc_phase,
                                mailbox_buf,
                                defer_store_wait=True,
                                state_issued=cursor == first_item << 3,
                            )
                    else:
                        next_slot, next_hist_len, next_base, next_valid_len = self._claim_next_item(
                            ctx, clc_phase, lane, mailbox_buf
                        )
                    if lane == 0:
                        self._publish_next(
                            sMailbox,
                            1 - mailbox_buf,
                            next_slot,
                            next_hist_len,
                            next_base,
                            next_valid_len,
                        )
                    # Orders lane 0's mailbox stores (word 5 from _claim_next_item included) before the other W0
                    # lanes read them.
                    cute.arch.sync_warp()
                    previous_active = slot >= self.live_min
                    cursor = ((sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] << 3) | (cursor & 7)) ^ (
                        Int32(4) | sel(slot >= self.live_min, sel(flush, 3, 1, Int32), 0, Int32)
                    )
                    clc_phase = clc_phase ^ Int32(1)
            self._retire_item(item_retire, ((cursor >> 2) & 1) ^ 1)
            if cutlass.const_expr(not self.small_batch):
                # The last checkpoint store's global writes complete, once per CTA.
                cute.arch.cp_async_bulk_wait_group(0)
        elif warp_idx == 1:
            # W1 reads v_buf and, through x_full, the K window: wait for the conv first.
            cute.arch.griddepcontrol_wait()
            # No CLC: if item 0 is active (mailbox buffer 0, written before the prologue barrier), its X is the
            # early TMA. W1 waits early_x_full phase 0 and completes x_full phase 0 with its 32
            # arrivals (count 32, no tx) in place of W0's; every consumer, W1 included, then waits x_full(0) as usual.
            if cutlass.const_expr(not use_clc):
                if sMailbox[MB_SLOT, 0] >= self.live_min:
                    cute.arch.mbarrier_wait(early_x_full, 0)
                    cute.arch.mbarrier_arrive(x_full)
            cursor = first_item << 3
            if cutlass.const_expr(self.small_batch):
                # One item per CTA (grid == items): this role's item body once, without the loop.
                (
                    mailbox_buf,
                    item,
                    head_idx,
                    batch_idx,
                    slot,
                    item_hist_len,
                    item_base,
                    item_valid_len,
                    tid,
                    opaque_zero,
                ) = self._item_header(sMailbox, cursor, num_heads)
                lane = tid % 32
                flush = item_hist_len >= flush_min
                if slot >= self.live_min:
                    phase = cursor & 1
                    flush_phase = (cursor >> 1) & 1
                    gram_c_free_phase = self._gram_c_free_phase(cursor)
                    # One W1 body per path, so flush is a trace-time constant inside each.
                    if flush:
                        self._w1_item(
                            ctx,
                            Boolean(True),
                            batch_idx,
                            head_idx,
                            slot,
                            item_valid_len,
                            lane,
                            opaque_zero,
                            item_base,
                            item_hist_len,
                            phase,
                            flush_phase,
                            gram_c_free_phase,
                        )
                    else:
                        self._w1_item(
                            ctx,
                            Boolean(False),
                            batch_idx,
                            head_idx,
                            slot,
                            item_valid_len,
                            lane,
                            opaque_zero,
                            item_base,
                            item_hist_len,
                            phase,
                            flush_phase,
                            gram_c_free_phase,
                        )
                self._retire_item(item_retire, (cursor >> 2) & 1, False)
            else:
                while cursor < loop_end:
                    (
                        mailbox_buf,
                        item,
                        head_idx,
                        batch_idx,
                        slot,
                        item_hist_len,
                        item_base,
                        item_valid_len,
                        tid,
                        opaque_zero,
                    ) = self._item_header(sMailbox, cursor, num_heads)
                    lane = tid % 32
                    flush = item_hist_len >= flush_min
                    if slot >= self.live_min:
                        phase = cursor & 1
                        flush_phase = (cursor >> 1) & 1
                        gram_c_free_phase = self._gram_c_free_phase(cursor)
                        self._w1_item(
                            ctx,
                            flush,
                            batch_idx,
                            head_idx,
                            slot,
                            item_valid_len,
                            lane,
                            opaque_zero,
                            item_base,
                            item_hist_len,
                            phase,
                            flush_phase,
                            gram_c_free_phase,
                        )
                    self._retire_item(item_retire, (cursor >> 2) & 1, False)
                    cursor = ((sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] << 3) | (cursor & 7)) ^ (
                        Int32(4) | sel(slot >= self.live_min, sel(flush, 3, 1, Int32), 0, Int32)
                    )
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holding_buf), 128)
        else:
            # The math warps read log_alpha / beta (conv outputs) and, through W0 / W1, the conv's V and K window: wait
            # for the conv first.
            cute.arch.griddepcontrol_wait()
            cursor = first_item << 3
            if cutlass.const_expr(self.small_batch):
                # One item per CTA (grid == items): this role's item body once, without the loop.
                (
                    mailbox_buf,
                    item,
                    head_idx,
                    batch_idx,
                    slot,
                    item_hist_len,
                    item_base,
                    item_valid_len,
                    tid,
                    opaque_zero,
                ) = self._item_header(sMailbox, cursor, num_heads)
                flush = item_hist_len >= flush_min
                if slot >= self.live_min:
                    phase = cursor & 1
                    flush_phase = (cursor >> 1) & 1
                    self._math_item(
                        ctx,
                        flush,
                        batch_idx,
                        head_idx,
                        slot,
                        item_base,
                        item_hist_len,
                        item_valid_len,
                        tid,
                        phase,
                        flush_phase,
                    )
                else:
                    # A padding item's output rows are stored as +0.
                    self._zero_out_rows(out, batch_idx, head_idx, tid % 128)
                self._retire_item(item_retire, (cursor >> 2) & 1, False)
            else:
                # The SR seed word once per CTA (after the PDL wait above), not per flush item (sm_100a builds).
                seed_word = Uint32(seed[0]) if cutlass.const_expr(self.sr_seed_preload()) else None
                while cursor < loop_end:
                    (
                        mailbox_buf,
                        item,
                        head_idx,
                        batch_idx,
                        slot,
                        item_hist_len,
                        item_base,
                        item_valid_len,
                        tid,
                        opaque_zero,
                    ) = self._item_header(sMailbox, cursor, num_heads)
                    flush = item_hist_len >= flush_min
                    if slot >= self.live_min:
                        phase = cursor & 1
                        flush_phase = (cursor >> 1) & 1
                        self._math_item(
                            ctx,
                            flush,
                            batch_idx,
                            head_idx,
                            slot,
                            item_base,
                            item_hist_len,
                            item_valid_len,
                            tid,
                            phase,
                            flush_phase,
                            seed_word=seed_word,
                        )
                    else:
                        # A padding item's output rows are stored as +0.
                        self._zero_out_rows(out, batch_idx, head_idx, tid % 128)
                    self._retire_item(item_retire, (cursor >> 2) & 1, False)
                    cursor = ((sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] << 3) | (cursor & 7)) ^ (
                        Int32(4) | sel(slot >= self.live_min, sel(flush, 3, 1, Int32), 0, Int32)
                    )


GdpReplayKernel.kernel.set_name_prefix(
    GdpReplayKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

_COMPILED = {}
_KERNELS = {}  # compile key -> GdpReplayKernel (also built into pair.SeparatePair)
GDP_POOL_ARGS = (4, 8, 9, 10)  # state, k_ring, u_ring, g_ring in prepare_gdp's tensors
GDP_BATCH_ARGS = (
    0,
    1,
    2,
    3,
    5,
    6,
    7,
    11,
    12,
    13,
)  # the [B, ...] tensors (q .. valid_len; not seed)


def gdp_view_dims(norm_count):
    """host.run_time_views dims of prepare_gdp's tensors plus the norm's (z, weight) when norm_count is 2: the pool
    slot counts, B and the norm's B*T rows run-time."""
    dims = [None] * (15 + norm_count)
    for i in GDP_POOL_ARGS:
        dims[i] = "pool"
    for i in GDP_BATCH_ARGS:
        dims[i] = "B"
    if norm_count:
        dims[15] = "rows"
    return dims


LAST_LAUNCH = {}  # the last prepare_gdp call's launch shape and options (introspection for tests; not thread-safe)


def run_gdp(
    q,
    v,
    log_alpha,
    beta,
    state,
    state_indices,
    out,
    diagnostic_u,
    k_ring,
    u_ring,
    g_ring,
    hist_len,
    ring_start,
    valid_len,
    seed,
    *,
    flush_min=DEFAULT_FLUSH_MIN,
    **options,
):
    """Replay GDP (module docstring): prepare_gdp, then the launch. Returns (out, diagnostic_u)."""
    fn, tensors = prepare_gdp(
        q,
        v,
        log_alpha,
        beta,
        state,
        state_indices,
        out,
        diagnostic_u,
        k_ring,
        u_ring,
        g_ring,
        hist_len,
        ring_start,
        valid_len,
        seed,
        flush_min=flush_min,
        **options,
    )
    fn(*tensors, int(flush_min), *norm_call_args(options.get("gated_norm")))
    return out, diagnostic_u


def prepare_gdp(
    q,
    v,
    log_alpha,
    beta,
    state,
    state_indices,
    out,
    diagnostic_u,
    k_ring,
    u_ring,
    g_ring,
    hist_len,
    ring_start,
    valid_len,
    seed,
    *,
    flush_min=DEFAULT_FLUSH_MIN,
    stochastic_rounding=False,
    write_diagnostic_fp32_u=False,
    pdl=False,
    column_inverse=False,
    inverse_packed_f32x2=False,
    state_evict_first=False,
    ring_layout="canonical",
    ring_start_modulus=None,
    inverse_branchless_select=False,
    null_block_id=-1,
    gated_norm=None,
    gated_norm_impl="epilogue_lanes",
    launch_dependents=False,
    release_qv=False,
    kernel_only=False,
):
    """The checks and the compiled kernel of one replay GDP launch (compiled on first use): returns (fn, tensors), and
    fn(*tensors, int(flush_min)) launches it on the current torch stream of the tensors' device. fn is a TVM-FFI
    function (host.compile_ffi) that checks each call's tensors against the compiled layouts itself. kernel_only:
    return (compile key, GdpReplayKernel, tensors) instead, without compiling (pair.SeparatePair builds it).
    T = q.shape[1] (1..8) at compile time; shorter windows use valid_len.

    q / v may be strided views (last stride 1, every other stride and the base 16-B aligned); log_alpha / beta need a
    unit last stride and a 16-B aligned base. Every stride is part of the compile key. Options (compile-time):
    column_inverse, inverse_packed_f32x2 (with column_inverse: packed f32x2 inverse preparation, same values),
    state_evict_first (on launches of more than 2 and at most EVICT_FIRST_WAVES waves), inverse_branchless_select (with
    column_inverse: GdpStages.inverse_branchless_select, same values);
    stochastic_rounding: the checkpoint fold rounds with the shared seed (else round to nearest; FP32 state: never
    rounded). The state's dtype (float16 / bfloat16 / float32) is compiled in (GdpStages.state_dtype).
    ring_layout: "canonical" or "banked" (GdpStages.ring_layout; R = 2 S, S >= 8 + T, and the `ring_start` argument
    carries the requests' bank words, int32 [B] in {0, 1}: the GDP needs no other cursor).
    ring_start_modulus (canonical): the modulus the caller wraps ring_start at, a multiple of R (the op passes lcm(R,
    R_c)); None or R: 0 <= ring_start < R. Larger: 0 <= ring_start < ring_start_modulus, reduced mod R in the kernel
    (compile-time constant).
    null_block_id (int >= -1, compile-time): rows with state_indices <= null_block_id are padding
    (GdpStages.null_block_id).
    gated_norm: None, or (z, weight, eps): out rows are the gated RMSNorm of the GDP output, in the epilogue
    (gated_norm.py; host.check_gated_norm; eps compiled in); fn then takes norm_call_args(gated_norm) = (z, weight)
    after flush_min ((None, None) without the norm). gated_norm_impl: the epilogue implementation
    (gated_norm.EPILOGUE_IMPLS).
    launch_dependents (with pdl): trigger PDL dependents from the last wave (GdpStages.launch_dependents).
    release_qv: on CLC launches, drop q / v's L2 lines after their reads (GdpStages.release_qv; q / v hold no valid data
    after the launch). The op's separate path sets it (its workspace is scratch); the default leaves q / v intact."""
    batch_size, tokens, heads, dk = q.shape
    if not 1 <= tokens <= 8 or dk != 128:
        raise ValueError("requires 1 <= T <= 8, DK128")
    state, k_ring, u_ring, g_ring = (one_slot_dense(t) for t in (state, k_ring, u_ring, g_ring))
    state_dtype = str(state.dtype).removeprefix("torch.")
    # float32: never rounded (stochastic_rounding does not apply).
    stochastic_rounding = bool(stochastic_rounding) and state_dtype != "float32"
    capability = check_gdp_tensors(
        batch_size,
        heads,
        state,
        state_indices,
        out,
        diagnostic_u,
        k_ring,
        u_ring,
        g_ring,
        hist_len,
        ring_start,
        valid_len,
        seed,
        flush_min=flush_min,
        tokens=tokens,
        write_diagnostic_fp32_u=bool(write_diagnostic_fp32_u),
        state_dtypes=STATE_DTYPES,
    )
    for tensor, dtype, shape in (
        (q, torch.float16, (batch_size, tokens, heads, 128)),
        (v, torch.float16, (batch_size, tokens, heads, 3, 64)),
        (log_alpha, torch.float32, (batch_size, tokens, heads)),
        (beta, torch.float32, (batch_size, tokens, heads, 3)),
    ):
        if tensor is q or tensor is v:
            ok_layout = tensor.is_contiguous() or is_aligned_strided(tensor)
        else:
            ok_layout = tensor.stride(-1) == 1 and tensor.data_ptr() % 16 == 0
        if (
            tensor.dtype != dtype
            or tuple(tensor.shape) != shape
            or tensor.device != out.device
            or not ok_layout
        ):
            raise ValueError(
                f"expected CUDA {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)} "
                f"stride {tensor.stride()}"
            )
    tensors = (
        q,
        v,
        log_alpha,
        beta,
        state,
        state_indices,
        out,
        diagnostic_u,
        k_ring,
        u_ring,
        g_ring,
        hist_len,
        ring_start,
        valid_len,
        seed,
    )
    # grid = items, one CTA per item. On CLC launches (more items than resident slots) running CTAs claim the CTAs that
    # have not launched yet.
    grid_ctas = batch_size * heads
    slots = resident_slots(q.device)
    small_batch = grid_ctas <= slots  # one item per resident CTA: CLC compiled out
    # column_inverse / state_evict_first are always in the key; the other options only when set away from their
    # defaults.
    options = dict(column_inverse=bool(column_inverse), state_evict_first=bool(state_evict_first))
    if inverse_packed_f32x2 and column_inverse:
        options["inverse_packed_f32x2"] = True
    if inverse_branchless_select and column_inverse:
        options["inverse_branchless_select"] = True
    if ring_layout != "canonical":
        options["ring_layout"] = ring_layout
    if ring_start_modulus is not None and int(ring_start_modulus) != k_ring.shape[2]:
        options["ring_start_modulus"] = int(
            ring_start_modulus
        )  # absent when it is R (0 <= ring_start < R)
    if state_dtype != "float16":
        options["state_dtype"] = state_dtype
    if int(null_block_id) < -1:
        raise ValueError("null_block_id: an int >= -1")
    if int(null_block_id) != -1:
        options["null_block_id"] = int(null_block_id)
    norm = norm_tensors(gated_norm)
    if norm:
        _, eps = check_gated_norm(gated_norm, batch_size * tokens, heads, out.device)
        if gated_norm_impl not in EPILOGUE_IMPLS:
            raise ValueError(f"gated_norm_impl: one of {EPILOGUE_IMPLS}")
        options.update(gated_norm_eps=eps, gated_norm_impl=gated_norm_impl)
    if launch_dependents and pdl:
        options["launch_dependents"] = True
    if release_qv and not small_batch:
        options["release_qv"] = True
    # Every tensor's shape and strides are in the key except the pool tensors' slot count and B (dim 0 of the [B, ...]
    # tensors and the norm's [B*T, ...] z): run-time extents (host.run_time_views). The choices B makes are the batch
    # plan's (gdp_batch_plan), in the key in its place.
    plan = gdp_batch_plan(
        grid_ctas,
        slots,
        tokens,
        state_evict_first,
        wide_rows(q=q, v=v, out=out, diagnostic_u=diagnostic_u, z=norm[0] if norm else None),
    )
    dims = gdp_view_dims(len(norm))
    key = (
        capability,
        stochastic_rounding,
        bool(write_diagnostic_fp32_u),
        plan,
        tuple(layout_key(x, dims[i] is not None) for i, x in enumerate(tensors + norm)),
        slots,
        bool(pdl),
        tuple(sorted(options.items())),
    )
    if key not in _KERNELS:
        _KERNELS[key] = GdpReplayKernel(
            k_ring.shape[2],
            stochastic_rounding,
            bool(write_diagnostic_fp32_u),
            tokens=tokens,
            batch_plan=plan,
            resident_slots=slots,
            pdl=bool(pdl),
            **options,
        )
    LAST_LAUNCH.update(
        grid_ctas=grid_ctas,
        resident_slots=slots,
        batch_plan=dict(plan),
        small_batch=small_batch,
        pdl=bool(pdl),
        tokens=tokens,
        **options,
    )
    if kernel_only:
        return key, _KERNELS[key], tensors
    if key not in _COMPILED:
        views = run_time_views(tensors + norm, dims)
        _COMPILED[key] = compile_ffi(
            _KERNELS[key],
            compile_arch(capability),
            *views[: len(tensors)],
            Int32(flush_min),
            env_stream(),
            *views[len(tensors) :],
            cache_key=("gdp", key),
        )
    return _COMPILED[key], tensors
