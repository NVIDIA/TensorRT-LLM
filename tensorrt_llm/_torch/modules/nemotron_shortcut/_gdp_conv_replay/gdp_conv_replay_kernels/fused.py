# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused conv + GDP: one kernel per step. The conv outputs never leave the chip except for the contract's own outputs
(the K ring window and the conv state), so there is no q_buf / v_buf (the separate pair's Q and V intermediates in its
workspace) and no conv kernel.

Overview. grid = items (one (request, head) pair each), 192 threads. Above one wave the running CTAs claim the others
by CLC (cluster launch control); within one wave the same loop runs one item per CTA without claims. B is a run-time
value (the grid, the loops' bound, the batch tensors' extents); the choices that depend on it (CLC, the pre-wait loads,
EVICT_FIRST, ...) are the host's batch plan (fused_batch_plan), compiled in like the knobs. The item loop is
the replay GDP's CLC loop (gdp.py: named barriers, mailbox, PDL placement) with an SMEM-staged conv
(gdp_stages.GdpStages.smem_conv). T (1..8, compile-time, from out.shape[1]) sets the conv's token loops and the GDP
stages' layouts as in the replay GDP at the same T (the compact panel at T <= 4); the SX rows of absent tokens are
zeroed once per CTA.

Warp roles, per item:
- W0 (warp 0) issues the raw K / Q rows into SX and the raw V rows and the K / Q conv weights into SMEM by TMA, builds
  the gate tables from the in_proj logits, stages old K and the checkpoint, and issues the new Gram once SX holds the
  conv's output. With a full window it also stores the window's K rows from SX to the K ring by TMA (the math warps
  store the others); on flush it issues the first fold half. It then forms the coefficient panel and the inverse and
  publishes them through an mbarrier.
- W1 (warp 1) stages old U and runs the V conv into the V home (weights staged in the coefficient panel's SMEM), then
  issues the history Gram, R, H and the second fold half.
- The math warps (2..5) run the K / Q conv in place in SX (old taps read from the conv state), then D, the solve and
  the fold drain.
The conv computes 8 channels per lane, the separate conv's 8-channels-per-thread arithmetic. With
fused_conv_engine="registers" the math warps run the conv from registers instead (`_conv_one_pass`: K / Q 4 channels per
lane, V 2). The SiLU is `silu` (compile-time, conv_math.silu_pair: "ex2rcp" the accurate form, "tanh" the
single-instruction form) in every conv engine (SMEM K / Q, W1 V (24 or 32 lanes), register). The per-channel arithmetic
is the separate conv's, so both paths' SiLU outputs are equal bit for bit under either form. silu is the caller's
numerics choice (gdp_conv_replay's argument), not a tuning knob.

Tensor contract:
  inputs   x            [B*T, >= 704H] BF16 view of the in_proj output at the V block (row stride = in_proj pitch;
                        channels in householder-major order V [3, H, 64] | K [3, H, 128] | Q [H, 128]
                        (conv_math.v_run / k_run / q_run); token (r, t) = row T r + t)
           conv_weight  [704H, 4] BF16
           conv_state   [lines, R_c, 704H] BF16 ring (R_c >= T + 2): the row of token position q is q mod R_c;
                        each line dense, any 16-B multiple line stride (compiled in)
           conv_state_indices  int32 [B]: the conv-state line of each request
           bank_words   int32 [B]: banked, the requests' bank words (ring_bank); canonical, ring_start (never read). The
                        position of x_0 is ring_start + hist_len + 3 (all-zero metadata reads its taps from rows 0..2)
           gate_logits  BF16 [B*T, 4H] view of the in_proj [b | a] logits; gate_params FP32 [2, H] = (A_log; dt_bias)
           the GDP state, rings and metadata as the replay GDP (gdp.py): FP16 or BF16 checkpoint, FP16 K / U rings,
           FP32 g ring; the pool tensors slot-dense with any 16-B multiple slot strides (host.is_slot_dense; the
           views' static layouts and the strides are in the compile key)
  outputs  out (BF16), the K ring window (ring_layout's append slots of tokens t < valid_len; FP16, normalized), the
           conv-state rows (ring_start + hist_len + 3 + t) mod R_c <- x_t (t < valid_len), the U ring and g ring
           appends, the checkpoint on flush. Output rows of padding requests and of tokens >= valid_len are left
           unwritten, or stored as +0 with zero_inactive_out=True (compile-time).

PDL (pdl=True), as the replay GDP's CLC path: up to fused_prewait_history_max_waves waves (default 2) W0 issues the
first item's old K and checkpoint before its wait, above only the checkpoint; W1 and the math warps wait at their role
entry. What W0 reads before its wait (metadata, the checkpoint, the K / U rings) is not produced in the layer. Knob
fused_prewait_history_on_math_warp (math warp 2 stages that old K after the prologue barrier, before its own wait)
moves those reads; the raw X and gate logits (in_proj outputs) stay after every role's wait. With launch_dependents (and
pdl), W0 triggers the dependents when it starts an item in the last wave (GdpStages._maybe_launch_dependents); otherwise
they start when the kernel finishes.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float16, Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync

from ._ptx import opaque
from ._umma import U
from .conv_math import (
    C_HEAD,
    CONV_POS_OFFSET,
    DK,
    DV,
    NU,
    SILU_MODES,
    WIDTH,
    butterfly_sums,
    conv_taps,
    k_run,
    l2norm_scale,
    q_run,
    silu_inplace,
    sum_squares,
    v_run,
)
from .gated_norm import EPILOGUE_IMPLS, standalone_kernel
from .gdp import EVICT_FIRST_WAVES
from .gdp_stages import (
    DEFAULT_FLUSH_MIN,
    ITEM_END,
    MB_BASE,
    MB_CONV_LINE,
    MB_HIST_LEN,
    MB_OPAQUE_ZERO,
    MB_REPLAY_POS,
    MB_SLOT,
    MB_VALID_LEN,
    RING_LAYOUTS,
    GdpStages,
    min_ring_slots,
)
from .host import (
    SLOTS_PER_SM,
    check_conv_inputs,
    check_gated_norm,
    check_gdp_tensors,
    compile_arch,
    compile_ffi,
    env_stream,
    layout_key,
    norm_call_args,
    norm_tensors,
    one_slot_dense,
    resident_slots,
    run_time_views,
    slot_stride,
    wide_rows,
)
from .ops import gload, gstore, pool_get, pool_slot, sel, sload, sstore, stage_g2s, tma_copy

# Minimum item count for the fused T8 epilogue norm's z L2 prefetch, shared by all H.
Z_L2_MIN_ITEMS = 2217


class FusedConvGdpKernel(GdpStages):
    small_batch = False
    smem_conv = True
    zero_inactive_out = False
    mailbox_words = 2  # mailbox words 6, 7: the conv-state line, the conv position
    # CLC claim split: W0 reads the claim response before its new-Gram issue and finishes the claim after
    # inverse_ready (GdpStages.claim_split).
    claim_split = True
    raw_gates = True  # the gate slots carry the in_proj [b | a] logits and (A_log; dt_bias)
    # The SiLU form (conv_math.SILU_MODES), set per build by the constructor's `silu` argument (not a knob: KNOBS).
    silu = "ex2rcp"
    # Tuning knobs (compile-time; KNOBS). The defaults give the base kernel; dispatch.FUSED_KNOBS_BY_ARCH / _BY_H set
    # them per (arch, T, items range), and a launch may set any of them (run_fused(knobs=...); dispatch.Plan.knobs).
    # The fused_ prefix keeps them apart from the GdpStages forms they set. Every knob is speed-only (same outputs)
    # except fused_conv_engine="registers", which may change K / Q by 1 ulp.
    #
    # K / Q conv (math warps):
    fused_kq_conv_unroll = False  # fully unroll the SMEM K / Q conv token loop
    # The K / Q conv token loop over step pairs with a rotating tap window (`_conv_kq_steps`): no window-shift MOVs, at
    # the cost of a larger loop body. None: on at KQ_PINGPONG_T (faster on B200 at T5-8, tied or slower below);
    # True / False: always on / off.
    fused_kq_conv_pingpong = None
    KQ_PINGPONG_T = frozenset({5, 6, 7, 8})
    # A full window (valid_len == T) runs the K / Q conv token loop without the valid_len masks (`_conv_kq_steps`).
    # None: on except at KQ_UNMASKED_FULL_WINDOW_OFF_T (slower at T3 on B200); True / False: always on / off.
    fused_kq_conv_unmasked_full_window = None
    KQ_UNMASKED_FULL_WINDOW_OFF_T = frozenset({3})
    # Where the K / Q / V conv runs: "smem_staged" (raw X / V by TMA, the K / Q conv in SX on the math warps, V on W1)
    # | "registers" (the one-pass register conv `_conv_one_pass` on the math warps from global loads: K / Q 4 channels
    # per lane, V 2). "registers" may change K / Q by 1 ulp.
    fused_conv_engine = "smem_staged"
    # SMEM conv weight shared loads (K / Q in SC, V in sPanel): one swizzled offset per lane, its four 16-B quads at
    # offset ^ 16 pair, instead of the swizzle per quad. Same four 128-bit shared loads and words.
    fused_conv_weight_lane_offset = False
    #
    # V conv (W1):
    fused_v_conv_32_lanes = (
        False  # W1's V conv on 32 lanes x 6 channels (update w: values 2 lane, 2 lane + 1;
    )
    #                                      32-bit raw / V-home / conv-state accesses, 3 weight quads per lane) instead
    #                                      of 24 lanes x 8 channels
    fused_v_conv_unmasked_store = (
        False  # the V conv stores its outputs of tokens >= valid_len to the V home unmasked
    )
    #                                      (the solve's stores of those tokens are masked)
    # W1's V conv token loop (`_conv_v` / `_conv_v_32_lanes`) is rolled (unroll=1: a no-unroll hint) from
    # V_CONV_ROLLED_FROM_T[fused_v_conv_32_lanes] on. Without the hint ptxas keeps the loop rolled under
    # silu="ex2rcp" but fully unrolls the smaller "tanh" body (+6.5 KB at T8, slower), so the hint gives both SiLU forms
    # the same loop. Below that T both forms unroll fully.
    V_CONV_ROLLED_FROM_T = {
        True: 6,
        False: 4,
    }  # fused_v_conv_32_lanes -> the first T with the rolled loop
    #
    # W0 loads and launch shape:
    fused_first_item_early = (
        False  # W0 issues the CTA's first item's raw-X TMA right after the prologue barrier /
    )
    #                                      its PDL wait (outside the item loop) and its K / Q conv-weight TMA before
    #                                      the PDL wait
    fused_gate_params_with_logits = (
        False  # W0 loads A_log / dt_bias and the history g value with the gate logits (one
    )
    #                                        load round trip before its tables instead of two)
    fused_prewait_history_max_waves = (
        2  # W0 issues the first item's old K before its PDL wait on launches of up to
    )
    #                                      this many waves (0 = never)
    # That pre-wait old-K staging runs on math warp 2 (idle until its PDL wait) right after the prologue barrier (the
    # same 32-lane staging and old_k_ready arrivals as W0's), while W0 issues only the checkpoint TMA before the barrier
    # and waits after it.
    fused_prewait_history_on_math_warp = False
    # None | "waves" (the replay GDP's rule: > 2 and <= EVICT_FIRST_WAVES waves) | "always": EVICT_FIRST on the
    # checkpoint load / store TMAs.
    fused_state_evict_first = None
    fused_next_item_tap_l2_prefetch = (
        False  # CLC: once the next item is claimed, 14 W0 lanes L2-hint its three old
    )
    #                                          conv-state tap rows (V / K / Q channels of its head: eleven 128-B chunk
    #                                          starts plus each region's last element)
    #
    # GDP stage forms (GdpStages):
    fused_gate_tables_on_math_warp = (
        False  # math warp 2 builds the gate tables (loads before the K / Q conv, tables
    )
    #                                         after its publish, as the replay GDP's math warps); W0 forms only beta
    #                                         (GdpStages.w0_builds_gate_tables = False)
    fused_unified_history_staging = None  # one old-K / old-U staging body for flush and non-flush
    #                                       (GdpStages.unified_staging); None = T < 8
    fused_inverse_branchless_select = (
        False  # W0's diagonal-block inverse input select without the lane < 24 branch
    )
    #                                          (GdpStages.inverse_branchless_select; lanes 24..31 invert a copy of
    #                                          block 2)
    fused_k_ring_store_after_inverse = False  # a full window's K-ring TMA store after inverse_ready
    #                                           (GdpStages.k_after_inverse)
    fused_u_pad_constant_copy = (
        False  # T8 non-flush old-U padding rows 24..31 by a constant-false copy
    )
    #                                      (GdpStages.u_pad_literal)
    #
    # Compile options:
    # ptxas -O2 instead of the default -O3 for the whole compile (the fused kernel and, at the standalone placement,
    # the norm kernel built with it; FusedConvGdpKernel.ptxas_options). Same outputs: ptxas only allocates registers
    # and schedules differently.
    # The B200 and B300 dispatch tables set it where it pays off (dispatch._PTXAS_O2; GATED_NORM_TABLE_SM100's
    # comment: where and why).
    fused_ptxas_o2 = False
    # Live-range forms for the DSL 4.8 compiler (NVVM 13.4). Same outputs. At the 80-register cap NVVM 13.4
    # keeps values live that the DSL 4.6 compiler recomputed late, and ptxas spills; which form spills least
    # (and keeps ptxas's uniform datapath) depends on the knob set, so the dispatch tables choose them per cell:
    fused_k_ring_addr_per_store = (
        False  # the K / Q conv's K-ring store addresses formed at each store from opaque
    )
    #                                      row / offset terms (`_k_ring_store_addr`) instead of one lane base
    fused_v_addr = "item_start"  # where the solve's V views take their SMEM address: "item_start" |
    #                                      "warp_uniform" | "solve" (GdpStages.v_addr_form)
    fused_kq_conv_tap_major = (
        1  # the K / Q conv's 8 per-channel FMA chains emitted tap-major in groups of this
    )
    #                                      many channels (conv_math.conv_taps tap_major; 1 = channel-major; same FMAs
    #                                      and outputs): ptxas -O3 keeps channel-major chains one after another
    #                                      (4-cycle FHFMA stalls) where -O2 interleaves them
    fused_v_weights_wait_late = (
        False  # W1's V conv waits for its weight cp.async group (and syncs the warp)
    )
    #                                      after the v_full wait and the first raw-row load instead of before: NVVM 13.4
    #                                      code otherwise lets ptxas issue the conv-state tap loads after that wait, so
    #                                      their latency no longer overlaps it (T2 B1)
    # On a single wave the math warps retire exactly one item. A constant exit cursor lets the
    # compiler fold the math loop and its phase bits. The issuer warps keep their usual loops.
    fused_math_single_item = False
    # For power-of-two conv-state rings, wrap tap and output rows with the low bits.
    fused_conv_row_mask = False
    # Banked rings: the oldest tap row is replay_pos mod R_c itself and x_0's row (and the later tap / store rows) stay
    # unwrapped, each wrapped by one conditional subtract only where its address is formed. Same addresses and outputs.
    # Off where the row mask applies, on canonical rings, or R_c > 2^30.
    fused_conv_defer_wrap = False
    # With W0's pre-wait history (fused_prewait_history_max_waves): old K still issues before the initial CTA barrier,
    # the first checkpoint TMA after it, still before W0's PDL wait (the slot re-read from the mailbox). Same loads and
    # outputs (the T4 masked-ring CLC case below does this without the knob).
    fused_checkpoint_split = False
    # The K / Q conv's partial-window token loop (valid_len < T, with the unmasked full-window path) rolled (unroll=1)
    # next to the unrolled full-window loop. Same outputs.
    fused_kq_conv_rolled_partial = False
    # Multi-wave math warps re-read the thread index (opaque) after the SX-ready arrival, so tid / lane need not stay
    # live across the K / Q conv (gdp_stages). Same outputs.
    fused_math_refresh_tid = False
    KNOBS = frozenset(
        {
            "fused_kq_conv_unroll",
            "fused_kq_conv_pingpong",
            "fused_kq_conv_unmasked_full_window",
            "fused_conv_engine",
            "fused_conv_weight_lane_offset",
            "fused_v_conv_32_lanes",
            "fused_v_conv_unmasked_store",
            "fused_first_item_early",
            "fused_gate_params_with_logits",
            "fused_prewait_history_max_waves",
            "fused_prewait_history_on_math_warp",
            "fused_state_evict_first",
            "fused_next_item_tap_l2_prefetch",
            "fused_gate_tables_on_math_warp",
            "fused_unified_history_staging",
            "fused_inverse_branchless_select",
            "fused_k_ring_store_after_inverse",
            "fused_u_pad_constant_copy",
            "fused_ptxas_o2",
            "fused_k_ring_addr_per_store",
            "fused_v_addr",
            "fused_v_weights_wait_late",
            "fused_kq_conv_tap_major",
            "fused_math_single_item",
            "fused_conv_row_mask",
            "fused_conv_defer_wrap",
            "fused_checkpoint_split",
            "fused_kq_conv_rolled_partial",
            "fused_math_refresh_tid",
        }
    )

    @property
    def ptxas_options(self):
        """The compile's extra ptxas options (host.compile_ffi): "-O2" with fused_ptxas_o2, else None (the DSL's
        default -O3)."""
        return "-O2" if self.fused_ptxas_o2 else None

    # The non-flush history-Gram SC store runs on math warp 2 (GdpStages.hist_gram_warp; faster or tied at T4 and T8).
    hist_gram_warp = 2
    # The GDP stage forms (GdpStages): the column inverse and the N24 non-flush history Gram, as in the replay GDP's
    # larger-batch form. The fused kernel supports no other form.
    column_inverse = True

    def __init__(
        self,
        ring_slots: int,
        stochastic_rounding: bool,
        write_diagnostic_fp32_u: bool,
        *,
        batch_plan: tuple,
        heads: int,
        x_pitch: int,
        conv_rows: int,
        pdl: bool,
        resident_slots: int,
        min_blocks: int = 4,
        zero_inactive_out: bool = False,
        tokens: int = 8,
        knobs: tuple = (),
        ring_layout: str = "canonical",
        ring_start_modulus: int | None = None,
        state_dtype: str = "float16",
        silu: str = "ex2rcp",
        conv_line_stride: int | None = None,
        k_slot_stride: int | None = None,
        null_block_id: int = -1,
        gated_norm_eps: float | None = None,
        gated_norm_impl: str = "epilogue_lanes",
        launch_dependents: bool = False,
        g_clamp: float | None = None,
    ):
        assert 1 <= tokens <= 8 and conv_rows >= tokens + WIDTH - 2
        self.g_clamp = (
            g_clamp  # in-kernel gates: log_alpha = max(log_alpha, -g_clamp) (compile-time), or None
        )
        # PDL dependents released from the last wave (GdpStages.launch_dependents).
        self.launch_dependents = bool(launch_dependents)
        # The epilogue's gated RMSNorm (GdpStages.gated_norm_eps / gated_norm_impl; None = off).
        self.gated_norm_eps = None if gated_norm_eps is None else float(gated_norm_eps)
        # batch_plan: the launch's B-derived build choices (fused_batch_plan; GdpStages.batch_plan). B itself is a
        # run-time value (out.shape[0]): the grid, the item loops' bound and the metadata extents.
        self.batch_plan = dict(batch_plan)
        assert set(self.batch_plan) == set(BATCH_PLAN_FIELDS), batch_plan
        # T8 epilogue norm on launches of >= Z_L2_MIN_ITEMS items: W1's z L2 prefetch (GdpStages.z_l2_prefetch).
        self.z_l2_prefetch = bool(self.batch_plan["z_l2_prefetch"])
        assert not self.z_l2_prefetch or (
            tokens == 8 and self.gated_norm_eps is not None and gated_norm_impl == "epilogue_lanes"
        )
        self.gated_norm_impl = gated_norm_impl
        # Padding rows: state_indices <= null_block_id (GdpStages.null_block_id).
        assert null_block_id >= -1
        self.null_block_id = null_block_id
        assert silu in SILU_MODES, silu
        self.silu = silu
        # The checkpoint dtype (GdpStages.state_dtype): float16 or bfloat16 (float32 runs the separate pair only).
        assert state_dtype in ("float16", "bfloat16")
        self.state_dtype = state_dtype
        # banked (GdpStages.ring_layout): R = 2 S (S >= 8 + T); the bank_words tensor carries the bank words (canonical:
        # ring_start, never read).
        assert ring_layout in RING_LAYOUTS and ring_slots >= min_ring_slots(tokens, ring_layout)
        assert ring_layout == "canonical" or ring_slots % 2 == 0
        # ring_start_modulus (canonical, GdpStages.ring_start_modulus): the caller's ring_start wraps at this multiple
        # of R.
        assert ring_start_modulus is None or (
            ring_layout == "canonical" and ring_start_modulus % ring_slots == 0
        )
        self.ring_layout = ring_layout
        self.ring_start_modulus = ring_start_modulus
        # knobs: ((name, value), ...) of the tuning attributes above, set for this launch.
        knobs = dict(knobs)
        assert set(knobs) <= self.KNOBS, knobs
        for name, value in knobs.items():  # pyrefly: ignore[missing-attribute]
            setattr(self, name, value)
        assert isinstance(self.fused_first_item_early, bool), knobs
        assert self.fused_conv_engine in ("smem_staged", "registers"), knobs
        assert isinstance(self.fused_ptxas_o2, bool), knobs
        assert self.fused_v_addr in ("item_start", "warp_uniform", "solve"), knobs
        assert self.fused_kq_conv_tap_major in (1, 2, 4, 8), knobs
        self.ring_slots, self.write_diagnostic_fp32_u = ring_slots, write_diagnostic_fp32_u
        # T: the GDP stages' layouts of the replay GDP at the same T (the compact panel at T <= 4).
        self.tokens = tokens
        self.compact_panel = tokens <= 4
        self.stochastic_rounding = bool(stochastic_rounding)
        # resident_slots: the device's resident CTA slots (the launch_dependents last-wave test; the batch
        # plan's CLC and PDL wave choices were made from it on the host).
        self.resident_slots = resident_slots
        # The packed column inverse (GdpStages.inverse_packed_f32x2) at T8 only (faster on B200 at T8, slower at T4).
        self.inverse_packed_f32x2 = tokens == 8
        self.inverse_branchless_select = (
            self.fused_inverse_branchless_select and self.column_inverse
        )
        # The replay GDP's unified old-K / U staging below T8 (gdp.py; compiled when CTAs share an SM).
        self.unified_staging = (
            tokens < 8
            if self.fused_unified_history_staging is None
            else self.fused_unified_history_staging
        )
        self.w0_builds_gate_tables = not self.fused_gate_tables_on_math_warp
        self.k_after_inverse = bool(self.fused_k_ring_store_after_inverse)
        self.u_pad_literal = bool(self.fused_u_pad_constant_copy)
        # The live-range forms. The math item's flush-count parity is always re-derived at its two waits
        # (GdpStages.flush_parity_at_wait; a tie or better nearly everywhere on B200 with DSL 4.8).
        self.k_ring_addr_per_store = bool(self.fused_k_ring_addr_per_store)
        self.flush_parity_at_wait = True
        self.v_addr_form = self.fused_v_addr
        self.v_weights_wait_late = bool(self.fused_v_weights_wait_late)
        self.kq_conv_tap_major = int(self.fused_kq_conv_tap_major)
        self.math_single_item = bool(self.fused_math_single_item)
        self.mask_conv_rows = bool(self.fused_conv_row_mask) and (conv_rows & (conv_rows - 1)) == 0
        # base < R_c and hist_len <= 16: replay_pos fits Int32 and its unsigned reduction below is exact.
        self.defer_conv_wrap = (
            bool(self.fused_conv_defer_wrap)
            and not self.mask_conv_rows
            and self.banked
            and conv_rows <= 1 << 30
        )
        self.heads, self.x_pitch, self.conv_rows = heads, x_pitch, conv_rows
        # Pool slot strides (elements; host.slot_stride, None = dense; compile-time): the conv-state line in bytes
        # (dense: R_c * 704 H * 2) and the K ring slot for the hand-written K-ring
        # addresses (the TMA / crd2idx accesses take the tensors' layouts).
        self.conv_line_bytes = 2 * (
            conv_rows * C_HEAD * heads if conv_line_stride is None else conv_line_stride
        )
        self.k_slot_stride = k_slot_stride
        self.pdl = pdl
        self.w0_pdl_wait = pdl
        self.min_blocks = min_blocks
        # zero_inactive_out: +0 into the out rows of tokens >= valid_len and of padding items (as the replay GDP).
        self.zero_inactive_out = bool(zero_inactive_out)

    @cute.jit
    def __call__(
        self,
        x,
        conv_weight,
        conv_state,
        conv_state_indices,
        bank_words,
        gate_logits,
        gate_params,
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
        scale: Float32,
        flush_min: Int32,
        stream,
        norm_z=None,
        norm_w=None,
    ):
        tma_state_load = self._state_tma(state, cpasync.CopyBulkTensorTileG2SOp())
        tma_state_store = self._state_tma(state, cpasync.CopyBulkTensorTileS2GOp())
        tiled_mma_r, tiled_mma_h, tiled_mma_fold, tiled_mma_hist_gram, tiled_mma_new_gram = (
            self._make_tiled_mmas()
        )
        tma_raw_k, tma_raw_q, tma_raw_v, tma_weights, tma_k_store = self._conv_tmas(
            x, conv_weight, k_ring
        )
        self.kernel(
            x,
            conv_weight,
            conv_state,
            conv_state_indices,
            bank_words,
            gate_logits,
            gate_params,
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
            scale,
            flush_min,
            tma_state_load,
            tma_state_store,
            tma_raw_k,
            tma_raw_q,
            tma_raw_v,
            tma_weights,
            tma_k_store,
            tiled_mma_r,
            tiled_mma_h,
            tiled_mma_fold,
            tiled_mma_hist_gram,
            tiled_mma_new_gram,
            norm_z,
            norm_w,
        ).launch(
            grid=(out.shape[0] * self.heads, 1, 1),
            block=(192, 1, 1),
            min_blocks_per_mp=self.min_blocks,
            stream=stream,
            smem=None,
            use_pdl=self.pdl,
        )

    # ------------------------------------------------------------------------------------------------- conv ring rows
    def _k_ring_head_addr(self, ctx, slot, head_idx):
        """Byte address of K ring [slot, head_idx, 0, 0, 0] (Int64): dense (slot H + head) R 768, else slot * the slot
        stride + head R 768."""
        R = self.ring_slots
        if self.k_slot_stride is None:
            return ctx["k_ring"].iterator.toint() + (Int64(slot) * self.heads + head_idx) * (
                R * 768
            )
        return (
            ctx["k_ring"].iterator.toint()
            + Int64(slot) * Int64(2 * self.k_slot_stride)
            + Int64(head_idx) * (R * 768)
        )

    def _k_ring_store_addr(self, k_ring_addr, ring_slot):
        """Byte address of this lane's 16 B in K ring [slot, head_idx, ring_slot]. k_ring_addr_per_store: formed here
        from opaque() row / offset terms, so NVVM 13.4 (DSL 4.8) can neither hoist one 64-bit address out of the
        unrolled token steps and keep it live through all of them, nor hoist its parts (base + lane offset, the
        widened head index)."""
        if cutlass.const_expr(self.k_ring_addr_per_store):
            R = self.ring_slots
            base, slot, head_idx, lane_offset = k_ring_addr
            if self.k_slot_stride is None:
                head_addr = base + Int64(opaque(slot) * self.heads + head_idx) * (R * 768)
            else:
                head_addr = (
                    base
                    + Int64(opaque(slot)) * Int64(2 * self.k_slot_stride)
                    + Int64(head_idx) * (R * 768)
                )
            return head_addr + Int64(opaque(lane_offset + ring_slot * 768))
        return k_ring_addr + Int64(ring_slot) * 768

    def _conv_ring_row(self, row0, offset):
        """Row (row0 + offset) mod R_c for a sum in [0, 2 R_c)."""
        row = row0 + offset
        if self.mask_conv_rows:
            return row & (self.conv_rows - 1)
        return sel(row >= self.conv_rows, row - self.conv_rows, row, Int32)

    def _conv_row0(self, replay_pos):
        """The x_0 origin from replay_pos = ring_start + hist_len (R_c is a compile-time constant). Deferred wrapping
        keeps replay_pos mod R_c + CONV_POS_OFFSET until address formation; other paths return it modulo R_c."""
        if self.mask_conv_rows:
            row = replay_pos & (self.conv_rows - 1)
            return (row + CONV_POS_OFFSET) & (self.conv_rows - 1)
        if self.defer_conv_wrap:
            # Unwrapped: the last row formed from it is <= R_c - 1 + 3 + T - 1 < 2 R_c since R_c >= T + 2.
            return Int32(Uint32(replay_pos) % Uint32(self.conv_rows)) + CONV_POS_OFFSET
        row = replay_pos - (replay_pos // self.conv_rows) * self.conv_rows
        if CONV_POS_OFFSET:
            row = row + CONV_POS_OFFSET
            row = sel(row >= self.conv_rows, row - self.conv_rows, row, Int32)
        return row

    def _conv_tap_rows(self, row0):
        """The three tap rows (row0 - 3 + i) mod R_c, i < 3, from row0 = the row of x_0 (`_conv_row0`)."""
        if self.defer_conv_wrap:
            first = row0 - CONV_POS_OFFSET
            return [first, self._conv_ring_row(first, 1), self._conv_ring_row(first, 2)]
        return [
            self._conv_ring_row(row0, self.conv_rows - (WIDTH - 1) + i) for i in range(WIDTH - 1)
        ]

    # ------------------------------------------------------------------------------------------------- conv engines
    @cute.jit
    def _conv_loads(
        self,
        weights_base,
        x_item_addr,
        x_row_bytes,
        state_line_addr,
        state_row_bytes,
        tap_rows,
        channel,
        words_per_lane: cutlass.Constexpr,
    ):
        """One channel group's conv inputs: 2 words_per_lane channels x 4 taps of weights (words_per_lane 128-bit
        global loads), the T x rows and the 3 conv-state tap rows (words_per_lane words each)."""
        weights = gload(weights_base + Int64(channel) * 8, 4)
        if cutlass.const_expr(words_per_lane == 2):
            weights = weights + gload(weights_base + Int64(channel) * 8 + 16, 4)
        xs = []
        for t in cutlass.range_constexpr(self.tokens):
            xs.append(gload(x_item_addr + t * x_row_bytes + Int64(channel) * 2, words_per_lane))
        taps = []
        for i in cutlass.range_constexpr(WIDTH - 1):
            taps.append(
                gload(
                    state_line_addr + Int64(tap_rows[i]) * state_row_bytes + Int64(channel) * 2,
                    words_per_lane,
                )
            )
        return weights, xs, taps

    @cute.jit
    def _conv_state_store(
        self, state_line_addr, state_row_bytes, channel, xs, valid_len, pred, conv_row0
    ):
        """Conv-state rows (conv_row0 + t) mod R_c <- x_t, t < valid_len (conv_row0 = the row of x_0, `_conv_row0`).
        The thread read its taps into registers before (read-before-write: at R_c = T + 2, x_(T-1)'s row is tap 0's)."""
        if (valid_len > 0) & pred:
            for t in cutlass.range_constexpr(self.tokens):
                if t < valid_len:
                    gstore(
                        state_line_addr
                        + Int64(self._conv_ring_row(conv_row0, t)) * state_row_bytes
                        + Int64(channel) * 2,
                        xs[t],
                    )

    @cute.jit
    def _conv_one_pass(
        self,
        ctx,
        batch_idx,
        head_idx,
        slot,
        base,
        hist_len,
        valid_len,
        conv_line,
        replay_pos,
        tid,
        flush,
    ):
        """Math warps 2..5, fused_conv_engine="registers": the item's conv in one pass. Math warp w = warp_idx - 2 owns
        one 128-channel norm row (w 0 = Q, 1..3 = K u0..u2; lane l: channels 4l..4l+3) and 48 V channels (lanes 0..23:
        channels 48 w + 2l, +1; lanes 24..31 recompute lanes 0..7's, unstored). Writes the SX rows (K 3t + u, Q
        query_row + t; FP16; zero for t >= valid_len), the V home rows 3t + u (FP16; zero for t >= valid_len), the K
        ring (t < valid_len) and the conv state (only when valid_len > 0). The SX rows are published by
        `_math_item`'s fence.proxy.async right after; this function has no fence of its own."""
        H = self.heads
        channels = C_HEAD * H
        R = self.ring_slots
        math_tidx = tid - 64
        math_warp = math_tidx // 32
        lane = tid % 32
        is_q = math_warp == 0
        norm_channel = sel(
            is_q, q_run(head_idx, H) + 4 * lane, k_run(head_idx, math_warp - 1, H) + 4 * lane, Int32
        )
        v_lane = lane % 24
        v_channel_in_head = 48 * math_warp + 2 * v_lane
        v_channel = v_run(head_idx, v_channel_in_head // 64, H) + v_channel_in_head % 64
        # weights (L2-resident), x rows, conv-state taps
        weights_base = ctx["conv_weight"].iterator.toint()
        x_row_bytes = Int64(self.x_pitch * 2)
        x_item_addr = ctx["x"].iterator.toint() + Int64(batch_idx * self.tokens) * x_row_bytes
        state_row_bytes = Int64(channels * 2)
        state_line_addr = ctx["conv_state"].iterator.toint() + Int64(conv_line) * Int64(
            self.conv_line_bytes
        )
        v_store = lane < 24
        conv_row0 = self._conv_row0(replay_pos)
        tap_rows = self._conv_tap_rows(conv_row0)
        norm_weights, norm_x, norm_taps = self._conv_loads(
            weights_base,
            x_item_addr,
            x_row_bytes,
            state_line_addr,
            state_row_bytes,
            tap_rows,
            norm_channel,
            2,
        )
        v_weights, v_x, v_taps = self._conv_loads(
            weights_base,
            x_item_addr,
            x_row_bytes,
            state_line_addr,
            state_row_bytes,
            tap_rows,
            v_channel,
            1,
        )
        self._conv_state_store(
            state_line_addr,
            state_row_bytes,
            norm_channel,
            norm_x,
            valid_len,
            Boolean(True),
            conv_row0,
        )
        self._conv_state_store(
            state_line_addr, state_row_bytes, v_channel, v_x, valid_len, v_store, conv_row0
        )
        qk_scale = sel(is_q, ctx["scale"], Float32(1.0), Float32)
        if cutlass.const_expr(self.banked):
            window_slot0 = sel(flush, self._bank_flip(base), base + hist_len, Int32)
        else:
            window_slot0 = base + hist_len
            window_slot0 = sel(window_slot0 >= R, window_slot0 - R, window_slot0, Int32)
        sx_base = ctx["sX_rows"].iterator.toint()
        sx_layout = ctx["sX_rows_layout"]
        sv_addr = sel(flush, ctx["v_addr_flush"], ctx["v_addr_nonflush"], Int32)
        # On flush, V's 1 KB block 2 (rows 16..23) sits 6144 B past its contiguous position (SKT half 1), so V rows
        # >= 16 add v_hi below.
        v_hi = sel(flush, 6144, 0, Int32)
        v_layout = ctx["v_layout"]
        v_update = v_channel_in_head // 64
        v_dim = v_channel_in_head - 64 * v_update
        k_ring = ctx["k_ring"]
        zero_word = Uint32(0)
        norm_window = norm_taps + norm_x
        v_window = v_taps + v_x
        # Tokens in pairs (the last one alone at odd T).
        for t0 in cutlass.range_constexpr(0, self.tokens, 2):
            group = min(2, self.tokens - t0)
            ys = [
                silu_inplace(
                    conv_taps(norm_weights, norm_window, t0 + tt, 4)
                    + conv_taps(v_weights, v_window, t0 + tt, 2),
                    self.silu,
                )
                for tt in range(group)
            ]
            sum_sq = butterfly_sums(sum_squares(ys, 4), (16, 8, 4, 2, 1))
            for tt in cutlass.range_constexpr(group):
                t = t0 + tt
                y = ys[tt]
                live = t < valid_len
                inv_norm = l2norm_scale(sum_sq[tt], qk_scale)
                o0, o1 = cute.arch.mul_packed_f32x2((y[0], y[1]), (inv_norm, inv_norm))
                o2, o3 = cute.arch.mul_packed_f32x2((y[2], y[3]), (inv_norm, inv_norm))
                w0 = sel(live, U.pack_f16x2(o0, o1), zero_word, Uint32)
                w1 = sel(live, U.pack_f16x2(o2, o3), zero_word, Uint32)
                # SX row: K u at 3t + u, Q at query_row + t; keys 4l..4l+3 (8 B inside one 16 B swizzle chunk).
                row = sel(is_q, self.query_row + t, 3 * t + math_warp - 1, Int32)
                sstore(sx_base + Int32(sx_layout((row, 4 * lane)) * 2), [w0, w1])
                if (math_warp > 0) & live:
                    ring_slot = window_slot0 + t
                    if cutlass.const_expr(not self.banked):
                        ring_slot = sel(ring_slot >= R, ring_slot - R, ring_slot, Int32)
                    k_slot = pool_slot(k_ring, slot)
                    gstore(
                        k_slot.iterator.toint()
                        + Int64(
                            cute.crd2idx(
                                (head_idx, ring_slot, math_warp - 1, 4 * lane), k_slot.layout
                            )
                        )
                        * 2,
                        [w0, w1],
                    )
                if v_store:
                    vrow = 3 * t + v_update
                    v_word = sel(live, U.pack_f16x2(y[4], y[5]), zero_word, Uint32)
                    sstore(
                        sv_addr
                        + Int32(v_layout((vrow, v_dim)) * 2)
                        + sel(vrow >= 16, v_hi, 0, Int32),
                        [v_word],
                    )

    # ------------------------------------------------------------------------------------------- SMEM-staged conv
    # Byte offsets in SX, SC, sPanel, the V home and sRawV carry the 128-B swizzle: 16-B chunk bits 4..6 ^= bits 7..9
    # (Sw<3,4,3> on bytes, the TMA's SWIZZLE_128B). SX, SC and sRawV are 1024-B aligned, so it is the address swizzle
    # the TMA writes; sPanel uses it on its own offsets (writer and reader alike).
    def _swizzle128(self, offset):
        return offset ^ (((offset >> 7) & 7) << 4)

    def _weight_lane_words(self, buf_addr, row_offset, lane_run):
        """One lane's 64-B conv-weight run, 16 words (4 128-bit shared loads), at byte row_offset + 64 lane_run of
        the Sw<3,4,3> buffer at buf_addr (row_offset a multiple of 128, so the run is half of one 128-B row). The
        swizzle permutes the run's four 16-B quads within it: quad pair sits at swizzle(row_offset + 64 lane_run) ^ 16
        pair."""
        words = []
        if self.fused_conv_weight_lane_offset:
            lane_offset = self._swizzle128(row_offset + 64 * lane_run)
            for pair in range(4):
                words += sload(buf_addr + (lane_offset ^ (16 * pair)), 4)
        else:
            for pair in range(4):
                words += sload(
                    buf_addr + self._swizzle128(row_offset + 16 * (4 * lane_run + pair)), 4
                )
        return words

    def _kq_channel_base(self, head_idx, vector):
        """First conv channel of SX row vector `vector` (0 = Q, 1..3 = K update vector - 1) of head head_idx."""
        H = self.heads
        if isinstance(vector, int):
            return q_run(head_idx, H) if vector == 0 else k_run(head_idx, vector - 1, H)
        return sel(vector == 0, q_run(head_idx, H), k_run(head_idx, vector - 1, H), Int32)

    @cute.jit
    def _conv_tmas(self, x, conv_weight, k_ring):
        """TMA atoms: raw K (box T tokens x 3 updates x 64 keys) and raw Q (T x 64) of one item from x into
        SX (rows 3t + u, query_row + t; one box per key half), raw V (T tokens x 3 updates x 64 values) into sRawV, the
        K / Q conv weights of one SX row (128 channels x 4 taps) into SC, and the K-ring store of a full window (SX's K
        rows of one key half -> ring slots s .. s + T - 1)."""
        H, pitch, rows, T = self.heads, self.x_pitch, x.shape[0], self.tokens
        # raw K / V as (rows, u, h d): u's stride is H runs, so one (T, 3, 64) box still fetches a head's 3 update rows
        raw_k = cute.make_tensor(
            x.iterator + NU * DV * H,
            cute.make_layout((rows, NU, H * DK), stride=(pitch, H * DK, 1)),
        )
        raw_q = cute.make_tensor(
            x.iterator + (NU * DV + NU * DK) * H,
            cute.make_layout((rows, DK * H), stride=(pitch, 1)),
        )
        sw128 = cute.make_swizzle(3, 4, 3)
        tma_raw_k = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            raw_k,
            cute.make_composed_layout(
                sw128, 0, cute.make_layout((T, NU, 64), stride=(NU * 64, 64, 1))
            ),
            cta_tiler=(T, NU, 64),
        )
        tma_raw_q = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            raw_q,
            cute.make_composed_layout(sw128, 0, cute.make_layout((T, 64), stride=(64, 1))),
            cta_tiler=(T, 64),
        )
        raw_v = cute.make_tensor(
            x.iterator, cute.make_layout((rows, NU, H * DV), stride=(pitch, H * DV, 1))
        )
        tma_raw_v = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            raw_v,
            cute.make_composed_layout(
                sw128, 0, cute.make_layout((T, NU, DV), stride=(NU * DV, DV, 1))
            ),
            cta_tiler=(T, NU, DV),
        )
        # conv_weight [704 H, 4] as 64-element columns: one box = 8 columns = 128 channels x 4 taps.
        weights = cute.make_tensor(
            conv_weight.iterator, cute.make_layout((64, C_HEAD * H * WIDTH // 64), stride=(1, 64))
        )
        tma_weights = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            weights,
            cute.make_composed_layout(sw128, 0, cute.make_layout((64, 8), stride=(1, 64))),
            cta_tiler=(64, 8),
        )
        tma_k_store = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.logical_divide(k_ring, (None, None, None, None, 64)),
            cute.make_composed_layout(
                sw128,
                0,
                cute.make_layout((1, 1, T, NU, (64, 1)), stride=(0, 0, NU * 64, 64, (1, 1536))),
            ),
            cta_tiler=(1, 1, T, NU, 64),
        )
        return tma_raw_k, tma_raw_q, tma_raw_v, tma_weights, tma_k_store

    @cute.jit
    def _issue_raw_x(self, ctx, batch_idx, head_idx, lane):
        """W0: the item's raw BF16 K / Q rows into SX (x_full: lane 0's expect_tx 1024 T + 31 arrivals) and its raw V
        rows into sRawV (rows 3t + u, v_full: expect_tx 384 T + 31 arrivals) by TMA (fused_conv_engine "smem_staged"
        only)."""
        if cutlass.const_expr(self.fused_conv_engine != "smem_staged"):
            return
        T = self.tokens
        x_full = ctx["x_full"]
        if lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(x_full, 1024 * T)
        else:
            cute.arch.mbarrier_arrive(x_full)
        dst = cute.recast_ptr(
            ctx["sX"].iterator, dtype=BFloat16, swizzle_=cute.make_swizzle(3, 4, 3)
        )
        tma_raw_k, tma_raw_q = ctx["tma_raw_k"], ctx["tma_raw_q"]
        for half in cutlass.range(2, unroll=1):
            k_box = cute.domain_offset(
                (batch_idx * T, 0, head_idx * DK + half * 64), tma_raw_k.tma_tensor
            )
            q_box = cute.domain_offset(
                (batch_idx * T, head_idx * DK + half * 64), tma_raw_q.tma_tensor
            )
            tma_copy(
                tma_raw_k.atom,
                cute.local_tile(k_box, (T, NU, 64), (0, 0, 0)),
                cute.make_tensor(dst + half * 2048, tma_raw_k.smem_layout.outer),
                x_full,
            )
            tma_copy(
                tma_raw_q.atom,
                cute.local_tile(q_box, (T, 64), (0, 0)),
                cute.make_tensor(
                    dst + half * 2048 + 64 * self.query_row, tma_raw_q.smem_layout.outer
                ),
                x_full,
            )
        v_full = ctx["v_full"]
        if lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(v_full, NU * DV * T * 2)
        else:
            cute.arch.mbarrier_arrive(v_full)
        tma_raw_v = ctx["tma_raw_v"]
        v_box = cute.domain_offset((batch_idx * T, 0, head_idx * DV), tma_raw_v.tma_tensor)
        tma_copy(
            tma_raw_v.atom,
            cute.local_tile(v_box, (T, NU, DV), (0, 0, 0)),
            cute.make_tensor(
                cute.recast_ptr(ctx["sRawV"].iterator, swizzle_=cute.make_swizzle(3, 4, 3)),
                tma_raw_v.smem_layout.outer,
            ),
            v_full,
        )

    @cute.jit
    def _issue_conv_weights(self, ctx, head_idx):
        """W0: the item's K / Q conv weights into SC by TMA, SX row vector v (0 = Q, 1..3 = K) at bytes 1024 v
        (weights_full: expect_tx 4096). SC is free until the history Gram's shared stores, which follow the conv.
        fused_conv_engine "smem_staged" only."""
        if cutlass.const_expr(self.fused_conv_engine != "smem_staged"):
            return
        weights_full = ctx["weights_full"]
        tma_weights = ctx["tma_weights"]
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(weights_full, 4096)
        dst = cute.recast_ptr(ctx["sHistGram"].iterator, dtype=BFloat16)
        for vector in cutlass.range_constexpr(4):
            window = cute.domain_offset(
                (0, self._kq_channel_base(head_idx, vector) // 16), tma_weights.tma_tensor
            )
            tma_copy(
                tma_weights.atom,
                cute.local_tile(window, (64, 8), (0, 0)),
                cute.make_tensor(dst + vector * 512, tma_weights.smem_layout.outer),
                weights_full,
            )

    def _k_published(self, base, hist_len, valid_len):
        """Whether W0 publishes this window's K rows by TMA (`_store_new_k`): a full window under the SMEM conv. The
        math warps store every K row of a short window (t < valid_len) from registers, and, canonical only, the rows of
        a full window whose slot wraps past R - 1. A banked window never wraps."""
        if cutlass.const_expr(self.fused_conv_engine != "smem_staged"):
            return Boolean(False)
        return valid_len == self.tokens

    @cute.jit
    def _store_new_k(self, ctx, slot, head_idx, base, hist_len, opaque_zero):
        """W0 (GdpStages._w0_issue_gram), `_k_published` windows: the window's normalized K rows from SX to the K ring
        slots s + t, s = (base + P) mod R, by TMA, one store per key half in one bulk group (W0 waits its SX reads
        before the next raw-X TMA). Canonical only: the rows of slots s + t >= R are outside the tensor and not
        written; the math warps store them at s + t - R. A banked window (the bank's append slots) never wraps."""
        tma_k_store = ctx["tma_k_store"]
        # SX base rebuilt from the per-item opaque zero: the TMA sources are SMEM constants that ptxas would otherwise
        # hoist out of the item loop (uniform-register spills).
        x_base = cute.recast_ptr(
            cute.make_ptr(
                Float16,
                ctx["sX"].iterator.toint() + opaque_zero,
                cute.AddressSpace.smem,
                assumed_align=1024,
            ),
            swizzle_=cute.make_swizzle(3, 4, 3),
        )
        window = cute.domain_offset(
            (0, 0, self._append_slot0(base, hist_len, ctx["flush_min"]), 0, (0, 0)),
            tma_k_store.tma_tensor,
        )
        for half in cutlass.range_constexpr(2):
            tma_copy(
                tma_k_store.atom,
                cute.make_tensor(x_base + half * 2048, tma_k_store.smem_layout.outer),
                cute.local_tile(
                    window[slot, head_idx, None, None, (None, half)],
                    (self.tokens, NU, 64),
                    (0, 0, 0),
                ),
            )
        cute.arch.cp_async_bulk_commit_group()

    @cute.jit
    def _conv_kq(
        self,
        ctx,
        batch_idx,
        head_idx,
        slot,
        base,
        hist_len,
        valid_len,
        tid,
        phase,
        conv_line,
        replay_pos,
    ):
        """Math warps: the K / Q conv in SX ("smem_staged"; W1 runs the V conv), or the whole K / Q / V conv in one
        register pass ("registers"; W1 runs no V conv). fused_conv_engine picks the engine."""
        if cutlass.const_expr(self.fused_conv_engine == "registers"):
            self._conv_one_pass(
                ctx,
                batch_idx,
                head_idx,
                slot,
                base,
                hist_len,
                valid_len,
                conv_line,
                replay_pos,
                tid,
                hist_len >= ctx["flush_min"],
            )
        else:
            self._conv_kq_smem(
                ctx,
                batch_idx,
                head_idx,
                slot,
                base,
                hist_len,
                valid_len,
                tid,
                phase,
                conv_line,
                replay_pos,
            )

    @cute.jit
    def _conv_kq_smem(
        self,
        ctx,
        batch_idx,
        head_idx,
        slot,
        base,
        hist_len,
        valid_len,
        tid,
        phase,
        conv_line,
        replay_pos,
    ):
        """Math warps (GdpStages._math_item): the K / Q conv in place in SX. Math warp w = warp_idx - 2
        owns SX row vector w (0 = Q rows query_row + t, 1..3 = K rows 3t + w - 1); lane l: channels 8 (l % 16) .. + 7
        of that row vector, tokens t = 2 i + l // 16, i < ceil(T / 2) (odd T: t = T is computed, not stored). The old
        taps are read from the conv state; the raw rows (W0's TMA, x_full) are overwritten in place by the FP16 outputs
        (+0 for t >= valid_len). Writes the conv-state rows of its channels (t < valid_len) and the K ring slots
        (base + P + t) mod R, t < valid_len, that W0 does not publish (`_k_published`). With
        fused_kq_conv_unmasked_full_window, a full window (valid_len == T) runs the token loop without the valid_len
        masks."""
        H = self.heads
        vector = (tid - 64) // 32
        lane = tid % 32
        segment = lane % 16
        parity = lane // 16
        channel = self._kq_channel_base(head_idx, vector) + 8 * segment
        state_row_bytes = C_HEAD * H * 2
        state_addr = (
            ctx["conv_state"].iterator.toint()
            + Int64(conv_line) * self.conv_line_bytes
            + Int64(channel * 2)
        )
        conv_row0 = self._conv_row0(replay_pos)
        tap_rows = self._conv_tap_rows(conv_row0)
        # SX byte address of (row, this lane's 16 B): key half segment // 8 at 4096 B, 128 B rows.
        sx_lane = Int32(ctx["sX"].iterator.toint()) + (segment // 8) * 4096
        chunk = 16 * (segment % 8)
        first_row = sel(vector == 0, self.query_row, vector - 1, Int32)
        row_step = sel(vector == 0, 1, NU, Int32)
        # The register window: rows 0..3 = this lane's first token's taps (positions t - 3 .. t, t = parity). The old
        # taps come straight from the conv state (before the x_full wait: they are not W0's).
        window = cute.make_rmem_tensor((4, 4), Uint32)
        old_rows = [
            sel(parity == 0, tap_rows[0], tap_rows[1], Int32),
            sel(parity == 0, tap_rows[1], tap_rows[2], Int32),
            tap_rows[2],
        ]
        old = [gload(state_addr + Int64(row) * state_row_bytes, 4) for row in old_rows]
        for tap in cutlass.range_constexpr(2):
            for word in cutlass.range_constexpr(4):
                window[tap, word] = old[tap][word]
        cute.arch.mbarrier_wait(ctx["x_full"], phase)
        U.fence_after_sync()
        # Tap 2: position t - 1 (the conv state's last row for t = 0, token 0's raw row for t = 1).
        token0 = sload(sx_lane + first_row * 128 + (chunk ^ ((first_row & 7) << 4)), 4)
        for word in cutlass.range_constexpr(4):
            window[2, word] = sel(parity == 0, old[2][word], token0[word], Uint32)
        row = first_row + row_step * parity
        words = sload(sx_lane + row * 128 + (chunk ^ ((row & 7) << 4)), 4)
        for word in cutlass.range_constexpr(4):
            window[3, word] = words[word]
        cute.arch.mbarrier_wait(ctx["weights_full"], phase)
        U.fence_after_sync()
        sc_addr = Int32(ctx["sHistGram"].iterator.toint())
        weights = self._weight_lane_words(sc_addr, 1024 * vector, segment)
        qk_scale = sel(vector == 0, ctx["scale"], Float32(1.0), Float32)
        window_slot0 = self._append_slot0(base, hist_len, ctx["flush_min"])
        published = self._k_published(base, hist_len, valid_len)
        # This lane's K-ring store base (its byte offset in a 768-B row added): the Int64 address of K ring
        # [slot, head_idx, 0] + offset, or with k_ring_addr_per_store the terms `_k_ring_store_addr` forms each store's
        # address from.
        if cutlass.const_expr(self.k_ring_addr_per_store):
            k_ring_addr = (
                ctx["k_ring"].iterator.toint(),
                slot,
                head_idx,
                (vector - 1) * 256 + 2 * 8 * segment,
            )
        else:
            k_ring_addr = self._k_ring_head_addr(ctx, slot, head_idx) + Int64(
                (vector - 1) * 256 + 2 * 8 * segment
            )
        if cutlass.const_expr(self.conv_rows < self.tokens + WIDTH - 1):
            # x_{T-1}'s conv-state row is tap 0's (R_c = T + 2): every lane's tap loads precede the stores below.
            cute.arch.sync_warp()
        steps = (
            window,
            weights,
            qk_scale,
            valid_len,
            state_addr,
            state_row_bytes,
            conv_row0,
            window_slot0,
            published,
            vector,
            k_ring_addr,
            sx_lane,
            chunk,
            first_row,
            row_step,
            parity,
        )
        if cutlass.const_expr(
            self.tokens not in self.KQ_UNMASKED_FULL_WINDOW_OFF_T
            if self.fused_kq_conv_unmasked_full_window is None
            else self.fused_kq_conv_unmasked_full_window
        ):
            # A full window (valid_len == T, warp-uniform) runs the token loop without the valid_len masks.
            if valid_len == self.tokens:
                self._conv_kq_steps(steps, True)
            elif cutlass.const_expr(self.fused_kq_conv_rolled_partial):
                for step in cutlass.range((self.tokens + 1) // 2, unroll=1):
                    self._conv_kq_step(steps, False, step, None)
            else:
                self._conv_kq_steps(steps, False)
        else:
            self._conv_kq_steps(steps, False)

    @cute.jit
    def _conv_kq_steps(self, steps, full_valid: cutlass.Constexpr):
        """`_conv_kq_smem`'s token loop. full_valid: the window is full (valid_len == T): no output zeroing, the
        conv-state rows stored unconditionally (odd T: not token T), and only the K rows W0 does not publish
        (canonical: slots past R - 1) stored from registers."""
        (
            window,
            weights,
            qk_scale,
            valid_len,
            state_addr,
            state_row_bytes,
            conv_row0,
            window_slot0,
            published,
            vector,
            k_ring_addr,
            sx_lane,
            chunk,
            first_row,
            row_step,
            parity,
        ) = steps
        if cutlass.const_expr(
            self.tokens in self.KQ_PINGPONG_T
            if self.fused_kq_conv_pingpong is None
            else self.fused_kq_conv_pingpong
        ):
            nsteps = (self.tokens + 1) // 2
            for pair in cutlass.range(nsteps // 2, unroll_full=self.fused_kq_conv_unroll):
                for rot in cutlass.range_constexpr(2):
                    self._conv_kq_step(steps, full_valid, 2 * pair + rot, rot)
            if cutlass.const_expr(nsteps % 2):
                self._conv_kq_step(steps, full_valid, nsteps - 1, 0)
        else:
            for step in cutlass.range(
                (self.tokens + 1) // 2, unroll_full=self.fused_kq_conv_unroll
            ):
                self._conv_kq_step(steps, full_valid, step, None)

    @cute.jit
    def _conv_kq_step(self, steps, full_valid: cutlass.Constexpr, step, rot: cutlass.Constexpr):
        """One step of `_conv_kq_steps` (token 2 step + parity; rot: the window rows' roles, see below)."""
        (
            window,
            weights,
            qk_scale,
            valid_len,
            state_addr,
            state_row_bytes,
            conv_row0,
            window_slot0,
            published,
            vector,
            k_ring_addr,
            sx_lane,
            chunk,
            first_row,
            row_step,
            parity,
        ) = steps
        R = self.ring_slots
        token = 2 * step + parity
        # rot None: window rows 0..3 are taps 0..3, the shift moves rows 2, 3 to 0, 1 and the next raw rows load into
        # 2, 3; rot 0 / 1 (fused_kq_conv_pingpong): taps are rows 2 rot + 0..3 (mod 4), the next raw rows load into rows
        # 2 rot, 2 rot + 1 (taps 0, 1 of this step, consumed).
        tap0 = 0 if cutlass.const_expr(rot is None) else 2 * rot
        dst = 2 if cutlass.const_expr(rot is None) else 2 * rot
        taps = [[window[(tap0 + tap) % 4, word] for word in range(4)] for tap in range(WIDTH)]
        y = silu_inplace(conv_taps(weights, taps, 0, 8, self.kq_conv_tap_major), self.silu)
        inv_norm = l2norm_scale(butterfly_sums(sum_squares([y], 8), (8, 4, 2, 1))[0], qk_scale)
        packed = []
        for k in cutlass.range_constexpr(4):
            o0, o1 = cute.arch.mul_packed_f32x2((y[2 * k], y[2 * k + 1]), (inv_norm, inv_norm))
            if cutlass.const_expr(full_valid):
                packed.append(U.pack_f16x2(o0, o1))
            else:
                packed.append(sel(token < valid_len, U.pack_f16x2(o0, o1), Uint32(0), Uint32))
        if cutlass.const_expr(full_valid):
            if cutlass.const_expr(self.tokens % 2):
                # Odd T: the last step's t = T is computed, not stored.
                if token < self.tokens:
                    gstore(
                        state_addr + Int64(self._conv_ring_row(conv_row0, token)) * state_row_bytes,
                        taps[3],
                    )
                    if cutlass.const_expr(not self.banked):
                        if (vector > 0) & (window_slot0 + token >= R):
                            gstore(
                                self._k_ring_store_addr(k_ring_addr, window_slot0 + token - R),
                                packed,
                            )
            else:
                gstore(
                    state_addr + Int64(self._conv_ring_row(conv_row0, token)) * state_row_bytes,
                    taps[3],
                )
                # (banked: W0's TMA publishes every K row of a full window; nothing wraps.)
                if cutlass.const_expr(not self.banked):
                    if (vector > 0) & (window_slot0 + token >= R):
                        gstore(
                            self._k_ring_store_addr(k_ring_addr, window_slot0 + token - R), packed
                        )
        else:
            if token < valid_len:
                gstore(
                    state_addr + Int64(self._conv_ring_row(conv_row0, token)) * state_row_bytes,
                    taps[3],
                )
                ring_slot = window_slot0 + token
                if cutlass.const_expr(self.banked):
                    if (vector > 0) & sel(published, Boolean(False), Boolean(True), Boolean):
                        gstore(self._k_ring_store_addr(k_ring_addr, ring_slot), packed)
                else:
                    if (vector > 0) & sel(published, ring_slot >= R, True, Boolean):
                        ring_slot = sel(ring_slot >= R, ring_slot - R, ring_slot, Int32)
                        gstore(self._k_ring_store_addr(k_ring_addr, ring_slot), packed)
        # The next token's taps: the window moves 2 tokens (raw rows t + 1, t + 2, read before any half-warp
        # overwrites its row below).
        if step < (self.tokens + 1) // 2 - 1:
            if cutlass.const_expr(rot is None):
                for tap in cutlass.range_constexpr(2):
                    for word in cutlass.range_constexpr(4):
                        window[tap, word] = window[tap + 2, word]
            for tap in cutlass.range_constexpr(2):
                row = first_row + row_step * (token + 1 + tap)
                if cutlass.const_expr(self.tokens % 2 and tap == 1):
                    # Odd T: token T has no rows (at T3 its K rows are the Q rows the Q warp writes).
                    if token + 2 < self.tokens:
                        words = sload(sx_lane + row * 128 + (chunk ^ ((row & 7) << 4)), 4)
                        for word in cutlass.range_constexpr(4):
                            window[dst + tap, word] = words[word]
                else:
                    words = sload(sx_lane + row * 128 + (chunk ^ ((row & 7) << 4)), 4)
                    for word in cutlass.range_constexpr(4):
                        window[dst + tap, word] = words[word]
        cute.arch.sync_warp()
        row = first_row + row_step * token
        if cutlass.const_expr(self.tokens % 2):
            # Odd T: the last step's t = T has no rows (at T3 its K rows would be the Q rows).
            if token < self.tokens:
                sstore(sx_lane + row * 128 + (chunk ^ ((row & 7) << 4)), packed)
        else:
            sstore(sx_lane + row * 128 + (chunk ^ ((row & 7) << 4)), packed)

    @cute.jit
    def _conv_v(self, ctx, sv_addr, head_idx, valid_len, lane, flush, conv_args):
        """W1 (GdpStages._w1_item, after its old-U staging): the V conv into the V home, and the conv-state rows of
        the V channels (t < valid_len).

        Lane map: lanes 0..23 own 8 V channels each (update l // 8, values 8 (l % 8) .. + 7). The raw BF16 rows
        3t + l // 8 come from sRawV (W0's TMA, v_full); the FP16 outputs go to the same V home rows (+0 for
        t >= valid_len). The conv weights land in sPanel (12 x 64 BF16, all 32 lanes).

        Sync: the weights are read into registers before W1 arrives on the u_retired mbarrier, which lets W0 write
        the panel. An mbarrier, because named barrier 1 belongs to the math warps and W0 only."""
        if cutlass.const_expr(self.fused_conv_engine != "smem_staged"):
            # The V conv runs on the math warps (the register conv, `_conv_one_pass`): W1 only releases sPanel
            # (u_retired).
            cute.arch.sync_warp()
            U.fence_before_sync()
            cute.arch.mbarrier_arrive(ctx["u_retired"])
            return
        if cutlass.const_expr(self.fused_v_conv_32_lanes):
            self._conv_v_32_lanes(ctx, sv_addr, head_idx, valid_len, lane, flush, conv_args)
            return
        conv_line, replay_pos, phase = conv_args
        H = self.heads
        active = lane < 24
        channel = v_run(head_idx, lane // 8, H) + 8 * (lane % 8)
        state_row_bytes = C_HEAD * H * 2
        state_addr = (
            ctx["conv_state"].iterator.toint()
            + Int64(conv_line) * self.conv_line_bytes
            + Int64(channel * 2)
        )
        conv_row0 = self._conv_row0(replay_pos)
        tap_rows = self._conv_tap_rows(conv_row0)
        raw_addr = Int32(ctx["sRawV"].iterator.toint())
        v_hi = sel(flush, 6144, 0, Int32)
        chunk = 16 * (lane % 8)
        window = cute.make_rmem_tensor((4, 4), Uint32)
        if active:
            for tap in cutlass.range_constexpr(WIDTH - 1):
                words = gload(state_addr + Int64(tap_rows[tap]) * state_row_bytes, 4)
                for word in cutlass.range_constexpr(4):
                    window[tap, word] = words[word]
        panel_addr = Int32(ctx["sPanel"].iterator.toint())
        self._stage_v_weights(ctx, head_idx, lane, panel_addr)
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(not self.v_weights_wait_late):
            cute.arch.cp_async_wait_group(0)
            # Every lane staged weight quads other lanes read.
            cute.arch.sync_warp()
        row0 = lane // 8
        cute.arch.mbarrier_wait(ctx["v_full"], phase)
        U.fence_after_sync()
        if active:
            words = sload(raw_addr + row0 * 128 + (chunk ^ ((row0 & 7) << 4)), 4)
            for word in cutlass.range_constexpr(4):
                window[3, word] = words[word]
        if cutlass.const_expr(self.v_weights_wait_late):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()
        weights = cute.make_rmem_tensor((16,), Uint32)
        weights.fill(0)
        if active:
            words = self._weight_lane_words(panel_addr, 0, lane)
            for i in cutlass.range_constexpr(16):
                weights[i] = words[i]
        # The V weights are in registers: u_retired (all 32 lanes, after sync_warp) releases sPanel to W0's panel rows.
        cute.arch.sync_warp()
        U.fence_before_sync()
        cute.arch.mbarrier_arrive(ctx["u_retired"])
        for token in cutlass.range(self.tokens, unroll=self._v_loop_unroll()):
            next_raw = cute.make_rmem_tensor((4,), Uint32)
            if active and token < self.tokens - 1:
                row = 3 * (token + 1) + row0
                words = sload(raw_addr + row * 128 + (chunk ^ ((row & 7) << 4)), 4)
                for word in cutlass.range_constexpr(4):
                    next_raw[word] = words[word]
            if active:
                taps = [[window[tap, word] for word in range(4)] for tap in range(WIDTH)]
                y = silu_inplace(conv_taps(weights, taps, 0, 8), self.silu)
                if cutlass.const_expr(self.fused_v_conv_unmasked_store):
                    packed = [U.pack_f16x2(y[2 * k], y[2 * k + 1]) for k in range(4)]
                else:
                    packed = [
                        sel(
                            token < valid_len,
                            U.pack_f16x2(y[2 * k], y[2 * k + 1]),
                            Uint32(0),
                            Uint32,
                        )
                        for k in range(4)
                    ]
                row = 3 * token + row0
                sstore(
                    sv_addr
                    + row * 128
                    + (chunk ^ ((row & 7) << 4))
                    + sel(row >= 16, v_hi, 0, Int32),
                    packed,
                )
                if token < valid_len:
                    gstore(
                        state_addr + Int64(self._conv_ring_row(conv_row0, token)) * state_row_bytes,
                        taps[3],
                    )
            if token < self.tokens - 1:
                for tap in cutlass.range_constexpr(WIDTH - 1):
                    for word in cutlass.range_constexpr(4):
                        window[tap, word] = window[tap + 1, word]
                for word in cutlass.range_constexpr(4):
                    window[3, word] = next_raw[word]

    @cute.jit
    def _stage_v_weights(self, ctx, head_idx, lane, panel_addr):
        """W1: the head's V conv weights (3 updates x 64 channels x 4 taps = 96 16-B quads; quad 32 u + l = update u's
        channels 2 l, 2 l + 1) into sPanel by cp.async (not committed): one 512-B run per update (conv_math.v_run)."""
        for group in cutlass.range_constexpr(3):
            quad = lane + 32 * group
            run = ctx["conv_weight"].iterator.toint() + Int64(
                v_run(head_idx, group, self.heads) * WIDTH * 2
            )
            stage_g2s(run + Int64(16 * lane), panel_addr + self._swizzle128(16 * quad), 4)

    def _v_loop_unroll(self):
        """The V conv token loop's unroll hint (V_CONV_ROLLED_FROM_T): 1 (rolled) or -1 (no hint: ptxas decides)."""
        return (
            1 if self.tokens >= self.V_CONV_ROLLED_FROM_T[bool(self.fused_v_conv_32_lanes)] else -1
        )

    @cute.jit
    def _conv_v_32_lanes(self, ctx, sv_addr, head_idx, valid_len, lane, flush, conv_args):
        """fused_v_conv_32_lanes (alternative to `_conv_v`): all 32 lanes, lane l owning values 2 l, 2 l + 1 of every
        update w (channel 64 w + 2 l + h of the head; word w of each row): three 32-bit raw-V / V-home / conv-state
        accesses per token, the weights of its 3 channel pairs (3 128-bit shared loads from sPanel). Same per-channel
        arithmetic as `_conv_v` (conv_taps / silu_inplace over 6 channels)."""
        conv_line, replay_pos, phase = conv_args
        H = self.heads
        state_row_bytes = C_HEAD * H * 2
        # Word w of this lane's state row is at + w H 128 bytes (update w's 64-channel run of the head, H runs apart).
        word_bytes = H * DV * 2
        state_addr = (
            ctx["conv_state"].iterator.toint()
            + Int64(conv_line) * self.conv_line_bytes
            + Int64((v_run(head_idx, 0, H) + 2 * lane) * 2)
        )
        conv_row0 = self._conv_row0(replay_pos)
        tap_rows = self._conv_tap_rows(conv_row0)
        raw_addr = Int32(ctx["sRawV"].iterator.toint())
        v_hi = sel(flush, 6144, 0, Int32)
        # Byte (within a 128-B row) of this lane's word: 16-B chunk lane // 4 (swizzled by the row), word lane % 4.
        chunk = 16 * (lane // 4)
        in_chunk = 4 * (lane % 4)
        window = cute.make_rmem_tensor((4, 3), Uint32)
        for tap in cutlass.range_constexpr(WIDTH - 1):
            for word in cutlass.range_constexpr(3):
                window[tap, word] = gload(
                    state_addr + Int64(tap_rows[tap]) * state_row_bytes + Int64(word_bytes * word),
                    1,
                )[0]
        panel_addr = Int32(ctx["sPanel"].iterator.toint())
        self._stage_v_weights(ctx, head_idx, lane, panel_addr)
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(not self.v_weights_wait_late):
            cute.arch.cp_async_wait_group(0)
            # Every lane staged weight quads other lanes read.
            cute.arch.sync_warp()
        cute.arch.mbarrier_wait(ctx["v_full"], phase)
        U.fence_after_sync()
        for word in cutlass.range_constexpr(3):
            window[3, word] = sload(
                raw_addr + word * 128 + (chunk ^ ((word & 7) << 4)) + in_chunk, 1
            )[0]
        if cutlass.const_expr(self.v_weights_wait_late):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()
        # Channel 2 w + h: quad 32 w + lane, words 2 h, 2 h + 1 (taps 0 / 1, 2 / 3).
        weights = []
        for word in cutlass.range_constexpr(3):
            weights += sload(panel_addr + self._swizzle128(16 * (32 * word + lane)), 4)
        # The V weights are in registers: u_retired (all 32 lanes, after sync_warp) releases sPanel to W0's panel rows.
        cute.arch.sync_warp()
        U.fence_before_sync()
        cute.arch.mbarrier_arrive(ctx["u_retired"])
        for token in cutlass.range(self.tokens, unroll=self._v_loop_unroll()):
            next_raw = cute.make_rmem_tensor((3,), Uint32)
            if token < self.tokens - 1:
                for word in cutlass.range_constexpr(3):
                    row = 3 * (token + 1) + word
                    next_raw[word] = sload(
                        raw_addr + row * 128 + (chunk ^ ((row & 7) << 4)) + in_chunk, 1
                    )[0]
            taps = [[window[tap, word] for word in range(3)] for tap in range(WIDTH)]
            y = silu_inplace(conv_taps(weights, taps, 0, 6), self.silu)
            for word in cutlass.range_constexpr(3):
                if cutlass.const_expr(self.fused_v_conv_unmasked_store):
                    packed = U.pack_f16x2(y[2 * word], y[2 * word + 1])
                else:
                    packed = sel(
                        token < valid_len,
                        U.pack_f16x2(y[2 * word], y[2 * word + 1]),
                        Uint32(0),
                        Uint32,
                    )
                row = 3 * token + word
                sstore(
                    sv_addr
                    + row * 128
                    + (chunk ^ ((row & 7) << 4))
                    + in_chunk
                    + sel(row >= 16, v_hi, 0, Int32),
                    [packed],
                )
            if token < valid_len:
                state_row = Int64(self._conv_ring_row(conv_row0, token)) * state_row_bytes
                for word in cutlass.range_constexpr(3):
                    gstore(state_addr + state_row + Int64(word_bytes * word), [taps[3][word]])
            if token < self.tokens - 1:
                for tap in cutlass.range_constexpr(WIDTH - 1):
                    for word in cutlass.range_constexpr(3):
                        window[tap, word] = window[tap + 1, word]
                for word in cutlass.range_constexpr(3):
                    window[3, word] = next_raw[word]

    @cute.jit
    def _prefetch_next_conv_prefix(self, ctx, next_item, next_slot, conv_line, replay_pos, lane):
        """GdpStages._claim_next_item hook, fused_next_item_tap_l2_prefetch: W0 lanes 0..13 hint the claimed item's
        three old conv-state rows (its tap rows (row0 - 3 + i) mod R_c, row0 = `_conv_row0(replay_pos)`) into L2: lanes
        0..2 the 128-B V runs of updates 0..2, lanes 3..8 the two 128-B halves of K updates 0..2, lanes 9..10 Q's
        halves, lanes 11..13 the last channel of the last V / K run and of Q. With dense conv-state lines every run
        starts 128-B aligned, so each row's runs are covered; a line stride that is not a multiple of 128 B leaves the
        tail line of the first two V / K runs unhinted. No data, no completion: values never depend on it."""
        if cutlass.const_expr(self.fused_next_item_tap_l2_prefetch):
            if (next_slot >= self.live_min) & (lane < 14):
                H = self.heads
                head_idx = next_item % ctx["num_heads"]
                q0 = q_run(head_idx, H)
                k_lane = lane - 3
                channel = sel(
                    lane < 3,
                    v_run(head_idx, lane, H),
                    sel(
                        lane < 9,
                        k_run(head_idx, k_lane >> 1, H) + (k_lane & 1) * 64,
                        sel(
                            lane < 11,
                            q0 + (lane - 9) * 64,
                            sel(
                                lane == 11,
                                v_run(head_idx, NU - 1, H) + DV - 1,
                                sel(
                                    lane == 12,
                                    k_run(head_idx, NU - 1, H) + DK - 1,
                                    q0 + DK - 1,
                                    Int32,
                                ),
                                Int32,
                            ),
                            Int32,
                        ),
                        Int32,
                    ),
                    Int32,
                )
                state_row_bytes = C_HEAD * H * 2
                line_addr = (
                    ctx["conv_state"].iterator.toint()
                    + Int64(conv_line) * self.conv_line_bytes
                    + Int64(channel * 2)
                )
                for row in self._conv_tap_rows(self._conv_row0(replay_pos)):
                    address = line_addr + Int64(row) * state_row_bytes
                    cute.arch.prefetch(
                        cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem).llvm_ptr,
                        cache_level="L2",
                    )

    # ------------------------------------------------------------------------------------------------------ kernel
    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        conv_weight: cute.Tensor,
        conv_state: cute.Tensor,
        conv_state_indices: cute.Tensor,
        bank_words: cute.Tensor,
        gate_logits: cute.Tensor,
        gate_params: cute.Tensor,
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
        scale: Float32,
        flush_min: Int32,
        tma_state_load: cpasync.TmaInfo,
        tma_state_store: cpasync.TmaInfo,
        tma_raw_k: cpasync.TmaInfo,
        tma_raw_q: cpasync.TmaInfo,
        tma_raw_v: cpasync.TmaInfo,
        tma_weights: cpasync.TmaInfo,
        tma_k_store: cpasync.TmaInfo,
        tiled_mma_r: cute.TiledMma,
        tiled_mma_h: cute.TiledMma,
        tiled_mma_fold: cute.TiledMma,
        tiled_mma_hist_gram: cute.TiledMma,
        tiled_mma_new_gram: cute.TiledMma,
        norm_z,
        norm_w,
    ):
        """grid = items, CLC claims (module docstring): the item loop of gdp.py's CLC path with the conv in front
        (GdpStages.smem_conv)."""
        tidx, _, _ = cute.arch.thread_idx()
        first_item, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(tidx // 32)
        num_heads = out.shape[2]
        # The item count B H: a run-time value (the grid; the last-wave test; the item loops' bounds are constants:
        # _loop_end). The choices that depend on it are the batch plan's (fused_batch_plan), made on the host.
        num_items = out.shape[0] * num_heads
        # CLC claims unless every item has its own resident CTA (one wave: the same loop, one item per CTA, no claim).
        use_clc = self._clc_enabled()
        loop_end = self._loop_end(use_clc)
        # Up to fused_prewait_history_max_waves waves (default 2) W0 issues the first item's history loads (old K,
        # checkpoint) before its PDL wait; above, only its checkpoint TMA (as gdp.py).
        history_before_wait = bool(self.batch_plan["history_before_wait"])
        # fused_prewait_history_on_math_warp (prewait_form): the first item's pre-wait old K is staged by math warp 2;
        # W0 issues the checkpoint TMA before its wait.
        prewait_form = self.fused_prewait_history_on_math_warp
        if cutlass.const_expr(prewait_form and not history_before_wait):
            prewait_form = False
        # T4 with masked-ring CLC stages old K before the CTA barrier and the checkpoint after it.
        # Reloading the slot shortens its live range. Both loads still precede W0's PDL wait.
        # fused_checkpoint_split: the same split wherever W0 has pre-wait history.
        split_checkpoint = (
            (
                bool(self.fused_checkpoint_split)
                or (self.tokens == 4 and self.mask_conv_rows and use_clc)
            )
            and history_before_wait
            and not prewait_form
        )
        # fused_state_evict_first: EVICT_FIRST on the checkpoint TMAs ("waves": the replay GDP's rule, more than 2 and
        # at most EVICT_FIRST_WAVES waves).
        evict_first = bool(self.batch_plan["evict_first"])
        smem_plan = self._smem_plan()
        smem, sMailbox, item_retire, tmem_holding_buf = (
            smem_plan[n] for n in ("smem", "sMailbox", "item_retire", "tmem_holding_buf")
        )
        r_done, clc_resp, clc_mbar = (smem_plan[n] for n in ("r_done", "clc_resp", "clc_mbar"))
        # v_full: the raw-V TMA (32 W0 lanes per active item, one with expect_tx).
        v_full = smem.allocate_array(Int64, 1)
        # weights_full: the K / Q conv weights' TMA into SC (one arrival + 4096 tx bytes per active item).
        weights_full = smem.allocate_array(Int64, 1)
        # sRawV: the item's raw V rows 3t + u (BF16, 24 x 64; W0's TMA, SWIZZLE_128B, so 1024-B aligned; last, so
        # its alignment pad is all that is added: the CTA stays at 56 KB, 4 per SM).
        sRawV = smem.allocate_tensor(
            BFloat16, cute.make_layout((NU * 8, DV), stride=(DV, 1)), byte_alignment=1024
        )
        # (8-token size at every T: rows 3t + u of tokens t < T are written.)
        ctx = dict(
            smem_plan,
            x=x,
            conv_weight=conv_weight,
            conv_state=conv_state,
            scale=scale,
            gate_logits=gate_logits,
            gate_params=gate_params,
            out=out,
            diagnostic_u=diagnostic_u,
            k_ring=k_ring,
            u_ring=u_ring,
            g_ring=g_ring,
            seed=seed,
            tma_state_load=tma_state_load,
            tma_state_store=tma_state_store,
            tma_raw_k=tma_raw_k,
            tma_raw_q=tma_raw_q,
            tma_raw_v=tma_raw_v,
            tma_weights=tma_weights,
            tma_k_store=tma_k_store,
            tiled_mma_r=tiled_mma_r,
            tiled_mma_h=tiled_mma_h,
            tiled_mma_fold=tiled_mma_fold,
            tiled_mma_hist_gram=tiled_mma_hist_gram,
            tiled_mma_new_gram=tiled_mma_new_gram,
            state_indices=state_indices,
            hist_len=hist_len,
            ring_start=ring_start,
            valid_len=valid_len,
            conv_state_indices=conv_state_indices,
            bank_words=bank_words,
            num_items=num_items,
            num_heads=num_heads,
            sRawV=sRawV,
            v_full=v_full,
            weights_full=weights_full,
            flush_min=flush_min,
        )
        if cutlass.const_expr(self.state_narrowed):
            ctx["state"] = state
        if cutlass.const_expr(self.gated_norm_eps is not None):
            ctx["norm_z"], ctx["norm_w"] = norm_z, norm_w
        if cutlass.const_expr(evict_first):
            ctx["evict_first"] = True
        if warp_idx == 1:
            cute.arch.alloc_tmem(128, tmem_holding_buf)
            cute.arch.relinquish_tmem_alloc_permit()
        if warp_idx == 0:
            first_batch = first_item // num_heads
            first_slot = Int32(state_indices[first_batch])
            first_hist_len = Int32(hist_len[first_batch])
            first_base = Int32(ring_start[first_batch])
            first_valid_len = Int32(valid_len[first_batch])
            first_conv_line = Int32(conv_state_indices[first_batch])
            first_pos = first_base + first_hist_len
            if cutlass.const_expr(self.banked):
                # banked: the bank_words slot carries the bank words; the stages take the history origin.
                first_base = self._ring_origin(Int32(bank_words[first_batch]))
            else:
                first_base = self._ring_cursor(first_base)
            # Every TMA descriptor W0 uses, prefetched once per CTA (prefetch.tensormap: kernel parameters, no data).
            for tma in (
                tma_state_load,
                tma_state_store,
                tma_raw_k,
                tma_raw_q,
                tma_raw_v,
                tma_weights,
                tma_k_store,
            ):
                cpasync.prefetch_descriptor(tma.atom)
            with cute.arch.elect_one():
                # x_full: the raw-X TMA (32 W0 lanes per item, one with expect_tx).
                self._init_barriers(smem_plan, 32, use_clc)
                cute.arch.mbarrier_init(weights_full, 1)
                cute.arch.mbarrier_init(v_full, 32)
                cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.fused_first_item_early):
                # The first item's conv weights (not a layer output) before the PDL wait.
                cute.arch.sync_warp()
                if first_slot >= self.live_min:
                    self._issue_conv_weights(ctx, first_item % num_heads)
            if cutlass.const_expr(prewait_form):
                cute.arch.sync_warp()
                # Only the checkpoint TMA here; math warp 2 stages old K after the barrier, W0 waits after it.
                if first_slot >= self.live_min:
                    self._w0_loads(
                        ctx,
                        False,
                        first_item % num_heads,
                        first_slot,
                        Int32(0),
                        Int32(0),
                        tidx % 32,
                        False,
                        True,
                    )
            elif cutlass.const_expr(history_before_wait):
                # The first item's old K and checkpoint before W0's griddepcontrol.wait (neither is a layer output).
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
                        split_checkpoint,
                    )
                if cutlass.const_expr(self.pdl and not split_checkpoint):
                    cute.arch.griddepcontrol_wait()
            if tidx == 0:
                sMailbox[MB_SLOT, 0] = first_slot
                sMailbox[MB_HIST_LEN, 0] = first_hist_len
                sMailbox[MB_BASE, 0] = first_base
                sMailbox[MB_VALID_LEN, 0] = first_valid_len
                sMailbox[MB_OPAQUE_ZERO, 0] = Int32(0)
                sMailbox[MB_OPAQUE_ZERO, 1] = Int32(0)
                sMailbox[MB_CONV_LINE, 0] = first_conv_line
                sMailbox[MB_REPLAY_POS, 0] = first_pos
        if cutlass.const_expr(self.tokens < 8):
            if warp_idx >= 2:
                self._zero_dead_x_rows(smem_plan["sX_rows"], smem_plan["sX_rows_layout"], tidx - 64)
        cute.arch.barrier()
        # Loop cursor = item << 3 | phase bits, as gdp.py (bit0: active items, bit1: flush items, bit2: mailbox buffer).
        if warp_idx == 0:
            if cutlass.const_expr(prewait_form):
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not history_before_wait or split_checkpoint):
                # Only the first checkpoint remains to issue before W0's PDL wait. Its _w0_item skips it.
                first_state_slot = sMailbox[MB_SLOT, 0]
                if first_state_slot >= self.live_min:
                    self._w0_loads(
                        ctx,
                        False,
                        first_item % num_heads,
                        first_state_slot,
                        Int32(0),
                        Int32(0),
                        tidx % 32,
                        False,
                        True,
                    )
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.fused_first_item_early):
                if sMailbox[MB_SLOT, 0] >= self.live_min:
                    self._issue_raw_x(
                        ctx, first_item // num_heads, first_item % num_heads, tidx % 32
                    )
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
                    conv_line,
                    pos,
                ) = self._item_header(sMailbox, cursor, num_heads)
                self._maybe_launch_dependents(item, num_items)
                lane = tid % 32
                flush = item_hist_len >= flush_min
                if cursor != first_item << 3:
                    if previous_active:
                        # SX's and sRawV's last reader of the previous item is R (r_done[1]: W1 issues R after its V
                        # conv). No proxy fence here: SX / sRawV's generic accessors fence on their own side. The
                        # math warps (conv) fence before their named-barrier-1 arrive, which W0 syncs in the item; W1
                        # (the V conv's sRawV reads) fences at old_k_ready, before R and tcgen05.commit(r_done[1]).
                        # The commit chain orders the async readers. A generic SX / sRawV access by W0, or one after
                        # those fences, would need a fence here.
                        cute.arch.mbarrier_wait(r_done[1], (cursor & 1) ^ 1)
                        U.fence_after_sync()
                # The previous item's checkpoint store and K-ring TMA store have read SS / SX.
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                if slot >= self.live_min:
                    if cutlass.const_expr(self.fused_first_item_early):
                        if cursor != first_item << 3:
                            self._issue_raw_x(ctx, batch_idx, head_idx, lane)
                    else:
                        self._issue_raw_x(ctx, batch_idx, head_idx, lane)
                if cursor != first_item << 3:
                    # The retire: the previous solve has read the W0-written tables, SC and the panel, which this item
                    # rewrites; only the raw-X / raw-V TMAs above go ahead of it.
                    self._retire_item(item_retire, ((cursor >> 2) & 1) ^ 1)
                # The gate logits of (token, update) (t, u) at lane 3t + u < 24 (b logit) and of token t at lane t < 8
                # (a logit), read once the item is retired (raw_gates: always the in_proj logits here).
                gate_b = BFloat16(0.0)
                gate_a = BFloat16(0.0)
                if slot >= self.live_min:
                    if lane < NU * self.tokens:
                        gate_b = gate_logits[
                            self._row(
                                "gate_logits", gate_logits, batch_idx * self.tokens + lane // 3
                            ),
                            (lane % 3) * num_heads + head_idx,
                        ]
                    if cutlass.const_expr(not self.fused_gate_tables_on_math_warp):
                        if lane < self.tokens:
                            gate_a = gate_logits[
                                self._row(
                                    "gate_logits", gate_logits, batch_idx * self.tokens + lane
                                ),
                                NU * num_heads + head_idx,
                            ]
                    if cutlass.const_expr(self.fused_first_item_early):
                        if cursor != first_item << 3:
                            self._issue_conv_weights(ctx, head_idx)
                    else:
                        self._issue_conv_weights(ctx, head_idx)
                gate_inputs = (gate_b, gate_a)
                if cutlass.const_expr(
                    self.fused_gate_params_with_logits and not self.fused_gate_tables_on_math_warp
                ):
                    a_log = Float32(0.0)
                    dt_bias = Float32(0.0)
                    history_value = Float32(0.0)
                    if slot >= self.live_min:
                        a_log = gate_params[0, head_idx]
                        dt_bias = gate_params[1, head_idx]
                        if lane < item_hist_len:
                            entry = item_base + lane
                            if cutlass.const_expr(not self.banked):
                                entry = sel(
                                    entry < self.ring_slots, entry, entry - self.ring_slots, Int32
                                )
                            history_value = pool_get(g_ring, slot, head_idx, entry)
                    gate_inputs = (gate_b, gate_a, a_log, dt_bias, history_value)
                # Lane 0 asks the scheduler to cancel one not-yet-launched CTA (its blockIdx becomes this CTA's next
                # item); _claim_next_item reads the response mid-item.
                if cutlass.const_expr(use_clc):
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
                    if cutlass.const_expr(prewait_form):
                        # The first item's checkpoint TMA (W0) and old K (math warp 2) went before the wait.
                        is_first = cursor == first_item << 3
                        if cutlass.const_expr(use_clc):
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
                                history_issued=is_first,
                                state_issued=is_first,
                                opaque_zero=opaque_zero,
                                gate_inputs=gate_inputs,
                            )
                        else:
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
                                defer_store_wait=True,
                                history_issued=is_first,
                                state_issued=is_first,
                                opaque_zero=opaque_zero,
                                gate_inputs=gate_inputs,
                            )
                    elif cutlass.const_expr(not use_clc and history_before_wait):
                        # One item per CTA: nothing follows (the next item, item + grid, does not exist).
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
                            defer_store_wait=True,
                            history_issued=cursor == first_item << 3,
                            opaque_zero=opaque_zero,
                            gate_inputs=gate_inputs,
                        )
                    elif cutlass.const_expr(not use_clc):
                        # fused_prewait_history_max_waves = 0 at one wave: only the checkpoint TMA went before the wait.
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
                            defer_store_wait=True,
                            state_issued=cursor == first_item << 3,
                            opaque_zero=opaque_zero,
                            gate_inputs=gate_inputs,
                        )
                    elif cutlass.const_expr(history_before_wait):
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
                            opaque_zero=opaque_zero,
                            gate_inputs=gate_inputs,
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
                            opaque_zero=opaque_zero,
                            gate_inputs=gate_inputs,
                        )
                else:
                    if cutlass.const_expr(use_clc):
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
                # Orders lane 0's mailbox stores before the other W0 lanes read them.
                cute.arch.sync_warp()
                previous_active = slot >= self.live_min
                cursor = self._next_cursor(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)
                clc_phase = clc_phase ^ Int32(1)
            self._retire_item(item_retire, ((cursor >> 2) & 1) ^ 1)
            # The last checkpoint / K-ring stores' global writes complete, once per CTA.
            cute.arch.cp_async_bulk_wait_group(0)
        elif warp_idx == 1:
            # W1 reads layer outputs (x, into the V home) only after its PDL wait.
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            cursor = first_item << 3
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
                    conv_line,
                    pos,
                ) = self._item_header(sMailbox, cursor, num_heads)
                flush = item_hist_len >= flush_min
                if slot >= self.live_min:
                    phase = cursor & 1
                    flush_phase = (cursor >> 1) & 1
                    self._w1_item(
                        ctx,
                        flush,
                        batch_idx,
                        head_idx,
                        slot,
                        item_valid_len,
                        tid % 32,
                        opaque_zero,
                        item_base,
                        item_hist_len,
                        phase,
                        flush_phase,
                        self._gram_c_free_phase(cursor),
                        (conv_line, pos, phase),
                    )
                self._retire_item(item_retire, (cursor >> 2) & 1, False)
                cursor = self._next_cursor(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holding_buf), 128)
        else:
            if cutlass.const_expr(prewait_form):
                # fused_prewait_history_on_math_warp: math warp 2 stages the first item's old K (not a layer output)
                # before its PDL wait, as W0 would (32 lanes, cp.async, old_k_ready's 32 noinc arrivals; W1 / W0 acquire
                # it with old_k_ready + fence.proxy.async as for W0's staging). SKT is untouched before the first item.
                if warp_idx == 2:
                    staged_slot = sMailbox[MB_SLOT, 0]
                    if staged_slot >= self.live_min:
                        self._w0_loads(
                            ctx,
                            sMailbox[MB_HIST_LEN, 0] >= flush_min,
                            first_item % num_heads,
                            staged_slot,
                            sMailbox[MB_BASE, 0],
                            sMailbox[MB_HIST_LEN, 0],
                            tidx % 32,
                            True,
                        )
            # The math warps read layer outputs (x, through SX) only after their PDL wait.
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            cursor = first_item << 3
            # CLC launches (sm_100a builds): the SR seed word once per CTA (after the PDL wait above), not per flush
            # item. One-wave launches keep the per-item load (measured slower with the preload).
            seed_word = (
                Uint32(seed[0]) if cutlass.const_expr(self.sr_seed_preload() and use_clc) else None
            )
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
                    conv_line,
                    pos,
                ) = self._item_header(sMailbox, cursor, num_heads)
                flush = item_hist_len >= flush_min
                if slot >= self.live_min:
                    phase = cursor & 1
                    # flush_parity_at_wait (always on here): the flush-count parity comes from the cursor at its waits.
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
                        None,
                        (conv_line, pos),
                        seed_word=seed_word,
                        cursor=cursor,
                    )
                else:
                    if cutlass.const_expr(self.zero_inactive_out):
                        # A padding item's output rows are stored as +0.
                        self._zero_out_rows(out, batch_idx, head_idx, tid % 128)
                self._retire_item(item_retire, (cursor >> 2) & 1, False)
                if cutlass.const_expr(not use_clc and self.math_single_item):
                    cursor = Int32(loop_end + 4)
                else:
                    cursor = self._next_cursor(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)


FusedConvGdpKernel.kernel.set_name_prefix(
    FusedConvGdpKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class FusedThenNorm:
    """The fused kernel, then the standalone gated norm (gated_norm.GatedNormKernel, the "standalone" placement) on its
    out rows, from one host function (the norm always launched as the fused kernel's PDL dependent)."""

    def __init__(self, fused_kernel, norm_kernel):
        self.fused_kernel, self.norm_kernel = fused_kernel, norm_kernel
        self.ptxas_options = (
            fused_kernel.ptxas_options
        )  # one compile: the fused kernel's options apply to both

    @cute.jit
    def __call__(
        self,
        x,
        conv_weight,
        conv_state,
        conv_state_indices,
        bank_words,
        gate_logits,
        gate_params,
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
        scale: Float32,
        flush_min: Int32,
        stream,
        norm_z,
        norm_w,
    ):
        self.fused_kernel(
            x,
            conv_weight,
            conv_state,
            conv_state_indices,
            bank_words,
            gate_logits,
            gate_params,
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
            scale,
            flush_min,
            stream,
        )
        self.norm_kernel(out, norm_z, norm_w, valid_len, state_indices, stream)


# The fused kernel's batch plan (GdpStages.batch_plan): every build choice that depends on the item count B H.
BATCH_PLAN_FIELDS = (
    "clc",
    "evict_first",
    "history_before_wait",
    "unified_staging",
    "wide_rows",
    "z_l2_prefetch",
)


def fused_batch_plan(items, slots, tokens, knobs=(), norm_impl=None, wide=()):
    """The fused kernel's B-derived build choices for a launch of `items` = B H items on a device with `slots` resident
    CTA slots (host.resident_slots), as ((name, value), ...) sorted (BATCH_PLAN_FIELDS): a compile-key part like the
    knobs, so the compiled code takes B as a run-time value and launches whose plans (and everything else) agree share
    one build. knobs: the launch's tuning knobs ((name, value), ...); norm_impl: the epilogue norm's implementation,
    or None (no epilogue norm); wide: host.wide_rows of out, diagnostic_u, z and gate_logits (the in_proj row pitch
    makes the gate-logit view span >= 2^31 elements at large B; its row offsets then take 64 bits).
      clc                  items > slots: CLC claims (else one item per CTA)
      history_before_wait  items <= fused_prewait_history_max_waves x slots: W0's pre-wait old K (module docstring, PDL)
      evict_first          fused_state_evict_first "always", or "waves" and
                           2 x slots < items <= EVICT_FIRST_WAVES x slots
      z_l2_prefetch        T8, epilogue_lanes norm, items >= Z_L2_MIN_ITEMS
      unified_staging      the unified history staging (GdpStages.unified_staging) and items > SMs
      wide_rows            the batch tensors spanning >= 2^31 elements (ops.wide_index)"""
    assert 0 < items < ITEM_END, "item count out of the item loops' range (gdp_stages.ITEM_END)"
    k = dict(knobs)

    def knob(name):
        return k.get(name, getattr(FusedConvGdpKernel, name))

    unified = (
        tokens < 8
        if knob("fused_unified_history_staging") is None
        else bool(knob("fused_unified_history_staging"))
    )
    evict = knob("fused_state_evict_first")
    plan = dict(
        clc=items > slots,
        history_before_wait=items <= knob("fused_prewait_history_max_waves") * slots,
        evict_first=evict == "always"
        or (evict == "waves" and 2 * slots < items <= EVICT_FIRST_WAVES * slots),
        z_l2_prefetch=tokens == 8 and norm_impl == "epilogue_lanes" and items >= Z_L2_MIN_ITEMS,
        unified_staging=unified and items > slots // SLOTS_PER_SM,
        wide_rows=tuple(sorted(wide)),
    )
    return tuple(sorted(plan.items()))


_COMPILED = {}
LAST_LAUNCH = {}  # the last prepare_fused call's launch shape and options (introspection for tests; not thread-safe)
FUSED_POOL_ARGS = (
    2,
    7,
    11,
    12,
    13,
)  # conv_state, state, k_ring, u_ring, g_ring in prepare_fused's tensors
FUSED_BATCH_ARGS = (
    3,
    4,
    8,
    9,
    10,
    14,
    15,
    16,
)  # the [B, ...] tensors (conv_state_indices .. valid_len)
FUSED_ROW_ARGS = (0, 5)  # the [B*T, ...] tensors: x, gate_logits (and the norm's z)


def fused_view_dims(norm_count):
    """host.run_time_views dims of prepare_fused's tensors plus the norm's (z, weight) when norm_count is 2: the pool
    slot counts, B and B*T run-time."""
    dims = [None] * (18 + norm_count)
    for i in FUSED_POOL_ARGS:
        dims[i] = "pool"
    for i in FUSED_BATCH_ARGS:
        dims[i] = "B"
    for i in FUSED_ROW_ARGS + ((18,) if norm_count else ()):
        dims[i] = "rows"
    return dims


def run_fused(
    x,
    conv_weight,
    conv_state,
    conv_state_indices,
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
    scale,
    gates,
    flush_min=DEFAULT_FLUSH_MIN,
    **options,
):
    """Fused conv + GDP (module docstring), at any B: prepare_fused, then the launch. Returns (out, diagnostic_u)."""
    fn, tensors = prepare_fused(
        x,
        conv_weight,
        conv_state,
        conv_state_indices,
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
        gates=gates,
        flush_min=flush_min,
        **options,
    )
    fn(*tensors, float(scale), int(flush_min), *norm_call_args(options.get("gated_norm")))
    return out, diagnostic_u


def prepare_fused(
    x,
    conv_weight,
    conv_state,
    conv_state_indices,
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
    gates,
    flush_min=DEFAULT_FLUSH_MIN,
    stochastic_rounding=False,
    write_diagnostic_fp32_u=False,
    pdl=False,
    zero_inactive_out=False,
    knobs=None,
    ring_layout="canonical",
    ring_bank=None,
    ring_start_modulus=None,
    silu="ex2rcp",
    null_block_id=-1,
    gated_norm=None,
    gated_norm_impl="epilogue_lanes",
    gated_norm_placement="epilogue",
    launch_dependents=False,
    g_clamp=None,
):
    """The checks and the compiled kernel of one fused launch (compiled on first use): returns (fn, tensors), and
    fn(*tensors, float(scale), int(flush_min), *norm_call_args(gated_norm)) launches it on the current torch
    stream of the tensors' device. fn is a TVM-FFI function (host.compile_ffi): it checks each call's tensors against
    the compiled layouts itself, so a caller may reuse it for later calls with other tensors of the same layouts.
    T = out.shape[1] (1..8) at compile time; shorter windows via valid_len.

    x            [B*T, >= 704H] BF16 view at the in_proj V block (row stride = in_proj pitch)
    conv_state   ring [lines, R_c >= T + 2, 704H] BF16 (row of token position q at q mod R_c; x_0 at
                 ring_start + hist_len + 3, reduced mod R_c in the kernel); conv_state_indices int32 [B]
    gates        (gate_logits, gate_params): the in_proj [b | a] logit view BF16 [B*T, 4H] (b in (u, h) order, then
                 a; unit column stride, 16-B aligned rows) and FP32 [2, H] = (A_log; dt_bias)
    g_clamp      None, or c > 0 (compile-time): log_alpha = max(log_alpha, -c) in FP32 right after the gate math
    scale        the attention scale applied to the normalized Q rows
    flush_min    the history length at which a step flushes (1..9)
    stochastic_rounding  the checkpoint fold rounds with the shared seed (else round to nearest)
    write_diagnostic_fp32_u  write a diagnostic FP32 copy of this step's U rows to diagnostic_u (default False:
                 diagnostic_u is never written; the ring's U rows are always written)
    pdl          launch the fused kernel with programmatic dependent launch (module docstring, "PDL"); the
                 standalone norm, when present, is its PDL dependent either way
    zero_inactive_out  store +0 into the out rows of tokens >= valid_len and of padding requests (else unwritten)
    silu         "ex2rcp" | "tanh" (conv_math.silu_pair). "ex2rcp" is the accurate form (ex2.approx + rcp.approx,
                 ~2 ulp FP32 for z >~ -87; below that the ftz reciprocal flushes to -0, far below FP16 / BF16 range).
                 This low-level entry defaults to "ex2rcp"; gdp_conv_replay defaults to "tanh" and always passes it
    knobs        {name: value} of FusedConvGdpKernel's tuning attributes (KNOBS) for this launch (the dispatch's
                 dispatch.Plan.knobs); None = the defaults
    ring_start_modulus canonical: the multiple of R the caller wraps ring_start at (the op: lcm(R, R_c)); None or R:
                 ring_start < R (GdpStages.ring_start_modulus)
    ring_layout  "canonical" | "banked" (GdpStages.ring_layout; banked: R = 2 S, S >= 8 + T); ring_bank: the
                 requests' bank words, int32 [B] in {0, 1} (banked)
    null_block_id  rows with state_indices <= null_block_id are padding (int >= -1, compile-time;
                 GdpStages.null_block_id)
    gated_norm   None, or (z, weight, eps): out rows are the gated RMSNorm of the GDP output, in the epilogue
                 (gated_norm.py, host.check_gated_norm); fn then takes norm_call_args(gated_norm) = (z, weight) after
                 flush_min ((None, None) without the norm). gated_norm_impl: the epilogue implementation
                 (gated_norm.EPILOGUE_IMPLS); gated_norm_placement "standalone": no epilogue norm,
                 gated_norm.GatedNormKernel after the kernel (FusedThenNorm) instead
    launch_dependents  with pdl: the last kernel (the fused one, or the standalone norm) releases PDL dependents early
                 (GdpStages.launch_dependents, GatedNormKernel); with the standalone norm the fused kernel always
                 releases it (its PDL dependent)
    The replay state, rings and metadata are as the replay GDP's (gdp.py)."""
    batch_size, tokens, heads, _ = out.shape
    stochastic_rounding = bool(stochastic_rounding)
    conv_state, state, k_ring, u_ring, g_ring = (
        one_slot_dense(t) for t in (conv_state, state, k_ring, u_ring, g_ring)
    )
    if silu not in SILU_MODES:
        raise ValueError(f"silu: one of {SILU_MODES}")
    null_block_id = int(null_block_id)
    if null_block_id < -1:
        raise ValueError("null_block_id: an int >= -1")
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
        state_dtypes=("float16", "bfloat16"),
    )
    state_dtype = str(state.dtype).removeprefix("torch.")
    check_conv_inputs(x, conv_weight, conv_state, tokens, heads)
    if x.shape[0] != batch_size * tokens:
        raise ValueError("x must have B*T rows")
    # The conv position ring_start + P + 3 is reduced mod R_c in the kernel, the ring slot mod R (ring_start_modulus):
    # R_c need not divide R. The bank_words tensor slot carries the bank words (banked) or ring_start (canonical; never
    # read).
    bank_words = ring_start
    if ring_start_modulus is not None and (
        ring_layout != "canonical" or int(ring_start_modulus) % k_ring.shape[2]
    ):
        raise ValueError("ring_start_modulus: canonical, a multiple of R")
    if ring_layout != "canonical":
        if (
            ring_layout not in RING_LAYOUTS
            or ring_bank is None
            or k_ring.shape[2] % 2
            or k_ring.shape[2] < min_ring_slots(tokens, ring_layout)
        ):
            raise ValueError("ring_layout='banked': ring_bank and R = 2 S, S >= 8 + T")
        bank_words = ring_bank
    # ring_start (the canonical bank_words) is checked by check_gdp_tensors.
    checked = {"conv_state_indices": conv_state_indices}
    if ring_layout != "canonical":
        checked["ring_bank"] = ring_bank
    for name, m in checked.items():
        if m.dtype != torch.int32 or m.shape != (batch_size,) or not m.is_contiguous():
            raise ValueError(f"{name} must be contiguous int32 [B]")
    gate_logits, gate_params = gates
    if (
        gate_logits.dim() != 2
        or tuple(gate_logits.shape) != (batch_size * tokens, 4 * heads)
        or gate_logits.dtype != torch.bfloat16
        or gate_logits.stride(1) != 1
        or (gate_logits.stride(0) * 2) % 16
        or gate_logits.data_ptr() % 16
    ):
        raise ValueError(
            "gates[0] must be the in_proj [b | a] logit view, BF16 [B*T, 4H], unit column stride, "
            "16-B aligned rows"
        )
    if (
        tuple(gate_params.shape) != (2, heads)
        or gate_params.dtype != torch.float32
        or not gate_params.is_contiguous()
    ):
        raise ValueError("gates[1] must be contiguous FP32 [2, H] = (A_log; dt_bias)")
    tensors = (
        x,
        conv_weight,
        conv_state,
        conv_state_indices,
        bank_words,
        gate_logits,
        gate_params,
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
    assert all(
        tensors[i] is t
        for i, t in zip(FUSED_POOL_ARGS, (conv_state, state, k_ring, u_ring, g_ring))
    )
    if any(t.device != out.device for t in tensors):
        raise ValueError("all tensors must share a CUDA device")
    items = batch_size * heads
    slots = resident_slots(out.device)
    norm = norm_tensors(gated_norm)
    eps = epilogue_eps = norm_key = None
    if norm:
        _, eps = check_gated_norm(gated_norm, batch_size * tokens, heads, out.device)
        if gated_norm_impl not in EPILOGUE_IMPLS or gated_norm_placement not in (
            "epilogue",
            "standalone",
        ):
            raise ValueError(
                f"gated_norm_impl: one of {EPILOGUE_IMPLS}; gated_norm_placement: epilogue | standalone"
            )
        if gated_norm_placement == "standalone":
            # The norm is always the fused kernel's PDL dependent (waits before reading out), whatever `pdl` is.
            norm_key, norm_kernel = standalone_kernel(
                tokens,
                heads,
                eps,
                null_block_id,
                True,
                launch_dependents and pdl,
                batch_size * tokens * heads,
                wide_rows(out=out, z=norm[0]),
            )
        else:
            epilogue_eps = eps
    knobs = tuple(sorted(dict(knobs or {}).items()))
    if not set(dict(knobs)) <= FusedConvGdpKernel.KNOBS:
        raise ValueError(
            f"unknown fused-kernel knobs {sorted(set(dict(knobs)) - FusedConvGdpKernel.KNOBS)}"
        )
    # Every tensor's strides are in the key: the views' static layouts (TMA descriptors, crd2idx) and the pool slot
    # strides (conv_state, state, k_ring, u_ring, g_ring) are compiled in. Every shape is, except the pool tensors'
    # slot count and B (dim 0 of the [B, ...] and [B*T, ...] tensors): run-time extents (host.run_time_views). The
    # choices B makes are the batch plan's (fused_batch_plan), in the key in its place.
    # The fused kernel releases its dependents early when it is the last kernel and asked to (with pdl), or when the
    # standalone norm is its dependent (always).
    trigger = (bool(pdl) and bool(launch_dependents)) or norm_key is not None
    # The non-default options.
    options = {}
    if ring_layout != "canonical":
        options["ring_layout"] = ring_layout
    if ring_start_modulus is not None and int(ring_start_modulus) != k_ring.shape[2]:
        options["ring_start_modulus"] = int(ring_start_modulus)
    if state_dtype != "float16":
        options["state_dtype"] = state_dtype
    if silu != "ex2rcp":
        options["silu"] = silu
    if null_block_id != -1:
        options["null_block_id"] = null_block_id
    if norm:
        options["gated_norm"] = (
            epilogue_eps,
            gated_norm_impl,
            norm_key,
        )  # (z / weight layouts: below)
    if trigger:
        options["launch_dependents"] = True
    if g_clamp is not None:
        options["g_clamp"] = float(g_clamp)
    plan = fused_batch_plan(
        items,
        slots,
        tokens,
        knobs,
        gated_norm_impl if epilogue_eps is not None else None,
        wide_rows(
            out=out, diagnostic_u=diagnostic_u, z=norm[0] if norm else None, gate_logits=gate_logits
        ),
    )
    dims = fused_view_dims(len(norm))
    key = (
        capability,
        stochastic_rounding,
        bool(write_diagnostic_fp32_u),
        plan,
        bool(pdl),
        tuple(layout_key(t, dims[i] is not None) for i, t in enumerate(tensors + norm)),
        bool(zero_inactive_out),
        slots,
        knobs,
        tuple(sorted(options.items())),
    )
    if key not in _COMPILED:
        kernel = FusedConvGdpKernel(
            k_ring.shape[2],
            stochastic_rounding,
            bool(write_diagnostic_fp32_u),
            batch_plan=plan,
            heads=heads,
            x_pitch=x.stride(0),
            conv_rows=conv_state.shape[1],
            pdl=bool(pdl),
            zero_inactive_out=bool(zero_inactive_out),
            resident_slots=slots,
            tokens=tokens,
            knobs=knobs,
            ring_layout=ring_layout,
            state_dtype=state_dtype,
            silu=silu,
            ring_start_modulus=None
            if ring_start_modulus is None or int(ring_start_modulus) == k_ring.shape[2]
            else int(ring_start_modulus),
            conv_line_stride=slot_stride(conv_state),
            k_slot_stride=slot_stride(k_ring),
            null_block_id=null_block_id,
            gated_norm_eps=epilogue_eps,
            gated_norm_impl=gated_norm_impl,
            launch_dependents=trigger,
            g_clamp=None if g_clamp is None else float(g_clamp),
        )
        if norm_key is not None:
            kernel = FusedThenNorm(kernel, norm_kernel)  # pyrefly: ignore[unbound-name]
        views = run_time_views(tensors + norm, dims)
        _COMPILED[key] = compile_ffi(
            kernel,
            compile_arch(capability),
            *views[: len(tensors)],
            Float32(0.0),
            Int32(flush_min),
            env_stream(),
            *views[len(tensors) :],
            ptxas_options=kernel.ptxas_options,
            cache_key=("fused", key),
        )
    LAST_LAUNCH.update(
        tokens=tokens,
        items=items,
        batch_plan=dict(plan),
        pdl=bool(pdl),
        zero_inactive_out=bool(zero_inactive_out),
        knobs=dict(knobs),
        silu=silu,
        gated_norm=None
        if not norm
        else ("standalone" if norm_key is not None else gated_norm_impl),
        **({"ring_layout": ring_layout} if ring_layout != "canonical" else {}),
    )
    return _COMPILED[key], tensors
