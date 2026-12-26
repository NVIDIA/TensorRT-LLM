# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP item stages shared by the replay GDP (gdp.py) and the fused conv + GDP kernel (fused.py).

`GdpStages` is a mixin: the kernel class supplies the item loop (`kernel`), and these methods supply the three role
bodies (`_w0_item`, `_w1_item`, `_math_item`) and the stages they call: the checkpoint-state TMA atoms, TMEM drains,
the old-K / old-U staging, the history Gram result, D, the inverse, the solve and output epilogue, the checkpoint fold
and store, the item header and the per-item retire.

Roles: W0 = warp 0 (loads, coefficient panel, inverse, g-ring append, checkpoint store), W1 = warp 1 (tcgen05 issue,
old-U / V staging), math = warps 2..5. Per item, the scalars hist_len (P) and valid_len are request r's entries of the
[B] tensors of the same names, and base is the item's window base (canonical: ring_start mod R; banked: the history
origin), with the batch_idx / head_idx of the (request, head) item.

SMEM buffers: SS = sState (the checkpoint, or its FP16 operand copy), SX = sX (the X panel: K / Q rows), SC =
sHistGram (the history Gram), SKT = sKt (staged old K; also the V home), UW = sUW / sOldU (staged old U; epilogue
scratch). sPanel holds the coefficient panel.

Attributes the kernel class sets (compile-time):
  small_batch          one item per CTA (grid == items); every signal is an mbarrier. Off the small-batch path the
                       thread-produced signals are named barriers (NBAR_* below).
  tokens               T, the draft tokens per request and step (1..8).
  compact_panel        the X panel holds K rows 0..3T-1 and Q rows from query_row = max(3T, 8) instead of 24 K rows + 8
                       Q rows, so R / H and the solve cover 16 targets instead of 32. Used at T <= 4. At T1 / T2 K
                       rows 3T..7 are padding (zeroed once per CTA with the other dead rows), so the U targets and the
                       queries sit in separate 8-target tiles, as at T3 / T4.
  unified_staging      one old-K / old-U staging body for the flush and non-flush paths, the flush tail in a loop with
                       an opaque trip count (smaller code; compiled only when CTAs share an SM).
  column_inverse       W0 inverts the 8x8 diagonal blocks by columns (`_inverse_cols`) and loads its gate-table words
                       before the gram_done wait.
  inverse_packed_f32x2 with column_inverse: `_inverse_cols` pairs adjacent independent FP32 products and FMAs in
                       packed f32x2 operations. Same operands, order and RN rounding, so the values are byte-identical;
                       W0 runs fewer instructions.
  inverse_branchless_select
                       with column_inverse: every W0 lane selects its diagonal-block input column from the coefficient
                       rows without the lane < 24 branch. Lanes 24..31 invert their own copy of block 2 and store
                       nothing, and segment shuffles stay within 8 lanes. Byte-identical values, fewer W0 instructions.
  zero_inactive_out    store +0 into the output rows of tokens >= valid_len and of padding items (always on in the
                       replay GDP; a compile-time option of the fused kernel, off by default).
  mailbox_words        metadata words per mailbox buffer past the common ones (slot, P, base, valid_len, opaque zero,
                       next item); the fused kernel adds the conv-state line and the conv position.
  raw_gates            beta and log_alpha are computed from the in_proj logits (the fused kernel).
  smem_conv            the fused kernel (fused.py): the conv runs on SMEM-staged raw inputs, K / Q on the math warps
                       (in place in SX, `_conv_kq`), V on W1 (in the V home, `_conv_v`, after W1's old-U staging). W0
                       issues the new Gram once SX holds the conv's K / Q (`_w0_issue_gram`) and, on flush, the first
                       fold half (`_w0_issue_fold0`); W1 waits gram_done instead of issuing it. sPanel and SC first
                       hold the item's V / K-Q conv weights. u_retired orders W1's V-weight reads before W0's panel
                       writes. inverse_ready is an mbarrier (32 W0 arrivals), not named barrier 4. Between the solve
                       and the next item's writers the per-item retire is the only sync.
  w0_builds_gate_tables  smem_conv: True has W0 build the gate tables (`_w0_tables`). False has math warp 2 build them,
                       as on the other paths: it loads the gates before the K / Q conv and builds the tables after the
                       conv's publish, and gate_tables_ready is an mbarrier of its 32 arrivals that W0 also waits.
                       fused.py sets it to `not fused_gate_tables_on_math_warp`.
  w0_pdl_wait          W0 also executes griddepcontrol.wait in every `_w0_item` (the fused kernel with pdl). The fused
                       kernel's W0 prologue already waits before the item loop, so this wait returns at once. The
                       replay GDP places its waits in its kernel body.
  state_dtype          the checkpoint's storage dtype: "float16" (SS is the stored checkpoint: TMA load, fold drain in
                       place, TMA store), "bfloat16" or "float32" (SS holds R's FP16 operand copy; the math warps
                       convert it and store the checkpoint). STATE_DTYPES.
  heads, ring_slots, stochastic_rounding, resident_slots.
  write_diagnostic_fp32_u  also store a diagnostic FP32 copy of this step's U rows to diagnostic_u (the ring's U rows
                       are always written).
A smem_conv kernel also supplies `_conv_kq`, `_conv_v`, `_k_published` and `_store_new_k`.
The kernel's context dict may carry `evict_first` (EVICT_FIRST on the X-window and checkpoint TMAs) and carries
`num_items` (the run-time item count B H). The B-derived build choices are the kernel's batch_plan.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float16, Float32, Int32, Int64, Uint32, Uint64
from cutlass.cute.nvgpu import LoadCacheMode, OperandMajorMode, cpasync, tcgen05
from cutlass.cute.nvgpu import warp as warp_ops

from . import gated_norm
from ._ptx import (
    bf16x2_hi_f32,
    bf16x2_lo_f32,
    div_full,
    ex2_approx,
    l2_discard,
    named_barrier_arrive,
    named_barrier_sync,
    opaque,
    pack_bf16x2,
    pack_bf16x2_rs,
    pack_f16x2_rs,
    prefetch_l2,
    tid_x_opaque,
)
from ._umma import U
from .conv_math import LOG2E
from .host import compiling_for_sm103, compiling_for_sm107
from .ops import assumed16, gstore, pool_get, pool_set, sel, sload, sstore, tma_copy, wide_index

RING_LAYOUTS = ("canonical", "banked")


def min_ring_slots(tokens, ring_layout="canonical"):
    """The smallest K / U / g ring R (physical slots per (pool slot, head)) a T-token step needs. A step reads P
    history entries and appends n <= T tokens; it flushes iff P >= flush_min (<= 9), so P <= 8 + T at step start.

    - canonical: the P history slots and the T appended ones are distinct, so R >= 8 + 2T.
    - banked: a bank holds P <= 8 + T entries (a non-flush step appends after P <= 8), so two banks of >= 8 + T slots.

    A larger allocation works (the op accepts up to min_ring_slots(8)): the kernels take R (and the bank size R / 2)
    from the ring's shape at compile time, and the layout does not depend on T, so rings sized for the largest T in use
    serve every smaller T."""
    return 2 * (8 + tokens) if ring_layout == "banked" else 8 + 2 * tokens


# Checkpoint storage dtypes (compile-time `state_dtype`). R = S [K; Q]^T is an FP16 x FP16 tcgen05 MMA (K / Q are
# FP16; a kind::f16 MMA with a BF16 A and an FP16 B is an illegal instruction on sm_100a although the descriptor has
# separate A / B format fields). SS (64 x 128, 16 KB) therefore always holds an FP16 operand:
#   float16   SS is the checkpoint: W0's TMA load, the fold drain in place (FP32 fold from the FP16 values, RN or SR to
#             FP16), W0's TMA store.
#   bfloat16  W0's TMA loads the BF16 checkpoint into SS (same bytes). Non-flush: the math warps convert SS to FP16 in
#             place (exact for 2^-14 <= |s| < 65504, the FP16 state's own range) and arrive on state_ready, which R
#             waits instead of state_full. Flush: the fold takes the history products as one FP16 operand (as
#             float16; no hi / lo split: BF16's storage rounding swamps it), the drain adds decay x the BF16 values in
#             FP32, rounds to BF16 (RN, or SR with all 32 seed bits: cvt.rs.bf16x2), stores that to global from
#             registers (no TMA store) and writes its exact FP16 conversion into SS for R.
#   float32   no TMA (the FP32 checkpoint is 32 KB). Non-flush: the math warps write it RN-narrowed to FP16 into SS
#             (state_ready). Flush: the fold MMA takes the history products (weight x U, FP32) as an FP16 hi / lo pair
#             (_build_d split: D_hi at TMEM cols 32.., D_lo at cols 0..; _issue_fold_half_lo), the drain reads the old
#             FP32 values from global and adds decay x old in FP32, stores FP32 to global (never rounded) and writes
#             the RN-narrowed FP16 into SS for R.
# Either way R reads the stored checkpoint (FP32: narrowed RN). FP16 builds compile none of this.
STATE_DTYPES = ("float16", "bfloat16", "float32")
# The default flush_min: the largest the rings allow (host.check_gdp_tensors), so the fewest flushes.
DEFAULT_FLUSH_MIN = 9

# Mailbox rows (sMailbox[row, buffer], two buffers): the next item's metadata, written one item ahead by W0.
MB_SLOT = 0  # state slot (state_indices)
MB_HIST_LEN = 1  # P
MB_BASE = 2  # the window base (banked: the history origin)
MB_VALID_LEN = 3  # valid_len
MB_OPAQUE_ZERO = 4  # always 0 (_item_header: loop-variant descriptor bases)
MB_NEXT_ITEM = 5  # CLC: the claimed next item
# The CLC item loops' exit sentinel: no next item (a failed claim). A build-time constant above every item index
# (launches have fewer items: gdp_batch_plan / fused_batch_plan), so a CLC loop's bound ITEM_END * 8 (the cursor:
# item << 3 | phase bits) is not the run-time item count (one-wave loops keep the run-time bound: GdpStages._loop_end).
ITEM_END = 1 << 27
MB_EXTRA = 6  # mailbox_words extra rows from here (fused: MB_CONV_LINE, MB_REPLAY_POS)
MB_CONV_LINE = 6  # fused: the conv-state line
MB_REPLAY_POS = 7  # fused: ring_start + hist_len (the conv position before CONV_POS_OFFSET)

# Named barriers for the per-item signals whose producers are threads (id 0 is the prologue's bar.sync), used off the
# small-batch path only. A warp blocked in barrier.cta.sync issues nothing; an mbarrier try_wait re-polls on every
# barrier-unit wake-up.
#
# RACECHECK NOTE. compute-sanitizer racecheck (observed with compute-sanitizer 2025.3, `--tool racecheck
# --racecheck-report all`) reports shared-memory hazards on multi-item CLC launches whose two accesses are ordered by
# one of these named-barrier edges. The small-batch path compiles no named barrier and is clean; memcheck and
# synccheck are clean on every launch shape. The reports are tool false positives. Only these edges are flagged; every
# other named-barrier edge is clean:
#   - the per-item retire, NBAR_RETIRE (write-after-read / read-after-write; see _retire_item);
#   - mailbox words 6 / 7 (the next item's conv-state line and conv position, stored in _claim_next_item) against the
#     header reads, ordered by the retire (read-after-write / write-after-read);
#   - gate_tables_ready toward W0, NBAR_TABLES_TO_W0 (read-after-write: math warp 2's gate-table stores -> W0's
#     reads after the sync; at both its arrive and its sync).
# Why they are false positives: PTX barrier{.cta}.arrive / .sync guarantee that when the barrier completes, the prior
# memory accesses of each participating thread are performed relative to all participants, and an arrive
# synchronizes-with the sync of the same generation. A producer's reads and writes before its arrive therefore
# happen-before the consumer's accesses after its sync. Thread counts and ids are fixed, and each barrier completes one
# generation per item (producers of item i + 1 arrive only after the 192-thread retire of item i). racecheck models
# write -> arrive -> sync -> read but not read -> arrive -> sync -> write (write-after-read). Once a CTA mixes
# producer-side arrive with unaligned sync, it also flags pairs that a full-CTA named sync orders. Outputs are
# byte-identical to the all-mbarrier form of this kernel, including under racecheck.
# Control experiment: a minimal kernel with the same named-barrier arrive / sync pattern plus an unaligned retire
# reproduces the write-after-read class, while its all-mbarrier twin is clean. Re-check when the tool, the driver or
# this barrier set changes.
NBAR_SX_READY = 1  # smem_conv: the conv's K / Q in SX (math arrives, W0 syncs; 160)
NBAR_RETIRE = 2  # per-item retire (all roles sync; 192 threads)
NBAR_INVERSE_READY = 4  # inverse_ready (W0 arrives, math syncs; 160)
NBAR_D_READY = 5  # d_ready (math arrives; W1 syncs, or W0 on smem_conv flush items; 160)
NBAR_TABLES_TO_MATH = 6  # gate_tables_ready among the math warps (128)
NBAR_STORE_READY_W0 = 7  # flush store_ready[half] toward W0: 7 + half (math arrives, W0 syncs; 160)
NBAR_STAGING_DONE = 9  # staging_done (W0 and W1 arrive, math syncs; 192)
NBAR_TABLES_TO_W0 = 11  # gate_tables_ready toward W0 (math arrives, W0 syncs; 160)
NBAR_GRAM_C_FREE = 12  # gram_c_free (W0 arrives, W1 syncs; 64)
NBAR_FOLD0_FREE = 13  # flush fold_free[0] (math arrives, W1 syncs; 160)
NBAR_STORE_READY_W1 = (
    14  # flush store_ready[half] toward W1: 14 + half (math arrives, W1 syncs; 160)
)
# gated_norm.NBAR_NORM = 3: the gated norm's exchange (epilogue scratch, or SC for epilogue_smem_rows; math syncs; 128),
# compiled only with gated_norm_eps set, on every path including small_batch (the RACECHECK NOTE's "small-batch path
# compiles no named barrier" holds only without it).
assert gated_norm.NBAR_NORM not in (
    NBAR_SX_READY,
    NBAR_RETIRE,
    NBAR_INVERSE_READY,
    NBAR_D_READY,
    NBAR_TABLES_TO_MATH,
    NBAR_STORE_READY_W0,
    NBAR_STORE_READY_W0 + 1,
    NBAR_STAGING_DONE,
    NBAR_TABLES_TO_W0,
    NBAR_GRAM_C_FREE,
    NBAR_FOLD0_FREE,
    NBAR_STORE_READY_W1,
    NBAR_STORE_READY_W1 + 1,
)


# Gate math with fixed roundings (_ptx.py "gate math"): bit-identical to the conv's log_alpha_of / sigmoid_of for every
# BF16 logit, so the fused kernel and the separate conv produce the same gates.
@cute.jit
def gate_log_alpha(a_raw, a_log, dt_bias, clamp: cutlass.Constexpr = None):
    """log_alpha = -exp(A_log) * softplus(a + dt_bias), softplus threshold 20 (a: the BF16 in_proj logit); clamp
    (compile-time float c > 0, or None): then max(log_alpha, -c) in FP32 (gdp_conv_replay's g_clamp)."""
    x = Float32(a_raw) + dt_bias
    e = ex2_approx(cute.arch.fmin(x, Float32(20.0)) * Float32(LOG2E))
    s = e + Float32(1.0)
    du = s - Float32(1.0)
    lg = cute.math.log(s)  # pyrefly: ignore[missing-attribute]
    sp_lo = cutlass.select_(du == Float32(0.0), e, lg * div_full(e, du))
    softplus = cutlass.select_(x > Float32(20.0), x, sp_lo)
    log_alpha = (Float32(0.0) - ex2_approx(a_log * Float32(LOG2E))) * softplus
    if cutlass.const_expr(clamp is not None):
        log_alpha = cute.arch.fmax(log_alpha, Float32(-clamp))
    return log_alpha


@cute.jit
def gate_beta(b_raw):
    """beta = sigmoid(b) = 1 / (1 + exp(-b)) (b: the BF16 in_proj logit)."""
    return div_full(
        Float32(1.0), ex2_approx((Float32(0.0) - Float32(b_raw)) * Float32(LOG2E)) + Float32(1.0)
    )


def _gload_f32(address, n):
    """n FP32 values at a 16-B aligned global address (n / 4 128-bit global loads); returns a list."""
    regs = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    cute.autovec_copy(
        cute.make_tensor(
            cute.make_ptr(Float32, address, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout(n),
        ),
        regs,
    )
    return [regs[i] for i in range(n)]


def _gstore_f32(address, values):
    """Store FP32 values to a 16-B aligned global address (128-bit global stores)."""
    n = len(values)
    regs = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    for i in range(n):
        regs[i] = values[i]
    cute.autovec_copy(
        regs,
        cute.make_tensor(
            cute.make_ptr(Float32, address, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout(n),
        ),
    )


def _private_copy(tiled_mma):
    """A private copy of a shared TiledMma whose ACCUMULATE field a body sets: Atom.set mutates the trait in place, and
    the shared object is traced once per body, so an in-place update would leak an SSA value across regions."""
    return tiled_mma.__new_from_mlir_values__(tiled_mma.__extract_mlir_values__())


class GdpStages:
    """Mixin of the per-item GDP stages; see the module docstring."""

    if TYPE_CHECKING:
        small_batch: bool
        ring_slots: int
        raw_gates: bool
        stochastic_rounding: bool
        zero_inactive_out: bool
        mailbox_words: int
        resident_slots: int
        write_diagnostic_fp32_u: bool
        w0_pdl_wait: bool
        _k_published: Any
        _store_new_k: Any
        _conv_v: Any
        _conv_kq: Any

    g_clamp = None  # compile-time max(log_alpha, -g_clamp) of in-kernel gates (FusedConvGdpKernel), or None
    tokens = 8
    compact_panel = False
    unified_staging = False
    column_inverse = False
    inverse_packed_f32x2 = False
    inverse_branchless_select = False
    smem_conv = False
    w0_builds_gate_tables = True
    # short_one_copy (the separate GDP on launches of more than 2 waves; set by GdpReplayKernel): every window takes the
    # same X TMA boxes, W1 zeroes the X rows of a short window's tokens >= valid_len, _stage_v zero-fills their V rows,
    # and one unmasked solve / epilogue with valid_len-masked stores serves every item (_solve_output masked_stores).
    # Otherwise short windows take per-token X boxes and the masked solve / epilogue copy. At 1-2 waves that form is
    # faster than the one-copy form on full windows.
    short_one_copy = False
    # The launch's batch plan (compile-time, set by the kernel class from its batch_plan argument): the build choices
    # that depend on the item count B H, made on the host from it (fused.fused_batch_plan, gdp.gdp_batch_plan), so the
    # compiled code takes B as a run-time value and one build serves every B with the same choices. The shared ones:
    #   clc              CLC claims (items > resident slots); else one item per CTA
    #   unified_staging  the unified staging bodies are compiled (unified_staging and items > SMs: CTAs share an SM)
    #   wide_rows        the batch tensors (by name: out, diagnostic_u, z, gate_logits, q, v) spanning >= 2^31
    #                    elements, whose row offsets are 64-bit (ops.wide_index)
    batch_plan = {"clc": True, "unified_staging": False, "wide_rows": ()}
    # gated_norm_eps (compile-time; the op's `gated_norm`): None = off (the kernels as without the feature). A float:
    # the epilogue stores the gated RMSNorm of gated_norm.py of each query row instead of the row, with this eps
    # compiled in; the kernel then takes the gate view and the weight (ctx norm_z / norm_w).
    gated_norm_eps = None
    # The epilogue implementation with gated_norm_eps (gated_norm.EPILOGUE_IMPLS; "epilogue_lanes" = _norm_query_rows).
    gated_norm_impl = "epilogue_lanes"
    # launch_dependents (compile-time; the op's launch_dependents): W0 executes griddepcontrol.launch_dependents at the
    # start of each item in the launch's last wave (item + resident CTA slots >= items), so a PDL dependent (the
    # standalone gated norm, or the caller's next kernel) launches, and runs its pre-wait prologue, while the last wave
    # computes. Its griddepcontrol.wait still waits for this whole grid's completion and memory flush.
    launch_dependents = False
    # Ring layout (compile-time; the op's `ring_layout`): "canonical" = one R-slot ring per (slot, head), history at
    # slots (ring_start + t) mod R, appends at (ring_start + P + t) mod R; "banked" = two S-slot banks per (slot, head)
    # (S = R / 2 physical slots each), history at S bank + t (t < P <= S, never wraps), non-flush appends at
    # S bank + P + t, flush appends at S (bank ^ 1) + t. In banked the per-item `base` word the stages receive is the
    # history origin S bank (`_ring_origin`), never the caller's ring_start (which then only positions the conv state).
    ring_layout = "canonical"
    # Canonical: the modulus M the caller wraps `ring_start` at (op: lcm(R, R_c)). M == R (or None): ring_start < R,
    # used as the ring slot directly; else the kernels reduce ring_start mod R once per item (`_ring_cursor`, a
    # constant-divisor modulo) and the conv keeps ring_start + P for its own ring (mod R_c).
    ring_start_modulus = None
    # The checkpoint's storage dtype (STATE_DTYPES); not float16: SS holds an FP16 operand copy.
    state_dtype = "float16"
    # Padding rows (the op's null_block_id, compile-time): state_indices <= null_block_id. The item code keeps the
    # loaded value as the slot and tests slot >= live_min = null_block_id + 1, so every null_block_id compiles the
    # same instructions as the default (only the constant differs); the no-item sentinel -1 is never live.
    null_block_id = -1
    # z_l2_prefetch (the fused kernel's compile-time rule, FusedConvGdpKernel): W1 L2-prefetches the item's gated-norm z
    # rows after its old-U staging (_z_l2_prefetch).
    z_l2_prefetch = False
    # release_qv (compile-time; the op's separate path on CLC launches): once an item's Q (x_full) and V (W1's cp.async
    # wait) reads have landed, W1 releases their L2 lines (_release_qv). The conv stores Q / V with an L2 evict_last
    # policy (l2_store_hints) so they survive until the GDP reads them; no read demotes such a line, so without the
    # release they stay protected after the op and hold L2 against the kernels after it. The lines are dropped without
    # write-back (discard.global.L2): the op's workspace holds no valid Q / V after the call, which its contract allows
    # (scratch). The K-ring rows keep their priority (they are the next steps' history).
    release_qv = False
    # Options of the fused kernel (compile-time, default off; fused.py sets them from its fused_* knobs,
    # FusedConvGdpKernel.KNOBS):
    #   k_after_inverse     smem_conv: W0 issues a full window's K-ring TMA store after inverse_ready, not before the
    #                       new Gram.
    #   u_pad_literal       T8 non-flush old-U staging: rows 24..31 are the zero-fill padding (P <= 8), so their copies
    #                       take a constant-false predicate and an invariant source (knob fused_u_pad_constant_copy).
    k_after_inverse = False
    u_pad_literal = False
    # Live-range forms of _math_item (fused knob fused_v_addr; the fused kernel always sets flush_parity_at_wait;
    # same values). At the fused kernel's 80-register cap the DSL 4.8 compiler (NVVM 13.4) keeps values live that the
    # 4.6 one recomputed late, and ptxas spills; which form spills least depends on the knob set, so dispatch picks:
    #   v_addr_form             where the solve's V views (sV / sV_hi) take their SMEM address: "item_start" (a select
    #                           on flush at the item start, the base form; NVVM 13.4 may sink it to the solve, and ptxas
    #                           then keeps the item loops' cursor in vector instead of uniform registers),
    #                           "warp_uniform" (that select marked warp-uniform: it stays at the item start and the
    #                           loops keep the uniform datapath, at the cost of one more live register) or "solve"
    #                           (the selects made at the solve from an opaque re-test of flush: nothing live across the
    #                           item, no uniform cursor).
    #   flush_parity_at_wait    the flush-count parity (cursor >> 1) & 1 re-derived from an opaque cursor at each of its
    #                           two waits instead of being passed in (computed at the item start and kept live).
    v_addr_form = "item_start"
    flush_parity_at_wait = False
    # hist_gram_warp: the math warp (2..4) that stores the non-flush history Gram into SC and fences it toward H before
    # d_ready. The kernel class sets it (fused 2, separate GDP 3) to keep the store off warp 4, which shares SMSP 0 with
    # W0 and is most often the last math warp at d_ready.
    # TMEM invariant: TMEM A holds SX's 32 rows once per 32-lane subpartition (_issue_new_gram's S2T repeat), so every
    # subpartition of the M128 history Gram holds the same 32 x N rows and the warp reads its own lanes 32 (w % 4) + i
    # (tcgen05.ld lane restriction). Keep the repeated S2T and no TMEM write to cols 96.. between the history Gram and
    # this read.
    hist_gram_warp: int
    # claim_split (set by the fused kernel): W0 reads the CLC response and issues the next item's metadata loads
    # (_claim_issue) before its new-Gram issue, and consumes them (_claim_finish) after the inverse_ready arrive. W0 is
    # the fused Gram issuer, so this keeps the response latency and its dependent loads off W0's Gram-issue chain.
    # Same values. The separate GDP uses the whole _claim_next_item: W1 issues its Gram, so W0's claim is off the
    # chain.
    claim_split = False

    @property
    def live_min(self):
        """The smallest live slot, null_block_id + 1 (a compile-time int)."""
        return self.null_block_id + 1

    @property
    def state_narrowed(self):
        """bfloat16 / float32: SS holds R's FP16 operand copy of the stored checkpoint (STATE_DTYPES)."""
        return self.state_dtype != "float16"

    @property
    def fold_split(self):
        """float32: the fold's A operand (the history products) is an FP16 hi / lo pair (_build_d split,
        _issue_fold_half_lo). bfloat16 folds a single FP16 operand, as float16: its 8-bit storage rounding swamps the
        lo term."""
        return self.state_dtype == "float32"

    @property
    def banked(self):
        return self.ring_layout == "banked"

    def sr_seed_preload(self):
        """stochastic_rounding, CLC loops: the math warps load the seed word once per CTA (_math_item's seed_word)
        instead of per flush item. Trace time, sm_100a (B200) only: on sm_103a (B300) the preload measured slower at
        every tested separate and fused cell, so those builds keep the per-item load."""
        return self.stochastic_rounding and not (compiling_for_sm103() or compiling_for_sm107())

    def _use_named_barriers(self):
        """Use named CTA barriers 4..15 only when <=1 CTA/SM or on SM100/SM103; SM107 routes >=4 via mbarriers."""
        return (not self.small_batch) and (not compiling_for_sm107())

    @property
    def bank_slots(self):
        """banked: slots per bank, S = R / 2 (compile-time, from the ring's shape)."""
        return self.ring_slots // 2

    def _ring_origin(self, bank):
        """banked: the history origin (physical slot of history entry 0) of a request's bank word."""
        return Int32(self.bank_slots) * bank

    def _bank_flip(self, origin):
        """banked: the other bank's origin, S - origin for origin in {0, S} (an XOR with S when S is a power of
        2)."""
        if cutlass.const_expr((self.bank_slots & (self.bank_slots - 1)) == 0):
            return origin ^ Int32(self.bank_slots)
        return Int32(self.bank_slots) - origin

    def _ring_cursor(self, ring_start):
        """Canonical: the caller's cursor (0 <= ring_start < ring_start_modulus) -> the ring slot of history entry 0,
        ring_start mod R (the identity when ring_start_modulus == R). banked: unused (the identity)."""
        if cutlass.const_expr(
            self.banked
            or self.ring_start_modulus is None
            or self.ring_start_modulus == self.ring_slots
        ):
            return ring_start
        return Int32(Uint32(ring_start) % Uint32(self.ring_slots))

    def _ring_wrap(self, slot):
        """Ring slot s in [0, 2R) -> s mod R (canonical: one conditional subtract); banked: s (a bank never
        wraps)."""
        if cutlass.const_expr(self.banked):
            return slot
        return sel(slot >= self.ring_slots, slot - self.ring_slots, slot, Int32)

    def _append_slot0(self, origin, hist_len, flush_min):
        """The physical slot of the step's first appended token: canonical (base + P) mod R (base < R,
        P <= 8 + T < R: one conditional subtract); banked S (bank ^ flush) + (flush ? 0 : P), origin = S bank."""
        if cutlass.const_expr(self.banked):
            return sel(hist_len >= flush_min, self._bank_flip(origin), origin + hist_len, Int32)
        return self._ring_wrap(origin + hist_len)

    def _history_source(self, first, limit, unwrapped, wrapped):
        """History staging source base: canonical selects the wrapped base past the ring's end (first >= limit);
        banked history never wraps."""
        if cutlass.const_expr(self.banked):
            return unwrapped
        return sel(first < limit, unwrapped, wrapped, Int64)

    @property
    def w0_tables(self):
        """W0 builds the gate tables (smem_conv with w0_builds_gate_tables)."""
        return self.smem_conv and self.w0_builds_gate_tables

    @property
    def query_row(self):
        """The first Q row of the X panel (and of the solve's targets): 3T (compact panel, T3 / T4), 8 (compact panel,
        T1 / T2: the K rows 3T..7 are padding, so U targets and queries keep separate 8-target tiles as at T3) or 24."""
        if self.compact_panel:
            return max(3 * self.tokens, 8)
        return 24

    @property
    def gram_sources(self):
        """N of the new Gram: the K sources that exist, 16 when 3T <= 16, else 24."""
        return 16 if 3 * self.tokens <= 16 else 24

    @property
    def panel_targets(self):
        """Targets (U rows + queries) R, H and the solve cover: 16 on the compact panel (T <= 4, so query_row + T <=
        16), else 32."""
        return 16 if self.compact_panel else 32

    @property
    def drain_cols(self):
        """N of R and H, and the width of their TMEM drains: 16 or 32."""
        return 16 if self.panel_targets == 16 else 32

    def _publish_next(self, sMailbox, buf, slot, hist_len, base, valid_len):
        """Mailbox buffer `buf` <- the next item's slot, hist_len, window base and valid_len (words 0..3)."""
        sMailbox[MB_SLOT, buf] = slot
        sMailbox[MB_HIST_LEN, buf] = hist_len
        sMailbox[MB_BASE, buf] = base
        sMailbox[MB_VALID_LEN, buf] = valid_len

    def _next_cursor(self, sMailbox, cursor, mailbox_buf, slot, flush, use_clc):
        """The next loop cursor: the claimed item (mailbox word 5; CLC; ITEM_END when none) or item + resident slots
        (one item per CTA: past _loop_end), with the phase bits toggled (the bit layout of the item loops' cursor:
        GdpReplayKernel.kernel)."""
        bits = Int32(4) | sel(slot >= self.live_min, sel(flush, 3, 1, Int32), 0, Int32)
        if use_clc:
            return ((sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] << 3) | (cursor & 7)) ^ bits
        return (cursor + self.resident_slots * 8) ^ bits

    def _loop_end(self, use_clc):
        """Trace time: the item loops' cursor bound, a constant, not the run-time item count. CLC: ITEM_END * 8
        (a failed claim's sentinel). One item per CTA: resident slots * 8 (the plan's clc is off only when items
        <= resident slots; the next cursor, item + resident slots, is past it: the form of the per-B builds'
        item + items, which keeps the loop; a bound the compiler sees the loop exit at drops the loop and the
        T8 schedule spills)."""
        return ITEM_END * 8 if use_clc else self.resident_slots * 8

    def _clc_enabled(self):
        """Trace time: CLC claiming is compiled in unless every item has its own resident CTA slot (the batch plan's
        clc: items <= resident slots means nothing is ever pending, so every claim would fail; the cutoff assumes the
        launch has every SM to itself)."""
        return bool(self.batch_plan["clc"])

    def _row(self, name, tensor, index):
        """ops.wide_index of batch tensor `name` (the batch plan's wide_rows)."""
        return wide_index(tensor, index, name in self.batch_plan["wide_rows"])

    @cute.jit
    def _state_tma(self, state, operation):
        """The checkpoint TMA atom (load or store, by `operation`): one 64 x 64 box per key half between the
        checkpoint and SS."""
        layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((1, 1, 64, (64, 1), 1), stride=(0, 0, 64, (1, 4096), 4096)),
        )
        return cpasync.make_tiled_tma_atom(
            operation,
            cute.logical_divide(state, (None, None, None, 64)),
            layout,
            cta_tiler=(1, 1, 64, 64),
        )

    @cute.jit
    def _drain(self, tiled_mma, tmem_base, tmem_col, math_tidx, n: cutlass.Constexpr):
        """tcgen05.ld of a 64 x n FP32 accumulator at TMEM col tmem_col into this math thread's registers."""
        tCtAcc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((64, n)))
        pointer = cute.make_ptr(
            Float32, tmem_base + tmem_col, cute.AddressSpace.tmem, assumed_align=16
        )
        tCtAcc = cute.make_tensor(pointer, tCtAcc_fake.layout)
        tCtAcc_epi = cute.zipped_divide(tCtAcc, ((64, n),))
        t2r_atom = cute.make_copy_atom(
            tcgen05.Ld16x256bOp(tcgen05.Repetition.x4 if n == 32 else tcgen05.Repetition.x2),
            Float32,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(t2r_atom, tCtAcc_epi[None, 0])
        tTR_tAcc = tiled_copy_t2r.get_slice(math_tidx).partition_S(tCtAcc_epi)
        tCcAcc = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((64, n)))
        tTR_cAcc = tiled_copy_t2r.get_slice(math_tidx).partition_D(
            cute.zipped_divide(tCcAcc, ((64, n),))
        )[None, None, 0]
        tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        cute.copy(tiled_copy_t2r, tTR_tAcc[None, None, 0], tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        return tTR_rAcc

    @cute.jit
    def _drain_fold_contig(self, tiled_mma, tmem_base, math_tidx):
        """tcgen05.ld of the 64 x 64 fold result (TMEM cols 64..127): one row and 32 adjacent keys per math thread.
        Returns the values and their (row, key) coordinates."""
        tCtAcc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((64, 64)))
        tCtAcc = cute.make_tensor(
            cute.make_ptr(Float32, tmem_base + 64, cute.AddressSpace.tmem, assumed_align=16),
            tCtAcc_fake.layout,
        )
        tCtAcc_epi = cute.zipped_divide(tCtAcc, ((64, 64),))
        t2r_atom = cute.make_copy_atom(tcgen05.Ld16x32bx2Op(tcgen05.Repetition.x32), Float32)
        tiled_copy_t2r = tcgen05.make_tmem_copy(t2r_atom, tCtAcc_epi[None, 0])
        thr_copy_t2r = tiled_copy_t2r.get_slice(math_tidx)
        tTR_tAcc = thr_copy_t2r.partition_S(tCtAcc_epi)[None, None, 0]
        tCcAcc = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((64, 64)))
        tTR_cAcc = thr_copy_t2r.partition_D(cute.zipped_divide(tCcAcc, ((64, 64),)))[None, None, 0]
        tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        return tTR_rAcc, tTR_cAcc

    @cute.jit
    def _write_fold_contig(self, folded, tTR_cAcc, sState_words, half, decay, noise):
        # Each thread owns one row and 32 adjacent keys (k0 + 0..31, k0 % 32 == 0); every 8-value segment is one aligned
        # 16-B SMEM transaction. Value: fma(decay, old, folded) as one packed FP32 FMA per word. Addresses: the thread's
        # four 16-B segments differ only in byte-address bits 4..5, which SS's byte swizzle Sw<3,4,3> (source bits 7..9)
        # leaves unchanged, so swz(a + 16 s) == swz(a) ^ 16 s; half 1 is +0x2000 (bit 13, also unswizzled), an address
        # immediate. segment0 is the swizzled address of segment 0 (toint() of a swizzled pointer is pre-swizzle, so the
        # swizzle is applied explicitly). The packed words overwrite the loaded quad, so the 128-bit shared store stores
        # the 128-bit shared load's registers.
        row, key_start = tTR_cAcc[0]
        tile0 = cute.local_tile(sState_words[row, (None, 0)], (4,), (key_start // 8,))
        byte_swizzle = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18)
        )
        segment0 = Int32(byte_swizzle(tile0.iterator.toint()))
        wide = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=128)
        for segment in cutlass.range_constexpr(4):
            tile = cute.make_tensor(
                cute.make_ptr(
                    Uint32,
                    (segment0 ^ Int32(16 * segment)) + Int32(0x2000 * half),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout(4),
            )
            old_words = cute.make_rmem_tensor((4,), Uint32)
            cute.copy(wide, tile, old_words)
            old = cute.recast_tensor(old_words, Float16)
            for word in cutlass.range_constexpr(4):
                lo, hi = cute.arch.fma_packed_f32x2(
                    (decay, decay),
                    (Float32(old[2 * word]), Float32(old[2 * word + 1])),
                    (folded[8 * segment + 2 * word], folded[8 * segment + 2 * word + 1]),
                )
                if cutlass.const_expr(self.stochastic_rounding):
                    old_words[word] = pack_f16x2_rs(lo, hi, noise)
                else:
                    old_words[word] = U.pack_f16x2(lo, hi)
            cute.copy(wide, old_words, tile)

    @cute.jit
    def _state_segment0(self, sState_words, row, key_start):
        """Swizzled SMEM byte address of SS row `row`, keys key_start .. + 7 of half 0 (key_start % 32 == 0); the
        segments of keys + 8 s are this ^ 16 s, half 1 is + 0x2000 (as in _write_fold_contig)."""
        tile0 = cute.local_tile(sState_words[row, (None, 0)], (4,), (key_start // 8,))
        byte_swizzle = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18)
        )
        return Int32(byte_swizzle(tile0.iterator.toint()))

    @cute.jit
    def _state_address(self, ctx, slot, head_idx, row, key):
        """state_narrowed: global byte address of checkpoint element [slot, head, row, key] (64-bit). The slot stride is
        the state view's (static layout: any 16-B multiple, host.is_slot_dense); a dense state keeps the dense index
        math."""
        state = ctx["state"]
        stride0, (_, heads, rows, keys) = state.layout.stride[0], state.layout.shape
        if cutlass.const_expr(isinstance(stride0, int) and stride0 == heads * rows * keys):
            index = (
                (Int64(slot) * Int64(ctx["num_heads"]) + Int64(head_idx)) * Int64(64) + Int64(row)
            ) * Int64(128) + Int64(key)
        else:
            index = Int64(slot) * Int64(stride0) + (
                (Int64(head_idx) * Int64(64) + Int64(row)) * Int64(128) + Int64(key)
            )
        return state.iterator.toint() + index * Int64(4 if self.state_dtype == "float32" else 2)

    @cute.jit
    def _stage_state_operand(self, ctx, flush, slot, head_idx, math_tidx, phase):
        """state_narrowed, math warps, every item: on a non-flush item SS <- R's FP16 operand copy of the stored
        checkpoint (bfloat16: in place from W0's TMA, exact; float32: from global by 128-bit global loads, RN), thread
        t owning row t / 2, keys 32 (t % 2) .. + 31 of each half; then state_ready (every item, so its phase is the
        item parity; W1 waits every phase). SS's previous reader (R) completed before the previous item's h_done; W0's
        next TMA into SS follows this item's retire (and the writers' fence.proxy.async)."""
        if not flush:
            row = math_tidx // 2
            key_start = (math_tidx % 2) * 32
            segment0 = self._state_segment0(ctx["sState_words"], row, key_start)
            for half in cutlass.range_constexpr(2):
                # The half's 32 values first (one memory latency), then the four 16-B SS segments.
                if cutlass.const_expr(self.state_dtype == "bfloat16"):
                    cute.arch.mbarrier_wait(ctx["state_full"][half], phase)
                    stored = [
                        w
                        for segment in range(4)
                        for w in sload((segment0 ^ Int32(16 * segment)) + Int32(0x2000 * half), 4)
                    ]
                    words = [U.pack_f16x2(bf16x2_lo_f32(w), bf16x2_hi_f32(w)) for w in stored]
                else:
                    stored = _gload_f32(
                        self._state_address(ctx, slot, head_idx, row, half * 64 + key_start), 32
                    )
                    words = [U.pack_f16x2(stored[2 * w], stored[2 * w + 1]) for w in range(16)]
                for segment in cutlass.range_constexpr(4):
                    sstore(
                        (segment0 ^ Int32(16 * segment)) + Int32(0x2000 * half),
                        words[4 * segment : 4 * segment + 4],
                    )
            cute.arch.fence_view_async_shared()
        cute.arch.mbarrier_arrive(ctx["state_ready"])

    @cute.jit
    def _write_fold_narrowed(self, ctx, folded, tTR_cAcc, half, decay, noise, slot, head_idx):
        """state_narrowed fold drain (the thread's row and 32 keys of `half`, as _write_fold_contig): new = fma(decay,
        old, folded) in FP32 from the stored old values (bfloat16: SS, W0's TMA; float32: global), stored to global in
        the state's dtype (bfloat16: RN, or SR with `noise`; float32: as is; returned as (address, values) for
        _store_fold_narrowed) and R's FP16 operand into SS (bfloat16: the stored value, exact; float32: RN)."""
        row, key_start = tTR_cAcc[0]
        segment0 = self._state_segment0(ctx["sState_words"], row, key_start)
        address = self._state_address(ctx, slot, head_idx, row, half * 64 + key_start)
        smem = [(segment0 ^ Int32(16 * segment)) + Int32(0x2000 * half) for segment in range(4)]
        # The 32 old values first (one memory latency), then the FMAs and the stores.
        if cutlass.const_expr(self.state_dtype == "bfloat16"):
            old = [
                f(w)
                for segment in range(4)
                for w in sload(smem[segment], 4)
                for f in (bf16x2_lo_f32, bf16x2_hi_f32)
            ]
        else:
            old = _gload_f32(address, 32)
        new = [Float32(0.0)] * 32
        for pair in cutlass.range_constexpr(16):
            new[2 * pair], new[2 * pair + 1] = cute.arch.fma_packed_f32x2(
                (decay, decay),
                (old[2 * pair], old[2 * pair + 1]),
                (folded[2 * pair], folded[2 * pair + 1]),
            )
        if cutlass.const_expr(self.state_dtype == "bfloat16"):
            if cutlass.const_expr(self.stochastic_rounding):
                stored = [pack_bf16x2_rs(new[2 * w], new[2 * w + 1], noise) for w in range(16)]
            else:
                stored = [pack_bf16x2(new[2 * w], new[2 * w + 1]) for w in range(16)]
            operand = [U.pack_f16x2(bf16x2_lo_f32(w), bf16x2_hi_f32(w)) for w in stored]
        else:
            operand = [U.pack_f16x2(new[2 * w], new[2 * w + 1]) for w in range(16)]
        for segment in cutlass.range_constexpr(4):
            sstore(smem[segment], operand[4 * segment : 4 * segment + 4])
        return address, (stored if self.state_dtype == "bfloat16" else new)

    @cute.jit
    def _store_fold_narrowed(self, address, values):
        """The stored checkpoint values of _write_fold_narrowed to global, issued after the half's SS publish (its
        fence.proxy.async is a CTA-scope memory barrier that would otherwise wait for these stores)."""
        if cutlass.const_expr(self.state_dtype == "bfloat16"):
            for segment in cutlass.range_constexpr(4):
                gstore(address + Int64(16 * segment), values[4 * segment : 4 * segment + 4])
        else:
            for segment in cutlass.range_constexpr(8):
                _gstore_f32(address + Int64(16 * segment), values[4 * segment : 4 * segment + 4])

    @cute.jit
    def _store_history_gram(self, tiled_mma, tmem_base, lane, sHistGram):
        tCtAcc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, 32)))
        tmem_acc = tmem_base + 96
        if cutlass.const_expr(self.hist_gram_warp % 4 != 0):
            # This warp's TMEM subpartition (lane field = address bits 16..31).
            tmem_acc = tmem_acc + ((32 * (self.hist_gram_warp % 4)) << 16)
        tCtAcc = cute.make_tensor(
            cute.make_ptr(Float32, tmem_acc, cute.AddressSpace.tmem, assumed_align=16),
            tCtAcc_fake.layout,
        )
        tCtAcc_epi = cute.zipped_divide(tCtAcc, ((128, 32),))
        t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
        tiled_copy_t2r = tcgen05.make_tmem_copy(t2r_atom, tCtAcc_epi[None, 0])
        thr_copy_t2r = tiled_copy_t2r.get_slice(lane)
        tTR_tAcc = thr_copy_t2r.partition_S(tCtAcc_epi)[None, None, 0]
        tCcAcc = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, 32)))
        tCcAcc_epi = cute.zipped_divide(tCcAcc, ((128, 32),))
        tTR_cAcc = thr_copy_t2r.partition_D(tCcAcc_epi)[None, None, 0]
        tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        target = tTR_cAcc[0][0]
        copy_f16x8 = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), Float16, num_bits_per_copy=128
        )
        for group in cutlass.range_constexpr(4):
            words = cute.make_rmem_tensor((8,), Float16)
            # SX and the ring rows are normalized FP16, so the history Gram is stored as RN(G) with no norm scale.
            for pair in cutlass.range_constexpr(4):
                # The N24 history Gram's columns 24..31 (TMEM cols 120..127, never written) are stored as +0.
                if cutlass.const_expr(group < 3):
                    words[2 * pair] = Float16(tTR_rAcc[8 * group + 2 * pair])
                    words[2 * pair + 1] = Float16(tTR_rAcc[8 * group + 2 * pair + 1])
                else:
                    words[2 * pair] = Float16(0.0)
                    words[2 * pair + 1] = Float16(0.0)
            destination = cute.local_tile(sHistGram[target, None], (8,), (group,))
            destination = cute.make_tensor(destination.iterator.align(16), destination.layout)
            cute.copy(copy_f16x8, words, destination)

    @cute.jit
    def _cp_async16_zfill_ptr(self, destination_tensor, source_pointer, source_bytes):
        # A zero-filling 16-B cp.async (source_bytes 16 or 0) from a gmem pointer, so constant row offsets fold into
        # the async global-to-shared copy's address. Used for old K, and for V in _stage_v.
        source_tensor = cute.make_tensor(source_pointer, cute.make_layout(8))
        predicate = cute.make_rmem_tensor((8,), cutlass.Boolean)
        predicate.fill(source_bytes == 16)
        cute.copy(
            cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=LoadCacheMode.GLOBAL), Float16, num_bits_per_copy=128
            ),
            source_tensor,
            destination_tensor,
            pred=predicate,
        )

    @cute.jit
    def _cp_async16_ptr(self, destination, source):
        # 16-B cp.async from pointers, so block-constant offsets fold into the addresses.
        cute.copy(
            cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=LoadCacheMode.GLOBAL), Float16, num_bits_per_copy=128
            ),
            cute.make_tensor(source, cute.make_layout(8)),
            cute.make_tensor(destination, cute.make_layout(8)),
        )

    def _old_k_lanes(self, k_ring, sKt_rows, slot, head_idx, base, lane, rows):
        """This lane's old-K staging addresses: the (row, key) coordinates of its 16-B segments, its first ring row and
        two 64-bit source bases (unwrapped / wrapped once), and its four swizzled SKT destination bases."""
        producer = cute.make_tiled_copy_tv(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float16, num_bits_per_copy=128),
            cute.make_layout((2, 16), stride=(16, 1)),
            cute.make_layout((1, 8), stride=(8, 1)),
        )
        coordinates = producer.get_slice(lane).partition_S(cute.make_identity_tensor((rows, 128)))
        # The staged rows are FP16 K-ring rows (the history Gram's B and the fold's Kt). The byte swizzle rides on the
        # pointer; the tensor is partitioned once and each constexpr row pair selects its 16-B fragment.
        smem_rows = cute.make_tensor(
            cute.recast_ptr(sKt_rows.iterator, swizzle_=cute.make_swizzle(3, 4, 3)),
            cute.composition(sKt_rows.layout.outer, cute.make_layout((rows, 128), stride=(1, 64))),
        )
        destinations = producer.get_slice(lane).partition_D(smem_rows)
        # The (slot, head) ring as flat rows (3 R, 128); history row r of token r // 3 lives at flat row 3 * base + r,
        # wrapped once (0 <= base < R, rows < 3R). Two per-lane 64-bit bases (unwrapped / wrapped), then a per-pair
        # select and a constant +512 B per row pair (an address immediate).
        ring_rows_k = cute.make_tensor(
            pool_get(k_ring, slot, head_idx, None, None, None).iterator,
            cute.make_layout((3 * self.ring_slots, 128), stride=(128, 1)),
        )
        lane_row0, lane_key = coordinates[0, 0, 0]
        first_flat = 3 * base + lane_row0
        src_unwrapped = (
            ring_rows_k.iterator.toint()
            + Int64(cute.crd2idx((first_flat, lane_key), ring_rows_k.layout)) * 2
        )
        src_wrapped = src_unwrapped - Int64(3 * self.ring_slots * 128 * 2)
        # Row pair k's destination is off0 + 0x100 k (pre-swizzle bytes) with off0's bits 8..9 clear, so under SKT's
        # byte swizzle Sw<3,4,3> (source bits 7..9) it is swz(off0 + 0x100 (k % 4)) + 0x400 (k // 4): four swizzled
        # bases plus address immediates. dest0_raw is the pre-swizzle address (toint() of a swizzled pointer is
        # pre-swizzle).
        dest0 = destinations[None, 0, 0]
        dest0_raw = dest0.iterator.toint()
        swizzle = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18)
        )
        dest_bases = [Int32(swizzle(dest0_raw + Int32(0x100 * j))) for j in range(4)]
        return coordinates, lane_row0, first_flat, src_unwrapped, src_wrapped, dest0, dest_bases

    @cute.jit
    def _stage_old_k(
        self,
        k_ring,
        sKt_rows,
        slot,
        head_idx,
        base,
        hist_len,
        lane,
        old_k_ready,
        rows: cutlass.Constexpr,
    ):
        """Stage the item's old K rows from the K ring into SKT by cp.async (zero-filled past 3 P rows), then arrive
        on old_k_ready. rows = 32 (non-flush): rows 0..23, the N24 history Gram's operand. rows = 64 (flush): rows
        0..47, the K = 48 fold's operand, leaving rows 48..63 for the flush V."""
        coordinates, _, first_flat, src_unwrapped, src_wrapped, dest0, dest_bases = (
            self._old_k_lanes(k_ring, sKt_rows, slot, head_idx, base, lane, rows)
        )
        for chunk in cutlass.range_constexpr(rows // 32):
            # Non-flush stages 24 rows (pairs 0..11; the N24 history Gram never reads rows 24..31). Flush stages 16
            # pairs per chunk.
            for row_pair in cutlass.range_constexpr(12 if rows == 32 else 16):
                row, _ = coordinates[0, chunk * 16 + row_pair, 0]
                pair = chunk * 16 + row_pair
                copy_bytes = Int32(0)
                # Both rows of a constexpr pair share this zero-padding bound.
                if cutlass.const_expr(pair < (12 if rows == 32 else 24)):
                    copy_bytes = sel(row < 3 * hist_len, 16, 0, Int32)
                    # pointer-domain constant offset (+512 B per row pair) so it can fold into the async
                    # global-to-shared copy's address
                    source_ptr = (
                        cute.make_ptr(
                            Float16,
                            self._history_source(
                                first_flat,
                                3 * self.ring_slots - 2 * pair,
                                src_unwrapped,
                                src_wrapped,
                            ),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        + 2 * pair * 128
                    )
                    self._cp_async16_zfill_ptr(
                        cute.make_tensor(
                            cute.make_ptr(
                                Float16,
                                dest_bases[pair % 4] + Int32(0x400 * (pair // 4)),
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            dest0.layout,
                        ),
                        source_ptr,
                        copy_bytes,
                    )
                # Flush pairs 24..31 (SKT rows 48..63 of both halves) are not staged: the K = 48 fold never reads
                # them, and flush V lands there.
            cute.arch.cp_async_commit_group()
        cute.arch.cp_async_mbarrier_arrive_noinc(old_k_ready)

    @cute.jit
    def _stage_old_k_unified(
        self, k_ring, sKt_rows, slot, head_idx, base, hist_len, lane, old_k_ready, flush
    ):
        """`_stage_old_k` for both paths in one body (unified_staging): row pairs 0..11 (rows 0..23) for both, pairs
        12..23 (flush rows 24..47) in a loop over three groups of four whose trip count (0 on non-flush items) is
        opaque to the compiler, so the loop stays rolled. One commit group."""
        coordinates, lane_row0, first_flat, src_unwrapped, src_wrapped, dest0, dest_bases = (
            self._old_k_lanes(k_ring, sKt_rows, slot, head_idx, base, lane, 64)
        )
        for pair in cutlass.range_constexpr(12):
            row, _ = coordinates[0, pair, 0]
            copy_bytes = sel(row < 3 * hist_len, 16, 0, Int32)
            # pointer-domain constant offset (+512 B per row pair) so it can fold into the async global-to-shared
            # copy's address
            source_ptr = (
                cute.make_ptr(
                    Float16,
                    self._history_source(
                        first_flat, 3 * self.ring_slots - 2 * pair, src_unwrapped, src_wrapped
                    ),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                + 2 * pair * 128
            )
            self._cp_async16_zfill_ptr(
                cute.make_tensor(
                    cute.make_ptr(
                        Float16,
                        dest_bases[pair % 4] + Int32(0x400 * (pair // 4)),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    dest0.layout,
                ),
                source_ptr,
                copy_bytes,
            )
        # opaque trip count, so LLVM keeps this short flush-only loop rolled (smaller code)
        for group in cutlass.range(3, opaque(sel(flush, 6, 3, Int32)), 1, unroll=1):
            for j in cutlass.range_constexpr(4):
                tail_pair = 4 * group + j
                tail_row = lane_row0 + 2 * tail_pair
                tail_bytes = sel(tail_row < 3 * hist_len, 16, 0, Int32)
                # +512 B per row pair, added in bytes so the pointer keeps its 16-B alignment
                tail_source = cute.make_ptr(
                    Float16,
                    self._history_source(
                        first_flat, 3 * self.ring_slots - 2 * tail_pair, src_unwrapped, src_wrapped
                    )
                    + Int64(512) * Int64(tail_pair),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                self._cp_async16_zfill_ptr(
                    cute.make_tensor(
                        cute.make_ptr(
                            Float16,
                            dest_bases[j] + Int32(0x400) * group,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        dest0.layout,
                    ),
                    tail_source,
                    tail_bytes,
                )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_mbarrier_arrive_noinc(old_k_ready)

    @cute.jit
    def _build_d(
        self,
        tiled_mma_h,
        tmem_base,
        math_tidx,
        sOldU,
        sHistWeight,
        num_entries: cutlass.Constexpr,
        defer_wait: cutlass.Constexpr = False,
        split: cutlass.Constexpr = False,
    ):
        """D = weights x old U into TMEM (cols 32..): ldmatrix.trans of the staged old U, each entry scaled by its
        history weight, written with tcgen05.st. defer_wait: skip the tcgen05.wait::st (the caller waits later).
        split (float32 state, flush; fold_split): D is the FP16 rounding hi of the FP32 product p, and lo = FP16(p - hi)
        goes to TMEM cols 0.. (TMEM A, free after gram_done on flush items; R overwrites it only after both fold halves:
        it follows F1 in W1's tcgen05 order, and F1 follows F0's drain), so the fold D_hi Kt + D_lo Kt carries p to
        about 2^-22 relative (_issue_fold_half_lo)."""
        tCtD_fake = tiled_mma_h.make_fragment_A(tiled_mma_h.partition_shape_A((64, num_entries)))
        tCtD = cute.make_tensor(
            cute.make_ptr(Float16, tmem_base + 32, cute.AddressSpace.tmem, assumed_align=16),
            tCtD_fake.layout,
        )
        if cutlass.const_expr(num_entries == 64):
            r2t_atom = cute.make_copy_atom(tcgen05.St16x256bOp(tcgen05.Repetition.x4), Float16)
        else:
            r2t_atom = cute.make_copy_atom(tcgen05.St16x256bOp(tcgen05.Repetition.x2), Float16)
        tiled_copy_r2t = tcgen05.make_tmem_copy(r2t_atom, tCtD)
        thr_copy_r2t = tiled_copy_r2t.get_slice(math_tidx)
        tRT_cD = thr_copy_r2t.partition_S(
            tiled_mma_h.get_slice(0).partition_A(cute.make_identity_tensor((64, num_entries)))
        )
        tRT_tD = thr_copy_r2t.partition_D(tCtD)
        tRT_rD = cute.make_rmem_tensor(tRT_cD.shape, Float16)
        for index in cutlass.range_constexpr(cute.size(tRT_cD)):
            tRT_rD[index] = Float16(0.0)
        s2r_atom = cute.make_copy_atom(warp_ops.LdMatrix8x8x16bOp(True, 4), Float16)
        s2r_tv_layout = cute.make_layout(
            ((4, 8, 4), (2, 2, 2)), stride=((256, 1, 16), (64, 128, 8))
        )
        tiled_copy_s2r = cute.make_tiled_copy(s2r_atom, s2r_tv_layout, (64, 16))
        tSR_sOldU = tiled_copy_s2r.get_slice(math_tidx).partition_S(sOldU)
        # Per block: one 128-bit shared load (weight quad), then one packed FP32 multiply and one FP32-pair -> FP16x2
        # pack per fragment word, with no entry predicate. Fragment map (num_entries = 32 and 64): element
        # 8 block + 4 r + j holds (row m0 + 8 r, entry 4 (t % 4) + 16 block + j) for math thread t, so fragment word w
        # of a block takes weights (E, E + 1), E = 4 (t % 4) + 16 block + 2 (w % 2).
        # The unpredicated product relies on two invariants, each kept at its writer:
        #   [UW-ZERO] UW rows >= 3P are +0 every item (_stage_old_u's src-size zero-fill);
        #   [W48-WRITTEN] all 48 weights are written every item (entries >= 3P as +0.0: one weight per UW row, three
        #                 per history token), which also covers uninitialized SMEM.
        # Entries >= 3P then give +0.0 * +0.0 = +0. Any change to the old-U staging must keep both.
        frag_words = cute.recast_tensor(tRT_rD, Uint32)
        if cutlass.const_expr(split):
            tCtD_lo = cute.make_tensor(
                cute.make_ptr(Float16, tmem_base, cute.AddressSpace.tmem, assumed_align=16),
                tCtD_fake.layout,
            )
            tRT_tD_lo = thr_copy_r2t.partition_D(tCtD_lo)
            tRT_rD_lo = cute.make_rmem_tensor(tRT_cD.shape, Float16)
            for index in cutlass.range_constexpr(cute.size(tRT_cD)):
                tRT_rD_lo[index] = Float16(0.0)
            frag_words_lo = cute.recast_tensor(tRT_rD_lo, Uint32)
        weight_quads = cute.make_tensor(
            cute.make_ptr(
                Float32, sHistWeight.iterator.toint(), cute.AddressSpace.smem, assumed_align=16
            ),
            cute.make_layout((4, 12), stride=(1, 4)),
        )
        quad_load = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
        )
        lane_quad = math_tidx % 4
        for block in cutlass.range_constexpr(2 if num_entries == 32 else 3):
            old_u_regs = cute.make_rmem_tensor(tSR_sOldU[None, 0, block].shape, Float16)
            cute.copy(tiled_copy_s2r, tSR_sOldU[None, 0, block], old_u_regs)
            quad = cute.make_rmem_tensor((4,), Float32)
            cute.copy(quad_load, weight_quads[None, 4 * block + lane_quad], quad)
            old_u_words = cute.recast_tensor(old_u_regs, Uint32)
            for word in cutlass.range_constexpr(4):
                product_lo, product_hi = cute.arch.mul_packed_f32x2(
                    (quad[2 * (word % 2)], quad[2 * (word % 2) + 1]),
                    (U.f16x2_lo_f32(old_u_words[word]), U.f16x2_hi_f32(old_u_words[word])),
                )
                frag_words[4 * block + word] = U.pack_f16x2(product_lo, product_hi)
                if cutlass.const_expr(split):
                    hi_word = frag_words[4 * block + word]
                    frag_words_lo[4 * block + word] = U.pack_f16x2(
                        product_lo - U.f16x2_lo_f32(hi_word), product_hi - U.f16x2_hi_f32(hi_word)
                    )
        # Every old-U SMEM read is done; the tcgen05.st below reads only registers.
        cute.copy(tiled_copy_r2t, tRT_rD, tRT_tD)
        if cutlass.const_expr(split):
            cute.copy(tiled_copy_r2t, tRT_rD_lo, tRT_tD_lo)
        if cutlass.const_expr(not defer_wait):
            cute.arch.fence_view_async_tmem_store()

    def _old_u_lanes(self, u_ring, sOldU, slot, head_idx, base, lane, rows):
        """This lane's old-U staging addresses: the copy atom, the (entry, value) ids of its 16-B segments, its first
        ring entry and two 64-bit source bases (unwrapped / wrapped once), and its four swizzled UW destination
        bases."""
        global_rows = cute.make_tensor(
            pool_get(u_ring, slot, head_idx, None, None, None).iterator,
            cute.make_layout((3 * self.ring_slots, 64), stride=(64, 1)),
        )
        smem_rows = cute.make_tensor(
            sOldU.iterator,
            cute.composition(sOldU.layout, cute.make_layout((48, 64), stride=(64, 1))),
        )
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=LoadCacheMode.GLOBAL), Float16, num_bits_per_copy=128
        )
        producer = cute.make_tiled_copy_tv(
            atom, cute.make_layout((4, 8), stride=(8, 1)), cute.make_layout((1, 8), stride=(8, 1))
        )
        ids = producer.get_slice(lane).partition_S(cute.make_identity_tensor((rows, 64)))
        # Two per-lane 64-bit row bases (flat row 3 * base + entry, unwrapped / wrapped once), a per-block select and
        # a constant +512 B per 4-row block.
        lane_entry0, lane_value = ids[0, 0, 0]
        first_entry = 3 * base + lane_entry0
        lane_global = cute.local_tile(global_rows, (1, 8), (first_entry, lane_value // 8))[0, None]
        src_unwrapped = lane_global.iterator.toint()
        src_wrapped = src_unwrapped - Int64(3 * self.ring_slots * 64 * 2)
        # 4-row block b's destination is off0 + 0x100 (b % 4) + 0x800 (b // 4) (pre-swizzle bytes) with off0's bits
        # 8..9 clear: four swizzled bases plus address immediates.
        dest0 = cute.local_tile(smem_rows, (1, 8), (lane_entry0, lane_value // 8))[0, None]
        dest0_raw = dest0.iterator.toint()
        swizzle = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18)
        )
        dest_bases = [Int32(swizzle(dest0_raw + Int32(0x100 * j))) for j in range(4)]
        return (
            atom,
            ids,
            lane_entry0,
            first_entry,
            lane_global,
            src_unwrapped,
            src_wrapped,
            dest0,
            dest_bases,
        )

    @cute.jit
    def _stage_old_u(
        self, u_ring, sOldU, slot, head_idx, base, hist_len, lane, u_full, rows: cutlass.Constexpr
    ):
        """W1: the item's old U (the first `rows` UW rows: 32 non-flush, 48 flush) by zero-filling cp.async; u_full
        takes the 32 lanes' noinc arrivals."""
        atom, ids, _, first_entry, lane_global, src_unwrapped, src_wrapped, dest0, dest_bases = (
            self._old_u_lanes(u_ring, sOldU, slot, head_idx, base, lane, rows)
        )
        for block in cutlass.range_constexpr(rows // 4):
            entry, _ = ids[0, block, 0]
            # [UW-ZERO]: this predicated cp.async is the src-size zero-fill form (cp.async.cg ... 16, src_size), so
            # UW rows >= 3P are +0 every item over every row _build_d reads (32 non-flush, 48 flush). _build_d does
            # not predicate on entry < 3P; any other staging must zero these rows explicitly.
            predicate = cute.make_rmem_tensor((8,), cutlass.Boolean)
            if cutlass.const_expr(
                self.u_pad_literal and self.tokens == 8 and rows == 32 and block >= 6
            ):
                # u_pad_literal: non-flush P <= 8, so rows 24..31 are always the zero-fill padding: the same copies
                # and destinations, a constant-false predicate and an invariant in-range source.
                predicate.fill(False)
                source = cute.make_tensor(lane_global.iterator, lane_global.layout)
            else:
                predicate.fill(entry < 3 * hist_len)
                source = cute.make_tensor(
                    cute.make_ptr(
                        Float16,
                        self._history_source(
                            first_entry, 3 * self.ring_slots - 4 * block, src_unwrapped, src_wrapped
                        ),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    + 4 * block * 64,
                    lane_global.layout,
                )
            cute.copy(
                atom,
                source,
                cute.make_tensor(
                    cute.make_ptr(
                        Float16,
                        dest_bases[block % 4] + Int32(0x800 * (block // 4)),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    dest0.layout,
                ),
                pred=predicate,
            )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_mbarrier_arrive_noinc(u_full)

    @cute.jit
    def _stage_old_u_unified(
        self, u_ring, sOldU, slot, head_idx, base, hist_len, lane, u_full, flush
    ):
        """`_stage_old_u` for both paths in one body (unified_staging): 4-row blocks 0..7 (rows 0..31) for both, blocks
        8..11 (flush rows 32..47) in a loop with an opaque trip count (0 on non-flush items). [UW-ZERO] holds as in
        `_stage_old_u`: every UW row _build_d reads is written by the zero-filling copy every item."""
        (
            atom,
            ids,
            lane_entry0,
            first_entry,
            lane_global,
            src_unwrapped,
            src_wrapped,
            dest0,
            dest_bases,
        ) = self._old_u_lanes(u_ring, sOldU, slot, head_idx, base, lane, 48)
        for block in cutlass.range_constexpr(8):
            entry, _ = ids[0, block, 0]
            predicate = cute.make_rmem_tensor((8,), cutlass.Boolean)
            predicate.fill(entry < 3 * hist_len)
            source = cute.make_tensor(
                cute.make_ptr(
                    Float16,
                    self._history_source(
                        first_entry, 3 * self.ring_slots - 4 * block, src_unwrapped, src_wrapped
                    ),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                + 4 * block * 64,
                lane_global.layout,
            )
            cute.copy(
                atom,
                source,
                cute.make_tensor(
                    cute.make_ptr(
                        Float16,
                        dest_bases[block % 4] + Int32(0x800 * (block // 4)),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    dest0.layout,
                ),
                pred=predicate,
            )
        # opaque trip count, so LLVM keeps this short flush-only loop rolled (smaller code)
        for group in cutlass.range(2, opaque(sel(flush, 3, 2, Int32)), 1, unroll=1):
            for j in cutlass.range_constexpr(4):
                tail_block = 4 * group + j
                tail_entry = lane_entry0 + 4 * tail_block
                tail_predicate = cute.make_rmem_tensor((8,), cutlass.Boolean)
                tail_predicate.fill(tail_entry < 3 * hist_len)
                # +512 B per 4-row block, added in bytes so the pointer keeps its 16-B alignment
                tail_source = cute.make_tensor(
                    cute.make_ptr(
                        Float16,
                        self._history_source(
                            first_entry,
                            3 * self.ring_slots - 4 * tail_block,
                            src_unwrapped,
                            src_wrapped,
                        )
                        + Int64(512) * Int64(tail_block),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    lane_global.layout,
                )
                cute.copy(
                    atom,
                    tail_source,
                    cute.make_tensor(
                        cute.make_ptr(
                            Float16,
                            dest_bases[j] + Int32(0x800) * group,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        dest0.layout,
                    ),
                    pred=tail_predicate,
                )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_mbarrier_arrive_noinc(u_full)

    def _evict_first(self, ctx):
        """Trace time: the launch's EVICT_FIRST choice (ctx['evict_first'], set by the kernel class; absent = off)."""
        return "evict_first" in ctx and ctx["evict_first"]

    def _use_unified_staging(self, ctx):
        """Trace time: compile the unified staging bodies (unified_staging) only when CTAs can share an SM, i.e. when
        the launch has more items than SMs (the batch plan's unified_staging)."""
        return bool(self.unified_staging and self.batch_plan["unified_staging"])

    @cute.jit
    def _store_state(
        self,
        sState,
        tma_state_store,
        slot,
        head_idx,
        store_ready,
        phase,
        full_wait: cutlass.Constexpr = True,
        evict_first: cutlass.Constexpr = False,
    ):
        """W0, FP16 state: the checkpoint TMA store of SS, one key half after each store_ready. full_wait: wait for
        the bulk stores to finish here."""
        for half in cutlass.range_constexpr(2):
            if cutlass.const_expr(not self._use_named_barriers()):
                cute.arch.mbarrier_wait(store_ready[half], phase)
            else:
                # store_ready[half] toward W0: named barrier 7 + half (W0 syncs, 160 threads).
                named_barrier_sync(NBAR_STORE_READY_W0 + half, 160)
            tma_copy(
                tma_state_store.atom,
                sState[None, (None, half)],
                tma_state_store.tma_tensor[slot, head_idx, None, (None, half)],
                evict_first=evict_first,
            )
            cute.arch.cp_async_bulk_commit_group()
        if cutlass.const_expr(full_wait):
            cute.arch.cp_async_bulk_wait_group(0)

    @cute.jit
    def _solve_output(
        self,
        projection,
        sPanel,
        sV,
        sEpilogueScratch,
        inverse_ready,
        inverse_phase,
        diagnostic_rows,
        ring_rows,
        output_rows,
        valid_len,
        warp_idx,
        lane,
        is_full_window: cutlass.Constexpr,
        sTargetGate=None,
        sOutRowOffset=None,
        sV_hi=None,
        masked_stores: cutlass.Constexpr = False,
        norm=None,
    ):
        """The solve and the output epilogue (math warps; warp_idx % 4 owns values 16 (warp_idx % 4) .. + 15).

        Targets are the solve's columns: U rows 0..3T-1 (token t, update u at 3t + u) and query rows from query_row
        (token t at query_row + t), panel_targets of them in m16n8 tiles. RHS = V - gate * projection on U targets,
        gate * projection on queries. U = RHS x the block-lower panel sPanel (W0's beta-scaled diagonal inverses, -coef
        below them on U targets, +coef on queries), one k8 source block at a time. The solved U rows go to the U ring
        (FP16), the queries to out (BF16; q_buf carries the scale). Tokens >= the live limit (T, or valid_len on the
        short-window path) store nothing, except +0 into their out rows (zero_inactive_out).

        masked_stores (short_one_copy: every item, is_full_window True): one code path for every valid_len. The SX rows
        (K, Q) and V rows of tokens in [valid_len, T) are +0 there (W1's _zero_short_x, _stage_v's zero-filling copies),
        so such a token's U right-hand side is V - gate * projection = +0 - (+-0) = +0 exactly (its projection rows are
        S x 0 and D x U with D's rows from zero Gram rows), as the masked form stores it, and every solved value
        matches the masked form. Its query right-hand sides may be -0 instead of +0, but dead queries are never stored
        nor sources (wide panel: tile 3 is no source block; compact panel: block 1's A operand zeroes the query
        columns). Only the stores (and write_diagnostic_fp32_u) see valid_len.

        Wide panel (24 + 8 rows): ceil(3T / 8) source blocks, each updating the target tiles after it. Compact panel
        (T <= 4; the code allows 3T <= 15): two source blocks; block 1's RHS is valid only on tile 1's U columns, so
        the query columns take U1 x coef(block 1) with the A operand's query / dead source columns zeroed. At T1 / T2
        (query_row 8) block 1 holds no U row and only block 0 runs.

        norm (gated_norm_eps set): the gate / weight words from gated_norm.prefetch (epilogue_smem_rows: (the
        item-start gate factors, SC's address); it publishes into SC here and normalizes after the solve,
        gated_norm.py). The last slab (every query
        target) then stores its U rows as usual and the query rows through _norm_query_rows."""
        query_row = self.query_row
        target_tiles = self.panel_targets // 8
        num_u_targets = 3 * self.tokens
        live_limit = self.tokens if is_full_window else valid_len
        # At T8 with every token valid the token tests fold away.
        all_tokens_live = is_full_window and self.tokens == 8
        tiled_mma_solve = cute.make_tiled_mma(warp_ops.MmaF16BF16Op(Float16, Float32, (16, 8, 8)))
        thr_mma = tiled_mma_solve.get_slice(lane)
        tCcA = thr_mma.partition_A(cute.make_identity_tensor((16, 8)))
        tCcB = thr_mma.partition_B(cute.make_identity_tensor((8, 8)))
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((16, 32)))
        tCrA = tiled_mma_solve.make_fragment_A(tCcA.shape)
        tCrB = tiled_mma_solve.make_fragment_B(tCcB.shape)
        solved = tiled_mma_solve.make_fragment_C(tCcC.shape)
        tile_coords = thr_mma.partition_C(cute.make_identity_tensor((16, 8)))
        tile_acc = tiled_mma_solve.make_fragment_C(tile_coords.shape)
        # V (FP16 v_buf) is loaded in the A-fragment layout, whose ownership matches solved's C fragment.
        tiled_copy_v = cute.make_tiled_copy_A(
            cute.make_copy_atom(warp_ops.LdMatrix8x8x16bOp(True, 2), Float16), tiled_mma_solve
        )
        thr_copy_v = tiled_copy_v.get_slice(lane)
        # The byte swizzle rides on the pointer, so local_tile keeps affine offsets.
        v_pointer = cute.recast_ptr(sV.iterator, swizzle_=cute.make_swizzle(3, 4, 3), dtype=Float16)
        v_transposed = cute.make_tensor(v_pointer, cute.make_layout((64, 24), stride=(1, 64)))
        v_transposed_hi = v_transposed
        if cutlass.const_expr(not self.compact_panel):
            # V rows 16..23 (target tile 2) through the block-2 view (same layout, base + 6144 B on flush).
            v_transposed_hi = cute.make_tensor(
                cute.recast_ptr(sV_hi.iterator, swizzle_=cute.make_swizzle(3, 4, 3), dtype=Float16),
                cute.make_layout((64, 24), stride=(1, 64)),
            )
        raw_v = cute.make_rmem_tensor(tCcA.shape, Float16)
        if cutlass.const_expr(self.compact_panel):
            for index in cutlass.range_constexpr(16):
                solved[index] = Float32(0.0)
        for rhs_tile in cutlass.range_constexpr(target_tiles):
            # Target tile rhs_tile holds U rows only while 8 * rhs_tile < 3T.
            is_u_tile = rhs_tile < 3 and 8 * rhs_tile < num_u_targets
            if cutlass.const_expr(is_u_tile):
                v_tile = cute.local_tile(
                    v_transposed_hi if rhs_tile == 2 else v_transposed,
                    (16, 8),
                    (warp_idx % 4, rhs_tile),
                )
                cute.copy(tiled_copy_v, thr_copy_v.partition_S(v_tile), thr_copy_v.retile(raw_v))
            # The four sTargetGate x projection products as two packed FP32 multiplies. They are rounded before the
            # FP32 subtraction below (not fused into an FMA).
            rhs_products = []
            for pair in cutlass.range_constexpr(2):
                first = 4 * rhs_tile + 2 * pair
                product_lo, product_hi = cute.arch.mul_packed_f32x2(
                    (sTargetGate[tCcC[first][1]], sTargetGate[tCcC[first + 1][1]]),
                    (projection[first], projection[first + 1]),
                )
                rhs_products.append(product_lo)
                rhs_products.append(product_hi)
            for element in cutlass.range_constexpr(4):
                index = 4 * rhs_tile + element
                target = tCcC[index][1]
                rhs = Float32(0.0)
                if target < query_row:
                    if cutlass.const_expr(is_u_tile or self.tokens == 8):
                        if all_tokens_live or target // 3 < live_limit:
                            rhs = Float32(raw_v[element])
                            rhs -= rhs_products[element]
                else:
                    if all_tokens_live or target - query_row < live_limit:
                        rhs = rhs_products[element]
                solved[index] = rhs
        # smem_conv: an mbarrier (32 W0 arrivals, this item's phase) publishes the panel, as on the small-batch path.
        if cutlass.const_expr((not self._use_named_barriers()) or self.smem_conv):
            cute.arch.mbarrier_wait(inverse_ready, inverse_phase)
        else:
            # inverse_ready: named barrier 4 (math syncs, 160 threads).
            named_barrier_sync(NBAR_INVERSE_READY, 160)
        U.fence_after_sync()
        # Every B fragment comes from W0's FP16 panel sPanel[target, source]: -coef / masked +coef off the diagonal, the
        # beta-scaled inverse on it. One ldmatrix.x4 per source block loads the (32 targets x 8 sources) slab: with the
        # m16n8k8 MMA tiled over N = 32, fragment element 2 n + v is the atom's B value v of target tile n. Target
        # tiles < source_block (above the diagonal) are loaded and not used.
        tiled_mma_panel = cute.make_tiled_mma(
            warp_ops.MmaF16BF16Op(Float16, Float32, (16, 8, 8)), permutation_mnk=(16, 32, 8)
        )
        tiled_copy_panel = cute.make_tiled_copy_B(
            cute.make_copy_atom(warp_ops.LdMatrix8x8x16bOp(False, 4), Float16), tiled_mma_panel
        )
        thr_copy_panel = tiled_copy_panel.get_slice(lane)
        tCrPanel = tiled_mma_panel.make_fragment_B(
            tiled_mma_panel.get_slice(lane).partition_B(cute.make_identity_tensor((32, 8))).shape
        )
        if cutlass.const_expr(self.compact_panel):
            self._solve_compact(
                tiled_mma_solve,
                tiled_mma_panel,
                tiled_copy_panel,
                thr_copy_panel,
                tCrPanel,
                sPanel,
                tCrA,
                tCrB,
                solved,
                tile_acc,
                tCcC,
                lane,
                target_tiles,
            )
        else:
            live_blocks = (num_u_targets + 7) // 8
            for source_block in cutlass.range_constexpr(live_blocks):
                # RHS and solved-U use identical local C-to-A ownership.
                for index in cutlass.range_constexpr(4):
                    tCrA[index] = Float16(solved[4 * source_block + index])
                    tile_acc[index] = Float32(0.0)
                slab = cute.local_tile(sPanel, (32, 8), (0, source_block))
                cute.copy(
                    tiled_copy_panel,
                    thr_copy_panel.partition_S(slab),
                    thr_copy_panel.retile(tCrPanel),
                )
                for index in cutlass.range_constexpr(2):
                    tCrB[index] = tCrPanel[2 * source_block + index]
                cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
                for index in cutlass.range_constexpr(4):
                    solved[4 * source_block + index] = tile_acc[index]
                    tCrA[index] = Float16(tile_acc[index])
                for target_tile in cutlass.range_constexpr(source_block + 1, 4):
                    # Tile 3 (queries) and the live U tiles after this block.
                    if cutlass.const_expr(target_tile == 3 or target_tile < live_blocks):
                        for index in cutlass.range_constexpr(2):
                            tCrB[index] = tCrPanel[2 * target_tile + index]
                        for index in cutlass.range_constexpr(4):
                            tile_acc[index] = solved[4 * target_tile + index]
                        cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
                        for index in cutlass.range_constexpr(4):
                            solved[4 * target_tile + index] = tile_acc[index]
        # write_diagnostic_fp32_u: the diagnostic FP32 copy of this step's U rows, stored per element from the C
        # fragment (the ring's U rows are written either way).
        if cutlass.const_expr(self.write_diagnostic_fp32_u):
            for index in cutlass.range_constexpr(4 * target_tiles):
                coord = tCcC[index]
                value = (warp_idx % 4) * 16 + coord[0]
                target = coord[1]
                if target < query_row:
                    token, update = target // 3, target % 3
                    if cutlass.const_expr(masked_stores):
                        if token < valid_len:
                            diagnostic_rows[token, update, value] = solved[index]
                    elif all_tokens_live or token < live_limit:
                        diagnostic_rows[token, update, value] = solved[index]
        # Each warp owns 512 B of UW's epilogue scratch (bytes 4096..6143). Successive 16-target slabs reuse it after
        # the warp's previous reads (sync_warp).
        # (gated_norm: after the last slab the norm warps read every warp's slice, behind NBAR_NORM; the next writes
        # follow the item's retire.)
        scratch = cute.make_tensor(
            sEpilogueScratch.iterator + (warp_idx % 4) * 256,
            cute.make_composed_layout(
                cute.make_swizzle(1, 3, 3), 0, cute.make_layout((16, 16), stride=(1, 16))
            ),
        )
        tiled_mma_epilogue = cute.make_tiled_mma(
            warp_ops.MmaF16BF16Op(Float16, Float32, (16, 8, 16)), permutation_mnk=(16, 16, 16)
        )
        tiled_copy_r2s = cute.make_tiled_copy_C(
            cute.make_copy_atom(warp_ops.StMatrix8x8x16bOp(True, 4), Float16), tiled_mma_epilogue
        )
        thr_copy_r2s = tiled_copy_r2s.get_slice(lane)
        tRS_sScratch = thr_copy_r2s.partition_D(scratch)
        tRS_sScratch = cute.make_tensor(assumed16(tRS_sScratch.iterator), tRS_sScratch.layout)
        shape = (
            tiled_mma_epilogue.get_slice(lane)
            .partition_C(cute.make_identity_tensor((16, 16)))
            .shape
        )
        copy128 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=128)
        for slab in cutlass.range_constexpr((self.panel_targets + 15) // 16):
            packed = cute.make_rmem_tensor((4,), Uint32)
            for pair in cutlass.range_constexpr(4):
                tile = 2 * slab + pair // 2
                x0 = solved[8 * slab + 2 * pair]
                x1 = solved[8 * slab + 2 * pair + 1]
                if cutlass.const_expr(8 * tile + 7 < query_row):
                    packed[pair] = U.pack_f16x2(x0, x1)
                elif cutlass.const_expr(8 * tile >= query_row):
                    # Q already carries the scale (q_buf = scale * q_hat), so out = RN_bf16(solved).
                    packed[pair] = pack_bf16x2(x0, x1)
                else:
                    # A tile with U rows and queries (compact panel): FP16 halves for U targets, BF16 for queries.
                    word_f = U.pack_f16x2(x0, x1)
                    word_b = pack_bf16x2(x0, x1)
                    lo = sel(
                        tCcC[8 * slab + 2 * pair][1] < query_row, word_f, word_b, Uint32
                    ) & Uint32(0xFFFF)
                    hi = sel(
                        tCcC[8 * slab + 2 * pair + 1][1] < query_row, word_f, word_b, Uint32
                    ) & Uint32(0xFFFF0000)
                    packed[pair] = lo | hi
            halves = cute.recast_tensor(packed, Float16)
            fragment = cute.make_tensor(halves.iterator, cute.make_layout(shape))
            cute.copy(tiled_copy_r2s, thr_copy_r2s.retile(fragment), tRS_sScratch)
            cute.arch.sync_warp()
            target = 16 * slab + lane // 2
            segment = lane % 2
            token = sel(target < query_row, target // 3, target - query_row, Int32)
            words = cute.make_rmem_tensor((4,), Uint32)
            source = cute.local_tile(scratch[None, lane // 2], (8,), (segment,))
            source = cute.make_tensor(assumed16(source.iterator), source.layout)
            cute.copy(copy128, cute.recast_tensor(source, Uint32), words)
            if cutlass.const_expr(norm is not None and slab == (self.panel_targets + 15) // 16 - 1):
                # Gated RMSNorm (gated_norm.py): this slab holds every query target. Its U rows are stored here; the
                # query rows by the norm warps after every math warp's scratch is complete.
                if target < query_row:
                    if cutlass.const_expr(masked_stores):
                        u_live = token < valid_len
                    else:
                        u_live = all_tokens_live or token < live_limit
                    if u_live:
                        output = cute.make_tensor(
                            assumed16(
                                ring_rows.iterator
                                + sOutRowOffset[target]
                                + (2 * (warp_idx % 4) + segment) * 8
                            ),
                            cute.make_layout(8),
                        )
                        cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                if cutlass.const_expr(self.gated_norm_impl == "epilogue_lanes"):
                    self._norm_query_rows(
                        norm,
                        sEpilogueScratch,
                        sOutRowOffset,
                        output_rows,
                        valid_len if masked_stores else live_limit,
                        warp_idx,
                        lane,
                        copy128,
                    )
                if cutlass.const_expr(self.gated_norm_impl == "epilogue_smem_rows"):
                    # epilogue_smem_rows: the query words into SC's BF16 [T, 64] rows (normalized after the solve,
                    # gated_norm.norm_smem_rows).
                    if target >= query_row and token < self.tokens:
                        sstore(
                            norm[1] + token * 128 + (2 * (warp_idx % 4) + segment) * 16,
                            [words[w] for w in range(4)],
                        )
            else:
                if cutlass.const_expr(masked_stores):
                    # masked_stores: the solve ran unmasked; U rows of tokens >= valid_len are not stored, query rows of
                    # such tokens get +0 (zero_inactive_out) or nothing; query targets of tokens >= T have no row.
                    store_live = token < valid_len
                    row_offset = sOutRowOffset[target] + (2 * (warp_idx % 4) + segment) * 8
                    if target < query_row:
                        if store_live:
                            output = cute.make_tensor(
                                assumed16(ring_rows.iterator + row_offset), cute.make_layout(8)
                            )
                            cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                    else:
                        if cutlass.const_expr(self.zero_inactive_out):
                            for w in cutlass.range_constexpr(4):
                                words[w] = sel(store_live, words[w], Uint32(0), Uint32)
                            if cutlass.const_expr(self.panel_targets <= 4 * self.tokens):
                                output = cute.make_tensor(
                                    assumed16(output_rows.iterator + row_offset),
                                    cute.make_layout(8),
                                )
                                cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                            else:
                                if token < self.tokens:
                                    output = cute.make_tensor(
                                        assumed16(output_rows.iterator + row_offset),
                                        cute.make_layout(8),
                                    )
                                    cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                        else:
                            if store_live:
                                output = cute.make_tensor(
                                    assumed16(output_rows.iterator + row_offset),
                                    cute.make_layout(8),
                                )
                                cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                elif all_tokens_live or token < live_limit:
                    # Destination row offset from the per-target table sOutRowOffset (_gate_tables; same row, same
                    # 16-B segment).
                    row_offset = sOutRowOffset[target] + (2 * (warp_idx % 4) + segment) * 8
                    if target < query_row:
                        output = cute.make_tensor(
                            assumed16((ring_rows.iterator + row_offset)), cute.make_layout(8)
                        )
                        cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                    else:
                        output = cute.make_tensor(
                            assumed16((output_rows.iterator + row_offset)), cute.make_layout(8)
                        )
                        cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                else:
                    if cutlass.const_expr(self.zero_inactive_out):
                        # The output row of a token in [valid_len, T) is +0, so callers need no zero fill. When the
                        # panel has more query targets than T (wide panel at T < 8, compact panel at T3), targets of
                        # tokens >= T have no row.
                        if cutlass.const_expr(self.panel_targets <= 4 * self.tokens):
                            if target >= query_row:
                                words.fill(0)
                                output = cute.make_tensor(
                                    assumed16(
                                        (
                                            output_rows.iterator
                                            + sOutRowOffset[target]
                                            + (2 * (warp_idx % 4) + segment) * 8
                                        )
                                    ),
                                    cute.make_layout(8),
                                )
                                cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                        else:
                            if target >= query_row and token < self.tokens:
                                words.fill(0)
                                output = cute.make_tensor(
                                    assumed16(
                                        (
                                            output_rows.iterator
                                            + sOutRowOffset[target]
                                            + (2 * (warp_idx % 4) + segment) * 8
                                        )
                                    ),
                                    cute.make_layout(8),
                                )
                                cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
            cute.arch.sync_warp()

    @cute.jit
    def _norm_query_rows(
        self,
        norm,
        sEpilogueScratch,
        sOutRowOffset,
        output_rows,
        live_limit,
        warp_idx,
        lane,
        copy128,
    ):
        """The gated RMSNorm's part of the last epilogue slab (gated_norm.py): after named barrier NBAR_NORM (all 128
        math threads; every math warp's scratch holds its 16 values of the slab's targets), math warp m = warp % 4 <
        ceil(T / 4) normalizes tokens 4 m .. 4 m + 3 (lane: token 4 m + lane // 8, values 8 j .. 8 j + 7, j = lane % 8,
        from warp j // 2's scratch, segment j % 2) and stores them to out; tokens in [live_limit, T) get +0
        (zero_inactive_out) or nothing. The scratch is next written after the item's retire barrier."""
        named_barrier_sync(gated_norm.NBAR_NORM, 128)
        first_target = 16 * ((self.panel_targets + 15) // 16 - 1)
        if (warp_idx % 4) * 4 < self.tokens:
            token = (warp_idx % 4) * 4 + lane // 8
            j = lane % 8
            target = self.query_row + sel(token < self.tokens, token, self.tokens - 1, Int32)
            scratch = cute.make_tensor(
                sEpilogueScratch.iterator + (j // 2) * 256,
                cute.make_composed_layout(
                    cute.make_swizzle(1, 3, 3), 0, cute.make_layout((16, 16), stride=(1, 16))
                ),
            )
            source = cute.local_tile(scratch[None, target - first_target], (8,), (j % 2,))
            source = cute.make_tensor(assumed16(source.iterator), source.layout)
            words = cute.make_rmem_tensor((4,), Uint32)
            cute.copy(copy128, cute.recast_tensor(source, Uint32), words)
            normed = gated_norm.normalize(words, gated_norm.gate(norm), self.gated_norm_eps)
            if token < self.tokens:
                output = cute.make_tensor(
                    assumed16(output_rows.iterator + sOutRowOffset[target] + j * 8),
                    cute.make_layout(8),
                )
                if token < live_limit:
                    cute.copy(copy128, normed, cute.recast_tensor(output, Uint32))
                else:
                    if cutlass.const_expr(self.zero_inactive_out):
                        normed.fill(0)
                        cute.copy(copy128, normed, cute.recast_tensor(output, Uint32))

    @cute.jit
    def _solve_compact(
        self,
        tiled_mma_solve,
        tiled_mma_panel,
        tiled_copy_panel,
        thr_copy_panel,
        tCrPanel,
        sPanel,
        tCrA,
        tCrB,
        solved,
        tile_acc,
        tCcC,
        lane,
        target_tiles: cutlass.Constexpr,
    ):
        """The compact panel's solve (3T <= 15: two k8 source blocks). U0 = RHS0 x I0 on tile 0; tiles >= 1 += U0 x
        P(block 0) (U rows -coef, queries +coef); U1 = RHS1' x I1 on tile 1's U columns; the queries of tiles >= 1 +=
        U1 x coef(block 1), with the A operand's query / dead source columns zeroed (their panel entries are exact
        zeros, but RHS1' there is not U)."""
        query_row = self.query_row
        # T1 / T2 (query_row 8): source block 1 holds no U row (queries and padding only), so the queries take no U1
        # term and block 1 of the panel is not loaded.
        has_block1 = query_row > 8
        tCrPanel1 = tiled_mma_panel.make_fragment_B(
            tiled_mma_panel.get_slice(lane).partition_B(cute.make_identity_tensor((32, 8))).shape
        )
        cute.copy(
            tiled_copy_panel,
            thr_copy_panel.partition_S(cute.local_tile(sPanel, (32, 8), (0, 0))),
            thr_copy_panel.retile(tCrPanel),
        )
        if cutlass.const_expr(has_block1):
            cute.copy(
                tiled_copy_panel,
                thr_copy_panel.partition_S(cute.local_tile(sPanel, (32, 8), (0, 1))),
                thr_copy_panel.retile(tCrPanel1),
            )
        for index in cutlass.range_constexpr(4):
            tCrA[index] = Float16(solved[index])
            tile_acc[index] = Float32(0.0)
        for index in cutlass.range_constexpr(2):
            tCrB[index] = tCrPanel[index]
        cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
        for index in cutlass.range_constexpr(4):
            solved[index] = tile_acc[index]
            tCrA[index] = Float16(tile_acc[index])
        for tile in cutlass.range_constexpr(1, target_tiles):
            for index in cutlass.range_constexpr(2):
                tCrB[index] = tCrPanel[2 * tile + index]
            for index in cutlass.range_constexpr(4):
                tile_acc[index] = solved[4 * tile + index]
            cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
            for index in cutlass.range_constexpr(4):
                solved[4 * tile + index] = tile_acc[index]
        if cutlass.const_expr(has_block1):
            for index in cutlass.range_constexpr(4):
                tCrA[index] = Float16(solved[4 + index])
                tile_acc[index] = Float32(0.0)
            for index in cutlass.range_constexpr(2):
                tCrB[index] = tCrPanel1[2 + index]
            cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
            u1 = cute.make_rmem_tensor((4,), Float32)
            for index in cutlass.range_constexpr(4):
                u1[index] = tile_acc[index]
                tCrA[index] = Float16(
                    sel(tCcC[4 + index][1] < query_row, tile_acc[index], Float32(0.0), Float32)
                )
            for tile in cutlass.range_constexpr(1, target_tiles):
                for index in cutlass.range_constexpr(2):
                    tCrB[index] = tCrPanel1[2 * tile + index]
                for index in cutlass.range_constexpr(4):
                    tile_acc[index] = solved[4 * tile + index]
                cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
                for index in cutlass.range_constexpr(4):
                    if cutlass.const_expr(tile == 1):
                        solved[4 + index] = sel(
                            tCcC[4 + index][1] < query_row, u1[index], tile_acc[index], Float32
                        )
                    else:
                        solved[4 * tile + index] = tile_acc[index]

    @cute.jit
    def _item_header(self, sMailbox, cursor, num_heads: cutlass.Constexpr):
        """Per-item metadata from the shared mailbox (written one item ahead by warp 0).

        Anti-hoisting: the thread index is re-read inside the loop through a side-effecting %tid.x asm, and the
        returned opaque zero (mailbox word 4, always 0) makes the issuer's SMEM descriptor bases loop-variant, so
        ptxas keeps them out of uniform registers that would spill.
        """
        mailbox_buf = (cursor >> 2) & 1
        # Masks restore the non-negativity LLVM cannot infer, so divisions and remainders by the head count and other
        # constants stay unsigned shift / mul-hi forms.
        item = (cursor >> 3) & Int32(0x0FFFFFFF)
        slot = sMailbox[MB_SLOT, mailbox_buf]
        hist_len = sMailbox[MB_HIST_LEN, mailbox_buf]
        base = sMailbox[MB_BASE, mailbox_buf]
        valid_len = sMailbox[MB_VALID_LEN, mailbox_buf]
        opaque_zero = sMailbox[MB_OPAQUE_ZERO, mailbox_buf]
        # opaque, so LLVM does not hoist %tid.x out of the item loop
        tid = tid_x_opaque() & Int32(255)
        extra = [sMailbox[MB_EXTRA + i, mailbox_buf] for i in range(self.mailbox_words)]
        return (
            mailbox_buf,
            item,
            item % num_heads,
            item // num_heads,
            slot,
            hist_len,
            base,
            valid_len,
            tid,
            opaque_zero,
            *extra,
        )

    @cute.jit
    def _gram_c_free_phase(self, cursor):
        """Parity of gram_c_free's completions before this item: it completes once per item (cursor bit 0)."""
        return cursor & 1

    @cute.jit
    def _claim_next_item(self, ctx, clc_phase, lane, mailbox_buf):
        """CLC: the next item of this CTA from the try_cancel response (issued at the top of this item; clc_phase =
        W0's clc_mbar parity), published in mailbox word 5 of the other buffer, plus its four metadata words (W0 writes
        them to the mailbox at the end of the item); with mailbox_words, also its conv-state line and conv position
        ring_start + P (words 6, 7, written here). ITEM_END is the exit sentinel."""
        num_heads = ctx["num_heads"]
        # A local alias: a subscript store through the ctx dict inside a dynamic `if` would make
        # the DSL yield (and rebind) every ctx entry out of that region.
        sMailbox = ctx["sMailbox"]
        # Every W0 lane waits for the response of the try_cancel that lane 0 issued at the top of this item and reads
        # it: a cancelled CTA's blockIdx.x is this CTA's next item; a failed cancel (nothing pending) gives the exit
        # sentinel.
        cute.arch.mbarrier_wait(ctx["clc_mbar"], clc_phase)
        claimed_item, _, _, is_claimed = cute.arch.clc_response(ctx["clc_resp"])
        next_item = sel(is_claimed != 0, claimed_item, ITEM_END, Int32)
        if lane == 0:
            sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] = next_item
        next_slot = Int32(-1)
        next_hist_len = Int32(0)
        next_base = Int32(0)
        next_valid_len = Int32(0)
        if cutlass.const_expr(self.mailbox_words):
            next_conv_line = Int32(0)
            next_replay_pos = Int32(0)
        if next_item < ITEM_END:
            # next_item >= 0 here; the mask (as in _item_header) lets LLVM divide unsigned (no sign fix-ups).
            next_batch = (next_item & Int32(0x0FFFFFFF)) // num_heads
            next_slot = Int32(ctx["state_indices"][next_batch])
            next_hist_len = Int32(ctx["hist_len"][next_batch])
            next_base = Int32(ctx["ring_start"][next_batch])
            next_valid_len = Int32(ctx["valid_len"][next_batch])
            if cutlass.const_expr(self.mailbox_words):
                next_conv_line = Int32(ctx["conv_state_indices"][next_batch])
                next_replay_pos = next_base + next_hist_len
                self._prefetch_next_conv_prefix(
                    ctx, next_item, next_slot, next_conv_line, next_replay_pos, lane
                )
            next_base = self._ring_cursor(next_base)
            if cutlass.const_expr(self.banked):
                # banked: the mailbox's base word is the history origin S * ring_bank. The replay GDP receives the
                # bank word in its `ring_start` argument, the fused kernel in its `bank_words` context slot.
                bank_word = ctx["bank_words" if self.mailbox_words else "ring_start"][next_batch]
                next_base = self._ring_origin(Int32(bank_word))
        if cutlass.const_expr(self.mailbox_words):
            # Mailbox words 6, 7: the next item's conv-state line and conv position. racecheck flags read-after-write /
            # write-after-read on these stores against the other roles' header reads, ordered by the per-item retire;
            # false positive, see RACECHECK NOTE.
            if lane == 0:
                sMailbox[MB_CONV_LINE, 1 - mailbox_buf] = next_conv_line
                sMailbox[MB_REPLAY_POS, 1 - mailbox_buf] = next_replay_pos
        return next_slot, next_hist_len, next_base, next_valid_len

    def _prefetch_next_conv_prefix(self, ctx, next_item, next_slot, conv_line, replay_pos, lane):
        """_claim_next_item hook (mailbox_words): the fused kernel's next-item conv-prefix L2 hint; nothing here."""
        return

    @cute.jit
    def _claim_issue(self, ctx, clc_phase, lane, mailbox_buf):
        """claim_split, first half of _claim_next_item: wait for the response, publish mailbox word 5 and issue the
        next item's metadata loads (no item: batch 0's, discarded later). Fused only (claim_split implies the fused
        kernel's two extra mailbox words)."""
        num_heads = ctx["num_heads"]
        sMailbox = ctx["sMailbox"]
        cute.arch.mbarrier_wait(ctx["clc_mbar"], clc_phase)
        claimed_item, _, _, is_claimed = cute.arch.clc_response(ctx["clc_resp"])
        next_item = sel(is_claimed != 0, claimed_item, ITEM_END, Int32)
        if lane == 0:
            sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] = next_item
        # The item index is >= 0; masked as in _item_header so the divide is unsigned. No item (ITEM_END): batch 0, a
        # valid row whatever B (B is a run-time value; measured as fast as the last batch at T3).
        next_batch = (
            sel(next_item < ITEM_END, next_item, 0, Int32) & Int32(0x0FFFFFFF)
        ) // num_heads
        raw_slot = Int32(ctx["state_indices"][next_batch])
        raw_hist_len = Int32(ctx["hist_len"][next_batch])
        raw_base = Int32(ctx["ring_start"][next_batch])
        raw_valid_len = Int32(ctx["valid_len"][next_batch])
        raw_line = Int32(ctx["conv_state_indices"][next_batch])
        raw_pos = Int32(ctx["bank_words"][next_batch])
        return (
            next_item,
            next_batch,
            raw_slot,
            raw_hist_len,
            raw_base,
            raw_valid_len,
            raw_line,
            raw_pos,
        )

    @cute.jit
    def _claim_finish(self, ctx, pending, lane, mailbox_buf):
        """claim_split, second half: _claim_next_item's results from _claim_issue's loads (same values)."""
        (
            next_item,
            next_batch,
            raw_slot,
            raw_hist_len,
            raw_base,
            raw_valid_len,
            raw_line,
            raw_pos,
        ) = pending
        sMailbox = ctx["sMailbox"]
        live = next_item < ITEM_END
        next_slot = sel(live, raw_slot, Int32(-1), Int32)
        next_hist_len = sel(live, raw_hist_len, Int32(0), Int32)
        next_valid_len = sel(live, raw_valid_len, Int32(0), Int32)
        next_base = Int32(0)
        next_conv_line = Int32(0)
        next_replay_pos = Int32(0)
        if live:
            next_conv_line = raw_line
            next_replay_pos = raw_base + raw_hist_len
            self._prefetch_next_conv_prefix(
                ctx, next_item, next_slot, next_conv_line, next_replay_pos, lane
            )
            next_base = self._ring_cursor(raw_base)
            if cutlass.const_expr(self.banked):
                # banked: raw_pos is the bank word, as in _claim_next_item.
                next_base = self._ring_origin(raw_pos)
        if lane == 0:
            sMailbox[MB_CONV_LINE, 1 - mailbox_buf] = next_conv_line
            sMailbox[MB_REPLAY_POS, 1 - mailbox_buf] = next_replay_pos
        return next_slot, next_hist_len, next_base, next_valid_len

    @cute.jit
    def _zero_out_rows(self, out, batch_idx, head_idx, tid):
        """A padding item (state_indices <= null_block_id) computes nothing; its T output rows are stored as +0
        (BF16), so the caller needs no zero fill of out. Math thread tid < 8 T stores 16 B: row tid // 8, segment
        tid % 8."""
        rows = out[self._row("out", out, batch_idx), None, head_idx, None]
        if tid < cute.size(rows, mode=[0]) * 8:
            segment = cute.local_tile(rows[tid // 8, None], (8,), (tid % 8,))
            zeros = cute.make_rmem_tensor((4,), Uint32)
            zeros.fill(0)
            cute.copy(
                cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=128),
                zeros,
                cute.recast_tensor(
                    cute.make_tensor(assumed16(segment.iterator), segment.layout), Uint32
                ),
            )

    @cute.jit
    def _maybe_launch_dependents(self, item, num_items):
        """W0 at an item's start: griddepcontrol.launch_dependents when launch_dependents and the item is in the last
        wave (every CTA's trigger, or exit, releases the dependents; repeats are harmless)."""
        if cutlass.const_expr(self.launch_dependents):
            if item + self.resident_slots >= num_items:
                cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _retire_item(self, item_retire, phase, proxy_fence: cutlass.Constexpr = True):
        # Every role has passed all of this item's waits and observed all of its async completions (MMA commits, TMA
        # loads, bulk store, cp.async groups, W0's Gram-C tcgen05.ld) before arriving here; the CTA barrier retires
        # every SMEM / TMEM buffer and keeps all mbarriers within one phase of every waiter.
        U.fence_before_sync()
        # proxy_fence: W0's generic reads of clc_resp (_claim_next_item) before the next item's CLC query (async
        # write). W1 and the math warps pass False: each of their generic accesses that
        # an async-proxy op of the next item could touch is fenced at its own site (SX: _zero_short_x, the fused conv's
        # publish; SS: the fold drain / operand copy; SC: d_ready, and with epilogue_smem_rows the norm's own fence
        # after its SC reads (gated_norm.norm_smem_rows); sRawV: W1's old_k_ready fence); every other
        # buffer they touch is generic-only.
        if cutlass.const_expr(proxy_fence):
            cute.arch.fence_view_async_shared()
        # All 192 threads arrive once, including padding items. Cursor bit 2 toggles on every iteration, independently
        # of the flush / activity phases.
        if cutlass.const_expr(self.small_batch):
            cute.arch.mbarrier_arrive(item_retire)
            cute.arch.mbarrier_wait(item_retire, phase)
        else:
            # Per-item retire: named barrier 2, one barrier.cta.sync generation per loop pass (every thread passes it
            # once per pass; the blocked warps issue nothing). On multi-item CTAs racecheck flags write-after-read /
            # read-after-write between one item's per-item SMEM accesses and the next item's writes to the same words,
            # all ordered by this full-CTA sync:
            #   - the mailbox: the header and loop-tail reads -> W0's mailbox stores; W0's words 5..7 stored in
            #     _claim_next_item or _claim_finish -> the math _item_header after this sync. _claim_finish runs after
            #     inverse_ready, so only this sync orders its stores.
            #   - the epilogue scratch, which shares the flush-only old-U rows 32..47 -> W1's _stage_old_u.
            #   - fused kernel: math warp 5's sOutRowOffset reads in _solve_output -> W0's next-item sOutRowOffset
            #     stores in _gate_tables. The read falls through to this sync, and W0's store follows its own retire.
            # False positive: see RACECHECK NOTE above NBAR_RETIRE.
            named_barrier_sync(NBAR_RETIRE, 192)
        U.fence_after_sync()

    @cute.jit
    def _coefficient_panel_row(
        self,
        tiled_mma,
        tmem_base,
        lane,
        sPanel,
        sDecay,
        gram_c_free,
        gate_tables_ready,
        gram_done,
        phase,
    ):
        """W0 (TMEM lanes 0..31 = Gram rows 0..31) drains Gram C, releases TMEM cols 64..95 (gram_c_free), scales its
        lane's Gram column by the decay table sDecay (-coef on U rows, causally masked +coef on query rows), packs the
        row to FP16 (cvt.rn, the solve's narrowing) into sPanel[row, 0:24], and returns the FP32 values for the
        inverse. Without column_inverse the caller has waited gram_done. With it, this lane's sDecay column and
        gate_tables_ready are acquired first and gram_done is waited here, so their latency overlaps the wait."""
        # Sources that exist: rows < 3T on the compact panel, the new Gram's N otherwise.
        source_rows = 3 * self.tokens if self.compact_panel else self.gram_sources
        num_cols = 32 if self.gram_sources == 24 else 16
        tCtAcc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, num_cols)))
        tCtAcc = cute.make_tensor(
            cute.make_ptr(Float32, tmem_base + 64, cute.AddressSpace.tmem, assumed_align=16),
            tCtAcc_fake.layout,
        )
        tCtAcc_epi = cute.zipped_divide(tCtAcc, ((128, num_cols),))
        t2r_atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(
                tcgen05.Repetition.x32 if num_cols == 32 else tcgen05.Repetition.x16
            ),
            Float32,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(t2r_atom, tCtAcc_epi[None, 0])
        thr_copy_t2r = tiled_copy_t2r.get_slice(lane)
        tTR_tAcc = thr_copy_t2r.partition_S(tCtAcc_epi)[None, None, 0]
        tCcAcc = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, num_cols)))
        tCcAcc_epi = cute.zipped_divide(tCcAcc, ((128, num_cols),))
        tTR_cAcc = thr_copy_t2r.partition_D(tCcAcc_epi)[None, None, 0]
        tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        if cutlass.const_expr(not self.column_inverse):
            cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            self._gram_c_retired(gram_c_free)
        row = tTR_cAcc[0][0]
        # This lane holds Gram column row (G[0..23, row] = k_s . x_row on the FP16 operands). coef = RN(sDecay[s_tok,
        # (t_tok, query)] * G); the operands are already normalized (Q also scaled), so no norm factor is applied.
        if cutlass.const_expr(not self.column_inverse):
            values = cute.make_rmem_tensor((24,), Float32)
        if cutlass.const_expr(self.query_row < 24):
            # Compact panel: U rows 0..3T-1, query rows 3T..4T-1 (dead rows >= 4T clamp to token 7: zero Gram rows).
            target = sel(
                row < self.query_row,
                row // 3,
                sel(row - self.query_row < 8, row - self.query_row, 7, Int32),
                Int32,
            )
        else:
            target = sel(row < 24, row // 3, row - 24, Int32)
        # This lane's table column: U rows read sDecay[:, (tok, 0)] (-gamma), query rows sDecay[:, (tok, 1)] (+gamma).
        query = sel(row < self.query_row, 0, 1, Int32)
        # gate_tables_ready publishes warp 2's sDecay table (written before its arrive). With w0_tables W0 wrote the
        # table itself (_w0_tables, then sync_warp) and waits nothing here.
        if cutlass.const_expr(
            ((not self._use_named_barriers()) and not self.smem_conv)
            or (self.smem_conv and not self.w0_tables)
        ):
            cute.arch.mbarrier_wait(gate_tables_ready, phase)
        elif cutlass.const_expr(not self.smem_conv):
            # gate_tables_ready toward W0: named barrier 11 (math arrives, W0 syncs; 160 threads). racecheck reports
            # read-after-write here on multi-item launches (math warp 2's sDecay / sCumLogGate / sLastHistGate stores ->
            # W0's reads after the sync in _coefficient_panel_row and the g-ring append); false positive, see RACECHECK
            # NOTE.
            named_barrier_sync(NBAR_TABLES_TO_W0, 160)
        if cutlass.const_expr(self.column_inverse):
            gd_column = cute.make_rmem_tensor(((source_rows + 2) // 3,), Float32)
            for token in cutlass.range_constexpr((source_rows + 2) // 3):
                gd_column[token] = sDecay[token, (target, query)]
            cute.arch.mbarrier_wait(gram_done, phase)
            U.fence_after_sync()
            cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            self._gram_c_retired(gram_c_free)
            values = cute.make_rmem_tensor((24,), Float32)
            for group in cutlass.range_constexpr(6):
                for half in cutlass.range_constexpr(2):
                    i0 = 4 * group + 2 * half
                    i1 = i0 + 1
                    if cutlass.const_expr(i1 < source_rows):
                        prod0, prod1 = cute.arch.mul_packed_f32x2(
                            (gd_column[i0 // 3], gd_column[i1 // 3]), (tTR_rAcc[i0], tTR_rAcc[i1])
                        )
                        values[i0] = prod0
                        values[i1] = prod1
                    elif cutlass.const_expr(i0 < source_rows):
                        # Source i1 = 3T is not a source (the compact panel's first query row or, at T1, a padding
                        # row).
                        values[i0] = gd_column[i0 // 3] * tTR_rAcc[i0]
                        values[i1] = Float32(0.0)
                    else:
                        # Sources past the last K row are exact +0.
                        values[i0] = Float32(0.0)
                        values[i1] = Float32(0.0)
        else:
            for group in cutlass.range_constexpr(6):
                for half in cutlass.range_constexpr(2):
                    i0 = 4 * group + 2 * half
                    i1 = i0 + 1
                    if cutlass.const_expr(i1 < source_rows):
                        prod0, prod1 = cute.arch.mul_packed_f32x2(
                            (sDecay[i0 // 3, (target, query)], sDecay[i1 // 3, (target, query)]),
                            (tTR_rAcc[i0], tTR_rAcc[i1]),
                        )
                        values[i0] = prod0
                        values[i1] = prod1
                    elif cutlass.const_expr(i0 < source_rows):
                        values[i0] = sDecay[i0 // 3, (target, query)] * tTR_rAcc[i0]
                        values[i1] = Float32(0.0)
                    else:
                        values[i0] = Float32(0.0)
                        values[i1] = Float32(0.0)
        # 12 cvt.rn.f16x2.f32 (element 2j in the low half) and 3 128-bit shared stores into sPanel[row, 0:24].
        packed = cute.make_rmem_tensor((12,), Uint32)
        for pair in cutlass.range_constexpr(12):
            packed[pair] = U.pack_f16x2(values[2 * pair], values[2 * pair + 1])
        wide = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=128)
        for block in cutlass.range_constexpr(3):
            chunk = cute.local_tile(sPanel[row, None], (8,), (block,))
            chunk = cute.make_tensor(assumed16(chunk.iterator), chunk.layout)
            cute.copy(
                wide, cute.local_tile(packed, (4,), (block,)), cute.recast_tensor(chunk, Uint32)
            )
        return values

    @cute.jit
    def _gram_c_retired(self, gram_c_free):
        """Gram C (TMEM cols 64..95) is drained by this warp: order the loads before the arrive that lets the issuer
        overwrite cols 64..127 with H / F0."""
        U.fence_before_sync()
        if cutlass.const_expr(not self._use_named_barriers()):
            cute.arch.mbarrier_arrive(gram_c_free)
        else:
            # gram_c_free: named barrier 12 (W0 arrives, W1 syncs; 64 threads).
            named_barrier_arrive(NBAR_GRAM_C_FREE, 64)

    @cute.jit
    def _inverse_regs(self, inputs, sPanel, beta_lane, lane):
        # Three independent unit-lower 8x8 diagonal-block inverses, one per 8-lane group. inputs holds this lane's 8
        # diagonal-block coefficients (coef[8 (lane // 8) + i, lane], zero for lane >= 24) from W0's own Gram-C drain.
        local_row = lane % 8
        group_base = (lane // 8) * 8
        row = cute.make_rmem_tensor((8,), Float32)
        # inputs are the panel's signed entries (-coef on U lanes): (-beta) * (-coef) == beta * coef exactly (RN and FTZ
        # are sign-symmetric), and the negation folds into the multiply.
        negative_beta = -beta_lane
        for source in cutlass.range_constexpr(8):
            value = sel(local_row > source, negative_beta * inputs[source], Float32(0.0), Float32)
            row[source] = sel(local_row == source, Float32(1.0), value, Float32)
        for pivot in cutlass.range_constexpr(7):
            factor = Float32(0.0) - row[pivot]
            for source in cutlass.range_constexpr(pivot):
                value = cute.arch.shuffle_sync(row[source], group_base + pivot)
                row[source] = sel(
                    local_row > pivot, row[source] + factor * value, row[source], Float32
                )
            row[pivot] = sel(local_row > pivot, factor, row[pivot], Float32)
        words = cute.make_rmem_tensor((8,), Float16)
        for source in cutlass.range_constexpr(8):
            beta_source = cute.arch.shuffle_sync(beta_lane, group_base + source)
            words[source] = Float16(row[source] * beta_source)
        cute.arch.sync_warp()
        store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float16, num_bits_per_copy=128)
        if lane < self.query_row:
            # The beta-scaled inverse row lands in the panel's diagonal block sPanel[lane, 8 (lane // 8) ...] (one
            # 128-bit shared store), after this lane's own three panel shared stores in _coefficient_panel_row
            # (program order).
            diagonal = cute.local_tile(sPanel[lane, None], (8,), (lane // 8,))
            cute.copy(store, words, cute.make_tensor(assumed16(diagonal.iterator), diagonal.layout))

    @cute.jit
    def _inverse_cols(self, inputs, sPanel, beta_lane, lane):
        """The three unit-lower 8x8 diagonal-block inverses X = M^-1 (M[r][p] = beta_r coef[p -> r], p < r) by
        columns: lane 8g + s owns column s of block g, X[s][s] = 1, and for p ascending X[r][s] = fma(-M[r][p],
        X[p][s], X[r][s]) for every r > p. That is the FMA sequence `_inverse_regs` applies to element (r, s), so the
        values are the same up to the sign of exact zeros; the 28 entries -M[r][p] are broadcast by independent segment
        shuffles and the FMA chain is 7 deep instead of 7 serial shuffle -> FMA -> select steps. Each lane scales its
        column by its own beta and stores its 8 FP16 words (16-bit shared stores) into the panel's diagonal block."""
        local = lane % 8
        # -M[r][p] of this lane's row r = local: beta_r * (panel entry -coef), the negation of _inverse_regs' product.
        negm = cute.make_rmem_tensor((7,), Float32)
        if cutlass.const_expr(self.inverse_packed_f32x2):
            for pair in cutlass.range_constexpr(3):
                negm[2 * pair], negm[2 * pair + 1] = cute.arch.mul_packed_f32x2(
                    (beta_lane, beta_lane), (inputs[2 * pair], inputs[2 * pair + 1])
                )
            negm[6] = beta_lane * inputs[6]
        else:
            for pivot in cutlass.range_constexpr(7):
                negm[pivot] = beta_lane * inputs[pivot]
        column = cute.make_rmem_tensor((8,), Float32)
        for row in cutlass.range_constexpr(8):
            column[row] = sel(local == row, Float32(1.0), Float32(0.0), Float32)
        for pivot in cutlass.range_constexpr(7):
            if cutlass.const_expr(self.inverse_packed_f32x2):
                # Rows pivot + 1 .. 7: an unpaired odd row first, then the fixed pairs (2j, 2j + 1); each row keeps its
                # ascending-pivot FMA sequence.
                if cutlass.const_expr(pivot % 2 == 0):
                    value = cute.arch.shuffle_sync(negm[pivot], pivot + 1, mask_and_clamp=0x181F)
                    column[pivot + 1] = column[pivot + 1] + value * column[pivot]
                for pair in cutlass.range_constexpr((pivot + 2) // 2, 4):
                    value0 = cute.arch.shuffle_sync(negm[pivot], 2 * pair, mask_and_clamp=0x181F)
                    value1 = cute.arch.shuffle_sync(
                        negm[pivot], 2 * pair + 1, mask_and_clamp=0x181F
                    )
                    column[2 * pair], column[2 * pair + 1] = cute.arch.fma_packed_f32x2(
                        (value0, value1),
                        (column[pivot], column[pivot]),
                        (column[2 * pair], column[2 * pair + 1]),
                    )
            else:
                for row in cutlass.range_constexpr(pivot + 1, 8):
                    # segment form of shfl.sync.idx (c = 0x181f): source lane (lane & 0x18) | r, i.e. row r of this
                    # block.
                    value = cute.arch.shuffle_sync(negm[pivot], row, mask_and_clamp=0x181F)
                    column[row] = column[row] + value * column[pivot]
        words = cute.make_rmem_tensor((8,), Float16)
        if cutlass.const_expr(self.inverse_packed_f32x2):
            for pair in cutlass.range_constexpr(4):
                product0, product1 = cute.arch.mul_packed_f32x2(
                    (column[2 * pair], column[2 * pair + 1]), (beta_lane, beta_lane)
                )
                words[2 * pair] = Float16(product0)
                words[2 * pair + 1] = Float16(product1)
        else:
            for row in cutlass.range_constexpr(8):
                words[row] = Float16(column[row] * beta_lane)
        # The panel rows' own diagonal-block 128-bit shared stores (_coefficient_panel_row, other lanes) precede
        # these overwrites.
        cute.arch.sync_warp()
        if lane < 24:
            for row in cutlass.range_constexpr(8):
                if cutlass.const_expr(self.query_row < 24):
                    # Compact panel: only the U rows (< 3T) of the diagonal blocks take inverse entries; the query
                    # rows keep their coefficients.
                    if 8 * (lane // 8) + row < self.query_row:
                        sPanel[8 * (lane // 8) + row, lane] = words[row]
                else:
                    sPanel[8 * (lane // 8) + row, lane] = words[row]

    @cute.jit
    def _zero_dead_x_rows(self, sX_rows, sX_rows_layout, math_tidx):
        """T < 8, once per CTA (math threads): zero the SX rows that neither the replay GDP's X copy nor the fused
        kernel's conv writes (wide panel: K rows 3T..23 and Q rows 24+T..31; compact panel: rows 4T..31 at T3 / T4,
        K rows 3T..7 and Q rows 8+T..31 at T1 / T2; both key halves). The Grams and R read the whole 32-row panel,
        and zero rows give exact-zero coefficients and projections. The X TMA boxes and the conv cover only the rows
        of tokens < T, so nothing rewrites these rows. One fence.proxy.async before the prologue barrier publishes the
        stores to the async-proxy S2T / UMMA readers. Disjoint from item 0's early X TMA."""
        if cutlass.const_expr(self.compact_panel):
            num_dead_k_rows = self.query_row - 3 * self.tokens
            num_dead_words = (num_dead_k_rows + 32 - self.query_row - self.tokens) * 16
        else:
            num_dead_k_rows = 24 - 3 * self.tokens
            num_dead_words = (num_dead_k_rows + 8 - self.tokens) * 16
        zero_words = cute.make_rmem_tensor((4,), Uint32)
        zero_words.fill(0)
        wide_zero = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=128)
        sx_bytes = sX_rows.iterator.toint()
        for chunk in cutlass.range_constexpr((num_dead_words + 127) // 128):
            index = math_tidx + 128 * chunk
            if index < num_dead_words:
                dead = index // 16
                segment = index % 16
                if cutlass.const_expr(self.compact_panel and num_dead_k_rows == 0):
                    dead_row = 4 * self.tokens + dead
                elif cutlass.const_expr(self.compact_panel):
                    dead_row = sel(
                        dead < num_dead_k_rows,
                        3 * self.tokens + dead,
                        self.query_row + self.tokens + dead - num_dead_k_rows,
                        Int32,
                    )
                else:
                    dead_row = sel(
                        dead < num_dead_k_rows,
                        3 * self.tokens + dead,
                        24 + self.tokens + dead - num_dead_k_rows,
                        Int32,
                    )
                zero_dst = cute.make_tensor(
                    cute.make_ptr(
                        Uint32,
                        sx_bytes + Int32(sX_rows_layout((dead_row, segment * 8)) * 2),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    cute.make_layout(4),
                )
                cute.copy(wide_zero, zero_words, zero_dst)
        cute.arch.fence_view_async_shared()

    @cute.jit
    def _release_line(self, address):
        """release_qv on the 128-B L2 line at `address`: discard.global.L2. The workspace is 128-B aligned (op's host
        check; its regions start at 256-B multiples), so every Q / V row covers whole lines of its own item."""
        l2_discard(address)

    @cute.jit
    def _release_qv(self, ctx, batch_idx, head_idx, lane):
        """release_qv: the item's V rows (v [B, T, H, 3, 64] FP16, 128 B each; lane l < 3T takes row (l // 3, l % 3))
        and Q rows (q [B, T, H, 128] FP16, 256 B = 2 lines; lane t < T takes token t)."""
        if lane < 3 * self.tokens:
            token = lane // 3
            v = ctx["v"]
            self._release_line(
                v.iterator.toint()
                + Int64(
                    cute.crd2idx(
                        (self._row("v", v, batch_idx), token, head_idx, lane - 3 * token, 0),
                        v.layout,
                    )
                )
                * 2
            )
            if lane < self.tokens:
                q = ctx["q"]
                q_row = (
                    q.iterator.toint()
                    + Int64(
                        cute.crd2idx((self._row("q", q, batch_idx), lane, head_idx, 0), q.layout)
                    )
                    * 2
                )
                self._release_line(q_row)
                self._release_line(q_row + Int64(128))

    @cute.jit
    def _z_l2_prefetch(self, ctx, batch_idx, head_idx, lane):
        """z_l2_prefetch: the item's z rows (row batch T + t, head head_idx: 64 BF16 = 128 B, 16-B aligned) into L2,
        lane t < T one bulk prefetch of its row (no data consumed)."""
        if lane < self.tokens:
            z = ctx["norm_z"]
            prefetch_l2(
                Int64(
                    (
                        z.iterator
                        + cute.crd2idx(
                            (self._row("z", z, batch_idx * self.tokens + lane), head_idx * 64),
                            z.layout,
                        )
                    ).toint()
                ),
                128,
            )

    @cute.jit
    def _stage_v(self, ctx, sV, batch_idx, head_idx, valid_len, lane, v_hi):
        """The item's V rows (FP16 v_buf) into the V home by cp.async. V's 1 KB block 2 (rows 16..23, copy blocks 4, 5)
        lands v_hi bytes past its contiguous position (6144 on flush, 0 otherwise)."""
        v = ctx["v"]
        v_gmem_addr = v.iterator.toint()
        v_smem_addr = sV.iterator.toint()
        # Four V rows per warp use every lane; six issues cover all 24 rows.
        v_copy = cute.make_tiled_copy_tv(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float16, num_bits_per_copy=128),
            cute.make_layout((4, 8), stride=(8, 1)),
            cute.make_layout((1, 8), stride=(8, 1)),
        )
        v_coords = v_copy.get_slice(lane).partition_S(cute.make_identity_tensor((24, 64)))
        # Row 4b + r (r = lane // 8) is (token, update) = (4b // 3 + c, 4b % 3 + r - 3c) with the lane carry
        # c = r >= 3 - b % 3. So the gmem source is one of 3 per-lane bases (carry pattern b % 3) + the block's
        # constant (4b // 3 tokens, 4b % 3 updates), and the smem row 4b + r has swizzle phase (b % 2): one of 2
        # per-lane bases + 8 * (b // 2) rows (above the Sw<3,3,3> bits).
        row_lane = lane // 8
        lane_row0, lane_column = v_coords[0, 0, 0]
        v_lane = (
            v_gmem_addr
            + Int64(
                cute.crd2idx(
                    (self._row("v", v, batch_idx), 0, head_idx, row_lane, lane_column), v.layout
                )
            )
            * 2
        )
        v_carry = (
            Int64(cute.crd2idx((0, 1, 0, 0, 0), v.layout) - cute.crd2idx((0, 0, 0, 3, 0), v.layout))
            * 2
        )
        v_bases = [sel(row_lane >= 3 - k, v_lane + v_carry, v_lane, Int64) for k in range(3)]
        v_tokens = [sel(row_lane >= 3 - k, Int32(1), Int32(0), Int32) for k in range(3)]
        v_dsts = [
            v_smem_addr + Int32(sV.layout((lane_row0 + 4 * k, lane_column)) * 2) for k in range(2)
        ]
        v_dsts_hi = [v_dsts[k] + v_hi for k in range(2)]  # copy blocks 4, 5 = V 1 KB block 2
        # Copy blocks whose first token is >= T are dead (rows >= 3T).
        for block in cutlass.range_constexpr(6 if self.tokens == 8 else (3 * self.tokens + 3) // 4):
            block_token = Int32((4 * block) // 3) + v_tokens[block % 3]
            if cutlass.const_expr(self.short_one_copy):
                # One solve / epilogue copy (unmasked RHS): the rows of tokens in [valid_len, T) must be +0, so such a
                # row is a zero-filling cp.async (source size 0: no global read). Rows of tokens >= T (T < 8) are not
                # written.
                if cutlass.const_expr(self.tokens == 8) or block_token < self.tokens:
                    v_src = cute.make_ptr(
                        Float16, v_bases[block % 3], cute.AddressSpace.gmem, assumed_align=16
                    ) + cute.crd2idx((0, (4 * block) // 3, 0, (4 * block) % 3, 0), v.layout)
                    v_dst = (
                        cute.make_ptr(
                            Float16,
                            (v_dsts_hi if block // 2 == 2 else v_dsts)[block % 2],
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        )
                        + (block // 2) * 8 * 64
                    )
                    self._cp_async16_zfill_ptr(
                        cute.make_tensor(v_dst, cute.make_layout(8)),
                        v_src,
                        sel(block_token < valid_len, Int32(16), Int32(0), Int32),
                    )
            elif block_token < valid_len:
                v_src = cute.make_ptr(
                    Float16, v_bases[block % 3], cute.AddressSpace.gmem, assumed_align=16
                ) + cute.crd2idx((0, (4 * block) // 3, 0, (4 * block) % 3, 0), v.layout)
                v_dst = (
                    cute.make_ptr(
                        Float16,
                        (v_dsts_hi if block // 2 == 2 else v_dsts)[block % 2],
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    )
                    + (block // 2) * 8 * 64
                )
                self._cp_async16_ptr(v_dst, v_src)
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(self.small_batch):
            cute.arch.cp_async_mbarrier_arrive_noinc(ctx["staging_done"])

    # ------------------------------------------------------------------------------------------------ role bodies
    @cute.jit
    def _w0_tables(
        self, ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, lane, gate_inputs
    ):
        """smem_conv, W0 at the top of its item: beta and the gate tables (`_gate_inputs` / `_gate_tables` on W0's
        lanes) from the gate inputs W0 loaded after the previous item's retire, gate_inputs = (the b logit (raw_gates)
        or beta of (token, update) (t, u) at lane 3t + u < 24, the a logit or log_alpha of token t at lane t < 8).
        Publishes the tables to the math warps (gate_tables_ready) and returns this lane's beta (lane 3t + u,
        t < valid_len; else 0)."""
        gate_a = gate_inputs[1]
        beta_lane = self._w0_beta(gate_inputs[0], valid_len, lane)
        log_alpha, history_value = self._gate_inputs(
            ctx,
            batch_idx,
            head_idx,
            slot,
            base,
            hist_len,
            valid_len,
            lane,
            gate_a,
            gate_inputs[2:] if len(gate_inputs) > 2 else None,
        )
        self._gate_tables(
            ctx,
            log_alpha,
            history_value,
            batch_idx,
            head_idx,
            slot,
            base,
            hist_len,
            valid_len,
            lane,
        )
        # W0's panel lanes read sDecay words other W0 lanes wrote.
        cute.arch.sync_warp()
        U.fence_before_sync()
        cute.arch.mbarrier_arrive(ctx["gate_tables_ready"])
        return beta_lane

    @cute.jit
    def _w0_beta(self, gate_b, valid_len, lane):
        """smem_conv: this W0 lane's beta (lane 3t + u, t < valid_len; else 0) from its loaded gate input (the b logit
        (raw_gates) or beta)."""
        beta_lane = Float32(0.0)
        if lane < self.query_row and lane // 3 < valid_len:
            if cutlass.const_expr(self.raw_gates):
                beta_lane = gate_beta(gate_b)
            else:
                beta_lane = gate_b
        return beta_lane

    @cute.jit
    def _w0_issue_gram(
        self, ctx, tmem_base, valid_len, slot, head_idx, base, hist_len, flush_phase, opaque_zero
    ):
        """smem_conv: W0 joins the conv on named barrier 1 (the math warps' K / Q in SX), publishes
        the K rows of a full, unwrapped window from SX to the K ring by TMA (`_k_published`, `_store_new_k`; the math
        warps store the others) and issues the S2T copy and the new Gram (`_issue_new_gram`)."""
        # Named barrier 1 (math arrives, W0 syncs; 160 threads). W1 is not on it: its V-weight reads from sPanel reach
        # W0 through u_retired (waited before the panel writes), and nothing W0 does here touches what W1 accessed in
        # this item.
        named_barrier_sync(NBAR_SX_READY, 160)
        U.fence_after_sync()
        # No proxy fence before the S2T / Gram: W0 makes no generic SX access, and the
        # math warps fence their SX writes before their barrier-1 arrive (writer fence -> barrier -> issuer).
        if self._k_published(base, hist_len, valid_len):
            if cutlass.const_expr(not self.k_after_inverse):
                self._store_new_k(ctx, slot, head_idx, base, hist_len, opaque_zero)
        tiled_mma_new_gram = _private_copy(ctx["tiled_mma_new_gram"])
        sx_item = cute.make_ptr(
            Float16,
            ctx["sX"].iterator.toint() + opaque_zero,
            cute.AddressSpace.smem,
            assumed_align=1024,
        )
        self._issue_new_gram(ctx, tiled_mma_new_gram, tmem_base, sx_item, flush_phase)

    @cute.jit
    def _w0_issue_fold0(self, ctx, tmem_base, phase, opaque_zero):
        """smem_conv, flush: W0 issues the first fold half (F0) after its Gram-C drain, once D is in TMEM (d_ready) and
        old K is staged (old_k_ready); W1 issues the second."""
        # d_ready: named barrier 5 (W0 syncs on flush items, W1 on non-flush items; 160 threads) or mbarrier on sm_107.
        if cutlass.const_expr(not self._use_named_barriers()):
            cute.arch.mbarrier_wait(ctx["d_ready"], phase)
        else:
            named_barrier_sync(NBAR_D_READY, 160)
        # Old K arrived by (generic-proxy) cp.async: order it before the async-proxy MMA reads.
        cute.arch.mbarrier_wait(ctx["old_k_ready"], phase)
        U.fence_after_sync()
        cute.arch.fence_view_async_shared()
        skt_base = ctx["sKt"].iterator.toint() + opaque_zero
        kt_desc = U.sdesc_mn_sw128(8192, 1024) | Uint64(skt_base >> 4)
        self._issue_fold_half(tmem_base, kt_desc, U.f16_idesc(64, 64, b_mn_major=True), 0)
        if cutlass.const_expr(self.fold_split):
            self._issue_fold_half_lo(tmem_base, kt_desc, U.f16_idesc(64, 64, b_mn_major=True), 0)
        with cute.arch.elect_one():
            tcgen05.commit(ctx["fold_done"][0])

    @cute.jit
    def _w0_loads(
        self,
        ctx,
        flush,
        head_idx,
        slot,
        base,
        hist_len,
        lane,
        state_preissued: cutlass.Constexpr = False,
        state_only: cutlass.Constexpr = False,
    ):
        """W0's history loads: old-K staging, then the checkpoint TMA (old U is staged by W1).
        None of them reads a layer output, so they may precede the PDL wait. state_preissued: the checkpoint TMA was
        issued already; state_only: only the checkpoint TMA."""
        evict_first = self._evict_first(ctx)
        if cutlass.const_expr(not state_only):
            if cutlass.const_expr(self._use_unified_staging(ctx)):
                self._stage_old_k_unified(
                    ctx["k_ring"],
                    ctx["sKt_rows"],
                    slot,
                    head_idx,
                    base,
                    hist_len,
                    lane,
                    ctx["old_k_ready"],
                    flush,
                )
            else:
                if flush:
                    self._stage_old_k(
                        ctx["k_ring"],
                        ctx["sKt_rows"],
                        slot,
                        head_idx,
                        base,
                        hist_len,
                        lane,
                        ctx["old_k_ready"],
                        64,
                    )
                else:
                    self._stage_old_k(
                        ctx["k_ring"],
                        ctx["sKt_rows"],
                        slot,
                        head_idx,
                        base,
                        hist_len,
                        lane,
                        ctx["old_k_ready"],
                        32,
                    )
            if cutlass.const_expr(self.small_batch and not self.state_narrowed):
                if flush:
                    cpasync.prefetch_descriptor(ctx["tma_state_store"].atom)
            # Old U is staged by W1.
        # SS holds only the checkpoint and was freed by the previous item's retire, so the TMA needs no wait; it goes
        # after old K, which is needed earlier.
        # (float32: no checkpoint TMA; the math warps read it from global.)
        if cutlass.const_expr(not state_preissued and self.state_dtype != "float32"):
            if cutlass.const_expr(self.small_batch):
                cpasync.prefetch_descriptor(ctx["tma_state_load"].atom)
            for half in cutlass.range_constexpr(2):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx["state_full"][half], 8192)
                tma_copy(
                    ctx["tma_state_load"].atom,
                    ctx["tma_state_load"].tma_tensor[slot, head_idx, None, (None, half)],
                    ctx["sState_tma"][None, (None, half)],
                    ctx["state_full"][half],
                    evict_first=evict_first,
                )

    @cute.jit
    def _w0_item(
        self,
        ctx,
        flush,
        batch_idx,
        head_idx,
        slot,
        base,
        hist_len,
        valid_len,
        lane,
        phase,
        flush_phase,
        claim_next: cutlass.Constexpr = False,
        clc_phase=None,
        mailbox_buf=None,
        defer_store_wait: cutlass.Constexpr = False,
        state_preissued: cutlass.Constexpr = False,
        history_preissued: cutlass.Constexpr = False,
        history_issued=None,
        state_issued=None,
        opaque_zero=None,
        gate_inputs=None,
    ):
        # state_preissued / history_preissued (trace time, small-batch body): this item's checkpoint TMA / old-K staging
        # were issued in W0's prologue. history_issued (runtime, CLC loop up to 2 waves): both were
        # (first item). state_issued (runtime, CLC loop above 2 waves): only the checkpoint TMA was.
        # defer_store_wait (CLC loop): the checkpoint store is not waited here; the next item waits for it to finish
        # reading SS. smem_conv: opaque_zero is the item's opaque zero, gate_inputs the gate inputs _w0_tables takes.
        evict_first = self._evict_first(ctx)
        if cutlass.const_expr(self.w0_tables):
            # The gate tables first: the math warps need them right after their conv.
            beta_lane = self._w0_tables(
                ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, lane, gate_inputs
            )
        elif cutlass.const_expr(self.smem_conv):
            # Math warp 2 builds the tables (w0_builds_gate_tables False); W0 only forms beta.
            beta_lane = self._w0_beta(gate_inputs[0], valid_len, lane)
        # The item's X window is issued by the role-0 loop, not here.
        if cutlass.const_expr(state_issued is not None):
            # The first item's checkpoint TMA was issued before W0's PDL wait, and, when history_issued, its old K
            # too.
            if cutlass.const_expr(history_issued is not None):
                if not history_issued:
                    self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, True)
            else:
                self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, True)
            if not state_issued:
                self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, False, True)
        elif cutlass.const_expr(history_issued is None):
            if cutlass.const_expr(not history_preissued):
                self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, state_preissued)
            elif cutlass.const_expr(not state_preissued):
                self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, False, True)
        else:
            # The CTA's first item's loads were issued before W0's griddepcontrol.wait.
            if not history_issued:
                self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, False)
        if cutlass.const_expr(not self._use_named_barriers()):
            cute.arch.mbarrier_arrive(ctx["staging_done"])
        else:
            # staging_done: named barrier 9 (W0 and W1 arrive, math syncs; 192 threads).
            named_barrier_arrive(NBAR_STAGING_DONE, 192)
        next_meta = None
        claim_pending = None
        if cutlass.const_expr(claim_next and self.claim_split):
            # CLC, fused: W0 issues the Gram next, so only the response and the next item's metadata loads go here;
            # _claim_finish consumes them after inverse_ready.
            claim_pending = self._claim_issue(ctx, clc_phase, lane, mailbox_buf)
        elif cutlass.const_expr(claim_next):
            # CLC: every load of this item is issued and W0 waits gram_done next, so the claim issued at the top of the
            # item is read here, off the critical path.
            next_meta = self._claim_next_item(ctx, clc_phase, lane, mailbox_buf)
        if cutlass.const_expr(self.w0_pdl_wait):
            # Already satisfied: the kernel's W0 prologue waited before the item loop and its gate-logit loads.
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(not self.smem_conv):
            beta_lane = Float32(0.0)
            if lane < self.query_row and lane // 3 < valid_len:
                if cutlass.const_expr(self.raw_gates):
                    # beta = sigmoid(b[row T batch + token, u H + head])
                    beta_lane = gate_beta(
                        ctx["gate_logits"][
                            self._row(
                                "gate_logits",
                                ctx["gate_logits"],
                                batch_idx * self.tokens + lane // 3,
                            ),
                            (lane % 3) * self.heads + head_idx,
                        ]
                    )
                else:
                    beta_lane = ctx["beta"][batch_idx, lane // 3, head_idx, lane % 3]
        # W0 drains Gram C from its own TMEM subpartition, forms the panel (acquiring gate_tables_ready for warp 2's
        # sDecay table unless W0 built it) and runs the inverse from registers. tiled_mma_hist_gram (M128 N32) supplies
        # the accumulator layout of the drain.
        if cutlass.const_expr(self.smem_conv):
            tmem_base = ctx["tmem_holding_buf"][0]
            self._w0_issue_gram(
                ctx, tmem_base, valid_len, slot, head_idx, base, hist_len, flush_phase, opaque_zero
            )
            # W1 has read the V weights out of sPanel (u_retired) before the panel rows below overwrite them.
            cute.arch.mbarrier_wait(ctx["u_retired"], phase)
            U.fence_after_sync()
        else:
            if cutlass.const_expr(not self.column_inverse):
                cute.arch.mbarrier_wait(ctx["gram_done"], phase)
                U.fence_after_sync()
            tmem_base = ctx["tmem_holding_buf"][0]
        values = self._coefficient_panel_row(
            ctx["tiled_mma_hist_gram"],
            tmem_base,
            lane,
            ctx["sPanel"],
            ctx["sDecay"],
            ctx["gram_c_free"],
            ctx["gate_tables_ready"],
            ctx["gram_done"],
            phase,
        )
        if cutlass.const_expr(self.smem_conv):
            if flush:
                self._w0_issue_fold0(ctx, tmem_base, phase, opaque_zero)
        inputs = cute.make_rmem_tensor((8,), Float32)
        inputs.fill(0.0)
        if cutlass.const_expr(self.inverse_branchless_select and self.column_inverse):
            # inverse_branchless_select: no lane < 24 branch (lanes 24..31 take block 2's column; _inverse_cols stores
            # only from lanes < 24).
            group = lane // 8
            for element in cutlass.range_constexpr(8):
                inputs[element] = sel(
                    group == 0,
                    values[element],
                    sel(group == 1, values[8 + element], values[16 + element], Float32),
                    Float32,
                )
        elif lane < 24:
            group = lane // 8
            for element in cutlass.range_constexpr(8):
                inputs[element] = sel(
                    group == 0,
                    values[element],
                    sel(group == 1, values[8 + element], values[16 + element], Float32),
                    Float32,
                )
        if cutlass.const_expr(self.column_inverse):
            self._inverse_cols(inputs, ctx["sPanel"], beta_lane, lane)
        else:
            self._inverse_regs(inputs, ctx["sPanel"], beta_lane, lane)
        # inverse_ready also publishes the coefficient panel (shared stores above, released by every W0 lane's arrive);
        # the solve acquires it before its first panel read.
        U.fence_before_sync()
        if cutlass.const_expr((not self._use_named_barriers()) or self.smem_conv):
            cute.arch.mbarrier_arrive(ctx["inverse_ready"])
        else:
            # inverse_ready: named barrier 4 (W0 arrives, math syncs; 160 threads).
            named_barrier_arrive(NBAR_INVERSE_READY, 160)
        if cutlass.const_expr(self.smem_conv and self.k_after_inverse):
            # k_after_inverse: the full window's K-ring TMA store (SX is unchanged until the next item's raw-X TMA,
            # which waits for this bulk group's reads) goes after the inverse is published, off its critical path.
            if self._k_published(base, hist_len, valid_len):
                self._store_new_k(ctx, slot, head_idx, base, hist_len, opaque_zero)
        if cutlass.const_expr(claim_next and self.claim_split):
            next_meta = self._claim_finish(ctx, claim_pending, lane, mailbox_buf)
        # g-ring append by W0 (idle here). sCumLogGate / sLastHistGate were written by W0 itself (w0_tables) or by
        # math warp 2 before its gate_tables_ready arrive, which W0 acquired above; they are rewritten only after the
        # per-item retire. Slots
        # (base + hist_len + t) mod R are disjoint from the history slots warp 2 read (hist_len + valid_len <= R).
        g_ring = ctx["g_ring"]
        sCumLogGate = ctx["sCumLogGate"]
        sLastHistGate = ctx["sLastHistGate"]
        if lane < valid_len:
            if cutlass.const_expr(self.banked):
                ring_slot = self._append_slot0(base, hist_len, ctx["flush_min"]) + lane
            else:
                window_slot0 = (base + hist_len) % self.ring_slots
                ring_slot = sel(
                    window_slot0 + lane < self.ring_slots,
                    window_slot0 + lane,
                    window_slot0 + lane - self.ring_slots,
                    Int32,
                )
            g = sCumLogGate[lane]
            if not flush and hist_len > 0:
                g += sLastHistGate[1]
            pool_set(g_ring, slot, (head_idx, ring_slot), g)
        if flush and not self.state_narrowed:
            # Checkpoint store after W0's own work; each half waits its store_ready, so the store overlaps the math
            # epilogue. (state_narrowed: the math warps' fold drain stores the checkpoint.)
            self._store_state(
                ctx["sState_tma"],
                ctx["tma_state_store"],
                slot,
                head_idx,
                ctx["store_ready"],
                flush_phase,
                full_wait=not defer_store_wait,
                evict_first=evict_first,
            )
        return next_meta

    def _gram_a(self, tiled_mma_new_gram, tmem_base):
        """TMEM A (cols 0.., the S2T copy of SX): the A operand of the new and the history Gram."""
        tCtA_fake = tiled_mma_new_gram.make_fragment_A(
            tiled_mma_new_gram.partition_shape_A((128, 128))
        )
        return cute.make_tensor(
            cute.make_ptr(Float16, tmem_base, cute.AddressSpace.tmem, assumed_align=16),
            tCtA_fake.layout,
        )

    @cute.jit
    def _issue_new_gram(self, ctx, tiled_mma_new_gram, tmem_base, sx_item, flush_phase):
        """The tcgen05 issuer's S2T copy of SX into TMEM A (gram_a_ready), then the new Gram (TS M128, N = gram_sources,
        B = SX's K rows) into TMEM cols 64.. (gram_done). Returns TMEM A."""
        tCtA = self._gram_a(tiled_mma_new_gram, tmem_base)
        # The S2T / Gram-B view of X addresses SX (32 rows per half, so the linear composition stride is (1, 32), not
        # SS's (1, 64)).
        gram_x = cute.make_tensor(
            cute.recast_ptr(sx_item, swizzle_=ctx["x_layout"].inner),
            cute.composition(ctx["sX"].layout, cute.make_layout((32, 128), stride=(1, 32))),
        )
        s2t_atom = cute.make_copy_atom(tcgen05.copy.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), Float16)
        s2t = tcgen05.make_s2t_copy(s2t_atom, tCtA)
        thr_copy_s2t = s2t.get_slice(0)
        gram_repeat = cute.make_tensor(
            gram_x.iterator,
            cute.composition(gram_x.layout, cute.make_layout(((32, 4), 128), stride=((1, 0), 32))),
        )
        gram_src_a = tiled_mma_new_gram.get_slice(0).partition_A(gram_repeat)
        s2t_src = thr_copy_s2t.partition_S(gram_src_a)
        s2t_desc = tcgen05.get_s2t_smem_desc_tensor(s2t, s2t_src)
        s2t_dst = thr_copy_s2t.partition_D(tCtA)
        cute.copy(s2t, s2t_desc, s2t_dst)
        with cute.arch.elect_one():
            tcgen05.commit(ctx["gram_a_ready"])
        # gram_a_ready completion count has the flush-count parity.
        cute.arch.mbarrier_wait(ctx["gram_a_ready"], flush_phase)
        U.fence_after_sync()
        gram_k = cute.local_tile(gram_x, (self.gram_sources, 128), (0, 0))
        tCrB = tiled_mma_new_gram.make_fragment_B(
            tiled_mma_new_gram.get_slice(0).partition_B(gram_k)
        )
        tCtGram_fake = tiled_mma_new_gram.make_fragment_C(
            tiled_mma_new_gram.partition_shape_C((128, self.gram_sources))
        )
        tCtGram = cute.make_tensor(
            cute.make_ptr(Float32, tmem_base + 64, cute.AddressSpace.tmem, assumed_align=16),
            tCtGram_fake.layout,
        )
        for k_block in cutlass.range_constexpr(8):
            tiled_mma_new_gram.set(tcgen05.Field.ACCUMULATE, k_block > 0)
            cute.gemm(
                tiled_mma_new_gram,
                tCtGram,
                tCtA[None, None, k_block],
                tCrB[None, None, k_block],
                tCtGram,
            )
        with cute.arch.elect_one():
            tcgen05.commit(ctx["gram_done"])
        return tCtA

    def _issue_fold_half(self, tmem_base, kt_desc, fold_idesc, half: int):
        """Fold half `half`: F = D (TMEM cols 32..) x Kt (the staged ring rows of key half `half`, three K16 slices)
        into TMEM cols 64..127."""
        for k_block in range(3):
            U.umma_ts(
                tmem_base + 64,
                tmem_base + 32 + k_block * 8,
                kt_desc + Uint64((half * 8192 + k_block * 2048) >> 4),
                fold_idesc,
                k_block > 0,
            )

    def _issue_fold_half_lo(self, tmem_base, kt_desc, fold_idesc, half: int):
        """float32 state (fold_split): fold half `half`'s second pass, F += D_lo (TMEM cols 0..) x Kt (_build_d
        split)."""
        for k_block in range(3):
            U.umma_ts(
                tmem_base + 64,
                tmem_base + k_block * 8,
                kt_desc + Uint64((half * 8192 + k_block * 2048) >> 4),
                fold_idesc,
                True,
            )

    @cute.jit
    def _zero_short_x(self, sx_base, valid_len, lane):
        """short_one_copy, W1 after x_full on a short window (valid_len < T): +0 into SX's rows of tokens t >= valid_len
        (K rows 3t + u, Q row query_row + t, both 64-key halves), which the X TMA loaded from stale ring slots / q_buf
        rows (the rows of tokens >= T keep _zero_dead_x_rows' zeros: no box covers them). Lane 8 g + c stores 16-B
        chunk c of the token's row g (g < 3: K row 3t + g; g = 3: the Q row); a whole 128-B row is zeroed, so SW128's
        in-row chunk permutation does not matter. x_full (TMA complete) precedes these generic writes; then
        fence.proxy.async (the S2T / MMAs read SX through the async proxy) and a warp sync before the elected issue.
        W1 is SX's only reader on this path."""
        group = lane // 8
        row_in_token = sel(group < 3, group, Int32(self.query_row), Int32)
        row_step = sel(group < 3, Int32(3), Int32(1), Int32)
        chunk_bytes = (lane % 8) * 16
        zero = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
        for token in cutlass.range_constexpr(self.tokens):
            if token >= valid_len:
                row = row_in_token + row_step * token
                for half in cutlass.range_constexpr(2):
                    sstore(sx_base + half * 4096 + row * 128 + chunk_bytes, zero)
        cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()

    @cute.jit
    def _w1_item(
        self,
        ctx,
        flush,
        batch_idx,
        head_idx,
        slot,
        valid_len,
        lane,
        opaque_zero,
        base,
        hist_len,
        phase,
        flush_phase,
        gram_c_free_phase,
        conv_args=None,
    ):
        """W1 (the tcgen05 issuer). X is used as loaded (FP16 operands). One S2T copy of SX into TMEM A feeds the new
        Gram (TS M128, N = gram_sources) and, on non-flush items, the history Gram (TS M128, N24, B = the staged FP16
        ring rows in SKT); R follows in this thread's tcgen05 order. Flush: the fold reads the staged FP16 ring rows
        directly as Kt (old_k_ready + fence.proxy.async here). smem_conv: W1 runs the V conv (conv_args: its extra
        arguments) after the old-U staging, then waits for W0's new Gram; W0 issues the first fold half."""
        # A private copy of the shared TiledMma (_private_copy). (The history Gram's N24 handle is made here.)
        tiled_mma_new_gram = _private_copy(ctx["tiled_mma_new_gram"])
        tmem_base = ctx["tmem_holding_buf"][0]
        sv_addr = sel(flush, ctx["v_addr_flush"], ctx["v_addr_nonflush"], Int32) + opaque_zero
        # On flush, V's 1 KB block 2 (rows 16..23) sits 6144 B past its contiguous position (SKT half 1).
        v_hi = sel(flush, 6144, 0, Int32)
        sV = cute.make_tensor(
            cute.make_ptr(Float16, sv_addr, cute.AddressSpace.smem, assumed_align=128),
            ctx["v_layout"],
        )
        # Issuer descriptors are pure SMEM-address constants; they are rebuilt from per-item opaque bases so ptxas
        # cannot hoist ~14 64-bit descriptors out of the item loop (uniform-register spills).
        ss_base = ctx["sState"].iterator.toint() + opaque_zero
        skt_base = ctx["sKt"].iterator.toint() + opaque_zero
        sc_base = ctx["sHistGram"].iterator.toint() + opaque_zero
        sx_base = ctx["sX"].iterator.toint() + opaque_zero
        sx_item = cute.make_ptr(Float16, sx_base, cute.AddressSpace.smem, assumed_align=1024)
        skt_item = cute.make_ptr(Float16, skt_base, cute.AddressSpace.smem, assumed_align=1024)
        # Old U first (UW is free after the previous item's retire barrier; u_full: 32 noinc arrivals), then V into
        # its SKT hole (disjoint from W0's old-K rows; SKT's previous readers retired at the barrier): v_buf's rows,
        # or (smem_conv) the V conv's.
        if cutlass.const_expr(self._use_unified_staging(ctx)):
            self._stage_old_u_unified(
                ctx["u_ring"],
                ctx["sOldU"],
                slot,
                head_idx,
                base,
                hist_len,
                lane,
                ctx["u_full"],
                flush,
            )
        else:
            if flush:
                self._stage_old_u(
                    ctx["u_ring"],
                    ctx["sOldU"],
                    slot,
                    head_idx,
                    base,
                    hist_len,
                    lane,
                    ctx["u_full"],
                    48,
                )
            else:
                self._stage_old_u(
                    ctx["u_ring"],
                    ctx["sOldU"],
                    slot,
                    head_idx,
                    base,
                    hist_len,
                    lane,
                    ctx["u_full"],
                    32,
                )
        if cutlass.const_expr(self.z_l2_prefetch):
            self._z_l2_prefetch(ctx, batch_idx, head_idx, lane)
        if cutlass.const_expr(self.smem_conv):
            self._conv_v(ctx, sv_addr, head_idx, valid_len, lane, flush, conv_args)
        else:
            self._stage_v(ctx, sV, batch_idx, head_idx, valid_len, lane, v_hi)
        if cutlass.const_expr(self.smem_conv):
            # W0 issued the S2T and the new Gram (_w0_issue_gram); gram_done orders them before this warp's tcgen05 ops.
            cute.arch.mbarrier_wait(ctx["gram_done"], phase)
            U.fence_after_sync()
            tCtA = self._gram_a(tiled_mma_new_gram, tmem_base)
        else:
            cute.arch.mbarrier_wait(ctx["x_full"], phase)
            U.fence_after_sync()
            if cutlass.const_expr(self.short_one_copy):
                # The X TMA loads every token's rows; a short window's tokens >= valid_len become +0 here.
                if valid_len < self.tokens:
                    self._zero_short_x(sx_base, valid_len, lane)
            tCtA = self._issue_new_gram(ctx, tiled_mma_new_gram, tmem_base, sx_item, flush_phase)
        # V lives in SKT on both paths (never in UW), so nothing waits for the old-U readers.
        if not flush:
            # The history Gram reuses the uploaded FP16 A (the SX copy) with B = the FP16 ring rows staged in SKT.
            cute.arch.mbarrier_wait(ctx["old_k_ready"], phase)
            U.fence_after_sync()
            # Old K arrived by (generic-proxy) cp.async: order it before the async-proxy MMA reads.
            cute.arch.fence_view_async_shared()
            # The history Gram is M128 N24 (a private handle): non-flush items (P <= 8) have at most 24 history rows.
            tiled_mma_history = cute.make_tiled_mma(
                tcgen05.MmaF16BF16Op(
                    Float16,
                    Float32,
                    (128, 24),
                    tcgen05.CtaGroup.ONE,
                    tcgen05.OperandSource.TMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                )
            )
            history_rows = cute.make_tensor(
                cute.recast_ptr(skt_item, swizzle_=cute.make_swizzle(3, 4, 3)),
                cute.composition(
                    ctx["sKt_rows"].layout.outer, cute.make_layout((24, 128), stride=(1, 64))
                ),
            )
            history_b = tiled_mma_history.make_fragment_B(
                tiled_mma_history.get_slice(0).partition_B(history_rows)
            )
            history_cfake = tiled_mma_history.make_fragment_C(
                tiled_mma_history.partition_shape_C((128, 24))
            )
            history_c = cute.make_tensor(
                cute.make_ptr(Float32, tmem_base + 96, cute.AddressSpace.tmem, assumed_align=16),
                history_cfake.layout,
            )
            for k_block in cutlass.range_constexpr(8):
                tiled_mma_history.set(tcgen05.Field.ACCUMULATE, k_block > 0)
                cute.gemm(
                    tiled_mma_history,
                    history_c,
                    tCtA[None, None, k_block],
                    history_b[None, None, k_block],
                    history_c,
                )
            # Second gram_a_ready completion of this non-flush item = history Gram done (TMEM A retired; math drains).
            with cute.arch.elect_one():
                tcgen05.commit(ctx["gram_a_ready"])
        state_full = ctx["state_full"]
        store_ready = ctx["store_ready"]
        r_done = ctx["r_done"]
        fold_done = ctx["fold_done"]
        fold_free = ctx["fold_free"]
        kt_desc = U.sdesc_mn_sw128(8192, 1024) | Uint64(skt_base >> 4)
        hist_gram_desc = U.sdesc_sw128(16384) | Uint64(sc_base >> 4)
        x_desc = U.sdesc_sw128(16384) | Uint64(sx_base >> 4)
        fold_idesc = U.f16_idesc(64, 64, b_mn_major=True)
        rh_idesc = U.f16_idesc(64, self.panel_targets)
        state_desc0 = U.sdesc_sw128(16384) | Uint64(ss_base >> 4)
        state_desc1 = U.sdesc_sw128(16384) | Uint64((ss_base + 8192) >> 4)
        if flush:
            # F may consume weighted TMEM D only after all uploads retire. smem_conv: W0 issues F0 and waits d_ready.
            if cutlass.const_expr(not self.smem_conv):
                if cutlass.const_expr(not self._use_named_barriers()):
                    cute.arch.mbarrier_wait(ctx["d_ready"], phase)
                else:
                    # d_ready: named barrier 5 (W1 syncs, 160 threads).
                    named_barrier_sync(NBAR_D_READY, 160)
            # F0 writes TMEM cols 64..127: W0's Gram-C drain (cols 64..95) must have retired (wait::ld +
            # fence::before_thread_sync + arrive on its side).
            if cutlass.const_expr(not self._use_named_barriers()):
                cute.arch.mbarrier_wait(ctx["gram_c_free"], gram_c_free_phase)
            else:
                # gram_c_free: named barrier 12 (W1 syncs, 64 threads).
                named_barrier_sync(NBAR_GRAM_C_FREE, 64)
            # Kt is the staged FP16 K-ring rows: the ring holds normalized FP16 K, so they are MMA operands as loaded
            # (no conversion pass). Acquire old K and order its cp.async (generic-proxy) writes before the fold's
            # async-proxy reads.
            cute.arch.mbarrier_wait(ctx["old_k_ready"], phase)
            U.fence_after_sync()
            cute.arch.fence_view_async_shared()
            # Fold F = D x Kt over K = 48 (three K16 slices; the history has at most 48 rows) for each checkpoint
            # half, before R projects the rounded new checkpoint.
            if cutlass.const_expr(not self.smem_conv):
                self._issue_fold_half(tmem_base, kt_desc, fold_idesc, 0)
                if cutlass.const_expr(self.fold_split):
                    self._issue_fold_half_lo(tmem_base, kt_desc, fold_idesc, 0)
                with cute.arch.elect_one():
                    tcgen05.commit(fold_done[0])
            if cutlass.const_expr(not self._use_named_barriers()):
                cute.arch.mbarrier_wait(fold_free[0], flush_phase)
            else:
                # fold_free[0]: named barrier 13 (W1 syncs, 160 threads).
                named_barrier_sync(NBAR_FOLD0_FREE, 160)
            U.fence_after_sync()
            self._issue_fold_half(tmem_base, kt_desc, fold_idesc, 1)
            if cutlass.const_expr(self.fold_split):
                self._issue_fold_half_lo(tmem_base, kt_desc, fold_idesc, 1)
            with cute.arch.elect_one():
                tcgen05.commit(fold_done[1])
            if cutlass.const_expr(not self._use_named_barriers()):
                cute.arch.mbarrier_wait(store_ready[0], flush_phase)
            else:
                # store_ready[0] toward W1: named barrier 14 (W1 syncs, 160 threads).
                named_barrier_sync(NBAR_STORE_READY_W1 + 0, 160)
            if cutlass.const_expr(self.state_narrowed):
                # state_ready completes every item (the math warps arrive at once on flush items); waiting it here too
                # observes every phase.
                cute.arch.mbarrier_wait(ctx["state_ready"], phase)
        else:
            # R needs only SX and the checkpoint; it follows the Grams in this thread's tcgen05 order (mma -> mma from
            # one thread is an implicitly pipelined pair, so R's D writes, cols 0..31 inside TMEM A, follow the Grams'
            # A reads). d_ready gates H alone. (state_narrowed: the math warps' FP16 operand copy, state_ready.)
            cute.arch.mbarrier_wait(
                ctx["state_ready"] if self.state_narrowed else state_full[0], phase
            )
        U.fence_after_sync()
        for k_block in cutlass.range_constexpr(4):
            U.umma_ss(
                tmem_base,
                state_desc0 | Uint64(k_block * 2),
                x_desc | Uint64(k_block * 2),
                rh_idesc,
                k_block > 0,
            )
        if flush:
            if cutlass.const_expr(not self._use_named_barriers()):
                cute.arch.mbarrier_wait(store_ready[1], flush_phase)
            else:
                # store_ready[1] toward W1: named barrier 15 (W1 syncs, 160 threads).
                named_barrier_sync(NBAR_STORE_READY_W1 + 1, 160)
        else:
            cute.arch.mbarrier_wait(
                ctx["state_ready"] if self.state_narrowed else state_full[1], phase
            )
        U.fence_after_sync()
        for k_block in cutlass.range_constexpr(4):
            U.umma_ss(
                tmem_base,
                state_desc1 | Uint64(k_block * 2),
                x_desc + Uint64((4096 + k_block * 32) >> 4),
                rh_idesc,
                True,
            )
        with cute.arch.elect_one():
            tcgen05.commit(r_done[1])
        if not flush:
            if cutlass.const_expr(not self._use_named_barriers()):
                cute.arch.mbarrier_wait(ctx["d_ready"], phase)
            else:
                # d_ready: named barrier 5 (W1 syncs, 160 threads).
                named_barrier_sync(NBAR_D_READY, 160)
            # H writes TMEM cols 64..95, which W0 drained as Gram C.
            if cutlass.const_expr(not self._use_named_barriers()):
                cute.arch.mbarrier_wait(ctx["gram_c_free"], gram_c_free_phase)
            else:
                # gram_c_free: named barrier 12 (W1 syncs, 64 threads).
                named_barrier_sync(NBAR_GRAM_C_FREE, 64)
            U.fence_after_sync()
            for k_block in cutlass.range_constexpr(2):
                U.umma_ts(
                    tmem_base + 64,
                    tmem_base + 32 + k_block * 8,
                    hist_gram_desc | Uint64(k_block * 2),
                    rh_idesc,
                    k_block > 0,
                )
        with cute.arch.elect_one():
            tcgen05.commit(ctx["h_done"])
        if cutlass.const_expr(not self.small_batch):
            # W1's old-U and V cp.async groups have landed (long before the item end: u_full gates H); named barrier 9
            # (staging_done, 192 threads) then releases the solve, and the copies' SMEM writes are visible to the math
            # warps after their sync.
            cute.arch.cp_async_wait_group(0)
            if cutlass.const_expr(not self._use_named_barriers()):
                cute.arch.mbarrier_arrive(ctx["staging_done"])
            else:
                named_barrier_arrive(NBAR_STAGING_DONE, 192)
            if cutlass.const_expr(self.release_qv and not self.smem_conv):
                # This item's Q (x_full) and V (the cp.async wait above) reads have landed.
                self._release_qv(ctx, batch_idx, head_idx, lane)
        # The solve's reads are ordered before the next item's writers by the per-item retire, which follows this body
        # in every role.

    def _flush_parity(self, flush_phase, cursor):
        """The math item's flush-count parity: flush_phase, or with flush_parity_at_wait (cursor >> 1) & 1 from an
        opaque cursor here (so it is not computed at the item start and kept live through the item)."""
        if cutlass.const_expr(self.flush_parity_at_wait):
            return (opaque(cursor) >> 1) & 1
        return flush_phase

    @cute.jit
    def _math_item(
        self,
        ctx,
        flush,
        batch_idx,
        head_idx,
        slot,
        base,
        hist_len,
        valid_len,
        tid,
        phase,
        flush_phase,
        conv_args=None,
        seed_word=None,
        cursor=None,
    ):
        """Math warps 2..5: warp 2's gate and decay tables, D, the fold drain on flush, the solve and the output
        epilogue. SX is not read here outside the smem_conv conv. smem_conv (the fused kernel): the K / Q conv
        (_conv_kq) runs first, in SX, and W0 (warp 2 when not w0_tables) writes the gate tables; conv_args are the
        conv's extra arguments. seed_word (sr_seed_preload, CLC loops): the seed's low word, loaded once per CTA by the
        caller; None: loaded here on flush items. cursor (flush_parity_at_wait): the item cursor, from which the
        flush-count parity is re-derived at its waits (flush_phase is then unused)."""
        warp_idx = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        norm_early = None
        if cutlass.const_expr(
            self.gated_norm_eps is not None and self.gated_norm_impl == "epilogue_smem_rows"
        ):
            # epilogue_smem_rows (gated_norm.py): gate factors at the item's start, only for live rows; SC (the history
            # Gram) is the row exchange buffer.
            norm_early = gated_norm.load_row_gates(
                ctx["norm_z"],
                ctx["norm_w"],
                batch_idx,
                head_idx,
                warp_idx,
                lane,
                self.tokens,
                valid_len,
                "z" in self.batch_plan["wide_rows"],
            )
        tmem_base = ctx["tmem_holding_buf"][0]
        sV = sV_hi = None
        if cutlass.const_expr(self.v_addr_form != "solve"):
            sv_addr = sel(flush, ctx["v_addr_flush"], ctx["v_addr_nonflush"], Int32)
            if cutlass.const_expr(self.v_addr_form == "warp_uniform"):
                sv_addr = cute.arch.make_warp_uniform(sv_addr)
            sV = cute.make_tensor(
                cute.make_ptr(Float16, sv_addr, cute.AddressSpace.smem, assumed_align=128),
                ctx["v_layout"],
            )
            # The view the solve uses for V's 1 KB block 2 (rows 16..23): 6144 B further on flush (a fresh 1024-B
            # aligned base, not a dynamic offset on a swizzled pointer).
            sV_hi = cute.make_tensor(
                cute.make_ptr(
                    Float16,
                    sv_addr + sel(flush, 6144, 0, Int32),
                    cute.AddressSpace.smem,
                    assumed_align=128,
                ),
                ctx["v_layout"],
            )
        # Local names for every tensor this body stores through: a subscript store whose base is the context dict would
        # make the DSL yield (and rebind) the whole dict per region.
        sHistWeight = ctx["sHistWeight"]
        sLastHistGate = ctx["sLastHistGate"]
        sTargetGate = ctx["sTargetGate"]
        sOutRowOffset = ctx["sOutRowOffset"]
        tiled_mma_hist_gram = ctx["tiled_mma_hist_gram"]
        tiled_mma_h = ctx["tiled_mma_h"]
        tiled_mma_r = ctx["tiled_mma_r"]
        tiled_mma_fold = ctx["tiled_mma_fold"]
        if cutlass.const_expr(self.smem_conv):
            # The item's K / Q conv in place in SX (V runs on W1). SX is then read by the async proxy (W0's S2T, the
            # new Gram and the K-ring store): writer-side proxy fence, then named barrier 1 toward W0. W0 wrote the gate
            # tables (gate_tables_ready, 32 W0 arrivals), or (not w0_tables) warp 2 loads the gate inputs before the
            # conv and builds the tables after its publish (32 warp-2 arrivals).
            if cutlass.const_expr(not self.w0_tables):
                log_alpha = Float32(0.0)
                history_value = Float32(0.0)
                if warp_idx == 2:
                    log_alpha, history_value = self._gate_inputs(
                        ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, lane
                    )
            self._conv_kq(
                ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, tid, phase, *conv_args
            )
            cute.arch.fence_view_async_shared()
            U.fence_before_sync()
            # Named barrier 1 (math arrives, 160 threads).
            named_barrier_arrive(NBAR_SX_READY, 160)
            if cutlass.const_expr(getattr(self, "fused_math_refresh_tid", False)):
                # The fused kernel's fused_math_refresh_tid: tid / lane re-read here instead of held across the conv.
                tid = tid_x_opaque() & Int32(255)
                lane = tid % 32
            if cutlass.const_expr(not self.w0_tables):
                if warp_idx == 2:
                    self._gate_tables(
                        ctx,
                        log_alpha,
                        history_value,
                        batch_idx,
                        head_idx,
                        slot,
                        base,
                        hist_len,
                        valid_len,
                        lane,
                    )
                    cute.arch.mbarrier_arrive(ctx["gate_tables_ready"])
            cute.arch.mbarrier_wait(ctx["gate_tables_ready"], phase)
            U.fence_after_sync()
        else:
            if warp_idx == 2:
                log_alpha, history_value = self._gate_inputs(
                    ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, lane
                )
                self._gate_tables(
                    ctx,
                    log_alpha,
                    history_value,
                    batch_idx,
                    head_idx,
                    slot,
                    base,
                    hist_len,
                    valid_len,
                    lane,
                )
        # gate_tables_ready: warp 2's gate tables to W0's panel and to every math warp's later reads; warps 3..5 arrive
        # at once.
        if cutlass.const_expr(not self.smem_conv):
            if cutlass.const_expr(not self._use_named_barriers()):
                cute.arch.mbarrier_arrive(ctx["gate_tables_ready"])
            else:
                # gate_tables_ready toward W0: named barrier 11 (math arrives, W0 syncs; 160 threads); the math warps'
                # own acquire is barrier 6. racecheck reports read-after-write here on multi-item launches; see NOTE.
                named_barrier_arrive(NBAR_TABLES_TO_W0, 160)
        if cutlass.const_expr(self.state_narrowed):
            # SS's FP16 operand copy of the stored checkpoint for R (non-flush; on flush the fold drain writes it),
            # after the gate tables (and the fused conv), so it overlaps the gram_done wait.
            self._stage_state_operand(ctx, flush, slot, head_idx, tid % 128, phase)
        # gram_done: the new Gram is complete. gram_done(j) is acquired before any TMEM-A write (the D upload overlaps
        # A's cols 32..63) and as the ABA guard of the non-flush gram_a_ready second-completion wait below
        # (gram_done(j) follows gram_a_ready's first completion of item j in W1's order).
        cute.arch.mbarrier_wait(ctx["gram_done"], phase)
        if cutlass.const_expr(not self.smem_conv):
            if cutlass.const_expr(not self._use_named_barriers()):
                cute.arch.mbarrier_wait(ctx["gate_tables_ready"], phase)
            else:
                # gate_tables_ready among the math warps: named barrier 6 (math syncs, 128 threads); warp 2's table
                # writes precede its arrive in program order.
                named_barrier_sync(NBAR_TABLES_TO_MATH, 128)
        if not flush:
            # Second gram_a_ready completion of this non-flush item: the history Gram is complete, which also frees
            # TMEM A.
            cute.arch.mbarrier_wait(
                ctx["gram_a_ready"], self._flush_parity(flush_phase, cursor) ^ 1
            )
            U.fence_after_sync()
            cute.arch.mbarrier_wait(ctx["u_full"], phase)
            U.fence_after_sync()
            self._build_d(tiled_mma_h, tmem_base, tid % 128, ctx["sOldU"], sHistWeight, 32, True)
            if warp_idx == self.hist_gram_warp:
                self._store_history_gram(tiled_mma_hist_gram, tmem_base, lane, ctx["sHistGram"])
        else:
            # Flush: the new Gram (gram_done above) is TMEM A's only reader. Kt is the staged FP16 ring rows, acquired
            # by W1 itself before the fold; math does not touch SKT.
            U.fence_after_sync()
            cute.arch.mbarrier_wait(ctx["u_full"], phase)
            U.fence_after_sync()
            self._build_d(
                tiled_mma_h,
                tmem_base,
                tid % 128,
                ctx["sOldU"],
                sHistWeight,
                64,
                False,
                self.fold_split,
            )
        if not flush:
            # Wait for the deferred tcgen05.st of D before d_ready.
            cute.arch.fence_view_async_tmem_store()
        # Publishes the hist_gram_warp's SC (history Gram) shared stores to H's async-proxy reads: the only generic
        # math-warp writes before d_ready that an async-proxy op after it reads (the narrowed SS copy and the fused
        # conv's SX rows carry their own fences), so only that warp on non-flush items fences (the same warp as the
        # shared stores).
        if not flush:
            if warp_idx == self.hist_gram_warp:
                cute.arch.fence_view_async_shared()
        U.fence_before_sync()
        if cutlass.const_expr(not self._use_named_barriers()):
            cute.arch.mbarrier_arrive(ctx["d_ready"])
        else:
            # d_ready: named barrier 5 (math arrives, W1 syncs; 160 threads).
            named_barrier_arrive(NBAR_D_READY, 160)
        if flush:
            shared_sr_noise = Uint32(0)
            if cutlass.const_expr(self.stochastic_rounding):
                seed = Uint32(ctx["seed"][0]) if seed_word is None else seed_word
                if cutlass.const_expr(self.state_dtype == "bfloat16"):
                    # BF16 drops 16 mantissa bits per value: cvt.rs.bf16x2 takes rbits[15:0] / [31:16].
                    shared_sr_noise = seed
                else:
                    # FP16 drops 13 mantissa bits per value: cvt.rs.f16x2 takes rbits[12:0] / [28:16].
                    shared_sr_noise = seed & Uint32(0x1FFF1FFF)
            for half in cutlass.range_constexpr(2):
                cute.arch.mbarrier_wait(
                    ctx["fold_done"][half], self._flush_parity(flush_phase, cursor)
                )
                if cutlass.const_expr(self.state_dtype != "float32"):
                    cute.arch.mbarrier_wait(ctx["state_full"][half], phase)
                U.fence_after_sync()
                folded, tTR_cAcc = self._drain_fold_contig(tiled_mma_fold, tmem_base, tid % 128)
                U.fence_before_sync()
                if cutlass.const_expr(half == 0):
                    # Only F1 waits for the F0 drain (fold_free[0]).
                    if cutlass.const_expr(not self._use_named_barriers()):
                        cute.arch.mbarrier_arrive(ctx["fold_free"][half])
                    else:
                        # fold_free[0]: named barrier 13 (math arrives, 160 threads).
                        named_barrier_arrive(NBAR_FOLD0_FREE, 160)
                if cutlass.const_expr(self.state_narrowed):
                    fold_store = self._write_fold_narrowed(
                        ctx,
                        folded,
                        tTR_cAcc,
                        half,
                        sLastHistGate[0],
                        shared_sr_noise,
                        slot,
                        head_idx,
                    )
                else:
                    self._write_fold_contig(
                        folded,
                        tTR_cAcc,
                        ctx["sState_words"],
                        half,
                        sLastHistGate[0],
                        shared_sr_noise,
                    )
                cute.arch.fence_view_async_shared()
                if cutlass.const_expr(not self._use_named_barriers()):
                    cute.arch.mbarrier_arrive(ctx["store_ready"][half])
                else:
                    # store_ready[half] toward W1: named barrier 14 + half (math arrives, 160 threads).
                    named_barrier_arrive(NBAR_STORE_READY_W1 + half, 160)
                    if cutlass.const_expr(not self.state_narrowed):
                        # store_ready[half] toward W0: named barrier 7 + half (math arrives, 160 threads). The
                        # store_ready mbarriers are used only on the small-batch path. (state_narrowed: W0 stores
                        # nothing.)
                        named_barrier_arrive(NBAR_STORE_READY_W0 + half, 160)
                if cutlass.const_expr(self.state_narrowed):
                    self._store_fold_narrowed(*fold_store)
        norm = None
        if cutlass.const_expr(self.gated_norm_eps is not None):
            # The gated norm's gate / weight words (an in_proj output; the math warps are past their PDL wait), issued
            # here so that their latency hides under the R / H wait, the drains and the solve.
            if cutlass.const_expr(self.gated_norm_impl == "epilogue_smem_rows"):
                norm = (norm_early, Int32(ctx["sHistGram"].iterator.toint()))
            else:
                norm = gated_norm.prefetch(
                    ctx["norm_z"],
                    ctx["norm_w"],
                    batch_idx,
                    head_idx,
                    warp_idx,
                    lane,
                    self.tokens,
                    "z" in self.batch_plan["wide_rows"],
                )
        if cutlass.const_expr(self.small_batch):
            cute.arch.mbarrier_wait(ctx["r_done"][1], phase)
        # Off the small-batch path the math warps wait h_done alone: W1 commits h_done after r_done[1] (tcgen05.commit
        # tracks every earlier tcgen05 op of the thread), so its completion implies R's; W0 still observes every
        # r_done[1] phase.
        cute.arch.mbarrier_wait(ctx["h_done"], phase)
        U.fence_after_sync()
        initial = self._drain(tiled_mma_r, tmem_base, 0, tid % 128, self.drain_cols)
        projection = [initial[i] for i in range(self.drain_cols // 2)]
        if not flush:
            historical = self._drain(tiled_mma_h, tmem_base, 64, tid % 128, self.drain_cols)
            for i in cutlass.range_constexpr(self.drain_cols // 2):
                projection[i] = sLastHistGate[0] * initial[i] + historical[i]
        if cutlass.const_expr(not self._use_named_barriers()):
            cute.arch.mbarrier_arrive(ctx["staging_done"])
            cute.arch.mbarrier_wait(ctx["staging_done"], phase)
        else:
            # staging_done: named barrier 9 (math syncs, 192 threads).
            named_barrier_sync(NBAR_STAGING_DONE, 192)
        # This item's rows; the views keep the tensors' strides.
        diagnostic_rows = ctx["diagnostic_u"][
            self._row("diagnostic_u", ctx["diagnostic_u"], batch_idx), None, head_idx, None, None
        ]
        ring_rows = pool_get(ctx["u_ring"], slot, head_idx, None, None, None)
        output_rows = ctx["out"][self._row("out", ctx["out"], batch_idx), None, head_idx, None]
        if cutlass.const_expr(self.v_addr_form == "solve"):
            # The V views made here from an opaque re-test of flush: from `flush` NVVM 13.4 selects the address once at
            # the item start, or threads the select into a phi across the flush drains, and keeps it live to here.
            flush_late = opaque(hist_len) >= ctx["flush_min"]
            sV = cute.make_tensor(
                cute.make_ptr(
                    Float16,
                    sel(flush_late, ctx["v_addr_flush"], ctx["v_addr_nonflush"], Int32),
                    cute.AddressSpace.smem,
                    assumed_align=128,
                ),
                ctx["v_layout"],
            )
            sV_hi = cute.make_tensor(
                cute.make_ptr(
                    Float16,
                    sel(flush_late, ctx["v_addr_flush"] + 6144, ctx["v_addr_nonflush"], Int32),
                    cute.AddressSpace.smem,
                    assumed_align=128,
                ),
                ctx["v_layout"],
            )
        args = (
            projection,
            ctx["sPanel"],
            sV,
            ctx["sEpilogueScratch"],
            ctx["inverse_ready"],
            phase,
            diagnostic_rows,
            ring_rows,
            output_rows,
            valid_len,
            warp_idx,
            lane,
        )
        tables = {
            "sTargetGate": sTargetGate,
            "sOutRowOffset": sOutRowOffset,
            "sV_hi": sV_hi,
            "norm": norm,
        }
        if cutlass.const_expr(self.short_one_copy):
            # One copy for every valid_len (the rows of tokens >= valid_len are +0 in SMEM; only the stores see it).
            self._solve_output(*args, True, masked_stores=True, **tables)
        else:
            # An unmasked copy for full windows, the masked one otherwise.
            if valid_len == self.tokens:
                self._solve_output(*args, True, **tables)
            else:
                self._solve_output(*args, False, **tables)
        if cutlass.const_expr(
            self.gated_norm_eps is not None and self.gated_norm_impl == "epilogue_smem_rows"
        ):
            gated_norm.norm_smem_rows(
                norm[0],
                norm[1],
                output_rows,
                valid_len,
                warp_idx,
                lane,
                self.tokens,
                self.gated_norm_eps,
                self.zero_inactive_out,
            )
        # The g-ring append is done by W0 (_w0_item).

    @cute.jit
    def _gate_inputs(
        self,
        ctx,
        batch_idx,
        head_idx,
        slot,
        base,
        hist_len,
        valid_len,
        lane,
        gate_a=None,
        prefetched=None,
    ):
        """Math warp 2 (W0 when w0_tables): lane t's log_alpha (t < valid_len) and history g value (t < P). gate_a: the
        lane's a logit (raw_gates) or log_alpha, already loaded. prefetched: (A_log, dt_bias, history g value), loaded
        by the caller with gate_a."""
        log_alpha = Float32(0.0)
        if lane < valid_len:
            if cutlass.const_expr(prefetched is not None and self.raw_gates):
                log_alpha = gate_log_alpha(gate_a, prefetched[0], prefetched[1], self.g_clamp)
            elif cutlass.const_expr(gate_a is not None and self.raw_gates):
                log_alpha = gate_log_alpha(
                    gate_a,
                    ctx["gate_params"][0, head_idx],
                    ctx["gate_params"][1, head_idx],
                    self.g_clamp,
                )
            elif cutlass.const_expr(gate_a is not None):
                log_alpha = gate_a
            elif cutlass.const_expr(self.raw_gates):
                # log_alpha = -exp(A_log) softplus(a + dt_bias) from the in_proj logit
                log_alpha = gate_log_alpha(
                    ctx["gate_logits"][
                        self._row(
                            "gate_logits", ctx["gate_logits"], batch_idx * self.tokens + lane
                        ),
                        3 * self.heads + head_idx,
                    ],
                    ctx["gate_params"][0, head_idx],
                    ctx["gate_params"][1, head_idx],
                    self.g_clamp,
                )
            else:
                log_alpha = ctx["log_alpha"][batch_idx, lane, head_idx]
        if cutlass.const_expr(prefetched is not None):
            return log_alpha, prefetched[2]
        history_g = pool_get(ctx["g_ring"], slot, head_idx, None)
        history_value = Float32(0.0)
        if lane < hist_len:
            entry = base + lane
            if cutlass.const_expr(not self.banked):
                entry = sel(entry < self.ring_slots, entry, entry - self.ring_slots, Int32)
            history_value = history_g[entry]
        return log_alpha, history_value

    @cute.jit
    def _gate_tables(
        self,
        ctx,
        log_alpha,
        history_value,
        batch_idx,
        head_idx,
        slot,
        base,
        hist_len,
        valid_len,
        lane,
    ):
        """Math warp 2 (W0 when w0_tables): sLastHistGate ([exp(g_last), g_last]), the 48 history weights, the
        cumulative gates and their exps, the per-target gate (sTargetGate) and epilogue rows (sOutRowOffset), and the
        causal token-pair decay table sDecay."""
        sCumLogGate = ctx["sCumLogGate"]
        sGateExp = ctx["sGateExp"]
        sHistWeight = ctx["sHistWeight"]
        sLastHistGate = ctx["sLastHistGate"]
        sDecay = ctx["sDecay"]
        sTargetGate = ctx["sTargetGate"]
        sOutRowOffset = ctx["sOutRowOffset"]
        final_lane = sel(hist_len > 0, hist_len - 1, 0, Int32)
        g_last = cute.arch.shuffle_sync(history_value, final_lane)
        if lane == 0:
            sLastHistGate[0] = cute.math.exp(  # pyrefly: ignore[missing-attribute]
                g_last, fastmath=True
            )
            sLastHistGate[1] = g_last
        # [W48-WRITTEN]: all 48 weights are written every item on both paths (lanes >= hist_len write +0.0). _build_d's
        # unpredicated D upload multiplies weights[entry >= 3P] by the zero-filled UW rows; a stale or uninitialized
        # weight there could be NaN / Inf. Do not narrow this.
        history_lanes = 16
        if lane < history_lanes:
            weight = Float32(0.0)
            if lane < hist_len:
                weight = cute.math.exp(  # pyrefly: ignore[missing-attribute]
                    g_last - history_value, fastmath=True
                )
            for update in cutlass.range_constexpr(3):
                sHistWeight[3 * lane + update] = weight
        cumulative = Float32(0.0)
        owned_prefix = Float32(0.0)
        for token in cutlass.range_constexpr(self.tokens):
            token_log_alpha = cute.arch.shuffle_sync(log_alpha, token)
            if token < valid_len:
                cumulative += token_log_alpha
            owned_prefix = sel(lane == token, cumulative, owned_prefix, Float32)
        if cutlass.const_expr(self.tokens < 8):
            # Lanes T..7 (tokens that do not exist) carry the final prefix, as an 8-token loop with log_alpha = 0 past
            # valid would leave them: every decay toward such a target is then exp(<= 0), finite, and its zero Gram rows
            # give exact-zero coefficients (exp(prefix_t - prefix_s) could otherwise overflow FP32).
            owned_prefix = sel(lane >= self.tokens, cumulative, owned_prefix, Float32)
        # One exp per lane; lanes < 8 are stored.
        gate_exp_lane = cute.math.exp(  # pyrefly: ignore[missing-attribute]
            owned_prefix, fastmath=True
        )
        if lane < 8:
            sCumLogGate[lane] = owned_prefix
            sGateExp[lane] = gate_exp_lane
        # sTargetGate[c] = the gate exp of target c's token: c // 3 for U targets (c < query_row), c - query_row for
        # queries.
        query_row = self.query_row
        if cutlass.const_expr(query_row < 24):
            # Compact panel: query targets 3T.. (targets past 3T + 7 clamp to token 7).
            lane_target_token = sel(
                lane < query_row,
                lane // 3,
                sel(lane - query_row < 8, lane - query_row, 7, Int32),
                Int32,
            )
        else:
            lane_target_token = sel(lane < 24, lane // 3, lane - 24, Int32)
        sTargetGate[lane] = cute.arch.shuffle_sync(gate_exp_lane, lane_target_token)
        # Per-target destination row (elements) for the epilogue: the U-ring row for U targets, the out row for
        # queries.
        if cutlass.const_expr(self.banked):
            epi_slot = self._append_slot0(base, hist_len, ctx["flush_min"]) + lane_target_token
        else:
            epi_slot = (base + hist_len) % self.ring_slots + lane_target_token
            epi_slot = sel(epi_slot < self.ring_slots, epi_slot, epi_slot - self.ring_slots, Int32)
        epi_ring = pool_get(ctx["u_ring"], slot, head_idx, None, None, None)
        epi_out = ctx["out"][batch_idx, None, head_idx, None]
        sOutRowOffset[lane] = sel(
            lane < query_row,
            Int32(cute.crd2idx((epi_slot, lane - 3 * lane_target_token, 0), epi_ring.layout)),
            Int32(cute.crd2idx((lane_target_token, 0), epi_out.layout)),
            Int32,
        )
        # Token-pair decays sDecay for W0's panel.
        target_token = lane % 8
        target_prefix = cute.arch.shuffle_sync(owned_prefix, target_token)
        for pair_tile in cutlass.range_constexpr(2):
            source_token = lane // 8 + 4 * pair_tile
            source_prefix = cute.arch.shuffle_sync(owned_prefix, source_token)
            # decay = exp(prefix_t - prefix_s), stored negated (U targets) and plain (queries), each masked to the
            # causal entries s_tok <= t_tok with +0 (the solve's query mask; the U targets' unread upper blocks).
            decay = cute.math.exp(  # pyrefly: ignore[missing-attribute]
                target_prefix - source_prefix, fastmath=True
            )
            causal = source_token <= target_token
            sDecay[source_token, (target_token, 0)] = sel(causal, -decay, Float32(0.0), Float32)
            sDecay[source_token, (target_token, 1)] = sel(causal, decay, Float32(0.0), Float32)

    # ------------------------------------------------------------------------------------------- prologue helpers
    def _make_tiled_mmas(self):
        """The five tcgen05 tiled MMAs (FP16 operands, FP32 accumulate): tiled_mma_r (R = S x X, A from SMEM) and
        tiled_mma_h (H, A from TMEM), both N = drain_cols; tiled_mma_fold (the checkpoint fold, B MN-major);
        tiled_mma_hist_gram (history Gram M128 N32); tiled_mma_new_gram (new Gram M128, N = gram_sources)."""
        tiled_mma_r = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                Float16,
                Float32,
                (64, self.drain_cols),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        tiled_mma_h = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                Float16,
                Float32,
                (64, self.drain_cols),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.TMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        tiled_mma_fold = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                Float16,
                Float32,
                (64, 64),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.TMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            )
        )
        # M128 N32: the accumulator layout for the Gram-C drain and _store_history_gram; the history Gram MMA itself
        # uses an N24 handle in _w1_item.
        tiled_mma_hist_gram = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                Float16,
                Float32,
                (128, 32),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.TMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        tiled_mma_new_gram = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                Float16,
                Float32,
                (128, self.gram_sources),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.TMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        return tiled_mma_r, tiled_mma_h, tiled_mma_fold, tiled_mma_hist_gram, tiled_mma_new_gram

    def _smem_plan(self):
        """Allocate the CTA's shared memory (one item in flight; about 54 KB, before the buffers the fused kernel
        appends, which bring it to about 56 KB) and return every buffer, view and mbarrier by name. Returns the
        allocator too, so a kernel can append its own buffers after these."""
        smem = utils.SmemAllocator()
        state_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, (64, 2)), stride=(64, (1, 4096)))
        )
        x_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, (64, 2)), stride=(64, (1, 2048)))
        )
        c_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((32, 64), stride=(64, 1))
        )
        # SS: the FP16 checkpoint state [64 values, 128 keys] (two 64-key halves).
        sState = smem.allocate_tensor(
            Float16, state_layout.outer, byte_alignment=1024, swizzle=state_layout.inner
        )
        # Preserve the byte-unit pointer swizzle when viewing packed FP16 pairs.
        sState_words = cute.make_tensor(
            cute.recast_ptr(sState.iterator, dtype=Uint32, swizzle_=state_layout.inner),
            cute.recast_layout(32, 16, sState.layout),
        )
        # SX: the item's FP16 operands, K window rows 3t + u and Q rows from query_row (24, or 3T on the compact
        # panel).
        sX = smem.allocate_tensor(
            Float16, x_layout.outer, byte_alignment=1024, swizzle=x_layout.inner
        )
        # SC: the FP16 history Gram (H's B operand).
        sHistGram = smem.allocate_tensor(
            Float16, c_layout.outer, byte_alignment=1024, swizzle=c_layout.inner
        )
        # SKT: the staged old-K ring rows (the history Gram's B and the fold's Kt), pointer-swizzled.
        kt_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((64, (64, 2)), stride=(64, (1, 4096)))
        )
        sKt = smem.allocate_tensor(
            cutlass.Uint16, kt_layout.outer, byte_alignment=1024, swizzle=kt_layout.inner
        )
        sKt_rows = cute.make_tensor(
            cute.recast_ptr(sKt.iterator, swizzle_=None, dtype=Float16),
            cute.make_composed_layout(
                cute.make_swizzle(
                    kt_layout.inner.num_bits,
                    kt_layout.inner.num_base - 1,
                    kt_layout.inner.num_shift,
                ),
                0,
                sKt.layout,
            ),
        )
        # SX as (row, key) with SX's element swizzle: 32 rows per 64-key half (half stride 2048 elements), so the
        # linear composition uses stride (1, 32) over sX.layout.
        sX_elem_layout = cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0, sX.layout)
        sX_rows_layout = cute.composition(
            sX_elem_layout, cute.make_layout((32, 128), stride=(1, 32))
        )
        sX_rows = cute.make_tensor(
            cute.recast_ptr(sX.iterator, swizzle_=None, dtype=Float16), sX_rows_layout
        )
        # UW: the staged old U rows (D's operand); bytes 4096.. double as the solve's epilogue scratch.
        sUW = smem.allocate_tensor(cutlass.Uint16, cute.make_layout(48 * 64), byte_alignment=1024)
        old_u_layout = cute.make_layout((64, ((2, 2, 4), 3)), stride=(1, ((64, 512, 128), 1024)))
        sOldU = cute.make_tensor(
            cute.recast_ptr(sUW.iterator, dtype=Float16, swizzle_=cute.make_swizzle(3, 4, 3)),
            cute.composition(old_u_layout, cute.make_layout((64, 48), stride=(1, 64))),
        )
        # One FP16 coefficient / inverse panel in the MMA's B-operand layout. sPanel[t, s] (target t = 0..31 = the MMA's
        # N, source s = 0..23 = its K; 48 B rows, so the 8 row addresses of an ldmatrix phase and of a quarter-warp
        # 128-bit shared store cover all 32 banks once). Row t: source blocks below t's block hold -coef (U targets t <
        # query_row); block t // 8 holds the beta-scaled diagonal inverse row (U targets); query rows (t >= query_row)
        # hold coef masked to s_tok <= q_tok in all three blocks. Blocks above t's block are written (masked +-0) and
        # never read.
        # Written by W0 (generic proxy) before inverse_ready, read by the math solve after it, rewritten only after
        # the per-item retire.
        sPanel = smem.allocate_tensor(
            Float16, cute.make_layout((32, 24), stride=(24, 1)), byte_alignment=128
        )
        v_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 3, 3), 0, cute.make_layout((24, 64), stride=(64, 1))
        )
        # Non-flush V home: SKT from row 32 (non-flush old K uses rows 0..31), a disjoint 4 KB hole for the 3 KB of V.
        v_home_nonflush = cute.domain_offset((32, (0, 0)), sKt)
        v_addr_nonflush = cute.recast_ptr(v_home_nonflush.iterator, swizzle_=None).toint()
        # Flush V home: SKT rows 48..63, which the K = 48 fold never reads. V's 1 KB row blocks (8 rows each): block
        # 0 -> half 0 rows 48..55 (+6144 B), block 1 -> half 0 rows 56..63 (+7168 B), block 2 -> half 1 rows 48..55
        # (+14336 B = its contiguous position + 6144 B). Every block base is 1024-B aligned, so the Sw<3,3,3>
        # (element) / Sw<3,4,3> (byte) phase of each V row is the contiguous layout's.
        v_home_flush = cute.domain_offset((48, (0, 0)), sKt)
        v_addr_flush = cute.recast_ptr(v_home_flush.iterator, swizzle_=None).toint()
        sEpilogueScratch = cute.make_tensor(
            cute.recast_ptr(sUW.iterator + 2048, dtype=Float16), cute.make_layout(1024)
        )
        sCumLogGate = smem.allocate_tensor(Float32, cute.make_layout(8))
        sGateExp = smem.allocate_tensor(Float32, cute.make_layout(8))
        # _build_d reads the history weights as 16-B quads (128-bit shared loads).
        sHistWeight = smem.allocate_tensor(Float32, cute.make_layout(48), byte_alignment=16)
        # [exp(g_last), g_last]: the last history entry's cumulative log decay.
        sLastHistGate = smem.allocate_tensor(Float32, cute.make_layout(2))
        # The signed / causally masked token-pair decay tables, sDecay[s_tok, (t_tok, query)]:
        # query = 0: (s <= t) ? -gamma_st : +0 (U targets); query = 1: (s <= t) ? +gamma_st : +0 (query targets).
        # The query table starts 72 words in: the builder warp's per-table stores (4 rows x 8) and W0's per-lane loads
        # (8 U words + 8 query words of one row) are both bank-conflict-free. Same lifetime as sGateExp.
        sDecay = smem.allocate_tensor(
            Float32, cute.make_layout((8, (8, 2)), stride=(8, (1, 72))), byte_alignment=16
        )
        state_full = [smem.allocate_array(Int64, 1) for _ in range(2)]
        store_ready = [smem.allocate_array(Int64, 1) for _ in range(2)]
        r_done = [smem.allocate_array(Int64, 1) for _ in range(2)]
        fold_done = [smem.allocate_array(Int64, 1) for _ in range(2)]
        # Unused mbarriers: r_done[0] and math_done are allocated and never initialized or used. fold_free[1] is
        # state_ready for BF16 / FP32 states and unused for FP16. u_retired is initialized on every path but used only
        # by the fused kernel. They stay allocated, so the later buffers keep the SMEM offsets the kernels were tuned
        # with.
        fold_free = [smem.allocate_array(Int64, 1) for _ in range(2)]
        u_full = smem.allocate_array(Int64, 1)
        x_full = smem.allocate_array(Int64, 1)
        old_k_ready = smem.allocate_array(Int64, 1)
        gram_done = smem.allocate_array(Int64, 1)
        gram_a_ready = smem.allocate_array(Int64, 1)
        staging_done = smem.allocate_array(Int64, 1)
        # gate_tables_ready: the gate tables -> W0 and the math warps. Built by math warp 2, or by W0 in the fused
        # kernel with w0_tables (its default). Completes once per item.
        gate_tables_ready = smem.allocate_array(Int64, 1)
        inverse_ready = smem.allocate_array(Int64, 1)
        d_ready = smem.allocate_array(Int64, 1)
        u_retired = smem.allocate_array(Int64, 1)
        h_done = smem.allocate_array(Int64, 1)
        math_done = smem.allocate_array(Int64, 1)
        item_retire = smem.allocate_array(Int64, 1)
        # W0 drained Gram C (TMEM cols 64..95 free for H / F0). Completes once per item.
        gram_c_free = smem.allocate_array(Int64, 1)
        tmem_holding_buf = smem.allocate(Int32, 4)
        # Item metadata mailbox, double buffered by item parity: words 0..4 = (slot, P, base, valid_len, opaque zero),
        # 5 = the CLC next item, 6.. = the kernel's mailbox_words.
        sMailbox = smem.allocate_tensor(
            Int32, cute.make_layout((8, 2), stride=(1, 8)), byte_alignment=16
        )
        # Per-target tables, written with the other gate tables (warp 2, or W0 with w0_tables). They live exactly as
        # long as sGateExp (written before the gate_tables_ready arrive, read after every math warp's wait, rewritten
        # only after the per-item retire).
        sTargetGate = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=16)
        sOutRowOffset = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
        # CLC: the 16 B try_cancel response and its mbarrier (W0 only). Allocated on every path.
        clc_resp = smem.allocate_array(Int32, 4, byte_alignment=16)
        clc_mbar = smem.allocate_array(Int64, 1)
        extra = {}
        if self.state_narrowed:
            # state_ready: SS holds the FP16 operand copy (128 math arrivals per item); the otherwise unused
            # fold_free[1] mbarrier, so every buffer keeps its offset and size.
            extra["state_ready"] = fold_free[1]
        # sState_tma: SS as the checkpoint TMAs' SMEM side (bfloat16: BF16 elements).
        extra["sState_tma"] = sState
        if self.state_dtype == "bfloat16":
            extra["sState_tma"] = cute.make_tensor(
                cute.recast_ptr(sState.iterator, dtype=cutlass.BFloat16), sState.layout
            )
        return dict(
            extra,
            smem=smem,
            state_layout=state_layout,
            x_layout=x_layout,
            sState=sState,
            sState_words=sState_words,
            sX=sX,
            sHistGram=sHistGram,
            sKt=sKt,
            sKt_rows=sKt_rows,
            sX_rows=sX_rows,
            sX_rows_layout=sX_rows_layout,
            sOldU=sOldU,
            sPanel=sPanel,
            v_layout=v_layout,
            v_addr_nonflush=v_addr_nonflush,
            v_addr_flush=v_addr_flush,
            sEpilogueScratch=sEpilogueScratch,
            sCumLogGate=sCumLogGate,
            sGateExp=sGateExp,
            sHistWeight=sHistWeight,
            sLastHistGate=sLastHistGate,
            sDecay=sDecay,
            state_full=state_full,
            store_ready=store_ready,
            r_done=r_done,
            fold_done=fold_done,
            fold_free=fold_free,
            u_full=u_full,
            x_full=x_full,
            old_k_ready=old_k_ready,
            gram_done=gram_done,
            gram_a_ready=gram_a_ready,
            staging_done=staging_done,
            gate_tables_ready=gate_tables_ready,
            inverse_ready=inverse_ready,
            d_ready=d_ready,
            u_retired=u_retired,
            h_done=h_done,
            math_done=math_done,
            item_retire=item_retire,
            gram_c_free=gram_c_free,
            tmem_holding_buf=tmem_holding_buf,
            sMailbox=sMailbox,
            sTargetGate=sTargetGate,
            sOutRowOffset=sOutRowOffset,
            clc_resp=clc_resp,
            clc_mbar=clc_mbar,
        )

    def _init_barriers(self, smem_plan, x_full_arrivals: int, use_clc: bool):
        """mbarrier_init of every item barrier in smem_plan (call inside elect_one; the caller adds its own and the
        fence). x_full_arrivals: x_full's arrivals per item (both kernels pass 32, the W0 lanes that issue the X
        loads). use_clc: the CLC response barrier is used."""
        cute.arch.mbarrier_init(smem_plan["state_full"][0], 1)
        cute.arch.mbarrier_init(smem_plan["state_full"][1], 1)
        cute.arch.mbarrier_init(smem_plan["r_done"][1], 1)
        cute.arch.mbarrier_init(smem_plan["fold_done"][0], 1)
        cute.arch.mbarrier_init(smem_plan["fold_done"][1], 1)
        cute.arch.mbarrier_init(smem_plan["u_full"], 32)
        cute.arch.mbarrier_init(smem_plan["x_full"], x_full_arrivals)
        cute.arch.mbarrier_init(smem_plan["old_k_ready"], 32)
        cute.arch.mbarrier_init(smem_plan["gram_done"], 1)
        cute.arch.mbarrier_init(smem_plan["gram_a_ready"], 1)
        cute.arch.mbarrier_init(smem_plan["staging_done"], 192)
        # gate_tables_ready: 128 math arrivals, or 32 with smem_conv (W0's lanes, or warp 2's when not w0_tables).
        cute.arch.mbarrier_init(smem_plan["gate_tables_ready"], 32 if self.smem_conv else 128)
        cute.arch.mbarrier_init(smem_plan["gram_c_free"], 32)
        cute.arch.mbarrier_init(smem_plan["inverse_ready"], 32)
        cute.arch.mbarrier_init(smem_plan["h_done"], 1)
        cute.arch.mbarrier_init(smem_plan["store_ready"][0], 128)
        cute.arch.mbarrier_init(smem_plan["store_ready"][1], 128)
        cute.arch.mbarrier_init(smem_plan["fold_free"][0], 128)
        cute.arch.mbarrier_init(smem_plan["d_ready"], 128)
        # u_retired (used only with smem_conv): W1's 32 lanes have read the V weights from sPanel.
        cute.arch.mbarrier_init(smem_plan["u_retired"], 32 if self.smem_conv else 128)
        cute.arch.mbarrier_init(smem_plan["item_retire"], 192)
        if self.state_narrowed:
            cute.arch.mbarrier_init(smem_plan["state_ready"], 128)
        if use_clc:
            # one arrival (W0 lane 0's expect_tx) + 16 tx bytes per query
            cute.arch.mbarrier_init(smem_plan["clc_mbar"], 1)
