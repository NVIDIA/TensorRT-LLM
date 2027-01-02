# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode MoE engine for FP8 block-scale experts on tcgen05 tensor cores: GLM-5.3-Flash at moe_tp4 (H 4096, I 512,
288 routed experts, top-8, one shared expert) for up to 128 rows in one persistent launch.

The engine is ``moe_bf16_engine``'s design (``moe_persistent_engine`` schedules it) for e4m3 weights with FP32
128 x 128 block scales and e4m3 rows with FP32 1 x 128 scales:

* **Prologue.** CTA ``r`` routes row ``r`` (scores ``0.5 tanh(0.5 x) + 0.5`` in FP32, keys ``score + bias``, top-8
  with ties to the lower expert, weights the unbiased scores normalized over the eight times ``scaling``) and
  quantizes it 1 x 128 to e4m3 as ``fp8_quantize_1x128`` does, into the workspace. Every CTA then waits for every
  row and derives the same tables: segments of at most ``N_TOK`` rows of one expert, the shared expert's first, then
  the routed experts in ascending order, each a token-ordered run of permuted rows. With at most
  ``LOCAL_ROUTE_ROWS`` rows every CTA routes every row itself (one warp each, into shared memory), so the tables wait
  for no other CTA; only the reads of the quantized rows do. Before the grid-dependency wait only weights are read:
  the CTAs whose first unit is one of the shared expert's FC1 tiles start streaming it, and the grid prefetches
  the shared expert into L2. After the wait a free warp per CTA prefetches routed FC1 weights while the tables
  are being built.
* **Units.** Swap-AB: 128 weight rows on the UMMA M side, a segment's rows on N. An FC1 unit is 64 up rows and their
  64 gate rows (interleaved by eight in shared memory, so a TMEM lane's gate partner is lane ``^ 8``) over all of H;
  an FC2 unit is 128 rows of the down projection over I. FC1 units go round robin over the CTAs, FC2 units are tickets
  gated by their segment's FC1 counter (``moe_persistent_engine``). One TMA ring of 128 x 128 weight blocks and the
  matching activation rows; one ``tcgen05.mma.kind::f8f6f4`` group (K 128) per stage into its own TMEM buffer.
* **Promotion.** Each 128-wide K block's accumulator is read back by the unit's epilogue group and added in FP32,
  in K order, times its weight block scale and (FC1) its row's 1 x 128 scale: arbitrary FP32 scales, no UE8M0.
* **Activation.** FC1's epilogue applies the clamped SwiGLU and the routing weight in FP32 and stores the activation
  as ``decode_moe_wide``'s two e4m3 parts (``hi = e4m3(a S)``, ``lo = e4m3(16 (a S - hi))``, ``S`` a power of two);
  FC2 multiplies both parts on the tensor cores (the ``lo`` rows are the MMA's second half of N) and adds
  ``hi + lo / 16``.
* **Combine.** FC2 writes each (row, pick) partial in FP32; once every CTA is done with its units (a grid counter),
  every row is summed in a fixed order (shared expert, then picks 0..7) and rounded to BF16 once. Without the
  combine (``combine=False``) each CTA ends after its last unit and the partials are the result: the decode step's
  fused all-reduce boundary (``ops/comm/mhc_ar_boundary.py``) sums them in that order before its push.

Every result is a function of its own row only (each MMA column and each sum is computed the same way whatever the
other rows are), the order of every sum is fixed, and the scratch (quantized rows, routing, tables are per CTA in
shared memory, activations, partials, counters) is the workspace operand, its counters double-buffered by call
parity. Warps: 0 weight TMA, 1 activation loader, 2 MMA, 3 unit scheduler, 4-11 two epilogue groups taking alternate
units (warp 4 also routes the CTA's row first, warps 5 and 6 quantize it).
"""

from __future__ import annotations

import math
import os
import struct
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.cute_dsl_utils import gmem_ptr
from tensorrt_llm._torch.kernels.blackwell.moe_persistent_engine import (
    CNT_CAP,
    EPI_BAR,
    EPI_GROUPS,
    EPI_WARP0,
    QD,
    THREADS,
    TILE_M,
    PersistentMoeEngine,
    launch,
    ring_smem_bytes,
)
from tensorrt_llm._torch.kernels.blackwell.ptx_helpers import (
    _atom_add_relaxed,
    _bar_sync,
    _cp_async_16,
    _cp_async_arrive_noinc,
    _cp_async_commit,
    _ld_acquire_u32,
    _ld_relaxed_u32,
    _policy_evict_first,
    _policy_evict_last,
    _red_release_add,
    _st_relaxed_u32,
)

HIDDEN = 4096
INTER = 512
NUM_EXPERTS = 288
TOP_K = 8
#: Rows per launch.
MAX_ROWS = 128
#: MMA N of FC1 (rows per segment); FC2's MMA takes the two activation parts as 2 N_TOK columns.
N_TOK = 32
#: K per ring stage: one 128 x 128 weight block (bytes = e4m3 elements).
TILE_K = 128
#: Partials per row: the eight picks, then the shared expert.
SLOTS = TOP_K + 1
SHARED_SLOT = TOP_K
#: Permuted rows: the shared expert's M, then the routed experts' 8 M.
ROWS_CAP = SLOTS * MAX_ROWS
#: Segments per call (the persistent engine's counters per parity).
SEG_CAP = CNT_CAP
#: TMEM accumulator buffers per epilogue group (default), each 2 N_TOK FP32 columns.
NBG = 4
BUF_COLS = 2 * N_TOK
A_STAGE = TILE_M * TILE_K
B_STAGE = 2 * N_TOK * TILE_K
#: Each prefetching lane issues one 16 KiB bulk request.
PREFETCH_BYTES = 16 * 1024
SHARED_PREFETCH_LANES = 4
ROUTED_PREFETCH_LANES = 8
ROUTED_PREFETCH_ROWS = 8
ROUTED_PREFETCH_CTAS = (2 * INTER * HIDDEN) // (ROUTED_PREFETCH_LANES * PREFETCH_BYTES)
#: Largest finite e4m3 magnitude; the activation's power-of-two scale keeps limit^2 max(1, scaling) within it.
E4M3_MAX = 448.0
#: fp8_quantize_1x128's amax floor, bf16(1e-10), as FP32 bits.
AMAX_FLOOR_BITS = 0x2EDC0000
#: Up to this many rows every CTA routes every row itself (warps 1-4 and 7-11, one row each, into shared memory):
#: the tables then wait for no other CTA, only the reads of the quantized rows do.
LOCAL_ROUTE_ROWS = 9
#: Column groups a thread of the combine loads at once (3 x 148 CTAs x 384 threads cover 128 rows).
COMBINE_UNROLL = 3
#: SMs every launch leaves out of its grid. The NCCL kernels of the executor's CUDA object collectives (the request
#: broadcast and the object all-gathers, at most four CTAs on a side stream) can hold that many SMs while they wait for
#: another rank, and this grid's CTAs wait on each other, so all of them must fit on the SMs left over.
OBJECT_COLLECTIVE_SMS = 4
# Named barriers (0 is the CTA barrier; EPI_BAR + group the epilogue groups').
BUILD_BAR = EPI_BAR + EPI_GROUPS
ROUTE_BAR = BUILD_BAR + 1
BUILD_THREADS = THREADS - 32  # warps 1-11
EXPERT_WORDS = MAX_ROWS // 32  # token mask words per expert
# Shared-memory floats of one epilogue group's per-unit scales: the rows' 1 x 128 scales [32 K blocks][N_TOK], then
# the weight block scales [up / gate][32 K blocks].
GSC_FLOATS = (HIDDEN // TILE_K) * N_TOK + 2 * (HIDDEN // TILE_K)

#: The depth-4 max tree over nine keys (pairs (i, j): i keeps the larger, ties to i, the lower index).
_TREE9 = [(i, i + st) for st in (1, 2, 4, 8) for i in range(0, 9 - st, 2 * st)]

# ---- workspace layout (bytes) ----
# moe_persistent_engine.new_state: gen, done, ticket pools, counters [2][CNT_CAP]
_STATE_WORDS = 16 + 2 * CNT_CAP
WS_STATE = 0
WS_ROUTE_CNT = 4352  # [2] rows routed and quantized, by parity, 128 B apart
WS_DONE_CNT = 4608  # [2] CTAs done with their units, by parity
WS_IDS = 8192  # [MAX_ROWS][TOP_K] int32
WS_WTS = WS_IDS + MAX_ROWS * TOP_K * 4  # [MAX_ROWS][TOP_K] fp32 routing weights (times scaling)
WS_XS = WS_WTS + MAX_ROWS * TOP_K * 4  # [MAX_ROWS][H / 128] fp32 row scales
WS_XQ = WS_XS + MAX_ROWS * (HIDDEN // TILE_K) * 4  # [MAX_ROWS][H] e4m3 rows
WS_ACT = WS_XQ + MAX_ROWS * HIDDEN  # [ROWS_CAP][2][I] e4m3 activation parts (hi, lo)
WS_PART = WS_ACT + ROWS_CAP * 2 * INTER  # [MAX_ROWS * SLOTS][H] fp32 partials
# [1024 CTAs][32] int32 (debug builds only): 8 progress marks, then 12 globaltimer stamps (int64)
WS_DBG = WS_PART + ROWS_CAP * HIDDEN * 4
DBG_WORDS = 32
WORKSPACE_BYTES = WS_DBG + 1024 * DBG_WORDS * 4
assert (
    _STATE_WORDS * 4 <= WS_ROUTE_CNT
    and WS_XQ % 128 == 0
    and WS_ACT % 128 == 0
    and WS_PART % 128 == 0
)

__all__ = [
    "MAX_ROWS",
    "MoeFp8DecodeEngine",
    "WORKSPACE_BYTES",
    "activation_scale",
    "fp8_decode_engine",
    "new_workspace",
    "precompile",
]


def activation_scale(limit: float, scaling: float) -> float:
    """The power of 2 the activation is scaled by before its two-part e4m3 rounding (decode_moe_wide's)."""
    _, exponent = math.frexp(E4M3_MAX / (limit * limit * max(1.0, scaling)))
    return 2.0 ** (exponent - 1)


def new_workspace(device: torch.device) -> torch.Tensor:
    """A zeroed workspace: the call state and counters (by call parity), the routed and quantized rows, the FC1 ->
    FC2 activations and the FC2 partials. Allocate it before CUDA graph capture; calls that share one must be
    stream-ordered.
    """
    return torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device)


# ----------------------------------------------------------------------------------------------------------------
# PTX helpers
# ----------------------------------------------------------------------------------------------------------------
def _f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _ld_cg_s32(addr):
    return cute.arch.inline_ptx(
        "ld.global.cg.s32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[addr]
    )


def _ld_cg_f32(addr):
    return cute.arch.inline_ptx(
        "ld.global.cg.f32 {$w0}, [{$r0}];", write_only_types=[Float32], read_only_args=[addr]
    )


def _ld_f32(addr):
    return cute.arch.inline_ptx(
        "ld.global.f32 {$w0}, [{$r0}];", write_only_types=[Float32], read_only_args=[addr]
    )


def _ld_nc_f32(addr):
    return cute.arch.inline_ptx(
        "ld.global.nc.f32 {$w0}, [{$r0}];", write_only_types=[Float32], read_only_args=[addr]
    )


def _ld_v4_b32(addr):
    return cute.arch.inline_ptx(
        "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32] * 4,
        read_only_args=[addr],
    )


def _ld_nc_v4_f32(addr):
    return cute.arch.inline_ptx(
        "ld.global.nc.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[addr],
    )


def _ld_cg_v4_f32(addr):
    return cute.arch.inline_ptx(
        "ld.global.cg.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[addr],
    )


def _st_b32(addr, v):
    cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


def _st_f32(addr, v):
    cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


def _st_f32_hint(addr, v, pol):
    cute.arch.inline_ptx(
        "st.global.L2::cache_hint.f32 [{$r0}], {$r1}, {$r2};", read_only_args=[addr, v, pol]
    )


def _st_u8(addr, v):
    cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.u16.u32 t, {$r1}; st.global.u8 [{$r0}], t; }",
        read_only_args=[addr, v],
    )


def _st_bf16(addr, v):
    cute.arch.inline_ptx(
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, {$r1}; st.global.b16 [{$r0}], h; }",
        read_only_args=[addr, v],
    )


def _st_v4_b32(addr, a, b, c, d):
    cute.arch.inline_ptx(
        "st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, a, b, c, d],
    )


def _st_v2_b32(addr, a, b):
    cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


def _ld_shared_s32(addr):
    return cute.arch.inline_ptx(
        "ld.shared.s32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[addr]
    )


def _ld_shared_f32(addr):
    return cute.arch.inline_ptx(
        "ld.shared.f32 {$w0}, [{$r0}];", write_only_types=[Float32], read_only_args=[addr]
    )


def _ld_shared_v4_f32(addr):
    return cute.arch.inline_ptx(
        "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[addr],
    )


def _st_shared_s32(addr, v):
    cute.arch.inline_ptx("st.shared.s32 [{$r0}], {$r1};", read_only_args=[addr, v])


def _st_shared_f32(addr, v):
    cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


def _red_or_shared(addr, v):
    cute.arch.inline_ptx("red.shared.or.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


def _cp_async_4(dst, src):
    cute.arch.inline_ptx(
        "cp.async.ca.shared.global [{$r0}], [{$r1}], 4;", read_only_args=[dst, src]
    )


def _prefetch_l2(addr: Int64) -> None:
    cute.arch.inline_ptx(
        "cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};",
        read_only_args=[addr, Int32(PREFETCH_BYTES)],
    )


def _nanosleep(ns: int):
    cute.arch.inline_ptx(f"nanosleep.u32 {ns};")


def _fence_acq_rel_gpu():
    cute.arch.inline_ptx("fence.acq_rel.gpu;")


def _popc(x):
    return cute.arch.inline_ptx(
        "popc.b32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x]
    )


def _below(t):
    """``(1 << t) - 1`` (t in [0, 31])."""
    return cute.arch.inline_ptx(
        "{ .reg .b32 a; mov.b32 a, 0xffffffff; shl.b32 a, a, {$r0}; not.b32 {$w0}, a; }",
        write_only_types=[Int32],
        read_only_args=[t],
    )


def _bit(t):
    """``1 << t`` (t in [0, 31])."""
    return cute.arch.inline_ptx(
        "{ .reg .b32 one; mov.b32 one, 1; shl.b32 {$w0}, one, {$r0}; }",
        write_only_types=[Int32],
        read_only_args=[t],
    )


def _ballot(p):
    return cute.arch.inline_ptx(
        "{ .reg .pred q; setp.ne.s32 q, {$r0}, 0; vote.sync.ballot.b32 {$w0}, q, 0xffffffff; }",
        write_only_types=[Int32],
        read_only_args=[p],
    )


def _bfind(x):
    """Position of the most significant set bit of x (unsigned)."""
    return cute.arch.inline_ptx(
        "bfind.u32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x]
    )


def _redux_max_u32(x):
    return cute.arch.inline_ptx(
        "redux.sync.max.u32 {$w0}, {$r0}, 0xffffffff;", write_only_types=[Int32], read_only_args=[x]
    )


def _redux_min_u32(x):
    return cute.arch.inline_ptx(
        "redux.sync.min.u32 {$w0}, {$r0}, 0xffffffff;", write_only_types=[Int32], read_only_args=[x]
    )


def _sel_gt_u32(a, b, x, y):
    """``x if a > b else y`` (unsigned compare)."""
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.gt.u32 p, {$r0}, {$r1}; selp.b32 {$w0}, {$r2}, {$r3}, p; }",
        write_only_types=[Int32],
        read_only_args=[a, b, x, y],
    )


def _sel_gt_u32_f(a, b, x, y):
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.gt.u32 p, {$r0}, {$r1}; selp.f32 {$w0}, {$r2}, {$r3}, p; }",
        write_only_types=[Float32],
        read_only_args=[a, b, x, y],
    )


def _sel_ne(c, x, y):
    """``x if c != 0 else y``."""
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.ne.s32 p, {$r0}, 0; selp.b32 {$w0}, {$r1}, {$r2}, p; }",
        write_only_types=[Int32],
        read_only_args=[c, x, y],
    )


def _sel_eq(a, b, x, y):
    """``x if a == b else y``."""
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.eq.s32 p, {$r0}, {$r1}; selp.b32 {$w0}, {$r2}, {$r3}, p; }",
        write_only_types=[Int32],
        read_only_args=[a, b, x, y],
    )


def _sel_eq_f(a, b, x, y):
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.eq.s32 p, {$r0}, {$r1}; selp.f32 {$w0}, {$r2}, {$r3}, p; }",
        write_only_types=[Float32],
        read_only_args=[a, b, x, y],
    )


def _sel_ne_f(c, x, y):
    return cute.arch.inline_ptx(
        "{ .reg .pred p; setp.ne.s32 p, {$r0}, 0; selp.f32 {$w0}, {$r1}, {$r2}, p; }",
        write_only_types=[Float32],
        read_only_args=[c, x, y],
    )


def _f2ord(f):
    """The order-preserving unsigned key of an FP32 value."""
    return cute.arch.inline_ptx(
        "{ .reg .b32 b, n; .reg .pred p; mov.b32 b, {$r0}; setp.lt.s32 p, b, 0; not.b32 n, b;"
        " or.b32 b, b, 0x80000000; selp.b32 {$w0}, n, b, p; }",
        write_only_types=[Int32],
        read_only_args=[f],
    )


def _fma_rn(a, b, c):
    return cute.arch.inline_ptx(
        "fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};",
        write_only_types=[Float32],
        read_only_args=[a, b, c],
    )


def _mul_rn(a, b):
    return cute.arch.inline_ptx(
        "mul.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b]
    )


def _add_rn(a, b):
    return cute.arch.inline_ptx(
        "add.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b]
    )


def _sub_rn(a, b):
    return cute.arch.inline_ptx(
        "sub.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b]
    )


def _div_rn(a, b):
    return cute.arch.inline_ptx(
        "div.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b]
    )


def _min_f(a, b):
    return cute.arch.inline_ptx(
        "min.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b]
    )


def _max_f(a, b):
    return cute.arch.inline_ptx(
        "max.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b]
    )


def _abs_max_bf16x2(acc, w):
    """max(acc, |lo bf16 of w|, |hi bf16 of w|) in FP32 (bf16 -> FP32 is exact)."""
    return cute.arch.inline_ptx(
        "{ .reg .b32 l, h; .reg .f32 fl, fh; shl.b32 l, {$r1}, 16; and.b32 h, {$r1}, 0xffff0000;"
        " mov.b32 fl, l; mov.b32 fh, h; abs.f32 fl, fl; abs.f32 fh, fh; max.f32 fl, fl, fh;"
        " max.f32 {$w0}, {$r0}, fl; }",
        write_only_types=[Float32],
        read_only_args=[acc, w],
    )


def _and_abs_bf16x2(w):
    return cute.arch.inline_ptx(
        "and.b32 {$w0}, {$r0}, 0x7fff7fff;", write_only_types=[Int32], read_only_args=[w]
    )


def _max_u16x2(a, b):
    return cute.arch.inline_ptx(
        "max.u16x2 {$w0}, {$r0}, {$r1};", write_only_types=[Int32], read_only_args=[a, b]
    )


def _max_tree_u16x2(vals: list):
    """The packed u16 maxima of ``vals`` as a pairwise tree (traced, not a device loop)."""
    while len(vals) > 1:
        vals = [_max_u16x2(vals[2 * i], vals[2 * i + 1]) for i in range(len(vals) // 2)]
    return vals[0]


def _bf16_lo_f32(w):
    return cute.arch.inline_ptx(
        "{ .reg .b32 t; shl.b32 t, {$r0}, 16; mov.b32 {$w0}, t; }",
        write_only_types=[Float32],
        read_only_args=[w],
    )


def _bf16_hi_f32(w):
    return cute.arch.inline_ptx(
        "{ .reg .b32 t; and.b32 t, {$r0}, 0xffff0000; mov.b32 {$w0}, t; }",
        write_only_types=[Float32],
        read_only_args=[w],
    )


def _q_e4m3x4(w0, w1, qs):
    """Four bf16 (two words, element 0 in w0's low half) times qs, each rounded to e4m3 (nearest even, saturating):
    four codes, element 0 in the low byte (fp8_quantize_1x128's arithmetic: x * qs in FP32, then the conversion).
    """
    return cute.arch.inline_ptx(
        "{ .reg .b32 a, b, c, d; .reg .f32 fa, fb, fc, fd; .reg .b16 lo, hi;"
        " shl.b32 a, {$r0}, 16; and.b32 b, {$r0}, 0xffff0000; shl.b32 c, {$r1}, 16; and.b32 d, {$r1}, 0xffff0000;"
        " mov.b32 fa, a; mov.b32 fb, b; mov.b32 fc, c; mov.b32 fd, d;"
        " mul.rn.f32 fa, fa, {$r2}; mul.rn.f32 fb, fb, {$r2}; mul.rn.f32 fc, fc, {$r2}; mul.rn.f32 fd, fd, {$r2};"
        " cvt.rn.satfinite.e4m3x2.f32 lo, fb, fa; cvt.rn.satfinite.e4m3x2.f32 hi, fd, fc;"
        " mov.b32 {$w0}, {lo, hi}; }",
        write_only_types=[Int32],
        read_only_args=[w0, w1, qs],
    )


def _e4m3_rt(x):
    """(e4m3 code of x as 0..255, its value in FP32): nearest even, saturating."""
    return cute.arch.inline_ptx(
        "{ .reg .b16 t, l, u; .reg .b32 h; .reg .f32 z; mov.f32 z, 0f00000000;"
        " cvt.rn.satfinite.e4m3x2.f32 t, z, {$r0}; cvt.u32.u16 {$w0}, t;"
        " cvt.rn.f16x2.e4m3x2 h, t; mov.b32 {l, u}, h; cvt.f32.f16 {$w1}, l; }",
        write_only_types=[Int32, Float32],
        read_only_args=[x],
    )


def _pack_bf16x2(lo, hi):
    """{bf16(hi), bf16(lo)} by cvt.rn.bf16x2.f32 (lo in the low half)."""
    return cute.arch.inline_ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};", write_only_types=[Int32], read_only_args=[lo, hi]
    )


def _tmem_ld32(taddr):
    """32 consecutive FP32 columns of this thread's TMEM lane (tcgen05.ld 32x32b.x32; wait with _tmem_wait)."""
    regs = ", ".join("{$w%d}" % i for i in range(32))
    return cute.arch.inline_ptx(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 {" + regs + "}, [{$r0}];",
        write_only_types=[Float32] * 32,
        read_only_args=[taddr],
    )


@dsl_user_op
def _globaltimer(*, loc=None, ip=None):
    """%globaltimer as a side-effecting asm (not moved across the code around it)."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _tmem_wait():
    cute.arch.inline_ptx("tcgen05.wait::ld.sync.aligned;")


def _mbar_wait(bar, phase):
    """Wait for the mbarrier at shared address ``bar`` to complete the phase of parity ``phase``."""
    cute.arch.inline_ptx(
        "{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [{$r0}], {$r1}; @!p bra W; }",
        read_only_args=[bar, phase],
    )


def _mbar_arrive(bar):
    cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];", read_only_args=[bar])


# ----------------------------------------------------------------------------------------------------------------
class MoeFp8DecodeEngine(PersistentMoeEngine):
    """Compile-time configuration: ``num_stages`` (ring depth), ``debug`` (progress marks and globaltimer stamps
    per CTA in the workspace's debug area), ``nbg`` (TMEM accumulator buffers per epilogue group). Shapes:
    :data:`HIDDEN`, :data:`INTER`, :data:`NUM_EXPERTS`, :data:`TOP_K`, at most :data:`MAX_ROWS` rows (a runtime
    argument).
    """

    def __init__(self, num_stages: int, debug: bool = False, nbg: int = NBG):
        super().__init__(HIDDEN, INTER, N_TOK, num_stages, TILE_K)
        self.nbg = nbg
        # progress marks per CTA in the workspace (WS_DBG): 0 weight loader, 1 activation loader, 2 MMA, 4-5 epilogue
        # groups (units done), 6 prologue phase, 7 combine phase
        self.debug = debug
        cols = 32
        while cols < EPI_GROUPS * nbg * BUF_COLS:
            cols *= 2
        self.num_tmem_cols = cols
        self.kblocks1 = HIDDEN // TILE_K  # 32
        self.kblocks2 = INTER // TILE_K  # 4

    def _setup(self):
        fp8 = cutlass.Float8E4M3FN
        k_major = OperandMajorMode.K
        self.a_dtype = fp8
        self.b_dtype = fp8
        self.mma1 = sm100_utils.make_trivial_tiled_mma(
            fp8, fp8, k_major, k_major, Float32, self.cta_group, (TILE_M, N_TOK)
        )
        self.mma2 = sm100_utils.make_trivial_tiled_mma(
            fp8, fp8, k_major, k_major, Float32, self.cta_group, (TILE_M, 2 * N_TOK)
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.mma1.thr_id.shape,)
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.mma1, (TILE_M, N_TOK, TILE_K), fp8, self.num_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.mma2, (TILE_M, 2 * N_TOK, TILE_K), fp8, self.num_stages
        )
        # FC1's view of the same ring: N_TOK-row half stages, stage s of the ring is half stage 2 s
        self.b1_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.mma1, (TILE_M, N_TOK, TILE_K), fp8, 2 * self.num_stages
        )

    def _tma_a(self, w: cute.Tensor):
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.mma1.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        return cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            w,
            a_smem_layout,
            (TILE_M, N_TOK, TILE_K),
            self.mma1,
            self.cluster_layout_vmnk.shape,
        )

    def _fc1_tensor(self, ptr: cute.Pointer, e: int):
        """``[e, 2I, H]`` [up; gate] rows as ((i 8, up / gate 2, group I / 8), H, e): a 128-row tile is 64 up rows and
        their gate rows, row i + 8 ug + 16 grp of the tile (TMEM lane l's gate partner is l ^ 8).
        """
        h, inter = HIDDEN, INTER
        layout = cute.make_layout(
            ((8, 2, inter // 8), h, e),
            stride=((h, inter * h, 8 * h), 1, 2 * inter * h),
        )
        return cute.make_tensor(ptr, layout)

    def _fc2_tensor(self, ptr: cute.Pointer, e: int):
        return cute.make_tensor(ptr, cute.make_ordered_layout((HIDDEN, INTER, e), order=(1, 0, 2)))

    @cute.jit
    def __call__(
        self,
        w31_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        sw31_ptr: cute.Pointer,
        sw2_ptr: cute.Pointer,
        s31_addr: Int64,
        s2_addr: Int64,
        ss31_addr: Int64,
        ss2_addr: Int64,
        x_addr: Int64,
        lg_addr: Int64,
        bias_addr: Int64,
        out_addr: Int64,
        ws_addr: Int64,
        m: Int32,
        scaling: Float32,
        limit: Float32,
        act_scale: Float32,
        combine: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self._setup()
        a1, t1 = self._tma_a(self._fc1_tensor(w31_ptr, NUM_EXPERTS))
        a1s, t1s = self._tma_a(self._fc1_tensor(sw31_ptr, 1))
        a2, t2 = self._tma_a(self._fc2_tensor(w2_ptr, NUM_EXPERTS))
        a2s, t2s = self._tma_a(self._fc2_tensor(sw2_ptr, 1))
        self.kernel(
            self.mma1,
            self.mma2,
            a1,
            t1,
            a1s,
            t1s,
            a2,
            t2,
            a2s,
            t2s,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.b1_smem_layout_staged,
            w31_ptr.toint(),
            sw31_ptr.toint(),
            sw2_ptr.toint(),
            s31_addr,
            s2_addr,
            ss31_addr,
            ss2_addr,
            x_addr,
            lg_addr,
            bias_addr,
            out_addr,
            ws_addr,
            m,
            scaling,
            limit,
            act_scale,
            combine,
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[THREADS, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    # ------------------------------------------------------------------------------------------------------------
    @cute.kernel
    def kernel(
        self,
        mma1: cute.TiledMma,
        mma2: cute.TiledMma,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a1s: cute.CopyAtom,
        mA1s: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_a2s: cute.CopyAtom,
        mA2s: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        b1_smem_layout_staged: cute.ComposedLayout,
        w31_addr: Int64,
        sw31_addr: Int64,
        sw2_addr: Int64,
        s31_addr: Int64,
        s2_addr: Int64,
        ss31_addr: Int64,
        ss2_addr: Int64,
        x_addr: Int64,
        lg_addr: Int64,
        bias_addr: Int64,
        out_addr: Int64,
        ws_addr: Int64,
        m: Int32,
        scaling: Float32,
        limit: Float32,
        act_scale: Float32,
        combine: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        Stages = self.num_stages
        NBGK = self.nbg
        if tidx == 0:
            self._stamp(ws_addr, bidx, 0)

        @cute.struct
        class SharedStorage:
            ab_bars: cute.struct.MemRange[cutlass.Int64, Stages * 2]
            acc_bars: cute.struct.MemRange[cutlass.Int64, EPI_GROUPS * NBGK * 2]
            q_bars: cute.struct.MemRange[cutlass.Int64, 3 * QD]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32
            uq: cute.struct.MemRange[cutlass.Int32, QD]
            misc: cute.struct.MemRange[cutlass.Int32, 32]
            seg_e: cute.struct.MemRange[cutlass.Int32, SEG_CAP]
            seg_r0: cute.struct.MemRange[cutlass.Int32, SEG_CAP]
            seg_n: cute.struct.MemRange[cutlass.Int32, SEG_CAP]
            rinfo: cute.struct.MemRange[cutlass.Int32, ROWS_CAP]
            rwt: cute.struct.MemRange[cutlass.Float32, ROWS_CAP]
            lids: cute.struct.MemRange[cutlass.Int32, LOCAL_ROUTE_ROWS * TOP_K]
            lwts: cute.struct.MemRange[cutlass.Float32, LOCAL_ROUTE_ROWS * TOP_K]
            # read as 16-byte vectors
            gsc: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, EPI_GROUPS * GSC_FLOATS], 16
            ]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(
            element_type=cutlass.Float8E4M3FN,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=cutlass.Float8E4M3FN,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        ab_full = storage.ab_bars.data_ptr()  # full [Stages], then empty [Stages]
        ab_empty = ab_full + Stages
        # full [group][buffer], then empty [group][buffer]
        acc_bars = storage.acc_bars.data_ptr()
        tmem_bar = storage.tmem_bar.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr
        s_q = storage.uq.get_tensor(cute.make_layout(QD))
        q_full = storage.q_bars.data_ptr()
        s_misc = storage.misc.get_tensor(cute.make_layout(32))
        s_seg_e = storage.seg_e.get_tensor(cute.make_layout(SEG_CAP))
        s_seg_r0 = storage.seg_r0.get_tensor(cute.make_layout(SEG_CAP))
        s_seg_n = storage.seg_n.get_tensor(cute.make_layout(SEG_CAP))
        rinfo_base = storage.rinfo.data_ptr().toint()
        rwt_base = storage.rwt.data_ptr().toint()
        lids_base = storage.lids.data_ptr().toint()
        lwts_base = storage.lwts.data_ptr().toint()
        gsc_base = storage.gsc.data_ptr().toint()
        sB1 = cute.make_tensor(sB.iterator, b1_smem_layout_staged.outer)
        sb_base = sB.iterator.toint()
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_a1s)
            cpasync.prefetch_descriptor(tma_a2)
            cpasync.prefetch_descriptor(tma_a2s)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(Stages):
                    cute.arch.mbarrier_init(ab_full + i, 1 + 32)
                    cute.arch.mbarrier_init(ab_empty + i, 1)
                for i in cutlass.range_constexpr(EPI_GROUPS * self.nbg):
                    cute.arch.mbarrier_init(acc_bars + i, 1)
                    cute.arch.mbarrier_init(acc_bars + EPI_GROUPS * self.nbg + i, 4)
        if warp_idx == 8:
            # Immutable weights only. The shared expert is used by every call.
            offset = (bidx * SHARED_PREFETCH_LANES + lane) * PREFETCH_BYTES
            if lane < SHARED_PREFETCH_LANES:
                if offset < 2 * INTER * HIDDEN:
                    _prefetch_l2(sw31_addr + Int64(offset))
                elif offset < 3 * INTER * HIDDEN:
                    _prefetch_l2(sw2_addr + Int64(offset - 2 * INTER * HIDDEN))
        self.init_barriers(warp_idx, tmem_bar, q_full)
        cute.arch.barrier()

        state_addr = ws_addr + Int64(WS_STATE)
        ns_sh = (m + (N_TOK - 1)) // N_TOK  # the shared expert's segments
        if warp_idx == 0:
            # weights only before the grid-dependency wait (and the tables): see load_a
            self.load_a(
                ab_full,
                ab_empty,
                tma_a1,
                mA1,
                tma_a1s,
                mA1s,
                tma_a2,
                mA2,
                tma_a2s,
                mA2s,
                sA,
                mma1,
                cluster_layout_vmnk,
                s_seg_e,
                s_seg_n,
                s_misc,
                s_q,
                q_full,
                bidx,
                ns_sh,
                ws_addr,
            )
        else:
            ltid = tidx - 32
            # pre-wait: the token masks start empty (shared memory only; the masks live in the scale area)
            for i in cutlass.range(ltid, NUM_EXPERTS * EXPERT_WORDS, BUILD_THREADS, unroll=1):
                _st_shared_s32(gsc_base + i * 4, Int32(0))
            cute.arch.griddepcontrol_wait()
            if ltid == 0:
                self._mark(ws_addr, bidx, 6, Int32(1))
                self._stamp(ws_addr, bidx, 1)
            gen = _ld_relaxed_u32(state_addr)
            par = gen & Int32(1)
            route_cnt = ws_addr + Int64(WS_ROUTE_CNT) + Int64(par) * 128
            # ---- the CTA's rows: warps 5 and 6 quantize them; warp 4 routes them, or with at most LOCAL_ROUTE_ROWS
            # rows warps 1-4 and 7-11 route every row of the call into this CTA's shared memory ----
            quant_warp = Int32(0)
            if warp_idx > EPI_WARP0:
                if warp_idx < EPI_WARP0 + 3:
                    quant_warp = Int32(1)
            if warp_idx == 11:
                # This warp routes the last local row only when all nine routing warps are busy.
                if m != LOCAL_ROUTE_ROWS:
                    self.prefetch_routed(bidx, lane, m, lg_addr, bias_addr, w31_addr)
            if quant_warp != 0:
                for r in cutlass.range(bidx, m, gdx, unroll=1):
                    self.quant_row(r, (warp_idx - (EPI_WARP0 + 1)) * 32 + lane, x_addr, ws_addr)
            elif m <= LOCAL_ROUTE_ROWS:
                rw = warp_idx - 1
                if warp_idx > EPI_WARP0:
                    rw = warp_idx - 3
                if rw < m:
                    self.route_row(
                        rw, lane, lg_addr, bias_addr, ws_addr, scaling, lids_base, lwts_base, True
                    )
            elif warp_idx == EPI_WARP0:
                for r in cutlass.range(bidx, m, gdx, unroll=1):
                    self.route_row(
                        r, lane, lg_addr, bias_addr, ws_addr, scaling, lids_base, lwts_base, False
                    )
            if bidx < m:
                if m <= LOCAL_ROUTE_ROWS:
                    if quant_warp != 0:
                        _bar_sync(Int32(ROUTE_BAR), 64)
                        if tidx == (EPI_WARP0 + 1) * 32:
                            _red_release_add(route_cnt, (m - 1 - bidx) // gdx + 1)
                else:
                    if warp_idx >= EPI_WARP0:
                        if warp_idx < EPI_WARP0 + 3:
                            _bar_sync(Int32(ROUTE_BAR), 96)
                            if tidx == EPI_WARP0 * 32:
                                # one count per row of this CTA
                                _red_release_add(route_cnt, (m - 1 - bidx) // gdx + 1)
                                self._mark(ws_addr, bidx, 6, Int32(2))
            # ---- the next call's counters (this call's parity was zeroed by the previous call) ----
            nxt_cnt = state_addr + Int64(64) + Int64(1 - par) * Int64(CNT_CAP * 4)
            for i in cutlass.range(
                bidx * BUILD_THREADS + ltid, CNT_CAP, gdx * BUILD_THREADS, unroll=1
            ):
                _st_relaxed_u32(nxt_cnt + Int64(i) * 4, Int32(0))
            if bidx == 0:
                if ltid == 0:
                    _st_relaxed_u32(state_addr + Int64(8) + Int64(1 - par) * 4, Int32(0))
                    _st_relaxed_u32(ws_addr + Int64(WS_ROUTE_CNT) + Int64(1 - par) * 128, Int32(0))
                    _st_relaxed_u32(ws_addr + Int64(WS_DONE_CNT) + Int64(1 - par) * 128, Int32(0))
            # ---- every row routed (and, past LOCAL_ROUTE_ROWS, quantized): the tables ----
            if ltid == 0:
                s_misc[3] = gen
                if m > LOCAL_ROUTE_ROWS:
                    self.wait_rows(route_cnt, m)
                self._stamp(ws_addr, bidx, 2)
            _bar_sync(Int32(BUILD_BAR), BUILD_THREADS)
            self.build_tables(
                lids_base,
                lwts_base,
                ltid,
                lane,
                m,
                ns_sh,
                ws_addr,
                gsc_base,
                rinfo_base,
                rwt_base,
                s_seg_e,
                s_seg_r0,
                s_seg_n,
                s_misc,
            )
            _bar_sync(Int32(BUILD_BAR), BUILD_THREADS)
            if ltid == 0:
                self._mark(ws_addr, bidx, 6, Int32(3))
                self._stamp(ws_addr, bidx, 3)
            nseg = s_misc[0]
            u1 = nseg * self.m1_tiles
            u2 = nseg * self.m2_tiles
            n1 = Int32(0)
            if bidx < u1:
                n1 = (u1 - 1 - bidx) // gdx + 1
            cnt_base = state_addr + Int64(64) + Int64(par) * Int64(CNT_CAP * 4)
            pool_addr = state_addr + Int64(8) + Int64(par) * 4
            if warp_idx == 1:
                self.load_b(
                    ab_full,
                    ab_empty,
                    s_seg_r0,
                    s_seg_n,
                    rinfo_base,
                    sb_base,
                    ws_addr,
                    s_q,
                    q_full,
                    u1,
                    lane,
                    cnt_base,
                    bidx,
                    m,
                    route_cnt,
                )
            elif warp_idx == 2:
                self.mma(
                    ab_full,
                    ab_empty,
                    acc_bars,
                    tmem_bar,
                    tmem_base_smem_ptr,
                    mma1,
                    mma2,
                    sA,
                    sB,
                    sB1,
                    s_q,
                    q_full,
                    u1,
                    ws_addr,
                    bidx,
                )
            elif warp_idx == 3:
                self.schedule_units(s_q, q_full, n1, u1, u2, bidx, gdx, pool_addr, lane)
            else:
                ep = tidx - EPI_WARP0 * 32
                self.epilogue(
                    acc_bars,
                    tmem_bar,
                    tmem_base_smem_ptr,
                    s_seg_e,
                    s_seg_r0,
                    s_seg_n,
                    rinfo_base,
                    rwt_base,
                    gsc_base,
                    s31_addr,
                    s2_addr,
                    ss31_addr,
                    ss2_addr,
                    ws_addr,
                    limit,
                    act_scale,
                    cnt_base,
                    ep % 128,
                    ep // 128,
                    s_q,
                    q_full,
                    u1,
                    bidx,
                    m,
                    route_cnt,
                )
        # ---- every CTA done with its units: the combine (or, without it, the CTA is done) ----
        cute.arch.barrier()
        gen_all = s_misc[3]
        if tidx == 0:
            self._stamp(ws_addr, bidx, 9)
        if combine != Int32(0):
            done_cnt = ws_addr + Int64(WS_DONE_CNT) + Int64(gen_all & Int32(1)) * 128
            if tidx == 0:
                _red_release_add(done_cnt, Int32(1))
                ready = Int32(0)
                while ready == 0:
                    if _ld_acquire_u32(done_cnt) >= gdx:
                        ready = Int32(1)
                self._stamp(ws_addr, bidx, 10)
            cute.arch.barrier()
            self.combine(tidx, bidx, gdx, m, ws_addr, out_addr)
        if tidx == 0:
            self._stamp(ws_addr, bidx, 11)
        self.end_call(warp_idx, tidx, gdx, tmem_base_smem_ptr, state_addr, gen_all)
        return

    @cute.jit
    def schedule_units(
        self,
        s_q: cute.Tensor,
        q_full: cute.Pointer,
        n1: Int32,
        u1: Int32,
        u2: Int32,
        bidx: Int32,
        gdx: Int32,
        pool_addr: Int64,
        lane: Int32,
    ) -> None:
        """Queue static FC1 units, then claim one FC2 ticket per weight-loader request.

        A short FC2 unit has just four weight blocks. Keeping only one untaken ticket per
        CTA leaves the last units available to whichever loaders finish first.
        """
        if lane == 0:
            k = Int32(0)
            for j in cutlass.range(n1, unroll=1):
                self._push(s_q, q_full, k, bidx + j * gdx)
                k = k + 1
            ticket = Int32(0)
            while ticket < u2:
                if k > 0:
                    prev = k - 1
                    # The local loader signals take before asking for the next queue entry.
                    cute.arch.mbarrier_wait(q_full + 2 * QD + prev % QD, (prev // QD) & 1)
                ticket = _atom_add_relaxed(pool_addr, Int32(1))
                if ticket < u2:
                    self._push(s_q, q_full, k, u1 + ticket)
                    k = k + 1
            # The epilogue groups consume alternating entries, so each needs its own end marker.
            self._push(s_q, q_full, k, Int32(-1))
            self._push(s_q, q_full, k + 1, Int32(-1))

    @cute.jit
    def _mark(self, ws_addr, bidx, slot: int, value):
        if cutlass.const_expr(self.debug):
            _st_relaxed_u32(ws_addr + Int64(WS_DBG) + (Int64(bidx) * DBG_WORDS + slot) * 4, value)

    @cute.jit
    def _stamp(self, ws_addr, bidx, i):
        """Globaltimer stamp i (0 entry, 1 dependency wait, 2 rows ready, 3 tables, 4 first accumulator, 5 / 6
        groups' last FC1 unit done, 7 / 8 groups' last unit done, 9 units done).
        """
        if cutlass.const_expr(self.debug):
            t = _globaltimer()
            addr = ws_addr + Int64(WS_DBG) + Int64(bidx) * (DBG_WORDS * 4) + 32 + Int64(i) * 8
            cute.arch.inline_ptx(
                "st.relaxed.gpu.global.u64 [{$r0}], {$r1};", read_only_args=[addr, t]
            )

    # ------------------------------------------------------------------------------------------------------------
    def _route_keys(
        self, r: Int32, lane: Int32, lg_addr: Int64, bias_addr: Int64
    ) -> tuple[list[Int32], list[Float32]]:
        # every load first: inline PTX keeps its program order, so a load behind arithmetic would wait for it
        xs = []
        bs = []
        for i in range(9):
            e = lane + Int32(32 * i)
            xs.append(_ld_f32(lg_addr + (Int64(r) * NUM_EXPERTS + Int64(e)) * 4))
            bs.append(_ld_nc_f32(bias_addr + Int64(e) * 4))
        sc = []
        key = []
        for i in range(9):
            th = cute.math.tanh(_mul_rn(xs[i], Float32(0.5)))
            s = _fma_rn(Float32(0.5), th, Float32(0.5))
            sc.append(s)
            key.append(_f2ord(_add_rn(s, bs[i])))
        return key, sc

    @cute.jit
    def prefetch_routed(
        self, bidx: Int32, lane: Int32, m: Int32, lg_addr: Int64, bias_addr: Int64, w31_addr: Int64
    ) -> None:
        """Prefetch a slice of the top expert's FC1 as soon as one row's winner is known.

        Stripe the CTAs over eight evenly spaced rows. For each row, successive CTAs
        prefetch successive 128 KiB slices of its winning expert. These are cache hints
        only. The unit schedule and its TMA loads still use the full routing table.
        """
        row = ((bidx % ROUTED_PREFETCH_ROWS) * m) // ROUTED_PREFETCH_ROWS
        keys, scores = self._route_keys(row, lane, lg_addr, bias_addr)
        best, index, _ = self._best_of_9(keys, scores, Int32(0))
        mx = _redux_max_u32(best)
        expert = _redux_min_u32(_sel_eq(best, mx, lane + index * 32, Int32(-1)))
        if lane < ROUTED_PREFETCH_LANES:
            tile = (bidx // ROUTED_PREFETCH_ROWS) % ROUTED_PREFETCH_CTAS
            chunk = tile * ROUTED_PREFETCH_LANES + lane
            _prefetch_l2(
                w31_addr + Int64(expert) * (2 * INTER * HIDDEN) + Int64(chunk) * PREFETCH_BYTES
            )

    @cute.jit
    def route_row(
        self,
        r,
        lane,
        lg_addr,
        bias_addr,
        ws_addr,
        scaling,
        lids_base,
        lwts_base,
        to_smem: cutlass.Constexpr,
    ):
        """Row r's top-8 (one warp; lane l holds experts l + 32 i): sigmoid scores in the tanh form, keys score + bias
        (order-preserving u32), eight rounds of a warp max (ties to the lower expert); weights = scores / their sum
        times scaling. Writes ids [r][8] and wts [r][8] to the workspace, or with ``to_smem`` to this CTA's
        shared-memory copies.
        """
        key, sc = self._route_keys(r, lane, lg_addr, bias_addr)
        taken = Int32(0)
        k1, i1, s1 = self._best_of_9(key, sc, taken)
        ids = []
        vals = []
        for k in cutlass.range_constexpr(TOP_K):
            mx = _redux_max_u32(k1)
            win = _sel_eq(k1, mx, Int32(1), Int32(0))
            tied = _ballot(win)
            if _popc(tied) > 1:
                # several lanes hold the max: the lowest expert wins
                cand = _sel_ne(win, lane + Int32(32) * i1, Int32(-1))
                win = _sel_eq(cand, _redux_min_u32(cand), Int32(1), Int32(0))
                tied = _ballot(win)
            wl = _bfind(tied)
            ids.append(cute.arch.shuffle_sync(lane + Int32(32) * i1, wl))
            vals.append(cute.arch.shuffle_sync(s1, wl))
            if cutlass.const_expr(k < TOP_K - 1):
                taken = _sel_ne(win, taken | _bit(i1), taken)
                nk, ni, ns = self._best_of_9(key, sc, taken)
                k1 = _sel_ne(win, nk, k1)
                i1 = _sel_ne(win, ni, i1)
                s1 = _sel_ne_f(win, ns, s1)
        tot = _add_rn(
            _add_rn(_add_rn(vals[0], vals[1]), _add_rn(vals[2], vals[3])),
            _add_rn(_add_rn(vals[4], vals[5]), _add_rn(vals[6], vals[7])),
        )
        my_id = ids[0]
        my_v = vals[0]
        for k in cutlass.range_constexpr(1, TOP_K):
            my_id = _sel_eq(lane, Int32(k), ids[k], my_id)
            my_v = _sel_eq_f(lane, Int32(k), vals[k], my_v)
        if lane < TOP_K:
            wt = _mul_rn(_div_rn(my_v, tot), scaling)
            if cutlass.const_expr(to_smem):
                _st_shared_s32(lids_base + (r * TOP_K + lane) * 4, my_id)
                _st_shared_f32(lwts_base + (r * TOP_K + lane) * 4, wt)
            else:
                o = Int64(r) * TOP_K + Int64(lane)
                _st_b32(ws_addr + Int64(WS_IDS) + o * 4, my_id)
                _st_f32(ws_addr + Int64(WS_WTS) + o * 4, wt)

    @cute.jit
    def wait_rows(self, route_cnt, m):
        """Acquire the rows counter once every row is counted (the calling thread)."""
        ready = Int32(0)
        while ready == 0:
            if _ld_acquire_u32(route_cnt) >= m:
                ready = Int32(1)

    def _best_of_9(self, key, sc, taken):
        """(key, index, score) of the largest key not in taken (bit i: index i), ties to the lower index; key 0 if all
        are taken: the depth-4 tree of decode_moe_wide.
        """
        v = [_sel_ne(taken & Int32(1 << i), Int32(0), key[i]) for i in range(9)]
        ix = [Int32(i) for i in range(9)]
        sv = list(sc)
        for i, j in _TREE9:
            hv = _sel_gt_u32(v[j], v[i], v[j], v[i])
            hi = _sel_gt_u32(v[j], v[i], ix[j], ix[i])
            hs = _sel_gt_u32_f(v[j], v[i], sv[j], sv[i])
            v[i] = hv
            ix[i] = hi
            sv[i] = hs
        return v[0], ix[0], sv[0]

    @cute.jit
    def quant_row(self, r, hl, x_addr, ws_addr):
        """Row r 1 x 128 to e4m3 by two warps (hl = 32 warp + lane in 0..63: half hl % 2 of block hl / 2), as
        fp8_quantize_1x128: amax floored at bf16(1e-10), qs = 448 / amax, codes e4m3(x qs), scale 1 / qs.
        """
        blk = hl >> 1
        # element offset of the lane's 64 elements
        off = Int64(blk) * 128 + Int64(hl & Int32(1)) * 64
        src = x_addr + (Int64(r) * HIDDEN + off) * 2
        words = []
        for c in cutlass.range_constexpr(8):
            a, b, cc, d = _ld_v4_b32(src + Int64(16 * c))
            words.extend([a, b, cc, d])
        # |x| of bf16 pairs as packed u16 (sign cleared: the bit order is the value order), max tree, then the half's
        # partner lane
        top = _max_tree_u16x2([_and_abs_bf16x2(words[w]) for w in range(32)])
        amax = _max_f(_bf16_hi_f32(top), _bf16_lo_f32(top))
        amax = _max_f(amax, cute.arch.shuffle_sync_bfly(amax, 1))
        amax = _max_f(amax, Float32(_f32(AMAX_FLOOR_BITS)))
        qs = _div_rn(Float32(E4M3_MAX), amax)
        dst = ws_addr + Int64(WS_XQ) + Int64(r) * HIDDEN + off
        for c in cutlass.range_constexpr(4):
            q = []
            for j in cutlass.range_constexpr(4):
                w = 8 * c + 2 * j
                q.append(_q_e4m3x4(words[w], words[w + 1], qs))
            _st_v4_b32(dst + Int64(16 * c), q[0], q[1], q[2], q[3])
        if (hl & Int32(1)) == 0:
            _st_f32(
                ws_addr + Int64(WS_XS) + (Int64(r) * (HIDDEN // TILE_K) + Int64(blk)) * 4,
                _div_rn(Float32(1.0), qs),
            )

    @cute.jit
    def build_tables(
        self,
        lids_base,
        lwts_base,
        ltid,
        lane,
        m,
        ns_sh,
        ws_addr,
        gsc_base,
        rinfo_base,
        rwt_base,
        s_seg_e,
        s_seg_r0,
        s_seg_n,
        s_misc,
    ):
        """Warps 1-11, every row routed: per expert its token mask, its first permuted row (after the shared
        expert's m) and first segment (after the shared expert's ns_sh), the segments in expert order, and per
        permuted row its token and slot (rinfo = token | slot << 8) and routing weight.
        """
        mask_base = gsc_base  # [E][EXPERT_WORDS]
        eoff_base = gsc_base + NUM_EXPERTS * EXPERT_WORDS * 4  # [E]
        npk = m * TOP_K
        pe = []
        pw = []
        for p in cutlass.range_constexpr(3):
            i = ltid + Int32(p * BUILD_THREADS)
            e = Int32(0)
            wv = Float32(0.0)
            if i < npk:
                if m <= LOCAL_ROUTE_ROWS:
                    e = _ld_shared_s32(lids_base + i * 4)
                    wv = _ld_shared_f32(lwts_base + i * 4)
                else:
                    e = _ld_cg_s32(ws_addr + Int64(WS_IDS) + Int64(i) * 4)
                    wv = _ld_cg_f32(ws_addr + Int64(WS_WTS) + Int64(i) * 4)
            pe.append(e)
            pw.append(wv)
        for p in cutlass.range_constexpr(3):
            i = ltid + Int32(p * BUILD_THREADS)
            if i < npk:
                t = i >> 3
                _red_or_shared(
                    mask_base + (pe[p] * EXPERT_WORDS + (t >> 5)) * 4, _bit(t & Int32(31))
                )
        _bar_sync(Int32(BUILD_BAR), BUILD_THREADS)
        # per expert (ltid < E: warps 1-9): rows and segments, scanned over the experts (packed: rows | segs << 16)
        cnt = Int32(0)
        if ltid < NUM_EXPERTS:
            for w in cutlass.range_constexpr(EXPERT_WORDS):
                cnt = cnt + _popc(_ld_shared_s32(mask_base + (ltid * EXPERT_WORDS + w) * 4))
        nsg = (cnt + (N_TOK - 1)) // N_TOK
        pk = cnt | (nsg << 16)
        incl = pk
        for off in (1, 2, 4, 8, 16):
            t1 = cute.arch.shuffle_sync_up(incl, off)
            if lane >= off:
                incl = incl + t1
        wi = ltid // 32
        if lane == 31:
            if wi < NUM_EXPERTS // 32:
                s_misc[8 + wi] = incl
        _bar_sync(Int32(BUILD_BAR), BUILD_THREADS)
        base = Int32(0)
        total = Int32(0)
        for w in cutlass.range_constexpr(NUM_EXPERTS // 32):
            v = s_misc[8 + w]
            if wi > w:
                base = base + v
            total = total + v
        excl = base + incl - pk
        eoff = m + (excl & Int32(0xFFFF))
        soff = ns_sh + (excl >> 16)
        if ltid < NUM_EXPERTS:
            _st_shared_s32(eoff_base + ltid * 4, eoff)
            multi = Int32(0)
            if nsg > 1:
                multi = Int32(1 << 16)
            for j in cutlass.range(nsg, unroll=1):
                s_seg_e[soff + j] = ltid
                s_seg_r0[soff + j] = eoff + j * N_TOK
                s_seg_n[soff + j] = cutlass.min(cnt - j * N_TOK, N_TOK) | multi
        if ltid < ns_sh:
            multi = Int32(0)
            if ns_sh > 1:
                multi = Int32(1 << 16)
            s_seg_e[ltid] = Int32(-1)
            s_seg_r0[ltid] = ltid * N_TOK
            s_seg_n[ltid] = cutlass.min(m - ltid * N_TOK, N_TOK) | multi
        if ltid == 0:
            s_misc[0] = ns_sh + (total >> 16)
        for r in cutlass.range(ltid, m, BUILD_THREADS, unroll=1):
            _st_shared_s32(rinfo_base + r * 4, r | Int32(SHARED_SLOT << 8))
            _st_shared_f32(rwt_base + r * 4, Float32(1.0))
        _bar_sync(Int32(BUILD_BAR), BUILD_THREADS)
        for p in cutlass.range_constexpr(3):
            i = ltid + Int32(p * BUILD_THREADS)
            if i < npk:
                e = pe[p]
                t = i >> 3
                k = i & Int32(7)
                below = Int32(0)
                for w in cutlass.range_constexpr(EXPERT_WORDS):
                    mw = _ld_shared_s32(mask_base + (e * EXPERT_WORDS + w) * 4)
                    if (t >> 5) > w:
                        below = below + _popc(mw)
                    if (t >> 5) == w:
                        below = below + _popc(mw & _below(t & Int32(31)))
                rr = _ld_shared_s32(eoff_base + e * 4) + below
                _st_shared_s32(rinfo_base + rr * 4, t | (k << 8))
                _st_shared_f32(rwt_base + rr * 4, pw[p])

    # ------------------------------------------------------------------------------------------------------------
    @cute.jit
    def _stream(self, tma, tg, ts, ab_full, ab_empty, sti, stp, nkb, mt, ex, pol):
        """Nkb weight blocks of tile mt of expert ex through the ring from stage (sti, stp); returns the next."""
        for kt in cutlass.range(nkb, unroll=1):
            cute.arch.mbarrier_wait(ab_empty + sti, stp ^ Int32(1))
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(ab_full + sti, A_STAGE)
            cute.copy(
                tma,
                tg[(None, mt, kt, ex)],
                ts[(None, sti)],
                tma_bar_ptr=ab_full + sti,
                cache_policy=pol,
            )
            sti = sti + 1
            if sti == self.num_stages:
                sti = Int32(0)
                stp = stp ^ Int32(1)
        return sti, stp

    @cute.jit
    def load_a(
        self,
        ab_full,
        ab_empty,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a1s: cute.CopyAtom,
        mA1s: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_a2s: cute.CopyAtom,
        mA2s: cute.Tensor,
        sA: cute.Tensor,
        mma1: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        s_seg_e: cute.Tensor,
        s_seg_n: cute.Tensor,
        s_misc: cute.Tensor,
        s_q: cute.Tensor,
        q_full,
        bidx,
        ns_sh,
        ws_addr,
    ):
        """The weights of every unit, back to back through the ring (constant data, so no grid-dependency wait). A CTA
        whose first unit is one of the shared expert's FC1 tiles streams it before the tables exist.
        """
        thr_mma = mma1.get_slice(0)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        sA3 = cute.group_modes(sA, 0, 3)

        def part(tma, mA):
            g = cute.local_tile(mA, (TILE_M, TILE_K), (None, None, None))
            return cpasync.tma_partition(
                tma, 0, a_cta_layout, sA3, cute.group_modes(thr_mma.partition_A(g), 0, 3)
            )

        t1s, t1g = part(tma_a1, mA1)
        t1ss, t1sg = part(tma_a1s, mA1s)
        t2s, t2g = part(tma_a2, mA2)
        t2ss, t2sg = part(tma_a2s, mA2s)
        p_first = _policy_evict_first()
        p_keep = _policy_evict_last()
        sti = Int32(0)
        stp = Int32(0)
        k = Int32(0)
        if bidx < ns_sh * self.m1_tiles:
            pol = p_first
            if ns_sh > 1:
                pol = p_keep
            sti, stp = self._stream(
                tma_a1s,
                t1sg,
                t1ss,
                ab_full,
                ab_empty,
                sti,
                stp,
                self.kblocks1,
                bidx % self.m1_tiles,
                0,
                pol,
            )
            self.take(q_full, 0)
            k = Int32(1)
        g, slot = self.unit(s_q, q_full, k)
        self.take(q_full, slot)
        u1 = s_misc[0] * self.m1_tiles
        while g >= 0:
            is1, seg, mt = self.decode(g, u1)
            ex = s_seg_e[seg]
            pol = p_first
            if (s_seg_n[seg] >> 16) != 0:
                pol = p_keep
            if is1 != 0:
                if ex < 0:
                    sti, stp = self._stream(
                        tma_a1s, t1sg, t1ss, ab_full, ab_empty, sti, stp, self.kblocks1, mt, 0, pol
                    )
                else:
                    sti, stp = self._stream(
                        tma_a1, t1g, t1s, ab_full, ab_empty, sti, stp, self.kblocks1, mt, ex, pol
                    )
            else:
                if ex < 0:
                    sti, stp = self._stream(
                        tma_a2s, t2sg, t2ss, ab_full, ab_empty, sti, stp, self.kblocks2, mt, 0, pol
                    )
                else:
                    sti, stp = self._stream(
                        tma_a2, t2g, t2s, ab_full, ab_empty, sti, stp, self.kblocks2, mt, ex, pol
                    )
            k = k + 1
            if cute.arch.lane_idx() == 0:
                self._mark(ws_addr, bidx, 0, k)
            g, slot = self.unit(s_q, q_full, k)
            self.take(q_full, slot)

    @cute.jit
    def load_b(
        self,
        ab_full,
        ab_empty,
        s_seg_r0,
        s_seg_n,
        rinfo_base,
        sb_base,
        ws_addr,
        s_q,
        q_full,
        u1,
        lane,
        cnt_base,
        bidx,
        m,
        route_cnt,
    ):
        """The activation rows of every unit (lane j: segment row j), cp.async into the stage's 128-byte-swizzled
        B tile (row n at 1024 (n / 8) + 128 (n % 8), 16-byte chunk c at c ^ (n % 8)): FC1 the rows' e4m3 codes, FC2
        the hi part as row j and the lo part as row N_TOK + j, after this lane's acquire of the segment's FC1
        counter. Every lane arms one asynchronous arrival per stage (cp.async.mbarrier.arrive.noinc).
        """
        sti = Int32(0)
        stp = Int32(0)
        k = Int32(0)
        if m <= LOCAL_ROUTE_ROWS:
            # the tables did not wait for the quantized rows: every lane acquires them before its copies
            self.wait_rows(route_cnt, m)
        n7 = lane & Int32(7)
        drow = (lane >> 3) * 1024 + n7 * 128
        drow2 = ((lane + N_TOK) >> 3) * 1024 + n7 * 128
        g, slot = self.unit(s_q, q_full, k)
        while g >= 0:
            is1, seg, mt = self.decode(g, u1)
            rows = s_seg_n[seg] & Int32(0xFFFF)
            r0 = s_seg_r0[seg]
            if is1 != 0:
                tok = Int32(0)
                if lane < rows:
                    tok = _ld_shared_s32(rinfo_base + (r0 + lane) * 4) & Int32(0xFF)
                src = ws_addr + Int64(WS_XQ) + Int64(tok) * HIDDEN
                for kt in cutlass.range(self.kblocks1, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty + sti, stp ^ Int32(1))
                    if lane < rows:
                        dst = sb_base + sti * B_STAGE + drow
                        for c in cutlass.range_constexpr(8):
                            _cp_async_16(
                                dst + ((Int32(c) ^ n7) << 4), src + Int64(kt * TILE_K + 16 * c)
                            )
                    _cp_async_commit()
                    _cp_async_arrive_noinc((ab_full + sti).toint())
                    sti = sti + 1
                    if sti == self.num_stages:
                        sti = Int32(0)
                        stp = stp ^ Int32(1)
            else:
                if lane == 0:
                    self._mark(ws_addr, bidx, 1, -(k + 1))
                self.wait_fc1_done(cnt_base, seg)
                src = ws_addr + Int64(WS_ACT) + Int64(r0 + lane) * (2 * INTER)
                for kt in cutlass.range(self.kblocks2, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty + sti, stp ^ Int32(1))
                    if lane < rows:
                        dst = sb_base + sti * B_STAGE
                        for c in cutlass.range_constexpr(8):
                            ch = (Int32(c) ^ n7) << 4
                            _cp_async_16(dst + drow + ch, src + Int64(kt * TILE_K + 16 * c))
                            _cp_async_16(
                                dst + drow2 + ch, src + Int64(INTER + kt * TILE_K + 16 * c)
                            )
                    _cp_async_commit()
                    _cp_async_arrive_noinc((ab_full + sti).toint())
                    sti = sti + 1
                    if sti == self.num_stages:
                        sti = Int32(0)
                        stp = stp ^ Int32(1)
            k = k + 1
            if lane == 0:
                self._mark(ws_addr, bidx, 1, k)
            g, slot = self.unit(s_q, q_full, k)

    @cute.jit
    def mma(
        self,
        ab_full,
        ab_empty,
        acc_bars,
        tmem_bar,
        tmem_base_smem_ptr,
        mma1: cute.TiledMma,
        mma2: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sB1: cute.Tensor,
        s_q: cute.Tensor,
        q_full,
        u1,
        ws_addr,
        bidx,
    ):
        """One MMA group (K 128) per stage into the unit's epilogue group's next TMEM buffer (group k % 2 for queue
        entry k; buffer q % self.nbg of the group's q-th K block): FC1 at N = N_TOK, FC2 at N = 2 N_TOK (hi, lo).
        """
        tCrA1 = mma1.make_fragment_A(sA)
        tCrB1 = mma1.make_fragment_B(sB1)
        tCrA2 = mma2.make_fragment_A(sA)
        tCrB2 = mma2.make_fragment_B(sB)
        acc1_fake = mma1.make_fragment_C(mma1.partition_shape_C((TILE_M, N_TOK)))
        acc2_fake = mma2.make_fragment_C(mma2.partition_shape_C((TILE_M, 2 * N_TOK)))
        cute.arch.alloc_tmem(self.num_tmem_cols, tmem_base_smem_ptr)
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.relinquish_tmem_alloc_permit()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)
        nkp = cute.size(tCrA1, mode=[2])
        sti = Int32(0)
        stp = Int32(0)
        q0 = Int32(0)
        q1 = Int32(0)
        k = Int32(0)
        g, slot = self.unit(s_q, q_full, k)
        while g >= 0:
            grp = k & Int32(1)
            q = q0
            if grp != 0:
                q = q1
            kts = self.kblocks2
            if g < u1:
                kts = self.kblocks1
            for _kt in cutlass.range(kts, unroll=1):
                b = q % self.nbg
                bi = grp * self.nbg + b
                cute.arch.mbarrier_wait(
                    acc_bars + EPI_GROUPS * self.nbg + bi, ((q // self.nbg) & Int32(1)) ^ Int32(1)
                )
                cute.arch.mbarrier_wait(ab_full + sti, stp)
                if g < u1:
                    acc = cute.make_tensor(tmem_ptr + bi * BUF_COLS, acc1_fake.layout)
                    mma1.set(tcgen05.Field.ACCUMULATE, False)
                    for kp in cutlass.range(nkp, unroll_full=True):
                        cute.gemm(
                            mma1,
                            acc,
                            tCrA1[(None, None, kp, sti)],
                            tCrB1[(None, None, kp, 2 * sti)],
                            acc,
                        )
                        mma1.set(tcgen05.Field.ACCUMULATE, True)
                else:
                    acc = cute.make_tensor(tmem_ptr + bi * BUF_COLS, acc2_fake.layout)
                    mma2.set(tcgen05.Field.ACCUMULATE, False)
                    for kp in cutlass.range(nkp, unroll_full=True):
                        cute.gemm(
                            mma2,
                            acc,
                            tCrA2[(None, None, kp, sti)],
                            tCrB2[(None, None, kp, sti)],
                            acc,
                        )
                        mma2.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(ab_empty + sti, None, self.cta_group)
                    tcgen05.commit(acc_bars + bi, None, self.cta_group)
                sti = sti + 1
                if sti == self.num_stages:
                    sti = Int32(0)
                    stp = stp ^ Int32(1)
                q = q + 1
            if grp != 0:
                q1 = q
            else:
                q0 = q
            k = k + 1
            if cute.arch.lane_idx() == 0:
                self._mark(ws_addr, bidx, 2, k)
            g, slot = self.unit(s_q, q_full, k)

    @cute.jit
    def epilogue(
        self,
        acc_bars,
        tmem_bar,
        tmem_base_smem_ptr,
        s_seg_e,
        s_seg_r0,
        s_seg_n,
        rinfo_base,
        rwt_base,
        gsc_base,
        s31_addr,
        s2_addr,
        ss31_addr,
        ss2_addr,
        ws_addr,
        limit,
        act_scale,
        cnt_base,
        epi_tid,
        grp,
        s_q: cute.Tensor,
        q_full,
        u1,
        bidx,
        m,
        route_cnt,
    ):
        """Promote every K block of the group's units (TMEM -> registers, FP32 multiply-add by the block's scales in K
        order), then FC1: the clamped SwiGLU, the routing weight and the two e4m3 parts into the workspace, and the
        segment's counter; FC2: the FP32 partials of the segment's (row, pick) slots.
        """
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.mbarrier_wait(tmem_bar, 0)
        tmem_base = _ld_shared_s32(tmem_base_smem_ptr.toint())
        lane = cute.arch.lane_idx()
        wq = epi_tid // 32  # the warp's TMEM lane quarter
        taddr0 = tmem_base + ((wq * 32) << 16) + grp * (self.nbg * BUF_COLS)
        ug = (lane >> 3) & Int32(1)  # FC1: 0 up row, 1 gate row (partner lane ^ 8)
        # FC1: the lane's intermediate column within the tile
        jloc = wq * 16 + (lane >> 4) * 8 + (lane & Int32(7))
        sx_base = gsc_base + grp * (GSC_FLOATS * 4)  # [32 K blocks][N_TOK] row scales
        sw_base = sx_base + (HIDDEN // TILE_K) * N_TOK * 4  # [up / gate][32 K blocks] weight scales
        bar_id = Int32(EPI_BAR) + grp
        part_pol = _policy_evict_last()
        acc = cute.make_rmem_tensor(cute.make_layout((N_TOK,)), Float32)
        act_inv = _div_rn(Float32(1.0), act_scale)
        if m <= LOCAL_ROUTE_ROWS:
            # the tables did not wait for the quantized rows' scales: acquired once, then the group's barrier
            if epi_tid == 0:
                self.wait_rows(route_cnt, m)
            _bar_sync(bar_id, 128)
        q = Int32(0)
        k = grp
        g, slot = self.unit(s_q, q_full, k)
        while g >= 0:
            is1, seg, mt = self.decode(g, u1)
            ex = s_seg_e[seg]
            rows = s_seg_n[seg] & Int32(0xFFFF)
            r0 = s_seg_r0[seg]
            for j in cutlass.range_constexpr(N_TOK):
                acc[j] = Float32(0.0)
            if is1 != 0:
                # the unit's scales into the group's area (after every thread of the group left the last unit)
                _bar_sync(bar_id, 128)
                jr = epi_tid >> 2
                kq = epi_tid & Int32(3)
                # the weight block scales (threads < 64: up / gate x 32 K blocks; the tile's up rows are in block
                # mt / 2, its gate rows in 4 + mt / 2) and the rows' scales, loaded before any store
                gi = (epi_tid >> 5) & Int32(1)
                rb = gi * 4 + (mt >> 1)
                sa = ss31_addr
                if ex >= 0:
                    sa = s31_addr + Int64(ex) * (8 * 32 * 4)
                wsc = _ld_nc_f32(sa + Int64(rb * 32 + (epi_tid & Int32(31))) * 4)
                tok = Int32(0)
                if jr < rows:
                    tok = _ld_shared_s32(rinfo_base + (r0 + jr) * 4) & Int32(0xFF)
                src = ws_addr + Int64(WS_XS) + (Int64(tok) * (HIDDEN // TILE_K) + Int64(kq * 8)) * 4
                v0 = _ld_cg_v4_f32(src)
                v1 = _ld_cg_v4_f32(src + Int64(16))
                if epi_tid < 2 * (HIDDEN // TILE_K):
                    _st_shared_f32(sw_base + epi_tid * 4, wsc)
                if jr < rows:
                    for c in cutlass.range_constexpr(4):
                        _st_shared_f32(sx_base + ((kq * 8 + c) * N_TOK + jr) * 4, v0[c])
                        _st_shared_f32(sx_base + ((kq * 8 + 4 + c) * N_TOK + jr) * 4, v1[c])
                _bar_sync(bar_id, 128)
                for kb in cutlass.range(self.kblocks1, unroll=1):
                    b = q % self.nbg
                    cute.arch.mbarrier_wait(
                        acc_bars + grp * self.nbg + b, (q // self.nbg) & Int32(1)
                    )
                    if cutlass.const_expr(self.debug):
                        if q == 0:
                            if epi_tid == 0:
                                if grp == 0:
                                    self._stamp(ws_addr, bidx, 4)
                    v = _tmem_ld32(taddr0 + b * BUF_COLS)
                    _tmem_wait()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(
                            acc_bars + EPI_GROUPS * self.nbg + grp * self.nbg + b
                        )
                    sw = _ld_shared_f32(sw_base + (ug * 32 + kb) * 4)
                    for c4 in cutlass.range_constexpr(N_TOK // 4):
                        sx = _ld_shared_v4_f32(sx_base + (kb * N_TOK + 4 * c4) * 4)
                        for t in cutlass.range_constexpr(4):
                            j = 4 * c4 + t
                            acc[j] = _fma_rn(v[j], _mul_rn(sw, sx[t]), acc[j])
                    q = q + 1
                # clamped SwiGLU x routing weight x S, two e4m3 parts: of rows 2 p and 2 p + 1, the up lane takes the
                # first (its up value, its partner's gate value), the gate lane (lane ^ 8) the second
                col = Int64(mt * 64) + Int64(jloc)
                act_rows = ws_addr + Int64(WS_ACT) + Int64(r0) * (2 * INTER) + col
                for p in cutlass.range_constexpr(N_TOK // 2):
                    if 2 * p < rows:
                        own = _sel_ne_f(ug, acc[2 * p + 1], acc[2 * p])
                        other = cute.arch.shuffle_sync_bfly(
                            _sel_ne_f(ug, acc[2 * p], acc[2 * p + 1]), 8
                        )
                        tj = ug + Int32(2 * p)
                        if tj < rows:
                            gv = _min_f(_sel_ne_f(ug, own, other), limit)
                            uu = _min_f(_max_f(_sel_ne_f(ug, other, own), -limit), limit)
                            den = _add_rn(Float32(1.0), cute.math.exp(-gv))
                            wt = _ld_shared_f32(rwt_base + (r0 + tj) * 4)
                            a = _mul_rn(_mul_rn(_mul_rn(_div_rn(gv, den), uu), wt), act_scale)
                            hb, hf = _e4m3_rt(a)
                            lb, _lf = _e4m3_rt(_mul_rn(Float32(16.0), _sub_rn(a, hf)))
                            dst = act_rows + Int64(tj) * (2 * INTER)
                            _st_u8(dst, hb)
                            _st_u8(dst + Int64(INTER), lb)
                self.free_unit(bar_id, epi_tid, q_full, slot, cnt_base, seg, True)
                if epi_tid == 0:
                    self._stamp(ws_addr, bidx, 5 + grp)
            else:
                sa = ss2_addr + Int64(mt) * 16
                if ex >= 0:
                    sa = s2_addr + (Int64(ex) * 32 + Int64(mt)) * 16
                s2v = _ld_nc_v4_f32(sa)
                for kb in cutlass.range_constexpr(4):
                    b = q % self.nbg
                    cute.arch.mbarrier_wait(
                        acc_bars + grp * self.nbg + b, (q // self.nbg) & Int32(1)
                    )
                    s = _mul_rn(s2v[kb], act_inv)
                    s16 = _mul_rn(s, Float32(0.0625))
                    vh = _tmem_ld32(taddr0 + b * BUF_COLS)
                    _tmem_wait()
                    for j in cutlass.range_constexpr(N_TOK):
                        acc[j] = _fma_rn(vh[j], s, acc[j])
                    vl = _tmem_ld32(taddr0 + b * BUF_COLS + N_TOK)
                    _tmem_wait()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(
                            acc_bars + EPI_GROUPS * self.nbg + grp * self.nbg + b
                        )
                    for j in cutlass.range_constexpr(N_TOK):
                        acc[j] = _fma_rn(vl[j], s16, acc[j])
                    q = q + 1
                hrow = Int64(mt * TILE_M) + Int64(epi_tid)
                part = ws_addr + Int64(WS_PART)
                for j in cutlass.range_constexpr(N_TOK):
                    if j < rows:
                        ri = _ld_shared_s32(rinfo_base + (r0 + j) * 4)
                        slot_row = (ri & Int32(0xFF)) * SLOTS + (ri >> 8)
                        _st_f32_hint(part + (Int64(slot_row) * HIDDEN + hrow) * 4, acc[j], part_pol)
                self.free_unit(bar_id, epi_tid, q_full, slot, cnt_base, seg, False)
                if epi_tid == 0:
                    self._stamp(ws_addr, bidx, 7 + grp)
            k = k + EPI_GROUPS
            if epi_tid == 0:
                self._mark(ws_addr, bidx, 4 + grp, k)
            g, slot = self.unit(s_q, q_full, k)

    @cute.jit
    def combine(self, tidx, bidx, gdx, m, ws_addr, out_addr):
        """out[t] = bf16(shared + pick 0 + ... + pick 7), FP32 sums in that order. A thread takes four columns of a
        row (consecutive threads consecutive columns: each load instruction of a warp reads 512 contiguous bytes),
        COMBINE_UNROLL groups at once, every load issued before the first add.
        """
        q4 = HIDDEN // 4
        part = ws_addr + Int64(WS_PART)
        stride = gdx * THREADS
        total = m * q4
        for i0 in cutlass.range(bidx * THREADS + tidx, total, COMBINE_UNROLL * stride, unroll=1):
            vals = []
            for u in cutlass.range_constexpr(COMBINE_UNROLL):
                # past the end: reload the last group, not stored
                i = cutlass.min(i0 + u * stride, total - 1)
                t = i // q4
                base = part + (Int64(t) * SLOTS * HIDDEN + Int64(i - t * q4) * 4) * 4
                vals.append(_ld_cg_v4_f32(base + Int64(SHARED_SLOT * HIDDEN * 4)))
                for kk in cutlass.range_constexpr(TOP_K):
                    vals.append(_ld_cg_v4_f32(base + Int64(kk * HIDDEN * 4)))
            for u in cutlass.range_constexpr(COMBINE_UNROLL):
                i = i0 + u * stride
                if i < total:
                    t = i // q4
                    acc4 = list(vals[u * SLOTS])
                    for kk in cutlass.range_constexpr(1, SLOTS):
                        for c in cutlass.range_constexpr(4):
                            acc4[c] = _add_rn(acc4[c], vals[u * SLOTS + kk][c])
                    _st_v2_b32(
                        out_addr + (Int64(t) * HIDDEN + Int64(i - t * q4) * 4) * 2,
                        _pack_bf16x2(acc4[0], acc4[1]),
                        _pack_bf16x2(acc4[2], acc4[3]),
                    )


MoeFp8DecodeEngine.kernel.set_name_prefix(
    MoeFp8DecodeEngine.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ----------------------------------------------------------------------------------------------------------------
def _num_stages(device: torch.device) -> int:
    return min(10, ring_smem_bytes(device) // (A_STAGE + B_STAGE))


def _check(x, logits, bias, w31, s31, w2, s2, sw31, ss31, sw2, ss2, workspace) -> None:
    m, h = x.shape
    assert 1 <= m <= MAX_ROWS, f"expected 1 to {MAX_ROWS} rows, got {m}"
    assert (
        h == HIDDEN and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0
    )
    assert (
        logits.shape == (m, NUM_EXPERTS)
        and logits.dtype == torch.float32
        and logits.is_contiguous()
    )
    assert bias.shape == (NUM_EXPERTS,) and bias.dtype == torch.float32 and bias.is_contiguous()
    assert tuple(w31.shape) == (NUM_EXPERTS, 2 * INTER, HIDDEN) and tuple(w2.shape) == (
        NUM_EXPERTS,
        HIDDEN,
        INTER,
    )
    assert tuple(sw31.shape) == (2 * INTER, HIDDEN) and tuple(sw2.shape) == (HIDDEN, INTER)
    assert tuple(s31.shape) == (NUM_EXPERTS, 8, 32) and tuple(s2.shape) == (NUM_EXPERTS, 32, 4)
    assert tuple(ss31.shape) == (8, 32) and tuple(ss2.shape) == (32, 4)
    for t in (w31, w2, sw31, sw2):
        assert t.dtype == torch.float8_e4m3fn and t.is_contiguous() and t.data_ptr() % 128 == 0
    for t in (s31, s2, ss31, ss2):
        assert t.dtype == torch.float32 and t.is_contiguous() and t.data_ptr() % 16 == 0
    assert workspace.dtype == torch.uint8 and workspace.numel() == WORKSPACE_BYTES
    assert workspace.data_ptr() % 128 == 0


def fp8_decode_engine(
    x: torch.Tensor,
    logits: torch.Tensor,
    bias: torch.Tensor,
    scaling: float,
    limit: float,
    w31: torch.Tensor,
    s31: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    sw31: torch.Tensor,
    ss31: torch.Tensor,
    sw2: torch.Tensor,
    ss2: torch.Tensor,
    workspace: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    combine: bool = True,
) -> torch.Tensor:
    """Run the engine on the current stream: BF16 ``[M, H]`` = scaling-weighted routed experts + the shared expert
    for each row of ``x`` (see the module docstring). The first call per device compiles (before any graph
    capture: see :func:`precompile`).

    Without ``combine`` the kernel skips its last phase (the grid-wide wait and the sum of each row's partials) and
    returns the partials instead: FP32 ``[M, SLOTS, H]``, a view of ``workspace`` that the next call overwrites, whose
    row ``t`` is ``bf16(slot SHARED_SLOT + slot 0 + ... + slot TOP_K - 1)`` summed in that order (what the combine
    computes): each CTA ends with its last unit, and the caller's next kernel adds the partials.
    """
    _check(x, logits, bias, w31, s31, w2, s2, sw31, ss31, sw2, ss2, workspace)
    if out is None and combine:
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    num_stages = _num_stages(x.device)
    # FP8_DECODE_ENGINE_DEBUG=1: the build with progress marks and phase stamps (its own compile key)
    debug = os.environ.get("FP8_DECODE_ENGINE_DEBUG", "0") == "1"
    fp8 = cutlass.Float8E4M3FN
    args = (
        gmem_ptr(w31, fp8, 128),
        gmem_ptr(w2, fp8, 128),
        gmem_ptr(sw31, fp8, 128),
        gmem_ptr(sw2, fp8, 128),
        Int64(s31.data_ptr()),
        Int64(s2.data_ptr()),
        Int64(ss31.data_ptr()),
        Int64(ss2.data_ptr()),
        Int64(x.data_ptr()),
        Int64(logits.data_ptr()),
        Int64(bias.data_ptr()),
        Int64(out.data_ptr() if out is not None else 0),
        Int64(workspace.data_ptr()),
        Int32(x.shape[0]),
        Float32(scaling),
        Float32(limit),
        Float32(activation_scale(limit, scaling)),
        Int32(1 if combine else 0),
    )
    launch(
        lambda: MoeFp8DecodeEngine(num_stages, debug),
        (MoeFp8DecodeEngine, num_stages, debug),
        args,
        x.device,
        spare_sms=OBJECT_COLLECTIVE_SMS,
    )
    if combine:
        return out
    m = x.shape[0]
    return (
        workspace[WS_PART : WS_PART + m * SLOTS * HIDDEN * 4]
        .view(torch.float32)
        .view(m, SLOTS, HIDDEN)
    )


def precompile(rows: int, device: torch.device) -> None:
    """Compile the kernel the calls of ``rows`` rows use on ``device`` (one kernel serves every row count), by
    running it once on zero operands; call it before CUDA graph capture.
    """
    assert 1 <= rows <= MAX_ROWS
    z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=device)  # noqa: E731
    fp8 = torch.float8_e4m3fn
    fp8_decode_engine(
        z(rows, HIDDEN, dt=torch.bfloat16),
        z(rows, NUM_EXPERTS),
        z(NUM_EXPERTS),
        1.0,
        1.0,
        z(NUM_EXPERTS, 2 * INTER, HIDDEN, dt=fp8),
        z(NUM_EXPERTS, 8, 32),
        z(NUM_EXPERTS, HIDDEN, INTER, dt=fp8),
        z(NUM_EXPERTS, 32, 4),
        z(2 * INTER, HIDDEN, dt=fp8),
        z(8, 32),
        z(HIDDEN, INTER, dt=fp8),
        z(32, 4),
        new_workspace(device),
    )
