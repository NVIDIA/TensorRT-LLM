# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kimi K3.1 sharded MoE front for decode, one CTM (prims/cute) kernel per MoE layer, M <= 8 tokens:
#
#   head   = x @ [latent-down slice; router slice]^T       (fp32; this rank's 3584/W latent columns, 896/W logits)
#   gather = every rank's head slice, through the multicast mapping of the head workspace (Lamport buffers)
#   route  = top-16 of sigmoid(logits) + bias per token; MXFP8 latent + UE8M0 scales per token
#   shared = SiTU(bf16(x @ gate^T)) * SiTU_lin(bf16(x @ up^T))  (the shared experts' gate_up and activation)
#
# One weight W [N, K = 7168] bf16 in 128-row tiles: the head rows (latent slice, then router slice, then zero rows
# up to a whole tile), then the shared gate_up rows re-ordered so that every 32-row slice holds 16 gate rows and
# the 16 up rows of the same columns (`front_weight`).
#
# Geometry (the long-K CTM decode GEMV): clusters of SPLIT = 8 CTAs; a GEMV cluster owns one 128-row tile per round
# (at most three rounds), rank r streaming k-tiles r, r + 8, ... through a RING-stage ring filled, with every later
# k-tile of every round prefetched into L2, before any wait; x's k-tiles of the rank stay resident. tcgen05 MMA
# M 128, N 8, K 16 into a TMEM accumulator per round. Split-K: rank w < 4 owns rows [32 w, 32 w + 32) of the tile;
# the other ranks write their fp32 partials of those rows into slot [rank] of the owner's round mailbox by st.async,
# which completes the mailbox barrier by bytes; the owner, which expected the bytes at setup, spins on test_wait (a
# warp suspended in try_wait is woken late by remote completions) and adds the 8 partials in rank order. Then, by
# tile kind. In the eight-row NVFP4 TP16 specialization, ranks w and w + 4 each own four tokens for that
# same slice. Both owners sum eight partials in rank order, with one four-word vector per source and lane:
#   head latent rows -> bf16 pairs (cvt.rn.bf16x2.f32, -0.0 halves -> +0.0), 16-byte vectors pushed into slot
#       [buffer][token][rank] of every rank's head buffer (the head all-gather's packing: route_quant);
#   head router rows skip the owner: every rank of the cluster pushes its own fp32 partial (-0.0 -> +0.0) into
#       [buffer][token][rank][q = cluster rank] of the partials region after the buffers, and the route CTAs add the
#       8 partials in rank order from +0.0 (the owner's sum, bit for bit); no fence after the pushes, the readers poll
#       the words themselves;
#   shared rows -> gate and up of one column in lanes l and l + 16: bf16(SiTU(bf16 gate) * SiTU_lin(bf16 up)).
# Role clusters, the first two of the grid (resident before any GEMV cluster): CTA t < M routes token t, CTA M + t
# quantizes it from the gathered slots (the GEMV epilogues push). Every CTA that reads the
# buffer index (the 2 M role CTAs and every GEMV CTA) signs in on flags[3] right after the read; thread 0 of token 0's
# quantization CTA waits for all of them and flips the index for the next call, long before the data it polls arrives,
# so no count sits on the role CTAs' output path.
#
# Warps of a GEMV CTA: 0 weight TMA (+ early dependent trigger), 1 grid-dependency wait, head workspace flags,
# activation TMA, 2 TMEM allocation + MMA, 3 idle, 4-7 epilogue, 8-13 exit after setup. Role CTAs: all 14 warps
# (the quantization CTA holds one 8-element vector per thread).
# =============================================================================
"""Kimi K3.1 MoE front at decode size (head GEMV + all-gather + routing + MXFP8, shared gate_up) as one kernel.

Serves MoE forwards of 1..32 rows at attention TP (the shared-expert columns up to 16 rows). The routed experts
take the front's top-16, routing weights and MXFP8 latent as a precomputed routing; the runner-sort variant
(``sort=``) also writes the TRTLLM-Gen MXFP4 runner's permutation tables of this rank's local experts, the
``prerouted`` input of the CuTe DSL W4A8 grouped GEMMs.
"""

from __future__ import annotations

import functools
import threading
from typing import Dict, Optional, Tuple

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
import torch
from cutlass import dsl_user_op
from cutlass.experimental import primitives as prims

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm.lamport_ar import (
    mbarrier_test_wait_acquire_cluster,
)
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_front import prerouted_table_sizes

from . import route_quant as _ag
from . import route_quant as _rq

NUM_EXPERTS = 896
TOP_K = 16
HIDDEN_SIZE = 3584  # the routed latent
SF_VEC_SIZE = 32
M_MAX = 8  # rows of an 8-slot launch
M_CHUNK = 32  # rows of one launch at most (16 MMA token slots, two token halves)
M_WS = _ag.M_MAX  # token slots of the head workspace layout
EMPTY_WORD = _ag.EMPTY_WORD
# The runner sort (do_sort): reuses s_key (896 token masks) and s_sigmoid (896 first-tile words) after routing
# completes, plus s_sort for the 14 warp totals. Each of the 448 threads owns two adjacent local experts (up to 896).
SORT_MAX_LOCAL = NUM_EXPERTS
SORT_WARPS = (HIDDEN_SIZE // 8) // 32
SORT_EXPERTS_PER_THREAD = -(-SORT_MAX_LOCAL // (HIDDEN_SIZE // 8))
SORT_SMEM_WORDS = (SORT_WARPS + 3) // 4 * 4
# Rows the runner sort covers (token masks are 32-bit) and the entries per thread of a 448-thread CTA.
SORT_MAX_TOKENS = 32
SORT_ENTRIES_PER_THREAD = -(-SORT_MAX_TOKENS * TOP_K // (HIDDEN_SIZE // 8))
# The runner sort's handoff buffer (launches whose route CTAs span clusters): per buffer index, one word per (row,
# rank) of a launch's top-16, EMPTY_WORD until its route CTA stores the expert id (never EMPTY_WORD).
SORT_POLL_WORDS = SORT_MAX_TOKENS * TOP_K
MAX_ROWS = SORT_MAX_TOKENS

CTA_M = 128
HALF_M = 64  # a head half-tile's rows (one round, e.g. TP16: every head k-tile of the CTA on chip before the wait)
MAX_HALF_TILES = 8  # k-tiles a head half-tile CTA can hold (its full-barrier count)
MMA_N = 8  # token slots (MMA N) of the smallest launch; 16-row launches use 16
CTA_K = 128
MMA_K = 16
TMA_K_BOX = 64
TMA_COPY_ITERS = CTA_K // TMA_K_BOX
K_BLOCKS_PER_HALF = TMA_K_BOX // MMA_K
SPLIT = 8
assert SPLIT == _ag.FRONT_SPLIT  # the router partials region is sized by the all-gather's layout
OWNERS = 4  # ranks owning 32-row slices of a tile (epilogue warps 4-7 hold TMEM lanes 32 w ..)
ROWS_PER_WARP = 32
MAX_ROUNDS = 3


def role_clusters_of(slots: int) -> int:
    """Clusters of the role CTAs of a ``slots``-row launch: a route CTA and a quantization CTA per row, or above 16 rows
    (two token halves) one CTA per row that routes and then quantizes it."""
    return (slots if slots > 16 else 2 * slots) // SPLIT


def mma_n_of(num_tokens: int) -> int:
    """MMA token slots of a launch on ``num_tokens <= M_CHUNK`` rows."""
    return 8 if num_tokens <= 8 else 16


THREADS = HIDDEN_SIZE // 8  # 448: one 8-element latent vector per thread in a quantization CTA
assert SORT_MAX_LOCAL == SORT_EXPERTS_PER_THREAD * THREADS and THREADS == SORT_WARPS * 32
ELEM_BYTES = 2
EVICT_FIRST = 0x12F0000000000000

LEADING = 16
STRIDE = 8 * TMA_K_BOX * ELEM_BYTES
A_HALF_ELEMS = CTA_M * TMA_K_BOX
STEP = (MMA_K * ELEM_BYTES) >> 4
A_BOX = A_HALF_ELEMS >> 3
STAGE_A = (CTA_M * CTA_K * ELEM_BYTES) >> 4
STAGE_AH = (HALF_M * CTA_K * ELEM_BYTES) >> 4  # a head half-tile's k-tile (16 KB)
A_BOX_H = (HALF_M * TMA_K_BOX) >> 3  # its 64-element K box (8 KB)

io_dtype = cutlass.BFloat16


def router_row_base(world: int) -> int:
    """First router row of a rank's head: its latent_down rows rounded up to whole 32-row epilogue slices (a slice is
    either latent or router rows); the rows in between are zero."""
    return -(-(HIDDEN_SIZE // world) // ROWS_PER_WARP) * ROWS_PER_WARP


def head_rows(world: int) -> int:
    return router_row_base(world) + NUM_EXPERTS // world


def head_tiles(world: int) -> int:
    return (head_rows(world) + CTA_M - 1) // CTA_M


def geometry(
    world: int, shared_cols: int, max_clusters: int, mma_n: int = MMA_N
) -> tuple[int, int, int]:
    """(head tiles, shared tiles, GEMV clusters) for this TP world and shared activation width.

    ``max_clusters``: how many clusters of SPLIT CTAs (one CTA per SM) the GPU holds at once. The role clusters and
    every GEMV cluster must fit together: the role clusters stay until the routing is done, so a GEMV cluster that
    does not fit waits for them (a 152-SM GB200 holds 15, not the 16 its 8 GPCs suggest).
    """
    ht = head_tiles(world)
    st = shared_cols // 64
    tiles = ht + st
    clusters = min(tiles, max(1, max_clusters - role_clusters_of(mma_n)))
    return ht, st, clusters


def half_geometry(
    world: int,
    shared_cols: int,
    max_clusters: int,
    k_in: int,
    ring: int,
    mma_n: int = MMA_N,
    halves: int = 1,
):
    """(head half-tiles, shared tiles, GEMV clusters) when the head fits as 64-row half-tiles in one round next to the
    shared tiles, each head CTA holding all its k-tiles in shared memory (the ring's space); else None."""
    hh = (head_rows(world) + HALF_M - 1) // HALF_M
    st = shared_cols // 64
    my_tiles = k_in // CTA_K // SPLIT
    fits = (
        (hh + st) * halves <= max_clusters - role_clusters_of(mma_n * halves)
        and my_tiles * HALF_M * CTA_K + HALF_M * TMA_K_BOX <= ring * CTA_M * CTA_K
        and my_tiles <= MAX_HALF_TILES
    )
    return (hh, st, hh + st) if fits else None


def _weight_rows(world: int, n_head_tiles: int, n_tiles: int, head_half: bool) -> int:
    """Rows of the front weight: the head padded to 128-row tiles, then the shared tiles."""
    if not head_half:
        return n_tiles * CTA_M
    return (head_tiles(world) + n_tiles - n_head_tiles) * CTA_M


def _half_plan(
    head_half: bool, world: int, n_head_tiles: int, ring: int, my_tiles: int
) -> tuple[int, int]:
    """(weight-row shift of the shared tiles, weight full/empty barriers) for the kernel's tile mode."""
    if not head_half:
        return 0, ring
    return (head_tiles(world) - n_head_tiles) * CTA_M, max(ring, my_tiles)


def supports(
    world: int, shared_cols: int, max_clusters: int, k_in: int, ring: int, mma_n: int = 16
) -> bool:
    ht, st, clusters = geometry(world, shared_cols, max_clusters, mma_n)
    k_tiles = k_in // CTA_K
    return (
        world in (4, 8, 16, 32)
        and k_in % (CTA_K * SPLIT) == 0
        and shared_cols % 64 == 0
        and ht + st <= MAX_ROUNDS * clusters
        and 1 <= ring <= k_tiles // SPLIT
        and ring * CTA_M * CTA_K * ELEM_BYTES + (k_tiles // SPLIT) * mma_n * CTA_K * ELEM_BYTES
        <= 176 * 1024
    )


def _situ(gate, up, gate_cap: float, linear_cap: float):
    """SiTU(gate) * SiTU_lin(up) in fp32 (the fused MoE's device functions)."""
    log2e = 1.4426950408889634

    def tanh_f32(v):
        e = cute.math.exp2(cute.math.abs(v) * cutlass.Float32(-2.0 * log2e), fastmath=True)
        t = (cutlass.Float32(1.0) - e) * cute.arch.rcp_approx(cutlass.Float32(1.0) + e)
        return cutlass.select_(v < cutlass.Float32(0.0), -t, t)

    sig = cute.arch.rcp_approx(
        cutlass.Float32(1.0) + cute.math.exp2(gate * cutlass.Float32(-log2e), fastmath=True)
    )
    g = cutlass.Float32(gate_cap) * tanh_f32(gate * cutlass.Float32(1.0 / gate_cap)) * sig
    u = cutlass.Float32(linear_cap) * tanh_f32(up * cutlass.Float32(1.0 / linear_cap))
    return g * u


@dsl_user_op
def _mapa_u32(smem_ptr, peer, *, loc=None, ip=None):
    """The shared::cluster address of this CTA's shared-memory location in cluster CTA ``peer``."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(), [smem_ptr.toint(loc=loc, ip=ip).ir_value(), cutlass.Int32(peer).ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", has_side_effects=False,
            is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


@dsl_user_op
def _st_async_v4_f32(dst, a, b, c, d, mbar, *, loc=None, ip=None):
    """st.async of four fp32 to a shared::cluster address, completing ``mbar`` (shared::cluster) by 16 bytes."""
    from cutlass._mlir.dialects import llvm as _llvm

    _llvm.inline_asm(
        None,
        [cutlass.Int32(dst).ir_value(loc=loc, ip=ip), cutlass.Float32(a).ir_value(loc=loc, ip=ip),
         cutlass.Float32(b).ir_value(loc=loc, ip=ip), cutlass.Float32(c).ir_value(loc=loc, ip=ip),
         cutlass.Float32(d).ir_value(loc=loc, ip=ip), cutlass.Int32(mbar).ir_value(loc=loc, ip=ip)],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$1, $2, $3, $4}, [$5];", "r,f,f,f,f,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _st_async_b32(dst, value, mbar, *, loc=None, ip=None):
    """st.async of one 32-bit word to a shared::cluster address, completing ``mbar`` (shared::cluster) by 4 bytes."""
    from cutlass._mlir.dialects import llvm as _llvm

    _llvm.inline_asm(
        None,
        [cutlass.Int32(dst).ir_value(loc=loc, ip=ip), cutlass.Int32(value).ir_value(loc=loc, ip=ip),
         cutlass.Int32(mbar).ir_value(loc=loc, ip=ip)],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];", "r,r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _mbar_test_wait_cta(mbar_smem_i32, parity, *, loc=None, ip=None):
    """Non-blocking mbarrier.test_wait.parity.acquire.cta on a CTA-local shared mbarrier."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [
                cutlass.Int32(mbar_smem_i32).ir_value(loc=loc, ip=ip),
                cutlass.Int32(parity).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\nmbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [$1], $2;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _wait_mbar_cta(bar_subview, phase):
    """Spin on a CTA-local mbarrier via test_wait (avoids TRYWAIT sleep wakeup latency)."""
    while _mbar_test_wait_cta(bar_subview.data_ptr().toint(), phase) == cutlass.Int32(0):
        pass


@dsl_user_op
def _bar_arrive_cta(
    bar_id: cutlass.Constexpr[int], thread_count: cutlass.Constexpr[int], *, loc=None, ip=None
):
    """Non-blocking CTA named-barrier arrival."""
    from cutlass._mlir.dialects import llvm as _llvm

    _llvm.inline_asm(
        None,
        [],
        f"barrier.cta.arrive {int(bar_id)}, {int(thread_count)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_shared(smem_ptr, val, *, loc=None, ip=None):
    """atom.shared.add.u32 returning the previous counter value."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared.add.u32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ballot_u32(pred, *, loc=None, ip=None):
    """vote.sync.ballot.b32 of a nonzero predicate across a full warp."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [cutlass.Int32(pred).ir_value(loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nvote.sync.ballot.b32 $0, p, 0xffffffff;\n}",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ballot_bfind_eq(a, b, *, loc=None, ip=None):
    """Highest lane index in the warp where ``a == b`` (requires at least one match)."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [cutlass.Int32(a).ir_value(loc=loc, ip=ip), cutlass.Int32(b).ir_value(loc=loc, ip=ip)],
            "{\n.reg .pred p;\n.reg .u32 m;\nsetp.eq.s32 p, $1, $2;\n"
            "vote.sync.ballot.b32 m, p, 0xffffffff;\nbfind.u32 $0, m;\n}",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lanemask_lt(*, loc=None, ip=None):
    """Bitmask of lanes strictly below this lane (%lanemask_lt)."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [],
            "mov.u32 $0, %lanemask_lt;",
            "=r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _min_max_s32(a, b, *, loc=None, ip=None):
    """Signed 32-bit (min(a, b), max(a, b))."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    res = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.i32(), _T.i32()]),
        [cutlass.Int32(a).ir_value(loc=loc, ip=ip), cutlass.Int32(b).ir_value(loc=loc, ip=ip)],
        "{\nmin.s32 $0, $2, $3;\nmax.s32 $1, $2, $3;\n}",
        "=&r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(_llvm.extractvalue(_T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Int32(_llvm.extractvalue(_T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _gt_u64_i32(hi_a, lo_a, hi_b, lo_b, *, loc=None, ip=None):
    """1 if unsigned 64-bit (hi_a, lo_a) > (hi_b, lo_b), else 0."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [
                cutlass.Int32(hi_a).ir_value(loc=loc, ip=ip),
                cutlass.Int32(lo_a).ir_value(loc=loc, ip=ip),
                cutlass.Int32(hi_b).ir_value(loc=loc, ip=ip),
                cutlass.Int32(lo_b).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b64 a, b;\n.reg .pred p;\nmov.b64 a, {$2, $1};\nmov.b64 b, {$4, $3};\n"
            "setp.gt.u64 p, a, b;\nselp.u32 $0, 1, 0, p;\n}",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_i32(val, src_lane, *, loc=None, ip=None):
    """Warp broadcast of an Int32 from ``src_lane`` across all 32 lanes."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
                cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_inclusive_sum_7(val, *, loc=None, ip=None):
    """3-step shfl.sync.up inclusive prefix sum covering lanes 0..7."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    body = "".join(
        f"shfl.sync.up.b32 t|p, x, {off}, 0, 0xffffffff;\n@p add.s32 x, x, t;\n"
        for off in (1, 2, 4)
    )
    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 x, t;\n.reg .pred p;\nmov.b32 x, $1;\n" + body + "mov.b32 $0, x;\n}",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _pack_u64(key, expert_id):
    """Pack (selection_key, expert_id) into unsigned (hi, lo) whose u64 order is (key DESC, id ASC)."""
    return (
        cutlass.Int32(key) ^ cutlass.Int32(-2147483648),
        cutlass.Int32(expert_id) ^ cutlass.Int32(-1),
    )


def _unpack_id(lo):
    return cutlass.Int32(lo) ^ cutlass.Int32(-1)


def _median7_s32(vals):
    """Exact 4th-largest (median) of 7 signed 32-bit integers via a 13-swap register network."""
    a = list(vals)
    for i, j in (
        (0, 5),
        (0, 3),
        (1, 6),
        (2, 4),
        (0, 1),
        (3, 5),
        (2, 6),
        (2, 3),
        (3, 6),
        (4, 5),
        (1, 4),
        (1, 3),
        (3, 4),
    ):
        a[i], a[j] = _min_max_s32(a[i], a[j])
    return a[3]


@cute.jit
def _rank32_vec4_ilp4(s_cand_hi, s_cand_lo, s_meta, lane):
    """Pipelined 32-item parallel rank-count sort: 8 x ld.shared.v4 + 4-way ILP u64 compares.
    Unused slots in [0..31] are zeroed (u64 0 is strictly below every real expert); writes the
    sorted top-16 expert ids to s_meta[32..47]."""
    my_h = cutlass.Int32(s_cand_hi.load(idx=lane))
    my_l = cutlass.Int32(s_cand_lo.load(idx=lane))
    hv = [s_cand_hi.load(idx=cutlass.Int32(4 * g), vector_size=4, alignment=16) for g in range(8)]
    lv = [s_cand_lo.load(idx=cutlass.Int32(4 * g), vector_size=4, alignment=16) for g in range(8)]
    r0 = cutlass.Int32(0)
    r1 = cutlass.Int32(0)
    r2 = cutlass.Int32(0)
    r3 = cutlass.Int32(0)
    for g in cutlass.range_constexpr(8):
        r0 = r0 + _gt_u64_i32(cutlass.Int32(hv[g][0]), cutlass.Int32(lv[g][0]), my_h, my_l)
        r1 = r1 + _gt_u64_i32(cutlass.Int32(hv[g][1]), cutlass.Int32(lv[g][1]), my_h, my_l)
        r2 = r2 + _gt_u64_i32(cutlass.Int32(hv[g][2]), cutlass.Int32(lv[g][2]), my_h, my_l)
        r3 = r3 + _gt_u64_i32(cutlass.Int32(hv[g][3]), cutlass.Int32(lv[g][3]), my_h, my_l)
    rk = (r0 + r1) + (r2 + r3)
    if (my_h != cutlass.Int32(0)) | (my_l != cutlass.Int32(0)):
        if rk < cutlass.Int32(TOP_K):
            s_meta.store(_unpack_id(my_l), idx=cutlass.Int32(32) + rk)


@cute.jit
def _rank64_pairs(s_cand_hi, s_cand_lo, s_meta, warp, lane):
    """Rank 64 padded (key, inverted expert id) pairs, two lanes per candidate."""
    item = warp * cutlass.Int32(16) + lane // cutlass.Int32(2)
    section = lane % cutlass.Int32(2)
    my_h = cutlass.Int32(s_cand_hi.load(idx=item))
    my_l = cutlass.Int32(s_cand_lo.load(idx=item))
    ranks = [cutlass.Int32(0) for _ in range(4)]
    for i in cutlass.range_constexpr(8):
        pos = section * cutlass.Int32(32) + cutlass.Int32(4 * i)
        hi = s_cand_hi.load(idx=pos, vector_size=4, alignment=16)
        lo = s_cand_lo.load(idx=pos, vector_size=4, alignment=16)
        for j in cutlass.range_constexpr(4):
            ranks[j] = ranks[j] + _gt_u64_i32(
                cutlass.Int32(hi[j]), cutlass.Int32(lo[j]), my_h, my_l
            )
    rank = (ranks[0] + ranks[1]) + (ranks[2] + ranks[3])
    rank = rank + cute.arch.shuffle_sync_bfly(rank, offset=1)
    if (section == cutlass.Int32(0)) & (rank < cutlass.Int32(TOP_K)):
        if (my_h != cutlass.Int32(0)) | (my_l != cutlass.Int32(0)):
            s_meta.store(_unpack_id(my_l), idx=cutlass.Int32(32) + rank)


@cute.jit
def _rank_count_dyn(s_cand_hi, s_cand_lo, s_meta, my_idx, n_items):
    """Dynamic parallel rank-count sort for 33..64 survivors; writes top-16 ids to s_meta[32..47]."""
    my_h = cutlass.Int32(s_cand_hi.load(idx=my_idx))
    my_l = cutlass.Int32(s_cand_lo.load(idx=my_idx))
    rk = cutlass.Int32(0)
    for j in cutlass.range(n_items, unroll=4):
        ch = cutlass.Int32(s_cand_hi.load(idx=j))
        cl = cutlass.Int32(s_cand_lo.load(idx=j))
        rk = rk + _gt_u64_i32(ch, cl, my_h, my_l)
    if rk < cutlass.Int32(TOP_K):
        s_meta.store(_unpack_id(my_l), idx=cutlass.Int32(32) + rk)


@cute.jit
def _top16_thresh_7w(
    k0,
    k1,
    k2,
    k3,
    e0,
    s_key,
    s_cand_hi,
    s_cand_lo,
    s_meta,
    s_eq_ids,
    warp,
    lane,
    paired: cutlass.Constexpr[bool] = False,
):
    """7-warp (224-thread) register-direct exact Top-16 over 896 keys (score DESC, expert_id ASC).

    Each thread owns 4 contiguous experts ``e0 .. e0 + 3`` in registers. Phase 1 finds the 4th
    largest lane-max per warp and takes their median ``t_lo`` (at least 4 x 4 = 16 experts satisfy
    ``key >= t_lo``). Phase 2 compacts ``key > t_lo`` via ballot/popc into ``s_cand``. Phase 3
    sorts ``<= 32`` survivors with 4-way ILP rank-count, handles ties (``n_gt < 16``) by pulling
    the lowest expert ids with ``key == t_lo``, ranks ``33..64`` in parallel, and falls back to
    ``_rq._rounds_exact`` for ``> 64`` while preserving ``s_key == 0``. Writes the sorted top-16
    expert ids to ``s_meta[32..47]`` and returns them in warp 0 lanes 0..15.
    """
    rem = cutlass.Int32(_rq.REMOVED_KEY)
    if cutlass.const_expr(paired):
        # A zero u64 sorts below every packed key, even the minimum with a real id.
        if warp < cutlass.Int32(2):
            item = warp * cutlass.Int32(32) + lane
            s_cand_hi.store(cutlass.Int32(0), idx=item)
            s_cand_lo.store(cutlass.Int32(0), idx=item)
            if item == cutlass.Int32(0):
                s_meta.store(cutlass.Int32(0), idx=cutlass.Int32(0))
    else:
        if warp == cutlass.Int32(0):
            s_cand_hi.store(cutlass.Int32(0), idx=lane)
            s_cand_lo.store(cutlass.Int32(0), idx=lane)
            if lane == cutlass.Int32(0):
                s_meta.store(cutlass.Int32(0), idx=cutlass.Int32(0))
    _, m01 = _min_max_s32(k0, k1)
    _, m23 = _min_max_s32(k2, k3)
    _, a_key = _min_max_s32(m01, m23)
    cur = a_key
    q4 = rem
    for r in cutlass.range_constexpr(4):
        v = prims.redux_sync(cur, prims.ReductionKind.MAX, _rq.FULL_MASK)
        if cutlass.const_expr(r < 3):
            wl = _ballot_bfind_eq(cur, v)
            cur = _rq._select_i32(lane == wl, rem, cur)
        else:
            q4 = v
    if lane == cutlass.Int32(0):
        s_meta.store(q4, idx=cutlass.Int32(8) + warp)

    prims.barrier_cta_sync(3, thread_count=224)

    qs = [cutlass.Int32(s_meta.load(idx=cutlass.Int32(8 + w))) for w in range(7)]
    t_lo = _median7_s32(qs)

    lt = _lanemask_lt()
    gt0 = k0 > t_lo
    gt1 = k1 > t_lo
    gt2 = k2 > t_lo
    gt3 = k3 > t_lo
    bm0 = _ballot_u32(gt0)
    bm1 = _ballot_u32(gt1)
    bm2 = _ballot_u32(gt2)
    bm3 = _ballot_u32(gt3)
    w_tot = _popc(bm0) + _popc(bm1) + _popc(bm2) + _popc(bm3)
    if w_tot > cutlass.Int32(0):
        w_base = cutlass.Int32(0)
        if lane == cutlass.Int32(0):
            w_base = _atom_add_shared(s_meta.subview(0).data_ptr(), w_tot)
        w_base = _shfl_idx_i32(w_base, cutlass.Int32(0))
        p = w_base + _popc(bm0 & lt) + _popc(bm1 & lt) + _popc(bm2 & lt) + _popc(bm3 & lt)
        for j, (kj, gtj) in enumerate(((k0, gt0), (k1, gt1), (k2, gt2), (k3, gt3))):
            if gtj:
                if p < cutlass.Int32(64):
                    ph, pl = _pack_u64(kj, e0 + cutlass.Int32(j))
                    s_cand_hi.store(ph, idx=p)
                    s_cand_lo.store(pl, idx=p)
                p = p + cutlass.Int32(1)

    prims.barrier_cta_sync(3, thread_count=224)

    n_gt = cutlass.Int32(s_meta.load(idx=cutlass.Int32(0)))
    expert = cutlass.Int32(0)
    if (n_gt >= cutlass.Int32(TOP_K)) & (n_gt <= cutlass.Int32(32)):
        if warp == cutlass.Int32(0):
            _rank32_vec4_ilp4(s_cand_hi, s_cand_lo, s_meta, lane)
            cute.arch.sync_warp()
            if lane < cutlass.Int32(TOP_K):
                expert = cutlass.Int32(s_meta.load(idx=cutlass.Int32(32) + lane))
    elif n_gt < cutlass.Int32(TOP_K):
        eq0 = k0 == t_lo
        eq1 = k1 == t_lo
        eq2 = k2 == t_lo
        eq3 = k3 == t_lo
        em0 = _ballot_u32(eq0)
        em1 = _ballot_u32(eq1)
        em2 = _ballot_u32(eq2)
        em3 = _ballot_u32(eq3)
        eq_tot = _popc(em0) + _popc(em1) + _popc(em2) + _popc(em3)
        if lane == cutlass.Int32(0):
            s_meta.store(eq_tot, idx=cutlass.Int32(1) + warp)
        if eq_tot > cutlass.Int32(0):
            pe = _popc(em0 & lt) + _popc(em1 & lt) + _popc(em2 & lt) + _popc(em3 & lt)
            for j, eqj in enumerate((eq0, eq1, eq2, eq3)):
                if eqj:
                    if pe < cutlass.Int32(TOP_K):
                        s_eq_ids.store(e0 + cutlass.Int32(j), idx=warp * cutlass.Int32(TOP_K) + pe)
                    pe = pe + cutlass.Int32(1)
        prims.barrier_cta_sync(3, thread_count=224)
        if warp == cutlass.Int32(0):
            weq = cutlass.Int32(0)
            if lane < cutlass.Int32(7):
                weq = cutlass.Int32(s_meta.load(idx=cutlass.Int32(1) + lane))
            weq_incl = _warp_inclusive_sum_7(weq)
            weq_excl = weq_incl - weq
            idx_eq = lane - n_gt
            src_w = cutlass.Int32(0)
            src_off = cutlass.Int32(0)
            for w in cutlass.range_constexpr(7):
                ws = _shfl_idx_i32(weq_excl, cutlass.Int32(w))
                wc = _shfl_idx_i32(weq, cutlass.Int32(w))
                in_w = (idx_eq >= ws) & (idx_eq < ws + wc)
                src_w = _rq._select_i32(in_w, cutlass.Int32(w), src_w)
                src_off = _rq._select_i32(in_w, idx_eq - ws, src_off)
            if (lane >= n_gt) & (lane < cutlass.Int32(TOP_K)):
                eq_id = cutlass.Int32(s_eq_ids.load(idx=src_w * cutlass.Int32(TOP_K) + src_off))
                eh, el = _pack_u64(t_lo, eq_id)
                s_cand_hi.store(eh, idx=lane)
                s_cand_lo.store(el, idx=lane)
            cute.arch.sync_warp()
            _rank32_vec4_ilp4(s_cand_hi, s_cand_lo, s_meta, lane)
            cute.arch.sync_warp()
            if lane < cutlass.Int32(TOP_K):
                expert = cutlass.Int32(s_meta.load(idx=cutlass.Int32(32) + lane))
    elif n_gt <= cutlass.Int32(64):
        if cutlass.const_expr(paired):
            if warp < cutlass.Int32(4):
                _rank64_pairs(s_cand_hi, s_cand_lo, s_meta, warp, lane)
                prims.barrier_cta_sync(4, thread_count=128)
                if warp == cutlass.Int32(0) and lane < cutlass.Int32(TOP_K):
                    expert = cutlass.Int32(s_meta.load(idx=cutlass.Int32(32) + lane))
        else:
            if warp < cutlass.Int32(2):
                idx = warp * cutlass.Int32(32) + lane
                if idx < n_gt:
                    _rank_count_dyn(s_cand_hi, s_cand_lo, s_meta, idx, n_gt)
                prims.barrier_cta_sync(4, thread_count=64)
                if warp == cutlass.Int32(0) and lane < cutlass.Int32(TOP_K):
                    expert = cutlass.Int32(s_meta.load(idx=cutlass.Int32(32) + lane))
    else:
        s_key.store((k0, k1, k2, k3), idx=e0, alignment=16)
        prims.barrier_cta_sync(3, thread_count=224)
        if warp == cutlass.Int32(0):
            expert = _rq._rounds_exact(s_key, lane)
            if lane < cutlass.Int32(TOP_K):
                s_meta.store(expert, idx=cutlass.Int32(32) + lane)
        prims.barrier_cta_sync(3, thread_count=224)
        s_key.store(
            (cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)),
            idx=e0,
            alignment=16,
        )
        prims.barrier_cta_sync(3, thread_count=224)
    return expert


@cute.jit
def _poll_logit_parts(arr, idx, stride: cutlass.Constexpr[int]):
    """Spin (no back-off) until none of the SPLIT 4-word vectors at idx + q * stride is empty, every sweep loading all
    of them at once. Returns the 4 logits, each the fp32 sum of its partials in rank order from +0.0 (the owner's
    order; a -0.0 partial pushed as +0.0 cannot change a sum that starts at +0.0), -0.0 as +0.0 (the owner's push)."""
    empty = cutlass.Int32(EMPTY_WORD)
    s0 = empty
    s1 = empty
    s2 = empty
    s3 = empty
    pending = cutlass.Boolean(True)
    while pending:
        vecs = []
        for q in cutlass.range_constexpr(SPLIT):
            vecs.append(
                arr.load(
                    idx=idx + cutlass.Int32(q * stride),
                    vector_size=4,
                    alignment=16,
                    is_volatile=True,
                )
            )
        missing = cutlass.Boolean(False)
        for q in cutlass.range_constexpr(SPLIT):
            for j in cutlass.range_constexpr(4):
                missing = missing | (cutlass.Int32(vecs[q][j]) == empty)
        if not missing:
            totals = [cutlass.Float32(0.0)] * 4
            for q in cutlass.range_constexpr(SPLIT):
                for j in cutlass.range_constexpr(4):
                    totals[j] = totals[j] + cutlass.Int32(vecs[q][j]).bitcast(cutlass.Float32)
            s0 = _ag._sanitize_f32(totals[0].bitcast(cutlass.Int32))
            s1 = _ag._sanitize_f32(totals[1].bitcast(cutlass.Int32))
            s2 = _ag._sanitize_f32(totals[2].bitcast(cutlass.Int32))
            s3 = _ag._sanitize_f32(totals[3].bitcast(cutlass.Int32))
        pending = missing
    return s0, s1, s2, s3


def _bf16_rn(v):
    """fp32 -> bf16 precision (round to nearest even), kept as fp32, in the integer domain."""
    u = v.bitcast(cutlass.Int32)
    u = u + (((u >> 16) & 1) + 0x7FFF)
    u = (u >> 16) << 16
    return u.bitcast(cutlass.Float32)


@cute.jit
def _exchange_token_halves(
    acc,
    mailbox,
    mail_full,
    buf_mc,
    shared_bits,
    tile,
    crank,
    w,
    lane,
    b,
    tp_rank,
    gate_cap: cutlass.Constexpr[float],
    linear_cap: cutlass.Constexpr[float],
):
    """Post both packets before either owner waits. Each owner reads its own lane's local store."""
    # Rank w owns tokens 0..3, rank w+4 owns 4..7. Each receives
    # seven remote vectors per row and writes its own slot locally.
    slot = (crank * cutlass.Int32(32) + lane) * cutlass.Int32(4)
    for half_idx in cutlass.range_constexpr(2):
        owner = w + cutlass.Int32(4 * half_idx)
        packet = (
            cutlass.Float32(acc[4 * half_idx]),
            cutlass.Float32(acc[4 * half_idx + 1]),
            cutlass.Float32(acc[4 * half_idx + 2]),
            cutlass.Float32(acc[4 * half_idx + 3]),
        )
        if crank != owner:
            _st_async_v4_f32(
                _mapa_u32(mailbox.subview(slot).data_ptr(), owner),
                packet[0],
                packet[1],
                packet[2],
                packet[3],
                _mapa_u32(mail_full.subview(0).data_ptr(), owner),
            )
        else:
            mailbox.store(packet, idx=slot, alignment=16)
    if (crank & cutlass.Int32(3)) == w:
        _publish_four_tokens(
            mailbox,
            mail_full,
            buf_mc,
            shared_bits,
            tile,
            crank,
            w,
            lane,
            b,
            tp_rank,
            gate_cap,
            linear_cap,
        )


@cute.jit
def _publish_four_tokens(
    mailbox,
    mail_full,
    multicast,
    shared,
    tile,
    crank,
    warp,
    lane,
    bank,
    tp_rank,
    gate_cap: cutlass.Constexpr[float],
    linear_cap: cutlass.Constexpr[float],
):
    """Reduce 32 rows of four tokens, then publish directly from registers."""
    while mbarrier_test_wait_acquire_cluster(mail_full.subview(0).data_ptr().toint(), 0) == 0:
        pass
    sums = [cutlass.Float32(0.0)] * 4
    for peer in cutlass.range_constexpr(SPLIT):
        v = mailbox.load(
            idx=lane * cutlass.Int32(4) + cutlass.Int32(peer * 128),
            vector_size=4,
            alignment=16,
        )
        for j in cutlass.range_constexpr(4):
            sums[j] = sums[j] + cutlass.Float32(v[j])
    token0 = crank & cutlass.Int32(4)
    if tile < cutlass.Int32(5):
        # Wire order is [bank, token, TP rank, 112 latent words | 56 logits].
        slot = _ag.slot_words(16)
        base = (bank * cutlass.Int32(M_WS * 16) + token0 * cutlass.Int32(16) + tp_rank) * slot
        row = tile * cutlass.Int32(64) + warp * cutlass.Int32(32)
        if row >= cutlass.Int32(224):
            expert = row + lane - cutlass.Int32(224)
            if expert < cutlass.Int32(56):
                for j in cutlass.range_constexpr(4):
                    word = _ag._sanitize_f32(sums[j].bitcast(cutlass.Int32))
                    multicast.store(word, idx=base + cutlass.Int32(j * 16 * slot + 112) + expert)
        else:
            # A pair of lanes exchanges its even/odd rows for two tokens each.
            odd = (lane & cutlass.Int32(1)) != cutlass.Int32(0)
            word0 = base + ((row + lane) >> cutlass.Int32(1))
            for j in cutlass.range_constexpr(2):
                send = cutlass.Float32(cutlass.select_(odd, sums[j], sums[j + 2]))
                other = cute.arch.shuffle_sync_bfly(send, offset=1)
                lo = cutlass.Float32(cutlass.select_(odd, other, sums[j]))
                hi = cutlass.Float32(cutlass.select_(odd, sums[j + 2], other))
                word = _ag._sanitize_bf16x2(_ag._pack_bf16x2(hi, lo))
                tok = cutlass.select_(odd, cutlass.Int32(j + 2), cutlass.Int32(j))
                multicast.store(word, idx=word0 + tok * cutlass.Int32(16 * slot))
    else:
        # Gate/up are the same 16-lane pairs for both four-token owners.
        high = lane >= cutlass.Int32(16)
        col = (tile - cutlass.Int32(5)) * cutlass.Int32(64)
        col = col + warp * cutlass.Int32(16) + (lane & cutlass.Int32(15))
        for j in cutlass.range_constexpr(2):
            send = cutlass.Float32(cutlass.select_(high, sums[j], sums[j + 2]))
            other = cute.arch.shuffle_sync_bfly(send, offset=16)
            gate = cutlass.Float32(cutlass.select_(high, other, sums[j]))
            up = cutlass.Float32(cutlass.select_(high, sums[j + 2], other))
            out = _bf16_rn(_situ(_bf16_rn(gate), _bf16_rn(up), gate_cap, linear_cap))
            tok = token0 + cutlass.select_(high, cutlass.Int32(j + 2), cutlass.Int32(j))
            shared.store(
                cutlass.Int16(out.bitcast(cutlass.Int32) >> 16), idx=tok * cutlass.Int32(384) + col
            )


@cute.kernel
def moe_front_kernel(
    tma_desc_w: cutlass.GridConstant[cuda.TensorMap],  # W [N, K] bf16, 5-D, one call per k-tile
    tma_desc_w64: cutlass.GridConstant[
        cuda.TensorMap
    ],  # the same W with a 64-row box (head half-tiles)
    tma_desc_x: cutlass.GridConstant[cuda.TensorMap],  # x [M, K] bf16, box 64 x 8
    bias: cutlass.Array,  # fp32 [896]
    buf_uc: cutlass.Array,  # int32 words of this rank's head buffers
    buf_mc: cutlass.Array,  # int32 words of their multicast mapping
    flags: cutlass.Array,  # int32 [0] this call's buffer, [1] 8-slot route CTAs done, [3] CTAs that read [0]
    topk_ids: cutlass.Array,  # int32 [M * 16]
    topk_weight_bits: cutlass.Array,  # int16 view of bf16 [M * 16]
    quant_words: cutlass.Array,  # int32 view of e4m3 [M, 3584] (MXFP8) or packed e2m1 [M, 1792] (nvfp4)
    scales: cutlass.Array,  # uint8 [M * 112] (MXFP8) or [M * 224] (nvfp4)
    sf_scale_words: cutlass.Array,  # int32 view of the fp32 NVFP4 global scale [1] (nvfp4; else unread)
    shared_bits: cutlass.Array,  # int16 view of bf16 [M, shared_cols]
    sort_ids: cutlass.Array,  # int32 [sort_tokens * 16] every row's top-16 (this call's rows are the last ones)
    sort_e2p: cutlass.Array,  # int32 [sort_tokens * 16] expanded_idx_to_permuted_idx (do_sort)
    sort_p2t: cutlass.Array,  # int32 permuted_idx_to_token_idx
    sort_total: cutlass.Array,  # int32 [1] total_num_padded_tokens
    sort_tile_expert: cutlass.Array,  # int32 cta_idx_xy_to_batch_idx
    sort_tile_limit: cutlass.Array,  # int32 cta_idx_xy_to_mn_limit
    sort_num_tiles: cutlass.Array,  # int32 [1] num_non_exiting_ctas
    num_tokens: cutlass.Int32,
    tp_rank: cutlass.Int32,
    routed_scaling_factor: cutlass.Float64,
    local_offset: cutlass.Int32,
    local_num: cutlass.Int32,
    tile_log2: cutlass.Int32,
    sort_tokens: cutlass.Int32,
    sort_poll: cutlass.Array,  # int32 [2 * SORT_POLL_WORDS] handoff of a 16-slot or fused launch's top-16
    world: cutlass.Constexpr[int],
    shared_cols: cutlass.Constexpr[int],
    n_head_tiles: cutlass.Constexpr[int],
    n_tiles: cutlass.Constexpr[int],
    gemv_clusters: cutlass.Constexpr[int],
    k_in: cutlass.Constexpr[int],
    ring: cutlass.Constexpr[int],
    gate_cap: cutlass.Constexpr[float],
    linear_cap: cutlass.Constexpr[float],
    head_half: cutlass.Constexpr[bool],
    do_sort: cutlass.Constexpr[bool],
    mma_n: cutlass.Constexpr[int],
    halves: cutlass.Constexpr[int],
    nvfp4: cutlass.Constexpr[bool],
    half_mail: cutlass.Constexpr[bool],
    tp8_verify: cutlass.Constexpr[bool],
):
    WL = HIDDEN_SIZE // world
    # The first router row: WL unless WL is not a multiple of 32 rows (32 ranks: 112 -> 128).
    RB = router_row_base(world)
    WE = NUM_EXPERTS // world
    LV = WL // 8
    EV = WE // 4
    SLOT = (LV + EV) * 4
    BUF = M_WS * world * SLOT
    PBASE = (
        _ag.BUFFERS * BUF
    )  # the router logits' split-K partials, after the buffers: [buffer][token][rank][q][WE]
    k_tiles = k_in // CTA_K
    my_tiles = k_tiles // SPLIT
    rounds_max = (n_tiles + gemv_clusters - 1) // gemv_clusters
    # Token slots of this launch (the MMA N): 8 or 16; the route + quantization CTAs of 2 * mma_n roles come first.
    role_clusters = role_clusters_of(mma_n * halves)
    tmem_cols = 32 if rounds_max * mma_n <= 32 else 64
    b_half_elems = mma_n * TMA_K_BOX
    b_box = b_half_elems >> 3
    stage_b = (mma_n * CTA_K * ELEM_BYTES) >> 4
    # head_half (one round): clusters < n_head_tiles each own a 64-row head half-tile and hold all its k-tiles; the
    # shared tiles' weight rows start after the 128-row-padded head, hence the row shift for tiles >= n_head_tiles.
    row_shift, nbar = _half_plan(head_half, world, n_head_tiles, ring, my_tiles)

    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    warp_id = cute.arch.warp_idx()
    lane = tx % 32
    crank = cute.arch.block_idx_in_cluster()
    role_or_gemv = bx // cutlass.Int32(SPLIT)
    if cutlass.const_expr(tp8_verify and halves == 2 and gemv_clusters == n_head_tiles):
        # The TP8 head fits in one wave. Start both halves of three weight tiles
        # before the role clusters. The first two tiles contain the router logits.
        if role_or_gemv < cutlass.Int32(6):
            role_or_gemv = role_or_gemv + cutlass.Int32(role_clusters)
        elif role_or_gemv < cutlass.Int32(6 + role_clusters):
            role_or_gemv = role_or_gemv - cutlass.Int32(6)
    is_gemv = role_or_gemv >= cutlass.Int32(role_clusters)
    cluster = role_or_gemv - cutlass.Int32(role_clusters)
    tok0 = cutlass.Int32(0)
    if cutlass.const_expr(tp8_verify and halves == 2 and gemv_clusters == n_head_tiles):
        # Pair both token halves on the same weight tile. Start with the tiles that contain router logits.
        tok0 = (cluster % cutlass.Int32(2)) * cutlass.Int32(mma_n)
        cluster = (cluster // cutlass.Int32(2) + cutlass.Int32(RB // CTA_M)) % cutlass.Int32(
            gemv_clusters
        )
    elif cutlass.const_expr(halves > 1):
        tok0 = (cluster // cutlass.Int32(gemv_clusters)) * cutlass.Int32(mma_n)
        cluster = cluster % cutlass.Int32(gemv_clusters)
    tma_ptr_w = tma_desc_w.get_ptr()
    tma_ptr_w64 = tma_desc_w64.get_ptr()
    # A GEMV CTA of a head half-tile (head_half: one round, the head in 64-row tiles on the first clusters).
    head_cta = cutlass.Boolean(False)
    stream_cta = cutlass.Boolean(True)  # its k-tiles stream through the ring
    if cutlass.const_expr(head_half):
        head_cta = cluster < cutlass.Int32(n_head_tiles)
        stream_cta = cluster >= cutlass.Int32(n_head_tiles)
    tma_ptr_x = tma_desc_x.get_ptr()

    smem_a = cutlass.Array(
        io_dtype, ring * CTA_M * CTA_K, space=cutlass.AddressSpace.smem, alignment=1024
    )
    smem_b = cutlass.Array(
        io_dtype, my_tiles * mma_n * CTA_K, space=cutlass.AddressSpace.smem, alignment=1024
    )
    tma_full = cutlass.Array(cutlass.Int64, nbar, space=cutlass.AddressSpace.smem, alignment=8)
    mma_done = cutlass.Array(cutlass.Int64, nbar, space=cutlass.AddressSpace.smem, alignment=8)
    act_full = cutlass.Array(cutlass.Int64, my_tiles, space=cutlass.AddressSpace.smem, alignment=8)
    flags_ready = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    acc_done = cutlass.Array(
        cutlass.Int64, MAX_ROUNDS, space=cutlass.AddressSpace.smem, alignment=8
    )
    mail_full = cutlass.Array(
        cutlass.Int64, MAX_ROUNDS, space=cutlass.AddressSpace.smem, alignment=8
    )
    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)
    # [round][source rank][row of the owned slice][token] fp32 partials.
    mail_n = 4 if half_mail else mma_n
    mailbox = cutlass.Array(
        cutlass.Float32,
        rounds_max * SPLIT * ROWS_PER_WARP * mail_n,
        space=cutlass.AddressSpace.smem,
        alignment=16,
    )
    s_flags = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    # The owner warp's reduced rows [row][token], for the vector pushes.
    s_rows = cutlass.Array(
        cutlass.Float32,
        OWNERS * ROWS_PER_WARP * mma_n,
        space=cutlass.AddressSpace.smem,
        alignment=16,
    )
    s_key = cutlass.Array(cutlass.Int32, NUM_EXPERTS, space=cutlass.AddressSpace.smem, alignment=16)
    s_sigmoid = cutlass.Array(
        cutlass.Float32, NUM_EXPERTS, space=cutlass.AddressSpace.smem, alignment=16
    )
    # Separate tile offsets keep s_sigmoid intact so warp 7 computes token 0's routing weights in
    # parallel with _runner_sort.
    s_tiles = cutlass.Array(
        cutlass.Int32, NUM_EXPERTS, space=cutlass.AddressSpace.smem, alignment=16
    )
    s_sort = cutlass.Array(cutlass.Int32, 32, space=cutlass.AddressSpace.smem, alignment=16)
    s_active = cutlass.Array(cutlass.Int32, 32, space=cutlass.AddressSpace.smem, alignment=16)
    s_cand_hi = cutlass.Array(cutlass.Int32, 64, space=cutlass.AddressSpace.smem, alignment=16)
    s_cand_lo = cutlass.Array(cutlass.Int32, 64, space=cutlass.AddressSpace.smem, alignment=16)
    s_meta = cutlass.Array(cutlass.Int32, 48, space=cutlass.AddressSpace.smem, alignment=16)
    s_eq_ids = cutlass.Array(cutlass.Int32, 112, space=cutlass.AddressSpace.smem, alignment=16)
    tok0_wt_bar = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    # 8-slot launches reduce router split-K partials inside the GEMV cluster (8x less NVLink/L2 traffic);
    # 16-slot launches push raw split-K partials directly to PBASE.
    rcr = mma_n * halves <= SPLIT
    # cluster_sort (an 8-slot launch: the route CTAs are role cluster 0, token t's on cluster rank t): with every row
    # of the sort in this launch, the route CTAs st.async their top-16 into token 0's route CTA's s_sort_ids, which
    # waits on sort_bar for the bytes instead of polling a global count and reloading the top-16.
    cluster_sort = do_sort and mma_n * halves == SPLIT
    paired = tp8_verify or (cluster_sort and nvfp4 and world == 16 and mma_n == 8 and halves == 1)
    s_sort_ids = cutlass.Array(
        cutlass.Int32, M_MAX * TOP_K, space=cutlass.AddressSpace.smem, alignment=16
    )
    sort_bar = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    sort_in_smem = cutlass.Boolean(False)
    if cutlass.const_expr(cluster_sort):
        sort_in_smem = sort_tokens == num_tokens

    if not is_gemv:
        if (
            role_or_gemv == cutlass.Int32(0)
            and crank == cutlass.Int32(0)
            and tx == cutlass.Int32(0)
        ):
            if cutlass.const_expr(do_sort):
                prims.mbarrier_init(tok0_wt_bar, 1)
            if cutlass.const_expr(cluster_sort):
                # Count = 2: 1 from init expect_tx (remote st.async bytes), 1 from token 0 warp 0 arrive.
                prims.mbarrier_init(sort_bar, 2)
                if sort_in_smem:
                    prims.mbarrier_arrive_expect_tx(
                        sort_bar, (num_tokens - cutlass.Int32(1)) * cutlass.Int32(TOP_K * 4)
                    )
    if is_gemv:
        if warp_id == 0:
            prims.prefetch_tensormap(tma_ptr_w)
            if cutlass.const_expr(head_half):
                prims.prefetch_tensormap(tma_ptr_w64)
            prims.prefetch_tensormap(tma_ptr_x)
            if prims.elect_sync():
                for s in cutlass.range_constexpr(nbar):
                    prims.mbarrier_init(tma_full.subview(s), 1)
                    prims.mbarrier_init(mma_done.subview(s), 1)
                for ab in cutlass.range_constexpr(my_tiles):
                    prims.mbarrier_init(act_full.subview(ab), 1)
                prims.mbarrier_init(flags_ready, 1)
                for r in cutlass.range_constexpr(MAX_ROUNDS):
                    prims.mbarrier_init(acc_done.subview(r), 1)
                    # The seven remote ranks' partials of the owned 32 rows x mail_n tokens arrive by
                    # st.async; the phase completes on their bytes (expected here, before the cluster forms).
                    prims.mbarrier_init(mail_full.subview(r), 1)
                    prims.mbarrier_arrive_expect_tx(
                        mail_full.subview(r), (SPLIT - 1) * ROWS_PER_WARP * mail_n * 4
                    )
        if warp_id == 2:
            prims.tcgen05_alloc(tmem_ptr_i32, tmem_cols)
            prims.tcgen05_relinquish_alloc_permit()
    prims.fence_mbarrier_init()
    # Cluster formation: the peers' shared memory and barriers are addressable from here on.
    prims.barrier_cluster_arrive_relaxed()
    prims.barrier_cluster_wait()
    prims.barrier_cta_sync(0)
    if is_gemv:
        tmem_ptr = cutlass.inttoptr(tmem_ptr_i32.load(), 6, cutlass.Int32)
        if warp_id == 0:
            # =================================================================
            # Weight TMA: fill the ring, prefetch every later k-tile of both
            # rounds into L2, all before any wait; then refill as MMAs finish.
            # Shared clusters defer weight TMA until flags_ready so head and
            # activation TMAs are not queued behind cold shared weights.
            # =================================================================
            if prims.elect_sync():
                if head_cta:
                    # A head half-tile: every k-tile of the rank, 64-row boxes 16 KB apart; nothing loads later.
                    mh = cluster * cutlass.Int32(HALF_M)
                    for hi in cutlass.range_constexpr(my_tiles):
                        kh = crank + cutlass.Int32(hi * SPLIT)
                        prims.mbarrier_arrive_expect_tx(
                            tma_full.subview(hi), HALF_M * CTA_K * ELEM_BYTES
                        )
                        prims.cp_async_bulk_tensor_shared_cta_global(
                            smem_a.subview(hi * HALF_M * CTA_K),
                            tma_ptr_w64,
                            (cutlass.Int32(0), mh, kh * cutlass.Int32(TMA_COPY_ITERS), cutlass.Int32(0),
                             cutlass.Int32(0)),
                            tma_full.subview(hi),
                            l2_cache_hint=EVICT_FIRST,
                        )  # fmt: skip
                else:
                    if cutlass.const_expr(shared_cols > 0):
                        if cluster >= cutlass.Int32(n_head_tiles):
                            _wait_mbar_cta(flags_ready.subview(0), 0)
                    m0 = cluster * cutlass.Int32(CTA_M) + cutlass.Int32(row_shift)
                    for i in cutlass.range_constexpr(ring):
                        k = crank + cutlass.Int32(i * SPLIT)
                        prims.mbarrier_arrive_expect_tx(
                            tma_full.subview(i), CTA_M * CTA_K * ELEM_BYTES
                        )
                        prims.cp_async_bulk_tensor_shared_cta_global(
                            smem_a.subview(i * CTA_M * CTA_K),
                            tma_ptr_w,
                            (
                                cutlass.Int32(0),
                                m0,
                                k * cutlass.Int32(TMA_COPY_ITERS),
                                cutlass.Int32(0),
                                cutlass.Int32(0),
                            ),
                            tma_full.subview(i),
                            l2_cache_hint=EVICT_FIRST,
                        )
                    for rd in cutlass.range_constexpr(rounds_max):
                        tile = cluster + cutlass.Int32(rd * gemv_clusters)
                        if tile < cutlass.Int32(n_tiles):
                            first = ring if rd == 0 else 0
                            for i in range(first, my_tiles):
                                k = crank + i * cutlass.Int32(SPLIT)
                                prims.cp_async_bulk_tensor_prefetch(
                                    tma_ptr_w,
                                    [cutlass.Int32(0), tile * cutlass.Int32(CTA_M) + cutlass.Int32(row_shift),
                                     k * cutlass.Int32(TMA_COPY_ITERS), cutlass.Int32(0), cutlass.Int32(0)],
                                    [],
                                )  # fmt: skip
            # Dependents may launch now; they wait for this whole grid before reading its outputs.
            prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)
            if prims.elect_sync():
                if stream_cta:
                    stage = cutlass.Int32(0)
                    phase = cutlass.Int32(0)
                    seq = cutlass.Int32(0)  # k-tiles issued so far, over the rounds
                    for rd in cutlass.range_constexpr(rounds_max):
                        tile = cluster + cutlass.Int32(rd * gemv_clusters)
                        if tile < cutlass.Int32(n_tiles):
                            for i in range(my_tiles):
                                if seq >= cutlass.Int32(ring):
                                    _wait_mbar_cta(mma_done.subview(stage), phase)
                                    k = crank + i * cutlass.Int32(SPLIT)
                                    prims.mbarrier_arrive_expect_tx(
                                        tma_full.subview(stage), CTA_M * CTA_K * ELEM_BYTES
                                    )
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        smem_a.subview(stage * cutlass.Int32(CTA_M * CTA_K)),
                                        tma_ptr_w,
                                        (cutlass.Int32(0), tile * cutlass.Int32(CTA_M) + cutlass.Int32(row_shift),
                                         k * cutlass.Int32(TMA_COPY_ITERS),
                                         cutlass.Int32(0), cutlass.Int32(0)),
                                        tma_full.subview(stage),
                                        l2_cache_hint=EVICT_FIRST,
                                    )  # fmt: skip
                                seq = seq + cutlass.Int32(1)
                                stage = stage + cutlass.Int32(1)
                                if stage == cutlass.Int32(ring):
                                    stage = cutlass.Int32(0)
                                    if seq > cutlass.Int32(ring):
                                        phase = phase ^ cutlass.Int32(1)
        elif warp_id == 1:
            # =================================================================
            # Grid dependency, per-k-tile activation TMA, then head workspace flags.
            # =================================================================
            prims.griddepcontrol(prims.GridDepAction.WAIT)
            if prims.elect_sync():
                for i in cutlass.range_constexpr(my_tiles):
                    k = crank + cutlass.Int32(i * SPLIT)
                    prims.mbarrier_arrive_expect_tx(act_full.subview(i), mma_n * CTA_K * ELEM_BYTES)
                    for half in cutlass.range_constexpr(TMA_COPY_ITERS):
                        prims.cp_async_bulk_tensor_shared_cta_global(
                            smem_b.subview(i * mma_n * CTA_K + half * b_half_elems),
                            tma_ptr_x,
                            (
                                k * cutlass.Int32(CTA_K) + cutlass.Int32(half * TMA_K_BOX),
                                tok0,
                            ),
                            act_full.subview(i),
                        )
                # The buffer index is for the epilogue's pushes, microseconds later: read it once x's loads are
                # issued, so they do not wait for its round trip.
                s_flags.store(flags.load(idx=0, is_volatile=True), idx=0)
                _red_add_release(flags.data_ptr(3).toint(), cutlass.Int32(1))
                prims.mbarrier_arrive(flags_ready)
        elif warp_id == 2:
            # =================================================================
            # MMA: per round, the rank's k-tiles into that round's accumulator.
            # =================================================================
            idesc = prims.Tcgen05InstrDesc.build(
                c_dtype=cutlass.Float32,
                a_dtype=io_dtype,
                b_dtype=io_dtype,
                n_dim=mma_n,
                m_dim=CTA_M,
            )
            desc_a_base = prims.Tcgen05SmemDesc.build(
                start_address=smem_a, leading_byte_offset=LEADING, stride_byte_offset=STRIDE,
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            )  # fmt: skip
            desc_b_base = prims.Tcgen05SmemDesc.build(
                start_address=smem_b, leading_byte_offset=LEADING, stride_byte_offset=STRIDE,
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            )  # fmt: skip
            if head_cta:
                # A head half-tile: all its k-tiles are in (16 KB apart, 8 KB per 64-element K box). The MMA stays
                # M 128: rows 64-127 read the next box (or the pad) and land in accumulator rows nobody reads.
                acc_h = cutlass.inttoptr(tmem_ptr_i32.load(), 6, cutlass.Int32)
                for hi in cutlass.range_constexpr(my_tiles):
                    _wait_mbar_cta(act_full.subview(hi), 0)
                    _wait_mbar_cta(tma_full.subview(hi), 0)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    for kh in cutlass.range_constexpr(TMA_COPY_ITERS * K_BLOCKS_PER_HALF):
                        desc_ah = desc_a_base + (
                            hi * cutlass.Int32(STAGE_AH)
                            + cutlass.Int32(
                                (kh // K_BLOCKS_PER_HALF) * A_BOX_H
                                + (kh % K_BLOCKS_PER_HALF) * STEP
                            )
                        )
                        desc_bh = desc_b_base + (
                            hi * cutlass.Int32(stage_b)
                            + cutlass.Int32(
                                (kh // K_BLOCKS_PER_HALF) * b_box + (kh % K_BLOCKS_PER_HALF) * STEP
                            )
                        )
                        accumulate_h = cutlass.Boolean(True)
                        if cutlass.const_expr(kh == 0):
                            accumulate_h = hi > cutlass.Int32(0)
                        if prims.elect_sync():
                            prims.tcgen05_mma(
                                prims.Tcgen05MMAKind.F16, prims.CTAGroup.CTA_1, acc_h, desc_ah, desc_bh, idesc,
                                accumulate_h,
                            )  # fmt: skip
                if prims.elect_sync():
                    prims.tcgen05_commit(acc_done.subview(0))
            else:
                stage = cutlass.Int32(0)
                phase = cutlass.Int32(0)
                for rd in cutlass.range_constexpr(rounds_max):
                    tile = cluster + cutlass.Int32(rd * gemv_clusters)
                    if tile < cutlass.Int32(n_tiles):
                        acc = cutlass.inttoptr(
                            tmem_ptr_i32.load() + cutlass.Int32(rd * mma_n), 6, cutlass.Int32
                        )
                        for i in cutlass.range_constexpr(my_tiles):
                            if cutlass.const_expr(rd == 0):
                                _wait_mbar_cta(act_full.subview(i), 0)
                            _wait_mbar_cta(tma_full.subview(stage), phase)
                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                            for kb in cutlass.range_constexpr(TMA_COPY_ITERS * K_BLOCKS_PER_HALF):
                                box = kb // K_BLOCKS_PER_HALF
                                within = kb % K_BLOCKS_PER_HALF
                                desc_a = desc_a_base + (
                                    stage * cutlass.Int32(STAGE_A)
                                    + cutlass.Int32(box * A_BOX + within * STEP)
                                )
                                desc_b = desc_b_base + (
                                    i * cutlass.Int32(stage_b)
                                    + cutlass.Int32(box * b_box + within * STEP)
                                )
                                accumulate = cutlass.Boolean(True)
                                if cutlass.const_expr(kb == 0):
                                    accumulate = i > cutlass.Int32(0)
                                if prims.elect_sync():
                                    prims.tcgen05_mma(
                                        prims.Tcgen05MMAKind.F16, prims.CTAGroup.CTA_1, acc, desc_a, desc_b, idesc,
                                        accumulate,
                                    )  # fmt: skip
                            if prims.elect_sync():
                                prims.tcgen05_commit(mma_done.subview(stage))
                            stage = stage + cutlass.Int32(1)
                            if stage == cutlass.Int32(ring):
                                stage = cutlass.Int32(0)
                                phase = phase ^ cutlass.Int32(1)
                        if prims.elect_sync():
                            prims.tcgen05_commit(acc_done.subview(rd))
        elif warp_id >= 4 and warp_id < 8:
            # =================================================================
            # Epilogue: per round, TMEM -> registers, push to / reduce at the
            # row owner; the owner pushes the head slice or writes the shared
            # activation.
            # =================================================================
            w = warp_id - 4  # TMEM lanes 32 w ..: tile rows owned by rank w
            # flags_ready orders warp 1's store of the buffer index before this read.
            _wait_mbar_cta(flags_ready.subview(0), 0)
            b = s_flags.load(idx=0)
            slot_row = lane * cutlass.Int32(mma_n)
            # A head half-tile's rows are TMEM lanes 0-63 (warps 4-5); warps 6-7 hold garbage rows and sit out.
            live = cutlass.Boolean(True)
            if cutlass.const_expr(head_half):
                live = stream_cta | (w < cutlass.Int32(2))
            for rd in cutlass.range_constexpr(rounds_max):
                tile = cluster + cutlass.Int32(rd * gemv_clusters)
                if (tile < cutlass.Int32(n_tiles)) & live:
                    _wait_mbar_cta(acc_done.subview(rd), 0)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    acc = prims.tcgen05_ld(
                        "32x32b",
                        cutlass.inttoptr(
                            tmem_ptr_i32.load() + cutlass.Int32(rd * mma_n), 6, cutlass.Float32
                        ),
                        num=mma_n,
                    )
                    prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                    box_base = cutlass.Int32(rd * SPLIT * ROWS_PER_WARP * mma_n)
                    tile_row = cutlass.select_(
                        head_cta, tile * cutlass.Int32(HALF_M), tile * cutlass.Int32(CTA_M)
                    )
                    row0 = cutlass.Int32(tile_row) + w * cutlass.Int32(ROWS_PER_WARP)
                    srow0 = w * cutlass.Int32(ROWS_PER_WARP)
                    if cutlass.const_expr(half_mail):
                        _exchange_token_halves(
                            acc,
                            mailbox,
                            mail_full,
                            buf_mc,
                            shared_bits,
                            tile,
                            crank,
                            w,
                            lane,
                            b,
                            tp_rank,
                            gate_cap,
                            linear_cap,
                        )
                    elif cutlass.const_expr(not rcr) and (tile < cutlass.Int32(n_head_tiles)) & (
                        row0 >= cutlass.Int32(RB)
                    ):
                        # 16-slot router rows: every rank of the cluster pushes its own split-K partial
                        # into slot [crank] of the partials region; route CTAs add the 8 in rank order.
                        pe0 = row0 - cutlass.Int32(RB)
                        if pe0 < cutlass.Int32(WE):
                            for tt in cutlass.range_constexpr(mma_n):
                                s_rows.store(
                                    cutlass.Float32(acc[tt]),
                                    idx=(srow0 + lane) * cutlass.Int32(mma_n) + cutlass.Int32(tt),
                                )
                            cute.arch.sync_warp()
                            for ph in cutlass.range_constexpr(mma_n // 4):
                                ppair = lane + cutlass.Int32(ph * 32)
                                ptok = ppair // cutlass.Int32(8)
                                pvec = ppair % cutlass.Int32(8)
                                pe = pe0 + pvec * cutlass.Int32(4)
                                if ptok + tok0 < num_tokens:
                                    if pe < cutlass.Int32(WE):
                                        pwords = []
                                        for pp in cutlass.range_constexpr(4):
                                            pval = cutlass.Float32(
                                                s_rows.load(
                                                    idx=(
                                                        srow0
                                                        + pvec * cutlass.Int32(4)
                                                        + cutlass.Int32(pp)
                                                    )
                                                    * cutlass.Int32(mma_n)
                                                    + ptok
                                                )
                                            )
                                            pwords.append(
                                                _ag._sanitize_f32(pval.bitcast(cutlass.Int32))
                                            )
                                        pdst = (
                                            cutlass.Int32(PBASE)
                                            + (
                                                (b * cutlass.Int32(M_WS) + ptok + tok0)
                                                * cutlass.Int32(world)
                                                + tp_rank
                                            )
                                            * cutlass.Int32(SPLIT * WE)
                                            + crank * cutlass.Int32(WE)
                                            + pe
                                        )
                                        buf_mc.store(
                                            (pwords[0], pwords[1], pwords[2], pwords[3]),
                                            idx=pdst,
                                            alignment=16,
                                        )
                    elif w != crank:
                        base = box_base + crank * cutlass.Int32(ROWS_PER_WARP * mma_n) + slot_row
                        bar = _mapa_u32(mail_full.subview(rd).data_ptr(), w)
                        for h in cutlass.range_constexpr(mma_n // 4):
                            _st_async_v4_f32(
                                _mapa_u32(mailbox.subview(base + cutlass.Int32(4 * h)).data_ptr(), w),
                                cutlass.Float32(acc[4 * h]), cutlass.Float32(acc[4 * h + 1]),
                                cutlass.Float32(acc[4 * h + 2]), cutlass.Float32(acc[4 * h + 3]), bar,
                            )  # fmt: skip
                    else:
                        while (
                            mbarrier_test_wait_acquire_cluster(
                                mail_full.subview(rd).data_ptr().toint(), 0
                            )
                            == 0
                        ):
                            pass
                        tot = [cutlass.Float32(0.0)] * mma_n
                        for h in cutlass.range_constexpr(mma_n // 4):
                            t0_v = cutlass.Float32(0.0)
                            t1_v = cutlass.Float32(0.0)
                            t2_v = cutlass.Float32(0.0)
                            t3_v = cutlass.Float32(0.0)
                            for q in cutlass.range_constexpr(SPLIT):
                                vec = mailbox.load(
                                    idx=box_base
                                    + cutlass.Int32(q * ROWS_PER_WARP * mma_n)
                                    + slot_row
                                    + cutlass.Int32(4 * h),
                                    vector_size=4,
                                    alignment=16,
                                )
                                is_me = crank == cutlass.Int32(q)
                                t0_v = t0_v + cutlass.Float32(
                                    cutlass.select_(
                                        is_me,
                                        cutlass.Float32(acc[4 * h + 0]),
                                        cutlass.Float32(vec[0]),
                                    )
                                )
                                t1_v = t1_v + cutlass.Float32(
                                    cutlass.select_(
                                        is_me,
                                        cutlass.Float32(acc[4 * h + 1]),
                                        cutlass.Float32(vec[1]),
                                    )
                                )
                                t2_v = t2_v + cutlass.Float32(
                                    cutlass.select_(
                                        is_me,
                                        cutlass.Float32(acc[4 * h + 2]),
                                        cutlass.Float32(vec[2]),
                                    )
                                )
                                t3_v = t3_v + cutlass.Float32(
                                    cutlass.select_(
                                        is_me,
                                        cutlass.Float32(acc[4 * h + 3]),
                                        cutlass.Float32(vec[3]),
                                    )
                                )
                            tot[4 * h + 0] = t0_v
                            tot[4 * h + 1] = t1_v
                            tot[4 * h + 2] = t2_v
                            tot[4 * h + 3] = t3_v
                        if tile < cutlass.Int32(n_head_tiles):
                            # Head: stage the warp's 32 rows x mma_n tokens, then 16-byte vectors to every rank.
                            for t in cutlass.range_constexpr(mma_n):
                                s_rows.store(
                                    tot[t],
                                    idx=(w * cutlass.Int32(ROWS_PER_WARP) + lane)
                                    * cutlass.Int32(mma_n)
                                    + cutlass.Int32(t),
                                )
                            cute.arch.sync_warp()
                            if cutlass.const_expr(rcr) and (row0 >= cutlass.Int32(RB)):
                                # Reduced router logits into the head buffer's logit sub-slot [LV*4 .. SLOT).
                                pe0 = row0 - cutlass.Int32(RB)
                                if pe0 < cutlass.Int32(WE):
                                    for ph in cutlass.range_constexpr(mma_n // 4):
                                        ppair = lane + cutlass.Int32(ph * 32)
                                        ptok = ppair // cutlass.Int32(8)
                                        pvec = ppair % cutlass.Int32(8)
                                        pe = pe0 + pvec * cutlass.Int32(4)
                                        if ptok + tok0 < num_tokens:
                                            if pe < cutlass.Int32(WE):
                                                pwords = []
                                                for pp in cutlass.range_constexpr(4):
                                                    pval = cutlass.Float32(
                                                        s_rows.load(
                                                            idx=(
                                                                srow0
                                                                + pvec * cutlass.Int32(4)
                                                                + cutlass.Int32(pp)
                                                            )
                                                            * cutlass.Int32(mma_n)
                                                            + ptok
                                                        )
                                                    )
                                                    pwords.append(
                                                        _ag._sanitize_f32(
                                                            pval.bitcast(cutlass.Int32)
                                                        )
                                                    )
                                                dst = (
                                                    b * cutlass.Int32(BUF)
                                                    + (
                                                        (ptok + tok0) * cutlass.Int32(world)
                                                        + tp_rank
                                                    )
                                                    * cutlass.Int32(SLOT)
                                                    + cutlass.Int32(LV * 4)
                                                    + pe
                                                )
                                                buf_mc.store(
                                                    (pwords[0], pwords[1], pwords[2], pwords[3]),
                                                    idx=dst,
                                                    alignment=16,
                                                )
                            else:
                                # Latent rows: 4 vectors (8 columns each) per token.
                                for lp in cutlass.range_constexpr(mma_n // 8):
                                    pair = lane + cutlass.Int32(lp * 32)
                                    t = pair // cutlass.Int32(4)
                                    v = pair % cutlass.Int32(4)
                                    # The zero rows between the latent and the router rows are not pushed.
                                    if (t + tok0 < num_tokens) & (
                                        row0 // cutlass.Int32(8) + v < cutlass.Int32(LV)
                                    ):
                                        words = []
                                        for p in cutlass.range_constexpr(4):
                                            c0 = srow0 + v * cutlass.Int32(8) + cutlass.Int32(2 * p)
                                            lo = cutlass.Float32(
                                                s_rows.load(idx=c0 * cutlass.Int32(mma_n) + t)
                                            )
                                            hi = cutlass.Float32(
                                                s_rows.load(
                                                    idx=(c0 + cutlass.Int32(1))
                                                    * cutlass.Int32(mma_n)
                                                    + t
                                                )
                                            )
                                            words.append(
                                                _ag._sanitize_bf16x2(_ag._pack_bf16x2(hi, lo))
                                            )
                                        dst = b * cutlass.Int32(BUF) + (
                                            (t + tok0) * cutlass.Int32(world) + tp_rank
                                        ) * cutlass.Int32(SLOT)
                                        dst = dst + (
                                            (row0 // cutlass.Int32(8)) + v
                                        ) * cutlass.Int32(4)
                                        buf_mc.store(
                                            (words[0], words[1], words[2], words[3]),
                                            idx=dst,
                                            alignment=16,
                                        )
                        else:
                            # Shared: lanes 0..15 hold gate[0..mma_n), lanes 16..31 hold up[0..mma_n).
                            # Exchange gate[t+half_n] <-> up[t] so all 32 lanes compute SiTU in parallel.
                            half_n = mma_n // 2
                            is_hi = lane >= cutlass.Int32(16)
                            col = (
                                (tile - cutlass.Int32(n_head_tiles)) * cutlass.Int32(64)
                                + w * cutlass.Int32(16)
                                + (lane & cutlass.Int32(15))
                            )
                            for t in cutlass.range_constexpr(half_n):
                                send = cutlass.Float32(
                                    cutlass.select_(is_hi, tot[t], tot[t + half_n])
                                )
                                recv = cutlass.Float32(cute.arch.shuffle_sync_bfly(send, offset=16))
                                g_val = cutlass.Float32(cutlass.select_(is_hi, recv, tot[t]))
                                u_val = cutlass.Float32(
                                    cutlass.select_(is_hi, tot[t + half_n], recv)
                                )
                                t_idx = cutlass.select_(
                                    is_hi, cutlass.Int32(t + half_n), cutlass.Int32(t)
                                )
                                if t_idx + tok0 < num_tokens:
                                    out = _bf16_rn(
                                        _situ(
                                            _bf16_rn(g_val),
                                            _bf16_rn(u_val),
                                            gate_cap,
                                            linear_cap,
                                        )
                                    )
                                    shared_bits.store(
                                        cutlass.Int16(out.bitcast(cutlass.Int32) >> 16),
                                        idx=(t_idx + tok0) * cutlass.Int32(shared_cols) + col,
                                    )
            prims.barrier_cta_sync(1, thread_count=128)
            if warp_id == 4:
                prims.tcgen05_dealloc(tmem_ptr, tmem_cols)
    else:
        # =====================================================================
        # Role CTAs: route (CTA t < M) or quantize (CTA M + t) token t from
        # every rank's pushed slot.
        # =====================================================================
        role = role_or_gemv * cutlass.Int32(SPLIT) + crank
        # A fused CTA routes and quantizes one token.
        fused_roles = halves > 1
        n_roles = num_tokens * cutlass.Int32(1 if fused_roles else 2)
        if role < n_roles:
            routes = role < num_tokens
            tok = cutlass.select_(routes, role, role - num_tokens)
            polls_logits = tx < cutlass.Int32(NUM_EXPERTS // 4)
            e0 = cutlass.select_(polls_logits, tx * cutlass.Int32(4), cutlass.Int32(0))
            bias4 = bias.load(idx=e0, vector_size=4, alignment=16)
            if cutlass.const_expr(do_sort):
                if role == cutlass.Int32(0):
                    if tx < cutlass.Int32(32):
                        s_active.store(cutlass.Int32(0), idx=tx)
                    s_key.store(cutlass.Int32(0), idx=tx)
                    s_key.store(cutlass.Int32(0), idx=tx + cutlass.Int32(THREADS))
            single_tile_only = mma_n * halves <= SPLIT
            sort_threads = 128 if single_tile_only else 224
            empty = cutlass.Int32(EMPTY_WORD)
            if routes:
                if polls_logits:
                    # Pass 0 warms the instruction cache with synthetic logits.
                    # TP8 verification starts directly with the real logits in pass 1.
                    b = cutlass.Int32(0)
                    tok_base = cutlass.Int32(0)
                    first_pass = 1 if tp8_verify else 0
                    for p in cutlass.range(first_pass, 2, 1, unroll=1):
                        real = p == cutlass.Int32(1)
                        if real:
                            prims.griddepcontrol(prims.GridDepAction.WAIT)
                            prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)
                            if tx == cutlass.Int32(0):
                                s_flags.store(flags.load(idx=0, is_volatile=True), idx=0)
                            cute.arch.barrier()
                            b = s_flags.load(idx=0)
                            if tx == cutlass.Int32(0):
                                _red_add_release(flags.data_ptr(3).toint(), cutlass.Int32(1))
                                if role == num_tokens * cutlass.Int32(0 if fused_roles else 1):
                                    _flip(
                                        flags,
                                        b,
                                        n_roles + cutlass.Int32(gemv_clusters * halves * SPLIT),
                                    )
                            tok_base = b * cutlass.Int32(BUF) + tok * cutlass.Int32(world * SLOT)

                        # Synthetic logits for pass 0: 3 high lanes per warp + 1 mid lane exercise
                        # the <= 32 candidate fast path regardless of bias values.
                        is_hi_dry = lane >= cutlass.Int32(29)
                        is_mid_dry = lane == cutlass.Int32(28)
                        dry_val = cutlass.Float32(
                            cutlass.select_(
                                is_hi_dry,
                                cutlass.Float32(6.0)
                                + cutlass.Float32(lane - cutlass.Int32(29)) * cutlass.Float32(0.5)
                                + cutlass.Float32(warp_id) * cutlass.Float32(0.05),
                                cutlass.select_(
                                    is_mid_dry, cutlass.Float32(0.0), cutlass.Float32(-6.0)
                                ),
                            )
                        )
                        w0 = dry_val.bitcast(cutlass.Int32)
                        w1 = cutlass.Float32(-6.0).bitcast(cutlass.Int32)
                        w2 = cutlass.Float32(-6.0).bitcast(cutlass.Int32)
                        w3 = cutlass.Float32(-6.0).bitcast(cutlass.Int32)
                        if real:
                            if cutlass.const_expr(rcr):
                                raddr = (
                                    tok_base
                                    + (tx // cutlass.Int32(EV)) * cutlass.Int32(SLOT)
                                    + cutlass.Int32(LV * 4)
                                    + (tx % cutlass.Int32(EV)) * cutlass.Int32(4)
                                )
                                w0, w1, w2, w3 = _ag._poll4(buf_uc, raddr)
                            else:
                                addr = (
                                    cutlass.Int32(PBASE)
                                    + (
                                        (b * cutlass.Int32(M_WS) + tok) * cutlass.Int32(world)
                                        + tx // cutlass.Int32(EV)
                                    )
                                    * cutlass.Int32(SPLIT * WE)
                                    + (tx % cutlass.Int32(EV)) * cutlass.Int32(4)
                                )
                                w0, w1, w2, w3 = _poll_logit_parts(buf_uc, addr, WE)
                            # Release warps 7..13 to re-arm buf_uc while warps 0..6 compute top-16.
                            _bar_arrive_cta(2, THREADS)
                        k0, rec0 = _rq.route_key_and_recovered(
                            w0.bitcast(cutlass.Float32), cutlass.Float32(bias4[0])
                        )
                        k1, rec1 = _rq.route_key_and_recovered(
                            w1.bitcast(cutlass.Float32), cutlass.Float32(bias4[1])
                        )
                        k2, rec2 = _rq.route_key_and_recovered(
                            w2.bitcast(cutlass.Float32), cutlass.Float32(bias4[2])
                        )
                        k3, rec3 = _rq.route_key_and_recovered(
                            w3.bitcast(cutlass.Float32), cutlass.Float32(bias4[3])
                        )
                        s_sigmoid.store((rec0, rec1, rec2, rec3), idx=e0, alignment=16)

                        expert = _top16_thresh_7w(
                            k0, k1, k2, k3, e0, s_key, s_cand_hi, s_cand_lo, s_meta, s_eq_ids,
                            warp_id, lane, paired,
                        )  # fmt: skip
                        if warp_id == cutlass.Int32(0):
                            if real:
                                if lane < cutlass.Int32(TOP_K):
                                    topk_ids.store(expert, idx=tok * cutlass.Int32(TOP_K) + lane)
                                if cutlass.const_expr(do_sort):
                                    # Publish expert ids for _runner_sort before computing routing weights.
                                    if sort_in_smem:
                                        if lane < cutlass.Int32(TOP_K):
                                            slot = tok * cutlass.Int32(TOP_K) + lane
                                            if tok == cutlass.Int32(0):
                                                s_sort_ids.store(expert, idx=slot)
                                            else:
                                                _st_async_b32(
                                                    _mapa_u32(
                                                        s_sort_ids.subview(slot).data_ptr(), 0
                                                    ),
                                                    expert,
                                                    _mapa_u32(sort_bar.data_ptr(), 0),
                                                )
                                        cute.arch.sync_warp()
                                        if tok == cutlass.Int32(0) and lane == cutlass.Int32(0):
                                            prims.mbarrier_arrive(sort_bar)
                                    else:
                                        if cutlass.const_expr(cluster_sort):
                                            if lane < cutlass.Int32(TOP_K):
                                                cute.arch.fence_acq_rel_gpu()
                                            cute.arch.sync_warp()
                                            if lane == cutlass.Int32(0):
                                                _red_add_release(
                                                    flags.data_ptr(1).toint(), cutlass.Int32(1)
                                                )
                                        else:
                                            if lane < cutlass.Int32(TOP_K):
                                                sort_poll.store(
                                                    expert,
                                                    idx=b * cutlass.Int32(SORT_POLL_WORDS)
                                                    + tok * cutlass.Int32(TOP_K)
                                                    + lane,
                                                )
                                    # Token 0 hands off _routing_weight to warp 7 (overlaps with _runner_sort).
                                    if tok == cutlass.Int32(0):
                                        cute.arch.sync_warp()
                                        if lane == cutlass.Int32(0):
                                            prims.mbarrier_arrive(tok0_wt_bar)
                                    else:
                                        weight_bits = _rq._routing_weight(
                                            s_sigmoid, expert, lane, routed_scaling_factor
                                        )
                                        if lane < cutlass.Int32(TOP_K):
                                            topk_weight_bits.store(
                                                weight_bits, idx=tok * cutlass.Int32(TOP_K) + lane
                                            )
                                else:
                                    weight_bits = _rq._routing_weight(
                                        s_sigmoid, expert, lane, routed_scaling_factor
                                    )
                                    if lane < cutlass.Int32(TOP_K):
                                        topk_weight_bits.store(
                                            weight_bits, idx=tok * cutlass.Int32(TOP_K) + lane
                                        )
                            else:
                                _ = _rq._routing_weight(
                                    s_sigmoid, expert, lane, routed_scaling_factor
                                )
                        if not real:
                            prims.barrier_cta_sync(3, thread_count=224)
                    if cutlass.const_expr(do_sort):
                        if role == cutlass.Int32(0):
                            if tx < cutlass.Int32(sort_threads):
                                direct = False
                                if cutlass.const_expr(paired):
                                    direct = sort_in_smem & (local_num == cutlass.Int32(448))
                                    direct = (
                                        direct
                                        & (tile_log2 == cutlass.Int32(3))
                                        & (num_tokens == cutlass.Int32(8))
                                    )
                                if direct:
                                    _sort_eight_tokens(
                                        tx,
                                        flags,
                                        s_key,
                                        s_active,
                                        sort_e2p,
                                        sort_p2t,
                                        sort_total,
                                        sort_tile_expert,
                                        sort_tile_limit,
                                        sort_num_tiles,
                                        local_offset,
                                        s_sort_ids,
                                        sort_bar,
                                    )
                                else:
                                    _runner_sort(
                                        tx, flags, sort_ids, s_key, s_tiles, s_active, s_sort,
                                        sort_e2p, sort_p2t, sort_total, sort_tile_expert,
                                        sort_tile_limit, sort_num_tiles, num_tokens, sort_tokens,
                                        local_offset, local_num, tile_log2, sort_in_smem, s_sort_ids,
                                        sort_bar, sort_poll, b, cluster_sort, single_tile_only,
                                        tp8_verify,
                                    )  # fmt: skip
                else:
                    # Warps 7..13: sync on griddepcontrol and s_flags, then re-arm router slots once
                    # warps 0..6 finish polling; on token 0, warp 7 computes routing weights in parallel
                    # with _runner_sort.
                    prims.griddepcontrol(prims.GridDepAction.WAIT)
                    prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)
                    cute.arch.barrier()
                    b = s_flags.load(idx=0)
                    tok_base = b * cutlass.Int32(BUF) + tok * cutlass.Int32(world * SLOT)
                    prims.barrier_cta_sync(2, thread_count=THREADS)
                    rx = tx - cutlass.Int32(NUM_EXPERTS // 4)
                    if cutlass.const_expr(rcr):
                        raddr = (
                            tok_base
                            + (rx // cutlass.Int32(EV)) * cutlass.Int32(SLOT)
                            + cutlass.Int32(LV * 4)
                            + (rx % cutlass.Int32(EV)) * cutlass.Int32(4)
                        )
                        buf_uc.store((empty, empty, empty, empty), idx=raddr, alignment=16)
                    else:
                        raddr = (
                            cutlass.Int32(PBASE)
                            + (
                                (b * cutlass.Int32(M_WS) + tok) * cutlass.Int32(world)
                                + rx // cutlass.Int32(EV)
                            )
                            * cutlass.Int32(SPLIT * WE)
                            + (rx % cutlass.Int32(EV)) * cutlass.Int32(4)
                        )
                        for q in cutlass.range_constexpr(SPLIT):
                            buf_uc.store(
                                (empty, empty, empty, empty),
                                idx=raddr + cutlass.Int32(q * WE),
                                alignment=16,
                            )
                    if cutlass.const_expr(tp8_verify):
                        # Warps 7 through 13 quantize the latent while warps 0 through 6 route it.
                        _quant_tp8_token(
                            rx, buf_uc, tok_base, quant_words, scales, sf_scale_words, tok, LV, SLOT
                        )
                    if cutlass.const_expr(do_sort):
                        if role == cutlass.Int32(0) and warp_id == cutlass.Int32(7):
                            _wait_mbar_cta(tok0_wt_bar.subview(0), 0)
                            exp0 = cutlass.Int32(0)
                            if lane < cutlass.Int32(TOP_K):
                                exp0 = cutlass.Int32(s_meta.load(idx=cutlass.Int32(32) + lane))
                            wb0 = _rq._routing_weight(s_sigmoid, exp0, lane, routed_scaling_factor)
                            if lane < cutlass.Int32(TOP_K):
                                topk_weight_bits.store(wb0, idx=lane)
                if cutlass.const_expr(fused_roles and not tp8_verify):
                    cute.arch.barrier()
                    b_f = s_flags.load(idx=0)
                    tok_base_f = b_f * cutlass.Int32(BUF) + tok * cutlass.Int32(world * SLOT)
                    _quant_token(
                        tx,
                        buf_uc,
                        tok_base_f,
                        quant_words,
                        scales,
                        sf_scale_words,
                        tok,
                        LV,
                        SLOT,
                        nvfp4,
                    )
            else:
                # Dedicated quantization CTA (halves == 1).
                prims.griddepcontrol(prims.GridDepAction.WAIT)
                prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)
                if tx == cutlass.Int32(0):
                    s_flags.store(flags.load(idx=0, is_volatile=True), idx=0)
                cute.arch.barrier()
                b = s_flags.load(idx=0)
                if tx == cutlass.Int32(0):
                    _red_add_release(flags.data_ptr(3).toint(), cutlass.Int32(1))
                    if role == num_tokens:
                        _flip(flags, b, n_roles + cutlass.Int32(gemv_clusters * halves * SPLIT))
                tok_base = b * cutlass.Int32(BUF) + tok * cutlass.Int32(world * SLOT)
                _quant_token(
                    tx,
                    buf_uc,
                    tok_base,
                    quant_words,
                    scales,
                    sf_scale_words,
                    tok,
                    LV,
                    SLOT,
                    nvfp4,
                )
        else:
            prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)


@cute.jit
def _quant_token(
    tx, buf_uc, tok_base, quant_words, scales, sf_scale_words, tok,
    LV: cutlass.Constexpr[int], SLOT: cutlass.Constexpr[int], nvfp4: cutlass.Constexpr[bool],
):  # fmt: skip
    """MXFP8 of token ``tok``'s gathered latent: thread ``tx`` polls its 8-element vector of every rank's slot,
    re-arms it and stores its E4M3 bytes (and its group's UE8M0 scale). With ``nvfp4``: NVFP4 instead (the
    TRTLLM-Gen NVFP4 runner's input, ``fp4_quantize``'s bits: e2m1 nibbles and one E4M3 scale per 16 elements with
    the global scale ``sf_scale_words[0]``, linear scale layout)."""
    empty = cutlass.Int32(EMPTY_WORD)
    addr = (
        tok_base
        + (tx // cutlass.Int32(LV)) * cutlass.Int32(SLOT)
        + (tx % cutlass.Int32(LV)) * cutlass.Int32(4)
    )
    sf_scale = cutlass.Float32(0.0)
    if cutlass.const_expr(nvfp4):
        sf_scale = cutlass.Int32(sf_scale_words.load(idx=cutlass.Int32(0))).bitcast(cutlass.Float32)
    w0, w1, w2, w3 = _ag._poll4(buf_uc, addr)
    if cutlass.const_expr(nvfp4):
        q, sf_byte = _rq.nvfp4_quant_vec8([w0, w1, w2, w3], sf_scale)
        quant_words.store(q, idx=tok * cutlass.Int32(HIDDEN_SIZE // 8) + tx)
        if tx % cutlass.Int32(_rq.NVFP4_SF_VEC_SIZE // 8) == cutlass.Int32(0):
            scales.store(
                cutlass.Uint8(sf_byte),
                idx=tok * cutlass.Int32(HIDDEN_SIZE // _rq.NVFP4_SF_VEC_SIZE)
                + tx // cutlass.Int32(_rq.NVFP4_SF_VEC_SIZE // 8),
            )
    else:
        q_lo, q_hi, sf_byte = _rq.mxfp8_quant_vec8([w0, w1, w2, w3])
        quant_words.store(
            (q_lo, q_hi),
            idx=tok * cutlass.Int32(HIDDEN_SIZE // 4) + tx * cutlass.Int32(2),
            alignment=8,
        )
        if tx % cutlass.Int32(SF_VEC_SIZE // 8) == cutlass.Int32(0):
            scales.store(
                cutlass.Uint8(sf_byte),
                idx=tok * cutlass.Int32(HIDDEN_SIZE // SF_VEC_SIZE)
                + tx // cutlass.Int32(SF_VEC_SIZE // 8),
            )
    buf_uc.store((empty, empty, empty, empty), idx=addr, alignment=16)


@cute.jit
def _quant_tp8_token(
    rx, buf_uc, tok_base, quant_words, scales, sf_scale_words, tok,
    vectors: cutlass.Constexpr[int], slot: cutlass.Constexpr[int],
):  # fmt: skip
    """Each thread processes two vectors. Each warp owns complete NVFP4 scale groups."""
    for group in cutlass.range_constexpr(2):
        tx = rx + cutlass.Int32(group * (THREADS // 2))
        _quant_token(
            tx, buf_uc, tok_base, quant_words, scales, sf_scale_words, tok, vectors, slot, True
        )


@dsl_user_op
def _red_or_shared(smem_ptr, value, *, loc=None, ip=None):
    """red.shared.or.b32 at a shared-memory location."""
    from cutlass._mlir.dialects import llvm as _llvm

    _llvm.inline_asm(
        None, [smem_ptr.toint(loc=loc, ip=ip).ir_value(), cutlass.Int32(value).ir_value(loc=loc, ip=ip)],
        "red.shared.or.b32 [$0], $1;", "r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _popc(value, *, loc=None, ip=None):
    """popc.b32."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(), [cutlass.Int32(value).ir_value(loc=loc, ip=ip)], "popc.b32 $0, $1;", "=r,r",
            has_side_effects=False, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


@cute.jit
def _sort_eight_tokens(
    tx,
    flags,
    s_masks,
    s_active,
    e2p,
    p2t,
    total,
    tile_expert,
    tile_limit,
    num_tiles_out,
    local_offset,
    s_ids,
    ids_bar,
):
    """Each of 128 lanes owns one token-expert pair, at most one tile per expert."""
    while mbarrier_test_wait_acquire_cluster(ids_bar.data_ptr().toint(), 0) == 0:
        pass
    v = cutlass.Int32(s_ids.load(idx=tx)) - local_offset
    tok = tx >> cutlass.Int32(4)
    local = (v >= cutlass.Int32(0)) & (v < cutlass.Int32(448))
    word = _rq._select_i32(local, v >> cutlass.Int32(5), cutlass.Int32(0))
    bit = cutlass.Int32(1) << (v & cutlass.Int32(31))
    tok_bit = cutlass.Int32(1) << tok
    if local:
        _red_or_shared(s_masks.subview(v).data_ptr(), tok_bit)
        _red_or_shared(s_active.subview(word).data_ptr(), bit)
    prims.barrier_cta_sync(3, thread_count=128)
    # The first 14 words cover the 448 local experts. Each warp carries
    # its own prefix, so the tile offset needs only an indexed shuffle.
    lane = tx & cutlass.Int32(31)
    bits = cutlass.Int32(s_active.load(idx=lane))
    count = _popc(bits)
    mask = cutlass.Int32(s_masks.load(idx=_rq._select_i32(local, v, cutlass.Int32(0))))
    before = _shfl_idx_i32(bits, word) & (bit - cutlass.Int32(1))
    inclusive = _ag.warp_inclusive_sum(count)
    offset = _shfl_idx_i32(inclusive - count, word)
    if tx == cutlass.Int32(13):
        total.store(inclusive << cutlass.Int32(3), idx=0)
        num_tiles_out.store(inclusive, idx=0)
        flags.store(cutlass.Int32(0), idx=1)
    perm = cutlass.Int32(-1)
    if local:
        tile = offset + _popc(before)
        pos = _popc(mask & (tok_bit - cutlass.Int32(1)))
        base = tile << cutlass.Int32(3)
        perm = base + pos
        p2t.store(tok, idx=perm)
        if pos == cutlass.Int32(0):
            tile_expert.store(v, idx=tile)
            tile_limit.store(base + _popc(mask), idx=tile)
    e2p.store(perm, idx=tx)


@cute.jit
def _runner_sort(
    tx, flags, topk_ids, s_masks, s_tiles, s_active, s_wbase, e2p, p2t, total, tile_expert,
    tile_limit, num_tiles_out, num_tokens, sort_tokens, local_offset, local_num, tile_log2,
    in_smem, s_ids, ids_bar, poll, buf, cluster: cutlass.Constexpr[bool],
    single_tile_only: cutlass.Constexpr[bool], publish_by_token: cutlass.Constexpr[bool],
):  # fmt: skip
    """The TRTLLM-Gen runner's routing of this rank's local experts ``[local_offset, local_offset +
    local_num)`` (up to ``SORT_MAX_LOCAL = 896``) from the top-16 of all ``sort_tokens <= 32`` rows in
    ``topk_ids`` (rows of an expert in ascending token order, tiles of ``2^tile_log2`` rows). Runs on
    token 0's route CTA after routing finishes, with ``s_masks`` and ``s_active`` pre-zeroed before
    ``griddepcontrol.wait``.

    When ``sort_tokens <= 2^tile_log2`` (at most one tile per active expert), a 28-word active bitmap
    ``s_active`` lets each warp find its experts' tile offsets without scanning inactive experts or
    writing ``s_tiles``. Otherwise, all active warps run a vectorized prefix sum over ``s_masks``.
    """
    single_tile = sort_tokens <= (cutlass.Int32(1) << tile_log2)
    n_threads = 128 if single_tile_only else 224
    n_e = sort_tokens * cutlass.Int32(TOP_K)
    if in_smem:
        while mbarrier_test_wait_acquire_cluster(ids_bar.data_ptr().toint(), 0) == 0:
            pass
    else:
        if cutlass.const_expr(cluster):
            if tx == cutlass.Int32(0):
                while _load_acquire(flags.data_ptr(1).toint()) < num_tokens:
                    pass
            prims.barrier_cta_sync(3, thread_count=n_threads)
    base = (sort_tokens - num_tokens) * cutlass.Int32(TOP_K)
    n_iters = 4 if single_tile_only else 3
    lx = []
    for q in cutlass.range_constexpr(n_iters):
        e = tx + cutlass.Int32(q * n_threads)
        v = cutlass.Int32(-1)
        run_q = cutlass.Boolean(True)
        if cutlass.const_expr(single_tile_only and q > 0):
            run_q = not in_smem
        if run_q & (e < n_e):
            raw = cutlass.Int32(0)
            if in_smem:
                raw = cutlass.Int32(s_ids.load(idx=e))
            else:
                if cutlass.const_expr(cluster):
                    raw = cutlass.Int32(topk_ids.load(idx=e, is_volatile=True))
                else:
                    if e >= base:
                        word = buf * cutlass.Int32(SORT_POLL_WORDS) + e - base
                        raw = cutlass.Int32(poll.load(idx=word, is_volatile=True))
                        while raw == cutlass.Int32(EMPTY_WORD):
                            raw = cutlass.Int32(poll.load(idx=word, is_volatile=True))
                        poll.store(cutlass.Int32(EMPTY_WORD), idx=word)
                    else:
                        raw = cutlass.Int32(topk_ids.load(idx=e))
            vv = raw - local_offset
            if (vv >= cutlass.Int32(0)) & (vv < local_num):
                v = vv
                _red_or_shared(
                    s_masks.subview(v).data_ptr(), cutlass.Int32(1) << (e >> cutlass.Int32(4))
                )
                if cutlass.const_expr(not publish_by_token) or single_tile:
                    _red_or_shared(
                        s_active.subview(v >> cutlass.Int32(5)).data_ptr(),
                        cutlass.Int32(1) << (v & cutlass.Int32(31)),
                    )
        lx.append(v)
    prims.barrier_cta_sync(3, thread_count=n_threads)

    if single_tile:
        # Each warp scans the 28-word expert bitmap so its lanes can pick a tile
        # offset directly from the lane that owns their expert's word.
        lane = tx & cutlass.Int32(31)
        bits = cutlass.Int32(0)
        if lane < cutlass.Int32(28):
            bits = cutlass.Int32(s_active.load(idx=lane))
        count = _popc(bits)
        inclusive = _ag.warp_inclusive_sum(count)
        if tx == cutlass.Int32(27):
            total.store(inclusive << tile_log2, idx=0)
            num_tiles_out.store(inclusive, idx=0)
            if cutlass.const_expr(cluster):
                flags.store(cutlass.Int32(0), idx=1)
        for q in cutlass.range_constexpr(n_iters):
            e = tx + cutlass.Int32(q * n_threads)
            run_q = cutlass.Boolean(True)
            if cutlass.const_expr(single_tile_only and q > 0):
                run_q = not in_smem
            if run_q:
                v = lx[q]
                word = cutlass.max(v, cutlass.Int32(0)) >> cutlass.Int32(5)
                offset = _shfl_idx_i32(inclusive - count, word)
                if e < n_e:
                    perm = cutlass.Int32(-1)
                    if v >= cutlass.Int32(0):
                        bit = v & cutlass.Int32(31)
                        abits = cutlass.Int32(s_active.load(idx=word))
                        tile_v = offset + _popc(
                            abits & ((cutlass.Int32(1) << bit) - cutlass.Int32(1))
                        )
                        tok = e >> cutlass.Int32(4)
                        mask_v = cutlass.Int32(s_masks.load(idx=v))
                        pos = _popc(mask_v & ((cutlass.Int32(1) << tok) - cutlass.Int32(1)))
                        perm = (tile_v << tile_log2) + pos
                        p2t.store(tok, idx=perm)
                        if pos == cutlass.Int32(0):
                            tile_expert.store(v, idx=tile_v)
                            tile_limit.store((tile_v << tile_log2) + _popc(mask_v), idx=tile_v)
                    e2p.store(perm, idx=e)
    else:
        round_up = (cutlass.Int32(1) << tile_log2) - cutlass.Int32(1)
        num_tiles = cutlass.Int32(0)
        if cutlass.const_expr(single_tile_only):
            # 128 threads x 7 consecutive experts = 896 local experts.
            warp = tx >> cutlass.Int32(5)
            lane = tx & cutlass.Int32(31)
            eb = tx * cutlass.Int32(7)
            st_sum = cutlass.Int32(0)
            for j in cutlass.range_constexpr(7):
                ej = eb + cutlass.Int32(j)
                if ej < local_num:
                    cj = _popc(cutlass.Int32(s_masks.load(idx=ej)))
                    st_sum = st_sum + ((cj + round_up) >> tile_log2)
            incl = _ag.warp_inclusive_sum(st_sum)
            if lane == cutlass.Int32(31):
                s_wbase.store(incl, idx=warp)
            prims.barrier_cta_sync(3, thread_count=128)
            wt = cutlass.Int32(0)
            if lane < cutlass.Int32(4):
                wt = cutlass.Int32(s_wbase.load(idx=lane))
            w_incl = _warp_inclusive_sum_7(wt)
            w_excl = _shfl_idx_i32(w_incl - wt, warp)
            num_tiles = _shfl_idx_i32(w_incl, cutlass.Int32(3))
            cur_t = w_excl + incl - st_sum
            for j in cutlass.range_constexpr(7):
                ej = eb + cutlass.Int32(j)
                if ej < local_num:
                    s_tiles.store(cur_t, idx=ej)
                    cj = _popc(cutlass.Int32(s_masks.load(idx=ej)))
                    tj = (cj + round_up) >> tile_log2
                    end_j = (cur_t << tile_log2) + cj
                    for kt in cutlass.range(tj, unroll=1):
                        lim = (cur_t + kt + cutlass.Int32(1)) << tile_log2
                        lim = _rq._select_i32(end_j < lim, end_j, lim)
                        tile_expert.store(ej, idx=cur_t + kt)
                        tile_limit.store(lim, idx=cur_t + kt)
                    cur_t = cur_t + tj
            prims.barrier_cta_sync(3, thread_count=128)
        else:
            # 224 threads x 4 contiguous experts = 896 local experts via 128-bit SMEM ops.
            e_base = tx * cutlass.Int32(4)
            mv = s_masks.load(idx=e_base, vector_size=4, alignment=16)
            c0 = _rq._select_i32(e_base < local_num, _popc(cutlass.Int32(mv[0])), cutlass.Int32(0))
            c1 = _rq._select_i32(
                e_base + cutlass.Int32(1) < local_num, _popc(cutlass.Int32(mv[1])), cutlass.Int32(0)
            )
            c2 = _rq._select_i32(
                e_base + cutlass.Int32(2) < local_num, _popc(cutlass.Int32(mv[2])), cutlass.Int32(0)
            )
            c3 = _rq._select_i32(
                e_base + cutlass.Int32(3) < local_num, _popc(cutlass.Int32(mv[3])), cutlass.Int32(0)
            )
            t0 = (c0 + round_up) >> tile_log2
            t1 = (c1 + round_up) >> tile_log2
            t2 = (c2 + round_up) >> tile_log2
            t3 = (c3 + round_up) >> tile_log2
            quad_tiles = t0 + t1 + t2 + t3
            warp = tx >> cutlass.Int32(5)
            lane = tx & cutlass.Int32(31)
            inclusive = _ag.warp_inclusive_sum(quad_tiles)
            if lane == cutlass.Int32(31):
                s_wbase.store(inclusive, idx=warp)
            prims.barrier_cta_sync(3, thread_count=224)
            wt = cutlass.Int32(0)
            if lane < cutlass.Int32(7):
                wt = cutlass.Int32(s_wbase.load(idx=lane))
            w_incl = _warp_inclusive_sum_7(wt)
            w_excl = _shfl_idx_i32(w_incl - wt, warp)
            num_tiles = _shfl_idx_i32(w_incl, cutlass.Int32(6))
            tile0 = w_excl + inclusive - quad_tiles
            tile1 = tile0 + t0
            tile2 = tile1 + t1
            tile3 = tile2 + t2
            s_tiles.store((tile0, tile1, tile2, tile3), idx=e_base, alignment=16)
            prims.barrier_cta_sync(3, thread_count=224)
            if cutlass.const_expr(not publish_by_token) and quad_tiles > cutlass.Int32(0):
                for j, (tj, cj, tile_j) in enumerate(
                    ((t0, c0, tile0), (t1, c1, tile1), (t2, c2, tile2), (t3, c3, tile3))
                ):
                    if tj > cutlass.Int32(0):
                        ej = e_base + cutlass.Int32(j)
                        end_j = (tile_j << tile_log2) + cj
                        for kt in cutlass.range(tj, unroll=1):
                            lim = (tile_j + kt + cutlass.Int32(1)) << tile_log2
                            lim = _rq._select_i32(end_j < lim, end_j, lim)
                            tile_expert.store(ej, idx=tile_j + kt)
                            tile_limit.store(lim, idx=tile_j + kt)
        for q in cutlass.range_constexpr(n_iters):
            e = tx + cutlass.Int32(q * n_threads)
            run_q = cutlass.Boolean(True)
            if cutlass.const_expr(single_tile_only and q > 0):
                run_q = not in_smem
            if run_q & (e < n_e):
                perm = cutlass.Int32(-1)
                v = lx[q]
                if v >= cutlass.Int32(0):
                    tok = e >> cutlass.Int32(4)
                    below = (cutlass.Int32(1) << tok) - cutlass.Int32(1)
                    start = cutlass.Int32(s_tiles.load(idx=v)) << tile_log2
                    mask = cutlass.Int32(s_masks.load(idx=v))
                    perm = start + _popc(mask & below)
                    if cutlass.const_expr(publish_by_token):
                        # The first token of each tile publishes its bounds during permutation.
                        if (perm & round_up) == cutlass.Int32(0):
                            tile = perm >> tile_log2
                            end = cutlass.min(
                                start + _popc(mask), perm + round_up + cutlass.Int32(1)
                            )
                            tile_expert.store(v, idx=tile)
                            tile_limit.store(end, idx=tile)
                    p2t.store(tok, idx=perm)
                e2p.store(perm, idx=e)
        if tx == cutlass.Int32(0):
            total.store(num_tiles << tile_log2, idx=0)
            num_tiles_out.store(num_tiles, idx=0)
            if cutlass.const_expr(cluster):
                flags.store(cutlass.Int32(0), idx=1)


@dsl_user_op
def _red_add_release(addr_i64, val, *, loc=None, ip=None):
    """red.release.gpu.global.add.u32 (no round trip)."""
    from cutlass._mlir.dialects import llvm as _llvm

    _llvm.inline_asm(
        None, [addr_i64.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "red.release.gpu.global.add.u32 [$0], $1;", "l,r", has_side_effects=True,
        is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _load_acquire(addr_i64, *, loc=None, ip=None):
    """ld.acquire.gpu.global.u32."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(), [addr_i64.ir_value(loc=loc, ip=ip)], "ld.acquire.gpu.global.u32 $0, [$1];", "=r,l",
            has_side_effects=True, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


@cute.jit
def _flip(flags, b, readers):
    """Hands the other buffer to the next call once all ``readers`` CTAs of this call that read the buffer index have
    signed in (flags[3], each with a release right after its read), so none reads it any more. The next call reads the
    index only after this grid has completed."""
    while _load_acquire(flags.data_ptr(3).toint()) < readers:
        pass
    flags.store(cutlass.Int32(0), idx=3)
    flags.store(b ^ cutlass.Int32(1), idx=0)


def _weight_tensor_map(w, n_out, k_in, box_rows=CTA_M):
    """W as five TMA dimensions (64-element column chunk, row, 64-element chunk index, 1, 1), box_rows rows a call."""
    return cuda.create_tensor_map_tiled(
        global_address=w.iterator.toint(),
        dtype=cutlass.BFloat16,
        global_dims=[TMA_K_BOX, n_out, k_in // TMA_K_BOX, 1, 1],
        global_strides=[
            (k_in * ELEM_BYTES) // 16,
            (TMA_K_BOX * ELEM_BYTES) // 16,
            (n_out * k_in * ELEM_BYTES) // 16,
            (n_out * k_in * ELEM_BYTES) // 16,
        ],
        box_dims=[TMA_K_BOX, box_rows, TMA_COPY_ITERS, 1, 1],
        swizzle=cuda.TensorMapSwizzle.s128b,
    )


def _activation_tensor_map(x, cols, num_tokens, mma_n):
    """x [M, cols] as (cols, M) with an mma_n-row box: rows past num_tokens arrive as zeros."""
    return cuda.create_tensor_map_tiled(
        global_address=x.iterator.toint(),
        dtype=cutlass.BFloat16,
        global_dims=[cols, num_tokens],
        global_strides=[(cols * ELEM_BYTES) // 16],
        box_dims=[TMA_K_BOX, mma_n],
        swizzle=cuda.TensorMapSwizzle.s128b,
    )


@cute.jit
def moe_front_jit(
    w: cute.Tensor,  # [N, K] bf16
    x: cute.Tensor,  # [M, K] bf16
    bias: cute.Tensor,
    buf_uc: cute.Tensor,
    buf_mc: cute.Tensor,
    flags: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_weight_bits: cute.Tensor,
    quant_words: cute.Tensor,
    scales: cute.Tensor,
    sf_scale_words: cute.Tensor,
    shared_bits: cute.Tensor,
    sort_ids: cute.Tensor,
    sort_e2p: cute.Tensor,
    sort_p2t: cute.Tensor,
    sort_total: cute.Tensor,
    sort_tile_expert: cute.Tensor,
    sort_tile_limit: cute.Tensor,
    sort_num_tiles: cute.Tensor,
    num_tokens: cutlass.Int32,
    tp_rank: cutlass.Int32,
    routed_scaling_factor: cutlass.Float64,
    local_offset: cutlass.Int32,
    local_num: cutlass.Int32,
    tile_log2: cutlass.Int32,
    sort_tokens: cutlass.Int32,
    sort_poll: cute.Tensor,
    world: cutlass.Constexpr[int],
    shared_cols: cutlass.Constexpr[int],
    n_head_tiles: cutlass.Constexpr[int],
    n_tiles: cutlass.Constexpr[int],
    gemv_clusters: cutlass.Constexpr[int],
    k_in: cutlass.Constexpr[int],
    ring: cutlass.Constexpr[int],
    gate_cap: cutlass.Constexpr[float],
    linear_cap: cutlass.Constexpr[float],
    use_pdl: cutlass.Constexpr[bool],
    head_half: cutlass.Constexpr[bool],
    do_sort: cutlass.Constexpr[bool],
    mma_n: cutlass.Constexpr[int],
    halves: cutlass.Constexpr[int],
    nvfp4: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
    full_verify: cutlass.Constexpr[bool] = False,
) -> None:
    half_mail = (
        full_verify,
        head_half,
        do_sort,
        nvfp4,
        world,
        shared_cols,
        k_in,
        n_head_tiles,
        n_tiles,
        gemv_clusters,
        ring,
        mma_n,
        halves,
    ) == (True, True, True, True, 16, 384, 7168, 5, 11, 11, 5, 8, 1)
    rows = _weight_rows(world, n_head_tiles, n_tiles, head_half)
    tma_desc_w = _weight_tensor_map(w, rows, k_in)
    # Clamp the head-half TMA OOB boundary to exact head_rows(world) to skip zero-padded rows.
    tma_desc_w64 = _weight_tensor_map(w, head_rows(world), k_in, box_rows=HALF_M)
    tma_desc_x = _activation_tensor_map(x, k_in, num_tokens, mma_n)
    moe_front_kernel(
        tma_desc_w, tma_desc_w64, tma_desc_x, bias, buf_uc, buf_mc, flags, topk_ids, topk_weight_bits,
        quant_words, scales, sf_scale_words, shared_bits, sort_ids, sort_e2p, sort_p2t, sort_total,
        sort_tile_expert, sort_tile_limit, sort_num_tiles, num_tokens, tp_rank, routed_scaling_factor,
        local_offset, local_num, tile_log2, sort_tokens, sort_poll, world,
        shared_cols, n_head_tiles, n_tiles, gemv_clusters, k_in, ring, gate_cap, linear_cap, head_half,
        do_sort, mma_n, halves, nvfp4, half_mail, full_verify and world == 8,
    ).launch(
        grid=((gemv_clusters * halves + role_clusters_of(mma_n * halves)) * SPLIT, 1, 1),
        block=(THREADS, 1, 1),
        cluster=(SPLIT, 1, 1),
        stream=stream,
        use_pdl=use_pdl,
        # One CTA per SM (shared memory): without it ptxas may cap registers for two and spill (bias4 did).
        min_blocks_per_mp=1,
    )  # fmt: skip


# =============================================================================
# Host side: operands, head workspace, compile + launch
# =============================================================================
DEFAULT_RING = 4

_compile_lock = threading.Lock()
_compiled: Dict[tuple, object] = {}
_workspaces: Dict[object, dict] = {}


def head_weight(
    latent_down: torch.Tensor, router: torch.Tensor, rank: int, world: int
) -> torch.Tensor:
    """This rank's head rows: latent_down rows ``[r * 3584 / W, (r + 1) * 3584 / W)``, zero rows up to
    :func:`router_row_base`, then router rows ``[r * 896 / W, (r + 1) * 896 / W)`` (both BF16 ``[rows, K]``)."""
    wl, we = HIDDEN_SIZE // world, NUM_EXPERTS // world
    pad = latent_down.new_zeros(router_row_base(world) - wl, latent_down.shape[1])
    return torch.cat(
        [latent_down[rank * wl : (rank + 1) * wl], pad, router[rank * we : (rank + 1) * we]]
    )


def front_weight(head: torch.Tensor, gate_up: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The front's one weight: ``head`` (:func:`head_weight`) zero-padded to whole 128-row tiles, then ``gate_up``
    (``[2 I, K]``: gate rows, then up rows) with every 32 rows holding 16 gate rows and the 16 up rows of the same
    columns. Without ``gate_up`` the front computes the head alone (``shared_cols`` 0)."""
    rows, k_in = head.shape
    if gate_up is None:
        gate_up = head[:0]
    inter = gate_up.shape[0] // 2
    if gate_up.shape[1] != k_in or inter % 64 != 0 or head.dtype != gate_up.dtype:
        raise ValueError(
            f"moe_front weight: head {tuple(head.shape)}, gate_up {tuple(gate_up.shape)} "
            "(needs equal K and dtype and a multiple of 64 shared columns)"
        )
    padded = -(-rows // CTA_M) * CTA_M
    out = torch.zeros(padded, k_in, dtype=head.dtype, device=head.device)
    out[:rows].copy_(head)
    gate = gate_up[:inter].reshape(inter // 16, 16, k_in)
    up = gate_up[inter:].reshape(inter // 16, 16, k_in)
    shared = torch.stack([gate, up], dim=1).reshape(2 * inter, k_in)
    return torch.cat([out, shared]).contiguous()


@functools.lru_cache(maxsize=None)
def _max_clusters_of(device_index: int) -> int:
    from cutlass.utils.hardware_info import HardwareInfo

    return HardwareInfo(device_index).get_max_active_clusters(SPLIT)


def max_clusters(device: torch.device) -> int:
    """Clusters of SPLIT CTAs, one CTA per SM, that ``device`` holds at once."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _max_clusters_of(index)


def weight_supported(
    world: int, shared_cols: int, k_in: int, device: torch.device, ring: int = DEFAULT_RING
) -> bool:
    """Whether the front serves this TP world, shared activation width and hidden size (any M <= 8)."""
    return supports(world, shared_cols, max_clusters(device), k_in, ring)


def can_run(
    x: torch.Tensor, w_front: torch.Tensor, world: int, shared_cols: int, ring: int = DEFAULT_RING
) -> bool:
    return (
        x.dim() == 2
        and 0 < x.shape[0] <= MAX_ROWS
        and x.dtype == torch.bfloat16
        and w_front.dtype == torch.bfloat16
        and x.shape[1] == w_front.shape[1]
        and w_front.shape[0] >= head_tiles(world) * CTA_M + 2 * shared_cols
        and supports(world, shared_cols, max_clusters(x.device), x.shape[1], ring)
    )


def head_workspace(mapping) -> dict:
    """The head workspace of ``mapping``'s TP group (MNNVL multicast, every word empty), created on first use:
    collective, every rank of the group calls it at the same point (outside CUDA-graph capture)."""
    ws = _workspaces.get(mapping)
    if ws is not None:
        return ws
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _make_mnnvl_mcast_buffer,
        _mnnvl_workspace_all_succeeded,
    )

    world = mapping.tp_size
    words = _ag.workspace_words(world)
    comm = _get_mnnvl_workspace_comm(mapping)
    error: Optional[Exception] = None
    try:
        handle = _make_mnnvl_mcast_buffer(comm, words * 4, mapping, mapping.is_multi_node())
        uc = handle.get_uc_buffer(mapping.tp_rank, (words,), torch.int32, 0)
        mc = handle.get_mc_buffer((words,), torch.int32, 0)
        with torch.inference_mode():
            uc.fill_(EMPTY_WORD)
            flags = torch.zeros(4, dtype=torch.int32, device=uc.device)
            sort_poll = torch.full(
                (2 * SORT_POLL_WORDS,), EMPTY_WORD, dtype=torch.int32, device=uc.device
            )
        torch.cuda.synchronize()
        ws = dict(
            handle=handle, comm=comm, uc=uc, mc=mc, flags=flags, sort_poll=sort_poll,
            rank=mapping.tp_rank, world=world,
        )  # fmt: skip
    except (RuntimeError, ValueError) as exc:
        error = exc
    # Also the barrier that keeps any rank from pushing into a peer's buffer before the peer has emptied it.
    if not _mnnvl_workspace_all_succeeded(comm, error is None):
        raise RuntimeError("moe_front head workspace failed on at least one rank") from error
    _workspaces[mapping] = ws
    return ws


def _launch_config(
    num_tokens: int,
    k_in: int,
    world: int,
    shared_cols: int,
    ring: int,
    device: torch.device,
    *,
    full_verify: bool = False,
):
    """The launch of ``num_tokens <= _chunk_rows(...)`` rows: (world, shared_cols, head tiles, tiles, GEMV clusters per
    token half, k_in, ring, PDL, head_half, MMA token slots, token halves)."""
    mma_n = mma_n_of(min(num_tokens, 16))
    halves = 2 if num_tokens > 16 else 1
    capacity = max_clusters(device)
    # One round with the head in 64-row half-tiles where it fits (TP16): every head k-tile on chip before the wait.
    half = half_geometry(world, shared_cols, capacity, k_in, ring, mma_n, halves)
    head_half = half is not None
    ht, st, clusters = half if head_half else geometry(world, shared_cols, capacity, mma_n)
    rounds_max = (ht + st + clusters - 1) // clusters
    eff_ring = (
        5
        if (
            ring == DEFAULT_RING
            and mma_n == MMA_N
            and shared_cols > 0
            and rounds_max == 1
            and k_in // CTA_K // SPLIT >= 5
        )
        else ring
    )
    if (
        full_verify
        and world == 8
        and k_in == 7168
        and ring == DEFAULT_RING
        and halves == 2
        and not head_half
        and clusters == ht
        and shared_cols == 0
    ):
        # The TP8 head has one round. Stage five of each split's seven weight tiles before the activation wait.
        eff_ring = 5
    use_pdl = get_env_enable_pdl()
    return (
        world,
        shared_cols,
        ht,
        ht + st,
        clusters,
        k_in,
        eff_ring,
        use_pdl,
        head_half,
        mma_n,
        halves,
    )


@functools.lru_cache(maxsize=None)
def _chunk_rows(world: int, shared_cols: int, k_in: int, ring: int, device_index: int) -> int:
    """Rows of one launch: 32 where two token halves of GEMV clusters and the role clusters of 32 rows fit on the GPU
    at once (head half-tiles, else 128-row head tiles: TP8), else 16."""
    capacity = _max_clusters_of(device_index)
    if half_geometry(world, shared_cols, capacity, k_in, ring, 16, 2) is not None:
        return M_CHUNK
    tiles = head_tiles(world) + shared_cols // 64
    return M_CHUNK if 2 * tiles + role_clusters_of(M_CHUNK) <= capacity else 16


def _chunks(num_tokens: int, rows: int = M_CHUNK):
    """Row ranges of the launches of one call: ``rows`` rows each, the last one shorter."""
    return [(r0, min(num_tokens, r0 + rows)) for r0 in range(0, num_tokens, rows)]


def _full_verify(m: int, world: int, cols: int, sort: bool, nvfp4: bool) -> bool:
    if not sort or not nvfp4:
        return False
    if world == 8 and cols == 0:
        return m in (24, 30)
    return world == 16 and cols == 384 and m == 8


def is_compiled(num_tokens: int, k_in: int, world: int, shared_cols: int, device: torch.device,
                gate_cap: float = 1.0, linear_cap: float = 1.0, ring: int = DEFAULT_RING,
                do_sort: bool = False, nvfp4: bool = False) -> bool:  # fmt: skip
    """Whether every kernel variant a :func:`run_moe_front` call on ``num_tokens`` rows launches is compiled."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    chunks = _chunks(num_tokens, _chunk_rows(world, shared_cols, k_in, ring, index))
    need = [(r1 - r0, do_sort and i == len(chunks) - 1) for i, (r0, r1) in enumerate(chunks)]
    for n, sort in need:
        full_verify = n == num_tokens and _full_verify(n, world, shared_cols, sort, nvfp4)
        cfg = _launch_config(n, k_in, world, shared_cols, ring, device, full_verify=full_verify)
        key = (cfg, float(gate_cap), float(linear_cap), sort, bool(nvfp4), full_verify)
        if key not in _compiled:
            return False
    return True


def runner_sort_fits(num_tokens: int, local_num: int, tile: int) -> bool:
    """Whether the front can write the runner's routing for ``num_tokens`` rows (tiles of ``tile``, a power of two)."""
    return (
        0 < num_tokens <= SORT_MAX_TOKENS
        and 0 < local_num <= SORT_MAX_LOCAL
        and tile >= 1
        and tile & (tile - 1) == 0
    )


def run_moe_front(
    x: torch.Tensor,
    w_front: torch.Tensor,
    bias: torch.Tensor,
    routed_scaling_factor: float,
    ws: dict,
    shared_cols: int = 0,
    gate_cap: float = 1.0,
    linear_cap: float = 1.0,
    ring: int = DEFAULT_RING,
    sort: Optional[Tuple[int, int, int, int]] = None,
    nvfp4_scale: Optional[torch.Tensor] = None,
    flat_prerouted: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[list | torch.Tensor],
]:
    """``x`` BF16 ``[M <= 32, 7168]`` (the MoE input, the same on every rank of the group), ``w_front`` from
    :func:`front_weight`, ``bias`` the routing bias FP32 ``[896]``, ``ws`` from :func:`head_workspace`. Returns
    ``(topk_ids int32 [M, 16], topk_weights bf16 [M, 16], quantized, scales, shared bf16 [M, shared_cols] or None,
    prerouted)``: the top-16 and routing weights of the gathered router logits (the TRTLLM-Gen runner's in-kernel
    routing) and the quantized gathered latent (MXFP8 when ``nvfp4_scale`` is None; NVFP4 packed e2m1 ``[M, 1792]``
    uint8 + linear E4M3 scales ``[M, 224]`` uint8 when ``nvfp4_scale`` is given). With ``sort = (tile,
    local_expert_offset, local_num_experts, num_experts)`` (:func:`runner_sort_fits`), the sixth element holds the
    runner sort tables (either a list of six tensors or, with ``flat_prerouted=True``, one flat int32 buffer in
    ``prerouted_table_sizes`` order for ``fp4_block_scale_moe_runner``)."""
    world = ws["world"]
    if not can_run(x, w_front, world, shared_cols, ring):
        raise ValueError(
            f"moe_front: unsupported call x {tuple(x.shape)} {x.dtype}, w_front {tuple(w_front.shape)} "
            f"{w_front.dtype}, world {world}, shared_cols {shared_cols}, ring {ring}"
        )
    num_tokens = x.shape[0]
    device = x.device
    if not x.is_contiguous():
        x = x.contiguous()
    topk_ids = torch.empty(num_tokens, TOP_K, dtype=torch.int32, device=device)
    topk_weights = torch.empty(num_tokens, TOP_K, dtype=torch.bfloat16, device=device)
    if nvfp4_scale is not None:
        if not (
            nvfp4_scale.dtype == torch.float32 and nvfp4_scale.numel() == 1 and nvfp4_scale.is_cuda
        ):
            raise ValueError("nvfp4_scale must be a 1-element FP32 CUDA tensor for NVFP4 moe_front")
        nvfp4_scale = nvfp4_scale.reshape(1).contiguous()
        quantized = torch.empty(num_tokens, HIDDEN_SIZE // 2, dtype=torch.uint8, device=device)
        scales = torch.empty(
            num_tokens, HIDDEN_SIZE // _rq.NVFP4_SF_VEC_SIZE, dtype=torch.uint8, device=device
        )
    else:
        quantized = torch.empty(num_tokens, HIDDEN_SIZE, dtype=torch.float8_e4m3fn, device=device)
        scales = torch.empty(
            num_tokens, HIDDEN_SIZE // SF_VEC_SIZE, dtype=torch.uint8, device=device
        )
    shared = (
        torch.empty(num_tokens, shared_cols, dtype=torch.bfloat16, device=device)
        if shared_cols
        else None
    )
    prerouted = None
    prerouted_out: Optional[list | torch.Tensor] = None
    if sort is not None:
        tile, _, local_num, num_experts = sort
        if not runner_sort_fits(num_tokens, local_num, tile):
            raise ValueError(
                f"moe_front: no runner sort for M {num_tokens}, {local_num} experts, tile {tile}"
            )
        i32 = dict(dtype=torch.int32, device=device)
        if flat_prerouted:
            sizes = prerouted_table_sizes(num_tokens, TOP_K, local_num, tile)
            flat = torch.empty(sum(sizes), **i32)
            positions, tokens, experts, limits, count, padded = flat.split(sizes)
            prerouted = [positions, tokens, padded, experts, limits, count]
            prerouted_out = flat
        else:
            expanded = num_tokens * TOP_K
            filled = min(num_experts, expanded)
            max_ctas = filled + (expanded - filled) // tile
            prerouted = [
                torch.empty((expanded,), **i32),
                torch.empty((max_ctas * tile + 1,), **i32),
                torch.empty((1,), **i32),
                torch.empty((max_ctas,), **i32),
                torch.empty((max_ctas,), **i32),
                torch.empty((1,), **i32),
            ]
            prerouted_out = prerouted
    index = device.index if device.index is not None else torch.cuda.current_device()
    for r0, r1 in _chunks(num_tokens, _chunk_rows(world, shared_cols, x.shape[1], ring, index)):
        last = r1 == num_tokens
        _launch(
            x[r0:r1], w_front, bias, routed_scaling_factor, ws, shared_cols, gate_cap, linear_cap, ring,
            (topk_ids[r0:r1], topk_weights[r0:r1], quantized[r0:r1], scales[r0:r1],
             shared[r0:r1] if shared is not None else None),
            sort if last else None, prerouted if last else None, topk_ids, num_tokens,
            nvfp4_scale=nvfp4_scale,
        )  # fmt: skip
    return topk_ids, topk_weights, quantized, scales, shared, prerouted_out


def _launch(x, w_front, bias, routed_scaling_factor, ws, shared_cols, gate_cap, linear_cap, ring, outs, sort,
            prerouted, sort_ids, sort_tokens, nvfp4_scale=None) -> None:  # fmt: skip
    """One front launch on ``x`` (``<= _chunk_rows`` rows) into the row views ``outs``; with ``sort`` it also writes the
    runner's routing ``prerouted`` of all ``sort_tokens`` rows of ``sort_ids`` (this launch's rows last)."""
    import cuda.bindings.driver as cuda_driver
    from cutlass.cute.runtime import from_dlpack

    world, rank = ws["world"], ws["rank"]
    num_tokens, k_in = x.shape
    device = x.device
    topk_ids, topk_weights, quantized, scales, shared = outs
    flags = ws["flags"]
    # A head-only front still hands the kernel an aligned shared-output argument it never writes.
    shared_arg = shared if shared is not None else flags.view(torch.int16).view(-1)
    nvfp4 = nvfp4_scale is not None
    # NVFP4: the global scale's bits (one FP32 word); MXFP8 hands the kernel an int32 word it never reads.
    sf_arg = nvfp4_scale.reshape(-1).view(torch.int32) if nvfp4 else flags.view(-1)
    tile_log2 = local_offset = local_num = 0
    if sort is not None:
        tile, local_offset, local_num, _ = sort
        tile_log2 = tile.bit_length() - 1
        sort_id_arg = sort_ids
        sort_out_args = prerouted
    else:
        sort_id_arg = flags
        sort_out_args = [flags] * 6

    def arg2(t):
        return from_dlpack(t.detach(), assumed_align=16).mark_layout_dynamic(leading_dim=1)

    def arg(t, align: int = 16):
        return from_dlpack(t.detach(), assumed_align=align).mark_layout_dynamic(leading_dim=0)

    args = (
        arg2(w_front),
        arg2(x),
        arg(bias.contiguous().view(-1)),
        arg(ws["uc"].view(-1)),
        arg(ws["mc"].view(-1)),
        arg(flags.view(-1)),
        arg(topk_ids.reshape(-1)),
        arg(topk_weights.reshape(-1).view(torch.int16)),
        arg(quantized.reshape(-1).view(torch.int32)),
        arg(scales.reshape(-1)),
        arg(sf_arg),
        arg(shared_arg.reshape(-1).view(torch.int16)),
        arg(sort_id_arg.reshape(-1)),
        *(arg(t.reshape(-1), align=4) for t in sort_out_args),
    )
    poll = arg(ws["sort_poll"])
    stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
    do_sort = sort is not None
    full_verify = num_tokens == sort_tokens and _full_verify(
        num_tokens, world, shared_cols, do_sort, nvfp4
    )
    cfg = _launch_config(
        num_tokens, k_in, world, shared_cols, ring, device, full_verify=full_verify
    )
    _, _, ht, n_tiles, clusters, _, eff_ring, use_pdl, head_half, mma_n, halves = cfg
    key = (cfg, float(gate_cap), float(linear_cap), do_sort, nvfp4, full_verify)
    fn = _compiled.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "moe_front must run once per configuration outside CUDA-graph capture first"
            )
        with _compile_lock:
            fn = _compiled.get(key)
            if fn is None:
                fn = _compiled[key] = cute.compile(
                    moe_front_jit, *args, num_tokens, rank, float(routed_scaling_factor), local_offset,
                    local_num, tile_log2, sort_tokens, poll, world, shared_cols, ht, n_tiles, clusters, k_in, eff_ring,
                    float(gate_cap), float(linear_cap), use_pdl, head_half, do_sort, mma_n, halves, nvfp4, stream,
                    full_verify,
                )  # fmt: skip
    fn(
        *args, num_tokens, rank, float(routed_scaling_factor), local_offset, local_num, tile_log2, sort_tokens,
        poll, stream,
    )  # fmt: skip
