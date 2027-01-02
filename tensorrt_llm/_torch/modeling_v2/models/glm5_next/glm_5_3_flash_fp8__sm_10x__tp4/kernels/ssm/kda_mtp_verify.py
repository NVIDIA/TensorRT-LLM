# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA speculative verify of GLM-5.3-Flash on warp-level tensor cores: one CTA of 256 threads per (head, request),
the recurrence in 3xTF32 ``mma.sync`` with the state in registers.

Computes the runtime verify contract of ``tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py``
(packed token rows, the gated output RMS norm fused, a bf16 output, K = V = 128, conv width 4) for an fp32 state
and at most three drafts, with the chunk (WY) form of ``kda_mtp_decode_v2.py``. With the chunk's cumulative
log-decay ``G_t`` (``c`` the golden token's chunk position):

* ``U0 = S0 K~^T``, ``O0 = S0 Q~^T`` with ``K~_t = k_t e^{G_t}``, ``Q~_j = q_j e^{G_{c+j}}``;
* ``L[t, s] = K~_t . Kb_s`` (``s < t``) and ``B[j, s] = Q~_j . Kb_s`` (``s <= c + j``), ``Kb_s = k_s e^{-G_s}``;
* ``V'_t = beta_t (v_t - U0_t - sum_{s<t} L[t, s] V'_s)`` (forward substitution);
* outputs ``o_j = O0_j + sum_s B[j, s] V'_s``; the committed state ``S0 e^{G_c} + sum_{s<=c} V'_s Kbar_s^T`` with
  ``Kbar_s = k_s e^{G_c - G_s}``.

Warp ``w`` holds state rows ``16 w .. 16 w + 15`` as the A fragments of m16n8k8 TF32 MMAs: the K axis permuted so
that a thread's elements are 16-byte chunks, the fragment rows ``g`` and ``g + 8`` mapped to rows whose staged
copies sit in different bank groups. Phases (CTA barriers between them):

* **Load.** Every operand but the state with ``cp.async``, the slot-independent ones under the slot loads. Once
  they are in, the gate warps bulk-copy each warp's 8 KB of state rows into shared memory (half of them rotated by
  64 bytes), each warp waiting on an mbarrier of its own: the state streams in under the next three phases.
  With ``FUSE_GATES`` the kernel is a programmatic dependent launch: before its grid-dependency wait it loads
  everything no earlier kernel of the step writes (the state rows, this head's ``f_b`` / ``g_b`` rows, the taps,
  the replay caches and conv windows), after it the new tokens' rows, beta logits and ``[f_a | g_a]`` rows.
* **Gate logits** (``FUSE_GATES``). ``g = f_a f_b^T`` (warps 0 .. 3) and ``onorm_g = g_a g_b^T`` (warps 4 .. 7)
  for this head's 128 channels: bf16 m16n8k16 MMAs over k-steps 0 .. 7 in order from zero accumulators, rounded
  once to bf16, the arithmetic of the batched GEMM they replace.
* **Per-token values.** The v2 kernel's precompute, each value by the same instructions (warps 0 .. 3: q and the
  gate, warps 4 .. 7: k, beta and v), so q, k, the gates, beta and v -- and the replay caches and conv windows
  written from them -- are bitwise those of the shared kernels.
* **Chunk coefficients**, per channel (thread ``kq`` the keys, ``kq + 128`` the queries): ``G_t``, ``K~`` and
  ``Q~`` (tf32 hi / lo parts), ``Kb``, ``e^{G_c}`` and ``Kbar`` (hi / lo, in the order of the commit's B
  fragments).
* **Coupling dots** on tensor cores (3xTF32, warps 0 .. 3 over 32 channels each), the partial sums added in warp
  order while the state arrives.
* **GEMM1.** ``U0`` and ``O0`` as ``S0hi K~hi + S0hi K~lo + S0lo K~hi`` and ``S0hi (Q~hi + Q~lo)``.
* **Solve** in the accumulator layout: each lane gathers ``U0`` of its two rows from its quad and runs their
  forward substitution and its outputs in fp32 (fixed summation order).
* **Epilogue, cache writes and commit.** Warps 0 .. 3 normalize the bf16-rounded outputs of one token each (the
  v2 epilogue) while warps 4 .. 7 write the new drafts' replay-cache rows and the conv windows. Then every warp
  commits its rows: ``e^{G_c} S0`` is the accumulator of ``V'hi Kbar_hi + V'lo Kbar_hi`` (one m16n8k8, the hi and
  lo parts of ``V'`` stacked on K) and ``V'hi Kbar_lo`` (one m16n8k4), whose C fragments are the state registers
  themselves (the update's N axis permuted to the A fragments' K order); each chunk is stored in place under the
  next chunk's MMAs.

Every (head, request) tile runs the same instructions whatever the grid, so results do not depend on the batch.
With ``FUSE_GATES`` the kernel releases its programmatic dependent (``o_proj``, whose weight loads do not wait)
after the precompute.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cute.typing import Int64
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm.logger import logger

#: K = V of the kernel, the conv width and its committed window.
HEAD_DIM = 128
CONV_WIDTH = 4
WINDOW = CONV_WIDTH - 1
#: Drafts per round the kernel takes: chunks of at most 2 * 3 + 1 = 7 tokens fit one 8-column MMA tile.
MAX_NUM_SPEC = 3
#: Threads per (head, request) tile: eight warps of 16 state rows.
NUM_THREADS = 256
#: Largest chunk-total log-decay magnitude: the unfactored coupling keys carry e^{-G_s}, finite in fp32.
MAX_LOG_DECAY = 80.0
#: Shared-memory row strides (bf16 elements) of the fused gate projections' operands: this head's f_b / g_b rows
#: and the new tokens' f_a / g_a rows, padded by 16 bytes so the MMA fragment reads are bank-conflict free.
_GW_STRIDE = HEAD_DIM + 8
_FA_STRIDE = 2 * HEAD_DIM + 8


def _words(n, asm, constraints, operands, *, loc, ip):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * n),
        operands,
        asm,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n)]


def _void(asm, constraints, operands, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        operands,
        asm,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_x4(addr: cutlass.Int32, *, loc=None, ip=None):
    """Four fp32 (16 B) from shared memory."""
    words = _words(
        4,
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        loc=loc,
        ip=ip,
    )
    return [w.bitcast(cutlass.Float32) for w in words]


@dsl_user_op
def _ld_shared_bf16x4(addr: cutlass.Int32, *, loc=None, ip=None):
    """Four bf16 (8 B) from shared memory, widened to fp32 (exact)."""
    w = _words(
        2,
        "ld.shared.v2.b32 {$0, $1}, [$2];",
        "=r,=r,r",
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        loc=loc,
        ip=ip,
    )
    return [
        (w[0] << 16).bitcast(cutlass.Float32),
        (w[0] & cutlass.Int32(-65536)).bitcast(cutlass.Float32),
        (w[1] << 16).bitcast(cutlass.Float32),
        (w[1] & cutlass.Int32(-65536)).bitcast(cutlass.Float32),
    ]


@dsl_user_op
def _st_shared_x4(addr, a, b, c, d, *, loc=None, ip=None):
    _void(
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_x4(addr, a, b, c, d, *, loc=None, ip=None):
    _void(
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_x2(addr, a, b, *, loc=None, ip=None):
    _void(
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_16(smem_addr, gmem_addr, *, loc=None, ip=None):
    _void(
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_all(*, loc=None, ip=None):
    _void("cp.async.commit_group;\n\tcp.async.wait_group 0;", "", [], loc=loc, ip=ip)


@dsl_user_op
def _bulk_copy_g2s(smem_addr, gmem_addr, size: int, mbar_addr, *, loc=None, ip=None):
    """``size`` bytes (a multiple of 16) from global to shared memory by the bulk-copy engine, completing on the
    mbarrier at ``mbar_addr``."""
    _void(
        f"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], {size}, [$2];",
        "r,l,r",
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar_addr).ir_value(loc=loc, ip=ip),
        ],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_k8(a, b, c, *, loc=None, ip=None):
    """``D = A B + C`` of one m16n8k8 TF32 MMA (fp32 accumulators); ``a`` four, ``b`` two, ``c`` four fp32 values
    in the PTX fragment order, the A / B values exact in tf32 or truncated by the tensor core."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Float32(x).bitcast(cutlass.Int32).ir_value(loc=loc, ip=ip) for x in a]
        + [cutlass.Float32(x).bitcast(cutlass.Int32).ir_value(loc=loc, ip=ip) for x in b]
        + [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in c],
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
        "{$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _mma_k4(a, b, c, *, loc=None, ip=None):
    """``D = A B + C`` of one m16n8k4 TF32 MMA; ``a`` two, ``b`` one, ``c`` four fp32 values."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Float32(x).bitcast(cutlass.Int32).ir_value(loc=loc, ip=ip) for x in a]
        + [cutlass.Float32(x).bitcast(cutlass.Int32).ir_value(loc=loc, ip=ip) for x in b]
        + [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in c],
        "mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 {$0, $1, $2, $3}, {$4, $5}, {$6}, {$7, $8, $9, $10};",
        "=f,=f,=f,=f,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _cvt_bf16x2(hi: cutlass.Float32, lo: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Int32:
    """Two fp32 rounded to nearest even into one bf16x2 word, ``lo`` in the low half."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
                cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_b32(addr, *, loc=None, ip=None) -> cutlass.Int32:
    """One 32-bit word from shared memory."""
    return _words(
        1,
        "ld.shared.b32 $0, [$1];",
        "=r,r",
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        loc=loc,
        ip=ip,
    )[0]


@dsl_user_op
def _st_shared_bf16_rn(addr, x, *, loc=None, ip=None):
    """``x`` rounded to the nearest bf16 (ties to even) into shared memory."""
    _void(
        "{\n\t.reg .b16 r;\n\tcvt.rn.bf16.f32 r, $1;\n\tst.shared.b16 [$0], r;\n\t}",
        "r,f",
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_bf16_k16(a, b, c, *, loc=None, ip=None):
    """``D = A B + C`` of one m16n8k16 BF16 MMA (fp32 accumulators); ``a`` four and ``b`` two bf16x2 words,
    ``c`` four fp32 values, in the PTX fragment order."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in a]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in b]
        + [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
        "{$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


def _tf32_hi(x):
    """``x`` rounded to the tf32 grid (to nearest on mantissa bit 13): exact in tf32, ``x - hi`` exact in fp32."""
    b = x.bitcast(cutlass.Int32)
    return ((b + cutlass.Int32(0x1000)) & cutlass.Int32(-8192)).bitcast(cutlass.Float32)


def _gaddr(tensor, coord):
    """Global address of ``tensor[coord]``."""
    return (tensor.iterator + cute.crd2idx(coord, tensor.layout)).toint()


def _saddr(tensor, offset):
    """Shared-memory address of element ``offset`` of a flat smem tensor."""
    return (tensor.iterator + offset).toint()


def _rot(row, col):
    """Element offset of ``(row, col)`` in a 128-column fp32 tile whose odd rows are rotated by 16 columns: the
    16-byte chunks two adjacent rows read for one MMA fragment then fall into different bank groups."""
    return row * 128 + ((col + 16 * (row & 1)) & 127)


def _rot_chunk(row, m, t):
    """Element offset of the 4-column chunk ``16 m + 4 t`` of ``row`` in such a tile."""
    return row * 128 + 16 * ((m + (row & 1)) & 7) + 4 * t


def _state_chunk(warp, gq, rr, c):
    """Element offset in the staged state of the 4-column chunk ``c`` (columns ``4 c .. 4 c + 3``) of the row
    that fragment row ``gq + 8 rr`` of warp ``warp`` holds: state row ``16 w + gq / 2 + 8 (gq % 2) + 4 rr``.
    Each warp's rows sit in two 4 KB blocks, rows ``16 w .. + 7`` as they are and rows ``16 w + 8 .. + 15``
    rotated by 64 bytes, so the two rows a quarter-warp reads for one fragment fall into different bank
    groups."""
    blk = gq % 2
    rb = gq // 2 + 4 * rr
    return 16 * warp * 128 + blk * 1024 + ((rb * 128 + 4 * c + 16 * blk) & 1023)


def _load_state_rows(sState, mbar, tile_addr, mt):
    """By one thread: warp ``mt``'s 16 state rows (8 KB) from the tile at ``tile_addr`` into the staged state,
    completing on the warp's mbarrier (rows ``16 mt .. + 7`` as they are, rows ``16 mt + 8 .. + 15`` rotated by 64
    bytes within their 4 KB, see _state_chunk)."""
    row_bytes = HEAD_DIM * 4
    src = tile_addr + (16 * mt) * row_bytes
    dst = _saddr(sState, 16 * mt * HEAD_DIM)
    mbar_addr = (mbar + mt).toint()
    _bulk_copy_g2s(dst, src, 8 * row_bytes, mbar_addr)
    _bulk_copy_g2s(dst + 8 * row_bytes + 64, src + 8 * row_bytes, 8 * row_bytes - 64, mbar_addr)
    _bulk_copy_g2s(dst + 8 * row_bytes, src + 16 * row_bytes - 64, 64, mbar_addr)


def _st_row4(tensor, coord, v):
    """Four fp32 values ``v`` as consecutive elements of ``tensor`` at ``coord`` (bf16: rounded to nearest
    even)."""
    if cutlass.const_expr(tensor.element_type.width == 16):
        _st_global_x2(_gaddr(tensor, coord), _cvt_bf16x2(v[1], v[0]), _cvt_bf16x2(v[3], v[2]))
    else:
        _st_global_x4(_gaddr(tensor, coord), *[x.bitcast(cutlass.Int32) for x in v])


@cute.kernel
def kda_mtp_verify_kernel(
    h0: cute.Tensor,
    x_q: cute.Tensor,
    x_k: cute.Tensor,
    x_v: cute.Tensor,
    w_q: cute.Tensor,
    w_k: cute.Tensor,
    w_v: cute.Tensor,
    cs_q: cute.Tensor,
    cs_k: cute.Tensor,
    cs_v: cute.Tensor,
    A_log: cute.Tensor,
    g: cute.Tensor,
    dt_bias: cute.Tensor,
    beta: cute.Tensor,
    onorm_g: cute.Tensor,
    onorm_weight: cute.Tensor,
    o: cute.Tensor,
    k_cache: cute.Tensor,
    g_cache: cute.Tensor,
    v_cache: cute.Tensor,
    beta_cache: cute.Tensor,
    ssm_state_indices: cute.Tensor,
    replay_state_indices: cute.Tensor,
    num_accepted_tokens: cute.Tensor,
    gate_in: cute.Tensor,
    f_b: cute.Tensor,
    g_b: cute.Tensor,
    scale: cutlass.Constexpr[float],
    NUM_SPEC: cutlass.Constexpr[int],
    lower_bound: cutlass.Constexpr[float],
    onorm_eps: cutlass.Constexpr[float],
    FUSE_GATES: cutlass.Constexpr[bool],
):
    """Grid ``(H, N)``, ``NUM_THREADS`` threads: CTA ``(h, n)`` verifies request ``n`` on head ``h``. Warp ``w``
    holds state rows ``16 w + g`` and ``16 w + g + 8`` (``g = lane / 4``), columns ``16 m + 4 t .. + 3`` (``t =
    lane % 4``, ``m = 0 .. 7``): the A fragments of k-steps ``2 m`` (columns ``+ 0``, ``+ 1``) and ``2 m + 1``
    (``+ 2``, ``+ 3``) of an m16n8k8 MMA whose K order puts column ``16 m + 4 t + 2 h + e`` at k-step ``2 m + h``,
    fragment column ``t + 4 e``.

    Tensors (dynamic layouts, unit stride on the last dimension unless noted): ``h0`` fp32 state pool ``[slots,
    H, 128, 128]``; ``x_q / x_k / x_v / g / onorm_g`` bf16 ``[1, T, H, 128]``; ``w_*`` fp32 ``[H * 128, 4]``;
    ``cs_*`` bf16 ``[R, H * 128, 3 + NUM_SPEC]`` with unit channel stride; ``A_log`` fp32 ``[H]``; ``dt_bias``
    fp32 ``[H * 128]``; ``beta`` bf16 ``[1, T, H]``; ``onorm_weight`` fp32 ``[128]``; ``o`` bf16 ``[1, T, H,
    128]``; ``k_cache / v_cache`` bf16 and ``g_cache`` fp32 ``[R, NUM_SPEC, H * 128]``; ``beta_cache`` bf16 ``[R,
    NUM_SPEC, H]``; int32 ``ssm_state_indices`` / ``replay_state_indices`` ``[N]`` and ``num_accepted_tokens``
    (replay-slot indexed)."""
    K = HEAD_DIM
    V = HEAD_DIM
    NT = NUM_THREADS
    NW = NT // 32
    NEW_TOK = 1 + NUM_SPEC
    T_MAX = 2 * NUM_SPEC + 1
    # Raw conv rows per stream: the committed window, the NUM_SPEC pending drafts, the new tokens.
    RAW_ROWS = WINDOW + NUM_SPEC + NEW_TOK
    vec_size = K // 32
    f32 = cutlass.Float32
    bf16 = cutlass.BFloat16

    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    i_h, i_n, _ = cute.arch.block_idx()
    # The request's slots are the first loads; the slot-independent copies below are issued under them.
    slot32 = ssm_state_indices[i_n]
    replay32 = replay_state_indices[i_n]
    hk = i_h * K
    ch128 = tidx % 128
    half = tidx // 128
    gq = lane // 4
    tq = lane % 4

    smem = cutlass.utils.SmemAllocator()
    # The staged state tile (see _state_chunk); after GEMM1 it holds the outputs for the epilogue.
    sState = smem.allocate_tensor(f32, cute.make_layout((V * K,)), 128)
    # one bulk-copy barrier per warp: each warp waits for its own 16 state rows
    mbar = smem.allocate_array(cutlass.Int64, NW)
    sRaw = smem.allocate_tensor(
        bf16, cute.make_layout((3 * RAW_ROWS * K,)), 16
    )  # [stream][row][ch]
    sOnW = smem.allocate_tensor(f32, cute.make_layout((V,)), 16)
    sNewOg = smem.allocate_tensor(bf16, cute.make_layout((NEW_TOK * V,)), 16)
    sKn = smem.allocate_tensor(f32, cute.make_layout((T_MAX * K,)), 16)  # normalized keys by token
    sGl = smem.allocate_tensor(f32, cute.make_layout((T_MAX * K,)), 16)  # log-decays by token
    # scaled normalized queries; after the chunk coefficients, the coupling dots' partial sums
    sQn = smem.allocate_tensor(f32, cute.make_layout((4 * K,)), 16)
    sVv = smem.allocate_tensor(f32, cute.make_layout((T_MAX * V,)), 16)  # values by token
    sBeta = smem.allocate_tensor(f32, cute.make_layout((16,)), 16)
    sEc = smem.allocate_tensor(f32, cute.make_layout((K,)), 16)  # e^{G_c}
    # Kbar hi / lo in the commit's B-fragment order: [s][m][(g ^ 2 s)][hi(2 m), hi(2 m + 1), lo(2 m), lo(2 m + 1)]
    sKbarP = smem.allocate_tensor(f32, cute.make_layout((4 * 8 * 8 * 4,)), 16)
    # [L (t * 8 + s) | B (64 + j * 8 + s)]
    sLB = smem.allocate_tensor(f32, cute.make_layout((128,)), 16)
    # One region, two lives: the precompute's inputs, then the MMA operand tiles of the chunk coefficients.
    sR1 = smem.allocate_tensor(f32, cute.make_layout((4 * 8 * K,)), 16)
    sKtH = cute.make_tensor(
        sR1.iterator + 0 * 8 * K, cute.make_layout((8 * K,))
    )  # K~ hi (rotated rows)
    sKtL = cute.make_tensor(sR1.iterator + 1 * 8 * K, cute.make_layout((8 * K,)))  # K~ lo
    sQP = cute.make_tensor(
        sR1.iterator + 2 * 8 * K, cute.make_layout((8 * K,))
    )  # [Q~ hi rows j | Q~ lo 4 + j]
    sKb = cute.make_tensor(sR1.iterator + 3 * 8 * K, cute.make_layout((8 * K,)))  # k e^{-G}
    sW = cute.make_tensor(
        sR1.iterator + 0, cute.make_layout((3 * K * CONV_WIDTH,))
    )  # [stream][ch][tap]
    sDt = cute.make_tensor(sR1.iterator + 1536, cute.make_layout((K,)))
    sRepG = cute.make_tensor(sR1.iterator + 1664, cute.make_layout((NUM_SPEC * K,)))
    sScal = cute.make_tensor(
        sR1.iterator + 2048, cute.make_layout((16,))
    )  # [pending betas | new | A_log]
    sNewG = cute.make_tensor(
        cute.recast_ptr(sR1.iterator + 2112, dtype=bf16), cute.make_layout((NEW_TOK * K,))
    )
    sRepK = cute.make_tensor(
        cute.recast_ptr(sR1.iterator + 2368, dtype=bf16), cute.make_layout((NUM_SPEC * K,))
    )
    sRepV = cute.make_tensor(
        cute.recast_ptr(sR1.iterator + 2560, dtype=bf16), cute.make_layout((NUM_SPEC * V,))
    )
    sGw = None
    sFa = None
    if cutlass.const_expr(FUSE_GATES):
        # this head's f_b rows, then its g_b rows: [256][_GW_STRIDE]; the new tokens' [f_a | g_a]: [NEW_TOK][_FA_STRIDE]
        sGw = smem.allocate_tensor(bf16, cute.make_layout((2 * K * _GW_STRIDE,)), 16)
        sFa = smem.allocate_tensor(bf16, cute.make_layout((NEW_TOK * _FA_STRIDE,)), 16)
    # The outputs for the epilogue in the state region (once every thread has its state rows in registers).
    sO = cute.make_tensor(
        sState.iterator + 0, cute.make_layout((NEW_TOK * V,))
    )  # outputs [token][row]

    # ---- load phase. Each warp's 16 state rows come by bulk copy on the warp's own mbarrier (8 KB each,
    #      contiguous: rows 16 w .. 16 w + 7 as they are, rows 16 w + 8 .. 16 w + 15 rotated by 64 bytes within their
    #      4 KB, see _state_chunk); everything else by cp.async.
    warp_mbar = mbar + warp
    if lane == 0:
        cute.arch.mbarrier_init(warp_mbar, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.mbarrier_arrive_and_expect_tx(warp_mbar, 16 * K * 4)

    def load_static():
        # the conv taps, dt_bias, the norm weight
        if half == 0:
            _cp_async_16(_saddr(sW, (0 * K + ch128) * CONV_WIDTH), _gaddr(w_q, (hk + ch128, 0)))
            _cp_async_16(_saddr(sW, (2 * K + ch128) * CONV_WIDTH), _gaddr(w_v, (hk + ch128, 0)))
        else:
            _cp_async_16(_saddr(sW, (1 * K + ch128) * CONV_WIDTH), _gaddr(w_k, (hk + ch128, 0)))
        if tidx < K // 4:
            _cp_async_16(_saddr(sDt, 4 * tidx), _gaddr(dt_bias, (hk + 4 * tidx,)))
        if (tidx >= K // 4) & (tidx < K // 2):
            c4 = tidx - K // 4
            _cp_async_16(_saddr(sOnW, 4 * c4), _gaddr(onorm_weight, (4 * c4,)))

    def load_new_tokens():
        # new token j: 16 chunks of 8 bf16 per row and stream (the gates' logits unless they are computed here)
        new_chunks = NEW_TOK * 16
        for s_ in cutlass.range_constexpr(3 if FUSE_GATES else 5):
            for it in cutlass.range_constexpr((new_chunks + NT - 1) // NT):
                c = it * NT + tidx
                if c < new_chunks:
                    j = c // 16
                    ch = 8 * (c % 16)
                    tok = i_n * NEW_TOK + j
                    if cutlass.const_expr(s_ < 3):
                        src = (x_q, x_k, x_v)[s_]
                        dst = _saddr(sRaw, (s_ * RAW_ROWS + WINDOW + NUM_SPEC + j) * K + ch)
                        _cp_async_16(dst, _gaddr(src, (0, tok, i_h, ch)))
                    elif cutlass.const_expr(s_ == 3):
                        _cp_async_16(_saddr(sNewG, j * K + ch), _gaddr(g, (0, tok, i_h, ch)))
                    else:
                        _cp_async_16(_saddr(sNewOg, j * V + ch), _gaddr(onorm_g, (0, tok, i_h, ch)))
        if cutlass.const_expr(FUSE_GATES):
            # the new tokens' f_a and g_a rows: 32 chunks of 8 bf16 each
            if tidx < NEW_TOK * 32:
                j = tidx // 32
                c8 = 8 * (tidx % 32)
                _cp_async_16(
                    _saddr(sFa, j * _FA_STRIDE + c8), _gaddr(gate_in, (i_n * NEW_TOK + j, c8))
                )

    def load_replay():
        # every pending draft (accepted or not) and the committed conv windows
        rep_chunks = NUM_SPEC * 16
        for s_ in cutlass.range_constexpr(6):
            for it in cutlass.range_constexpr((rep_chunks + NT - 1) // NT):
                c = it * NT + tidx
                if c < rep_chunks:
                    r = c // 16
                    ch = 8 * (c % 16)
                    if cutlass.const_expr(s_ < 3):
                        src = (cs_q, cs_k, cs_v)[s_]
                        dst = _saddr(sRaw, (s_ * RAW_ROWS + WINDOW + r) * K + ch)
                        _cp_async_16(dst, _gaddr(src, (replay, hk + ch, WINDOW + r)))
                    elif cutlass.const_expr(s_ == 3):
                        _cp_async_16(
                            _saddr(sRepK, r * K + ch), _gaddr(k_cache, (replay, r, hk + ch))
                        )
                    elif cutlass.const_expr(s_ == 4):
                        _cp_async_16(
                            _saddr(sRepV, r * V + ch), _gaddr(v_cache, (replay, r, hk + ch))
                        )
                    else:
                        # fp32 gates: 32 chunks of 4 per row
                        ch4 = 4 * (c % 16)
                        _cp_async_16(
                            _saddr(sRepG, r * K + ch4), _gaddr(g_cache, (replay, r, hk + ch4))
                        )
                        _cp_async_16(
                            _saddr(sRepG, r * K + 64 + ch4),
                            _gaddr(g_cache, (replay, r, hk + 64 + ch4)),
                        )
        win_chunks = WINDOW * 16
        for s_ in cutlass.range_constexpr(3):
            for it in cutlass.range_constexpr((win_chunks + NT - 1) // NT):
                c = it * NT + tidx
                if c < win_chunks:
                    w_ = c // 16
                    ch = 8 * (c % 16)
                    src = (cs_q, cs_k, cs_v)[s_]
                    _cp_async_16(
                        _saddr(sRaw, (s_ * RAW_ROWS + w_) * K + ch),
                        _gaddr(src, (replay, hk + ch, w_)),
                    )

    scal = cutlass.Float32(0.0)
    if cutlass.const_expr(FUSE_GATES):
        # A dependent launch (PDL): first everything no earlier kernel of the step writes -- the state rows, the
        # gates' up projections of this head, the conv taps, dt_bias, the norm weight, the replay caches and conv
        # windows, the pending drafts' betas and A_log -- then, after the grid-dependency wait, the new tokens'
        # rows and beta logits.
        slot = Int64(slot32)
        replay = Int64(replay32)
        tile_addr = _gaddr(h0, (slot, i_h, 0, 0))
        if lane == 0:
            _load_state_rows(sState, mbar, tile_addr, warp)
        # f_b then g_b rows of this head's channels (16 chunks of 8 bf16 per row): rows [0, 128) / [128, 256)
        for it in cutlass.range_constexpr(2 * K * 16 // NT):
            w_row = (it * NT + tidx) // 16
            w_col = 8 * (tidx % 16)
            if cutlass.const_expr(it * NT < K * 16):
                _cp_async_16(
                    _saddr(sGw, w_row * _GW_STRIDE + w_col), _gaddr(f_b, (hk + w_row, w_col))
                )
            else:
                _cp_async_16(
                    _saddr(sGw, w_row * _GW_STRIDE + w_col), _gaddr(g_b, (hk + w_row - K, w_col))
                )
        load_static()
        commit_len = num_accepted_tokens[replay]
        load_replay()
        if tidx < NUM_SPEC:
            scal = cutlass.Float32(beta_cache[replay, tidx, i_h])
        if tidx == NUM_SPEC + NEW_TOK:
            scal = A_log[i_h]
        cute.arch.griddepcontrol_wait()
        load_new_tokens()
        if (tidx >= NUM_SPEC) & (tidx < NUM_SPEC + NEW_TOK):
            scal = cutlass.Float32(beta[0, i_n * NEW_TOK + tidx - NUM_SPEC, i_h])
    else:
        # the slot-independent copies under the slot loads, then the slot-dependent ones; the state once the
        # operands are in
        load_static()
        load_new_tokens()
        slot = Int64(slot32)
        replay = Int64(replay32)
        commit_len = num_accepted_tokens[replay]
        load_replay()
        # scalars: the pending drafts' betas, the new tokens' beta logits, A_log (stored once they arrive)
        if tidx < NUM_SPEC:
            scal = cutlass.Float32(beta_cache[replay, tidx, i_h])
        if (tidx >= NUM_SPEC) & (tidx < NUM_SPEC + NEW_TOK):
            scal = cutlass.Float32(beta[0, i_n * NEW_TOK + tidx - NUM_SPEC, i_h])
        if tidx == NUM_SPEC + NEW_TOK:
            scal = A_log[i_h]
    if tidx <= NUM_SPEC + NEW_TOK:
        sScal[tidx] = scal
    # Only NUM_SPEC drafts can be pending: a larger count is clamped (as the shared kernels do).
    if commit_len > NUM_SPEC:
        commit_len = cutlass.Int32(NUM_SPEC)
    T_loop = commit_len + NEW_TOK
    _cp_async_wait_all()
    cute.arch.barrier()
    if cutlass.const_expr(not FUSE_GATES):
        # once the operands are in (the state is needed from GEMM1 on): lane 0 of gate warp w copies the rows of
        # warps w - 4 and w
        tile_addr = _gaddr(h0, (slot, i_h, 0, 0))
        if (lane == 0) & (warp >= NW // 2):
            for half_w in cutlass.range_constexpr(2):
                _load_state_rows(sState, mbar, tile_addr, warp - NW // 2 + (NW // 2) * half_w)
    else:
        # ---- the gates' up projections on tensor cores (bf16 m16n8k16, fp32 accumulators from zero over k-steps
        #      0 .. 7 in order, rounded once to bf16): warps 0 .. 3 the forget-gate logits (f_b rows), warps 4 .. 7
        #      the output-gate logits (g_b rows), 32 channels each, N = the new tokens (columns NEW_TOK .. 7 zero)
        role_gate = warp // 4
        gate_rows = role_gate * K
        g_acc = [[cutlass.Float32(0.0)] * 4 for _ in range(2)]
        fa_row = _saddr(sFa, gq * _FA_STRIDE + role_gate * K + 2 * tq)
        for g_ks in cutlass.range_constexpr(K // 16):
            g_b0 = cutlass.Int32(0)
            g_b1 = cutlass.Int32(0)
            if gq < NEW_TOK:
                g_b0 = _ld_shared_b32(fa_row + 32 * g_ks)
                g_b1 = _ld_shared_b32(fa_row + 32 * g_ks + 16)
            for g_mt in cutlass.range_constexpr(2):
                g_row = gate_rows + 32 * (warp % 4) + 16 * g_mt + gq
                g_addr = _saddr(sGw, g_row * _GW_STRIDE + 16 * g_ks + 2 * tq)
                g_a = [
                    _ld_shared_b32(g_addr),
                    _ld_shared_b32(g_addr + 8 * _GW_STRIDE * 2),
                    _ld_shared_b32(g_addr + 16),
                    _ld_shared_b32(g_addr + 8 * _GW_STRIDE * 2 + 16),
                ]
                g_acc[g_mt] = _mma_bf16_k16(g_a, [g_b0, g_b1], g_acc[g_mt])
        for g_e in cutlass.range_constexpr(4):
            g_tok = 2 * tq + g_e % 2
            if g_tok < NEW_TOK:
                for g_mt in cutlass.range_constexpr(2):
                    g_ch = 32 * (warp % 4) + 16 * g_mt + gq + 8 * (g_e // 2)
                    if role_gate == 0:
                        _st_shared_bf16_rn(_saddr(sNewG, g_tok * K + g_ch), g_acc[g_mt][g_e])
                    else:
                        _st_shared_bf16_rn(_saddr(sNewOg, g_tok * V + g_ch), g_acc[g_mt][g_e])
        # the forget-gate logits are read by warps 0 .. 3 only (the precompute below); the output-gate logits by
        # the epilogue, after the next CTA barrier
        if role_gate == 0:
            cute.arch.barrier(barrier_id=1, number_of_threads=128)

    # ---- per-token values (the v2 kernel's precompute, each value by the same instructions): warp w < 4
    #      computes the conv, SiLU and L2 norm of q and the gate of new token w, warp 4 + w the conv, SiLU and L2
    #      norm of k, beta and v. Raw position p of the sequence
    #      [window | accepted drafts | new tokens] is row p of sRaw below 3 + commit_len, row p + NUM_SPEC -
    #      commit_len above.
    r_q = cute.make_rmem_tensor(cute.make_layout((vec_size,)), cutlass.Float32)
    r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,)), cutlass.Float32)
    prow = cute.make_rmem_tensor(cute.make_layout((CONV_WIDTH,)), cutlass.Int32)
    role = warp // 4
    for j_it in cutlass.range_constexpr((NEW_TOK + 3) // 4):
        j = j_it * 4 + warp % 4
        if j < NEW_TOK:
            t = commit_len + j
            for w in cutlass.range_constexpr(CONV_WIDTH):
                p = t + w
                pr = p
                if p >= WINDOW + commit_len:
                    pr = p + NUM_SPEC - commit_len
                prow[w] = pr
            if role == 0:
                # q: conv, SiLU, L2 norm (scaled); the gate
                for i in cutlass.range(vec_size, unroll_full=True):
                    k_idx = i * 32 + lane
                    taps = _ld_shared_x4(_saddr(sW, (0 * K + k_idx) * CONV_WIDTH))
                    r_conv_0 = cutlass.Float32(0.0)
                    for w in cutlass.range_constexpr(CONV_WIDTH):
                        r_conv_0 += (
                            cutlass.Float32(sRaw[(0 * RAW_ROWS + prow[w]) * K + k_idx]) * taps[w]
                        )
                    e0 = cute.math.exp(-r_conv_0, fastmath=True)
                    r_q[i] = r_conv_0 * cute.arch.rcp_approx(cutlass.Float32(1.0) + e0)
                sum_q = 0.0
                for i in cutlass.range(vec_size, unroll_full=True):
                    sum_q += r_q[i] * r_q[i]
                r_exp_A = cute.math.exp(sScal[NUM_SPEC + NEW_TOK], fastmath=True)
                for i in cutlass.range(vec_size, unroll_full=True):
                    k_idx = i * 32 + lane
                    r_g_raw = cutlass.Float32(sNewG[j * K + k_idx])
                    r_g_raw = r_g_raw + sDt[k_idx]
                    exp_A_x = r_exp_A * r_g_raw
                    sigmoid_val = cute.arch.rcp_approx(
                        cutlass.Float32(1.0) + cute.math.exp(-exp_A_x, fastmath=True)
                    )
                    sGl[t * K + k_idx] = lower_bound * sigmoid_val
                for offset in [16, 8, 4, 2, 1]:
                    sum_q += cute.arch.shuffle_sync_bfly(
                        sum_q, offset=offset, mask=-1, mask_and_clamp=31
                    )
                rnorm_q_scaled = cute.math.rsqrt(sum_q + 1e-06, fastmath=True) * scale
                for i in cutlass.range(vec_size, unroll_full=True):
                    k_idx = i * 32 + lane
                    sQn[j * K + k_idx] = r_q[i] * rnorm_q_scaled
            else:
                # k: conv, SiLU, L2 norm; beta; v: conv, SiLU
                for i in cutlass.range(vec_size, unroll_full=True):
                    k_idx = i * 32 + lane
                    taps = _ld_shared_x4(_saddr(sW, (1 * K + k_idx) * CONV_WIDTH))
                    r_conv = cutlass.Float32(sRaw[(1 * RAW_ROWS + prow[0]) * K + k_idx]) * taps[0]
                    for w in cutlass.range_constexpr(1, CONV_WIDTH):
                        r_conv += (
                            cutlass.Float32(sRaw[(1 * RAW_ROWS + prow[w]) * K + k_idx]) * taps[w]
                        )
                    r_conv = r_conv * cute.arch.rcp_approx(
                        cutlass.Float32(1.0) + cute.math.exp(-r_conv, fastmath=True)
                    )
                    r_k[i] = r_conv
                sum_k = 0.0
                for i in cutlass.range(vec_size, unroll_full=True):
                    sum_k += r_k[i] * r_k[i]
                r_beta_t = cute.arch.rcp_approx(
                    cutlass.Float32(1.0) + cute.math.exp(-sScal[NUM_SPEC + j], fastmath=True)
                )
                if lane == 0:
                    sBeta[t] = r_beta_t
                for i in cutlass.range(vec_size, unroll_full=True):
                    v_idx = i * 32 + lane
                    taps = _ld_shared_x4(_saddr(sW, (2 * K + v_idx) * CONV_WIDTH))
                    _v_conv = 0.0
                    for w in cutlass.range_constexpr(CONV_WIDTH):
                        _v_conv += (
                            cutlass.Float32(sRaw[(2 * RAW_ROWS + prow[w]) * V + v_idx]) * taps[w]
                        )
                    _v_conv = _v_conv * cute.arch.rcp_approx(
                        cutlass.Float32(1.0) + cute.math.exp(-_v_conv, fastmath=True)
                    )
                    sVv[t * V + v_idx] = _v_conv
                for offset in [16, 8, 4, 2, 1]:
                    sum_k += cute.arch.shuffle_sync_bfly(
                        sum_k, offset=offset, mask=-1, mask_and_clamp=31
                    )
                rnorm_k = cute.math.rsqrt(sum_k + 1e-06, fastmath=True)
                for i in cutlass.range(vec_size, unroll_full=True):
                    k_idx = i * 32 + lane
                    sKn[t * K + k_idx] = r_k[i] * rnorm_k
    # accepted drafts (tokens t < commit_len) from the replay caches; padding tokens past T_loop are zero
    for t in cutlass.range_constexpr(NUM_SPEC):
        if t < commit_len:
            if half == 0:
                sKn[t * K + ch128] = cutlass.Float32(sRepK[t * K + ch128])
                sGl[t * K + ch128] = sRepG[t * K + ch128]
            else:
                sVv[t * V + ch128] = cutlass.Float32(sRepV[t * V + ch128])
                if ch128 == 0:
                    sBeta[t] = sScal[t]
    for t in cutlass.range_constexpr(NEW_TOK, T_MAX):
        if t >= T_loop:
            if half == 0:
                sKn[t * K + ch128] = cutlass.Float32(0.0)
                sGl[t * K + ch128] = cutlass.Float32(0.0)
            else:
                sVv[t * V + ch128] = cutlass.Float32(0.0)
                if ch128 == 0:
                    sBeta[t] = cutlass.Float32(0.0)
    cute.arch.barrier()
    if cutlass.const_expr(FUSE_GATES):
        # o_proj (the dependent) streams its weights from here on: earlier, its stream would slow the input
        # projection before this kernel and this kernel's loads
        cute.arch.griddepcontrol_launch_dependents()

    # ---- chunk coefficients per channel kq (thread kq the keys, kq + 128 the queries): cumulative gates, K~ and
    #      Q~ (tf32 hi / lo), Kb, e^{G_c} and Kbar (zero past the golden token); padding tokens have zero keys, so
    #      their K~ and Kb are zero
    kq = ch128
    r_G = cute.make_rmem_tensor(cute.make_layout((T_MAX,)), cutlass.Float32)
    g_run = cutlass.Float32(0.0)
    for t in cutlass.range_constexpr(T_MAX):
        g_run = g_run + sGl[t * K + kq]
        r_G[t] = g_run
    g_c = r_G[0]
    for t in cutlass.range_constexpr(1, NUM_SPEC + 1):
        if t == commit_len:
            g_c = r_G[t]
    if half == 0:
        # K~ (tf32 hi / lo) and Kb of every chunk token; zero rows past the chunk
        for t in cutlass.range_constexpr(T_MAX):
            k_t = sKn[t * K + kq]
            kt = k_t * cute.math.exp(r_G[t], fastmath=True)
            kt_hi = _tf32_hi(kt)
            sKtH[_rot(t, kq)] = kt_hi
            sKtL[_rot(t, kq)] = kt - kt_hi
            sKb[_rot(t, kq)] = k_t * cute.math.exp(-r_G[t], fastmath=True)
        for t in cutlass.range_constexpr(T_MAX, 8):
            sKtH[_rot(t, kq)] = cutlass.Float32(0.0)
            sKtL[_rot(t, kq)] = cutlass.Float32(0.0)
    else:
        # Q~ (tf32 hi / lo) of the new tokens (chunk position commit_len + j), e^{G_c} and Kbar
        for jn in cutlass.range_constexpr(NEW_TOK):
            g_j = r_G[jn]
            for c in cutlass.range_constexpr(1, NUM_SPEC + 1):
                if c == commit_len:
                    g_j = r_G[c + jn]
            qt = sQn[jn * K + kq] * cute.math.exp(g_j, fastmath=True)
            qt_hi = _tf32_hi(qt)
            sQP[_rot(jn, kq)] = qt_hi
            sQP[_rot(jn + 4, kq)] = qt - qt_hi
        for jn in cutlass.range_constexpr(NEW_TOK, 4):
            sQP[_rot(jn, kq)] = cutlass.Float32(0.0)
            sQP[_rot(jn + 4, kq)] = cutlass.Float32(0.0)
        sEc[kq] = cute.math.exp(g_c, fastmath=True)
        kq_m = kq // 16
        kq_r = kq % 16
        kq_g = ((kq_r // 4) * 2) + (kq_r % 2)
        kq_h = (kq_r // 2) % 2
        for s in cutlass.range_constexpr(4):
            kbar = cutlass.Float32(0.0)
            if cutlass.const_expr(s <= NUM_SPEC):
                kb_s = sKn[s * K + kq] * cute.math.exp(g_c - r_G[s], fastmath=True)
                if s <= commit_len:
                    kbar = kb_s
            kbar_hi = _tf32_hi(kbar)
            chunk = s * 64 + kq_m * 8 + (kq_g ^ (2 * s))
            sKbarP[4 * chunk + kq_h] = kbar_hi
            sKbarP[4 * chunk + 2 + kq_h] = kbar - kbar_hi
    cute.arch.barrier()

    # ---- coupling dots on tensor cores, 3xTF32, by warps 0 .. 3, each 32 channels (k-steps 4 w .. 4 w + 3) of
    #      A = [K~_0..7; Q~_0..3, 0] against B = Kb_0..7: D[t][s] = K~_t . Kb_s gives L, D[8 + j][s] = Q~_j . Kb_s
    #      gives B; the partial D of each warp into sQn, summed after the barrier (under the state's arrival)
    if warp < 4:
        cacc = [cutlass.Float32(0.0)] * 4
        # rows 8 + g of A: Q~_g for g < 4 (lane < 16; its lo part sits in lane + 16 of the Q~ tile), zero above
        qmask = cutlass.Int32(0) - cutlass.Int32(lane < 16)
        for mm in cutlass.range_constexpr(2):
            cm = 2 * warp + mm
            ckh = _ld_shared_x4(_saddr(sKtH, _rot_chunk(gq, cm, tq)))
            ckl = _ld_shared_x4(_saddr(sKtL, _rot_chunk(gq, cm, tq)))
            cqp = _ld_shared_x4(_saddr(sQP, _rot_chunk(gq, cm, tq)))
            ckb = _ld_shared_x4(_saddr(sKb, _rot_chunk(gq, cm, tq)))
            cqh = [
                (cqp[e].bitcast(cutlass.Int32) & qmask).bitcast(cutlass.Float32) for e in range(4)
            ]
            cql = [
                (
                    cute.arch.shuffle_sync_bfly(
                        cqp[e], offset=16, mask=-1, mask_and_clamp=31
                    ).bitcast(cutlass.Int32)
                    & qmask
                ).bitcast(cutlass.Float32)
                for e in range(4)
            ]
            kbh = [_tf32_hi(v) for v in ckb]
            kbl = [ckb[e] - kbh[e] for e in range(4)]
            for h in cutlass.range_constexpr(2):
                a_hi = [ckh[2 * h], cqh[2 * h], ckh[2 * h + 1], cqh[2 * h + 1]]
                a_lo = [ckl[2 * h], cql[2 * h], ckl[2 * h + 1], cql[2 * h + 1]]
                cacc = _mma_k8(a_hi, [kbh[2 * h], kbh[2 * h + 1]], cacc)
                cacc = _mma_k8(a_hi, [kbl[2 * h], kbl[2 * h + 1]], cacc)
                cacc = _mma_k8(a_lo, [kbh[2 * h], kbh[2 * h + 1]], cacc)
        _st_shared_x4(_saddr(sQn, warp * 128 + 4 * lane), cacc[0], cacc[1], cacc[2], cacc[3])
    cute.arch.barrier()
    # entry e of [L (8 x 8) | B (8 x 8)] (row e / 8, column e % 8): D in lane 4 (row % 8) + column / 2, element
    # 2 (row / 8) + column % 2 of each warp's partial; B[j][s] masked to s <= commit_len + j
    if tidx < 128:
        crow = tidx // 8
        ccol = tidx % 8
        src = 4 * (4 * (crow % 8) + ccol // 2) + 2 * (crow // 8) + ccol % 2
        total = sQn[src]
        for w in cutlass.range_constexpr(1, 4):
            total = total + sQn[w * 128 + src]
        if crow >= 8:
            if ccol > commit_len + crow - 8:
                total = cutlass.Float32(0.0)
        sLB[tidx] = total

    # ---- GEMM1: this warp's 16 state rows (A fragments, hi / lo) against [K~ hi; K~ lo; Q~ hi | Q~ lo]
    cute.arch.mbarrier_wait(warp_mbar, 0)
    # fragment rows gq and gq + 8 hold state rows row_a and row_a + 4
    row_a = 16 * warp + gq // 2 + 8 * (gq % 2)
    row_b = row_a + 4
    r_s = cute.make_rmem_tensor(cute.make_layout((64,)), cutlass.Float32)
    for rr in cutlass.range_constexpr(2):
        for m in cutlass.range_constexpr(8):
            w4 = _ld_shared_x4(_saddr(sState, _state_chunk(warp, gq, rr, 4 * m + tq)))
            for e in cutlass.range_constexpr(4):
                r_s[32 * rr + 4 * m + e] = w4[e]
    zero4 = [cutlass.Float32(0.0)] * 4
    acc_a = list(zero4)  # S0hi K~hi
    acc_b = list(zero4)  # S0hi K~lo
    acc_c = list(zero4)  # S0lo K~hi
    acc_q = list(zero4)  # S0hi [Q~hi | Q~lo]
    for m in cutlass.range_constexpr(8):
        kh = _ld_shared_x4(_saddr(sKtH, _rot_chunk(gq, m, tq)))
        kl = _ld_shared_x4(_saddr(sKtL, _rot_chunk(gq, m, tq)))
        qp = _ld_shared_x4(_saddr(sQP, _rot_chunk(gq, m, tq)))
        for h in cutlass.range_constexpr(2):
            x = [
                r_s[4 * m + 2 * h],
                r_s[32 + 4 * m + 2 * h],
                r_s[4 * m + 2 * h + 1],
                r_s[32 + 4 * m + 2 * h + 1],
            ]
            s_hi = [_tf32_hi(v) for v in x]
            s_lo = [x[e] - s_hi[e] for e in range(4)]
            acc_a = _mma_k8(s_hi, [kh[2 * h], kh[2 * h + 1]], acc_a)
            acc_b = _mma_k8(s_hi, [kl[2 * h], kl[2 * h + 1]], acc_b)
            acc_c = _mma_k8(s_lo, [kh[2 * h], kh[2 * h + 1]], acc_c)
            acc_q = _mma_k8(s_hi, [qp[2 * h], qp[2 * h + 1]], acc_q)
    u0 = [acc_a[e] + (acc_b[e] + acc_c[e]) for e in range(4)]
    # O0 of new token j: columns j (Q~hi) and j + 4 (Q~lo), held by lanes t and t ^ 2
    o0 = [
        acc_q[e] + cute.arch.shuffle_sync_bfly(acc_q[e], offset=2, mask=-1, mask_and_clamp=31)
        for e in range(4)
    ]
    # every warp's U0 / O0; the coupling entries
    cute.arch.barrier()

    # ---- solve in the accumulator layout: every lane of a quad gathers U0 of its two rows for all token columns
    #      (lane q of the quad holds columns 2 q and 2 q + 1), then runs the forward substitution of both rows
    quad = lane - tq
    ua = [cutlass.Float32(0.0)] * 8
    ub = [cutlass.Float32(0.0)] * 8
    for pq in cutlass.range_constexpr(4):
        for e in cutlass.range_constexpr(2):
            ua[2 * pq + e] = cute.arch.shuffle_sync(u0[e], offset=quad + pq)
            ub[2 * pq + e] = cute.arch.shuffle_sync(u0[2 + e], offset=quad + pq)
    betas = _ld_shared_x4(_saddr(sBeta, 0)) + _ld_shared_x4(_saddr(sBeta, 4))
    vpa = [cutlass.Float32(0.0)] * 8
    vpb = [cutlass.Float32(0.0)] * 8
    for t in cutlass.range_constexpr(T_MAX):
        ya = betas[t] * (sVv[t * V + row_a] - ua[t])
        yb = betas[t] * (sVv[t * V + row_b] - ub[t])
        if cutlass.const_expr(t > 0):
            lrow = [sLB[t * 8 + s] for s in range(t)]
            aa = [cutlass.Float32(0.0)] * 4
            ab = [cutlass.Float32(0.0)] * 4
            for s in cutlass.range_constexpr(t):
                aa[s % 4] = aa[s % 4] + lrow[s] * vpa[s]
                ab[s % 4] = ab[s % 4] + lrow[s] * vpb[s]
            vpa[t] = ya - betas[t] * ((aa[0] + aa[1]) + (aa[2] + aa[3]))
            vpb[t] = yb - betas[t] * ((ab[0] + ab[1]) + (ab[2] + ab[3]))
        else:
            vpa[t] = ya
            vpb[t] = yb
    # outputs of this lane's two new tokens (columns of its combined O0), bf16-rounded, by row for the epilogue
    j0 = 2 * (tq % 2)
    for e in cutlass.range_constexpr(2):
        jo = j0 + e
        brow = _ld_shared_x4(_saddr(sLB, 64 + jo * 8)) + _ld_shared_x4(_saddr(sLB, 64 + jo * 8 + 4))
        for rr in cutlass.range_constexpr(2):
            vp_r = vpa if cutlass.const_expr(rr == 0) else vpb
            a = [cutlass.Float32(0.0)] * 4
            for s in cutlass.range_constexpr(T_MAX):
                a[s % 4] = a[s % 4] + brow[s] * vp_r[s]
            o_val = o0[2 * rr + e] + ((a[0] + a[1]) + (a[2] + a[3]))
            if (tq < 2) & (jo < NEW_TOK):
                sO[jo * V + (row_a + 4 * rr)] = cutlass.Float32(cutlass.BFloat16(o_val))

    # every row's outputs
    cute.arch.barrier()

    # ---- the gated RMSNorm epilogue (the v2 kernel's): one token per warp, four rows per lane
    if warp < NEW_TOK:
        token_idx = warp
        pre_values = cute.make_rmem_tensor(cute.make_layout((V // 32,)), cutlass.Float32)
        rms_partial = cutlass.Float32(0.0)
        for i in cutlass.range(V // 32, unroll_full=True):
            v_idx = i * 32 + lane
            value = sO[token_idx * V + v_idx]
            gate = cutlass.Float32(sNewOg[token_idx * V + v_idx])
            sigmoid_gate = cute.arch.rcp_approx(
                cutlass.Float32(1.0) + cute.math.exp(-gate, fastmath=True)
            )
            pre_values[i] = value * sOnW[v_idx] * sigmoid_gate
            rms_partial += value * value
        for offset in [16, 8, 4, 2, 1]:
            rms_partial += cute.arch.shuffle_sync_bfly(
                rms_partial, offset=offset, mask=-1, mask_and_clamp=31
            )
        inv_rms = cute.math.rsqrt(
            rms_partial / cutlass.Float32(V) + cutlass.Float32(onorm_eps),
            fastmath=True,
        )
        output_row = i_n * NEW_TOK + token_idx
        for i in cutlass.range(V // 32, unroll_full=True):
            v_idx = i * 32 + lane
            o[0, output_row, i_h, v_idx] = cutlass.BFloat16(pre_values[i] * inv_rms)

    # ---- meanwhile, on the other warps: the new drafts' replay-cache rows and conv columns, and the committed
    #      conv windows (the raw inputs ending at the golden token); from shared memory, four channels per lane
    k4 = 4 * lane
    for job_it in cutlass.range_constexpr((NUM_SPEC + 3 + NW - NEW_TOK - 1) // (NW - NEW_TOK)):
        job = job_it * (NW - NEW_TOK) + (warp - NEW_TOK)
        if warp < NEW_TOK:
            job = cutlass.Int32(NUM_SPEC + 3)
        if job < NUM_SPEC:
            p = job
            t_c = commit_len + 1 + p
            _st_row4(k_cache, (replay, p, hk + k4), _ld_shared_x4(_saddr(sKn, t_c * K + k4)))
            _st_row4(g_cache, (replay, p, hk + k4), _ld_shared_x4(_saddr(sGl, t_c * K + k4)))
            _st_row4(v_cache, (replay, p, hk + k4), _ld_shared_x4(_saddr(sVv, t_c * V + k4)))
            # draft p + 1's raw inputs: sRaw row WINDOW + NUM_SPEC + 1 + p
            for s_ in cutlass.range_constexpr(3):
                cdst = (cs_q, cs_k, cs_v)[s_]
                _st_row4(
                    cdst,
                    (replay, hk + k4, WINDOW + p),
                    _ld_shared_bf16x4(
                        _saddr(sRaw, (s_ * RAW_ROWS + WINDOW + NUM_SPEC + 1 + p) * K + k4)
                    ),
                )
            if lane == 0:
                beta_cache[replay, p, i_h] = sBeta[t_c].to(beta_cache.element_type)
        elif job < NUM_SPEC + 3:
            s_w = job - NUM_SPEC
            for w in cutlass.range_constexpr(WINDOW):
                pos = commit_len + 1 + w
                pr = pos
                if pos >= WINDOW + commit_len:
                    pr = pos + NUM_SPEC - commit_len
                for s_ in cutlass.range_constexpr(3):
                    if s_w == s_:
                        cdst = (cs_q, cs_k, cs_v)[s_]
                        _st_row4(
                            cdst,
                            (replay, hk + k4, w),
                            _ld_shared_bf16x4(_saddr(sRaw, (s_ * RAW_ROWS + pr) * K + k4)),
                        )

    # ---- commit: S0 e^{G_c} + V'hi Kbar_hi + V'lo Kbar_hi (m16n8k8, K = [V'hi_0..3 | V'lo_0..3]) + V'hi Kbar_lo
    #      (m16n8k4), the C fragments being the state registers; each chunk goes back in place under the next
    #      chunk's MMAs
    vg = vpa[0]
    vg8 = vpb[0]
    for s in cutlass.range_constexpr(1, 4):
        if tq == s:
            vg = vpa[s]
            vg8 = vpb[s]
    vh0 = _tf32_hi(vg)
    vh1 = _tf32_hi(vg8)
    a8 = [vh0, vh1, vg - vh0, vg8 - vh1]
    a4 = [vh0, vh1]
    tile_out = _gaddr(h0, (slot, i_h, 0, 0))
    row_addrs = [tile_out + (row_a + 4 * rr) * (K * 4) for rr in range(2)]

    def store_chunk(m):
        # columns 16 m + 4 t .. + 3 of both rows, in place
        for rr in cutlass.range_constexpr(2):
            base = 32 * rr + 4 * m
            _st_global_x4(
                row_addrs[rr] + (16 * m + 4 * tq) * 4,
                r_s[base + 0].bitcast(cutlass.Int32),
                r_s[base + 1].bitcast(cutlass.Int32),
                r_s[base + 2].bitcast(cutlass.Int32),
                r_s[base + 3].bitcast(cutlass.Int32),
            )

    for m in cutlass.range_constexpr(8):
        ec = _ld_shared_x4(_saddr(sEc, 16 * m + 4 * tq))
        kb = _ld_shared_x4(_saddr(sKbarP, 4 * (tq * 64 + m * 8 + (gq ^ (2 * tq)))))
        for rr in cutlass.range_constexpr(2):
            for e in cutlass.range_constexpr(0, 4, 2):
                b = 32 * rr + 4 * m + e
                r_s[b], r_s[b + 1] = cute.arch.mul_packed_f32x2(
                    (r_s[b], r_s[b + 1]), (ec[e], ec[e + 1])
                )
        for h in cutlass.range_constexpr(2):
            cfrag = [
                r_s[4 * m + 2 * h],
                r_s[4 * m + 2 * h + 1],
                r_s[32 + 4 * m + 2 * h],
                r_s[32 + 4 * m + 2 * h + 1],
            ]
            d = _mma_k8(a8, [kb[h], kb[h]], cfrag)
            d = _mma_k4(a4, [kb[2 + h]], d)
            r_s[4 * m + 2 * h] = d[0]
            r_s[4 * m + 2 * h + 1] = d[1]
            r_s[32 + 4 * m + 2 * h] = d[2]
            r_s[32 + 4 * m + 2 * h + 1] = d[3]
        # the previous chunk's rows are final: stored under this chunk's MMAs
        if cutlass.const_expr(m > 0):
            store_chunk(m - 1)
    # the last chunk
    store_chunk(7)


@cute.jit
def _launch(
    h0: cute.Tensor,
    x_q: cute.Tensor,
    x_k: cute.Tensor,
    x_v: cute.Tensor,
    w_q: cute.Tensor,
    w_k: cute.Tensor,
    w_v: cute.Tensor,
    cs_q: cute.Tensor,
    cs_k: cute.Tensor,
    cs_v: cute.Tensor,
    A_log: cute.Tensor,
    g: cute.Tensor,
    dt_bias: cute.Tensor,
    beta: cute.Tensor,
    onorm_g: cute.Tensor,
    onorm_weight: cute.Tensor,
    o: cute.Tensor,
    k_cache: cute.Tensor,
    g_cache: cute.Tensor,
    v_cache: cute.Tensor,
    beta_cache: cute.Tensor,
    ssm_state_indices: cute.Tensor,
    replay_state_indices: cute.Tensor,
    num_accepted_tokens: cute.Tensor,
    gate_in: cute.Tensor,
    f_b: cute.Tensor,
    g_b: cute.Tensor,
    N: cutlass.Int32,
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    NUM_SPEC: cutlass.Constexpr[int],
    lower_bound: cutlass.Constexpr[float],
    onorm_eps: cutlass.Constexpr[float],
    FUSE_GATES: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    kda_mtp_verify_kernel(
        h0,
        x_q,
        x_k,
        x_v,
        w_q,
        w_k,
        w_v,
        cs_q,
        cs_k,
        cs_v,
        A_log,
        g,
        dt_bias,
        beta,
        onorm_g,
        onorm_weight,
        o,
        k_cache,
        g_cache,
        v_cache,
        beta_cache,
        ssm_state_indices,
        replay_state_indices,
        num_accepted_tokens,
        gate_in,
        f_b,
        g_b,
        scale,
        NUM_SPEC,
        lower_bound,
        onorm_eps,
        FUSE_GATES,
    ).launch(
        grid=(HV, N, 1),
        block=[NUM_THREADS, 1, 1],
        stream=stream,
        min_blocks_per_mp=2,
        use_pdl=FUSE_GATES,
    )


def _fits_32bit(tensor: torch.Tensor) -> bool:
    """Whether every element offset from the tensor's data pointer fits a 32-bit index."""
    limit = 2**31 - 1
    top = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        if abs(int(stride)) > limit:
            return False
        if size:
            top += (int(size) - 1) * abs(int(stride))
    return top <= limit


def _cute_arg(tensor: torch.Tensor, align: int):
    arg = from_dlpack(tensor, assumed_align=align, use_32bit_stride=_fits_32bit(tensor))
    for dim, stride in enumerate(tensor.stride()):
        if stride == 1:
            return arg.mark_layout_dynamic(dim)
    return arg.mark_layout_dynamic()


def _aligned(tensor: torch.Tensor, vector_bytes: int, unit_dim: int = -1) -> bool:
    """Every ``vector_bytes`` group along the unit-stride dimension ``unit_dim`` that starts at a multiple of
    the group is one aligned access."""
    size = tensor.element_size()
    if tensor.stride(unit_dim) != 1 or tensor.data_ptr() % vector_bytes:
        return False
    unit = unit_dim % tensor.dim()
    return all(
        (stride * size) % vector_bytes == 0 or extent == 1
        for d, (stride, extent) in enumerate(zip(tensor.stride(), tensor.shape))
        if d != unit
    )


def _supported(
    x_q,
    x_k,
    x_v,
    w_q,
    w_k,
    w_v,
    cs_q,
    cs_k,
    cs_v,
    A_log,
    g,
    dt_bias,
    beta,
    onorm_g,
    onorm_weight,
    recurrent_state,
    k_cache,
    g_cache,
    v_cache,
    beta_cache,
    ssm_state_indices,
    replay_state_indices,
    num_accepted_tokens,
    num_spec,
    lower_bound,
) -> bool:
    """Whether the kernel takes the call: an fp32 state with contiguous 16-byte aligned rows, at most
    ``MAX_NUM_SPEC`` drafts, K = V = 128 and conv width 4, the layer's dtypes, the 16-byte alignment of every
    row it copies with ``cp.async``, and a gate bound whose chunk total stays within ``MAX_LOG_DECAY``."""
    bf16, f32, i32 = torch.bfloat16, torch.float32, torch.int32
    heads = A_log.shape[0]
    tokens = ssm_state_indices.shape[0] * (1 + num_spec)
    return (
        1 <= num_spec <= MAX_NUM_SPEC
        and (2 * num_spec + 1) * abs(float(lower_bound)) <= MAX_LOG_DECAY
        and all(
            t.dtype == bf16
            and t.dim() == 4
            and t.shape[1:] == (tokens, heads, HEAD_DIM)
            and _aligned(t, 16)
            for t in (x_q, x_k, x_v, g, onorm_g)
        )
        and all(
            t.dtype == f32
            and t.is_contiguous()
            and t.shape == (heads * HEAD_DIM, CONV_WIDTH)
            and t.data_ptr() % 16 == 0
            for t in (w_q, w_k, w_v)
        )
        and all(
            t.dtype == bf16
            and t.dim() == 3
            and t.shape[1:] == (heads * HEAD_DIM, WINDOW + num_spec)
            and _aligned(t, 16, unit_dim=1)
            for t in (cs_q, cs_k, cs_v)
        )
        and A_log.dtype == f32
        and dt_bias.dtype == f32
        and dt_bias.shape == (heads * HEAD_DIM,)
        and _aligned(dt_bias, 16)
        and beta.dtype == bf16
        and beta.dim() == 3
        and beta.stride(-1) == 1
        and onorm_weight.dtype == f32
        and onorm_weight.shape == (HEAD_DIM,)
        and _aligned(onorm_weight, 16)
        and recurrent_state.dtype == f32
        and recurrent_state.dim() == 4
        and recurrent_state.shape[1:] == (heads, HEAD_DIM, HEAD_DIM)
        and recurrent_state.stride()[1:] == (HEAD_DIM * HEAD_DIM, HEAD_DIM, 1)
        and _aligned(recurrent_state, 16)
        and all(
            t.dtype == bf16 and t.shape[1:] == (num_spec, heads * HEAD_DIM) and _aligned(t, 16)
            for t in (k_cache, v_cache)
        )
        and g_cache.dtype == f32
        and g_cache.shape[1:] == (num_spec, heads * HEAD_DIM)
        and _aligned(g_cache, 16)
        and beta_cache.dtype == bf16
        and beta_cache.shape[1:] == (num_spec, heads)
        and beta_cache.stride(-1) == 1
        and all(
            t.dtype == i32 for t in (ssm_state_indices, replay_state_indices, num_accepted_tokens)
        )
    )


#: Assumed operand alignment (bytes) in the kernel's argument order: 16 B for the rows and pools it copies or
#: loads as vectors, the element size for the scalars, the beta rows and the output.
_ALIGNS = (16,) * 10 + (4, 16, 16, 2, 16, 16, 2, 16, 16, 16, 2, 4, 4, 4, 16, 16, 16)

# compile key -> compiled launcher
_compiled = {}
# argument signature -> compiled launcher, or None for a call the kernel does not take
_plans = {}


def _gates_supported(gate_in, f_b, g_b, tokens: int, heads: int) -> bool:
    """Whether the kernel can compute the gate logits itself: ``gate_in`` bf16 ``[T, >= 2 * 128]`` with 16-byte
    aligned unit-stride rows, ``f_b`` / ``g_b`` bf16 ``[H * 128, 128]`` with 16-byte aligned unit-stride rows."""
    bf16 = torch.bfloat16
    return (
        gate_in.dtype == bf16
        and gate_in.dim() == 2
        and gate_in.shape[0] == tokens
        and gate_in.shape[1] >= 2 * HEAD_DIM
        and _aligned(gate_in, 16)
        and all(
            t.dtype == bf16 and t.shape == (heads * HEAD_DIM, HEAD_DIM) and _aligned(t, 16)
            for t in (f_b, g_b)
        )
    )


def kda_mtp_verify(
    *,
    x_q,
    x_k,
    x_v,
    w_q,
    w_k,
    w_v,
    cs_q,
    cs_k,
    cs_v,
    g,
    beta,
    A_log,
    dt_bias,
    recurrent_state,
    k_cache,
    g_cache,
    v_cache,
    beta_cache,
    ssm_state_indices,
    num_accepted_tokens,
    num_spec,
    lower_bound,
    scale,
    onorm_g,
    onorm_weight,
    onorm_eps,
    replay_state_indices=None,
    out=None,
    gate_in=None,
    f_b=None,
    g_b=None,
):
    """Launch the kernel on the current stream and return its bf16 ``[1, T, H, 128]`` output (``out`` when given,
    which must be contiguous; a new tensor otherwise), or None when it does not take the call (see
    ``_supported``). The first call per operand layout compiles (CuTe DSL); later calls with the same argument
    signature launch the compiled kernel without checks.

    With ``gate_in`` (the new tokens' ``[f_a | g_a]`` rows, bf16 ``[T, >= 256]``), ``f_b`` and ``g_b`` (bf16
    ``[H * 128, 128]``) the kernel computes the forget-gate and output-gate logits itself, ``g = gate_in[:, :128]
    @ f_b^T`` and ``onorm_g = gate_in[:, 128:256] @ g_b^T`` rounded once to bf16 (``g`` and ``onorm_g`` are then
    not read and may be None), and launches as a programmatic dependent of the kernel before it."""
    fused = gate_in is not None
    replay = ssm_state_indices if replay_state_indices is None else replay_state_indices
    if fused:
        heads = A_log.shape[0]
        g = onorm_g = x_q
        gate_ops = (gate_in, f_b, g_b)
    else:
        row = x_q[0, :, 0, :]
        gate_ops = (row, row, row)
    operands = (
        recurrent_state,
        x_q,
        x_k,
        x_v,
        w_q,
        w_k,
        w_v,
        cs_q,
        cs_k,
        cs_v,
        A_log,
        g,
        dt_bias,
        beta,
        onorm_g,
        onorm_weight,
        k_cache,
        g_cache,
        v_cache,
        beta_cache,
        ssm_state_indices,
        replay,
        num_accepted_tokens,
        *gate_ops,
    )
    scalars = (int(num_spec), float(lower_bound), float(scale), float(onorm_eps), fused)
    signature = (
        scalars,
        tuple((t.dtype, t.shape, t.stride(), t.data_ptr() & 15) for t in operands),
    )
    if signature in _plans:
        plan = _plans[signature]
    else:
        plan = None
        if _supported(
            x_q,
            x_k,
            x_v,
            w_q,
            w_k,
            w_v,
            cs_q,
            cs_k,
            cs_v,
            A_log,
            g,
            dt_bias,
            beta,
            onorm_g,
            onorm_weight,
            recurrent_state,
            k_cache,
            g_cache,
            v_cache,
            beta_cache,
            ssm_state_indices,
            replay,
            num_accepted_tokens,
            int(num_spec),
            float(lower_bound),
        ) and (not fused or _gates_supported(gate_in, f_b, g_b, x_q.shape[1], heads)):
            plan = _compile(operands, x_q, scalars)
        _plans[signature] = plan
    if plan is None:
        return None
    if out is None:
        heads = A_log.shape[0]
        out = torch.empty(
            (1, x_q.shape[1], heads, HEAD_DIM), dtype=torch.bfloat16, device=x_q.device
        )
    t = operands
    plan(*t[:16], out, *t[16:], ssm_state_indices.shape[0])
    return out


def _compile(operands, x_q, scalars):
    num_spec, lower_bound, scale, onorm_eps, fused = scalars
    heads = operands[10].shape[0]
    out = torch.empty((1, x_q.shape[1], heads, HEAD_DIM), dtype=torch.bfloat16, device=x_q.device)
    args = (*operands[:16], out, *operands[16:])
    key = (
        tuple(
            (t.dtype, t.dim(), _fits_32bit(t), tuple(i for i, s in enumerate(t.stride()) if s == 1))
            for t in args
        ),
        scalars,
        heads,
    )
    plan = _compiled.get(key)
    if plan is None:
        logger.info(
            f"glm53 kda_mtp_verify: compiling num_spec={num_spec} heads={heads} fused_gates={fused}"
        )
        plan = cute.compile(
            _launch,
            *[_cute_arg(t, a) for t, a in zip(args, _ALIGNS)],
            operands[20].shape[0],
            scale=scale,
            HV=heads,
            NUM_SPEC=num_spec,
            lower_bound=lower_bound,
            onorm_eps=onorm_eps,
            FUSE_GATES=fused,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = plan
    return plan
