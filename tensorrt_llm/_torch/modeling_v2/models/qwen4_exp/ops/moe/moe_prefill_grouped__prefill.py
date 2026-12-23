# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A prefill chunk's routed experts over a rank's window, pre-routed: the rows permuted into
expert-major slots padded to 128-row M tiles, FC1 and FC2 as contiguous grouped FP8 block-scale
GEMMs (`blockwise_gemm_grouped`, the checkpoint's 1x128 / 128x128 scales as they are), then each
row's routing-weighted sum over its slots (fp32, a fixed tree).

No host synchronization, so a call is CUDA-graph capturable: buffers are sized for the worst case
of the call's rows and the GEMMs skip tiles past the live count. Slot ranks depend on scheduling,
the results do not."""

from __future__ import annotations

import struct

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator as _SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator as _SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper

from .blockwise_gemm_grouped import blockwise_gemm_grouped, blockwise_gemm_grouped_quant
from .fp8_block_scale_moe_runner__cached_dispatch import fp8_block_scale_moe_runner

#: Qwen3.8-Flash-Next's experts (the defaults below).
HIDDEN = 2560
INTER = 640
FC1_ROWS = 2 * INTER
TOPK = 10
#: (hidden, intermediate, top-k) the op runs: Qwen3.8-Flash-Next's and Qwen4-35B-A3B's experts.
GEOMETRIES = ((2560, 640, 10), (2048, 512, 8))
QWEN38_GEOMETRY = GEOMETRIES[0]
BLOCK = 128
#: Rows of a grouped GEMM's M tile; every expert's rows are padded to a multiple of it.
M_TILE = 128
E4M3_MAX = 448.0
#: The runner's floor of a 1x128 block's amax before its scale (`fp8_block_scale_moe_runner`).
ACT_AMAX_FLOOR = 1.0e-10
#: Columns of a finalize chunk (`_finalize_kernel`, one row a program).
FIN_BH = 512
#: Rows of an activation program (`_act_q_kernel`).
ACT_BM = 16
#: Counter stride (int32 words) of `_count_kernel`'s atomics: one 128-byte line an expert.
CNT_STRIDE = 32
#: Whether the finalize keeps two chunks in flight (`_finalize_pipe_kernel`, the same sums).
FIN_PIPE = True

#: (mma_tiler_mn, cluster_shape_mn) of FC1 / FC2, on 1-CTA instructions.
TACTICS = (((128, 128), (1, 1)), ((128, 128), (1, 1)))
#: FC1's epilogue stores the 1x128 e4m3 round trip (`epi_quant`), not fp32: same bits, 1/4 bytes.
EPI_QUANT = True


@triton.jit(do_not_specialize=["rows", "offset", "local"])
def _count_kernel(
    ids_ptr,
    cnt_ptr,
    rank_ptr,
    rows,
    offset,
    local,
    K: tl.constexpr,
    KP: tl.constexpr,
    RB: tl.constexpr,
    CS: tl.constexpr,
):
    """rank[r, k] = the next free rank of expert ids[r, k] (atomic), or -1 outside the window."""
    r = tl.program_id(0) * RB + tl.arange(0, RB)
    kk = tl.arange(0, KP)
    m = (r < rows)[:, None] & (kk < K)[None, :]
    e = tl.load(ids_ptr + r[:, None] * K + kk[None, :], mask=m, other=-1) - offset
    inw = m & (e >= 0) & (e < local)
    ec = tl.where(inw, e, 0)
    pos = tl.atomic_add(cnt_ptr + ec * CS, tl.where(inw, 1, 0), mask=inw, sem="relaxed")
    tl.store(rank_ptr + r[:, None] * K + kk[None, :], tl.where(inw, pos, -1), mask=m)


@triton.jit(do_not_specialize=["local"])
def _layout_kernel(
    cnt_ptr,
    cnt_out_ptr,
    roff_ptr,
    group_ptr,
    ntiles_ptr,
    local,
    LP: tl.constexpr,
    TB: tl.constexpr,
    MT: tl.constexpr,
    CS: tl.constexpr,
):
    """Program e: expert e's rows start at roff[e] (a multiple of MT), its M tiles name it in
    `group`; program 0 stores the live tile count; with CS > 1, e's count goes to `cnt_out`."""
    pe = tl.program_id(0)
    e = tl.arange(0, LP)
    c = tl.load(cnt_ptr + e * CS, mask=e < local, other=0)
    if CS > 1:
        tl.store(cnt_out_ptr + pe, tl.sum(tl.where(e == pe, c, 0), axis=0))
    t = (c + MT - 1) // MT
    tend = tl.cumsum(t, axis=0)
    mine = tl.sum(tl.where(e == pe, t, 0), axis=0)
    start = tl.sum(tl.where(e == pe, tend, 0), axis=0) - mine
    tl.store(roff_ptr + pe, start * MT)
    if pe == 0:
        tl.store(ntiles_ptr, tl.sum(t, axis=0))
    for j0 in range(0, mine, TB):
        j = j0 + tl.arange(0, TB)
        tl.store(group_ptr + start + j, tl.full([TB], 0, tl.int32) + pe, mask=j < mine)


@triton.jit(do_not_specialize=["xs_kb", "xs_t", "sf_m", "offset", "local"])
def _permute_kernel(
    xq_ptr,
    xsf_ptr,
    xs_kb,
    xs_t,
    ids_ptr,
    rank_ptr,
    roff_ptr,
    a_ptr,
    sfa_ptr,
    sf_m,
    offset,
    local,
    K: tl.constexpr,
    HW: tl.constexpr,
    HWP: tl.constexpr,
    NKB: tl.constexpr,
    NKBP: tl.constexpr,
):
    """Row t's e4m3 codes and NKB scales to each of its window slots (row roff[e] + rank)."""
    t = tl.program_id(0).to(tl.int64)
    w = tl.arange(0, HWP)
    wm = w < HW
    v = tl.load(xq_ptr + t * HW + w, mask=wm, other=0)
    kb = tl.arange(0, NKBP)
    kbm = kb < NKB
    sc = tl.load(xsf_ptr + kb * xs_kb + t * xs_t, mask=kbm, other=0.0)
    for k in tl.static_range(K):
        e = tl.load(ids_ptr + t * K + k) - offset
        if (e >= 0) & (e < local):
            dst = (tl.load(roff_ptr + e) + tl.load(rank_ptr + t * K + k)).to(tl.int64)
            tl.store(a_ptr + dst * HW + w, v, mask=wm)
            tl.store(sfa_ptr + kb.to(tl.int64) * sf_m + dst, sc, mask=kbm)


@triton.jit
def _requant(x, AMAX_MIN: tl.constexpr, QMAX: tl.constexpr):
    """1x128 e4m3 round trip along axis 1."""
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), AMAX_MIN)
    sc = tl.math.div_rn(amax, tl.full(amax.shape, QMAX, tl.float32))
    inv = tl.math.div_rn(tl.full(amax.shape, QMAX, tl.float32), amax)
    q = tl.minimum(tl.maximum(x * inv[:, None], -QMAX), QMAX).to(tl.float8e4nv)
    return q, sc


@triton.jit(do_not_specialize=["sf_m"])
def _act_kernel(
    c1_ptr,
    group_ptr,
    roff_ptr,
    cnt_ptr,
    ntiles_ptr,
    a2_ptr,
    sfa2_ptr,
    sf_m,
    I_: tl.constexpr,
    NB: tl.constexpr,
    NBP: tl.constexpr,
    QB: tl.constexpr,
    BM: tl.constexpr,
    MT: tl.constexpr,
    AMAX_MIN: tl.constexpr,
    QMAX: tl.constexpr,
):
    """BM rows of one M tile: fp32 up / gate -> e4m3 round trip -> silu(gate) * up -> e4m3 codes
    `a2[r, I_]` and M-major scales `sfa2[b, r]`; rows and tiles past the live ones skipped."""
    r0 = tl.program_id(0) * BM
    tile = r0 // MT
    if tile < tl.load(ntiles_ptr):
        g = tl.load(group_ptr + tile)
        lim = tl.load(roff_ptr + g) + tl.load(cnt_ptr + g)
        if r0 < lim:
            r2 = tl.arange(0, BM * NBP)
            r = r0 + r2 // NBP
            b = r2 % NBP
            ok = (r < lim) & (b < NB)
            row = r.to(tl.int64)
            cols = tl.arange(0, QB)
            off = row[:, None] * (2 * I_) + b[:, None] * QB + cols[None, :]
            up = tl.load(c1_ptr + off, mask=ok[:, None], other=0.0)
            gate = tl.load(c1_ptr + off + I_, mask=ok[:, None], other=0.0)
            uq, us = _requant(up, AMAX_MIN, QMAX)
            gq, gs = _requant(gate, AMAX_MIN, QMAX)
            u = uq.to(tl.float32) * us[:, None]
            gv = gq.to(tl.float32) * gs[:, None]
            h = gv * tl.sigmoid(gv) * u
            hq, hs = _requant(h, AMAX_MIN, QMAX)
            tl.store(
                a2_ptr + row[:, None] * I_ + b[:, None] * QB + cols[None, :],
                hq.to(tl.uint8, bitcast=True),
                mask=ok[:, None],
            )
            tl.store(sfa2_ptr + b.to(tl.int64) * sf_m + row, hs, mask=ok)


@triton.jit(do_not_specialize=["sf_m"])
def _act_q_kernel(
    q1_ptr,
    s1_ptr,
    group_ptr,
    roff_ptr,
    cnt_ptr,
    ntiles_ptr,
    a2_ptr,
    sfa2_ptr,
    sf_m,
    I_: tl.constexpr,
    NB: tl.constexpr,
    QB: tl.constexpr,
    BM: tl.constexpr,
    MT: tl.constexpr,
    AMAX_MIN: tl.constexpr,
    QMAX: tl.constexpr,
):
    """`_act_kernel` over FC1's stored codes `q1[r, 2 I_]` and M-major scales `s1[b, r]`."""
    r0 = tl.program_id(0) * BM
    tile = r0 // MT
    if tile < tl.load(ntiles_ptr):
        g = tl.load(group_ptr + tile)
        lim = tl.load(roff_ptr + g) + tl.load(cnt_ptr + g)
        if r0 < lim:
            r = r0 + tl.arange(0, BM)
            ok = r < lim
            row = r.to(tl.int64)
            cols = tl.arange(0, QB)
            for b in tl.static_range(NB):
                off = row[:, None] * (2 * I_) + b * QB + cols[None, :]
                uq = tl.load(q1_ptr + off, mask=ok[:, None], other=0).to(
                    tl.float8e4nv, bitcast=True
                )
                gq = tl.load(q1_ptr + off + I_, mask=ok[:, None], other=0).to(
                    tl.float8e4nv, bitcast=True
                )
                us = tl.load(s1_ptr + b * sf_m + row, mask=ok, other=0.0)
                gs = tl.load(s1_ptr + (b + NB) * sf_m + row, mask=ok, other=0.0)
                u = uq.to(tl.float32) * us[:, None]
                gv = gq.to(tl.float32) * gs[:, None]
                h = gv * tl.sigmoid(gv) * u
                hq, hs = _requant(h, AMAX_MIN, QMAX)
                tl.store(
                    a2_ptr + row[:, None] * I_ + b * QB + cols[None, :],
                    hq.to(tl.uint8, bitcast=True),
                    mask=ok[:, None],
                )
                tl.store(sfa2_ptr + b * sf_m + row, hs, mask=ok)


@triton.jit(do_not_specialize=["offset", "local", "row0"])
def _finalize_kernel(
    c2_ptr,
    ids_ptr,
    w_ptr,
    rank_ptr,
    roff_ptr,
    out_ptr,
    offset,
    local,
    row0,
    H: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BH: tl.constexpr,
    NCH: tl.constexpr,
):
    """Row t = row0 + program: its window slots' FC2 rows times their routing weights, summed in
    fp32 (a fixed tree), stored bf16 (zero with no slot in the window). A row reads only its own
    slots, so a launch over any row range writes the whole launch's bits there."""
    t = row0 + tl.program_id(0).to(tl.int64)
    kk = tl.arange(0, KP)
    km = kk < K
    e = tl.load(ids_ptr + t * K + kk, mask=km, other=-1) - offset
    inw = km & (e >= 0) & (e < local)
    ec = tl.where(inw, e, 0)
    rows = (
        tl.load(roff_ptr + ec, mask=inw, other=0)
        + tl.load(rank_ptr + t * K + kk, mask=inw, other=0)
    ).to(tl.int64)
    w = tl.where(inw, tl.load(w_ptr + t * K + kk, mask=km, other=0.0).to(tl.float32), 0.0)
    for ch in tl.static_range(NCH):
        cols = ch * BH + tl.arange(0, BH)
        cm = cols < H
        v = tl.load(
            c2_ptr + rows[:, None] * H + cols[None, :], mask=inw[:, None] & cm[None, :], other=0.0
        )
        acc = tl.sum(v.to(tl.float32) * w[:, None], axis=0)
        tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16), mask=cm)


@triton.jit(do_not_specialize=["offset", "local", "row0"])
def _finalize_pipe_kernel(
    c2_ptr,
    ids_ptr,
    w_ptr,
    rank_ptr,
    roff_ptr,
    out_ptr,
    offset,
    local,
    row0,
    H: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BH: tl.constexpr,
    NCH: tl.constexpr,
):
    """`_finalize_kernel` with chunk c + 1's loads issued before chunk c's store; the same sums."""
    t = row0 + tl.program_id(0).to(tl.int64)
    kk = tl.arange(0, KP)
    km = kk < K
    e = tl.load(ids_ptr + t * K + kk, mask=km, other=-1) - offset
    inw = km & (e >= 0) & (e < local)
    ec = tl.where(inw, e, 0)
    rows = (
        tl.load(roff_ptr + ec, mask=inw, other=0)
        + tl.load(rank_ptr + t * K + kk, mask=inw, other=0)
    ).to(tl.int64)
    w = tl.where(inw, tl.load(w_ptr + t * K + kk, mask=km, other=0.0).to(tl.float32), 0.0)
    cols = tl.arange(0, BH)
    v = tl.load(
        c2_ptr + rows[:, None] * H + cols[None, :],
        mask=inw[:, None] & (cols < H)[None, :],
        other=0.0,
    )
    for ch in tl.static_range(1, NCH):
        nc = ch * BH + tl.arange(0, BH)
        vn = tl.load(
            c2_ptr + rows[:, None] * H + nc[None, :],
            mask=inw[:, None] & (nc < H)[None, :],
            other=0.0,
        )
        pc = (ch - 1) * BH + tl.arange(0, BH)
        acc = tl.sum(v.to(tl.float32) * w[:, None], axis=0)
        tl.store(out_ptr + t * H + pc, acc.to(tl.bfloat16), mask=pc < H)
        v = vn
    lc = (NCH - 1) * BH + tl.arange(0, BH)
    acc = tl.sum(v.to(tl.float32) * w[:, None], axis=0)
    tl.store(out_ptr + t * H + lc, acc.to(tl.bfloat16), mask=lc < H)


def tile_bound(rows: int, local: int, topk: int = TOPK) -> int:
    """M tiles that hold any routing of `rows` rows over a `local`-expert window."""
    return -(-rows * min(topk, local) // M_TILE) + local


def _plan_prefix(xq, xsf, ids, wts, fc1, fc1_scale, fc2, fc2_scale, offset, tactics=None):
    """Allocate buffers and build the six pre-finalize stages `(count, layout, permute, fc1, act, fc2)`."""
    t1, t2 = tactics or TACTICS
    rows, HIDDEN = xq.shape
    local, FC1_ROWS = fc1.shape[0], fc1.shape[1]
    INTER = fc2.shape[2]
    TOPK = ids.shape[1]
    dev = xq.device
    assert (HIDDEN, INTER, TOPK) in GEOMETRIES and FC1_ROWS == 2 * INTER, (HIDDEN, INTER, TOPK)
    assert xq.is_contiguous() and ids.shape == (rows, TOPK)
    ids = ids.contiguous()
    wts = wts.contiguous()
    if rows == 0:
        return None, ids, wts, None, None, []
    tiles = tile_bound(rows, local, TOPK)
    m = tiles * M_TILE
    cs = CNT_STRIDE
    cntp = torch.empty(local * cs, dtype=torch.int32, device=dev)
    cnt = cntp if cs == 1 else torch.empty(local, dtype=torch.int32, device=dev)
    rank = torch.empty(rows, TOPK, dtype=torch.int32, device=dev)
    roff = torch.empty(local, dtype=torch.int32, device=dev)
    group = torch.empty(tiles, dtype=torch.int32, device=dev)
    ntiles = torch.empty(1, dtype=torch.int32, device=dev)
    # A (later the FC2 operand) and C (FC1's codes or fp32 accumulator, later FC2's bf16) are
    # reused in place: each is dead by the time its second use writes it (one stream).
    a = torch.empty(m * HIDDEN, dtype=torch.uint8, device=dev)
    sfa = torch.empty((HIDDEN // BLOCK) * m, dtype=torch.float32, device=dev)
    c = torch.empty(m * FC1_ROWS, dtype=torch.float32, device=dev)
    a1 = a.view(torch.float8_e4m3fn).view(m, HIDDEN)
    a2 = a[: m * INTER].view(m, INTER)
    sfa2 = sfa[: (INTER // BLOCK) * m].view(INTER // BLOCK, m)
    c2 = c.view(torch.bfloat16)[: m * HIDDEN].view(m, HIDDEN)
    epiq = EPI_QUANT and t1[0][1] == BLOCK
    q1 = c.view(torch.uint8)[: m * FC1_ROWS].view(m, FC1_ROWS)
    s1q = torch.empty(FC1_ROWS // BLOCK, m, dtype=torch.float32, device=dev) if epiq else None
    c1 = c.view(m, FC1_ROWS)
    rb = 16
    bm = 4

    def count():
        cntp.zero_()
        _count_kernel[(triton.cdiv(rows, rb),)](
            ids, cntp, rank, rows, offset, local, K=TOPK, KP=16, RB=rb, CS=cs, num_warps=4
        )

    def layout():
        _layout_kernel[(local,)](
            cntp,
            cnt,
            roff,
            group,
            ntiles,
            local,
            LP=triton.next_power_of_2(local),
            TB=128,
            MT=M_TILE,
            CS=cs,
            num_warps=4,
        )

    def permute():
        _permute_kernel[(rows,)](
            xq.view(torch.int32),
            xsf,
            xsf.stride(0),
            xsf.stride(1),
            ids,
            rank,
            roff,
            a.view(torch.int32),
            sfa,
            m,
            offset,
            local,
            K=TOPK,
            HW=HIDDEN // 4,
            HWP=triton.next_power_of_2(HIDDEN // 4),
            NKB=HIDDEN // BLOCK,
            NKBP=32,
            num_warps=4,
        )

    def fc1g():
        if epiq:
            blockwise_gemm_grouped_quant(
                a1,
                fc1,
                sfa.view(HIDDEN // BLOCK, m),
                fc1_scale,
                q1,
                s1q,
                group,
                ntiles,
                tiles,
                m,
                t1,
            )
        else:
            blockwise_gemm_grouped(
                a1, fc1, sfa.view(HIDDEN // BLOCK, m), fc1_scale, c1, group, ntiles, tiles, m, t1
            )

    def act():
        if epiq:
            _act_q_kernel[(m // ACT_BM,)](
                q1,
                s1q,
                group,
                roff,
                cnt,
                ntiles,
                a2,
                sfa2,
                m,
                I_=INTER,
                NB=INTER // BLOCK,
                QB=BLOCK,
                BM=ACT_BM,
                MT=M_TILE,
                AMAX_MIN=ACT_AMAX_FLOOR,
                QMAX=E4M3_MAX,
                num_warps=4,
            )
        else:
            _act_kernel[(m // bm,)](
                c1,
                group,
                roff,
                cnt,
                ntiles,
                a2,
                sfa2,
                m,
                I_=INTER,
                NB=INTER // BLOCK,
                NBP=8,
                QB=BLOCK,
                BM=bm,
                MT=M_TILE,
                AMAX_MIN=ACT_AMAX_FLOOR,
                QMAX=E4M3_MAX,
                num_warps=4,
            )

    def fc2g():
        blockwise_gemm_grouped(
            a2.view(torch.float8_e4m3fn), fc2, sfa2, fc2_scale, c2, group, ntiles, tiles, m, t2
        )

    stages = [
        ("count", count),
        ("layout", layout),
        ("permute", permute),
        ("fc1", fc1g),
        ("act", act),
        ("fc2", fc2g),
    ]
    return c2, ids, wts, rank, roff, stages


def _plan(xq, xsf, ids, wts, fc1, fc1_scale, fc2, fc2_scale, offset, tactics=None, fin_first=None):
    """One call's buffers and its launches in order as (name, launch) pairs, the last writing `out`;
    `fin_first = (r0, r1)` finalizes rows `[r0, r1)` before the rest (the same bits)."""
    rows, HIDDEN = xq.shape
    local = fc1.shape[0]
    TOPK = ids.shape[1]
    c2, ids, wts, rank, roff, stages = _plan_prefix(
        xq, xsf, ids, wts, fc1, fc1_scale, fc2, fc2_scale, offset, tactics
    )
    out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=xq.device)
    if rows == 0:
        return out, []
    fin = _finalize_pipe_kernel if FIN_PIPE else _finalize_kernel

    def finalize_rows(r0, r1):
        if r1 <= r0:
            return
        fin[(r1 - r0,)](
            c2,
            ids,
            wts,
            rank,
            roff,
            out,
            offset,
            local,
            r0,
            H=HIDDEN,
            K=TOPK,
            KP=16,
            BH=FIN_BH,
            NCH=triton.cdiv(HIDDEN, FIN_BH),
            num_warps=4,
        )

    if fin_first is None:
        return out, stages + [("finalize", lambda: finalize_rows(0, rows))]
    r0, r1 = fin_first
    assert 0 <= r0 <= r1 <= rows and (r0 == 0 or r1 == rows), (fin_first, rows)
    rest = (r1, rows) if r0 == 0 else (0, r0)
    return out, stages + [
        ("finalize_first", lambda: finalize_rows(r0, r1)),
        ("finalize_rest", lambda: finalize_rows(*rest)),
    ]


def _moe_prefill_grouped(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    fc1: torch.Tensor,
    fc1_scale: torch.Tensor,
    fc2: torch.Tensor,
    fc2_scale: torch.Tensor,
    offset: int,
    tactics=None,
    fin_first=None,
    after_first=None,
) -> torch.Tensor:
    """This window's partial of the routed experts, `[rows, H]` bf16 (`(H, I, TOPK)` one of
    `GEOMETRIES`, read off the operands): `xq` `[rows, H]`
    e4m3 (contiguous), `xsf` `[H / 128, rows]` fp32, `ids` / `wts` `[rows, TOPK]` over the
    whole routing space (ids outside `[offset, offset + local)` add nothing), the window's `fc1`
    `[local, 2I, H]` / `fc2` `[local, H, I]` e4m3 with fp32 128x128 scales. `fin_first = (r0, r1)`
    (rows at either end) finalizes those rows, calls `after_first(out)`, then finalizes the rest."""
    out, stages = _plan(
        xq, xsf, ids, wts, fc1, fc1_scale, fc2, fc2_scale, offset, tactics, fin_first
    )
    for name, launch in stages:
        launch()
        if name == "finalize_first" and after_first is not None:
            after_first(out)
    return out


#: A cell's experts (`MoePrefillGrouped.CELLS`): `hidden` / `inter` / `top_k`, one of
#: `GEOMETRIES`, and the routing space `experts`; a cell adds `tokens` rows over the window of
#: `local` experts from `offset`.
_QWEN38_EXPERTS = dict(hidden=2560, inter=640, top_k=10, experts=512)
_QWEN4_EXPERTS = dict(hidden=2048, inter=512, top_k=8, experts=256)


class MoePrefillGrouped(OpWrapper):
    """This window's partial of a prefill chunk's routed experts, pre-routed, `[rows, HIDDEN]`
    bf16 (see `_moe_prefill_grouped` for the operands). `fin_first = (r0, r1)` (rows at either
    end) finalizes those rows, calls `after_first(out)`, then finalizes the rest."""

    CELLS = (
        Cell(
            why="Qwen3.8 experts (2560 / 640, top 10 of 512): 2048 rows, 256-expert window at 0",
            spec=dict(_QWEN38_EXPERTS, tokens=2048, offset=0, local=256),
        ),
        Cell(
            why="Qwen3.8 experts: 4096 rows over the 256-expert window at 256",
            spec=dict(_QWEN38_EXPERTS, tokens=4096, offset=256, local=256),
        ),
        Cell(
            why="Qwen3.8 experts: 3000 rows (a partial M tile) over a 128-expert window at 128",
            spec=dict(_QWEN38_EXPERTS, tokens=3000, offset=128, local=128),
        ),
        Cell(
            why="Qwen4 experts (2048 / 512, top 8 of 256): 2048 rows over all 256 experts",
            spec=dict(_QWEN4_EXPERTS, tokens=2048, offset=0, local=256),
        ),
        Cell(
            why="Qwen4 experts: an 8192-row prefill chunk over all 256 experts",
            spec=dict(_QWEN4_EXPERTS, tokens=8192, offset=0, local=256),
        ),
        Cell(
            why="Qwen4 experts: 3000 rows over a 128-expert window at 64, not a multiple of it",
            spec=dict(_QWEN4_EXPERTS, tokens=3000, offset=64, local=128),
        ),
    )

    def __call__(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        ids: torch.Tensor,
        wts: torch.Tensor,
        fc1: torch.Tensor,
        fc1_scale: torch.Tensor,
        fc2: torch.Tensor,
        fc2_scale: torch.Tensor,
        offset: int,
        tactics=None,
        fin_first=None,
        after_first=None,
    ) -> torch.Tensor:
        return _moe_prefill_grouped(
            xq, xsf, ids, wts, fc1, fc1_scale, fc2, fc2_scale, offset, tactics, fin_first,
            after_first,
        )  # fmt: skip

    def reference(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        ids: torch.Tensor,
        wts: torch.Tensor,
        fc1: torch.Tensor,
        fc1_scale: torch.Tensor,
        fc2: torch.Tensor,
        fc2_scale: torch.Tensor,
        offset: int,
        tactics=None,
        fin_first=None,
        after_first=None,
    ) -> torch.Tensor:
        """`fp8_block_scale_moe_runner`'s pre-routed reference over the same window. `tactics`
        and `fin_first` pick launches, not a result; `after_first` is not called."""
        local = fc1.shape[0]
        return fp8_block_scale_moe_runner.reference(
            routing_logits=None,
            routing_bias=None,
            hidden_states=xq,
            hidden_states_scale=xsf,
            gemm1_weights=fc1,
            gemm1_weights_scale=fc1_scale,
            gemm2_weights=fc2,
            gemm2_weights_scale=fc2_scale,
            # The routing space only bounds the runner's `is_valid`; the reference reads the window.
            num_experts=offset + local,
            top_k=ids.shape[1],
            num_fused_shared_experts=None,
            n_group=None,
            topk_group=None,
            intermediate_size=fc2.shape[2],
            local_expert_offset=offset,
            local_num_experts=local,
            routed_scaling_factor=None,
            routing_method_type=1,
            topk_weights=wts,
            topk_ids=ids,
        )


moe_prefill_grouped = MoePrefillGrouped()


_READY: set = set()


def prefill_grouped_ready(local: int, geometry=QWEN38_GEOMETRY) -> bool:
    """Whether `warm_prefill_grouped` compiled this window's kernels (a call can be captured)."""
    return (TACTICS, local, EPI_QUANT, tuple(geometry)) in _READY


def warm_prefill_grouped(device, local: int, geometry=QWEN38_GEOMETRY) -> None:
    """Compile every kernel of `moe_prefill_grouped` for a `local`-expert window of `geometry`'s
    experts with one eager call whose rows all go to expert 0 (the GEMMs' shapes are dynamic).
    Idempotent."""
    key = (TACTICS, local, EPI_QUANT, tuple(geometry))
    if key in _READY:
        return
    HIDDEN, INTER, TOPK = geometry
    FC1_ROWS = 2 * INTER
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    rows = 2 * M_TILE
    fc1 = torch.zeros(1, FC1_ROWS, HIDDEN, dtype=torch.float8_e4m3fn, device=dev).expand(
        local, -1, -1
    )
    fc2 = torch.zeros(1, HIDDEN, INTER, dtype=torch.float8_e4m3fn, device=dev).expand(local, -1, -1)
    s1 = torch.ones(1, FC1_ROWS // BLOCK, HIDDEN // BLOCK, dtype=torch.float32, device=dev).expand(
        local, -1, -1
    )
    s2 = torch.ones(1, HIDDEN // BLOCK, INTER // BLOCK, dtype=torch.float32, device=dev).expand(
        local, -1, -1
    )
    xq = torch.zeros(rows, HIDDEN, dtype=torch.float8_e4m3fn, device=dev)
    xsf = torch.ones(HIDDEN // BLOCK, rows, dtype=torch.float32, device=dev)
    ids = torch.zeros(rows, TOPK, dtype=torch.int32, device=dev)
    ids[:, 1:] = -1
    wts = torch.ones(rows, TOPK, dtype=torch.bfloat16, device=dev)
    moe_prefill_grouped(xq, xsf, ids, wts, fc1, s1, fc2, s2, 0)
    torch.cuda.synchronize(dev)
    _READY.add(key)


# ---- Fused finalize + shared-expert combine + hyper-connection inject/rstd (CuTe DSL) -------

_FIN_HC_FEW_WARPS_MIN_ROWS = 512
_FIN_HC_STREAMS = 4
_FIN_HC_KERNELS: dict = {}
_FIN_HC_SMEM_MP: dict[int, int] = {}


def _iv(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, constraints, loc, ip, side_effects=False):
    return llvm.inline_asm(
        ret,
        [_iv(a, loc, ip) for a in args],
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _asm4(args, text, constraints, loc, ip, side_effects=False):
    ty = T.i32()
    res = _asm(
        llvm.StructType.get_literal([ty] * 4), args, text, constraints, loc, ip, side_effects
    )
    return [cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _cp16(dst, src, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(dst), cutlass.Int64(src)],
        "{ cp.async.cg.shared.global [$1], [$2], 16; mov.u32 $0, 0; }",
        "=r,r,l,~{memory}",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _cp16_if(dst, src, pred, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(dst), cutlass.Int64(src), cutlass.Int32(pred)],
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; @p cp.async.cg.shared.global [$1], [$2], 16; "
        "mov.u32 $0, 0; }",
        "=r,r,l,r,~{memory}",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _cp16_pred(dst, src, pred, *, loc=None, ip=None):
    """Copy 16 bytes when `pred != 0`, else zero-fill 16 bytes in SMEM without reading `src`."""
    _asm(
        T.i32(),
        [cutlass.Int32(dst), cutlass.Int64(src), cutlass.Int32(pred)],
        "{ .reg .pred p; .reg .u32 z; setp.ne.b32 p, $3, 0; selp.u32 z, 16, 0, p; "
        "cp.async.cg.shared.global [$1], [$2], 16, z; mov.u32 $0, 0; }",
        "=r,r,l,r,~{memory}",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _cp_commit(*, loc=None, ip=None):
    _asm(T.i32(), [], "{ cp.async.commit_group; mov.u32 $0, 0; }", "=r,~{memory}", loc, ip, True)


@dsl_user_op
def _bar_sync(*, loc=None, ip=None):
    _asm(T.i32(), [], "{ bar.sync 0; mov.u32 $0, 0; }", "=r,~{memory}", loc, ip, True)


@dsl_user_op
def _cp_wait(n: int, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [],
        "{ cp.async.wait_group %d; mov.u32 $0, 0; }" % n,
        "=r,~{memory}",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _lds_v4(addr, *, loc=None, ip=None):
    return _asm4(
        [cutlass.Int32(addr)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _lds_b64(addr, *, loc=None, ip=None):
    return cutlass.Int64(
        _asm(
            T.i64(),
            [cutlass.Int32(addr)],
            "ld.shared.b64 $0, [$1];",
            "=l,r,~{memory}",
            loc,
            ip,
            True,
        )
    )


@dsl_user_op
def _sts_b64(addr, val, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(addr), cutlass.Int64(val)],
        "{ st.shared.b64 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,l,~{memory}",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _sel_b64(flag, a, b, *, loc=None, ip=None):
    return cutlass.Int64(
        _asm(
            T.i64(),
            [cutlass.Int32(flag), cutlass.Int64(a), cutlass.Int64(b)],
            "{ .reg .pred q; setp.eq.b32 q, $1, 0; selp.b64 $0, $2, $3, q; }",
            "=l,r,l,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(addr)],
            "ld.shared.f32 $0, [$1];",
            "=f,r,~{memory}",
            loc,
            ip,
            True,
        )
    )


@dsl_user_op
def _sts_f32(addr, val, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(addr), cutlass.Float32(val)],
        "{ st.shared.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,f,~{memory}",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _ldg_i32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int64(addr)],
            "ld.global.b32 $0, [$1];",
            "=r,l,~{memory}",
            loc,
            ip,
            True,
        )
    )


@dsl_user_op
def _ldg_u16(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int64(addr)],
            "{ .reg .u16 h; ld.global.u16 h, [$1]; cvt.u32.u16 $0, h; }",
            "=r,l,~{memory}",
            loc,
            ip,
            True,
        )
    )


@dsl_user_op
def _stg_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [
            cutlass.Int64(addr),
            cutlass.Int32(a),
            cutlass.Int32(b),
            cutlass.Int32(c),
            cutlass.Int32(d),
        ],
        "{ st.global.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,l,r,r,r,r,~{memory}",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _stg_f32(addr, val, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Float32(val)],
        "{ st.global.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,f,~{memory}",
        loc,
        ip,
        True,
    )


@dsl_user_op
def _bf16_to_f32(u16_bits, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(u16_bits)],
            "{ .reg .b32 t; shl.b32 t, $1, 16; mov.b32 $0, t; }",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sigmoid_f32(x, *, loc=None, ip=None):
    """Triton `tl.sigmoid(fp32)` bit-exact: `1 / (1 + exp2(-x * log2(e)))` via `div.full.f32`."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(x)],
            "{ .reg .f32 t, e, d; mul.f32 t, $1, 0fBFB8AA3B; ex2.approx.f32 e, t; "
            "add.f32 d, e, 0f3F800000; div.full.f32 $0, 0f3F800000, d; }",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _unpack2(w, *, loc=None, ip=None):
    return cutlass.Int64(
        _asm(
            T.i64(),
            [cutlass.Int32(w)],
            "{ .reg .b32 a, b; shl.b32 a, $1, 16; and.b32 b, $1, 0xFFFF0000; mov.b64 $0, {a, b}; }",
            "=l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _splat2(x, *, loc=None, ip=None):
    return cutlass.Int64(
        _asm(T.i64(), [cutlass.Float32(x)], "mov.b64 $0, {$1, $1};", "=l,f", loc, ip)
    )


@dsl_user_op
def _mul2(a, b, *, loc=None, ip=None):
    return cutlass.Int64(
        _asm(
            T.i64(),
            [cutlass.Int64(a), cutlass.Int64(b)],
            "mul.rn.f32x2 $0, $1, $2;",
            "=l,l,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _fma2(a, b, c, *, loc=None, ip=None):
    return cutlass.Int64(
        _asm(
            T.i64(),
            [cutlass.Int64(a), cutlass.Int64(b), cutlass.Int64(c)],
            "fma.rn.f32x2 $0, $1, $2, $3;",
            "=l,l,l,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _add2(a, b, *, loc=None, ip=None):
    return cutlass.Int64(
        _asm(
            T.i64(),
            [cutlass.Int64(a), cutlass.Int64(b)],
            "add.rn.f32x2 $0, $1, $2;",
            "=l,l,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _hsum2(a, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int64(a)],
            "{ .reg .f32 x, y; mov.b64 {x, y}, $1; add.rn.f32 $0, x, y; }",
            "=f,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf16x2_of(a, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int64(a)],
            "{ .reg .f32 x, y; mov.b64 {x, y}, $1; cvt.rn.bf16x2.f32 $0, y, x; }",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _add_f32(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _rstd_op(ss, eps, width_hex: str, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(ss), cutlass.Float32(eps)],
            "{ .reg .f32 t; div.full.f32 t, $1, "
            + width_hex
            + "; add.f32 t, t, $2; rsqrt.approx.ftz.f32 $0, t; }",
            "=f,f,f",
            loc,
            ip,
        )
    )


def _hex(x: float) -> str:
    return "0f%08X" % struct.unpack("<I", struct.pack("<f", float(x)))[0]


class _MoeFinHcRstdCute:
    """Fused MoE finalize + shared-expert combine + 4-stream hyper-connection inject/rstd.

    Two-stage `cp.async.cg` SMEM ring over 512-column chunks, 4 warps (128 threads) per CTA:
    warps 0-1 gather even routing slots and update streams 0-1, warps 2-3 gather odd routing
    slots and update streams 2-3. Preserves `_finalize_pipe_kernel`'s exact `[2, 2]` warp
    `tl.sum` reduction tree and `_hc_inject_rstd_kernel`'s exact 2-warp `f32x2` square-sum
    tree so both `hc_out` and `rstd` are bitwise identical to the unfused two-launch path.
    """

    def __init__(self, hidden: int, topk: int, ctas_per_sm: int):
        self.H = hidden
        self.K = topk
        self.KH = topk // 2
        self.NCH = hidden // FIN_BH
        self.width_hex = _hex(hidden)
        self.ctas_per_sm = ctas_per_sm
        self.off_v = 0
        self.off_hc = topk * 1024
        self.off_sh = self.off_hc + 4096
        self.stage_bytes = self.off_sh + 1024
        self.off_scratch = 2 * self.stage_bytes
        self.smem_bytes = self.off_scratch + 4352

    @cute.jit
    def __call__(
        self,
        hc_tensor: cute.Tensor,
        c2_ptr: cute.Pointer,
        ids_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        rank_ptr: cute.Pointer,
        roff_ptr: cute.Pointer,
        hc_ptr: cute.Pointer,
        inj_ptr: cute.Pointer,
        sh_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        hc_out_ptr: cute.Pointer,
        rstd_ptr: cute.Pointer,
        rows: cutlass.Int32,
        offset: cutlass.Int32,
        local: cutlass.Int32,
        s_hc: cutlass.Int32,
        s_inj: cutlass.Int32,
        s_sh: cutlass.Int32,
        s_gate: cutlass.Int32,
        s_out: cutlass.Int32,
        eps: cutlass.Float32,
        grid_ctas: cutlass.Int32,
        stream,
    ):
        self.kernel(
            c2_ptr.toint(),
            ids_ptr.toint(),
            w_ptr.toint(),
            rank_ptr.toint(),
            roff_ptr.toint(),
            hc_ptr.toint(),
            inj_ptr.toint(),
            sh_ptr.toint(),
            gate_ptr.toint(),
            hc_out_ptr.toint(),
            rstd_ptr.toint(),
            rows,
            offset,
            local,
            s_hc,
            s_inj,
            s_sh,
            s_gate,
            s_out,
            eps,
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[128, 1, 1],
            smem=self.smem_bytes,
            min_blocks_per_mp=self.ctas_per_sm,
            stream=stream,
        )

    def _load_row_meta(
        self, t64, half, ids_base, roff_base, rank_base, w_base, offset, local, zero2
    ):
        r_bytes, inw_flags, w2_list = [], [], []
        for j in range(self.KH):
            k_idx = 2 * j + half
            elem_off = t64 * self.K + cutlass.Int64(k_idx)
            e = _ldg_i32(ids_base + elem_off * 4) - offset
            inw = cutlass.select_((e >= 0) & (e < local), cutlass.Int32(1), cutlass.Int32(0))
            ec = cutlass.select_(inw != 0, e, cutlass.Int32(0))
            roff_val = cutlass.select_(
                inw != 0, _ldg_i32(roff_base + cutlass.Int64(ec) * 4), cutlass.Int32(0)
            )
            rank_val = cutlass.select_(
                inw != 0, _ldg_i32(rank_base + elem_off * 4), cutlass.Int32(0)
            )
            w_u16 = cutlass.select_(inw != 0, _ldg_u16(w_base + elem_off * 2), cutlass.Int32(0))
            r_bytes.append(cutlass.Int64(roff_val + rank_val) * (self.H * 2))
            inw_flags.append(inw)
            w2_list.append(_splat2(_bf16_to_f32(w_u16)))
        for _ in range(8 - self.KH):
            w2_list.append(zero2)
        return r_bytes, inw_flags, w2_list

    def _issue_chunk(
        self, stg, ch_col_bytes, c2_base, r_bytes, inw_flags, hc_row, sh_row, half, vec_bytes
    ):
        for j in range(self.KH):
            dst = stg + self.off_v + (2 * j + half) * 1024 + vec_bytes
            src = c2_base + r_bytes[j] + ch_col_bytes + cutlass.Int64(vec_bytes)
            _cp16_pred(dst, src, inw_flags[j])
        h_bytes = self.H * 2
        _cp16(
            stg + self.off_hc + half * 1024 + vec_bytes,
            hc_row + cutlass.Int64(half * h_bytes) + ch_col_bytes + cutlass.Int64(vec_bytes),
        )
        _cp16(
            stg + self.off_hc + (2 + half) * 1024 + vec_bytes,
            hc_row + cutlass.Int64((2 + half) * h_bytes) + ch_col_bytes + cutlass.Int64(vec_bytes),
        )
        _cp16_if(
            stg + self.off_sh + vec_bytes,
            sh_row + ch_col_bytes + cutlass.Int64(vec_bytes),
            cutlass.select_(half == 0, cutlass.Int32(1), cutlass.Int32(0)),
        )
        _cp_commit()

    def _process_chunk(
        self,
        ch,
        cur_stg,
        scratch,
        tid,
        half,
        vec_bytes,
        w2_list,
        sg2,
        s_a,
        s_b,
        ga2,
        gb2,
        out_row,
        zero2,
    ):
        vw = [
            _lds_v4(cur_stg + self.off_v + (2 * j + half) * 1024 + vec_bytes)
            for j in range(self.KH)
        ]
        for p in range(4):
            vp = [_unpack2(vw[j][p]) if j < self.KH else zero2 for j in range(8)]
            u01 = _add2(_mul2(vp[0], w2_list[0]), _mul2(vp[1], w2_list[1]))
            u23 = _add2(_mul2(vp[2], w2_list[2]), _mul2(vp[3], w2_list[3]))
            u45 = _fma2(vp[5], w2_list[5], _mul2(vp[4], w2_list[4]))
            u67 = _fma2(vp[6], w2_list[6], _mul2(vp[7], w2_list[7]))
            s_half = _add2(_add2(u01, u23), _add2(u45, u67))
            _sts_b64(scratch + (tid * 4 + p) * 8, s_half)

        sh_v4 = _lds_v4(cur_stg + self.off_sh + vec_bytes)
        _bar_sync()

        partner = tid ^ 64
        b_pairs = []
        for p in range(4):
            mine_w = _lds_b64(scratch + (tid * 4 + p) * 8)
            other_w = _lds_b64(scratch + (partner * 4 + p) * 8)
            e_sum = _sel_b64(half, mine_w, other_w)
            o_sum = _sel_b64(half, other_w, mine_w)
            routed_p = _unpack2(_bf16x2_of(_add2(e_sum, o_sum)))
            sh_p = _unpack2(sh_v4[p])
            b_pairs.append(_unpack2(_bf16x2_of(_fma2(sg2, sh_p, routed_p))))

        h_bytes = self.H * 2
        ch_off = cutlass.Int64(ch * 1024 + vec_bytes)

        xa_v4 = _lds_v4(cur_stg + self.off_hc + s_a * 1024 + vec_bytes)
        xra_w = [_bf16x2_of(_fma2(b_pairs[p], ga2, _unpack2(xa_v4[p]))) for p in range(4)]
        xra_f = [_unpack2(xra_w[p]) for p in range(4)]
        _stg_v4(
            out_row + cutlass.Int64(s_a * h_bytes) + ch_off,
            xra_w[0],
            xra_w[1],
            xra_w[2],
            xra_w[3],
        )
        qa = _add2(
            _fma2(xra_f[0], xra_f[0], _mul2(xra_f[1], xra_f[1])),
            _fma2(xra_f[2], xra_f[2], _mul2(xra_f[3], xra_f[3])),
        )

        xb_v4 = _lds_v4(cur_stg + self.off_hc + s_b * 1024 + vec_bytes)
        xrb_w = [_bf16x2_of(_fma2(b_pairs[p], gb2, _unpack2(xb_v4[p]))) for p in range(4)]
        xrb_f = [_unpack2(xrb_w[p]) for p in range(4)]
        _stg_v4(
            out_row + cutlass.Int64(s_b * h_bytes) + ch_off,
            xrb_w[0],
            xrb_w[1],
            xrb_w[2],
            xrb_w[3],
        )
        qb = _add2(
            _fma2(xrb_f[0], xrb_f[0], _mul2(xrb_f[1], xrb_f[1])),
            _fma2(xrb_f[2], xrb_f[2], _mul2(xrb_f[3], xrb_f[3])),
        )
        return qa, qb

    def _run_all_chunks(
        self,
        sbase,
        scratch,
        tid,
        half,
        vec_bytes,
        c2_base,
        r_bytes,
        inw_flags,
        hc_row,
        sh_row,
        out_row,
        w2_list,
        sg2,
        s_a,
        s_b,
        ga2,
        gb2,
        zero2,
    ):
        self._issue_chunk(
            sbase, cutlass.Int64(0), c2_base, r_bytes, inw_flags, hc_row, sh_row, half, vec_bytes
        )
        qas, qbs = [], []
        for ch in range(self.NCH):
            cur_stg = sbase + (ch % 2) * self.stage_bytes
            if ch + 1 < self.NCH:
                nxt_stg = sbase + ((ch + 1) % 2) * self.stage_bytes
                self._issue_chunk(
                    nxt_stg,
                    cutlass.Int64((ch + 1) * 1024),
                    c2_base,
                    r_bytes,
                    inw_flags,
                    hc_row,
                    sh_row,
                    half,
                    vec_bytes,
                )
                _cp_wait(1)
            else:
                _cp_wait(0)
            _bar_sync()
            qa, qb = self._process_chunk(
                ch,
                cur_stg,
                scratch,
                tid,
                half,
                vec_bytes,
                w2_list,
                sg2,
                s_a,
                s_b,
                ga2,
                gb2,
                out_row,
                zero2,
            )
            qas.append(qa)
            qbs.append(qb)
            if ch + 1 < self.NCH:
                _bar_sync()
        if self.NCH == 4:
            ta = _hsum2(_add2(_add2(qas[0], qas[1]), _add2(qas[2], qas[3])))
            tb = _hsum2(_add2(_add2(qbs[0], qbs[1]), _add2(qbs[2], qbs[3])))
        else:
            ta = _hsum2(_add2(_add2(_add2(qas[0], qas[1]), _add2(qas[2], qas[3])), qas[4]))
            tb = _hsum2(_add2(_add2(_add2(qbs[0], qbs[1]), _add2(qbs[2], qbs[3])), qbs[4]))
        for off in (16, 8, 4, 2, 1):
            ta = _add_f32(ta, cute.arch.shuffle_sync_bfly(ta, offset=off))
            tb = _add_f32(tb, cute.arch.shuffle_sync_bfly(tb, offset=off))
        return ta, tb

    def _row_ptrs(
        self,
        t64,
        half,
        hc_base,
        inj_base,
        sh_base,
        gate_base,
        out_base,
        s_hc,
        s_inj,
        s_sh,
        s_gate,
        s_out,
    ):
        sg = _sigmoid_f32(_bf16_to_f32(_ldg_u16(gate_base + t64 * cutlass.Int64(s_gate) * 2)))
        s_a = 2 * half
        s_b = 2 * half + 1
        ga2 = _splat2(
            _bf16_to_f32(_ldg_u16(inj_base + (t64 * cutlass.Int64(s_inj) + cutlass.Int64(s_a)) * 2))
        )
        gb2 = _splat2(
            _bf16_to_f32(_ldg_u16(inj_base + (t64 * cutlass.Int64(s_inj) + cutlass.Int64(s_b)) * 2))
        )
        return (
            _splat2(sg),
            s_a,
            s_b,
            ga2,
            gb2,
            hc_base + t64 * cutlass.Int64(s_hc) * 2,
            sh_base + t64 * cutlass.Int64(s_sh) * 2,
            out_base + t64 * cutlass.Int64(s_out) * 2,
        )

    @cute.kernel
    def kernel(
        self,
        c2_base: cutlass.Int64,
        ids_base: cutlass.Int64,
        w_base: cutlass.Int64,
        rank_base: cutlass.Int64,
        roff_base: cutlass.Int64,
        hc_base: cutlass.Int64,
        inj_base: cutlass.Int64,
        sh_base: cutlass.Int64,
        gate_base: cutlass.Int64,
        out_base: cutlass.Int64,
        rstd_base: cutlass.Int64,
        rows: cutlass.Int32,
        offset: cutlass.Int32,
        local: cutlass.Int32,
        s_hc: cutlass.Int32,
        s_inj: cutlass.Int32,
        s_sh: cutlass.Int32,
        s_gate: cutlass.Int32,
        s_out: cutlass.Int32,
        eps: cutlass.Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = tid % 32
        half = tid // 64
        col_warp = (tid // 32) % 2
        vec_bytes = (tid % 64) * 16
        buf = _SmemAllocator().allocate_tensor(
            cutlass.Float32,
            cute.make_layout((self.smem_bytes // 4,), stride=(1,)),
            byte_alignment=16,
        )
        sbase = cutlass.Int32(buf.iterator.toint())
        scratch = sbase + self.off_scratch
        zero2 = _splat2(cutlass.Float32(0.0))

        t = bid
        while t < rows:
            t64 = cutlass.Int64(t)
            r_bytes, inw_flags, w2_list = self._load_row_meta(
                t64, half, ids_base, roff_base, rank_base, w_base, offset, local, zero2
            )
            sg2, s_a, s_b, ga2, gb2, hc_row, sh_row, out_row = self._row_ptrs(
                t64,
                half,
                hc_base,
                inj_base,
                sh_base,
                gate_base,
                out_base,
                s_hc,
                s_inj,
                s_sh,
                s_gate,
                s_out,
            )
            ta, tb = self._run_all_chunks(
                sbase,
                scratch,
                tid,
                half,
                vec_bytes,
                c2_base,
                r_bytes,
                inw_flags,
                hc_row,
                sh_row,
                out_row,
                w2_list,
                sg2,
                s_a,
                s_b,
                ga2,
                gb2,
                zero2,
            )
            rbase = scratch + 4096
            if lane == 0:
                _sts_f32(rbase + (s_a * 2 + col_warp) * 4, ta)
                _sts_f32(rbase + (s_b * 2 + col_warp) * 4, tb)
            _bar_sync()
            if col_warp == 0 and lane == 0:
                sa = _add_f32(_lds_f32(rbase + s_a * 8), _lds_f32(rbase + s_a * 8 + 4))
                sb = _add_f32(_lds_f32(rbase + s_b * 8), _lds_f32(rbase + s_b * 8 + 4))
                _stg_f32(
                    rstd_base + (t64 * _FIN_HC_STREAMS + cutlass.Int64(s_a)) * 4,
                    _rstd_op(sa, eps, self.width_hex),
                )
                _stg_f32(
                    rstd_base + (t64 * _FIN_HC_STREAMS + cutlass.Int64(s_b)) * 4,
                    _rstd_op(sb, eps, self.width_hex),
                )
            _bar_sync()
            t = t + gdim


def _ctas_per_sm_for(device: torch.device, hidden: int, topk: int) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _FIN_HC_SMEM_MP:
        _FIN_HC_SMEM_MP[idx] = torch.cuda.get_device_properties(
            idx
        ).shared_memory_per_multiprocessor
    smem_bytes = 2 * (topk * 1024 + 5120) + 4352
    return max(1, min(7, (_FIN_HC_SMEM_MP[idx] - 8192) // smem_bytes))


def _compile_fin_hc_rstd(
    geometry: tuple[int, int, int],
    hc: torch.Tensor,
    c2: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    rank: torch.Tensor,
    roff: torch.Tensor,
    inj: torch.Tensor,
    sh: torch.Tensor,
    gate: torch.Tensor,
    hc_out: torch.Tensor,
    rstd_out: torch.Tensor,
):
    hidden, _, topk = geometry
    ctas_sm = _ctas_per_sm_for(hc.device, hidden, topk)
    key = (hc.device.index, tuple(geometry), ctas_sm)
    fn = _FIN_HC_KERNELS.get(key)
    if fn is not None:
        return fn
    ring = _MoeFinHcRstdCute(hidden, topk, ctas_sm)
    gm = cute.AddressSpace.gmem
    bf = cutlass.BFloat16
    fn = cute.compile(
        ring,
        from_dlpack(hc, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=1),
        make_ptr(bf, c2.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, ids.data_ptr(), gm, assumed_align=4),
        make_ptr(bf, wts.data_ptr(), gm, assumed_align=2),
        make_ptr(cutlass.Int32, rank.data_ptr(), gm, assumed_align=4),
        make_ptr(cutlass.Int32, roff.data_ptr(), gm, assumed_align=4),
        make_ptr(bf, hc.data_ptr(), gm, assumed_align=16),
        make_ptr(bf, inj.data_ptr(), gm, assumed_align=2),
        make_ptr(bf, sh.data_ptr(), gm, assumed_align=16),
        make_ptr(bf, gate.data_ptr(), gm, assumed_align=2),
        make_ptr(bf, hc_out.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Float32, rstd_out.data_ptr(), gm, assumed_align=16),
        *(cutlass.Int32(1),) * 8,
        cutlass.Float32(1e-6),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _FIN_HC_KERNELS[key] = fn
    return fn


def moe_fin_hc_rstd_covers(
    geometry: tuple[int, int, int], hc: torch.Tensor, inject: torch.Tensor, hc_count: int
) -> bool:
    """Whether `_MoeFinHcRstdCute` serves `geometry` and `(hc, inject)` bitwise."""
    hidden = geometry[0]
    rows = hc.shape[0]
    return (
        tuple(geometry) in GEOMETRIES
        and hc_count == _FIN_HC_STREAMS
        and rows >= _FIN_HC_FEW_WARPS_MIN_ROWS
        and hc.dim() == 2
        and inject.dim() == 2
        and hc.shape == (rows, hc_count * hidden)
        and inject.shape == (rows, hc_count)
        and hc.dtype == inject.dtype == torch.bfloat16
        and hc.stride(1) == inject.stride(1) == 1
        and hc.data_ptr() % 16 == 0
        and hc.stride(0) % 8 == 0
    )


def moe_fin_hc_rstd_ready(device, geometry=QWEN38_GEOMETRY) -> bool:
    """Whether `warm_moe_fin_hc_rstd` compiled `_MoeFinHcRstdCute` on `device`."""
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ctas_sm = _ctas_per_sm_for(dev, geometry[0], geometry[2])
    return (idx, tuple(geometry), ctas_sm) in _FIN_HC_KERNELS


def warm_moe_fin_hc_rstd(device, geometry=QWEN38_GEOMETRY) -> None:
    """Precompile `_MoeFinHcRstdCute` for `geometry` on `device`. Idempotent."""
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if moe_fin_hc_rstd_ready(dev, geometry):
        return
    hidden, _, topk = geometry
    rows = _FIN_HC_FEW_WARPS_MIN_ROWS
    bf = torch.bfloat16
    c2 = torch.zeros(M_TILE, hidden, dtype=bf, device=dev)
    ids = torch.full((rows, topk), -1, dtype=torch.int32, device=dev)
    wts = torch.zeros(rows, topk, dtype=bf, device=dev)
    rank = torch.zeros(rows, topk, dtype=torch.int32, device=dev)
    roff = torch.zeros(1, dtype=torch.int32, device=dev)
    hc = torch.zeros(rows, _FIN_HC_STREAMS * hidden, dtype=bf, device=dev)
    inj = torch.zeros(rows, _FIN_HC_STREAMS, dtype=bf, device=dev)
    sh = torch.zeros(rows, hidden, dtype=bf, device=dev)
    gate = torch.zeros(rows, 1, dtype=bf, device=dev)
    rstd = torch.empty(rows, _FIN_HC_STREAMS, dtype=torch.float32, device=dev)
    fn = _compile_fin_hc_rstd(geometry, hc, c2, ids, wts, rank, roff, inj, sh, gate, hc, rstd)
    fn(
        hc,
        c2.data_ptr(),
        ids.data_ptr(),
        wts.data_ptr(),
        rank.data_ptr(),
        roff.data_ptr(),
        hc.data_ptr(),
        inj.data_ptr(),
        sh.data_ptr(),
        gate.data_ptr(),
        hc.data_ptr(),
        rstd.data_ptr(),
        rows,
        0,
        1,
        hc.stride(0),
        inj.stride(0),
        sh.stride(0),
        gate.stride(0),
        hc.stride(0),
        1e-6,
        rows,
    )
    torch.cuda.synchronize(dev)


def moe_prefill_grouped_hc_inject_rstd(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    fc1: torch.Tensor,
    fc1_scale: torch.Tensor,
    fc2: torch.Tensor,
    fc2_scale: torch.Tensor,
    offset: int,
    hc: torch.Tensor,
    inject: torch.Tensor,
    eps: float,
    hc_count: int,
    shared: torch.Tensor | None = None,
    gate_logits: torch.Tensor | None = None,
    *,
    before_finalize=None,
    inplace: bool = False,
    tactics=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `moe_prefill_grouped` with its finalize fused into `qwen4_exp_hc_inject_rstd`.

    Returns `(hc_out, rstd)` bitwise equal to `qwen4_exp_hc_inject_rstd(hc, routed, inject, eps,
    hc_count, shared, gate_logits)` where `routed = moe_prefill_grouped(...)`. When
    `before_finalize` is supplied, it runs once `fc2` is queued and returns `(shared, gate_logits)`
    so a side-stream shared expert overlaps all six routed-expert stages.
    """
    rows, hidden = xq.shape
    local = fc1.shape[0]
    inter = fc2.shape[2]
    topk = ids.shape[1]
    geom = (hidden, inter, topk)
    c2, ids_c, wts_c, rank, roff, stages = _plan_prefix(
        xq, xsf, ids, wts, fc1, fc1_scale, fc2, fc2_scale, offset, tactics
    )
    for _, launch in stages:
        launch()
    if before_finalize is not None:
        shared, gate_logits = before_finalize()
    assert shared is not None and gate_logits is not None, "shared and gate_logits required"
    hc_out = hc if inplace else torch.empty_like(hc)
    rstd = torch.empty((rows, hc_count), dtype=torch.float32, device=hc.device)
    if rows == 0:
        return hc_out, rstd
    assert moe_fin_hc_rstd_covers(geom, hc, inject, hc_count), (geom, tuple(hc.shape), hc_count)
    assert shared.shape == (rows, hidden) and shared.stride(1) == 1 and shared.dtype == hc.dtype
    assert shared.data_ptr() % 16 == 0 and shared.stride(0) % 8 == 0
    assert hc_out.data_ptr() % 16 == 0 and hc_out.stride(0) % 8 == 0 and hc_out.stride(1) == 1
    gate = gate_logits.reshape(rows, -1) if gate_logits.dim() == 1 else gate_logits
    assert gate.shape == (rows, 1) and gate.dtype == hc.dtype
    fn = _compile_fin_hc_rstd(
        geom, hc, c2, ids_c, wts_c, rank, roff, inject, shared, gate, hc_out, rstd
    )
    fn(
        hc,
        c2.data_ptr(),
        ids_c.data_ptr(),
        wts_c.data_ptr(),
        rank.data_ptr(),
        roff.data_ptr(),
        hc.data_ptr(),
        inject.data_ptr(),
        shared.data_ptr(),
        gate.data_ptr(),
        hc_out.data_ptr(),
        rstd.data_ptr(),
        rows,
        offset,
        local,
        hc.stride(0),
        inject.stride(0),
        shared.stride(0),
        gate.stride(0),
        hc_out.stride(0),
        float(eps),
        min(rows, 65536),
    )
    return hc_out, rstd
