# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`SpeculativeRollback`'s staging and commit of a verify step in one launch each.

Tier 5 (Triton, called by the qwen4_exp target, `qwen3_8_flash_next_nvfp4__sm_10x__default`,
at every layout). Each `__call__` is one launch of a Triton kernel of this file,
JIT-compiled on first use for the device it runs on. A verify step runs `p` rows per generation
request through the trunk; the PLE pools and the QSA planes are written for every row. The staging
launch copies what the commit rewrites from: each request's pre-step n-gram id history
followed by its rows' ids (the `stream` whose length-`context` windows are the histories
after each row), and its pre-step PLE conv state. After the draft loop the commit launch
rewrites, for each generation request that accepted `a` rows:

* its n-gram pool row to window `a` of its stream (the history after row `a - 1`);
* its PLE conv pool row to columns `[a, a + state_len)` of `[pre-step state | the conv input
  of its p rows]`;
* the QSA position plane and every attention layer's index-K plane at each of its rows of
  ordinal `>= a` to the values gathered before the trunk wrote them.

The commit runs one program per (request, block): block `b` writes the request's conv
channels `[b * 256, (b + 1) * 256)` and restores its rejected rows in index-K plane `b`; block 0
also writes its n-gram row and position-plane slots.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_rollback_planes import ROW
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

_PDL = bool(get_env_enable_pdl())

#: Conv channels a program covers.
_BLOCK_C = 256

#: A tep4 rank (the MTP member) as the stock `Qwen4ExpHybridCacheManager` lays its pools out at
#: core's runtime: the PLE conv state `[slots, hc_count * hidden, (ple_kernel - 1) * ngram_size]`
#: = `[1874, 10240, 9]` bf16 and the n-gram history `[1874, 2]` int64 (replicated, 1874 the final
#: engine's state slots), and every attention layer's index-K plane a `[pages, 32, 1, 128]` bf16
#: view of one coalesced pool at page stride 49152 elements, 257109 attention pages, beside the
#: `[pages, 32, 3]` int32 position plane.
_TEP4_PLE = dict(state_slots=1874, context=2, channels=10240, state_len=9)
_TEP4 = dict(planes=12, layout="coalesced", pool_pages=257109, **_TEP4_PLE)


@triton.jit
def _stage_kernel(
    ngram_pool,
    ngram_stride,
    conv_pool,
    conv_s0,
    conv_s1,
    conv_s2,
    slots,
    ids,
    stream,
    conv_prev,
    channels,
    P: tl.constexpr,
    CTX: tl.constexpr,
    W_BLOCK: tl.constexpr,
    STATE: tl.constexpr,
    STATE_BLOCK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STAGE_CONV: tl.constexpr = True,
    USE_PDL: tl.constexpr = False,
):
    i = tl.program_id(0)
    cb = tl.program_id(1)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(slots + i).to(tl.int64)
    if STAGE_CONV:
        c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        s = tl.arange(0, STATE_BLOCK)
        m = (c < channels)[:, None] & (s < STATE)[None, :]
        vals = tl.load(
            conv_pool + slot * conv_s0 + c[:, None] * conv_s1 + s[None, :] * conv_s2, mask=m
        )
        tl.store(
            conv_prev + (i.to(tl.int64) * channels + c[:, None]) * STATE + s[None, :], vals, mask=m
        )
    if cb == 0:
        w = tl.arange(0, W_BLOCK)
        hist = tl.load(ngram_pool + slot * ngram_stride + w, mask=w < CTX)
        row = tl.load(ids + i * P + (w - CTX), mask=(w >= CTX) & (w < CTX + P)).to(tl.int64)
        tl.store(stream + i * (CTX + P) + w, tl.where(w < CTX, hist, row), mask=w < CTX + P)


@triton.jit
def _commit_kernel(
    accepted,
    slots,
    ngram_pool,
    ngram_stride,
    stream,
    conv_pool,
    conv_s0,
    conv_s1,
    conv_s2,
    conv_prev,
    conv_x,
    x_s0,
    x_s1,
    x_s2,
    position,
    pos_s0,
    pos_s1,
    pos_s2,
    position_old,
    pages,
    within,
    plane_ptrs,
    plane_strides,
    index_old,
    num_planes,
    rows,
    channels,
    tail_k,
    tk_s0,
    tk_s1,
    tk_s2,
    tk_s3,
    tail_pos,
    tp_s0,
    tp_s1,
    tp_s2,
    verify_raw_k,
    vk_s0,
    vk_s1,
    verify_coords,
    vc_s0,
    vc_s1,
    logical_positions,
    n_tail_layers,
    P: tl.constexpr,
    P_BLOCK: tl.constexpr,
    CTX: tl.constexpr,
    CTX_BLOCK: tl.constexpr,
    STATE: tl.constexpr,
    STATE_BLOCK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROW: tl.constexpr,
    PREV_IN_POOL: tl.constexpr = False,
    COMPACT: tl.constexpr = False,
    CR: tl.constexpr = 4,
    USE_PDL: tl.constexpr = False,
):
    i = tl.program_id(0)
    cb = tl.program_id(1)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    a = tl.load(accepted + i).to(tl.int32)
    slot = tl.load(slots + i).to(tl.int64)
    i64 = i.to(tl.int64)

    # PLE conv row: column `a + s` of [pre-step state | conv input of rows 0..P-1].
    c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    s = tl.arange(0, STATE_BLOCK)
    j = a + s
    m = (c < channels)[:, None] & (s < STATE)[None, :]
    from_prev = (j < STATE)[None, :]
    if PREV_IN_POOL:
        # The pool row still holds the pre-step state: every read lands before any store.
        prev = tl.load(
            conv_pool + slot * conv_s0 + c[:, None] * conv_s1 + j[None, :] * conv_s2,
            mask=m & from_prev,
        )
    else:
        prev = tl.load(
            conv_prev + (i64 * channels + c[:, None]) * STATE + j[None, :], mask=m & from_prev
        )
    xin = tl.load(
        conv_x + i64 * x_s0 + (j - STATE).to(tl.int64)[None, :] * x_s1 + c[:, None] * x_s2,
        mask=m & ~from_prev,
    )
    if PREV_IN_POOL:
        tl.debug_barrier()
    tl.store(
        conv_pool + slot * conv_s0 + c[:, None] * conv_s1 + s[None, :] * conv_s2,
        tl.where(from_prev, prev, xin),
        mask=m,
    )

    # The rows of ordinal >= a get back the plane values gathered before the trunk wrote
    # them: index-K plane `cb` here, the position plane in block 0 (legacy only).
    o = tl.arange(0, P_BLOCK)
    r = i64 * P + o
    rejected = (o < P) & (o >= a)
    if cb < num_planes:
        page = tl.load(pages + r, mask=rejected, other=-1)
        tok = tl.load(within + r, mask=rejected, other=0)
        e = tl.arange(0, ROW)
        stride = tl.load(plane_strides + cb)
        if COMPACT:
            rmask = rejected & (page >= 0) & ((tok % CR) == (CR - 1))
            base = tl.load(plane_ptrs + cb).to(tl.pointer_type(tl.float8e4nv))
            vals = tl.load(
                index_old + (cb.to(tl.int64) * rows + r[:, None]) * ROW + e[None, :],
                mask=rmask[:, None],
                other=0.0,
            )
            tl.store(
                base + page[:, None] * stride + (tok // CR)[:, None] * ROW + e[None, :],
                vals,
                mask=rmask[:, None],
            )
        else:
            base = tl.load(plane_ptrs + cb).to(tl.pointer_type(tl.bfloat16))
            vals = tl.load(
                index_old + (cb.to(tl.int64) * rows + r[:, None]) * ROW + e[None, :],
                mask=rejected[:, None],
            )
            tl.store(
                base + page[:, None] * stride + tok[:, None] * ROW + e[None, :],
                vals,
                mask=rejected[:, None],
            )

    # C1 compact mode: commit PG1 QSA_INDEX_TAIL_K and per-layer QSA_INDEX_TAIL_POS
    # for layer `cb` to `l_new = pos0 + a` (general across any 1 <= a <= P).
    if COMPACT:
        if cb < n_tail_layers and slot >= 0:
            pos0 = tl.load(logical_positions + i64 * P).to(tl.int64)
            a64 = a.to(tl.int64)
            cb64 = cb.to(tl.int64)
            pw = tail_pos + slot * tp_s0 + cb64 * tp_s1
            if pos0 < 0:
                tl.store(pw + 3 * tp_s2, 0)
            elif a64 > 0:
                p64 = tl.full([], P, dtype=tl.int64)
                a64 = tl.minimum(a64, p64)
                l_new = pos0 + a64
                rem_new = l_new % CR
                group_start = l_new - rem_new
                if rem_new == 0:
                    tl.store(pw + 3 * tp_s2, 0)
                else:
                    e = tl.arange(0, ROW)
                    for tm in tl.static_range(0, CR - 1):
                        if tm < rem_new:
                            tok_pos = group_start + tm
                            if tok_pos >= pos0 and (tok_pos - pos0) < P:
                                src_r = i64 * P + (tok_pos - pos0)
                                kv = tl.load(verify_raw_k + cb64 * vk_s0 + src_r * vk_s1 + e)
                                tl.store(
                                    tail_k + slot * tk_s0 + cb64 * tk_s1 + tm * tk_s2 + e * tk_s3,
                                    kv.to(tail_k.dtype.element_ty),
                                )
                    if group_start >= pos0 and (group_start - pos0) < P:
                        gs_r = i64 * P + (group_start - pos0)
                        tl.store(pw + 0 * tp_s2, tl.load(verify_coords + gs_r * vc_s0 + 0 * vc_s1))
                        tl.store(pw + 1 * tp_s2, tl.load(verify_coords + gs_r * vc_s0 + 1 * vc_s1))
                        tl.store(pw + 2 * tp_s2, tl.load(verify_coords + gs_r * vc_s0 + 2 * vc_s1))
                    tl.store(pw + 3 * tp_s2, rem_new.to(tl.int32))

    if cb == 0:
        # n-gram row: the id window after row `a - 1` (a negative row wraps, as torch
        # indexing does).
        t = a - 1
        t = tl.where(t < 0, t + P, t)
        k = tl.arange(0, CTX_BLOCK)
        hist = tl.load(stream + i64 * (CTX + P) + t + 1 + k, mask=k < CTX)
        tl.store(ngram_pool + slot * ngram_stride + k, hist, mask=k < CTX)

        if not COMPACT:
            page = tl.load(pages + r, mask=rejected, other=0)
            tok = tl.load(within + r, mask=rejected, other=0)
            ax = tl.arange(0, 4)
            pm = rejected[:, None] & (ax < 3)[None, :]
            old_pos = tl.load(position_old + r[:, None] * 3 + ax[None, :], mask=pm)
            tl.store(
                position + page[:, None] * pos_s0 + tok[:, None] * pos_s1 + ax[None, :] * pos_s2,
                old_pos,
                mask=pm,
            )


def _pow2(n: int) -> int:
    return triton.next_power_of_2(max(int(n), 1))


class SpecRollbackStage(OpWrapper):
    """`(torch.cat([ngram_pool[slots], ids.reshape(n, p).to(int64)], 1),
    conv_pool[slots].contiguous())`: per generation request, its n-gram id history followed
    by its `p` rows' ids, and its PLE conv state, read before the trunk writes either pool.

    Fusion boundary: the two reads of the staging; the slots and ids are the caller's.
    """

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = (
        Cell(why="MTP3, one request", spec=dict(n=1, p=4)),
        Cell(why="MTP3, 128 requests", spec=dict(n=128, p=4)),
        Cell(
            why="tep4 MTP1 verify: 128 requests x 2 rows, the 10240 x 9 PLE conv over 1874 slots",
            spec=dict(n=128, p=2, **_TEP4_PLE),
        ),
        Cell(
            why="tep4 MTP7 verify: 128 requests x 8 rows, the 10240 x 9 PLE conv over 1874 slots",
            spec=dict(n=128, p=8, **_TEP4_PLE),
        ),
    )
    note = """
    Metadata consumed: none. Call site: `SpeculativeRollback.stage_ple_verify`, before
    `ple_ngram_embed` publishes the id history. Grid (requests, conv channel blocks).

    The tp1 cells run a 640-channel, 3-column conv state; the default target's (`_TEP4_PLE`) the
    checkpoint's 10240 x 9 state at a tep4 rank's measured slot count, `ids` int32 and `slots`
    int32 as the call site hands them, slots 0 and 1873 among those read.

    The qwen4_35b_a3b_bf16 target (sm_103, tp1; its cells are the test's `STAGE_TARGET_CELLS`):
    its 8192 x 9 conv state (4 hyper-connection streams of 2048; PLE kernel 4 over n-gram 3) and
    n-gram context 2 over the 1577 state slots its manager allocates under MTP, 32 conv blocks a
    request. `slots` are int64, as both stage sites (`SpeculativeRollback.begin`, `begin_staged`)
    hand them, and `ids` int32. Certified: 1 and 64 requests at 2 rows (MTP1) and 4 rows (MTP3),
    and the n-gram-only stage (`conv=False`) at 64 requests of 2 and 4 rows. Slots 0 and 1576 are
    among those read, and neither pool is written.
    """

    def __call__(self, ngram_pool, conv_pool, slots, ids, p: int, conv: bool = True):
        """`conv=False` stages the n-gram stream only and returns `(stream, None)`, for a caller
        whose PLE launch left the conv pool rows unpublished (the commit then reads them in
        place)."""
        n = slots.shape[0]
        ctx = ngram_pool.shape[1]
        channels, state = conv_pool.shape[1], conv_pool.shape[2]
        stream = torch.empty([n, ctx + p], dtype=ngram_pool.dtype, device=ngram_pool.device)
        conv_prev = (
            torch.empty([n, channels, state], dtype=conv_pool.dtype, device=conv_pool.device)
            if conv
            else None
        )
        if n:
            pdl = _PDL
            _stage_kernel[(n, triton.cdiv(channels, _BLOCK_C) if conv else 1)](
                ngram_pool,
                ngram_pool.stride(0),
                conv_pool,
                conv_pool.stride(0),
                conv_pool.stride(1),
                conv_pool.stride(2),
                slots,
                ids,
                stream,
                conv_prev if conv else stream,
                channels,
                P=p,
                CTX=ctx,
                W_BLOCK=_pow2(ctx + p),
                STATE=state,
                STATE_BLOCK=_pow2(state),
                BLOCK_C=_BLOCK_C,
                STAGE_CONV=bool(conv),
                USE_PDL=pdl,
                num_warps=4,
                launch_pdl=pdl,
            )
        return stream, conv_prev

    def reference(self, ngram_pool, conv_pool, slots, ids, p: int, conv: bool = True):
        n = slots.shape[0]
        slots = slots.to(torch.long)
        rows = torch.reshape(ids[: n * p], [n, p]).to(ngram_pool.dtype)
        return torch.cat([ngram_pool[slots], rows], 1), (conv_pool[slots] if conv else None)

    def is_valid(self, ngram_pool, conv_pool, slots, ids, p: int, conv: bool = True) -> None:
        assert ngram_pool.dim() == 2 and ngram_pool.stride(1) == 1
        assert ngram_pool.dtype == torch.int64
        assert conv_pool.dim() == 3
        assert slots.dim() == 1 and ids.dim() == 1 and ids.is_contiguous()
        assert ids.shape[0] >= slots.shape[0] * p


class SpecRollbackCommit(OpWrapper):
    """For each generation request `i` with `a = accepted[i]` accepted rows (golden token
    included, `1 <= a <= p`) and slot `slots[i]`:

    * `ngram_pool[slot] = stream[i, a : a + context]`;
    * `conv_pool[slot] = cat([conv_prev[i], conv_x[i].T], 1)[:, a : a + state_len]`;
    * for each row `r = i * p + t` with `t >= a`: `position[pages[r], within[r]] =
      position_old[r]` and `plane_l[pages[r], within[r]] = index_old[l, r]` for every
      index-K plane `l` of `plane_table`.

    Fusion boundary: the whole commit of `SpeculativeRollback`; the staged tensors are what
    `SpecRollbackStage`, `qsa_rollback_gather` and the position gather produced.
    """

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = (
        Cell(why="MTP3, one request, 12 planes", spec=dict(n=1, p=4, planes=12)),
        Cell(why="MTP3, 128 requests, 12 planes", spec=dict(n=128, p=4, planes=12)),
        Cell(
            why="tep4 MTP1 verify: 128 requests x 2 rows (256), 12 planes of the coalesced pool",
            spec=dict(n=128, p=2, **_TEP4),
        ),
        Cell(
            why="tep4 MTP7 verify: 128 requests x 8 rows (1024, the largest verify step), 12 planes",
            spec=dict(n=128, p=8, **_TEP4),
        ),
    )
    note = """
    Metadata consumed: none. Call site: `SpeculativeRollback.commit_speculative_states`,
    after the draft loop. Grid (requests, max(conv channel blocks, planes)). Slots or plane
    slots shared by two requests (CUDA-graph padding dummies) are written by both; which one
    lands is unordered.

    Two grid regimes. The tp1 cells' 640 conv channels are 3 blocks under 12 planes, so blocks
    3..11 restore planes only. The default target's 10240 channels (`_TEP4`) are 40 blocks over 12
    planes, so blocks 12..39 write conv channels only. The tep4 cells run that layout:
    - `accepted` and `slots` are int32, as the MTP worker hands them.
    - The planes are the 12 trunk layers' views of the coalesced pool at the measured tep4
      page count and stride, addressed through `plane_table`.
    - One request's rows straddle the pool's first and last page, and its rejected row is
      restored on the last page, 257108 x 49152 elements (1.26e10) past the plane's base.
    - Slots 0 and 1873 are among those written.

    The qwen4_35b_a3b_bf16 target (sm_103, tp1; its cells are the test's `TARGET_CELLS`) runs a
    third layout:
    - The pools: its 8192 x 9 conv state over 1577 slots, and its 10 attention layers' index-K
      planes. The planes are views of one coalesced pool at page stride 40960 elements and 123033
      pages, which is what the stock manager allocates at the gates' options and an MTP run's
      device quota (135.07 GiB).
    - `accepted` and `slots` are int32.
    - The grid: 8192 channels are 32 blocks over 10 planes, so blocks 10..31 write conv channels
      only.
    - Certified: 1 and 64 requests at 2 rows (MTP1) and 4 rows (MTP3) reading the staged
      `conv_prev`, and 64 requests at 2 and 4 rows reading the pre-step conv rows in place
      (`conv_prev` None).
    - Request 0's rejected row is restored on the last page, 123032 x 40960 elements (5.04e9) past
      a plane's base.
    - A CUDA-graph replay at 256 rows, reading the conv rows in place, re-reads its inputs.
    - Not driven: 2..63 requests, other slot or page counts (the pools are sized from free memory,
      so another quota moves them), and padding dummies sharing a slot.

    The commit is pure data movement, held bitwise to `reference`. The test also holds that
    nothing outside the named slots of any pool is written, and that a CUDA-graph replay at
    1024 rows re-reads its inputs.

    Source: both kernels are Triton kernels of this file, JIT-compiled on first use for the
    device they run on; the qwen4_35b_a3b_bf16 cells ran that JIT path on sm_103.
    """

    def __call__(
        self,
        accepted,
        slots,
        ngram_pool,
        stream,
        conv_pool,
        conv_prev,
        conv_x,
        position,
        position_old,
        pages,
        within,
        plane_ptrs,
        plane_strides,
        index_old,
        *,
        compact: bool = False,
        tail_k=None,
        tail_pos=None,
        verify_raw_k=None,
        verify_coords=None,
        logical_positions=None,
        n_tail_layers: int = 0,
    ) -> None:
        n, p, channels = conv_x.shape
        state = conv_pool.shape[2]
        ctx = ngram_pool.shape[1]
        if not n:
            return
        is_compact = bool(compact) or index_old.dtype == torch.float8_e4m3fn
        blocks = max(triton.cdiv(channels, _BLOCK_C), index_old.shape[0], int(n_tail_layers))
        # `conv_prev` None: the conv pool rows still hold the pre-step state (read in place).
        prev_in_pool = conv_prev is None
        if prev_in_pool:
            conv_prev = conv_pool
        if is_compact:
            pos_arg = accepted
            pos_old_arg = accepted
            pos_s0 = pos_s1 = pos_s2 = 0
            tk_arg = tail_k if tail_k is not None else conv_pool
            tp_arg = tail_pos if tail_pos is not None else accepted
            vk_arg = verify_raw_k if verify_raw_k is not None else conv_pool
            vc_arg = verify_coords if verify_coords is not None else accepted
            lp_arg = logical_positions if logical_positions is not None else pages
            tk_s0 = tail_k.stride(0) if tail_k is not None else 0
            tk_s1 = tail_k.stride(1) if tail_k is not None else 0
            tk_s2 = tail_k.stride(2) if tail_k is not None else 0
            tk_s3 = tail_k.stride(3) if tail_k is not None else 0
            tp_s0 = tail_pos.stride(0) if tail_pos is not None else 0
            tp_s1 = tail_pos.stride(1) if tail_pos is not None else 0
            tp_s2 = tail_pos.stride(2) if tail_pos is not None else 0
            vk_s0 = verify_raw_k.stride(0) if verify_raw_k is not None else 0
            vk_s1 = verify_raw_k.stride(1) if verify_raw_k is not None else 0
            vc_s0 = verify_coords.stride(0) if verify_coords is not None else 0
            vc_s1 = verify_coords.stride(1) if verify_coords is not None else 0
        else:
            pos_arg = position
            pos_old_arg = position_old
            pos_s0, pos_s1, pos_s2 = position.stride(0), position.stride(1), position.stride(2)
            tk_arg = tp_arg = vk_arg = vc_arg = lp_arg = accepted
            tk_s0 = tk_s1 = tk_s2 = tk_s3 = tp_s0 = tp_s1 = tp_s2 = vk_s0 = vk_s1 = vc_s0 = (
                vc_s1
            ) = 0
        pdl = _PDL
        _commit_kernel[(n, blocks)](
            accepted,
            slots,
            ngram_pool,
            ngram_pool.stride(0),
            stream,
            conv_pool,
            conv_pool.stride(0),
            conv_pool.stride(1),
            conv_pool.stride(2),
            conv_prev,
            conv_x,
            conv_x.stride(0),
            conv_x.stride(1),
            conv_x.stride(2),
            pos_arg,
            pos_s0,
            pos_s1,
            pos_s2,
            pos_old_arg,
            pages,
            within,
            plane_ptrs,
            plane_strides,
            index_old,
            index_old.shape[0],
            index_old.shape[1],
            channels,
            tk_arg,
            tk_s0,
            tk_s1,
            tk_s2,
            tk_s3,
            tp_arg,
            tp_s0,
            tp_s1,
            tp_s2,
            vk_arg,
            vk_s0,
            vk_s1,
            vc_arg,
            vc_s0,
            vc_s1,
            lp_arg,
            int(n_tail_layers),
            P=p,
            P_BLOCK=_pow2(p),
            CTX=ctx,
            CTX_BLOCK=_pow2(ctx),
            STATE=state,
            STATE_BLOCK=_pow2(state),
            BLOCK_C=_BLOCK_C,
            ROW=ROW,
            PREV_IN_POOL=prev_in_pool,
            COMPACT=is_compact,
            CR=4,
            USE_PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        )

    def reference(
        self,
        accepted,
        slots,
        ngram_pool,
        stream,
        conv_pool,
        conv_prev,
        conv_x,
        position,
        position_old,
        pages,
        within,
        planes,
        index_old,
    ):
        """What every slot the commit names holds after it.

        `(ngram [n, context], conv [n, C, state_len], position [n * p, 3], index [planes,
        n * p, ROW])`: the n-gram and conv pool rows at `slots`, and the position plane and
        each index-K plane at every row's `(pages, within)`. A row the request accepted keeps
        what the plane holds now; a rejected one gets `position_old` / `index_old`.

        Takes the planes themselves (`planes`, the views `plane_table` built `plane_ptrs` and
        `plane_strides` from) in place of their address table. `slots`, `ngram_pool` and
        `conv_pool` only say which rows those are and are not read. Data movement only: the
        values are the inputs' own, so it is the exact answer.
        """
        n, p, _ = conv_x.shape
        context, state_len = ngram_pool.shape[1], conv_pool.shape[2]
        if conv_prev is None:
            conv_prev = conv_pool[slots.to(torch.long)]
        a = accepted.to(torch.long)
        req = torch.arange(n, device=a.device)
        # Window k of the unfold is the id history after k rows.
        ngram = stream.unfold(1, context, 1)[req, a]
        # [n, C, state_len + p]; window k of the unfold is the conv state after k tokens.
        history = torch.cat([conv_prev, conv_x.transpose(1, 2)], 2)
        conv = history.unfold(2, state_len, 1)[req, :, a]
        rejected = (torch.arange(p, device=a.device)[None, :] >= a[:, None]).reshape(-1)
        pg, tok = pages.to(torch.long), within.to(torch.long)
        pos = torch.where(rejected[:, None], position_old, position[pg, tok])
        index = torch.stack(
            [
                torch.where(rejected[:, None], index_old[k], plane[pg, tok].reshape(-1, ROW))
                for k, plane in enumerate(planes)
            ]
        )
        return ngram, conv, pos, index

    def is_valid(
        self,
        accepted,
        slots,
        ngram_pool,
        stream,
        conv_pool,
        conv_prev,
        conv_x,
        position,
        position_old,
        pages,
        within,
        plane_ptrs,
        plane_strides,
        index_old,
        *,
        compact: bool = False,
        tail_k=None,
        tail_pos=None,
        verify_raw_k=None,
        verify_coords=None,
        logical_positions=None,
        n_tail_layers: int = 0,
    ) -> None:
        # The kernel reads every staged tensor by raw offset in the layout its producer writes,
        # and the pools by their strides. A wrong shape is read short or past its end, and a
        # strided staged tensor at the wrong elements, without an error.
        n, p, channels = conv_x.shape
        assert accepted.shape == (n,) and slots.shape == (n,), (
            f"accepted {tuple(accepted.shape)} and slots {tuple(slots.shape)} must hold one "
            f"entry per generation request ({n})"
        )
        assert ngram_pool.dtype == stream.dtype == torch.int64 and ngram_pool.stride(1) == 1, (
            "ngram_pool and stream must be int64, the n-gram history's last dim unit-strided"
        )
        assert stream.shape == (n, ngram_pool.shape[1] + p) and stream.is_contiguous(), (
            f"stream must be the contiguous [n, context + p] = [{n}, {ngram_pool.shape[1] + p}] "
            f"spec_rollback_stage wrote; got {tuple(stream.shape)}"
        )
        assert conv_pool.shape[1] == channels and (
            conv_prev is None or conv_prev.is_contiguous()
        ), (
            "conv_prev must be contiguous (read as packed [n, C, state_len] rows), and conv_pool "
            "as wide as conv_x"
        )
        assert conv_prev is None or conv_prev.shape == (n, channels, conv_pool.shape[2]), (
            f"conv_prev is {tuple(conv_prev.shape)}, expected {(n, channels, conv_pool.shape[2])}"
        )
        is_compact = bool(compact) or index_old.dtype == torch.float8_e4m3fn
        if not is_compact:
            assert position.dim() == 3 and position.shape[2] == 3, (
                f"position must be the [pages, tokens_per_block, 3] plane; "
                f"got {tuple(position.shape)}"
            )
            assert position_old.shape == (n * p, 3) and position_old.is_contiguous(), (
                f"position_old must be the contiguous [n * p, 3] = [{n * p}, 3] gather"
            )
        assert pages.shape == within.shape == (n * p,), (
            f"pages and within must hold one entry per verify row ({n * p})"
        )
        assert pages.dtype == within.dtype == torch.int64, "pages and within must be int64"
        assert index_old.is_contiguous() and index_old.shape[1:] == (n * p, ROW), (
            f"index_old must be the contiguous [planes, n * p, {ROW}] qsa_rollback_gather "
            f"returns; got {tuple(index_old.shape)}, contiguous {index_old.is_contiguous()}"
        )
        assert plane_ptrs.numel() == plane_strides.numel() == index_old.shape[0], (
            f"the plane table holds {plane_ptrs.numel()} planes and index_old "
            f"{index_old.shape[0]}; the kernel restores index_old's count"
        )


spec_rollback_stage = SpecRollbackStage()
spec_rollback_commit = SpecRollbackCommit()
