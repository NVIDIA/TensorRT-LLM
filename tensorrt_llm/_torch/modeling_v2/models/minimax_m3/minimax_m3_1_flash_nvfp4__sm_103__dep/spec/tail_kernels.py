# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Triton kernels of the attention-DP DSpark step tail, each an exact replacement of the lines it stands for.

* Argmax keys: a row's torch.argmax as an int64 key (the value's order image in the high word, the complement of the
  index in the low word), so the largest key is the first maximum and any NaN wins (the first one), as torch.argmax
  does on CUDA; -0.0 and +0.0 compare equal. `shard_keys_kernel` writes one key per row and column span,
  `combine_kernel` picks a row's token from its keys; `argmax_rows_bf16` is the two in a row.
* The greedy Markov chain (`chain_tokens`): per block position the next-embedding selection and gather (one launch),
  the stock bias GEMM F.linear(w1[prev], w2), and one launch that adds the bias to the base logits in fp32 (bf16 widened
  exactly) and reduces to keys without storing the corrected logits. The tokens are those of the stock chain followed
  by torch.argmax.
* The step's integer bookkeeping in single launches: the strict acceptance with forced acceptance (`verify_accept`),
  the next input tokens with the deferred KV rewind (`post_tokens`), the drafter block-table refresh
  (`refresh_tables`), the drafter context advance with its read view (`advance_ctx`) and the drafter step inputs
  (`drafter_inputs`).
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

KEY_MIN = -9223372036854775808
NS_MAX = 8  # column splits per row in the target reduction (key buffer width per shard)
NPB = 32  # keys a combine reads at most: 4 shards x NS_MAX splits
TBLOCK = 2048  # columns per iteration of the target reduction
TWARPS = 4
_CBLOCK = 2048  # lane block of a Markov chain step program
_CSPAN = 8192  # columns per Markov chain step program (one key each)
_CWARPS = 8
_CSTAGES = 3

TAG = "[M3.1 sm103 DEP] SPEC_TAIL"
_LOGGED: set = set()


def log_once(key, msg: str, warn: bool = False) -> None:
    """Log `msg` once per process for `key`."""
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    (logger.warning if warn else logger.info)(f"{TAG} {msg}")


# ----------------------------------------------------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------------------------------------------------


@triton.jit
def _sord(v):
    """int32 image of fp32 `v` that orders as torch.argmax compares on CUDA: NaN above everything, -0.0 == +0.0,
    otherwise the IEEE order (denormals kept)."""
    b = v.to(tl.int32, bitcast=True)
    b = tl.where(b == -2147483648, 0, b)  # -0.0 -> +0.0
    s = tl.where(b < 0, (~b) ^ -2147483648, b)  # negative floats: reversed magnitude below 0
    return tl.where(v != v, 2147483647, s)


@triton.jit
def _row_key(row, c_lo, c_hi, col_base, BLOCK: tl.constexpr, NSTAGES: tl.constexpr):
    """torch.argmax's choice over row[c_lo:c_hi] (c_hi > c_lo) as an int64 key. Steady state per element: widen, one
    compare, a NaN-propagating max, one select; a lane that saw a NaN triggers one rescan for the first NaN."""
    offs = tl.arange(0, BLOCK)
    cols = c_lo + offs
    msk = cols < c_hi
    acc = tl.load(row + cols, mask=msk, other=float("-inf")).to(tl.float32)
    it = tl.where(
        msk, c_lo, 2147483647
    )  # block base of each lane's choice; INT32_MAX: lane never valid
    n_full = (c_hi - c_lo) // BLOCK
    c_full = c_lo + n_full * BLOCK
    for c0 in tl.range(c_lo + BLOCK, c_full, BLOCK, num_stages=NSTAGES):
        v = tl.load(row + c0 + offs).to(tl.float32)
        upd = v > acc
        acc = tl.maximum(acc, v, propagate_nan=tl.PropagateNan.ALL)
        it = tl.where(upd, c0, it)
    if c_full < c_hi:
        if c_full > c_lo:
            cols = c_full + offs
            msk = cols < c_hi
            v = tl.load(row + cols, mask=msk, other=float("-inf")).to(tl.float32)
            upd = v > acc
            acc = tl.maximum(acc, v, propagate_nan=tl.PropagateNan.ALL)
            it = tl.where(upd, c_full, it)
    lane_nan = acc != acc
    if tl.max(lane_nan.to(tl.int32), 0) > 0:
        # rare: the first NaN of the span (torch.argmax returns it)
        first = tl.full((BLOCK,), 2147483647, tl.int32)
        for c0 in range(c_lo, c_hi, BLOCK):
            cols = c0 + offs
            m2 = cols < c_hi
            v = tl.load(row + cols, mask=m2, other=0.0).to(tl.float32)
            first = tl.minimum(first, tl.where(m2 & (v != v), cols, 2147483647))
        bi = tl.min(first, 0)
        key = tl.full((), 2147483647, tl.int64) * 4294967296 + (
            4294967295 - (col_base + bi).to(tl.int64)
        )
    else:
        idx = tl.where(it == 2147483647, 2147483647, it + offs)
        s = tl.where(it == 2147483647, -2147483648, _sord(acc))
        bm = tl.max(s, 0)
        bi = tl.min(tl.where(s == bm, idx, 2147483647), 0)
        key = bm.to(tl.int64) * 4294967296 + (4294967295 - (col_base + bi).to(tl.int64))
    return key


@triton.jit(do_not_specialize=["s_stride", "m", "me", "PSTRIDE", "col_base", "ncols", "span", "NS"])
def shard_keys_kernel(
    src,
    s_stride,
    p0,
    p1,
    p2,
    p3,
    m,
    me,
    PSTRIDE,
    col_base,
    ncols,
    span,
    NS,
    BLOCK: tl.constexpr,
    NSTAGES: tl.constexpr,
):
    # Row r of src (r // m = owning group rank, r % m = its row) reduced over columns [j*span, (j+1)*span) of this
    # rank's ncols to one key (_sord << 32 | 2**32 - 1 - global index), at p_owner[(r % m) * PSTRIDE + me*NS + j].
    r = tl.program_id(0)
    j = tl.program_id(1)
    owner = r // m
    i = r - owner * m
    c_lo = j * span
    c_hi = tl.minimum(c_lo + span, ncols)
    key = _row_key(src + r.to(tl.int64) * s_stride, c_lo, c_hi, col_base, BLOCK, NSTAGES)
    off = i.to(tl.int64) * PSTRIDE + me * NS + j
    if owner == 0:
        tl.store(p0 + off, key)
    elif owner == 1:
        tl.store(p1 + off, key)
    elif owner == 2:
        tl.store(p2 + off, key)
    else:
        tl.store(p3 + off, key)


@triton.jit(do_not_specialize=["PSTRIDE", "NP"])
def combine_kernel(p, PSTRIDE, NP, out, NPB: tl.constexpr):
    # out[i] = the token of the largest key among p[i, :NP] (int64, as torch.argmax returns)
    i = tl.program_id(0)
    o = tl.arange(0, NPB)
    k = tl.load(p + i * PSTRIDE + o, mask=o < NP, other=-9223372036854775808)
    best = tl.max(k, 0)
    tl.store(out + i, 4294967295 - (best & 4294967295))


@triton.jit(do_not_specialize=["row0", "MR"])
def pull_bf16_kernel(
    s0, s1, s2, s3, out, row0, MR, VS, s_stride, o_stride, BM: tl.constexpr, BN: tl.constexpr
):
    # lmhead_tp's fp32 pull with a bf16 destination: out[m, j*VS + c] = s_j[row0 + m, c]
    pc = tl.program_id(0)
    j = tl.program_id(1)
    pm = tl.program_id(2)
    om = pm * BM + tl.arange(0, BM)
    oc = pc * BN + tl.arange(0, BN)
    msk = (om[:, None] < MR) & (oc[None, :] < VS)
    idx = (row0 + om)[:, None] * s_stride + oc[None, :]
    if j == 0:
        v = tl.load(s0 + idx, mask=msk)
    elif j == 1:
        v = tl.load(s1 + idx, mask=msk)
    elif j == 2:
        v = tl.load(s2 + idx, mask=msk)
    else:
        v = tl.load(s3 + idx, mask=msk)
    tl.store(out + om[:, None] * o_stride + (j * VS + oc)[None, :], v, mask=msk)


@triton.jit
def _chain_key(brow, srow, c_lo, c_hi, BLOCK: tl.constexpr, NSTAGES: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    cols = c_lo + offs
    msk = cols < c_hi
    acc = tl.load(brow + cols, mask=msk, other=float("-inf")).to(tl.float32) + tl.load(
        srow + cols, mask=msk, other=0.0
    ).to(tl.float32)
    it = tl.where(msk, c_lo, 2147483647)
    n_full = (c_hi - c_lo) // BLOCK
    c_full = c_lo + n_full * BLOCK
    for c0 in tl.range(c_lo + BLOCK, c_full, BLOCK, num_stages=NSTAGES):
        v = tl.load(brow + c0 + offs).to(tl.float32) + tl.load(srow + c0 + offs).to(tl.float32)
        upd = v > acc
        acc = tl.maximum(acc, v, propagate_nan=tl.PropagateNan.ALL)
        it = tl.where(upd, c0, it)
    if c_full < c_hi:
        if c_full > c_lo:
            cols = c_full + offs
            msk = cols < c_hi
            v = tl.load(brow + cols, mask=msk, other=float("-inf")).to(tl.float32) + tl.load(
                srow + cols, mask=msk, other=0.0
            ).to(tl.float32)
            upd = v > acc
            acc = tl.maximum(acc, v, propagate_nan=tl.PropagateNan.ALL)
            it = tl.where(upd, c_full, it)
    lane_nan = acc != acc
    if tl.max(lane_nan.to(tl.int32), 0) > 0:
        first = tl.full((BLOCK,), 2147483647, tl.int32)
        for c0 in range(c_lo, c_hi, BLOCK):
            cols = c0 + offs
            m2 = cols < c_hi
            v = tl.load(brow + cols, mask=m2, other=0.0).to(tl.float32) + tl.load(
                srow + cols, mask=m2, other=0.0
            ).to(tl.float32)
            first = tl.minimum(first, tl.where(m2 & (v != v), cols, 2147483647))
        bi = tl.min(first, 0)
        key = tl.full((), 2147483647, tl.int64) * 4294967296 + (4294967295 - bi.to(tl.int64))
    else:
        idx = tl.where(it == 2147483647, 2147483647, it + offs)
        s = tl.where(it == 2147483647, -2147483648, _sord(acc))
        bm = tl.max(s, 0)
        bi = tl.min(tl.where(s == bm, idx, 2147483647), 0)
        key = bm.to(tl.int64) * 4294967296 + (4294967295 - bi.to(tl.int64))
    return key


@triton.jit(do_not_specialize=["sb_b", "sb_k", "s_bias", "k", "vocab", "nchunks", "span"])
def _chain_step_kernel(
    base,
    sb_b,
    sb_k,
    bias,
    s_bias,
    pkey,
    k,
    vocab,
    nchunks,
    span,
    BLOCK: tl.constexpr,
    NSTAGES: tl.constexpr,
):
    # markov_fused's add-argmax value (fp32 base + bias widened, one fp32 add) without its store; one key per
    # span.
    b = tl.program_id(0)
    c = tl.program_id(1)
    c_lo = c * span
    c_hi = tl.minimum(c_lo + span, vocab)
    key = _chain_key(
        base + b.to(tl.int64) * sb_b + k * sb_k,
        bias + b.to(tl.int64) * s_bias,
        c_lo,
        c_hi,
        BLOCK,
        NSTAGES,
    )
    tl.store(pkey + b * nchunks + c, key)


@triton.jit(do_not_specialize=["nchunks", "tok_stride", "kpos", "s_w1", "s_emb", "w1_rows", "rank"])
def _chain_pick_kernel(
    pkey,
    nchunks,
    prev,
    tok,
    tok_stride,
    kpos,
    w1,
    s_w1,
    emb,
    s_emb,
    w1_rows,
    rank,
    FROM_PARTIALS: tl.constexpr,
    GATHER: tl.constexpr,
    CHUNKS: tl.constexpr,
    RANK: tl.constexpr,
):
    # FROM_PARTIALS: finish position kpos's argmax from its chunk keys (record the token, make it the next prev);
    # GATHER: the next bias GEMM's input row w1[prev] (zero for an out-of-range id, as markov_prev_embeddings).
    b = tl.program_id(0)
    if FROM_PARTIALS:
        ch = tl.arange(0, CHUNKS)
        kk = tl.load(pkey + b * nchunks + ch, mask=ch < nchunks, other=-9223372036854775808)
        best = tl.max(kk, 0)
        t = 4294967295 - (best & 4294967295)
        tl.store(tok + b * tok_stride + kpos, t.to(tl.int32))
        tl.store(prev + b, t)
    else:
        t = tl.load(prev + b).to(tl.int64)
    if GATHER:
        valid = (t >= 0) & (t < w1_rows)
        r = tl.arange(0, RANK)
        rm = r < rank
        rr = tl.where(valid, t, 0)
        e = tl.load(w1 + rr * s_w1 + r, mask=rm & valid, other=0.0)
        tl.store(emb + b * s_emb + r, e, mask=rm)


@triton.jit(
    do_not_specialize=[
        "t_stride",
        "d_stride",
        "a_stride",
        "n",
        "K",
        "mode",
        "base_total",
        "max_total",
        "frac",
        "kv_flag",
    ]
)
def _verify_kernel(
    target,
    t_stride,
    draft,
    d_stride,
    accepted,
    a_stride,
    nacc,
    amount,
    kv_lens,
    pool,
    counter,
    n,
    K,
    mode,
    base_total,
    max_total,
    frac,
    kv_flag,
    BB: tl.constexpr,
    KB: tl.constexpr,
):
    """The strict acceptance of a decode-only uniform step (one CTA, n <= BB requests, K + 1 <= KB):
    accepted[b, :K+1] = int32(target[b*t_stride : +K+1]); nacc[b] = 1 + the leading draft == target run (mode 0), the
    forced count (mode 1: base_total; mode 2: min(base_total + (pool[(c * 6007 + b * 1009) & 65535] < frac), max_total)
    with c = ++counter); kv_flag: also amount[b] = 1 - nacc[b] and kv_lens[b] += 1."""
    rows = tl.arange(0, BB)
    rm = rows < n
    cols = tl.arange(0, KB)
    tm = rm[:, None] & (cols[None, :] < K + 1)
    t = tl.load(target + rows[:, None].to(tl.int64) * t_stride + cols[None, :], mask=tm, other=0)
    tl.store(
        accepted + rows[:, None].to(tl.int64) * a_stride + cols[None, :], t.to(tl.int32), mask=tm
    )
    if mode == 0:
        dm = rm[:, None] & (cols[None, :] < K)
        d = tl.load(
            draft + rows[:, None].to(tl.int64) * d_stride + cols[None, :], mask=dm, other=0
        ).to(tl.int64)
        miss = (d != t.to(tl.int64)) & (cols[None, :] < K)
        na = 1 + tl.min(tl.where(miss, cols[None, :], K), 1)
    elif mode == 1:
        na = tl.zeros((BB,), tl.int32) + base_total
    else:
        c = tl.load(counter) + 1
        tl.store(counter, c)
        idx = (c * 6007 + rows.to(tl.int64) * 1009) & 65535
        r = tl.load(pool + idx, mask=rm, other=1.0)
        na = tl.minimum(base_total + (r < frac).to(tl.int32), max_total)
    na = na.to(tl.int32)
    tl.store(nacc + rows, na, mask=rm)
    if kv_flag != 0:
        tl.store(amount + rows, 1 - na, mask=rm)
        tl.store(kv_lens + rows, tl.load(kv_lens + rows, mask=rm) + 1, mask=rm)


@triton.jit(do_not_specialize=["a_stride", "acols", "nd_stride", "o_stride", "n", "K", "kv_flag"])
def _post_kernel(
    accepted,
    a_stride,
    acols,
    nacc,
    bidx,
    nd,
    nd_stride,
    out,
    o_stride,
    kv_lens,
    amount,
    n,
    K,
    kv_flag,
    BB: tl.constexpr,
    KB: tl.constexpr,
):
    """out[b] = [accepted[bidx[b], nacc[b] - 1], nd[b, :K]] (a negative column wraps by acols as torch indexing does);
    kv_flag: kv_lens[b] = max(kv_lens[b] - amount[b], 0) (the deferred post-draft KV rewind)."""
    rows = tl.arange(0, BB)
    rm = rows < n
    na = tl.load(nacc + rows, mask=rm, other=1)
    bi = tl.load(bidx + rows, mask=rm, other=0)
    col = na - 1
    col = tl.where(col < 0, col + acols, col)
    t = tl.load(accepted + bi.to(tl.int64) * a_stride + col, mask=rm, other=0)
    tl.store(out + rows.to(tl.int64) * o_stride, t, mask=rm)
    cols = tl.arange(0, KB)
    dm = rm[:, None] & (cols[None, :] < K)
    d = tl.load(nd + rows[:, None].to(tl.int64) * nd_stride + cols[None, :], mask=dm, other=0)
    tl.store(out + rows[:, None].to(tl.int64) * o_stride + 1 + cols[None, :], d, mask=dm)
    if kv_flag != 0:
        kv = tl.load(kv_lens + rows, mask=rm, other=0)
        tl.store(
            kv_lens + rows, tl.maximum(kv - tl.load(amount + rows, mask=rm, other=0), 0), mask=rm
        )


@triton.jit(do_not_specialize=["s_row", "s_col", "t_stride", "width", "divisor"])
def _refresh_kernel(
    src, s_row, s_col, tables, t_stride, counts, width, divisor, BLOCK: tl.constexpr
):
    """DFlashWorker._refresh_ctx_block_tables (block offset 0) for row r: counts[r] = the extent (last entry >= 0,
    plus one; 0 for none), tables[r, :width] = int32(max(entry, 0) // divisor), entries widened to int64 first."""
    r = tl.program_id(0).to(tl.int64)
    ext = tl.zeros((BLOCK,), tl.int64)
    o = tl.arange(0, BLOCK)
    for c0 in range(0, width, BLOCK):
        c = c0 + o
        m = c < width
        e = tl.load(src + r * s_row + c.to(tl.int64) * s_col, mask=m, other=-1).to(tl.int64)
        ext = tl.maximum(ext, tl.where(m & (e >= 0), (c + 1).to(tl.int64), 0))
        tl.store(tables + r * t_stride + c, (tl.maximum(e, 0) // divisor).to(tl.int32), mask=m)
    tl.store(counts + r, tl.max(ext, 0))


@triton.jit(do_not_specialize=["n", "nslots", "max_ctx", "dummy", "page", "block_size"])
def _advance_kernel(
    slots,
    rows,
    nacc,
    ctx_len,
    counts,
    base_pages,
    num_ctx_out,
    rebase_out,
    n,
    nslots,
    max_ctx,
    dummy,
    page,
    block_size,
    BB: tl.constexpr,
    SB: tl.constexpr,
):
    """_advance_ctx_len + the read view's lengths (one CTA): every slot's ctx_len clamped to max_ctx, each batch
    slot's min(ctx_len + nacc, max_ctx), the dummy slot 0; per row the advertised length
    max(min(len, max(counts[row] * page - block_size, 0)) - base * page, 0) and its rebase min(base, len' // page)."""
    r = tl.arange(0, BB)
    rm = r < n
    sl = tl.load(slots + r, mask=rm, other=0)
    old = tl.load(ctx_len + sl, mask=rm, other=0)
    na = tl.load(nacc + r, mask=rm, other=0)
    adv = tl.minimum(old + na, max_ctx)
    tl.debug_barrier()  # every read of the old lengths before any store
    for s0 in range(0, nslots, SB):
        so = s0 + tl.arange(0, SB)
        sm = so < nslots
        tl.store(
            ctx_len + so, tl.minimum(tl.load(ctx_len + so, mask=sm, other=0), max_ctx), mask=sm
        )
    tl.debug_barrier()
    real = rm & (sl != dummy)
    tl.store(ctx_len + sl, adv, mask=real)
    tl.debug_barrier()
    tl.store(ctx_len + dummy, tl.zeros((), tl.int64))
    cur = tl.where(sl == dummy, 0, adv)
    row = tl.load(rows + r, mask=rm, other=0)
    alloc = tl.maximum(tl.load(counts + row, mask=rm, other=0) * page - block_size, 0)
    cur = tl.minimum(cur, alloc)
    base = tl.load(base_pages + sl, mask=rm, other=0)
    reb = tl.minimum(base, cur // page)
    tl.store(num_ctx_out + r, tl.maximum(cur - base * page, 0), mask=rm)
    tl.store(rebase_out + r, reb, mask=rm)


@triton.jit(do_not_specialize=["width", "t_stride", "r_stride"])
def _read_view_kernel(tables, t_stride, read, r_stride, rows, rebase, width, BLOCK: tl.constexpr):
    """read[row, j] = tables[row, min(j + rebase, width - 1)] (int32) for the program's request and column block."""
    i = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < width
    row = tl.load(rows + i).to(tl.int64)
    rb = tl.load(rebase + i)
    src = tl.minimum(c.to(tl.int64) + rb, width - 1)
    tl.store(read + row * r_stride + c, tl.load(tables + row * t_stride + src, mask=m), mask=m)


@triton.jit(
    do_not_specialize=[
        "a_stride",
        "max_ctx",
        "e_stride",
        "vocab_lo",
        "vocab_hi",
        "has_mask_row",
        "mask_id",
        "block_size",
        "kp1",
        "hidden",
    ]
)
def _inputs_kernel(
    acc,
    a_stride,
    nacc,
    slots,
    ctx_len,
    max_ctx,
    emb,
    e_stride,
    vocab_lo,
    vocab_hi,
    mask_row,
    has_mask_row,
    mask_id,
    bonus_out,
    qpos,
    cpos,
    noise,
    block_size,
    kp1,
    hidden,
    JB: tl.constexpr,
    HB: tl.constexpr,
):
    """prepare_1st_drafter_inputs' generation inputs for request i, block slot j: bonus = accepted[i, max(nacc-1, 0)];
    query positions min(ctx_len[slot] + nacc, max_ctx) + [0, block); context positions ctx_len[slot] + [0, K+1); noise
    row j = the embedding of the bonus (j = 0) or of the mask token / the trained mask row (j > 0), a masked lookup
    (an id outside [vocab_lo, vocab_hi) gives a zero row) as the tp-1 Embedding computes it."""
    i = tl.program_id(0)
    j = tl.program_id(1)
    na = tl.load(nacc + i)
    bonus = tl.load(acc + i.to(tl.int64) * a_stride + tl.maximum(na - 1, 0)).to(tl.int64)
    if j == 0:
        tl.store(bonus_out + i, bonus)
        cl = tl.load(ctx_len + tl.load(slots + i))
        now = tl.minimum(cl + na.to(tl.int64), max_ctx)
        jo = tl.arange(0, JB)
        tl.store(qpos + i.to(tl.int64) * block_size + jo, now + jo, mask=jo < block_size)
        tl.store(cpos + i.to(tl.int64) * kp1 + jo, cl + jo, mask=jo < kp1)
    tok = tl.where(j == 0, bonus, tl.full((), mask_id, tl.int64))
    valid = (tok >= vocab_lo) & (tok < vocab_hi)
    use_row = (j > 0) & (has_mask_row != 0)
    dst = noise + (i.to(tl.int64) * block_size + j) * hidden
    src = emb + tl.where(valid, tok - vocab_lo, 0) * e_stride
    for h0 in range(0, hidden, HB):
        h = h0 + tl.arange(0, HB)
        hm = h < hidden
        if use_row:
            v = tl.load(mask_row + h, mask=hm, other=0.0)
        else:
            v = tl.load(src + h, mask=hm & valid, other=0.0)
        tl.store(dst + h, v, mask=hm)


# ----------------------------------------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------------------------------------

_SMS = {}


def _num_sms(dev) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _SMS.get(idx)
    if n is None:
        n = _SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return n


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def splits_for(rows: int, dev) -> int:
    """Column splits per row of the target reduction: about four programs per SM, at most NS_MAX (row-count
    determined, so every rank of a group agrees)."""
    return max(1, min(NS_MAX, _cdiv(4 * _num_sms(dev), max(1, rows))))


def span_for(ncols: int, ns: int) -> int:
    return _cdiv(_cdiv(ncols, ns), TBLOCK) * TBLOCK


def argmax_rows_bf16(logits: torch.Tensor) -> torch.Tensor:
    """torch.argmax(logits.float(), -1) of a bf16 (or fp32) [m, V] tensor (unit stride along V), in two launches."""
    m, V = logits.shape
    dev = logits.device
    ns = splits_for(m, dev)
    span = span_for(V, ns)
    partials = torch.empty((m, ns), dtype=torch.int64, device=dev)
    out = torch.empty((m,), dtype=torch.int64, device=dev)
    shard_keys_kernel[(m, ns)](
        logits,
        logits.stride(0),
        partials,
        partials,
        partials,
        partials,
        m,
        0,
        partials.stride(0),
        0,
        V,
        span,
        ns,
        BLOCK=TBLOCK,
        NSTAGES=1,
        num_warps=TWARPS,
    )
    combine_kernel[(m,)](partials, partials.stride(0), ns, out, NPB=NPB, num_warps=1)
    return out


def chain_tokens(
    base: torch.Tensor, first_prev: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> torch.Tensor:
    """The greedy DSpark Markov chain's [B, K] int32 draft tokens from bf16 (or fp32) base logits [B, K, V] (unit
    stride along V): the same tokens as markov_fused.fused_markov_chain_logits / the stock chain on the fp32
    base followed by torch.argmax(..., -1).to(int32)."""
    B, K, V = base.shape
    rank = w1.shape[1]
    assert (
        w2.shape[0] == V and base.stride(-1) == 1 and base.dtype in (torch.bfloat16, torch.float32)
    )
    dev = base.device
    nchunks = triton.cdiv(V, _CSPAN)
    pkey = torch.empty((B, nchunks), dtype=torch.int64, device=dev)
    prev = first_prev.reshape(B).to(torch.int64).clone()
    emb = torch.empty((B, rank), dtype=w1.dtype, device=dev)
    tokens = torch.empty((B, K), dtype=torch.int32, device=dev)
    w1c = w1 if w1.stride(1) == 1 else w1.contiguous()
    chunks_p2 = triton.next_power_of_2(nchunks)
    rank_p2 = triton.next_power_of_2(rank)
    for k in range(K):
        _chain_pick_kernel[(B,)](
            pkey,
            nchunks,
            prev,
            tokens,
            K,
            k - 1,
            w1c,
            w1c.stride(0),
            emb,
            emb.stride(0),
            w1c.shape[0],
            rank,
            FROM_PARTIALS=k > 0,
            GATHER=True,
            CHUNKS=chunks_p2,
            RANK=rank_p2,
        )
        bias = F.linear(emb, w2)
        _chain_step_kernel[(B, nchunks)](
            base,
            base.stride(0),
            base.stride(1),
            bias,
            bias.stride(0),
            pkey,
            k,
            V,
            nchunks,
            _CSPAN,
            BLOCK=_CBLOCK,
            NSTAGES=_CSTAGES,
            num_warps=_CWARPS,
        )
    _chain_pick_kernel[(B,)](
        pkey,
        nchunks,
        prev,
        tokens,
        K,
        K - 1,
        w1c,
        w1c.stride(0),
        emb,
        emb.stride(0),
        w1c.shape[0],
        rank,
        FROM_PARTIALS=True,
        GATHER=False,
        CHUNKS=chunks_p2,
        RANK=rank_p2,
    )
    return tokens


_BB = 256  # requests per step the one-CTA verify / post kernels take
_KB = 16  # K + 1 bound of the verify / post kernels
_DUMMY = {}


def _dummies(dev):
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    d = _DUMMY.get(idx)
    if d is None:
        d = (
            torch.zeros(1, dtype=torch.float32, device=dev),
            torch.zeros(1, dtype=torch.int64, device=dev),
            torch.zeros(1, dtype=torch.int32, device=dev),
        )
        if not torch.cuda.is_current_stream_capturing():
            _DUMMY[idx] = d
    return d


def verify_accept(
    target: torch.Tensor,
    draft: torch.Tensor,
    n: int,
    K: int,
    mode: int,
    base_total: int = 0,
    max_total: int = 0,
    frac: float = 0.0,
    pool=None,
    counter=None,
    kv_lens=None,
):
    """(accepted int32 [n, K+1], nacc int32 [n], amount int32 [n] or None) of the stock strict acceptance + forced
    acceptance (mode 0 / 1 / 2, see _verify_kernel); with kv_lens also kv_lens[:n] += 1 and amount = 1 - nacc."""
    dev = target.device
    fdum, ldum, idum = _dummies(dev)
    accepted = torch.empty((n, K + 1), dtype=torch.int32, device=dev)
    nacc = torch.empty((n,), dtype=torch.int32, device=dev)
    amount = torch.empty((n,), dtype=torch.int32, device=dev) if kv_lens is not None else None
    _verify_kernel[(1,)](
        target,
        K + 1,
        draft,
        draft.stride(0),
        accepted,
        K + 1,
        nacc,
        amount if amount is not None else idum,
        kv_lens if kv_lens is not None else idum,
        pool if pool is not None else fdum,
        counter if counter is not None else ldum,
        n,
        K,
        mode,
        base_total,
        max_total,
        frac,
        int(kv_lens is not None),
        BB=_BB,
        KB=_KB,
        num_warps=4,
    )
    return accepted, nacc, amount


def post_tokens(
    accepted, num_accepted, batch_idx, next_draft, n, kv_lens=None, amount=None
) -> torch.Tensor:
    """_prepare_next_new_tokens (+ the deferred post-draft rewind kv_lens[:n] = max(kv_lens - amount, 0))."""
    K = next_draft.shape[1]
    out = torch.empty((n, K + 1), dtype=torch.int32, device=accepted.device)
    _, _, idum = _dummies(accepted.device)
    kv = kv_lens is not None
    _post_kernel[(1,)](
        accepted,
        accepted.stride(0),
        accepted.shape[1],
        num_accepted,
        batch_idx,
        next_draft,
        next_draft.stride(0),
        out,
        K + 1,
        kv_lens if kv else idum,
        amount if kv else idum,
        n,
        K,
        int(kv),
        BB=_BB,
        KB=_KB,
        num_warps=4,
    )
    return out


def refresh_tables(offsets, pool_idx, num_seqs, divisor, tables, counts) -> bool:
    """DFlashWorker._refresh_ctx_block_tables with block offset 0, in one launch (the stock extent counts); False
    (nothing written) for a layout it does not take."""
    if not (
        offsets.dim() == 4
        and offsets.dtype in (torch.int32, torch.int64)
        and tables.dtype == torch.int32
        and tables.dim() == 2
        and tables.stride(1) == 1
        and tables.shape[1] == offsets.shape[-1]
        and counts.dtype == torch.int64
        and counts.dim() == 1
        and isinstance(divisor, int)
        and divisor >= 1
        and offsets.device == tables.device == counts.device
        and 0 <= num_seqs <= tables.shape[0]
        and num_seqs <= counts.shape[0]
    ):
        return False
    if num_seqs == 0:
        return True
    src = offsets[pool_idx, :num_seqs, 0]
    width = int(src.shape[-1])
    _refresh_kernel[(num_seqs,)](
        src,
        src.stride(0),
        src.stride(1),
        tables,
        tables.stride(0),
        counts,
        width,
        divisor,
        BLOCK=1024,
        num_warps=4,
    )
    return True


def advance_ctx(
    slots,
    rows,
    num_accepted,
    ctx_len,
    max_ctx,
    dummy_slot,
    block_counts,
    base_pages,
    tables,
    tables_read,
    page_size,
    block_size,
):
    """DFlashWorker's fused_ctx_advance hook: _advance_ctx_len + the read view of a bound pool in two launches (the
    lengths, then the read-view rows); returns the advertised context lengths (int64), or None for operands it does
    not take (nothing written)."""
    n = int(slots.shape[0])
    if not (
        0 < n <= _BB
        and slots.dtype == torch.int64
        and rows.dtype == torch.int64
        and num_accepted.dtype == torch.int64
        and ctx_len.dtype == torch.int64
        and block_counts.dtype == torch.int64
        and base_pages.dtype == torch.int64
        and tables.dtype == torch.int32
        and tables_read.dtype == torch.int32
        and all(
            t.dim() == 1 and t.is_contiguous()
            for t in (slots, rows, num_accepted, ctx_len, block_counts, base_pages)
        )
        and rows.shape[0] == n
        and num_accepted.shape[0] == n
        and tables.dim() == 2
        and tables.stride(1) == 1
        and tables_read.stride(1) == 1
        and tables.shape == tables_read.shape
        and isinstance(max_ctx, int)
        and isinstance(dummy_slot, int)
        and 0 <= dummy_slot < ctx_len.shape[0]
        and int(page_size) >= 1
    ):
        return None
    num_ctx = torch.empty((n,), dtype=torch.int64, device=slots.device)
    rebase = torch.empty((n,), dtype=torch.int64, device=slots.device)
    _advance_kernel[(1,)](
        slots,
        rows,
        num_accepted,
        ctx_len,
        block_counts,
        base_pages,
        num_ctx,
        rebase,
        n,
        int(ctx_len.shape[0]),
        int(max_ctx),
        int(dummy_slot),
        int(page_size),
        int(block_size),
        BB=_BB,
        SB=1024,
        num_warps=8,
    )
    width = int(tables.shape[1])
    _read_view_kernel[(n, triton.cdiv(width, 1024))](
        tables,
        tables.stride(0),
        tables_read,
        tables_read.stride(0),
        rows,
        rebase,
        width,
        BLOCK=1024,
        num_warps=4,
    )
    log_once("advance", "ADVANCE taken: drafter context advance + read view in two launches")
    return num_ctx


def drafter_inputs(
    embed_tokens,
    accepted,
    num_accepted,
    slots,
    ctx_len,
    max_ctx,
    mask_token_id,
    trained_mask_embedding,
    block_size,
    tokens_per_request,
):
    """DFlashWorker's fused_drafter_inputs hook: (bonus int64 [n], query positions int64 [n, block_size], context
    positions int64 [n, tokens_per_request], noise block [n, block_size, hidden]) in one launch, as the stock lines and
    dflash_noise_block_embedding compute them through a tp-1 Embedding; None for anything else."""
    from tensorrt_llm._torch.modules.embedding import Embedding

    n = int(slots.shape[0])
    w = getattr(embed_tokens, "weight", None)
    tp_mode = getattr(embed_tokens, "tp_mode", None)
    mode = getattr(tp_mode, "name", None)
    # pre_comm_embedding_ops' masked lookup without a collective: no parallel mode (attention DP drops it), or COLUMN
    # at tp size 1 (its vocab range is then the whole table)
    if not (
        type(embed_tokens) is Embedding
        and (tp_mode is None or (mode == "COLUMN" and getattr(embed_tokens, "tp_size", 0) == 1))
        and isinstance(w, torch.Tensor)
        and w.dim() == 2
        and w.stride(1) == 1
        and w.is_cuda
        and 0 < n <= _BB
        and accepted.dim() == 2
        and accepted.shape[0] == n
        and accepted.stride(1) == 1
        and accepted.dtype in (torch.int32, torch.int64)
        and num_accepted.dim() == 1
        and num_accepted.shape[0] == n
        and num_accepted.is_contiguous()
        and num_accepted.dtype == torch.int32
        and slots.dtype == torch.int64
        and slots.is_contiguous()
        and ctx_len.dtype == torch.int64
        and ctx_len.is_contiguous()
        and isinstance(max_ctx, int)
        and 0 < block_size <= 64
        and 0 < tokens_per_request <= 64
    ):
        return None
    if trained_mask_embedding is not None and (
        trained_mask_embedding.dtype != w.dtype
        or trained_mask_embedding.shape != (w.shape[1],)
        or not trained_mask_embedding.is_contiguous()
    ):
        return None
    if mode == "COLUMN":
        lo, hi = int(embed_tokens.vocab_start_index), int(embed_tokens.vocab_end_index)
    else:
        lo, hi = 0, int(w.shape[0])
    hidden = int(w.shape[1])
    dev = w.device
    bonus = torch.empty((n,), dtype=torch.int64, device=dev)
    qpos = torch.empty((n, block_size), dtype=torch.int64, device=dev)
    cpos = torch.empty((n, tokens_per_request), dtype=torch.int64, device=dev)
    noise = torch.empty((n, block_size, hidden), dtype=w.dtype, device=dev)
    _inputs_kernel[(n, block_size)](
        accepted,
        accepted.stride(0),
        num_accepted,
        slots,
        ctx_len,
        int(max_ctx),
        w,
        w.stride(0),
        lo,
        hi,
        trained_mask_embedding if trained_mask_embedding is not None else w,
        int(trained_mask_embedding is not None),
        int(mask_token_id),
        bonus,
        qpos,
        cpos,
        noise,
        int(block_size),
        int(tokens_per_request),
        hidden,
        JB=64,
        HB=1024,
        num_warps=4,
    )
    log_once("inputs", "INPUTS taken: drafter bonus / positions / noise block in one launch")
    return bonus, qpos, cpos, noise


_WARMED = set()


def warm_up(dev) -> None:
    """Compile every kernel of this module once, outside CUDA-graph capture (no runtime ints are specialized, so one
    compile per dtype combination serves every shape)."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx in _WARMED or torch.cuda.is_current_stream_capturing():
        return
    _WARMED.add(idx)
    g = torch.Generator(device=dev)
    g.manual_seed(0)
    for dt in (torch.bfloat16, torch.float32):
        x = torch.randn((3, 5000), generator=g, device=dev).to(dt)
        if not torch.equal(argmax_rows_bf16(x), torch.argmax(x.float(), -1)):
            raise RuntimeError(
                "the argmax-key kernels disagree with torch.argmax on the warm-up rows"
            )
    w1 = torch.randn((5000, 32), generator=g, device=dev).to(torch.bfloat16)
    w2 = torch.randn((5000, 32), generator=g, device=dev).to(torch.bfloat16)
    base = torch.randn((2, 3, 5000), generator=g, device=dev).to(torch.bfloat16)
    chain_tokens(base, torch.tensor([1, 7], device=dev), w1, w2)
    # the pull's specialization class of the production shapes (vocab shard / strides divisible by 16)
    st = torch.randn((4 * 3, 1264), generator=g, device=dev).to(torch.bfloat16)
    out = torch.empty((3, 4 * 1264), dtype=torch.bfloat16, device=dev)
    pull_bf16_kernel[(triton.cdiv(1264, 1024), 4, triton.cdiv(3, 8))](
        st, st, st, st, out, 3, 3, 1264, 1264, 4 * 1264, BM=8, BN=1024, num_warps=8
    )
    torch.cuda.synchronize()
