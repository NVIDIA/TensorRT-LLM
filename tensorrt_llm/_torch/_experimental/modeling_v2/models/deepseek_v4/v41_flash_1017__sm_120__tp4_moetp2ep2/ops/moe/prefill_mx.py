# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed MoE for prefill / mixed steps on the native block-scaled MMA of sm_120
(mma.sync ... kind::mxf8f6f4.block_scale: E4M3 activations x FP4 weights, UE8M0 per 1x32 block).

Ported from cz-inference-engine main 04989526: ``recipes/deepseek_v41/kernels/moe_fp4_mx.py`` (``_mx_device``,
``mx_grouped_gemm``, ``mx_w2_chunked``, buckets, tile tables), the device routing and pair reduce of
``moe_fp4.py`` (``route_device``, ``_pair_reduce_kernel``), ``quant_kernels.quant_act`` and ``ffn._swiglu_math``.
Every setting is fixed at the value czie main serves (``DSV41_MX_CFG_V2``, ``DSV41_MX_FALLBACK_TILES``,
``DSV41_MX_W2_CHUNKS`` = {large 5, mid 5, xlarge 10}, ``DSV41_MX_NATIVE13`` + ``_WS`` + ``_WS_EPI`` mode 3,
``DSV41_MX_NATIVE2`` with buckets ("xlarge", "large")); the switches and their off arms are not ported.
``route_device`` follows czie main 217fcdc4 (landing 410, idea 685, ``DSV41_ROUTE_COUNT`` on): a 2-launch counting
sort (``route_device_count``, every output torch.equal the sort path's); the 6-launch ``torch.sort`` path is kept
as ``count=False`` (czie's off arm, for the bitwise check).

Pipeline (one call = one rank's routed experts, global expert ids e0 .. e0 + E - 1):
  1. ``route_device``: pairs (token, slot) of this rank's experts sorted by local expert (stable), BM-row tile
     tables for w13 and w2, the position map ``pos`` and per-pair route weights, on the device, no host sync.
  2. ``quant_act``: x BF16 -> E4M3 codes + raw UE8M0 bytes per 1x32 block (bitwise the reference's qdq_fp8).
  3. w13 (gathered x rows, gate w1 and up w3) with the fused epilogue: BF16 round of g / u, clamped SwiGLU
     (limit), x route weight, BF16 round, 1x32 FP8 quant -> hq E4M3 [P, I] + hs UE8M0 [P, I/32].
     'large' (>= 48 mean rows per routed expert) runs the native warp-specialized kernel (prefill_native).
  4. w2 (sorted hq rows) -> per-pair FP32 K-partials (inter-sharded experts) or BF16 rows, then the
     deterministic pair reduce: y[t] = ((0 + c[p1]) + c[p2]) + ... in increasing expert id, stored once in y's
     dtype. 'mid' / 'large' / 'xlarge' run w2 + reduce in NC column chunks of D (the partial stays in L2);
     'large' / 'xlarge' chunks run the native persistent kernel.

Weights: views of TRT-LLM's storage, from ``weights.MoeFp4Weights``: w1 / w3 are row-slice views of the fused
``w3_w1_weight`` (expert stride 2I rows), so every kernel here takes the expert stride of its weight and scale
operands instead of assuming contiguous [E, N, ...] stacks; the UE8M0 scales are TRT-LLM's 128x4-swizzled blocks,
read in place (``helpers.sf_blk`` / ``sf_kstep``; czie read raw [E, N, K/32] rows, which the kernels still accept
for the tests' raw == swizzled check). Those two are the only changes to czie's kernels: every scale byte reaching
an MMA is the same, so every output is bitwise czie's.

Numerics (czie's classes, unchanged): every product is the exact FP8 x FP4 product with power-of-two scales,
FP32 tensor-core accumulation, so vs czie's reference ``moe_experts`` (dequantized GEMMs) the class is
*reordered*; the inter-sharded (TP2) FP32 K-partials summed per token are czie branch 146 (*precision*), and
the BF16 ``y`` is one RNE rounding of the FP32 sum (= czie ``moe_experts_fp4_mx(...).to(bf16)``, bitwise).
Within czie each native / TMA / chunked variant is bitwise its Triton predecessor; the ports keep that.
"""

from __future__ import annotations

import torch
import triton  # type: ignore[import]
import triton.language as tl  # type: ignore[import]

try:
    from triton.language.extra import libdevice  # type: ignore[import]
except ImportError:  # older layout
    from triton.language.extra.cuda import libdevice  # type: ignore[import]

from .helpers import sf_blk, sf_kstep

# T * top_k above which a call is prefill-sized (czie moe_fp4_decode.DECODE_MAX_PAIRS: 'auto' sends
# n <= 2048 pairs to the decode paths, T <= 341 at top-6).
DECODE_MAX_PAIRS = 2048

# ---------------------------------------------------------------------------------------------------------------
# activation quant (quant_kernels.quant_act, unswizzled scales)
# ---------------------------------------------------------------------------------------------------------------

_BB = 64  # 32-wide blocks per program
_INV_FP8_MAX = tl.constexpr(1.0 / 448.0)  # fp32(1/448) once materialized next to FP32


@triton.jit
def _pow2_ceil_exp(v):
    """Biased exponent of 2**ceil(log2(v)) for positive normal FP32 v (int32)."""
    bits = v.to(tl.int32, bitcast=True)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)


@triton.jit
def _fp8_quant_kernel(x_ptr, q_ptr, e_ptr, M, K, KB, n_entries, BB: tl.constexpr):
    """czie quant_kernels._fp8_quant_kernel with WRITE_Q, SWIZZLE=False, WRITE_Y=False: programs walk the scale
    matrix [M, KB] row-major, BB entries each; entry (r, kb) is the 1x32 block x[r, 32kb:32kb+32]."""
    idx = tl.program_id(0).to(tl.int64) * BB + tl.arange(0, BB)
    inb = idx < n_entries
    r = idx // KB
    kb = idx - r * KB
    valid = inb & (r < M)
    c = tl.arange(0, 32)
    offs = r[:, None] * K + kb[:, None] * 32 + c[None, :]
    m = valid[:, None]
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
    s = (e << 23).to(tl.float32, bitcast=True)
    q = tl.math.div_rn(x, s[:, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    q8 = q.to(tl.float8e4nv)
    tl.store(q_ptr + offs, q8, mask=m)
    tl.store(e_ptr + idx, tl.where(valid, e, 0).to(tl.uint8), mask=inb)


def quant_act(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[M, K] -> (E4M3 [M, K], UE8M0 bytes [M, K/32]); code * 2^(e - 127) is bitwise qdq_fp8(x) (1x32 blocks,
    amax clamp 1e-4, pow2-ceil scale of amax / 448, IEEE division, clamp +-448, E4M3 RNE)."""
    x = x.contiguous()
    m, k = x.shape
    kb = k // 32
    q = torch.empty(m, k, dtype=torch.float8_e4m3fn, device=x.device)
    e = torch.empty(m, kb, dtype=torch.uint8, device=x.device)
    n = m * kb
    if n:
        _fp8_quant_kernel[(triton.cdiv(n, _BB),)](x, q, e, m, k, kb, n, BB=_BB)
    return q, e


# ---------------------------------------------------------------------------------------------------------------
# device routing (moe_fp4.route_device)
# ---------------------------------------------------------------------------------------------------------------


@triton.jit
def _route_key_kernel(idx_ptr, key_ptr, P, e0, NL, BLOCK: tl.constexpr):
    """key[p] = local expert of pair p, or NL (sorts last) when another rank's expert."""
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < P
    loc = tl.load(idx_ptr + p, mask=m, other=0) - e0
    hit = (loc >= 0) & (loc < NL)
    tl.store(key_ptr + p, tl.where(hit, loc, NL).to(tl.int32), mask=m)


@triton.jit
def _route_tiles_kernel(skey_ptr, P, NSTEP, tiles_ptr, np_ptr, NL, MAXT13, MAXT2, NB13,
                        BM13: tl.constexpr, BM2: tl.constexpr, NLP: tl.constexpr, TB: tl.constexpr):
    """Tile tables (expert, row start, row end) over the expert-sorted pairs, in expert order; entries past the
    last tile are (0, 0, 0) = empty. tiles = [w13 table (MAXT13 entries) | w2 table (MAXT2)]; programs [0, NB13)
    write TB entries of the w13 table, the rest of the w2 table. Each program finds every expert's first sorted
    row by a lower-bound binary search in the sorted keys (NSTEP = bit length of P); program 0 stores n_pairs."""
    pid = tl.program_id(0)
    j = tl.arange(0, NLP)
    lo = tl.zeros([NLP], dtype=tl.int32)
    hi = tl.zeros([NLP], dtype=tl.int32) + P
    for _ in range(NSTEP):  # lower_bound(skey, j) per lane
        act = lo < hi
        mid = (lo + hi) // 2
        v = tl.load(skey_ptr + mid, mask=act, other=0)
        go = act & (v < j)
        lo = tl.where(go, mid + 1, lo)
        hi = tl.where(act & ~go, mid, hi)
    start = tl.where(j <= NL, lo, P)  # start[NL] = n_pairs (sentinel keys)
    nxt = tl.where(j < NL, tl.sum(tl.where(j[None, :] == j[:, None] + 1, start[None, :], 0), axis=1), 0)
    cnt = tl.where(j < NL, nxt - start, 0)
    if pid == 0:
        tl.store(np_ptr, tl.sum(cnt, axis=0))
    is13 = pid < NB13
    bmt = tl.where(is13, BM13, BM2)
    blk = tl.where(is13, pid, pid - NB13)
    maxt = tl.where(is13, MAXT13, MAXT2)
    base = tl.where(is13, 0, 3 * MAXT13)
    nt = (cnt + bmt - 1) // bmt
    tincl = tl.cumsum(nt, axis=0)
    texcl = tincl - nt
    total = tl.sum(nt, axis=0)
    i = blk * TB + tl.arange(0, TB)
    e = tl.sum((tincl[None, :] <= i[:, None]).to(tl.int32), axis=1)  # expert of tile i
    sel = j[None, :] == e[:, None]
    ts = tl.sum(tl.where(sel, texcl[None, :], 0), axis=1)
    st = tl.sum(tl.where(sel, start[None, :], 0), axis=1)
    ce = tl.sum(tl.where(sel, cnt[None, :], 0), axis=1)
    r0 = st + (i - ts) * bmt
    r1 = tl.minimum(r0 + bmt, st + ce)
    ok = i < total
    m = i < maxt
    tl.store(tiles_ptr + base + 3 * i, tl.where(ok, e, 0), mask=m)
    tl.store(tiles_ptr + base + 3 * i + 1, tl.where(ok, r0, 0), mask=m)
    tl.store(tiles_ptr + base + 3 * i + 2, tl.where(ok, r1, 0), mask=m)


@triton.jit
def _route_scatter_kernel(order_ptr, skey_ptr, w_ptr, pos_ptr, rows_ptr, wsel_ptr, P, NL,
                          KTOP: tl.constexpr, BLOCK: tl.constexpr):
    """Sorted position j holds flat pair f = order[j]: rows[j] = token of f, wsel[j] = its route weight,
    pos[f] = j (or -1 for another rank's expert). order is a permutation, so every pos entry is written once."""
    jj = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = jj < P
    f = tl.load(order_ptr + jj, mask=m, other=0)
    k = tl.load(skey_ptr + jj, mask=m, other=NL)
    tl.store(pos_ptr + f, tl.where(k < NL, jj, -1).to(tl.int32), mask=m)
    tl.store(rows_ptr + jj, (f // KTOP).to(tl.int32), mask=m)
    tl.store(wsel_ptr + jj, tl.load(w_ptr + f, mask=m, other=0.0).to(tl.float32), mask=m)


# ---- czie landing 410 (idea 685, moe_fp4.py at 217fcdc4): the same routing as a 2-launch counting sort ----------

# czie DSV41_ROUTE_COUNT (served default True): route_device runs route_device_count. False: the sort path below.
ROUTE_COUNT = True
ROUTE_PB = 4096  # flat pairs per histogram / placement block (czie: PB 1024 / 2048 / 4096 time the same)


@triton.jit
def _route_hist_kernel(idx_ptr, hist_ptr, P, e0, NL, NLP: tl.constexpr, PB: tl.constexpr):
    """hist[b, k] = pairs of block b (PB flat pairs) with key k: local expert in [0, NL), NL for
    another rank's expert, NL + 1 for the padding lanes p >= P (never placed)."""
    b = tl.program_id(0)
    p = b * PB + tl.arange(0, PB)
    m = p < P
    loc = (tl.load(idx_ptr + p, mask=m, other=0) - e0).to(tl.int32)
    key = tl.where((loc >= 0) & (loc < NL), loc, NL)
    key = tl.where(m, key, NL + 1)
    tl.store(hist_ptr + b * NLP + tl.arange(0, NLP), tl.histogram(key, NLP))


@triton.jit
def _route_place_kernel(idx_ptr, w_ptr, hist_ptr, order_ptr, rows_ptr, wsel_ptr, pos_ptr, tiles_ptr, np_ptr,
                        P, e0, NL, NB, MAXT13, MAXT2, NB13, NBT, KTOP, BM13, BM2,
                        NLP: tl.constexpr, NBP: tl.constexpr, PB: tl.constexpr, TB: tl.constexpr):
    """Programs [0, NBT): route_device's tile tables (_route_tiles_kernel's body, with the counts and starts from
    the block histograms instead of a binary search; program 0 stores n_pairs). Programs NBT + b place block b's
    pairs: torch.sort(key, stable=True) puts pair f of key k at start[k] + (pairs of key k in blocks < b) + (rank
    of f among block b's key-k pairs), and tl.sort of the unique composite key * PB + lane gives that in-block
    rank. Every sorted position < P is written (sentinel pairs included, after start[NL] = n_pairs), as
    _route_scatter_kernel. KTOP / BM13 / BM2 are runtime values (fewer compiles across T and buckets)."""
    pid = tl.program_id(0)
    j = tl.arange(0, NLP)
    r = tl.arange(0, NBP)
    h = tl.load(hist_ptr + r[:, None] * NLP + j[None, :], mask=(r < NB)[:, None], other=0)
    cnt = tl.sum(h, axis=0)
    start = tl.cumsum(cnt, axis=0) - cnt
    if pid < NBT:
        cnt = tl.where(j < NL, cnt, 0)
        if pid == 0:
            tl.store(np_ptr, tl.sum(cnt, axis=0))
        is13 = pid < NB13
        bmt = tl.where(is13, BM13, BM2)
        blk = tl.where(is13, pid, pid - NB13)
        maxt = tl.where(is13, MAXT13, MAXT2)
        base = tl.where(is13, 0, 3 * MAXT13)
        nt = (cnt + bmt - 1) // bmt
        tincl = tl.cumsum(nt, axis=0)
        texcl = tincl - nt
        total = tl.sum(nt, axis=0)
        i = blk * TB + tl.arange(0, TB)
        e = tl.sum((tincl[None, :] <= i[:, None]).to(tl.int32), axis=1)  # expert of tile i
        sel = j[None, :] == e[:, None]
        ts = tl.sum(tl.where(sel, texcl[None, :], 0), axis=1)
        st = tl.sum(tl.where(sel, start[None, :], 0), axis=1)
        ce = tl.sum(tl.where(sel, cnt[None, :], 0), axis=1)
        r0 = st + (i - ts) * bmt
        r1 = tl.minimum(r0 + bmt, st + ce)
        ok = i < total
        mt = i < maxt
        tl.store(tiles_ptr + base + 3 * i, tl.where(ok, e, 0), mask=mt)
        tl.store(tiles_ptr + base + 3 * i + 1, tl.where(ok, r0, 0), mask=mt)
        tl.store(tiles_ptr + base + 3 * i + 2, tl.where(ok, r1, 0), mask=mt)
    else:
        b = pid - NBT
        before = tl.sum(tl.where((r < b)[:, None], h, 0), axis=0)
        hb = tl.sum(tl.where((r == b)[:, None], h, 0), axis=0)
        off = start + before - (tl.cumsum(hb, axis=0) - hb)  # sorted position - in-block sorted lane
        pp = tl.arange(0, PB)
        p = b * PB + pp
        m = p < P
        loc = (tl.load(idx_ptr + p, mask=m, other=0) - e0).to(tl.int32)
        key = tl.where((loc >= 0) & (loc < NL), loc, NL)
        key = tl.where(m, key, NL + 1)
        s = tl.sort(key * PB + pp)  # unique values: = the stable sort by key in block b
        ks = s // PB
        f = b * PB + s % PB  # flat pair at in-block sorted lane pp
        jj = tl.gather(off, ks, 0) + pp  # its sorted position over all P pairs
        live = f < P
        tl.store(order_ptr + jj, f.to(tl.int64), mask=live)
        tl.store(rows_ptr + jj, (f // KTOP).to(tl.int32), mask=live)
        tl.store(wsel_ptr + jj, tl.load(w_ptr + f, mask=live, other=0.0).to(tl.float32), mask=live)
        tl.store(pos_ptr + f, tl.where(ks < NL, jj, -1).to(tl.int32), mask=live)


def route_device_count(indices: torch.Tensor, weights: torch.Tensor, e0: int, n_local: int, bm13: int, bm2: int,
                       pb: int | None = None):
    """route_device's outputs (every one torch.equal the sort path's) in 2 launches: per-block key histograms,
    then one launch writing the tile tables, n_pairs and the placement (order, rows, wsel, pos)."""
    t, ktop = indices.shape
    p = t * ktop
    dev = indices.device
    pb = pb or ROUTE_PB
    pb = min(pb, max(triton.next_power_of_2(p), 128))
    nb = triton.cdiv(p, pb)
    nlp = triton.next_power_of_2(n_local + 2)
    hist = torch.empty(nb * nlp, dtype=torch.int32, device=dev)
    idx = indices.reshape(-1).contiguous()
    _route_hist_kernel[(nb,)](idx, hist, p, e0, n_local, NLP=nlp, PB=pb, num_warps=4)
    mt13 = triton.cdiv(p, bm13) + n_local
    mt2 = triton.cdiv(p, bm2) + n_local
    tiles = torch.empty(3 * (mt13 + mt2), dtype=torch.int32, device=dev)
    n_pairs = torch.empty(1, dtype=torch.int32, device=dev)
    order = torch.empty(p, dtype=torch.int64, device=dev)
    pos = torch.empty(p, dtype=torch.int32, device=dev)
    rows = torch.empty(p, dtype=torch.int32, device=dev)
    wsel = torch.empty(p, dtype=torch.float32, device=dev)
    tb = 64
    nb13 = triton.cdiv(mt13, tb)
    nbt = nb13 + triton.cdiv(mt2, tb)
    _route_place_kernel[(nbt + nb,)](
        idx, weights.reshape(-1).contiguous(), hist, order, rows, wsel, pos, tiles, n_pairs,
        p, e0, n_local, nb, mt13, mt2, nb13, nbt, ktop, bm13, bm2, NLP=nlp,
        NBP=max(triton.next_power_of_2(nb), 16), PB=pb, TB=tb, num_warps=8)
    return order, rows, wsel, pos, tiles[:3 * mt13], mt13, tiles[3 * mt13:], mt2, n_pairs


def route_device(indices: torch.Tensor, weights: torch.Tensor, e0: int, n_local: int, bm13: int, bm2: int,
                 count: bool | None = None):
    """-> order, rows [P] int32, wsel [P] FP32, pos [P] int32, tiles13, max tiles13, tiles2, max tiles2,
    n_pairs [1] int32 -- all on the device, no sync. indices: global expert ids [T, top_k] (any int dtype),
    weights: route weights [T, top_k]. count (None: ROUTE_COUNT): route_device_count's 2 launches; False: the
    key + torch.sort + tiles + scatter path (6 launches incl. the sort; every output torch.equal)."""
    t, ktop = indices.shape
    p = t * ktop
    if (ROUTE_COUNT if count is None else count) and p > 0:
        return route_device_count(indices, weights, e0, n_local, bm13, bm2)
    dev = indices.device
    idx = indices.reshape(-1).contiguous()
    key = torch.empty(p, dtype=torch.int32, device=dev)
    blk = 1024
    _route_key_kernel[(triton.cdiv(p, blk),)](idx, key, p, e0, n_local, BLOCK=blk)
    skey, order = torch.sort(key, stable=True)
    mt13 = triton.cdiv(p, bm13) + n_local
    mt2 = triton.cdiv(p, bm2) + n_local
    tiles = torch.empty(3 * (mt13 + mt2), dtype=torch.int32, device=dev)
    n_pairs = torch.empty(1, dtype=torch.int32, device=dev)
    t13, t2 = tiles[:3 * mt13], tiles[3 * mt13:]
    tb = 64
    nb13 = triton.cdiv(mt13, tb)
    _route_tiles_kernel[(nb13 + triton.cdiv(mt2, tb),)](
        skey, p, p.bit_length(), tiles, n_pairs, n_local, mt13, mt2, nb13, BM13=bm13, BM2=bm2,
        NLP=triton.next_power_of_2(n_local + 1), TB=tb, num_warps=4)
    pos = torch.empty(p, dtype=torch.int32, device=dev)
    rows = torch.empty(p, dtype=torch.int32, device=dev)
    wsel = torch.empty(p, dtype=torch.float32, device=dev)
    _route_scatter_kernel[(triton.cdiv(p, blk),)](order, skey, weights.reshape(-1).contiguous(), pos, rows, wsel,
                                                  p, n_local, KTOP=ktop, BLOCK=blk)
    return order, rows, wsel, pos, t13, mt13, t2, mt2, n_pairs


# ---------------------------------------------------------------------------------------------------------------
# grouped block-scaled GEMMs (moe_fp4_mx)
# ---------------------------------------------------------------------------------------------------------------


@triton.jit
def _swiglu_math(g, u, limit, CLAMP: tl.constexpr):
    """ffn._swiglu_math: clamp u to [-limit, limit], g to max=limit; silu(g) = g / (1 + exp(-g)) (libdevice exp,
    IEEE division); h = silu(g) * u."""
    if CLAMP:
        u = tl.minimum(tl.maximum(u, -limit), limit)
        g = tl.minimum(g, limit)
    silu = tl.div_rn(g, 1.0 + libdevice.exp(-g))
    return silu * u


@triton.jit
def _e2m1x2_to_e4m3(b):
    """Packed E2M1 bytes (low nibble first) -> (lo, hi) E4M3 bytes worth E2M1 * 2^-6, per byte lane of 32-bit
    registers: lo = (b<<4 & 0x80) | (b<<2 & 0x1C), hi = (b & 0x80) | (b>>2 & 0x1C). Exact for all 16 codes, so the
    weight's UE8M0 byte is passed plus 6 (valid for scale bytes <= 248)."""
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b32 t;
        shl.b32 t, $2, 4;
        and.b32 $0, t, 0x80808080;
        shl.b32 t, $2, 2;
        and.b32 t, t, 0x1C1C1C1C;
        or.b32 $0, $0, t;
        and.b32 $1, $2, 0x80808080;
        shr.b32 t, $2, 2;
        and.b32 t, t, 0x1C1C1C1C;
        or.b32 $1, $1, t;
        }""",
        constraints="=r,=r,r", args=[b], dtype=(tl.uint8, tl.uint8), is_pure=True, pack=4)


@triton.jit
def _w_tile(w_ptr, s_ptr, w_off, s_off, k0, BN: tl.constexpr, BK: tl.constexpr, SWZ: tl.constexpr = False):
    """[BN, BK/2] stored bytes + [BN, BK/32] UE8M0 -> E4M3 [BN, BK] (k = 2*byte + nibble) and the matching scale
    bytes (+6). s_off: the tile's scale offsets at k = 0 (helpers.sf_blk), advanced by helpers.sf_kstep."""
    b = tl.load(w_ptr + w_off + k0 // 2)
    s = tl.load(s_ptr + s_off + sf_kstep(k0, SWZ))
    lo, hi = _e2m1x2_to_e4m3(b)
    w8 = tl.reshape(tl.join(lo, hi), [BN, BK]).to(tl.float8e4nv, bitcast=True)
    return w8, (s.to(tl.int32) + 6).to(tl.uint8)


@triton.jit
def _decode_mx_test_kernel(w_ptr, s_ptr, out_ptr, K, BN: tl.constexpr, BK: tl.constexpr):
    """The GEMM's weight widening of one [BN, BK] tile, decoded to FP32 (for the exactness check)."""
    nb = tl.program_id(0)
    kb = tl.program_id(1)
    n = nb * BN + tl.arange(0, BN)
    w_off = n[:, None] * (K // 2) + tl.arange(0, BK // 2)[None, :]
    s_off = n[:, None] * (K // 32) + tl.arange(0, BK // 32)[None, :]
    w8, s = _w_tile(w_ptr, s_ptr, w_off, s_off, kb * BK, BN, BK)
    sc = tl.exp2((s.to(tl.int32) - 127).to(tl.float32))
    v = tl.reshape(tl.reshape(w8.to(tl.float32), [BN, BK // 32, 32]) * sc[:, :, None], [BN, BK])
    tl.store(out_ptr + n[:, None] * K + kb * BK + tl.arange(0, BK)[None, :], v)


def decode_mx_test(w: torch.Tensor, s: torch.Tensor, bn: int = 32, bk: int = 128) -> torch.Tensor:
    """Contiguous [N, K/2] E2M1 + [N, K/32] UE8M0 -> the FP32 values the GEMMs multiply (test helper)."""
    n, kh = w.shape
    k = kh * 2
    out = torch.empty(n, k, dtype=torch.float32, device=w.device)
    _decode_mx_test_kernel[(n // bn, k // bk)](w.view(torch.uint8), s.view(torch.uint8), out, k, BN=bn, BK=bk)
    return out


@triton.jit
def _swiglu_q_tile(g, u, wt, limit, CLAMP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """swiglu, * route weight, BF16 round, 1x32 UE8M0 / E4M3 quant along n -> E4M3 codes [BM, BN] and exponent
    bytes [BM, BN/32] (codes * 2^(e-127) = the qdq value)."""
    h = _swiglu_math(g, u, limit, CLAMP)
    h = wt[:, None] * h
    h = h.to(tl.bfloat16).to(tl.float32)  # swiglu's BF16 output
    hb = tl.reshape(h, [BM, BN // 32, 32])
    amax = tl.maximum(tl.max(tl.abs(hb), axis=2), 1e-4)  # clamp_min(1e-4)
    v = amax * 0.002232142857142857  # * fp32(1/448)
    bits = v.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    s = (e << 23).to(tl.float32, bitcast=True)  # pow2_ceil
    q = tl.div_rn(hb, s[:, :, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    return tl.reshape(q.to(tl.float8e4nv), [BM, BN]), e.to(tl.uint8)


@triton.jit
def _mx_epilogue(acc, acc2, pm, mmask, n, nb, o_ptr, os_ptr, wsel_ptr, limit, N,
                 DUAL: tl.constexpr, CLAMP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """The epilogue of one [BM, BN] tile from its FP32 accumulator(s)."""
    o_off = pm[:, None].to(tl.int64) * N + n[None, :]
    if DUAL:
        wt = tl.load(wsel_ptr + pm, mask=mmask, other=0.0).to(tl.float32)
        q8, ex = _swiglu_q_tile(acc.to(tl.bfloat16).to(tl.float32), acc2.to(tl.bfloat16).to(tl.float32),
                                wt, limit, CLAMP, BM, BN)
        tl.store(o_ptr + o_off, q8, mask=mmask[:, None])
        ns = nb * (BN // 32) + tl.arange(0, BN // 32)
        tl.store(os_ptr + pm[:, None].to(tl.int64) * (N // 32) + ns[None, :], ex, mask=mmask[:, None])
    else:
        tl.store(o_ptr + o_off, acc.to(o_ptr.dtype.element_ty), mask=mmask[:, None])  # BF16 (FP32: K-partial)


@triton.jit
def _mx_grouped_kernel(a_ptr, as_ptr, rows_ptr, tiles_ptr, w_ptr, s_ptr, v_ptr, t_ptr, o_ptr, os_ptr,
                       wsel_ptr, limit, N, K, NB, WES, SES,
                       DUAL: tl.constexpr, GATHER: tl.constexpr, CLAMP: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SWZ: tl.constexpr = False):
    """o[p, n] = sum_k A[p, k] * W[e, n, k] for the BM pair rows of one tile (all of expert e), A as E4M3 codes
    a_ptr[row] with UE8M0 bytes as_ptr[row] (row = rows[p] if GATHER else p). WES / SES: the expert stride (bytes)
    of the weight / scale operands (weight rows of one expert are KH bytes apart; scales: one block per expert,
    raw rows KS bytes apart or, SWZ, TensorRT-LLM's 128x4 swizzle read in place). DUAL (w13): g with (w, s), u with
    (v, t); the epilogue stores qdq codes o [P, N] E4M3 and their exponent bytes os [P, N/32] of
    swiglu(g, u) * wsel[p]. Else o [P, N] in o's dtype. A tile with r1 <= r0 (padding) does nothing.
    czie's _mx_grouped_kernel at SPLIT = 1 (the prefill buckets never split K)."""
    pid = tl.program_id(0)
    tile = pid // NB
    nb = pid - tile * NB
    e = tl.load(tiles_ptr + 3 * tile).to(tl.int64)
    r0 = tl.load(tiles_ptr + 3 * tile + 1)
    r1 = tl.load(tiles_ptr + 3 * tile + 2)
    if r1 > r0:
        pm = r0 + tl.arange(0, BM)
        mmask = pm < r1
        if GATHER:
            arow = tl.load(rows_ptr + pm, mask=mmask, other=0).to(tl.int64)
        else:
            arow = tl.where(mmask, pm, r0).to(tl.int64)
        n = (nb * BN + tl.arange(0, BN)).to(tl.int64)
        KH = K // 2
        KS = K // 32
        kk = tl.arange(0, BK)
        kh = tl.arange(0, BK // 2)
        kq = tl.arange(0, BK // 32)
        a_ptrs = a_ptr + arow[:, None] * K + kk[None, :]
        as_ptrs = as_ptr + arow[:, None] * KS + kq[None, :]
        w_off = e * WES + n[:, None] * KH + kh[None, :]
        s_off = e * SES + sf_blk(n[:, None], kq[None, :], KS, SWZ)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        acc2 = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, K, BK):
            a = tl.load(a_ptrs + k0)
            sa = tl.load(as_ptrs + k0 // 32)
            wb, sw = _w_tile(w_ptr, s_ptr, w_off, s_off, k0, BN, BK, SWZ)
            acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(wb), sw, "e4m3", acc=acc)
            if DUAL:
                vb, tv = _w_tile(v_ptr, t_ptr, w_off, s_off, k0, BN, BK, SWZ)
                acc2 = tl.dot_scaled(a, sa, "e4m3", tl.trans(vb), tv, "e4m3", acc=acc2)
        _mx_epilogue(acc, acc2, pm, mmask, n, nb, o_ptr, os_ptr, wsel_ptr, limit, N, DUAL, CLAMP, BM, BN)


@triton.jit
def _mx_grouped_tma_kernel(a_ptr, as_ptr, rows_ptr, tiles_ptr, w_desc, s_ptr, v_desc, t_ptr, o_ptr, os_ptr,
                           wsel_ptr, limit, N, K, NB, WES_ROWS, SES,
                           DUAL: tl.constexpr, GATHER: tl.constexpr, CLAMP: tl.constexpr,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, A_TMA: tl.constexpr = False,
                           NB0=0, ON=0, CHUNK: tl.constexpr = False, EVICT: tl.constexpr = "",
                           SWZ: tl.constexpr = False):
    """_mx_grouped_kernel with the packed E2M1 weight bytes fetched by TMA (descriptors over the stored weight rows,
    block [BN, BK/2]; expert e's row n is descriptor row e * WES_ROWS + n). Same tiles, products, K order and
    epilogue: bitwise _mx_grouped_kernel's output for equal BM/BN/BK.
    A_TMA (GATHER=False only): a_ptr is a descriptor over the contiguous [P, K] A codes (uint8, block [BM, BK])
    loaded at row r0; rows past r1 only reach masked rows, never stored.
    CHUNK (w2 only): this launch covers the NB N-blocks NB0 .. NB0 + NB - 1 of the full width N and stores block
    nb0 + j's columns at j * BN of an output with row stride ON (the chunk's [P, ON] K-partial).
    EVICT: the eviction policy of the non-DUAL output store. SWZ: scales as in _mx_grouped_kernel."""
    pid = tl.program_id(0)
    tile = pid // NB
    nb = pid - tile * NB
    if CHUNK:
        nbl = nb
        nb = nb + NB0
    e = tl.load(tiles_ptr + 3 * tile).to(tl.int64)
    r0 = tl.load(tiles_ptr + 3 * tile + 1)
    r1 = tl.load(tiles_ptr + 3 * tile + 2)
    if r1 > r0:
        pm = r0 + tl.arange(0, BM)
        mmask = pm < r1
        if GATHER:
            arow = tl.load(rows_ptr + pm, mask=mmask, other=0).to(tl.int64)
        else:
            arow = tl.where(mmask, pm, r0).to(tl.int64)
        n = (nb * BN + tl.arange(0, BN)).to(tl.int64)
        KS = K // 32
        kk = tl.arange(0, BK)
        kq = tl.arange(0, BK // 32)
        if not A_TMA:
            a_ptrs = a_ptr + arow[:, None] * K + kk[None, :]
        as_ptrs = as_ptr + arow[:, None] * KS + kq[None, :]
        s_off = e * SES + sf_blk(n[:, None], kq[None, :], KS, SWZ)
        wrow = (e * WES_ROWS + nb * BN).to(tl.int32)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        acc2 = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, K, BK):
            if A_TMA:
                a = a_ptr.load([r0, k0]).to(tl.float8e4nv, bitcast=True)
            else:
                a = tl.load(a_ptrs + k0)
            sa = tl.load(as_ptrs + k0 // 32)
            b = w_desc.load([wrow, k0 // 2])
            sw = (tl.load(s_ptr + s_off + sf_kstep(k0, SWZ)).to(tl.int32) + 6).to(tl.uint8)
            lo, hi = _e2m1x2_to_e4m3(b)
            wb = tl.reshape(tl.join(lo, hi), [BN, BK]).to(tl.float8e4nv, bitcast=True)
            acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(wb), sw, "e4m3", acc=acc)
            if DUAL:
                vb_ = v_desc.load([wrow, k0 // 2])
                tv = (tl.load(t_ptr + s_off + sf_kstep(k0, SWZ)).to(tl.int32) + 6).to(tl.uint8)
                lo2, hi2 = _e2m1x2_to_e4m3(vb_)
                vb = tl.reshape(tl.join(lo2, hi2), [BN, BK]).to(tl.float8e4nv, bitcast=True)
                acc2 = tl.dot_scaled(a, sa, "e4m3", tl.trans(vb), tv, "e4m3", acc=acc2)
        if CHUNK:
            o_off = pm[:, None].to(tl.int64) * ON + (nbl * BN + tl.arange(0, BN)).to(tl.int64)[None, :]
        else:
            o_off = pm[:, None].to(tl.int64) * N + n[None, :]
        if DUAL:
            wt = tl.load(wsel_ptr + pm, mask=mmask, other=0.0).to(tl.float32)
            q8, ex = _swiglu_q_tile(acc.to(tl.bfloat16).to(tl.float32), acc2.to(tl.bfloat16).to(tl.float32),
                                    wt, limit, CLAMP, BM, BN)
            tl.store(o_ptr + o_off, q8, mask=mmask[:, None])
            ns = nb * (BN // 32) + tl.arange(0, BN // 32)
            tl.store(os_ptr + pm[:, None].to(tl.int64) * (N // 32) + ns[None, :], ex, mask=mmask[:, None])
        else:
            tl.store(o_ptr + o_off, acc.to(o_ptr.dtype.element_ty), mask=mmask[:, None], eviction_policy=EVICT)


@triton.jit
def _pair_reduce_kernel(pos_ptr, c_ptr, y_ptr, D, KTOP: tl.constexpr, KP: tl.constexpr, BD: tl.constexpr):
    """y[t, d] = ((0 + c[p1, d]) + c[p2, d]) + ... in FP32 over token t's local pair rows in increasing position
    = increasing expert id (pairs are expert-sorted); no atomics. Stored in y's dtype (one RNE for BF16)."""
    t = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    dm = d < D
    kk = tl.arange(0, KP)
    pos = tl.load(pos_ptr + t * KTOP + kk, mask=kk < KTOP, other=-1)
    BIG: tl.constexpr = 1 << 30
    pv = tl.where(pos >= 0, pos, BIG)
    acc = tl.zeros([BD], dtype=tl.float32)
    for _ in tl.static_range(KTOP):
        p = tl.min(pv, axis=0)
        pv = tl.where(pv == p, BIG, pv)
        # an absent slot loads +0.0: acc starts at +0.0 and can never be -0.0, so adding +0.0 is the identity
        c = tl.load(c_ptr + p.to(tl.int64) * D + d, mask=dm & (p < BIG), other=0.0)
        acc += c.to(tl.float32)
    tl.store(y_ptr + t * D + d, acc, mask=dm)


@triton.jit
def _pair_reduce_chunk_kernel(pos_ptr, c_ptr, y_ptr, D, DC, col0, KTOP: tl.constexpr, KP: tl.constexpr,
                              BD: tl.constexpr):
    """_pair_reduce_kernel over one column chunk: c is the chunk's [P, DC] FP32 K-partial (columns
    col0 .. col0 + DC - 1 of the full [P, D] one); y[t, col0 + j] = ((0 + c[p1, j]) + c[p2, j]) + ... over token
    t's local pair rows in increasing position, stored in y's dtype (one RNE for BF16). (czie's DISCARD arm is
    off in main and not ported.)"""
    t = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    dm = d < DC
    kk = tl.arange(0, KP)
    pos = tl.load(pos_ptr + t * KTOP + kk, mask=kk < KTOP, other=-1)
    BIG: tl.constexpr = 1 << 30
    pv = tl.where(pos >= 0, pos, BIG)
    acc = tl.zeros([BD], dtype=tl.float32)
    for _ in tl.static_range(KTOP):
        p = tl.min(pv, axis=0)
        pv = tl.where(pv == p, BIG, pv)
        m = dm & (p < BIG)
        off = p.to(tl.int64) * DC + d
        c = tl.load(c_ptr + off, mask=m, other=0.0)
        acc += c.to(tl.float32)
    tl.store(y_ptr + t * D + col0 + d, acc, mask=dm)


# ---------------------------------------------------------------------------------------------------------------
# configs (czie main's served values)
# ---------------------------------------------------------------------------------------------------------------


def _C(bn, bk, nw, ns, tma=False):
    return dict(BN=bn, BK=bk, num_warps=nw, num_stages=ns, TMA=tma)


# bucket -> (BM13, w13 cfg, BM2, w2 cfg): czie MX_CFG_V2 (DSV41_MX_CFG_V2 on). Buckets by mean rows per routed
# expert (T * top_k / n_routed, host value): 'large' >= 48, 'mid' >= 20, 'small' below.
MX_CFG = {
    "large": (64, _C(128, 128, 8, 3, True), 64, dict(_C(256, 64, 4, 4, True), A_TMA=True)),
    "mid": (32, _C(64, 256, 4, 3, True), 32, dict(_C(128, 256, 4, 3), A_TMA=True)),
    "small": (16, _C(64, 256, 4, 3), 16, _C(64, 256, 4, 3)),
}
# Tuned entries for sharded widths the asked tile does not divide: (N, K, asked BN, asked BK, asked TMA) -> tile.
FALLBACK_TILES = {
    (5120, 1152, 128, 256, False): dict(BN=128, BK=128, num_warps=4, num_stages=3, TMA=True),
}
# w2 + reduce column chunks per bucket (FP32 K-partials only); 'xlarge' = 'large' with >= 96 rows per routed
# expert, w2 BN 128 (an output partition only).
W2_CHUNKS = {"large": 5, "mid": 5, "xlarge": 10}
W2_XLARGE_RPE = 96
XLARGE_W2 = {"BN": 128}
W2_CHUNK_EVICT = "evict_last"
# buckets whose w2 chunks run the native persistent kernel (czie DSV41_MX_NATIVE2_BUCKETS at main)
NATIVE2_BUCKETS = ("xlarge", "large")
# rows per routed expert from which w13 runs the native warp-specialized kernel ('large')
NATIVE13_MIN_RPE = 48


def mx_bucket_name(rows_per_expert: float) -> str:
    return "large" if rows_per_expert >= 48 else ("mid" if rows_per_expert >= 20 else "small")


def mx_bucket(rows_per_expert: float):
    return MX_CFG[mx_bucket_name(rows_per_expert)]


def tile_fallback(cfg: dict, n: int, k: int) -> dict:
    """cfg itself when BN divides N and BK divides K; else a FALLBACK_TILES entry for (N, K, asked tile) if there
    is one, otherwise only the failing dimension changes: BK halves (256 -> 128 -> 64) until it divides K, BN
    halves until it divides N."""
    bn, bk = cfg["BN"], cfg["BK"]
    if n % bn == 0 and k % bk == 0:
        return cfg
    ent = FALLBACK_TILES.get((n, k, bn, bk, bool(cfg.get("TMA", False))))
    if ent is not None and n % ent["BN"] == 0 and k % ent["BK"] == 0:
        return dict(cfg, **ent)
    while k % bk and bk > 64:
        bk //= 2
    while n % bn and bn > 32:
        bn //= 2
    return dict(cfg, BN=bn, BK=bk)


def w2_chunks(bucket: str, cfg2: dict, d: int, k: int, partial: torch.dtype) -> int:
    """The served NC for this call (1: one w2 launch + one reduce)."""
    nc = int(W2_CHUNKS.get(bucket, 1))
    if nc <= 1 or partial != torch.float32:
        return 1
    c = tile_fallback(cfg2, d, k)
    if not c.get("TMA", False) or d % nc or (d // nc) % c["BN"] or (d // nc) % 32:
        return 1
    return nc


def w2_chunk_plan(rows_per_expert: float, cfg2: dict, d: int, k: int, partial: torch.dtype):
    """(NC, w2 cfg): 'xlarge' when the call is 'large' with >= W2_XLARGE_RPE rows per routed expert and the
    xlarge tile chunks; else (w2_chunks(bucket), cfg2)."""
    b = mx_bucket_name(rows_per_expert)
    if b == "large" and rows_per_expert >= W2_XLARGE_RPE:
        cx = dict(cfg2, **XLARGE_W2)
        nc = w2_chunks("xlarge", cx, d, k, partial)
        if nc > 1:
            return nc, cx
    return w2_chunks(b, cfg2, d, k, partial), cfg2


def _expert_rows(w: torch.Tensor) -> int:
    """Rows per expert in w's storage (expert stride / row stride); w: uint8 [E, N, KH], unit last stride."""
    e, n, kh = w.shape
    assert w.stride(2) == 1 and w.stride(1) == kh and w.stride(0) % kh == 0 and w.stride(0) // kh >= n, \
        (tuple(w.shape), w.stride())
    return w.stride(0) // kh


def scales_swizzled(s: torch.Tensor, w: torch.Tensor) -> bool:
    """Layout of the scale operand of weight w (uint8 [E, N, K/2]), checked: True for TensorRT-LLM's swizzled
    [E, B] (B = round_up(N, 128) * round_up(K/32, 4), unit last stride, expert stride a whole number of 128-row
    tiles, first byte on a row-tile boundary of its storage: weights.MoeFp4Weights), False for raw [E, N, K/32]
    (rows contiguous, any expert stride: tests and references)."""
    e, n, kh = w.shape
    ks = kh * 2 // 32
    if s.dim() == 2:
        tile = 128 * ((ks + 3) // 4 * 4)
        assert (s.shape == (e, (n + 127) // 128 * tile) and s.stride(1) == 1 and s.stride(0) % tile == 0
                and s.storage_offset() % tile == 0), (tuple(s.shape), s.stride(), s.storage_offset(), n, ks)
        return True
    assert s.shape == (e, n, ks) and s.stride(2) == 1 and s.stride(1) == ks, (tuple(s.shape), s.stride())
    return False


def _wdesc(w: torch.Tensor, bn: int, bk: int):
    """TMA descriptor over w's stored rows: [(E - 1) * rows per expert + N, K/2] bytes from w's first byte, block
    [BN, BK/2]; expert e's row n is descriptor row e * rows-per-expert + n. For a contiguous stack this is czie's
    [E * N, K/2] descriptor."""
    from triton.tools.tensor_descriptor import TensorDescriptor  # type: ignore[import]

    e, n, kh = w.shape
    es = _expert_rows(w)
    rows2d = w.view(torch.uint8).as_strided(((e - 1) * es + n, kh), (kh, 1))  # same first byte, within storage
    return TensorDescriptor.from_tensor(rows2d, [bn, bk // 2])


def mx_grouped_gemm(a, a_s, rows, tiles, n_tiles, w, s, v=None, t=None, bm=32, cfg=None, wsel=None,
                    limit=0.0, n_out=None, out_dtype=torch.bfloat16):
    """A: E4M3 codes [*, K] + UE8M0 bytes [*, K/32] (rows: gather index or None), W: uint8 [E, N, K/2] packed E2M1
    (any expert stride, rows contiguous) + its UE8M0 scales, swizzled [E, B] or raw [E, N, K/32] (scales_swizzled;
    bitwise the same output) -> [P, N] out_dtype (BF16; FP32 for the
    K-partials of sharded experts); with v/t and wsel: the w13 + swiglu + qdq epilogue -> (codes [P, N] E4M3,
    exponent bytes [P, N/32])."""
    e, n, kh = w.shape
    k = kh * 2
    dual = v is not None
    cfg = tile_fallback(cfg, n, k)
    bn, bk = cfg["BN"], cfg["BK"]
    assert n % bn == 0 and k % bk == 0 and a.shape[1] == k and a.is_contiguous() and a_s.is_contiguous()
    assert not dual or wsel is not None
    swz = scales_swizzled(s, w)
    wes = _expert_rows(w)
    if dual:
        assert v.shape == w.shape and _expert_rows(v) == wes and t.shape == s.shape and t.stride() == s.stride()
        assert scales_swizzled(t, v) == swz
    p = n_out if n_out is not None else (rows.shape[0] if rows is not None else a.shape[0])
    nb = n // bn
    sv = s.view(torch.uint8)
    if dual:
        out = torch.empty(p, n, dtype=torch.float8_e4m3fn, device=a.device)
        out_s = torch.empty(p, n // 32, dtype=torch.uint8, device=a.device)
    else:
        out = torch.empty(p, n, dtype=out_dtype, device=a.device)
        out_s = out
    if n_tiles * nb == 0:
        return (out, out_s) if dual else out
    if cfg.get("TMA", False):  # weight bytes by TMA (bitwise the same output)
        a_tma = bool(cfg.get("A_TMA", False)) and rows is None
        if a_tma:
            from triton.tools.tensor_descriptor import TensorDescriptor  # type: ignore[import]

            a_arg = TensorDescriptor.from_tensor(a.view(torch.uint8), [bm, bk])
        else:
            a_arg = a
        wd = _wdesc(w, bn, bk)
        _mx_grouped_tma_kernel[(n_tiles * nb,)](
            a_arg, a_s, rows if rows is not None else tiles, tiles, wd, sv,
            _wdesc(v, bn, bk) if dual else wd, t.view(torch.uint8) if dual else sv,
            out, out_s, wsel if dual else out, float(limit), n, k, nb, wes, s.stride(0),
            DUAL=dual, GATHER=rows is not None, CLAMP=limit > 0, BM=bm, BN=bn, BK=bk, A_TMA=a_tma, SWZ=swz,
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
        return (out, out_s) if dual else out
    wv = w.view(torch.uint8)
    _mx_grouped_kernel[(n_tiles * nb,)](
        a, a_s, rows if rows is not None else tiles, tiles, wv, sv,
        v.view(torch.uint8) if dual else wv, t.view(torch.uint8) if dual else sv,
        out, out_s, wsel if dual else out, float(limit), n, k, nb, w.stride(0), s.stride(0),
        DUAL=dual, GATHER=rows is not None, CLAMP=limit > 0, BM=bm, BN=bn, BK=bk, SWZ=swz,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    return (out, out_s) if dual else out


def mx_w2_chunked(hq, hs, t2, n_tiles, w2, s2, pos, ktop, y, bm, cfg, nc, n_routed, parts=None):
    """w2 (FP32 K-partials, sorted pairs, GATHER=False) + the pair reduce in NC column chunks of D: chunk ci runs
    N-blocks [ci * D/NC / BN, (ci + 1) * D/NC / BN) into one reused [P, D/NC] FP32 buffer, then
    _pair_reduce_chunk_kernel writes y[:, ci * D/NC:(ci + 1) * D/NC]. Same tiles, products, K order, epilogue and
    per-element slot-order sum as mx_grouped_gemm + _pair_reduce_kernel: bitwise their y.
    'large' / 'xlarge' chunks (>= 48 rows per routed expert) run the native persistent kernel (prefill_native,
    BN 128; BN only partitions the output, so every partial is the same). parts (checks only): receives a clone
    of every chunk's partial."""
    from . import prefill_native as _nat

    e, n, kh = w2.shape
    k = kh * 2
    cfg = tile_fallback(cfg, n, k)
    bn, bk = cfg["BN"], cfg["BK"]
    p = hq.shape[0]
    dc = n // nc
    nbc = dc // bn
    assert cfg.get("TMA", False) and n % nc == 0 and dc % bn == 0 and k % bk == 0 and hq.shape[1] == k
    swz = scales_swizzled(s2, w2)
    cb = torch.empty(p, dc, dtype=torch.float32, device=hq.device)
    t = y.shape[0]
    bd = 1024 if dc % 1024 == 0 else (512 if dc % 512 == 0 else 256)
    kp = triton.next_power_of_2(ktop)
    rpe = p / n_routed
    nat = (((rpe >= W2_XLARGE_RPE and bn == XLARGE_W2["BN"] and "xlarge" in NATIVE2_BUCKETS)
            or (NATIVE13_MIN_RPE <= rpe < W2_XLARGE_RPE and "large" in NATIVE2_BUCKETS))
           and _nat.w2_supported(hq, w2, s2, bm, dc))
    if not nat:
        sv = s2.view(torch.uint8)
        wd = _wdesc(w2, bn, bk)
        a_tma = bool(cfg.get("A_TMA", False))
        if a_tma:
            from triton.tools.tensor_descriptor import TensorDescriptor  # type: ignore[import]

            a_arg = TensorDescriptor.from_tensor(hq.view(torch.uint8), [bm, bk])
        else:
            a_arg = hq
        wes = _expert_rows(w2)
    nbn = dc // _nat.W2_BN if nat else 0
    for ci in range(nc):
        if nat:
            _nat.w2_chunk(hq, hs, t2, n_tiles, w2, s2, cb, ci * nbn, nbn)
        elif n_tiles * nbc:
            _mx_grouped_tma_kernel[(n_tiles * nbc,)](
                a_arg, hs, t2, t2, wd, sv, wd, sv, cb, cb, cb, 0.0, n, k, nbc, wes, s2.stride(0),
                DUAL=False, GATHER=False, CLAMP=False, BM=bm, BN=bn, BK=bk, A_TMA=a_tma,
                NB0=ci * nbc, ON=dc, CHUNK=True, EVICT=W2_CHUNK_EVICT, SWZ=swz,
                num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
        if parts is not None:
            parts.append(cb.clone())
        if t:
            _pair_reduce_chunk_kernel[(t, triton.cdiv(dc, bd))](pos, cb, y, n, dc, ci * dc, KTOP=ktop, KP=kp, BD=bd,
                                                                num_warps=4)
    return y


def moe_prefill_mx(x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor, e0: int,
                   w1: torch.Tensor, s1: torch.Tensor, w3: torch.Tensor, s3: torch.Tensor,
                   w2: torch.Tensor, s2: torch.Tensor, limit: float, n_routed: int,
                   partial_fp32: bool, y_dtype: torch.dtype = torch.bfloat16,
                   native: bool = True) -> torch.Tensor:
    """czie ``_mx_device`` at main's settings: this rank's routed experts (global ids e0 .. e0 + E - 1) of x.

    x BF16 [T, D]; weights FP32 [T, top_k] (route weights, routed scaling included); indices int [T, top_k]
    global ids; w1 / w3 uint8 [E, I, D/2] (gate / up), w2 uint8 [E, D, I/2] (any expert stride, rows contiguous);
    s1 / s3 / s2 their UE8M0 scales, all swizzled (weights.MoeFp4Weights: TensorRT-LLM's 128x4 blocks, read in place;
    the native kernels need this) or all raw [E, N, K/32] (tests / references; Triton only, bitwise the same y);
    limit: SwiGLU clamp (<= 0: none); n_routed:
    total routed experts of the model (bucket = T * top_k / n_routed); partial_fp32: the experts' inter dim is
    sharded (w2 rows are FP32 K-partials; always so in this target's TP2 x EP2 layout). -> y [T, D] y_dtype:
    the FP32 per-token sum of this rank's pairs, rounded once (BF16: czie moe_experts_fp4_mx(...).to(bf16)).
    native=False keeps every GEMM on Triton (checks: the native kernels are bitwise their Triton tiles)."""
    from . import prefill_native as _nat

    n_local = w1.shape[0]
    t, ktop = indices.shape
    d = x.shape[1]
    if t == 0:
        return torch.zeros((t, d), dtype=y_dtype, device=x.device)
    p = t * ktop
    rpe = p / n_routed  # host value: mean rows per routed expert
    bm13, c13, bm2, c2 = mx_bucket(rpe)
    _, rows, wsel, pos, t13, mt13, t2, mt2, _ = route_device(indices, weights, e0, n_local, bm13, bm2)
    xq, xs = quant_act(x)
    if native and rpe >= NATIVE13_MIN_RPE and _nat.w13_supported(xq, w1, s1, bm13):
        # 'large' w13 on the native E4M3 x E2M1 MMA, persistent warp-specialized, epilogue warps + reciprocal
        # quant (czie ideas 420 / 714 / 725: bitwise the Triton w13 below)
        hq, hs = _nat.w13_native_ws(xq, xs, rows, t13, mt13, w1, s1, w3, s3, wsel, limit)
    else:
        hq, hs = mx_grouped_gemm(xq, xs, rows, t13, mt13, w1, s1, w3, s3, bm=bm13, cfg=c13, wsel=wsel, limit=limit)
    pdt = torch.float32 if partial_fp32 else torch.bfloat16
    nc, cfg2 = w2_chunk_plan(rpe, c2, d, w2.shape[2] * 2, pdt)
    y = torch.empty(t, d, dtype=y_dtype, device=x.device)
    if nc > 1:  # chunked w2 + reduce (bitwise the one-launch pair below)
        if native:
            return mx_w2_chunked(hq, hs, t2, mt2, w2, s2, pos, ktop, y, bm2, cfg2, nc, n_routed)
        return _mx_w2_chunked_triton(hq, hs, t2, mt2, w2, s2, pos, ktop, y, bm2, cfg2, nc)
    c = mx_grouped_gemm(hq, hs, None, t2, mt2, w2, s2, bm=bm2, cfg=cfg2, out_dtype=pdt)  # [P, D] sorted pairs
    bd = 1024
    _pair_reduce_kernel[(t, triton.cdiv(d, bd))](pos, c, y, d, KTOP=ktop, KP=triton.next_power_of_2(ktop), BD=bd,
                                                 num_warps=4)
    return y


def _mx_w2_chunked_triton(hq, hs, t2, n_tiles, w2, s2, pos, ktop, y, bm, cfg, nc, parts=None):
    """mx_w2_chunked with every chunk on the Triton TMA kernel (checks / native=False)."""
    return mx_w2_chunked(hq, hs, t2, n_tiles, w2, s2, pos, ktop, y, bm, cfg, nc, n_routed=float("inf"),
                         parts=parts)


def moe_prefill_reference(x, weights, indices, e0, w1, s1, w3, s3, w2, s2, limit,
                          partial_fp32: bool = True) -> torch.Tensor:
    """Plain-torch reference (czie model.moe_experts with its ops): qdq_fp8(x) -> per expert x @ dq(w1)^T,
    x @ dq(w3)^T rounded to BF16, swiglu (clamp, silu, * u, * route weight) rounded to BF16, qdq_fp8 -> @ dq(w2)^T
    rounded to BF16 (or kept FP32 when partial_fp32: the K-partial rows) -> FP32 per-token sum in increasing
    expert id. FP64 GEMMs (exact products, exact sums): every fast path is within FP32-reorder distance of it."""
    return _reference(x, weights, indices, e0, w1, s1, w3, s3, w2, s2, limit, partial_fp32)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequant_fp4(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """uint8 [..., N, K/2] E2M1 (low nibble = even k) + uint8 [..., N, K/32] UE8M0 -> FP32 [..., N, K]."""
    w = w.view(torch.uint8)
    lut = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype=torch.float32, device=w.device)
    lo = lut[(w & 15).long()]
    hi = lut[(w >> 4).long()]
    v = torch.stack((lo, hi), dim=-1).reshape(*w.shape[:-1], w.shape[-1] * 2)
    sc = torch.exp2(s.view(torch.uint8).float() - 127.0)
    return (v.reshape(*v.shape[:-1], v.shape[-1] // 32, 32) * sc[..., None]).reshape(v.shape)


def qdq_fp8_ref(x: torch.Tensor) -> torch.Tensor:
    """1x32 UE8M0 / E4M3 quant-dequant along the last dim (czie model.qdq_fp8), FP32 out."""
    xf = x.float()
    xb = xf.reshape(*xf.shape[:-1], xf.shape[-1] // 32, 32)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    v = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    bits = v.view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    sc = (e << 23).view(torch.float32)
    q = (xb / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * sc).reshape(xf.shape)


def _reference(x, weights, indices, e0, w1, s1, w3, s3, w2, s2, limit, partial_fp32):
    t, d = x.shape
    y = torch.zeros(t, d, dtype=torch.float32, device=x.device)
    xq = qdq_fp8_ref(x).double()
    local = indices.long() - e0
    n_local = w1.shape[0]
    for e in range(n_local):
        rows, top = torch.where(local == e)
        if rows.numel() == 0:
            continue
        xe = xq[rows]
        g = (xe @ dequant_fp4(w1[e], s1[e]).double().T).float().to(torch.bfloat16).float()
        u = (xe @ dequant_fp4(w3[e], s3[e]).double().T).float().to(torch.bfloat16).float()
        if limit > 0:
            u = u.clamp(-limit, limit)
            g = g.clamp(max=limit)
        h = (g / (1.0 + torch.exp(-g))) * u
        h = (weights[rows, top, None].float() * h).to(torch.bfloat16)
        hq = qdq_fp8_ref(h).double()
        o = (hq @ dequant_fp4(w2[e], s2[e]).double().T).float()
        if not partial_fp32:
            o = o.to(torch.bfloat16).float()
        y[rows] += o
    return y


__all__ = [
    "DECODE_MAX_PAIRS",
    "MX_CFG",
    "dequant_fp4",
    "moe_prefill_mx",
    "moe_prefill_reference",
    "mx_bucket",
    "mx_bucket_name",
    "mx_grouped_gemm",
    "mx_w2_chunked",
    "quant_act",
    "route_device",
    "route_device_count",
    "tile_fallback",
    "w2_chunk_plan",
]
