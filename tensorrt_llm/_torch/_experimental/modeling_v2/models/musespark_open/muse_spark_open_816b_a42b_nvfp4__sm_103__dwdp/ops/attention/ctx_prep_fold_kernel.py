"""One launch for a context call's pre-attention chain -- the catalog ``preattn_prep``
(weightless Q / K RMSNorm, query pre-scale, GPT-J RoPE, BF16) and the context preprocess's work the FMHA reads
(``thop.trtllm_gen_context_preprocess`` on an FP8 paged cache with FP8 context FMHA: Q e4m3 into the workspace Q buffer,
K / V e4m3 into the paged cache at past_len + t, the cumulative Q / KV lengths, the FMHA scale words, the tile counter).

Per element the arithmetic is the catalog kernel's (its helpers are imported, the same [rows, a, b, c, i, j, k] split
and order), then the preprocess's store: ``store_8bits_vec`` at BF16 x FP8 = e4m3_rn_satfinite(bf16(x * bf16(scale))),
scale = kv_scale_orig_quant[0] (1 when absent). K / V land where ``KVBlockArray`` puts them: token index
past_len + t (past_len = kv_len - q_len of the row's request) modulo ``cyc`` (the cyclic length the preprocess builds:
the call's cyclic window; the caller passes it), block table column index // 32, slot index % 32.

Program (0, 0) also writes the workspace words the FMHA reads: cu_q / cu_kv (exclusive prefix sums of the context / KV
lengths, B + 1 entries), bmm1 = [sq * sk * host, (sq * sk * host) * log2e], bmm2 = [1 * sv] (s = kv_scale_quant_orig[0]
or 1), tile counter 0."""

from __future__ import annotations

import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
    _normalize,
    _rotate,
    _rsqrt_approx_ftz,
)

try:
    from triton.language.extra import libdevice
except ImportError:  # the pre-3.2 layout
    from triton.language.extra.cuda import libdevice

LOG2E = 1.4426950408889634


@triton.jit
def _e4m3x2(lo, hi):
    """cvt.rn.satfinite.e4m3x2.f32 of (lo, hi): a 16-bit word, lo in the low byte."""
    return tl.inline_asm_elementwise(
        "{ .reg .b16 r; cvt.rn.satfinite.e4m3x2.f32 r, $2, $1; cvt.u32.u16 $0, r; }",
        "=r,r,r",
        [lo, hi],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _st(x, s, HAS_SCALE: tl.constexpr):
    """The BF16 value the preprocess quantizes: bf16(x) (the prep's store), times bf16(scale) rounded to BF16."""
    y = x.to(tl.bfloat16).to(tl.float32)
    if HAS_SCALE:
        y = (y * s).to(tl.bfloat16).to(tl.float32)
    return y


@triton.jit(do_not_specialize=["rows", "batch", "cyc"])
def _ctx_prep_fold_kernel(
    qkv_ptr,
    q8_ptr,
    pool_ptr,
    cos_sin_ptr,
    positions_ptr,
    ctx_lens_ptr,
    kv_lens_ptr,
    table_ptr,
    scale_oq_ptr,
    scale_qo_ptr,
    cu_q_ptr,
    cu_kv_ptr,
    bmm1_ptr,
    bmm2_ptr,
    tile_ptr,
    rows,
    batch,
    cyc,
    qkv_stride,
    table_stride_b,
    table_stride_kv,
    eps,
    q_scale,
    bmm1_host,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_DQ: tl.constexpr,
    WRITE_META: tl.constexpr,
    BLOCK: tl.constexpr,
    BB: tl.constexpr,
):
    D: tl.constexpr = 64
    HALF: tl.constexpr = 32
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < rows
    head = tl.program_id(1)
    is_q = head < NUM_Q_HEADS
    kv_head = head - NUM_Q_HEADS
    if HAS_SCALE:
        s_oq = tl.load(scale_oq_ptr).to(tl.bfloat16).to(tl.float32)
    else:
        s_oq = 1.0

    if WRITE_META:
        if (tl.program_id(0) == 0) & (head == 0):
            b = tl.arange(0, BB)
            inb = b < batch
            ql = tl.load(ctx_lens_ptr + b, mask=inb, other=0)
            kl = tl.load(kv_lens_ptr + b, mask=inb, other=0)
            tl.store(cu_q_ptr + b + 1, tl.cumsum(ql, 0), mask=inb)
            tl.store(cu_kv_ptr + b + 1, tl.cumsum(kl, 0), mask=inb)
            tl.store(cu_q_ptr + b, tl.zeros_like(ql), mask=b == 0)
            tl.store(cu_kv_ptr + b, tl.zeros_like(kl), mask=b == 0)
            if HAS_DQ:
                sq = tl.load(scale_qo_ptr)
            else:
                sq = 1.0
            one = tl.full((1,), 1.0, tl.float32)
            b0 = (sq * sq) * bmm1_host * one
            o1 = tl.arange(0, 1)
            tl.store(bmm1_ptr + o1, b0)
            tl.store(bmm1_ptr + 1 + o1, b0 * 1.4426950408889634)
            tl.store(bmm2_ptr + o1, 1.0 * sq * one)
            tl.store(tile_ptr + o1, tl.zeros((1,), tl.int32))

    row64 = row.to(tl.int64)
    in_row = qkv_ptr + row64 * qkv_stride
    d = tl.arange(0, D)[None, :]
    valid2 = valid[:, None]
    in_off = tl.where(is_q, head * 2 * D, 2 * NUM_Q_HEADS * D + kv_head * D)
    scale = tl.where(is_q, q_scale, 1.0)

    x = tl.load(in_row[:, None] + in_off + d, mask=valid2, other=0.0)
    x = tl.reshape(x, (BLOCK, 2, 2, 2, 2, 2, 2))
    ev, od = tl.split(x)
    e0, e1 = tl.split(ev)
    o0, o1_ = tl.split(od)
    x0, x4 = tl.split(e0)
    x2, x6 = tl.split(e1)
    x1, x5 = tl.split(o0)
    x3, x7 = tl.split(o1_)
    x0 = x0.to(tl.float32)
    x1 = x1.to(tl.float32)
    x2 = x2.to(tl.float32)
    x3 = x3.to(tl.float32)
    x4 = x4.to(tl.float32)
    x5 = x5.to(tl.float32)
    x6 = x6.to(tl.float32)
    x7 = x7.to(tl.float32)
    s = libdevice.add_rn(x0 * x0, x1 * x1)
    s = libdevice.add_rn(s, x2 * x2)
    s = libdevice.add_rn(s, x3 * x3)
    s = libdevice.add_rn(s, x4 * x4)
    s = libdevice.add_rn(s, x5 * x5)
    s = libdevice.add_rn(s, x6 * x6)
    s = libdevice.add_rn(s, x7 * x7)
    total = tl.sum(tl.sum(tl.sum(s, axis=3), axis=2), axis=1)
    inverse_rms = _rsqrt_approx_ftz(total / 64.0 + eps)[:, None, None, None]
    y0 = _normalize(x0, inverse_rms, scale)
    y1 = _normalize(x1, inverse_rms, scale)
    y2 = _normalize(x2, inverse_rms, scale)
    y3 = _normalize(x3, inverse_rms, scale)
    y4 = _normalize(x4, inverse_rms, scale)
    y5 = _normalize(x5, inverse_rms, scale)
    y6 = _normalize(x6, inverse_rms, scale)
    y7 = _normalize(x7, inverse_rms, scale)
    if APPLY_ROPE:
        position = tl.load(positions_ptr + row64, mask=valid, other=0).to(tl.int64)
        table = cos_sin_ptr + position[:, None] * D + tl.arange(0, HALF)[None, :]
        cos = tl.reshape(tl.load(table, mask=valid2, other=0.0), (BLOCK, 2, 2, 2, 2, 2))
        sin = tl.reshape(tl.load(table + HALF, mask=valid2, other=0.0), (BLOCK, 2, 2, 2, 2, 2))
        ce, co = tl.split(cos)
        c0, c2 = tl.split(ce)
        c1, c3 = tl.split(co)
        se, so = tl.split(sin)
        s0, s2 = tl.split(se)
        s1, s3 = tl.split(so)
        y0, y1 = _rotate(y0, y1, c0, s0)
        y2, y3 = _rotate(y2, y3, c1, s1)
        y4, y5 = _rotate(y4, y5, c2, s2)
        y6, y7 = _rotate(y6, y7, c3, s3)
    w01 = _e4m3x2(_st(y0, s_oq, HAS_SCALE), _st(y1, s_oq, HAS_SCALE))
    w23 = _e4m3x2(_st(y2, s_oq, HAS_SCALE), _st(y3, s_oq, HAS_SCALE))
    w45 = _e4m3x2(_st(y4, s_oq, HAS_SCALE), _st(y5, s_oq, HAS_SCALE))
    w67 = _e4m3x2(_st(y6, s_oq, HAS_SCALE), _st(y7, s_oq, HAS_SCALE))
    lo = (w01 & 0xFFFF) | ((w23 & 0xFFFF) << 16)
    hi = (w45 & 0xFFFF) | ((w67 & 0xFFFF) << 16)
    words = tl.reshape(tl.join(lo, hi), (BLOCK, 16))  # [row, lane * 2 + {0: elements 0-3, 1: 4-7}]
    dw = tl.arange(0, 16)[None, :]
    if is_q:
        dst = q8_ptr.to(tl.pointer_type(tl.int32)) + (row64[:, None] * NUM_Q_HEADS + head) * 16 + dw
        tl.store(dst, words, mask=valid2)
    else:
        # the row's request (exclusive prefix sums of the context lengths) and its KV token index past_len + t
        b = tl.arange(0, BB)
        inb = b < batch
        ql = tl.load(ctx_lens_ptr + b, mask=inb, other=0)
        kl = tl.load(kv_lens_ptr + b, mask=inb, other=0)
        incl = tl.cumsum(ql, 0)
        excl = incl - ql
        req = tl.sum(((incl[None, :] <= row[:, None]) & inb[None, :]).to(tl.int32), axis=1)
        hit = b[None, :] == req[:, None]
        start = tl.sum(tl.where(hit, excl[None, :], 0), axis=1)
        past = tl.sum(tl.where(hit, (kl - ql)[None, :], 0), axis=1)
        kvidx = (past + row - start) % cyc
        req64 = req.to(tl.int64)
        page = (kvidx // PAGE).to(tl.int64)
        slot = (kvidx % PAGE).to(tl.int64)
        kvalid = valid & (req < batch)
        kblk = tl.load(table_ptr + req64 * table_stride_b + page, mask=kvalid, other=0).to(tl.int64)
        vblk = tl.load(
            table_ptr + req64 * table_stride_b + table_stride_kv + page, mask=kvalid, other=0
        ).to(tl.int64)
        kdst = (
            pool_ptr.to(tl.pointer_type(tl.int32))
            + ((kblk * NUM_KV_HEADS + kv_head) * PAGE + slot) * 16
        )
        tl.store(kdst[:, None] + dw, words, mask=kvalid[:, None])
        v_in = 2 * NUM_Q_HEADS * D + NUM_KV_HEADS * D + kv_head * D
        v = tl.load(in_row[:, None] + v_in + d, mask=valid2, other=0.0).to(tl.float32)
        if HAS_SCALE:
            v = (v * s_oq).to(tl.bfloat16).to(tl.float32)
        v = tl.reshape(v, (BLOCK, 32, 2))
        va, vb = tl.split(v)
        vw = _e4m3x2(va, vb)  # [row, 32] 16-bit words in element order
        vw = tl.reshape(vw, (BLOCK, 16, 2))
        v0, v1 = tl.split(vw)
        vwords = (v0 & 0xFFFF) | ((v1 & 0xFFFF) << 16)
        vdst = (
            pool_ptr.to(tl.pointer_type(tl.int32))
            + ((vblk * NUM_KV_HEADS + kv_head) * PAGE + slot) * 16
        )
        tl.store(vdst[:, None] + dw, vwords, mask=kvalid[:, None])


def ctx_prep_fold(
    qkv,
    cos_sin,
    positions,
    ctx_lens,
    kv_lens,
    batch,
    block_tables,
    pool,
    q8,
    num_q_heads,
    num_kv_heads,
    eps,
    q_scale,
    cyc,
    scale_orig_quant=None,
    scale_quant_orig=None,
    meta=None,
    bmm1_host=1.0,
    block=32,
    warps=4,
):
    """qkv [rows, 2 (Hq + Hkv) 64] BF16 raw projection (the prep's input); cos_sin the fp32 [P, 2, 32] table or None;
    positions int [rows] (RoPE); ctx_lens / kv_lens int32 [>= batch]; block_tables [batch, 2, W] int32 (unit last
    stride); pool [blocks, Hkv, 32, 64] 1-byte (written in place); q8 [rows, Hq, 64] 1-byte (written); cyc the KV token
    index modulus; meta None or (cu_q, cu_kv, bmm1, bmm2, tile) int32 / fp32 / uint32 workspace views (written)."""
    rows = qkv.shape[0]
    assert block_tables.stride(-1) == 1 and qkv.stride(-1) == 1
    has_scale = scale_orig_quant is not None
    write_meta = meta is not None
    cu_q, cu_kv, b1, b2, tile = meta if write_meta else (ctx_lens,) * 5
    _ctx_prep_fold_kernel[(triton.cdiv(rows, block), num_q_heads + num_kv_heads)](
        qkv,
        q8,
        pool,
        cos_sin if cos_sin is not None else qkv,
        positions if positions is not None else ctx_lens,
        ctx_lens,
        kv_lens,
        block_tables,
        scale_orig_quant if has_scale else qkv,
        scale_quant_orig if scale_quant_orig is not None else qkv,
        cu_q,
        cu_kv,
        b1,
        b2,
        tile,
        rows,
        batch,
        cyc,
        qkv.stride(0),
        block_tables.stride(0),
        block_tables.stride(1),
        eps,
        q_scale,
        bmm1_host,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        PAGE=32,
        APPLY_ROPE=cos_sin is not None,
        HAS_SCALE=has_scale,
        HAS_DQ=scale_quant_orig is not None,
        WRITE_META=write_meta,
        BLOCK=block,
        BB=max(16, triton.next_power_of_2(batch + 1)),
        num_warps=warps,
    )
