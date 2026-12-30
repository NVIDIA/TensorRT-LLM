# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This rank's piece of the shared expert at 1..128 rows: three small PDL-chained Triton launches on the piece's FP8
weights with per-row 1x128 power-of-two scales (the layout ``moe_weights.load_shared_expert`` prepares).

Port of the decode shared-expert MLP of this model's earlier sm_120 implementation (its low-M FP8 block-scale MLP).
Changed for this target's weight layout: the weight scales are per row and 128 columns (the earlier one read 128x128
blocks), and every rank runs its whole zero-padded piece (the earlier one split a shared 1152-column shard between two
ranks by a device-side 128-block range).

Math (the SM120 FP8 block-scale shared-expert chain, in another summation order):
* x is quantized per token and 128-column group as per_token_quant_and_transform does (UE8M0 scale =
  2^ceil(log2(amax/448)));
* gate/up: per 128-K block an fp32 tensor-core sum of exact e4m3 x e4m3 products, times the two power-of-two scales
  (exact), summed over blocks in fp32 and rounded to bf16 like the GEMM output;
* SwiGLU as silu_and_mul (gate upper clamp, symmetric up clamp), rounded to bf16; then the same per-token 1x128
  requantization;
* down: per 128-K block, an fp32 tensor-core sum of exact e4m3 x e4m3 products, scaled by both scales, summed in
  fp32 and rounded to bf16.

Tokens are the MMA N dimension, padded to a token tile TM (the next power of two >= M, at least 16): one compiled
variant per tile. Small CTAs (no large shared-memory footprint) so they co-reside with the routed experts' persistent
kernel on the main stream. Above 16 rows the gate | up launch splits K four ways over CTAs of 32 weight rows (four
times the CTAs of the unsplit launch); the last CTA of each tile sums the fp32 partials in index order and rounds once
to bf16, as the unsplit launch rounds its sum.
"""

import torch
import triton  # type: ignore[import]
import triton.language as tl  # type: ignore[import]

MAX_TOKENS = 128
_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
_FP8_MIN = -_FP8_MAX

# Launch configuration per token tile TM (gate/up BN, SUB, SPLIT, warps, stages, down BN, warps, stages), measured on
# the whole MoE layer (routed experts on the main stream, this MLP beside them, its weights prefetched into L2):
# 1..16 rows unsplit, above split four ways.
_CFG = {
    16: (16, 2, 1, 4, 3, 64, 4, 2),
    32: (32, 2, 4, 4, 3, 64, 4, 2),
    64: (32, 2, 4, 4, 3, 64, 4, 2),
    128: (32, 2, 4, 4, 3, 64, 4, 2),
}
COUNTER_WORDS = (
    128  # one per gate/up tile of a split launch (2P / BN <= 128), zero between launches
)


def _tm(m: int) -> int:
    return max(16, 1 << (m - 1).bit_length())


@triton.jit
def _accumulate(acc, dot, sw, sx):
    """Accumulate a K128 E4M3 dot product with independent powers of two."""
    # The FP32 exponent field also encodes the UE8M0 floor as zero.
    # The two biases cancel when we split the sum between two normal factors.
    ew = sw.to(tl.int32, bitcast=True) >> 23
    ex = sx.to(tl.int32, bitcast=True) >> 23
    # The smallest nonzero E4M3 product is 2**-18. Any exponent above 147 already overflows it.
    biased = tl.minimum(ew[:, None] + ex[None, :], 254 + 147)
    half = biased >> 1
    a = (half << 23).to(tl.float32, bitcast=True)
    b = ((biased - half) << 23).to(tl.float32, bitcast=True)
    return _scaled_fma(dot * a, b, acc)


@triton.jit
def _scaled_fma(partial, scale, acc):
    return tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;",
        constraints="=f,f,f,f",
        args=[partial, scale, acc],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _quant_rows_128(v, fp8_max, fp8_min):
    """v: [R, 128] fp32. Returns the e4m3 values and the UE8M0 scale per row, as
    _per_token_quant_and_transform_kernel computes them."""
    amax = tl.maximum(tl.max(tl.abs(v), axis=1), 1e-10)
    s = amax / fp8_max
    s = tl.exp2(tl.ceil(tl.log2(tl.abs(s))))
    q = tl.clamp(v / s[:, None], fp8_min, fp8_max).to(tl.float8e4nv)
    return q, s


@triton.jit(do_not_specialize=["M"])
def _xq_kernel(
    x_ptr,
    xq_ptr,
    xs_ptr,
    M,
    stride_xm,
    fp8_max,
    fp8_min,
    K: tl.constexpr,
    TM: tl.constexpr,
):
    """x [M, K] bf16 -> e4m3 xq [TM, K] (rows >= M zero) and fp32 xs [TM, K/128], per token and 128-column group as
    per_token_quant_and_transform."""
    kb = tl.program_id(0)
    tl.extra.cuda.gdc_launch_dependents()
    offs_m = tl.arange(0, TM)
    offs_k = tl.arange(0, 128)
    msk = offs_m[:, None] < M
    v = tl.load(
        x_ptr + offs_m[:, None] * stride_xm + kb * 128 + offs_k[None, :], mask=msk, other=0.0
    ).to(tl.float32)
    q, s = _quant_rows_128(v, fp8_max, fp8_min)
    tl.store(xq_ptr + offs_m[:, None] * K + kb * 128 + offs_k[None, :], q)
    tl.store(xs_ptr + offs_m * (K // 128) + kb, s)


@triton.jit(do_not_specialize=["M"])
def _gate_up_kernel(
    xq_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    g_ptr,
    p_ptr,
    c_ptr,
    M,
    stride_wn,
    stride_wsn,
    stride_gm,
    K: tl.constexpr,
    TM: tl.constexpr,
    BN: tl.constexpr,
    SUB: tl.constexpr,
    SPLIT: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """g [M, 2P] bf16 = x @ w13^T (w13 [2P, K]): grid (2P / BN, SPLIT), CTA (n, s) sums the k-blocks of split s for
    weight rows n * BN .. n * BN + BN - 1. SPLIT == 1 stores bf16 g. Otherwise every CTA stores its fp32 partial
    (p [SPLIT, TM, 2P]) and bumps its tile's int32 counter once (acq_rel, gpu scope); the CTA that sees the last
    arrival sums the SPLIT partials in index order, stores bf16 g and resets the counter."""
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    tl.extra.cuda.gdc_launch_dependents()
    offs_n = pid * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, 128)
    offs_m = tl.arange(0, TM)
    w_ptrs = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn + offs_k[None, :]
    q_ptrs = xq_ptr + offs_m[None, :] * K + offs_k[:, None]  # [128, TM]
    acc = tl.zeros([BN, TM], dtype=tl.float32)
    KB: tl.constexpr = K // 128 // SPLIT
    tl.extra.cuda.gdc_wait()
    for k0 in tl.range(pid_k * KB, pid_k * KB + KB, SUB, num_stages=NUM_STAGES):
        for u in tl.static_range(SUB):
            kb = k0 + u
            w = tl.load(w_ptrs + kb * 128)
            q = tl.load(q_ptrs + kb * 128)
            xs = tl.load(xs_ptr + offs_m * (K // 128) + kb)
            sw = tl.load(ws_ptr + offs_n * stride_wsn + kb)
            p = tl.dot(w, q)
            acc = _accumulate(acc, p, sw, xs)
    g_ptrs = g_ptr + offs_m[None, :] * stride_gm + offs_n[:, None]
    gmask = offs_m[None, :] < M
    if SPLIT == 1:
        tl.store(g_ptrs, acc.to(tl.bfloat16), mask=gmask)
    else:
        N2 = tl.num_programs(0) * BN
        pp = p_ptr + offs_m[None, :] * N2 + offs_n[:, None]
        tl.store(pp + pid_k * TM * N2, acc, mask=gmask)
        tl.debug_barrier()
        old = tl.atomic_add(c_ptr + pid, 1, sem="acq_rel", scope="gpu")
        if old == SPLIT - 1:
            tot = tl.load(pp, mask=gmask, other=0.0, cache_modifier=".cg")
            for i in tl.static_range(1, SPLIT):
                partial = tl.load(pp + i * TM * N2, mask=gmask, other=0.0, cache_modifier=".cg")
                tot = tl.inline_asm_elementwise(
                    "add.rn.f32 $0, $1, $2;",
                    constraints="=f,f,f",
                    args=[tot, partial],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
            tl.store(g_ptrs, tot.to(tl.bfloat16), mask=gmask)
            tl.store(c_ptr + pid, 0)


@triton.jit(do_not_specialize=["M"])
def _down_kernel(
    g_ptr,
    w_ptr,
    ws_ptr,
    out_ptr,
    M,
    stride_gm,
    stride_wn,
    stride_wsn,
    stride_om,
    fp8_max,
    fp8_min,
    INTER: tl.constexpr,
    TM: tl.constexpr,
    BN: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    LIMIT: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """out [M, H] bf16 = requant(swiglu(g)) @ w2^T, SwiGLU + requantization per 128-column block of the piece while
    streaming w2 [H, P]."""
    pid = tl.program_id(0)
    n0 = pid * BN
    offs_n = n0 + tl.arange(0, BN)
    offs_k = tl.arange(0, 128)
    offs_m = tl.arange(0, TM)
    w_ptrs = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn + offs_k[None, :]
    g_ptrs = g_ptr + offs_m[:, None] * stride_gm + offs_k[None, :]
    gmask = offs_m[:, None] < M
    acc = tl.zeros([BN, TM], dtype=tl.float32)
    tl.extra.cuda.gdc_wait()
    for kb in tl.range(0, INTER // 128, num_stages=NUM_STAGES):
        w = tl.load(w_ptrs + kb * 128)
        a = tl.load(g_ptrs + kb * 128, mask=gmask, other=0.0).to(tl.float32)
        b = tl.load(g_ptrs + INTER + kb * 128, mask=gmask, other=0.0).to(tl.float32)
        if HAS_LIMIT:
            a = tl.minimum(a, LIMIT)
            b = tl.clamp(b, -LIMIT, LIMIT)
        hv = (a * tl.sigmoid(1.0 * a) * (b + 0.0)).to(tl.bfloat16).to(tl.float32)
        q, s = _quant_rows_128(hv, fp8_max, fp8_min)
        sw = tl.load(ws_ptr + offs_n * stride_wsn + kb)
        p = tl.dot(w, tl.trans(q))
        # A bounded SwiGLU gives a scale <= 2**100. The K128 dot is below
        # 2**25 and the activation quantizer floors its peak at 1e-10, so
        # scaling the dot first cannot overflow or flush a nonzero partial.
        if HAS_LIMIT and 0.0 < LIMIT and LIMIT <= 18014398509481984.0:
            acc = _scaled_fma(p * s[None, :], sw[:, None], acc)
        else:
            acc = _accumulate(acc, p, sw, s)
    tl.store(
        out_ptr + offs_m[None, :] * stride_om + offs_n[:, None],
        acc.to(tl.bfloat16),
        mask=offs_m[None, :] < M,
    )


def shapes_fit(m: int, hidden: int, inter: int) -> bool:
    """Whether the launch configuration of `m` rows covers a piece of `inter` columns on `hidden` exactly: the gate |
    up K loop's whole SPLIT x SUB unrolled steps of 128 columns, whole BN tiles of the 2P gate | up rows and of the
    H down rows, whole 128-column blocks of the piece, and one counter per split tile."""
    gu_bn, gu_sub, split, _, _, dn_bn, _, _ = _CFG[_tm(m)]
    return (
        hidden % (128 * split * gu_sub) == 0
        and inter % 128 == 0
        and (2 * inter) % gu_bn == 0
        and hidden % dn_bn == 0
        and (split == 1 or 2 * inter // gu_bn <= COUNTER_WORDS)
    )


def shared_decode_mlp(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    swiglu_limit: float,
    counters: torch.Tensor,
) -> torch.Tensor:
    """x [M, H] bf16 (M <= MAX_TOKENS) -> bf16 [M, H]. w13 [2P, H] e4m3 (gate rows then up rows), s13 fp32
    [2P, H/128]; w2 [H, P] e4m3, s2 fp32 [H, P/128] (per-row power-of-two scales); counters int32
    [>= COUNTER_WORDS] zeros (a split gate/up launch's tile counters, reset in-kernel). Three launches, PDL-chained."""
    m, k = x.shape
    two_i = w13.shape[0]
    i = two_i // 2
    n = w2.shape[0]
    has_limit = swiglu_limit > 0.0
    tm = _tm(m)
    gu_bn, gu_sub, split, gu_warps, gu_stages, dn_bn, dn_warps, dn_stages = _CFG[tm]
    assert split == 1 or two_i // gu_bn <= COUNTER_WORDS
    xq = torch.empty((tm, k), dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty((tm, k // 128), dtype=torch.float32, device=x.device)
    g = torch.empty((m, two_i), dtype=torch.bfloat16, device=x.device)
    part = torch.empty(
        (split, tm, two_i) if split > 1 else (1,), dtype=torch.float32, device=x.device
    )
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _xq_kernel[(k // 128,)](x, xq, xs, m, x.stride(0), _FP8_MAX, _FP8_MIN, K=k, TM=tm, num_warps=4)
    _gate_up_kernel[(two_i // gu_bn, split)](
        xq, xs, w13, s13, g, part, counters, m, w13.stride(0), s13.stride(0), g.stride(0),
        K=k, TM=tm, BN=gu_bn, SUB=gu_sub, SPLIT=split, NUM_STAGES=gu_stages, num_warps=gu_warps, launch_pdl=True,
    )  # fmt: skip
    _down_kernel[(n // dn_bn,)](
        g, w2, s2, out, m, g.stride(0), w2.stride(0), s2.stride(0), out.stride(0), _FP8_MAX, _FP8_MIN,
        INTER=i, TM=tm, BN=dn_bn, HAS_LIMIT=has_limit, LIMIT=float(swiglu_limit) if has_limit else 0.0,
        NUM_STAGES=dn_stages, num_warps=dn_warps, launch_pdl=True,
    )  # fmt: skip
    return out
