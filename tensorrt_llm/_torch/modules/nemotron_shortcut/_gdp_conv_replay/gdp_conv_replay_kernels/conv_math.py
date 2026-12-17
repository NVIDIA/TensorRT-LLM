# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conv arithmetic shared by the separate conv (conv.py) and the fused kernel (fused.py): the 4-tap causal conv on
packed BF16 words, SiLU, and the pieces of the per-row L2 norm.

Numerics. fma.rn.f32.bf16 multiplies a BF16 tap by a BF16 input exactly and accumulates in FP32 (the same arithmetic as
"convert to FP32, then FMA" without conversion instructions). SiLU is z * rcp(1 + ex2(-z log2 e)) with the
special-function ex2.approx and rcp.approx (~2 ulp FP32) for silu="ex2rcp"; silu="tanh" (gdp_conv_replay's default) is
the single-instruction form. The norm sums squares with packed FP32 FMAs, reduces them with butterfly shuffles and
scales by rsqrt.approx(sum + EPS). The norm sees the FP32 SiLU output.
"""

from __future__ import annotations

import cutlass.cute as cute
from cutlass import Float32

from ._ptx import fma_bf16, tanh_approx

DK, DV, NU, WIDTH = 128, 64, 3, 4
C_HEAD = DV * NU + DK * NU + DK  # 704 conv channels per head: 3 V runs of 64, 3 K runs of 128, Q
EPS = 1.0e-6
LOG2E = 1.4426950408889634
SILU_MODES = ("ex2rcp", "tanh")
# The conv position of x_0 is ring_start + hist_len + CONV_POS_OFFSET (the replay cursor plus 3). A request whose
# ring_start, hist_len and ring_bank are all zero ("fresh after prefill") reads its 3 taps from conv-state rows 0..2.
# That is where the frameworks' prefill convs (vLLM's causal_conv1d_fn, TRT-LLM's Mamba prefill conv) leave the last 3
# prompt tokens' conv inputs, oldest first.
CONV_POS_OFFSET = WIDTH - 1
# The conv channel order of x (the in_proj V | K | Q block), conv_weight's rows and the conv-state rows is the op's
# householder-major order (also called update-major; the two names are synonyms throughout the package):
#   V [3, H, 64] | K [3, H, 128] | Q [H, 128]
# (channel (u H + h) 64 + d of V, 3 H 64 + (u H + h) 128 + d of K, for Householder update u and head h). Each (h, u)
# run of 64 (V) / 128 (K) channels is contiguous; a head's 3 V / K runs are H runs apart. A checkpoint that keeps
# this order needs no permutation (head_to_ckpt_perm converts head-major data). The gate logits ab are b [3, H] | a [H].


def v_run(head, update, heads):
    """First conv channel of head `head`'s V update `update` (64 channels)."""
    return (update * heads + head) * DV


def k_run(head, update, heads):
    """First conv channel of head `head`'s K update `update` (128 channels)."""
    return NU * DV * heads + (update * heads + head) * DK


def q_run(head, heads):
    """First conv channel of head `head`'s Q (128 channels)."""
    return (NU * DV + NU * DK) * heads + head * DK


def head_to_ckpt_perm(heads):
    """Index list p over the 704 H channels with x[..., c] = x_head[..., p[c]], where x_head is the same data in the
    head-major order V [H, 3, 64] | K [H, 3, 128] | Q [H, 128]. Host-side, for tests and adapters whose data is
    head-major."""
    p = []
    for u in range(NU):
        for h in range(heads):
            p += range((h * NU + u) * DV, (h * NU + u + 1) * DV)
    for u in range(NU):
        for h in range(heads):
            p += range(NU * DV * heads + (h * NU + u) * DK, NU * DV * heads + (h * NU + u + 1) * DK)
    p += range((NU * DV + NU * DK) * heads, C_HEAD * heads)
    return p


def silu_pair(y0, y1, silu):
    """SiLU of two FP32 pre-activations (one packed pair). `silu` is a compile-time string; only its branch is traced.

    "ex2rcp" (accurate) : y = z * rcp.approx(1 + ex2.approx(-z log2 e))   2 special-function ops / channel (ex2, rcp)
                        relative error ~2 ulp FP32 for z >~ -87; below that the ftz reciprocal flushes to 0, so
                        y = -0, far below FP16 / BF16 range (z -> -inf: rcp(+inf) = 0).
    "tanh"   (op default) : h = z / 2;  y = fma(h, tanh.approx(h), h)     1 special-function op / channel (tanh)
                        = z * 0.5 (1 + tanh(z/2)), the same function; only the sigmoid approximation differs.
                        Accurate for typical activations (z >~ -4: within about 1 FP16 ulp of ex2rcp), but
                        1 + tanh(h) cancels for z << 0: the absolute error stays ~|h| 2^-11 while |y| ~ |z| e^z, so
                        the relative error grows without bound in the negative tail (|y| tiny there). Not
                        byte-identical to "ex2rcp"."""
    if silu == "tanh":
        h0, h1 = cute.arch.mul_packed_f32x2((y0, y1), (Float32(0.5), Float32(0.5)))
        t0 = tanh_approx(h0)
        t1 = tanh_approx(h1)
        return cute.arch.fma_packed_f32x2((h0, h1), (t0, t1), (h0, h1))
    zl0, zl1 = cute.arch.mul_packed_f32x2((y0, y1), (Float32(-LOG2E), Float32(-LOG2E)))
    e0 = cute.math.exp2(zl0, fastmath=True)  # pyrefly: ignore[missing-attribute]
    e1 = cute.math.exp2(zl1, fastmath=True)  # pyrefly: ignore[missing-attribute]
    d0, d1 = cute.arch.add_packed_f32x2((e0, e1), (Float32(1.0), Float32(1.0)))
    r0 = cute.math.rcp(d0, approx=True, ftz=True)  # pyrefly: ignore[missing-attribute]
    r1 = cute.math.rcp(d1, approx=True, ftz=True)  # pyrefly: ignore[missing-attribute]
    return cute.arch.mul_packed_f32x2((y0, y1), (r0, r1))


def conv_taps(weights, window, token, num_channels, tap_major=1):
    """The conv of one token for num_channels channels (FP32, before SiLU). weights holds each channel's 4 BF16 taps in
    two words (channel c: weights[2c], weights[2c + 1]); window row token + j holds channel c in half c % 2 of word
    c // 2 (rows 0..2 are the conv state, row 3 + t is token t). tap_major = G > 1: the same FMAs (each channel's chain
    in tap order, so the same outputs) emitted tap by tap across groups of G channels instead of channel by channel, so
    G chains reach ptxas interleaved (its -O3 schedule otherwise keeps the chains one after another)."""
    g = max(1, min(int(tap_major), num_channels))
    y = [Float32(0.0)] * num_channels
    for c0 in range(0, num_channels, g):
        for j in range(WIDTH):
            for c in range(c0, min(c0 + g, num_channels)):
                y[c] = fma_bf16(
                    weights[2 * c + j // 2], j % 2, window[token + j][c // 2], c % 2, y[c]
                )
    return y


def silu_inplace(y, silu):
    """SiLU on every pair (y[2i], y[2i + 1]) of an even-length list, in place; returns y."""
    for c in range(0, len(y), 2):
        y[c], y[c + 1] = silu_pair(y[c], y[c + 1], silu)
    return y


def conv_silu(weights, window, token0, num_tokens, num_channels, silu="ex2rcp"):
    """SiLU(conv) of tokens token0 .. token0 + num_tokens - 1, num_channels channels each: a list of num_tokens
    lists."""
    return [
        silu_inplace(conv_taps(weights, window, token0 + tt, num_channels), silu)
        for tt in range(num_tokens)
    ]


def sum_squares(ys, num_channels):
    """Per token, the sum of squares of the first num_channels outputs (packed FMAs, two partial sums added last)."""
    sum_sq = []
    for y in ys:
        p0, p1 = cute.arch.mul_packed_f32x2((y[0], y[1]), (y[0], y[1]))
        for c in range(2, num_channels, 2):
            p0, p1 = cute.arch.fma_packed_f32x2((y[c], y[c + 1]), (y[c], y[c + 1]), (p0, p1))
        sum_sq.append(p0 + p1)
    return sum_sq


def butterfly_sums(sum_sq, offsets):
    """Butterfly-shuffle reduction of each token's partial sum over the lanes that share a norm row, the tokens'
    shuffles interleaved per offset; in place, returns sum_sq."""
    for offset in offsets:
        for tt in range(len(sum_sq)):
            sum_sq[tt] = sum_sq[tt] + cute.arch.shuffle_sync_bfly(sum_sq[tt], offset)
    return sum_sq


def l2norm_scale(total, qk_scale):
    """rsqrt.approx(sum of squares + EPS) * qk_scale (1 for K rows, the attention scale for Q rows)."""
    return cute.math.rsqrt(total + Float32(EPS), approx=True, ftz=True) * qk_scale
