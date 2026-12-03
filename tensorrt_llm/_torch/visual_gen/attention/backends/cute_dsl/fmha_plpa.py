# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""NVFP4 attention with exact keys: producer and launcher of the CuTe DSL kernel.

`plpa_quantize` turns BF16 (B, S, H, D) queries, keys and values into NVFP4 operands plus
the per-row and per-key terms of the kernel's score. `plpa_pack` lays them out the way the
kernel reads them. `cute_dsl_fmha_plpa_fwd` compiles the kernel once per configuration and
launches it.

In the paired variant every operand is two NVFP4 blocks side by side along the contracted
dimension and one product of twice the width computes x0 * y0 + x1 * y1:

    left operands (Q, P):   x0 = NVFP4(3/4 x),  x1 = NVFP4(x - x0)
    right operands (K, V):  y0 = NVFP4(y),      y1 = NVFP4(y + g (y - y0))

with g = 3 for V and g = 2.75 for K.
"""

import math
from dataclasses import dataclass, replace
from typing import Any, Callable, NamedTuple

import torch
import torch.nn.functional as F

from tensorrt_llm.logger import logger

from .fmha import _check_cute_runtime_available, _cute_dsl_import_error, _get_gpu_arch

if _cute_dsl_import_error is None:
    import cutlass
    from cuda.bindings import driver as cuda_driver
    from cutlass import cute
    from cutlass.cute import typing as cute_typing
    from cutlass.cute.runtime import from_dlpack

    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.attention import (
        fmha_plpa_prepare,
    )
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.attention.fmha_plpa import (
        BlackwellPlpaAttentionForward,
    )
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.attention.fmha_plpa_v2 import (
        BlackwellPlpaAttentionForwardV2,
    )
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.attention.fmha_plpa_v3 import (
        PACKED_KV_SLOT,
        PACKED_QUERY_ROWS_PER_HEAD,
        PARTIAL_ROW_PITCH,
        BlackwellPlpaAttentionForwardV3,
        launch_merge_tail,
        launch_pack_kv,
        launch_pack_query_tail,
        tail_config,
    )

    if fmha_plpa_prepare.PACKED_KV_SLOT != PACKED_KV_SLOT:
        raise ImportError("The PLPA preparation and attention kernels disagree on the K/V slot.")

TILE = 128
HEAD_DIM = 128
SF_VEC = 16
# Stored scale factor = true scale factor * SF_UNIT: a block of magnitude 1 uses the top of
# the E4M3 range (448) and of the E2M1 range (6).
SF_UNIT = 2688.0
# Row width of the original K and V rows the kernel gathers: 8 unused columns keep rows that
# threads of a warp read together on different shared-memory banks.
ORIG_PITCH = 136
# Paired variant: share of a left operand carried by its first block.
PAIR_FIRST_SHARE = 0.75
# Paired variant: the right operand's second block is y + gain * (y - y0), with y0 the first
# block. With PAIR_EXACT_GAIN the product x0 * y0 + x1 * y1 holds none of the first block's
# rounding error at first order.
PAIR_EXACT_GAIN = PAIR_FIRST_SHARE / (1 - PAIR_FIRST_SHARE)
# The gain of the keys' second block. Below PAIR_EXACT_GAIN a little of the first block's
# rounding error stays in the score, and the second block spans a smaller range, so its own
# rounding error is smaller; the error of the attention output is lowest near this value.
PAIR_KEY_GAIN = 2.75
# Paired variant: right operands are packed at 1 / PAIR_HEADROOM of full scale so that their
# second block, which adds the first block's rounding error times its gain, stays inside the
# NVFP4 range.
PAIR_HEADROOM = 2.0
# FP8 PV: V is stored as E4M3 of v / v_scale * V8_SCALE (the top of the E4M3 range).
V8_SCALE = 448.0
# Key bias in the values: the queries are centered with this share of the mean query of their
# KV head's group of query heads.
GROUP_CENTER_SHARE = 0.75
# Key bias in the values: the share shrinks per KV head until the bias of its keys spans at most
# this much, so that the first E4M3 digit of V8_SCALE times every key's weight factor is a
# normal number.
KEY_BIAS_SPAN = math.log(V8_SCALE / 2.0**-6)
# Key bias in the values: every 16-element block of a key codeword takes the stored scale, out
# of its largest magnitude times these factors, that rounds the block with the least squared
# error.
KEY_SCALE_FITS = (1.0, 0.875, 0.9375, 1.0625, 1.125)
# Balanced operands: adjacent channel pairs of Q and K are transformed by a symmetric 2 x 2
# matrix and its inverse, estimated per KV head from up to BALANCE_TOKENS equally spaced rows
# with BALANCE_RIDGE of the mean variance added to each covariance, so that both operands of
# the pair have the same spread; the dot product is unchanged.
BALANCE_TOKENS = 64
BALANCE_RIDGE = 0.04
# Balanced operands: after the Hadamard transform, channel c of the packed row is channel
# (c % 16) * 8 + c // 16 of the rotated row (for Q and K alike), so that a 16-element block
# takes one channel out of every eight.
BALANCE_ORDER = tuple((c % 16) * 8 + c // 16 for c in range(128))
# Balanced operands: every 16-element block of both query codewords takes the stored scale,
# out of its largest magnitude times these factors, that rounds the block with the least
# squared error.
QUERY_SCALE_FITS = (0.9375, 1.0625)
# Balanced operands: the query statistics (center and largest magnitude) come from every
# ceil(S_q / QUERY_SAMPLES)-th query.
QUERY_SAMPLES = 512
# Tiles of 128 query rows per CTA from which the queries are packed with the rotation on the
# tensor cores (PlpaPrepareQueriesMMA).
QUERY_PACK_MIN_TILES = 16
# Third version on sm_103: query heads x queries x keys (per batch element) from which the
# kernel with the 96-channel score product is the faster one (measured on B300).
WIDE_QK_ARCH = "sm_103a"
WIDE_QK_MIN_WORK = 1.5e9
# Key bias in the values: rows behind the value channels of a key tile; the first two hold the
# two E4M3 digits of V8_SCALE times the key's weight factor, the others are zero.
SUM_ROWS = 16
# Bias through the tensor core: width of the BF16 product that adds it to the scores, and
# the bias of the keys that pad the last tile (finite, so that its products stay defined).
SEED_WIDTH = 16
PADDED_KEY_BIAS = -1.0e30
# Unit scores: the tensor-core score of a row times the row's integer multiplier is its score
# in steps of 1 / SCORE_STEPS of a factor of two of the weight; the multiplier has at least
# ROW_MULT_BITS bits.
SCORE_STEPS = 1024.0
ROW_MULT_BITS = 9
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def nvfp4_pack(
    x: torch.Tensor, fits: tuple[float, ...] = (1.0,)
) -> tuple[torch.Tensor, torch.Tensor]:
    """NVFP4 along the last axis for |x| <= 1.

    Returns E2M1 values (same shape as x) and one stored E4M3 scale per 16 elements;
    x ~= code * scale / SF_UNIT. Rounding is to nearest, ties to even. The scale of a block is
    its largest magnitude times the factor of `fits` that leaves the least squared rounding
    error (the first of equally good ones).
    """
    width = x.shape[-1]
    blocks = F.pad(x, (0, -width % SF_VEC)).unflatten(-1, (-1, SF_VEC))
    mid = x.new_tensor(_E2M1_MIDPOINTS)
    code = sf = error = None
    for fit in fits:
        fit_sf = (448 * fit * blocks.abs().amax(-1, keepdim=True)).clamp(2**-9, 448)
        fit_sf = fit_sf.to(torch.float8_e4m3fn).float()
        values = blocks * (SF_UNIT / fit_sf)
        mag = values.abs().contiguous()
        idx = torch.bucketize(mag, mid)
        up = (idx < 7) & (mag == mid[idx.clamp_max(6)]) & (idx % 2 == 1)
        fit_code = values.sign() * x.new_tensor(_E2M1_LEVELS)[idx + up.long()]
        if len(fits) == 1:
            code, sf = fit_code, fit_sf
            break
        fit_error = (blocks - fit_code * fit_sf / SF_UNIT).square().sum(-1, keepdim=True)
        if code is None:
            code, sf, error = fit_code, fit_sf, fit_error
        else:
            better = fit_error < error
            code = torch.where(better, fit_code, code)
            sf = torch.where(better, fit_sf, sf)
            error = torch.minimum(error, fit_error)
    return code.flatten(-2)[..., :width], sf.squeeze(-1)


def nvfp4_unpack(code: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    return code * sf.repeat_interleave(SF_VEC, -1)[..., : code.shape[-1]] / SF_UNIT


def nvfp4_pack_pair_left(
    x: torch.Tensor, fits: tuple[float, ...] = (1.0,)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two NVFP4 blocks of a left operand (|x| <= 1) along the last axis, each block's scale
    chosen among `fits` as in `nvfp4_pack`.

    Returns E2M1 values (..., 2 W), stored scales (..., 2 W / 16) and x0 + x1, the value the
    pair stands for.
    """
    code0, sf0 = nvfp4_pack(PAIR_FIRST_SHARE * x, fits)
    first = nvfp4_unpack(code0, sf0)
    code1, sf1 = nvfp4_pack(x - first, fits)
    return (
        torch.cat((code0, code1), -1),
        torch.cat((sf0, sf1), -1),
        first + nvfp4_unpack(code1, sf1),
    )


def nvfp4_pack_pair_right(
    x: torch.Tensor, gain: float = PAIR_EXACT_GAIN, fits: tuple[float, ...] = (1.0,)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two NVFP4 blocks of a right operand (|x| <= 1) along the last axis, both at
    1 / PAIR_HEADROOM of full scale: E2M1 values (..., 2 W) and stored scales (..., 2 W / 16).

    The second block is the operand plus `gain` times what the first block rounded away; both
    blocks choose their scales among `fits` (see `nvfp4_pack`)."""
    x = x / PAIR_HEADROOM
    code0, sf0 = nvfp4_pack(x, fits)
    first = nvfp4_unpack(code0, sf0)
    code1, sf1 = nvfp4_pack(x + gain * (x - first), fits)
    return torch.cat((code0, code1), -1), torch.cat((sf0, sf1), -1)


def plpa_pair_basis(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Per KV head, the transforms of the channel pairs of balanced operands, from (S, H, D)
    BF16 queries and keys of one batch element: FP32 (H_k, 4, D). Rows 0 and 1 give the query
    transform x'[c] = x[c] * row0[c] + x[c ^ 1] * row1[c], rows 2 and 3 the key transform."""
    heads_q, heads_k = q.shape[1], k.shape[1]
    group = heads_q // heads_k

    def moments(x):
        # (H, D / 2) second moments (aa, ab, bb) of the channel pairs over sampled rows.
        rows = x.shape[0]
        n = min(rows, BALANCE_TOKENS)
        picked = x[torch.arange(n, device=x.device) * rows // n].float()
        picked = picked - picked.mean(0, keepdim=True)
        a, b = picked[..., 0::2], picked[..., 1::2]
        return (a * a).mean(0), (a * b).mean(0), (b * b).mean(0)

    qa, qb, qc = (m.unflatten(0, (heads_k, group)).mean(1) for m in moments(q))
    ka, kb, kc = moments(k)

    def ridge(a, c):
        extra = BALANCE_RIDGE * ((a + c) * 0.5).clamp_min(1e-8)
        return a + extra, c + extra

    qa, qc = ridge(qa, qc)
    ka, kc = ridge(ka, kc)
    dq = (qa * qc - qb * qb).clamp_min(1e-30)
    dk = (ka * kc - kb * kb).clamp_min(1e-30)
    geo = (dk / dq).sqrt()
    norm = (qa * ka + 2 * qb * kb + qc * kc + 2 * (dk * dq).sqrt()).clamp_min(1e-30).sqrt()
    aa, ac, ab = (ka + geo * qc) / norm, (kc + geo * qa) / norm, (kb - geo * qb) / norm
    root = geo.sqrt()
    sn = (aa + ac + 2 * root).sqrt()
    d0, d2, d1 = (aa + root) / sn, (ac + root) / sn, ab / sn
    basis = torch.stack(
        (
            torch.stack((d0, d2), -1).flatten(-2),
            torch.stack((d1, d1), -1).flatten(-2),
            torch.stack((d2 / root, d0 / root), -1).flatten(-2),
            torch.stack((-d1 / root, -d1 / root), -1).flatten(-2),
        ),
        1,
    )
    return basis.contiguous()


def _pair_transform(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """x (..., H, D) FP32 with per-head rows (..., H, 2, D), broadcast against x:
    x[c] * rows[0, c] + x[c ^ 1] * rows[1, c]."""
    swapped = x.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
    return x * rows[..., 0, :] + swapped * rows[..., 1, :]


def _hadamard(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal fast Walsh-Hadamard transform along the last axis."""
    width = x.shape[-1]
    y = x.reshape(-1, width)
    rows = y.shape[0]
    stride = 1
    while stride < width:
        a, b = y.reshape(rows, -1, 2, stride).unbind(2)
        y = torch.stack((a + b, a - b), dim=2).reshape(rows, width)
        stride *= 2
    return (y / math.sqrt(width)).view_as(x)


@dataclass(frozen=True)
class PlpaQuantized:
    """Logical (one value per element) operands of the kernel.

    q, k:      (B, S, H, D) BF16 originals; H_q = H_k * h_r, query head h reads KV head h // h_r
    v_unit:    (B, S_k, H_k, D) BF16, the values divided by v_scale
    q_code:    (B, S_q, H_q, D) E2M1 values;  q_sf: (B, S_q, H_q, D / 16) stored E4M3 scales
    k_code:    (B, S_k, H_k, D);              k_sf: (B, S_k, H_k, D / 16)
    v_code:    (B, H_k, D, S_k);              v_sf: (B, H_k, D, ceil(S_k / 16))
    q_mult, q_shift: (B, S_q, H_q) FP32;      k_bias: (B, H_q, S_k) FP32
    v_scale:   (B, H_k, D) FP32;              scale: softmax scale of the original scores

    With `pair`, q_code and k_code are (..., 2 D) with (..., D / 8) scales (second block after
    the first), and v_code is (B, H_k, D, tiles, 256) with v_sf (B, H_k, D, tiles, 16): per
    128-key tile the first block of its keys, then the second (keys >= S_k are zero).

    With `pv_fp8`, v_code is (B, S_k, H_k, D): the E4M3 values of v / v_scale * V8_SCALE,
    and v_sf is empty.

    With `unit_scores`, q_mult * SCORE_STEPS * log2(e) / SF_UNIT**2 is an integer.

    With `bias_in_values`, k_bias is zero: the weight of key j is exp(score) times a factor
    of the key, at most 1, that multiplies the key's value row before it is scaled and cast;
    key_digits is (B, S_k, H_k, 2), two E4M3 values whose sum is V8_SCALE times that factor.
    key_gap is (B, S_k, H_k) FP32: how far the bias of a key is below the largest bias of its
    KV head, before the bias is limited to KEY_BIAS_SPAN.
    """

    q: torch.Tensor
    k: torch.Tensor
    v_unit: torch.Tensor
    q_code: torch.Tensor
    q_sf: torch.Tensor
    k_code: torch.Tensor
    k_sf: torch.Tensor
    v_code: torch.Tensor
    v_sf: torch.Tensor
    q_mult: torch.Tensor
    q_shift: torch.Tensor
    k_bias: torch.Tensor
    v_scale: torch.Tensor
    scale: float
    pair: bool = False
    pv_fp8: bool = False
    unit_scores: bool = False
    bias_in_values: bool = False
    key_digits: torch.Tensor | None = None
    balanced: bool = False
    key_gap: torch.Tensor | None = None


@dataclass(frozen=True)
class PlpaInputs:
    """Kernel operands in their physical layout (S_kp = S_k rounded up to 128; W = D, or
    2 D with `pair`).

    q4:  (B, S_q, H_q, W / 2) bytes, element 2i in the low nibble of byte i
    k4:  (B, S_k, H_k, W / 2) bytes
    v4:  (B, H_k, D, S_kp * W / (2 D)) bytes, zero codes for keys >= S_k
    q_sf, k_sf, v_sf: E4M3 bytes in the tcgen05 block layout
        (B, H, 128-row atoms, 64-element atoms, row % 32, row // 32, 4 scales),
        rows = queries / keys / value channels, elements = W / W / value codes
    k_bias: (B, H_q, S_kp) FP32, -inf for keys >= S_k
    q_seed: (B, S_q, H_q, SEED_WIDTH) BF16 and k_bias16: (B, H_q, S_kp, SEED_WIDTH) BF16, whose
        product over the last axis is SF_UNIT**2 / q_mult times k_bias (PADDED_KEY_BIAS for
        keys >= S_k): the bias as a product the tensor core adds to the scores
    k, v_unit: (B, S_k, H_k, ORIG_PITCH) BF16, columns >= D unused
    Everything else as in `PlpaQuantized`.

    With `pv_fp8`, v4 is (B, S_k, H_k, D) E4M3 bytes and v_sf is a one-byte placeholder.

    With `unit_scores`, q_mult is the integer row multiplier: the tensor-core score times it
    is the score in steps of 1 / SCORE_STEPS of a factor of two of the weight.

    With `bias_in_values`, v4 is (B, H_k, D + SUM_ROWS, S_kp) E4M3 bytes: per KV head the D
    value channels over the keys, then the two digits of the keys' weight factors and zero
    rows; keys >= S_k are zero. The scores take no bias.

    packed_kv and kv_bound (from `plpa_pack_v3` or `plpa_prepare(..., v3=True)`, inputs of the
    third version of the kernel): per (batch, KV head, 128-key tile) a slot of PACKED_KV_SLOT
    bytes with that tile's K codes, K scales and value rows, and the key bound word of the slot
    (int32). The slots of a KV head hold its keys in groups of increasing key_gap (group edges
    KEY_GROUP_OCTAVES of the preparation kernels), each group in key order: the third version
    takes the keys with the largest weight factors first. It reads K and V from the slots only:
    `plpa_prepare(..., v3=True)` leaves one-byte placeholders in k4, k_sf and v4 and no
    key_gap. `wide_qk` says the K codes of the slots are 128-byte swizzled rows, which the
    third version built with wide_qk reads, instead of 32-byte swizzled panels.
    """

    q: torch.Tensor
    k: torch.Tensor
    v_unit: torch.Tensor
    q4: torch.Tensor
    q_sf: torch.Tensor
    k4: torch.Tensor
    k_sf: torch.Tensor
    v4: torch.Tensor
    v_sf: torch.Tensor
    q_mult: torch.Tensor
    q_shift: torch.Tensor
    k_bias: torch.Tensor
    q_seed: torch.Tensor
    k_bias16: torch.Tensor
    v_scale: torch.Tensor
    scale: float
    pair: bool = False
    pv_fp8: bool = False
    unit_scores: bool = False
    bias_in_values: bool = False
    packed_kv: torch.Tensor | None = None
    kv_bound: torch.Tensor | None = None
    packed_q4: torch.Tensor | None = None
    packed_qsf: torch.Tensor | None = None
    balanced: bool = False
    wide_qk: bool = False
    key_gap: torch.Tensor | None = None


def plpa_quantize(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair: bool = False,
    pv_fp8: bool = False,
    unit_scores: bool = False,
    bias_in_values: bool = False,
    balanced: bool = False,
) -> PlpaQuantized:
    """Quantize (B, S, H, D) queries, keys and values for the kernel.

    Queries and keys are centered (per query head over rows, per KV head over keys), rotated
    by a Hadamard transform and packed to NVFP4; the centering terms come back as `k_bias`
    (added to the tensor-core score) and `q_shift` (subtracted from exact scores). Values are
    scaled per channel and packed with keys contiguous; `v_unit` keeps the scaled rows in
    BF16 for the exact keys.

    With `pair` every operand is packed as two NVFP4 blocks. Each key row is then packed
    relative to its own largest magnitude rounded up to a power of two, and that power of two
    is folded into the row's stored scales.

    With `pv_fp8` the values are stored as E4M3 instead, in their original layout.

    With `unit_scores` (paired only) powers of two are taken out of the stored scales of the
    queries (per row) and of the keys (per KV head) so that a row's tensor-core score times an
    integer is its score in steps of 1 / SCORE_STEPS of a factor of two of the weight.

    With `bias_in_values` (paired, FP8 values, unit scores) the scores need no bias: the
    queries are centered with GROUP_CENTER_SHARE of the mean query of their KV head's group,
    less where the bias of the KV head's keys would span more than KEY_BIAS_SPAN, so the bias
    is one value per KV head and key, and its exponential multiplies the key's value row and
    the key's weight in the denominator. The keys choose their scales among KEY_SCALE_FITS.

    With `balanced` (on top of `bias_in_values`) the channel pairs of Q and K are transformed
    first (`plpa_pair_basis`), the rotated channels are packed in BALANCE_ORDER, the query
    blocks choose their scales among QUERY_SCALE_FITS, and the query center and the largest
    query row come from every ceil(S_q / QUERY_SAMPLES)-th query.
    """
    if unit_scores and not pair:
        raise ValueError("unit_scores needs pair.")
    if bias_in_values and not (pair and pv_fp8 and unit_scores):
        raise ValueError("bias_in_values needs pair, pv_fp8 and unit_scores.")
    if balanced and not bias_in_values:
        raise ValueError("balanced needs bias_in_values.")
    if not (q.dim() == k.dim() == v.dim() == 4):
        raise ValueError("Expected (B, S, H, D) queries, keys and values.")
    batch, _, heads_q, head_dim = q.shape
    heads_k = k.shape[2]
    if head_dim != HEAD_DIM or k.shape[3] != HEAD_DIM or v.shape[3] != HEAD_DIM:
        raise ValueError(f"head_dim must be {HEAD_DIM}.")
    if k.shape != v.shape or k.shape[0] != batch or heads_q % heads_k != 0:
        raise ValueError(f"Incompatible shapes: q {q.shape}, k {k.shape}, v {v.shape}.")
    group = heads_q // heads_k
    scale = head_dim**-0.5
    qf, kf, vf = q.float(), k.float(), v.float()
    sampled = slice(None)
    if balanced:
        basis = torch.stack([plpa_pair_basis(q[b], k[b]) for b in range(batch)])
        qf = _pair_transform(qf, basis[:, :, :2].repeat_interleave(group, 1)[:, None])
        kf = _pair_transform(kf, basis[:, :, 2:][:, None])
        sampled = slice(None, None, -(-q.shape[1] // QUERY_SAMPLES))
    qm = qf[:, sampled].mean(1, keepdim=True)
    key_gain = None
    key_gap = None
    km = kf.mean(1, keepdim=True)
    kc = kf - km
    if bias_in_values:
        group_mean = qm.unflatten(2, (heads_k, group)).mean(3) * GROUP_CENTER_SHARE
        key_bias = torch.einsum("bhd,bjhd->bjh", group_mean[:, 0], kc) * scale
        key_gap = key_bias.amax(1, keepdim=True) - key_bias
        span = key_bias.amax(1) - key_bias.amin(1)
        fit = (KEY_BIAS_SPAN / span.clamp_min(1e-30)).clamp_max(1.0)
        group_mean = group_mean * fit[:, None, :, None]
        key_bias = key_bias * fit[:, None]
        qm = group_mean.repeat_interleave(group, 2)
        # (B, S_k, H_k): the weight factor of each key, at most 1 per KV head.
        key_gain = (key_bias - key_bias.amax(1, keepdim=True)).exp()
        vf = vf * key_gain[..., None]
    qr, kr = _hadamard(qf - qm), _hadamard(kc)
    if balanced:
        order = torch.tensor(BALANCE_ORDER, device=qr.device)
        qr, kr = qr[..., order], kr[..., order]

    q_factor = qr.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    v_scale = vf.abs().amax(1).clamp_min(1e-30)
    v_units = vf / v_scale[:, None]
    v_rows = None if pv_fp8 else v_units.permute(0, 2, 3, 1).contiguous()
    steps = None
    if pair:
        row_factor = 2 ** kr.abs().amax(-1, keepdim=True).clamp_min(1e-30).log2().ceil()
        k_factor = row_factor.amax(1, keepdim=True)
        q_fold = k_fold = 1.0
        if unit_scores:
            # Steps per unit of the product of the stored operands, and the powers of two that
            # leave the scales: `out` in all, about half of the smallest `out` of a KV head's
            # rows from the keys.
            steps = (
                (SCORE_STEPS * math.log2(math.e) * PAIR_HEADROOM * scale / SF_UNIT**2)
                * q_factor
                * k_factor.repeat_interleave(group, 2)
            )
            out = (ROW_MULT_BITS - steps.log2()).ceil().clamp(0, 60)
            k_out = (
                out[:, sampled].unflatten(2, (heads_k, group)).amin((1, 3), keepdim=True).squeeze(3)
                // 2
            )
            q_fold = 2.0 ** (k_out.repeat_interleave(group, 2) - out)
            k_fold = 2.0**-k_out
            steps = steps * 2.0**out
        q_code, q_sf, qh = nvfp4_pack_pair_left(
            qr / q_factor * q_fold, QUERY_SCALE_FITS if balanced else (1.0,)
        )
        qh = qh / q_fold
        k_code, k_sf = nvfp4_pack_pair_right(
            kr / row_factor * k_fold, PAIR_KEY_GAIN, KEY_SCALE_FITS if bias_in_values else (1.0,)
        )
        k_sf = (k_sf * (row_factor / k_factor)).to(torch.float8_e4m3fn).float()
        k_factor = k_factor * PAIR_HEADROOM
        if not pv_fp8:
            v_tiles = F.pad(v_rows, (0, -v_rows.shape[-1] % TILE)).unflatten(-1, (-1, TILE))
            v_code, v_sf = nvfp4_pack_pair_right(v_tiles)
            v_scale = v_scale * PAIR_HEADROOM
            v_units = v_units / PAIR_HEADROOM
    else:
        q_code, q_sf = nvfp4_pack(qr / q_factor)
        qh = nvfp4_unpack(q_code, q_sf)
        k_factor = kr.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-30)
        k_code, k_sf = nvfp4_pack(kr / k_factor)
        if not pv_fp8:
            v_code, v_sf = nvfp4_pack(v_rows)
    if pv_fp8:
        v_code = (v_units * V8_SCALE).to(torch.float8_e4m3fn).float()
        v_sf = v_code.new_empty(0)
    gain = (
        qr.square().sum(-1, keepdim=True)
        / (qh * q_factor).square().sum(-1, keepdim=True).clamp_min(1e-30)
    ).sqrt()
    km_q = km.repeat_interleave(group, 2)
    kc_q = kc.repeat_interleave(group, 2)
    key_digits = None
    if key_gain is not None:
        first = (key_gain * V8_SCALE).to(torch.float8_e4m3fn).float()
        second = (key_gain * V8_SCALE - first).to(torch.float8_e4m3fn).float()
        key_digits = torch.stack((first, second), -1)
    q_mult = q_factor * gain * k_factor.repeat_interleave(group, 2) * scale
    if steps is not None:
        row_mult = (steps * gain).round().clamp_min(1.0)
        q_mult = row_mult * (SF_UNIT**2 / (SCORE_STEPS * math.log2(math.e)))
    return PlpaQuantized(
        q=q,
        k=k,
        v_unit=v_units.bfloat16(),
        q_code=q_code,
        q_sf=q_sf,
        k_code=k_code,
        k_sf=k_sf,
        v_code=v_code,
        v_sf=v_sf,
        q_mult=q_mult.squeeze(-1),
        q_shift=(qf * km_q).sum(-1) * scale,
        k_bias=torch.einsum("bhd,bjhd->bhj", qm[:, 0], kc_q) * (0.0 if bias_in_values else scale),
        v_scale=v_scale,
        scale=scale,
        pair=pair,
        pv_fp8=pv_fp8,
        unit_scores=unit_scores,
        bias_in_values=bias_in_values,
        key_digits=key_digits,
        balanced=balanced,
        key_gap=key_gap,
    )


def _high_low_slots(x: torch.Tensor, pattern: tuple[int, ...]) -> torch.Tensor:
    """x as BF16 (high, low) parts in the first slots of a SEED_WIDTH-wide row: slot i holds
    the high part where pattern[i] is 0 and the low part where it is 1."""
    high = x.bfloat16()
    low = (x - high.float()).bfloat16()
    low = torch.where(torch.isfinite(low), low, torch.zeros_like(low))
    out = x.new_zeros((*x.shape, SEED_WIDTH), dtype=torch.bfloat16)
    for slot, part in enumerate(pattern):
        out[..., slot] = low if part else high
    return out


def _nibbles(code: torch.Tensor) -> torch.Tensor:
    """E2M1 values to packed bytes along the last (even) axis."""
    levels = code.new_tensor(_E2M1_LEVELS)
    nibble = torch.bucketize(code.abs(), levels) | ((code < 0).long() << 3)
    return (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).to(torch.uint8)


def _block_scales(sf: torch.Tensor) -> torch.Tensor:
    """(..., rows, scales) stored scale values to E4M3 bytes in the tcgen05 block layout.

    Rows are padded to 128 and scales to 4; a block of 128 rows by 4 scales holds the byte
    of (row, scale) at (row % 32) * 16 + (row // 32) * 4 + scale.
    """
    rows, scales = sf.shape[-2:]
    sf = F.pad(sf, (0, -scales % 4, 0, -rows % TILE))
    # (..., row atoms, row // 32, row % 32, scale atoms, 4)
    sf = sf.unflatten(-1, (-1, 4)).unflatten(-3, (-1, 4, 32))
    lead = sf.dim() - 5
    order = (*range(lead), lead, lead + 3, lead + 2, lead + 1, lead + 4)
    # (..., row atoms, scale atoms, row % 32, row // 32, 4)
    return sf.permute(order).contiguous().to(torch.float8_e4m3fn).view(torch.uint8)


def plpa_pack(quantized: PlpaQuantized) -> PlpaInputs:
    """Lay the quantized operands out for the kernel."""
    num_keys = quantized.k.shape[1]
    key_pad = -num_keys % TILE
    if quantized.bias_in_values:
        # (B, H_k, D + SUM_ROWS, S_kp): value channels over the keys, then the digits.
        rows = torch.cat((quantized.v_code, quantized.key_digits), -1).permute(0, 2, 3, 1)
        v4 = F.pad(rows, (0, key_pad, 0, SUM_ROWS - 2)).contiguous()
        v4 = v4.to(torch.float8_e4m3fn).view(torch.uint8)
        v_sf = torch.zeros(1, dtype=torch.uint8, device=v4.device)
    elif quantized.pv_fp8:
        v4 = quantized.v_code.to(torch.float8_e4m3fn).view(torch.uint8)
        v_sf = torch.zeros(1, dtype=torch.uint8, device=v4.device)
    elif quantized.pair:
        v4 = _nibbles(quantized.v_code.flatten(-2)).contiguous()
        v_sf = _block_scales(quantized.v_sf.flatten(-2))
    else:
        v_scale_pad = (num_keys + key_pad) // SF_VEC - quantized.v_sf.shape[-1]
        v4 = _nibbles(F.pad(quantized.v_code, (0, key_pad))).contiguous()
        v_sf = _block_scales(F.pad(quantized.v_sf, (0, v_scale_pad)))
    # A row of zeros has q_mult = 0; a tiny positive value keeps its seed finite.
    q_mult = quantized.q_mult.clamp_min(1e-30)
    bias = F.pad(quantized.k_bias, (0, key_pad), value=PADDED_KEY_BIAS)
    q_seed = _high_low_slots(SF_UNIT * SF_UNIT / q_mult, (0, 0, 1, 1))
    if quantized.unit_scores:
        q_mult = (q_mult * (SCORE_STEPS * math.log2(math.e) / SF_UNIT**2)).round()
    return PlpaInputs(
        q=quantized.q.contiguous(),
        k=F.pad(quantized.k, (0, ORIG_PITCH - HEAD_DIM)),
        v_unit=F.pad(quantized.v_unit, (0, ORIG_PITCH - HEAD_DIM)),
        q4=_nibbles(quantized.q_code).contiguous(),
        q_sf=_block_scales(quantized.q_sf.transpose(1, 2)),
        k4=_nibbles(quantized.k_code).contiguous(),
        k_sf=_block_scales(quantized.k_sf.transpose(1, 2)),
        v4=v4,
        v_sf=v_sf,
        q_mult=q_mult.contiguous(),
        q_shift=quantized.q_shift.contiguous(),
        k_bias=F.pad(quantized.k_bias, (0, key_pad), value=-torch.inf).contiguous(),
        q_seed=q_seed,
        k_bias16=_high_low_slots(bias, (0, 1, 0, 1)),
        v_scale=quantized.v_scale.contiguous(),
        scale=quantized.scale,
        pair=quantized.pair,
        pv_fp8=quantized.pv_fp8,
        unit_scores=quantized.unit_scores,
        bias_in_values=quantized.bias_in_values,
        balanced=quantized.balanced,
        key_gap=quantized.key_gap,
    )


def plpa_produce(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair: bool = False,
    pv_fp8: bool = False,
    unit_scores: bool = False,
    bias_in_values: bool = False,
    balanced: bool = False,
) -> PlpaInputs:
    """Everything the kernel reads for (B, S, H, D) BF16 queries, keys and values.

    The second version of the kernel takes inputs produced with `unit_scores`, the first
    version inputs produced without. `bias_in_values` (second version only) folds the bias of
    the keys into the values, which saves the kernel one tensor-core product per key tile."""
    return plpa_pack(plpa_quantize(q, k, v, pair, pv_fp8, unit_scores, bias_in_values, balanced))


class _CacheKey(NamedTuple):
    exact_keys: int
    pair: bool
    pv_fp8: bool
    tc_bias: bool
    exact_score_only: bool
    v2: bool
    v3: bool
    kv_multicast: bool
    bias_in_values: bool
    is_persistent: bool
    out_dtype: torch.dtype
    gpu_arch_str: str
    # The third version is compiled for its problem: (batch, queries, keys, heads, KV heads,
    # SMs), and whether the query tail is packed.
    problem: tuple | None = None
    packed_tail: bool = False
    wide_qk: bool = False


_COMPILE_CACHE: dict = {}
_SF_TABLES: dict = {}
_PARTIAL_ROWS: dict = {}


def _partial_rows(device: torch.device, size: int) -> torch.Tensor:
    """Scratch rows of the last wave of work tiles of the third version (BF16, `size`
    elements), kept per device and size: they must outlive the launch, also when it is
    replayed from a CUDA graph. Launches on one device run one at a time."""
    rows = _PARTIAL_ROWS.get((device, size))
    if rows is None:
        rows = torch.empty(size, dtype=torch.bfloat16, device=device)
        _PARTIAL_ROWS[(device, size)] = rows
    return rows


def _sf_table(device: torch.device) -> torch.Tensor:
    """Per non-negative E4M3 byte with value s: log2(SF_UNIT / s), s / SF_UNIT, SF_UNIT / s
    and an unused column."""
    table = _SF_TABLES.get(device)
    if table is None:
        values = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double()
        usable = torch.isfinite(values) & (values > 0)
        values = torch.where(usable, values, torch.ones_like(values))
        table = torch.stack(
            (
                (SF_UNIT / values).log2(),
                values / SF_UNIT,
                SF_UNIT / values,
                torch.zeros_like(values),
            ),
            dim=1,
        )
        table = (table * usable[:, None]).float().to(device).contiguous()
        _SF_TABLES[device] = table
    return table


def clear_cute_dsl_fmha_plpa_cache() -> None:
    """Drop all compiled kernels (for tests / teardown)."""
    _COMPILE_CACHE.clear()


_MAX_VIEW_ELEMENTS = 2**31 - 16


def _cute_view(tensor: torch.Tensor, element_type: Any = None):
    """Flat CuTe view of a contiguous, 16-byte aligned tensor; the kernel uses its base pointer."""
    if not tensor.is_contiguous():
        raise ValueError("Kernel operands must be contiguous.")
    if tensor.data_ptr() % 16 != 0:
        raise ValueError("Kernel operands must be 16-byte aligned.")
    flat = tensor.view(-1)
    if element_type is not None:
        flat = flat.view(torch.int8)
    # The kernels address the tensor from its base with 64-bit offsets and never read the length,
    # which the DSL keeps in 32 bits.
    flat = flat[: min(flat.numel(), _MAX_VIEW_ELEMENTS)]
    view = from_dlpack(flat, assumed_align=16).mark_layout_dynamic(leading_dim=0)
    if element_type is not None:
        view.element_type = element_type
    return view


@torch.compiler.disable
def cute_dsl_fmha_plpa_fwd(
    inputs: PlpaInputs,
    o: torch.Tensor,
    *,
    exact_keys: int,
    is_persistent: bool = True,
    tc_bias: bool | None = None,
    exact_score_only: bool = False,
    v2: bool = False,
    v3: bool = False,
) -> None:
    """Full attention on `inputs`, written to `o` ((B, S_q, H_q, D), BF16 or FP32).

    `exact_keys` keys per query row per 128-key tile (the largest approximate scores) are
    recomputed in FP32 from the original rows; it must be 0 for paired inputs
    (`plpa_produce(..., pair=True)`). With `tc_bias` the tensor core adds the bias to the
    scores instead of the softmax threads; by default it does whenever there are no exact
    keys or with `exact_score_only`. With `exact_score_only` (one exact key, FP8 P and V)
    the exact key keeps its exact score but its value row goes through the PV product. With
    `v2` the second version of the kernel runs: paired inputs with FP8 P and V produced with
    `unit_scores`. With `v3` (on top of `v2`) the third version runs: the same computation for
    balanced inputs with the key bias in the values that went through `plpa_pack_v3`. `o` must not alias
    any input.
    """
    _check_cute_runtime_available()
    if tc_bias is None:
        tc_bias = exact_keys == 0 or exact_score_only
    batch, num_queries, heads_q, head_dim = inputs.q.shape
    _, num_keys, heads_k, _ = inputs.k.shape
    keys_padded = num_keys + -num_keys % TILE
    queries_padded = num_queries + -num_queries % TILE
    blocks = 2 if inputs.pair else 1
    half = blocks * HEAD_DIM // 2
    scales = blocks * HEAD_DIM // SF_VEC
    if inputs.pair and exact_keys != 0:
        raise ValueError("Paired inputs have no exact keys.")
    if v2 and not (inputs.pair and inputs.pv_fp8):
        raise ValueError("The second version takes paired inputs with FP8 P and V only.")
    if v2 != inputs.unit_scores:
        raise ValueError("Inputs with unit scores go to the second version, and only those.")
    if inputs.bias_in_values and not v2:
        raise ValueError("Inputs with the key bias in the values go to the second version.")
    if v3 and not (
        v2 and inputs.bias_in_values and inputs.balanced and inputs.packed_kv is not None
    ):
        raise ValueError(
            "The third version takes inputs from `plpa_pack_v3` or `plpa_prepare(..., v3=True)` only."
        )
    if v3:
        tiles = -(-num_keys // TILE)
        for name, tensor, dtype, size in (
            ("packed_kv", inputs.packed_kv, torch.uint8, batch * heads_k * tiles * PACKED_KV_SLOT),
            ("kv_bound", inputs.kv_bound, torch.int32, batch * heads_k * tiles),
        ):
            if tensor.dtype != dtype or tensor.numel() != size or tensor.device != o.device:
                raise ValueError(
                    f"{name}: expected {dtype} of {size} elements on the output device."
                )
    expected = {
        "q": (inputs.q, torch.bfloat16, (batch, num_queries, heads_q, HEAD_DIM)),
        "k": (inputs.k, torch.bfloat16, (batch, num_keys, heads_k, ORIG_PITCH)),
        "v_unit": (inputs.v_unit, torch.bfloat16, (batch, num_keys, heads_k, ORIG_PITCH)),
        "q4": (inputs.q4, torch.uint8, (batch, num_queries, heads_q, half)),
        "k4": (inputs.k4, torch.uint8, (batch, num_keys, heads_k, half)),
        "v4": (inputs.v4, torch.uint8, (batch, heads_k, HEAD_DIM, blocks * keys_padded // 2)),
        "q_sf": (inputs.q_sf, torch.uint8, (batch, heads_q, queries_padded * scales)),
        "k_sf": (inputs.k_sf, torch.uint8, (batch, heads_k, keys_padded * scales)),
        "v_sf": (
            inputs.v_sf,
            torch.uint8,
            (batch, heads_k, blocks * HEAD_DIM * keys_padded // SF_VEC),
        ),
        "q_mult": (inputs.q_mult, torch.float32, (batch, num_queries, heads_q)),
        "q_shift": (inputs.q_shift, torch.float32, (batch, num_queries, heads_q)),
        "k_bias": (inputs.k_bias, torch.float32, (batch, heads_q, keys_padded)),
        "q_seed": (inputs.q_seed, torch.bfloat16, (batch, num_queries, heads_q, SEED_WIDTH)),
        "k_bias16": (inputs.k_bias16, torch.bfloat16, (batch, heads_q, keys_padded, SEED_WIDTH)),
        "v_scale": (inputs.v_scale, torch.float32, (batch, heads_k, HEAD_DIM)),
    }
    if inputs.pv_fp8:
        expected["v4"] = (inputs.v4, torch.uint8, (batch, num_keys, heads_k, HEAD_DIM))
        del expected["v_sf"]
    if inputs.bias_in_values:
        expected["v4"] = (
            inputs.v4,
            torch.uint8,
            (batch, heads_k, HEAD_DIM + SUM_ROWS, keys_padded),
        )
    if inputs.pair:
        # No exact keys: the kernel reads neither the original rows nor the exact-score terms.
        for name in ("k", "v_unit", "q_shift", "k_bias"):
            del expected[name]
    if inputs.bias_in_values:
        # No bias product: the kernel does not read its operands.
        for name in ("q_seed", "k_bias16"):
            del expected[name]
    if v3:
        # K and V come from the packed slots.
        for name in ("k4", "k_sf", "v4"):
            del expected[name]
    for name, (tensor, dtype, shape) in expected.items():
        if (
            tensor.dtype != dtype
            or tensor.dim() < len(shape)
            or tuple(tensor.flatten(len(shape) - 1).shape) != shape
        ):
            raise ValueError(
                f"{name}: expected {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}."
            )
        if tensor.device != o.device:
            raise ValueError(f"{name} must be on the output device.")
    if head_dim != HEAD_DIM or heads_q % heads_k != 0 or num_queries == 0 or num_keys == 0:
        raise ValueError(f"Unsupported problem: q {inputs.q.shape}, k {inputs.k.shape}.")
    if tuple(o.shape) != tuple(inputs.q.shape) or o.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Output must be BF16 or FP32 {tuple(inputs.q.shape)}.")

    fp4 = cutlass.Float4E2M1FN
    e4m3 = cutlass.Float8E4M3FN
    launch_args = (
        _cute_view(inputs.q4, fp4),
        _cute_view(inputs.k4, fp4),
        _cute_view(inputs.q_sf, e4m3),
        _cute_view(inputs.k_sf, e4m3),
        _cute_view(inputs.v4, e4m3 if inputs.pv_fp8 else fp4),
        _cute_view(inputs.v_sf, e4m3),
        _cute_view(inputs.q),
        _cute_view(inputs.k),
        _cute_view(inputs.v_unit),
        _cute_view(inputs.q_mult),
        _cute_view(inputs.q_shift),
        _cute_view(inputs.k_bias),
        _cute_view(inputs.q_seed),
        _cute_view(inputs.k_bias16),
        _cute_view(inputs.v_scale),
        _cute_view(_sf_table(o.device)),
        _cute_view(o),
        (batch, num_queries, num_keys, heads_q, heads_k),
        cute_typing.Float32(inputs.scale),
        cuda_driver.CUstream(torch.cuda.current_stream(o.device).cuda_stream),
    )
    tail = None
    merge_args = None
    packed_tail = v3 and inputs.packed_q4 is not None
    if v3:
        # The last wave of work tiles splits its keys among the CTAs (BF16 output only) and
        # a second kernel merges the partial rows.
        sms = torch.cuda.get_device_properties(o.device).multi_processor_count
        full_tiles, extra_rows = divmod(num_queries, 2 * TILE)
        query_tiles = full_tiles + int(extra_rows > 0 and not packed_tail)
        if o.dtype == torch.bfloat16 and is_persistent:
            tail = tail_config(
                sms, batch, query_tiles, heads_q, heads_k, -(-num_keys // TILE), packed_tail
            )
        partials = inputs.q_seed
        if tail is not None:
            partials = _partial_rows(o.device, tail[7] * 2 * TILE * PARTIAL_ROW_PITCH)
            merge_args = (
                _cute_view(partials),
                _cute_view(inputs.v_scale),
                _cute_view(o),
                cute_typing.Int32(num_queries),
                launch_args[-1],
                query_tiles,
                heads_q,
                heads_k,
                tail[1],
                tail[2],
                tail[3],
                tail[4],
                tail[5],
                tail[6],
                packed_tail,
            )
        packed_q4 = inputs.packed_q4 if packed_tail else inputs.v_sf
        packed_qsf = inputs.packed_qsf if packed_tail else inputs.v_sf
        launch_args = (
            *launch_args[:-3],
            _cute_view(inputs.packed_kv),
            _cute_view(inputs.kv_bound),
            _cute_view(partials),
            _cute_view(packed_q4, fp4),
            _cute_view(packed_qsf, e4m3),
            *launch_args[-2:],
        )
    # The third version shares each K/V tile between the two CTAs of a cluster when every pair
    # of consecutive work tiles has the same KV head.
    kv_multicast = v3 and -(-num_queries // (2 * TILE)) * (heads_q // heads_k) % 2 == 0
    key = _CacheKey(
        exact_keys,
        inputs.pair,
        inputs.pv_fp8,
        tc_bias,
        exact_score_only,
        v2,
        v3,
        kv_multicast,
        inputs.bias_in_values,
        is_persistent,
        o.dtype,
        _get_gpu_arch(o.device),
        (batch, num_queries, num_keys, heads_q, heads_k, sms) if v3 else None,
        packed_tail,
        inputs.wide_qk,
    )
    compiled = _COMPILE_CACHE.get(key)
    if compiled is None:
        logger.info(f"Compiling CuTe DSL PLPA attention kernel for {key} ...")
        if v3:
            kernel = BlackwellPlpaAttentionForwardV3(
                exact_keys,
                is_persistent,
                inputs.pair,
                inputs.pv_fp8,
                tc_bias,
                exact_score_only,
                bias_in_values=inputs.bias_in_values,
                kv_multicast=kv_multicast,
                tail_config=tail,
                pack_query_tail=packed_tail,
                wide_qk=inputs.wide_qk,
                problem_size=(batch, num_queries, num_keys, heads_q, heads_k),
            )
        elif v2:
            kernel = BlackwellPlpaAttentionForwardV2(
                exact_keys,
                is_persistent,
                inputs.pair,
                inputs.pv_fp8,
                tc_bias,
                exact_score_only,
                bias_in_values=inputs.bias_in_values,
            )
        else:
            kernel = BlackwellPlpaAttentionForward(
                exact_keys, is_persistent, inputs.pair, inputs.pv_fp8, tc_bias, exact_score_only
            )
        compiled = (
            cute.compile(kernel, *launch_args),
            cute.compile(launch_merge_tail, *merge_args) if merge_args is not None else None,
        )
        _COMPILE_CACHE[key] = compiled
    compiled[0](*launch_args)
    if merge_args is not None:
        # The layout of the last wave is compiled in.
        compiled[1](*merge_args[:5])


_PREPARE_CACHE: dict = {}
_PACK_CACHE: dict = {}


def _wide_qk(device: torch.device, heads_q: int, num_queries: int, num_keys: int) -> bool:
    """Whether the third version runs with the 96-channel score product for this problem."""
    return (
        _get_gpu_arch(device) == WIDE_QK_ARCH
        and heads_q * num_queries * num_keys >= WIDE_QK_MIN_WORK
    )


@torch.compiler.disable
def plpa_pack_v3(inputs: PlpaInputs) -> PlpaInputs:
    """`inputs` (balanced operands with the key bias in the values) plus the repacked K and V
    the third version of the kernel reads (`packed_kv`, `kv_bound`); the other fields are
    shared by reference."""
    _check_cute_runtime_available()
    if not (inputs.bias_in_values and inputs.pair and inputs.pv_fp8 and inputs.unit_scores):
        raise ValueError("The third version takes inputs with the key bias in the values only.")
    if not inputs.balanced:
        raise ValueError("The third version takes balanced operands only.")
    batch, num_keys, heads_k, _ = inputs.k4.shape
    stream = torch.cuda.current_stream(inputs.k4.device)
    packed_kv, kv_bound = _packed_kv_buffers(batch, num_keys, heads_k, inputs.k4.device)
    wide_qk = _wide_qk(inputs.k4.device, inputs.q4.shape[2], inputs.q4.shape[1], num_keys)
    # The keys of every KV head are repacked in groups of decreasing weight factor, as the
    # preparation kernels do; the other operands keep the original key order.
    gap = inputs.key_gap.transpose(1, 2).float()
    edges = torch.tensor(
        [octaves * math.log(2.0) for octaves in fmha_plpa_prepare.KEY_GROUP_OCTAVES],
        dtype=torch.float32,
        device=gap.device,
    )
    group = (gap.unsqueeze(-1) >= edges).sum(-1)
    order = torch.argsort(group, dim=-1, stable=True)
    pad = (-num_keys) % TILE
    if pad:
        stripped = torch.arange(num_keys, num_keys + pad, device=order.device)
        order_pad = torch.cat([order, stripped.view(1, 1, -1).expand(batch, heads_k, -1)], dim=-1)
    else:
        order_pad = order
    sorted_v = inputs.v4.gather(-1, order_pad.unsqueeze(2).expand_as(inputs.v4))
    sorted_k = inputs.k4.gather(1, order.transpose(1, 2).unsqueeze(-1).expand_as(inputs.k4))
    tiles = (num_keys + pad) // TILE
    logical = inputs.k_sf.reshape(batch, heads_k, tiles, 4, 32, 4, 4)
    logical = logical.permute(0, 1, 2, 5, 4, 3, 6).reshape(batch, heads_k, num_keys + pad, 16)
    logical = logical.gather(2, order_pad.unsqueeze(-1).expand_as(logical))
    sorted_sf = logical.reshape(batch, heads_k, tiles, 4, 32, 4, 4)
    sorted_sf = sorted_sf.permute(0, 1, 2, 5, 4, 3, 6).contiguous().reshape_as(inputs.k_sf)
    to_pack = replace(inputs, v4=sorted_v, k4=sorted_k, k_sf=sorted_sf)
    _launch_pack_kv(to_pack, packed_kv, kv_bound, stream, wide_qk)
    packed_q4, packed_qsf = _pack_query_tail(inputs.q4, inputs.q_sf, heads_k, stream)
    return replace(
        inputs,
        packed_kv=packed_kv,
        kv_bound=kv_bound,
        packed_q4=packed_q4,
        packed_qsf=packed_qsf,
        wide_qk=wide_qk,
    )


def _packed_kv_buffers(
    batch: int, num_keys: int, heads_k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The repacked K and V slots and the key bound word of every (batch, KV head, tile)."""
    tiles = -(-num_keys // TILE)
    packed_kv = torch.empty(
        batch * heads_k * tiles * PACKED_KV_SLOT, dtype=torch.uint8, device=device
    )
    kv_bound = torch.empty(batch * heads_k * tiles, dtype=torch.int32, device=device)
    return packed_kv, kv_bound


def _launch_pack_kv(
    inputs: PlpaInputs,
    packed_kv: torch.Tensor,
    kv_bound: torch.Tensor,
    stream: torch.cuda.Stream,
    wide_qk: bool,
) -> None:
    batch, num_keys, heads_k, _ = inputs.k4.shape
    device = inputs.k4.device
    args = (
        _cute_view(inputs.k4),
        _cute_view(inputs.k_sf),
        _cute_view(inputs.v4),
        _cute_view(packed_kv),
        _cute_view(kv_bound),
        cute_typing.Int32(batch),
        cute_typing.Int32(num_keys),
        cute_typing.Int32(heads_k),
        cuda_driver.CUstream(stream.cuda_stream),
    )
    key = (_get_gpu_arch(device), wide_qk)
    compiled = _PACK_CACHE.get(key)
    if compiled is None:
        compiled = cute.compile(launch_pack_kv, *args, None, wide_qk)
        _PACK_CACHE[key] = compiled
    compiled(*args)


def _pack_query_tail(
    q4: torch.Tensor, q_sf: torch.Tensor, heads_k: int, stream: torch.cuda.Stream
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The query rows behind the last full 256-row tile, packed for the third version (the
    rows of the 8 query heads of a KV head side by side in one tile), when there are at most
    PACKED_QUERY_ROWS_PER_HEAD of them: one batch, 8 KV heads of 8 query heads. Otherwise
    (None, None): those rows take a query tile per head."""
    batch, num_queries, heads_q, _ = q4.shape
    full_tiles, extra_rows = divmod(num_queries, 2 * TILE)
    if not (
        batch == 1
        and heads_k == 8
        and heads_q == 8 * heads_k
        and full_tiles > 0
        and 0 < extra_rows <= PACKED_QUERY_ROWS_PER_HEAD
    ):
        return None, None
    device = q4.device
    packed_q4 = torch.empty(2 * TILE * heads_k * TILE, dtype=torch.uint8, device=device)
    packed_qsf = torch.empty(2 * TILE * heads_k * 16, dtype=torch.uint8, device=device)
    args = (
        _cute_view(q4),
        _cute_view(q_sf),
        _cute_view(packed_q4),
        _cute_view(packed_qsf),
        cute_typing.Int32(num_queries),
        cute_typing.Int32(heads_q),
    )
    cu_stream = cuda_driver.CUstream(stream.cuda_stream)
    key = (_get_gpu_arch(device), "query_tail", heads_k)
    compiled = _PACK_CACHE.get(key)
    if compiled is None:
        compiled = cute.compile(launch_pack_query_tail, *args, heads_k, cu_stream)
        _PACK_CACHE[key] = compiled
    compiled(*args, cu_stream)
    return packed_q4, packed_qsf


_SIDE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}
_ARRIVAL_COUNTERS: dict[tuple[torch.device, int], torch.Tensor] = {}


def _arrival_counters(device: torch.device, size: int) -> torch.Tensor:
    """Int32 counters of `device` that are zero between launches (the kernels that count on
    them return them to zero). Launches on one device share them, as they share the second
    stream: they run one at a time."""
    counters = _ARRIVAL_COUNTERS.get((device, size))
    if counters is None:
        counters = torch.zeros(size, dtype=torch.int32, device=device)
        _ARRIVAL_COUNTERS[(device, size)] = counters
    return counters


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    """A second stream of `device` for preparation work that does not depend on the queries,
    at the highest priority: its kernels form the longer branch, and the queries' grid would
    otherwise hold every SM until it drains."""
    stream = _SIDE_STREAMS.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device, priority=torch.cuda.Stream.priority_range()[1])
        _SIDE_STREAMS[device] = stream
    return stream


@torch.compiler.disable
def plpa_prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_in_values: bool = False,
    v3: bool = False,
    balanced: bool = False,
) -> PlpaInputs:
    """Operands of the second version of the kernel (paired, FP8 P and V, unit scores) from
    (B, S, H, D) BF16 queries, keys and values, produced by GPU kernels.

    The result holds the same operands as
    `plpa_produce(q, k, v, True, True, unit_scores=True, bias_in_values=bias_in_values)` up to
    rounding in the last place of the statistics; `q`, `k` and `v` are kept by reference in
    its fields for the original rows, which this variant of the attention kernel does not
    read. With `balanced` (and `bias_in_values`) the operands are those of
    `plpa_produce(..., balanced=True)`. With `v3` (and `bias_in_values`) they are balanced
    whatever `balanced` says and K and V are written in the layout of the third version only
    (`packed_kv` and `kv_bound` as from `plpa_pack_v3`; `k4`, `k_sf` and `v4` are one-byte
    placeholders).
    """
    _check_cute_runtime_available()
    if v3 and not bias_in_values:
        raise ValueError("The third version takes inputs with the key bias in the values only.")
    # The third version always reads balanced operands.
    balanced = balanced or v3
    if balanced and not bias_in_values:
        raise ValueError("Balanced operands need the key bias in the values.")
    if not (q.dim() == k.dim() == v.dim() == 4):
        raise ValueError("Expected (B, S, H, D) queries, keys and values.")
    batch, num_queries, heads_q, head_dim = q.shape
    _, num_keys, heads_k, _ = k.shape
    if head_dim != HEAD_DIM or k.shape[3] != HEAD_DIM or k.shape != v.shape:
        raise ValueError(f"Incompatible shapes: q {q.shape}, k {k.shape}, v {v.shape}.")
    if k.shape[0] != batch or heads_q % heads_k != 0 or num_queries == 0 or num_keys == 0:
        raise ValueError(f"Incompatible shapes: q {q.shape}, k {k.shape}, v {v.shape}.")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            raise ValueError(f"{name} must be a contiguous BF16 tensor.")
    group = heads_q // heads_k
    device = q.device
    keys_padded = num_keys + -num_keys % TILE
    queries_padded = num_queries + -num_queries % TILE
    chunk = fmha_plpa_prepare.CHUNK_ROWS
    query_chunks, key_chunks = -(-num_queries // chunk), -(-num_keys // chunk)

    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    q4 = empty((batch, num_queries, heads_q, HEAD_DIM), torch.uint8)
    q_sf = empty((batch, heads_q, queries_padded * 2 * HEAD_DIM // SF_VEC), torch.uint8)
    q_mult = empty((batch, num_queries, heads_q), torch.float32)
    q_seed = empty((batch, num_queries, heads_q, SEED_WIDTH), torch.bfloat16)
    if v3:
        # The third version reads K and V from the packed slots.
        k4 = k_sf = v4 = empty((1,), torch.uint8)
    else:
        k4 = empty((batch, num_keys, heads_k, HEAD_DIM), torch.uint8)
        k_sf = empty((batch, heads_k, keys_padded * 2 * HEAD_DIM // SF_VEC), torch.uint8)
        v4 = empty((batch, num_keys, heads_k, HEAD_DIM), torch.uint8)
    k_bias16 = empty((batch, heads_q, keys_padded, SEED_WIDTH), torch.bfloat16)
    v_scale = empty((batch, heads_k, HEAD_DIM), torch.float32)
    q_sums = empty((heads_q, query_chunks, HEAD_DIM), torch.float32)
    k_sums = empty((heads_k, key_chunks, HEAD_DIM), torch.float32)
    v_max = empty((heads_k, key_chunks, HEAD_DIM), torch.float32)
    q_row_max = empty((heads_q,), torch.float32)
    k_row_max = empty((heads_k,), torch.float32)

    key = (group, _get_gpu_arch(device), False)
    kernels = _PREPARE_CACHE.get(key)
    padded = torch.tensor([PADDED_KEY_BIAS], dtype=torch.float32)
    padded_high = padded.bfloat16()
    padded_low = (padded - padded_high.float()).bfloat16()
    padded_bits = tuple(int(x.view(torch.int16).item()) & 0xFFFF for x in (padded_high, padded_low))
    stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
    scale = cute_typing.Float32(HEAD_DIM**-0.5)

    def words(tensor):
        return _cute_view(tensor.view(torch.int32))

    q_mean = empty((heads_q, HEAD_DIM), torch.float32)
    k_mean = empty((heads_k, HEAD_DIM), torch.float32)
    if bias_in_values:
        # The bias of every key and the largest one of each KV head; the value tiles.
        key_bias = empty((num_keys, heads_k), torch.float32)
        bias_max = empty((heads_k,), torch.float32)
        if not v3:
            v4 = empty((batch, heads_k, HEAD_DIM + SUM_ROWS, keys_padded), torch.uint8)
        unused_rows = empty((SEED_WIDTH,), torch.bfloat16)
        # Balanced operands: the query statistics read every `step`-th query.
        step = -(-num_queries // QUERY_SAMPLES) if balanced else 1
        sampled = -(-num_queries // step)
        q_head_stats = empty((heads_q, 3, HEAD_DIM), torch.float32)
        basis = empty((heads_k, 4, HEAD_DIM) if balanced else (4,), torch.float32)
        pair_moments = empty(
            (heads_k, group + 1, 3, HEAD_DIM // 2) if balanced else (4,), torch.float32
        )
        # The queries are packed with the rotation on the tensor cores when every CTA of that
        # kernel (one per SM, shared by the KV heads) gets enough tiles: with fewer it only
        # keeps the SMs from the kernels of the second stream (measured break-even on GB200).
        query_pack_ctas = 1
        queries_on_tensor_cores = False
        if balanced:
            query_pack_ctas = max(
                1, torch.cuda.get_device_properties(device).multi_processor_count // heads_k
            )
            query_tiles_per_cta = group * -(-num_queries // TILE) // query_pack_ctas
            queries_on_tensor_cores = query_tiles_per_cta >= QUERY_PACK_MIN_TILES
        wide_qk = v3 and _wide_qk(device, heads_q, num_queries, num_keys)
        key = (group, _get_gpu_arch(device), True, balanced, v3, queries_on_tensor_cores, wide_qk)
        kernels = _PREPARE_CACHE.get(key)
        # Once the centers are known, the keys and the values depend on nothing the queries
        # produce: they run on a second stream, joined before returning.
        main_stream = torch.cuda.current_stream(device)
        side = _side_stream(device)
        side_stream = cuda_driver.CUstream(side.cuda_stream)
        # Arrivals of the CTAs of the pair moments (per KV head), of the query statistics (per
        # query head) and of the key statistics (per KV head): the last CTA of each takes the
        # next step. Each range of counters starts 16 bytes aligned.
        query_counters = heads_k + -heads_k % 4
        key_counters = query_counters + heads_q + -heads_q % 4
        counters = _arrival_counters(device, key_counters + heads_k)
        if balanced:
            # The statistics kernels of balanced operands: CTAs per head, each with its own
            # statistics to combine, at most one per SM over all heads.
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            tile_rows = fmha_plpa_prepare.MMA_ROWS
            query_ctas = max(1, min(sms // heads_q, -(-sampled // tile_rows)))
            key_ctas = max(1, min(sms // heads_k, -(-num_keys // tile_rows)))
            q_stats = empty((heads_q, query_ctas, 3, HEAD_DIM), torch.float32)
            k_stats = empty((heads_k, key_ctas, 3, HEAD_DIM), torch.float32)
            bias_ends = empty(
                (((heads_k * (2 * key_ctas + num_keys) + 3) // 4) * 4 + heads_k * num_keys,),
                torch.float32,
            )
            order = empty((heads_k, num_keys) if v3 else (1,), torch.int32)
            if v3:
                block_counts = empty(
                    (heads_k, -(-num_keys // fmha_plpa_prepare.PARTITION_ROWS)), torch.int32
                )
                local_ranks = empty((heads_k, num_keys), torch.int32)
            key_bias = bias_ends[((heads_k * (2 * key_ctas + num_keys) + 3) // 4) * 4 :].view(
                num_keys, heads_k
            )
        else:
            q_stats = empty((heads_q, -(-sampled // TILE), 3, HEAD_DIM), torch.float32)
            k_stats = empty((heads_k, keys_padded // TILE, 3, HEAD_DIM), torch.float32)
            bias_ends = empty((heads_k, 2), torch.float32)
        if v3:
            packed_kv, kv_bound = _packed_kv_buffers(batch, num_keys, heads_k, device)
            # Per (KV head, tile), what the key packing knows of the tile's key bound.
            key_partials = empty(
                (heads_k, keys_padded // TILE, fmha_plpa_prepare.KEY_PARTIALS), torch.int32
            )
        key_gaps = []
        for b in range(batch):
            q_size, k_size = (num_queries, heads_q), (num_keys, heads_k)
            sampled_size = (sampled, heads_q)
            maxima = (_cute_view(q_row_max), _cute_view(k_row_max))
            bias = (_cute_view(key_bias), _cute_view(bias_max))
            launches = (
                (
                    "pair_moments",
                    (lambda: fmha_plpa_prepare.PlpaPreparePairMoments(group)) if balanced else None,
                    (
                        _cute_view(q[b]),
                        _cute_view(k[b]),
                        _cute_view(pair_moments),
                        _cute_view(basis),
                        _cute_view(counters[:heads_k]),
                        (num_queries, heads_q, num_keys, heads_k),
                        stream,
                    ),
                ),
                (
                    "statistics",
                    (lambda: fmha_plpa_prepare.PlpaPrepareQueryStatistics(group))
                    if balanced
                    else (lambda: fmha_plpa_prepare.PlpaPrepareRotatedStatistics(group, balanced)),
                    (
                        _cute_view(q[b]),
                        _cute_view(q_stats),
                        _cute_view(basis),
                        _cute_view(q_head_stats),
                        _cute_view(counters[query_counters : query_counters + heads_q]),
                        sampled_size,
                        step,
                        query_ctas,
                        stream,
                    )
                    if balanced
                    else (
                        _cute_view(q[b]),
                        _cute_view(q_stats),
                        _cute_view(basis),
                        sampled_size,
                        step,
                        stream,
                    ),
                ),
                (
                    "query_head_statistics",
                    # The query statistics of balanced operands combine their tiles themselves.
                    None
                    if balanced
                    else lambda: fmha_plpa_prepare.PlpaPrepareQueryHeadStatistics(group),
                    (
                        _cute_view(q_stats),
                        _cute_view(q_head_stats),
                        _cute_view(bias_ends),
                        sampled_size,
                        stream,
                    ),
                ),
                (
                    "key_statistics",
                    (
                        lambda: fmha_plpa_prepare.PlpaPrepareKeyCenters(
                            group, GROUP_CENTER_SHARE, KEY_BIAS_SPAN, zero_bound=True, partition=v3
                        )
                    )
                    if balanced
                    else lambda: fmha_plpa_prepare.PlpaPrepareKeyStatistics(
                        group, GROUP_CENTER_SHARE, balanced
                    ),
                    (
                        _cute_view(k[b]),
                        _cute_view(k_stats),
                        _cute_view(bias_ends),
                        _cute_view(q_head_stats),
                        _cute_view(basis),
                        _cute_view(counters[key_counters : key_counters + heads_k]),
                        _cute_view(q_mean),
                        _cute_view(k_mean),
                        *maxima,
                        _cute_view(bias_max),
                        _cute_view(v_scale[b]),
                        _cute_view(order),
                        (sampled, heads_q, num_keys, heads_k),
                        scale,
                        0,
                        key_ctas,
                        stream,
                    )
                    if balanced
                    else (
                        _cute_view(k[b]),
                        _cute_view(k_stats),
                        _cute_view(q_head_stats),
                        _cute_view(bias_ends),
                        _cute_view(basis),
                        k_size,
                        sampled,
                        stream,
                    ),
                ),
                (
                    "centers",
                    # The key statistics of balanced operands compute the centers themselves.
                    None
                    if balanced
                    else lambda: fmha_plpa_prepare.PlpaPrepareCenters(
                        group, GROUP_CENTER_SHARE, KEY_BIAS_SPAN
                    ),
                    (
                        _cute_view(q_head_stats),
                        _cute_view(k_stats),
                        _cute_view(bias_ends),
                        _cute_view(q_mean),
                        _cute_view(k_mean),
                        *maxima,
                        _cute_view(bias_max),
                        _cute_view(v_scale[b]),
                        # Not written (operands of the third version are balanced).
                        _cute_view(bias_max),
                        (sampled, heads_q, num_keys, heads_k),
                        scale,
                        stream,
                    ),
                ),
                (
                    "partition_counts",
                    (lambda: fmha_plpa_prepare.PlpaPartitionCounts()) if v3 else None,
                    (
                        _cute_view(bias_ends),
                        _cute_view(block_counts.view(-1)),
                        _cute_view(local_ranks.view(-1)),
                        _cute_view(key_bias.view(-1)),
                        num_keys,
                        heads_k,
                        key_ctas,
                        -(-num_keys // fmha_plpa_prepare.PARTITION_ROWS),
                        scale,
                        side_stream,
                    )
                    if v3
                    else (),
                ),
                (
                    "partition_order",
                    (lambda: fmha_plpa_prepare.PlpaPartitionOrder()) if v3 else None,
                    (
                        _cute_view(block_counts.view(-1)),
                        _cute_view(local_ranks.view(-1)),
                        _cute_view(order.view(-1)),
                        num_keys,
                        heads_k,
                        -(-num_keys // fmha_plpa_prepare.PARTITION_ROWS),
                        side_stream,
                    )
                    if v3
                    else (),
                ),
                (
                    "keys",
                    (
                        lambda: fmha_plpa_prepare.PlpaPrepareBalancedKeys(
                            group, PAIR_KEY_GAIN, KEY_SCALE_FITS, packed=v3, wide_qk=wide_qk
                        )
                    )
                    if balanced
                    else (
                        lambda: fmha_plpa_prepare.PlpaPrepareFittedKeys(
                            group, PAIR_KEY_GAIN, KEY_SCALE_FITS
                        )
                    ),
                    (
                        _cute_view(k[b]),
                        # With `v3` the keys go straight to the slots of this batch element.
                        words(packed_kv.view(batch, -1)[b] if v3 else k4[b]),
                        _cute_view(key_partials) if v3 else words(k_sf[b]),
                        *([_cute_view(order)] if balanced else []),
                        *bias,
                        _cute_view(k_mean),
                        _cute_view(q_mean),
                        *maxima,
                        _cute_view(basis),
                        k_size,
                        scale,
                        side_stream,
                    ),
                ),
                (
                    "largest",
                    lambda: fmha_plpa_prepare.PlpaPrepareWeightedLargest(balanced),
                    (_cute_view(v[b]), *bias, _cute_view(v_scale[b]), k_size, side_stream),
                ),
                (
                    "values",
                    (lambda: fmha_plpa_prepare.PlpaPreparePackedValueTiles())
                    if v3
                    else (lambda: fmha_plpa_prepare.PlpaPrepareValueTiles(balanced)),
                    (
                        _cute_view(v[b]),
                        words(packed_kv.view(batch, -1)[b]),
                        _cute_view(key_partials),
                        _cute_view(order),
                        _cute_view(kv_bound),
                        *bias,
                        _cute_view(v_scale[b]),
                        k_size,
                        cute_typing.Int32(b * heads_k * (keys_padded // TILE)),
                        side_stream,
                    )
                    if v3
                    else (
                        _cute_view(v[b]),
                        words(v4[b]),
                        *bias,
                        _cute_view(v_scale[b]),
                        k_size,
                        side_stream,
                    ),
                ),
                (
                    "queries",
                    (lambda: fmha_plpa_prepare.PlpaPrepareQueriesMMA(group))
                    if queries_on_tensor_cores
                    else (lambda: fmha_plpa_prepare.PlpaPrepareBalancedQueries(group))
                    if balanced
                    else (lambda: fmha_plpa_prepare.PlpaPrepareQueries(group, seed=False)),
                    (
                        _cute_view(q[b]),
                        words(q4[b]),
                        words(q_sf[b]),
                        _cute_view(q_mult[b]),
                        _cute_view(q_mean),
                        *maxima,
                        _cute_view(basis),
                        q_size,
                        query_pack_ctas,
                        stream,
                    )
                    if queries_on_tensor_cores
                    else (
                        _cute_view(q[b]),
                        words(q4[b]),
                        words(q_sf[b]),
                        _cute_view(q_mult[b]),
                        words(unused_rows),
                        _cute_view(q_mean),
                        *maxima,
                        _cute_view(basis),
                        q_size,
                        stream,
                    ),
                ),
            )
            if kernels is None:
                logger.info(f"Compiling the CuTe DSL PLPA prepare kernels for {key} ...")
                kernels = {
                    name: cute.compile(make(), *args)
                    for name, make, args in launches
                    if make is not None
                }
                _PREPARE_CACHE[key] = kernels
            if b > 0:
                # This batch's statistics overwrite buffers the previous batch's keys read.
                main_stream.wait_stream(side)
            for name, make, args in launches:
                if make is None:
                    continue
                if name == ("partition_counts" if v3 else "keys"):
                    # Fork after the centers, the last launch both branches depend on. The
                    # second stream's kernels go first: the queries' grid would take every SM.
                    side.wait_stream(main_stream)
                kernels[name](*args)
            if balanced and bias_in_values and not v3:
                # Distance of each key's projection from its KV head's strongest one, in the
                # units of the scores (the order in which `plpa_pack_v3` groups the keys).
                strongest = bias_ends[: heads_k * key_ctas * 2].view(heads_k, key_ctas, 2)[:, 0, 0]
                raw = bias_ends[
                    heads_k * key_ctas * 2 : heads_k * key_ctas * 2 + heads_k * num_keys
                ].view(heads_k, num_keys)
                key_gaps.append(((strongest[:, None] - raw) * HEAD_DIM**-0.5).transpose(0, 1))
        unused_bias = empty((batch, heads_q, keys_padded), torch.float32)
        prepared = PlpaInputs(
            q=q,
            k=k,
            v_unit=v,
            q4=q4,
            q_sf=q_sf,
            k4=k4,
            k_sf=k_sf,
            v4=v4,
            v_sf=empty((1,), torch.uint8),
            q_mult=q_mult,
            q_shift=q_mult,
            k_bias=unused_bias,
            q_seed=unused_rows,
            k_bias16=unused_rows,
            v_scale=v_scale,
            scale=HEAD_DIM**-0.5,
            pair=True,
            pv_fp8=True,
            unit_scores=True,
            bias_in_values=True,
            balanced=balanced,
            key_gap=torch.stack(key_gaps) if key_gaps else None,
        )
        if v3:
            # The query tail is packed on the stream of the queries.
            packed_q4, packed_qsf = _pack_query_tail(q4, q_sf, heads_k, main_stream)
            prepared = replace(
                prepared,
                packed_kv=packed_kv,
                kv_bound=kv_bound,
                packed_q4=packed_q4,
                packed_qsf=packed_qsf,
                wide_qk=wide_qk,
            )
        main_stream.wait_stream(side)
        return prepared
    for b in range(batch):
        q_size, k_size = (num_queries, heads_q), (num_keys, heads_k)
        maxima = (_cute_view(q_row_max), _cute_view(k_row_max))
        launches = (
            (
                "sums",
                lambda: fmha_plpa_prepare.PlpaPrepareSums(False),
                (_cute_view(q[b]), _cute_view(q_sums), _cute_view(q_row_max), q_size, stream),
            ),
            (
                "sums",
                None,
                (_cute_view(k[b]), _cute_view(k_sums), _cute_view(k_row_max), k_size, stream),
            ),
            (
                "largest",
                lambda: fmha_plpa_prepare.PlpaPrepareSums(True),
                (_cute_view(v[b]), _cute_view(v_max), _cute_view(k_row_max), k_size, stream),
            ),
            (
                "means",
                lambda: fmha_plpa_prepare.PlpaPrepareMeans(),
                (
                    _cute_view(q_sums),
                    _cute_view(k_sums),
                    _cute_view(v_max),
                    _cute_view(q_mean),
                    _cute_view(k_mean),
                    _cute_view(v_scale[b]),
                    (num_queries, heads_q, num_keys, heads_k),
                    stream,
                ),
            ),
            (
                "row_max",
                lambda: fmha_plpa_prepare.PlpaPrepareRowMax(),
                (_cute_view(q[b]), _cute_view(q_mean), _cute_view(q_row_max), q_size, stream),
            ),
            (
                "row_max",
                None,
                (_cute_view(k[b]), _cute_view(k_mean), _cute_view(k_row_max), k_size, stream),
            ),
            (
                "queries",
                lambda: fmha_plpa_prepare.PlpaPrepareQueries(group),
                (
                    _cute_view(q[b]),
                    words(q4[b]),
                    words(q_sf[b]),
                    _cute_view(q_mult[b]),
                    words(q_seed[b]),
                    _cute_view(q_mean),
                    *maxima,
                    _cute_view(empty((4,), torch.float32)),
                    q_size,
                    stream,
                ),
            ),
            (
                "keys",
                lambda: fmha_plpa_prepare.PlpaPrepareKeys(group, PAIR_KEY_GAIN, padded_bits),
                (
                    _cute_view(k[b]),
                    words(k4[b]),
                    words(k_sf[b]),
                    words(k_bias16[b]),
                    _cute_view(k_mean),
                    _cute_view(q_mean),
                    *maxima,
                    k_size,
                    scale,
                    stream,
                ),
            ),
            (
                "values",
                lambda: fmha_plpa_prepare.PlpaPrepareValues(),
                (_cute_view(v[b]), words(v4[b]), _cute_view(v_scale[b]), k_size, stream),
            ),
        )
        if kernels is None:
            logger.info(f"Compiling the CuTe DSL PLPA prepare kernels for {key} ...")
            kernels = {
                name: cute.compile(make(), *args)
                for name, make, args in launches
                if make is not None
            }
            _PREPARE_CACHE[key] = kernels
        for name, _, args in launches:
            kernels[name](*args)
    # Operands of the variants with exact keys: allocated, never read by this one.
    unused_scales = empty((1,), torch.uint8)
    unused_bias = empty((batch, heads_q, keys_padded), torch.float32)
    return PlpaInputs(
        q=q,
        k=k,
        v_unit=v,
        q4=q4,
        q_sf=q_sf,
        k4=k4,
        k_sf=k_sf,
        v4=v4,
        v_sf=unused_scales,
        q_mult=q_mult,
        q_shift=q_mult,
        k_bias=unused_bias,
        q_seed=q_seed,
        k_bias16=k_bias16,
        v_scale=v_scale,
        scale=HEAD_DIM**-0.5,
        pair=True,
        pv_fp8=True,
        unit_scores=True,
    )


def bench_prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    n: int = 1,
    pair: bool = False,
    pv_fp8: bool = False,
    tc_bias: bool | None = None,
    exact_score_only: bool = False,
    v2: bool = False,
    v3: bool = False,
    bias_in_values: bool = False,
) -> Callable[[], None]:
    """Prepare (B, S, H, D) BF16 inputs and return a function that issues only the kernel
    launch: `n` exact keys per tile, or the paired variant (then `n` must be 0)."""
    if q.shape[2:] != (num_heads, head_dim) or k.shape[2:] != (num_kv_heads, head_dim):
        raise ValueError(f"Inputs q {tuple(q.shape)}, k {tuple(k.shape)} do not match the heads.")
    inputs = plpa_produce(
        q, k, v, pair, pv_fp8, unit_scores=v2, bias_in_values=bias_in_values, balanced=v3
    )
    if v3:
        inputs = plpa_pack_v3(inputs)
    out = torch.empty_like(q)
    return lambda: cute_dsl_fmha_plpa_fwd(
        inputs,
        out,
        exact_keys=n,
        tc_bias=tc_bias,
        exact_score_only=exact_score_only,
        v2=v2,
        v3=v3,
    )
