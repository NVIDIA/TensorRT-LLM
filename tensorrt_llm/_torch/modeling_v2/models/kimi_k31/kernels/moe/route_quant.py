# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Device helpers of the Kimi K3.1 sharded MoE front (``moe_front``), in CuTe DSL; the routing
weights follow the TRTLLM-Gen runner's in-kernel routing (MXFP8 and NVFP4).

Routing and MXFP8 quantization, bit for bit against the engine's kernels:

* routing (the TRTLLM-Gen MoE runners' in-kernel one-group DeepSeek-V3 routing, ``routingCustom`` SigmoidBias +
  ScaledSumNormalize, which the target runs at attention TP): ``sigmoid(logit) = 0.5 * tanhf(0.5 * logit) + 0.5``;
  the 16 experts with the largest score ``sigmoid + bias`` (FP32), in descending order, ties to the lower expert id;
  weights ``bf16(recovered * scale / sum)`` in FP32 with round-to-nearest multiply and division, where
  ``recovered = score - bias`` is the sigmoid as the runner recovers it from the score it kept through the top-k
  and ``sum`` the xor-butterfly warp sum of the 16 recovered values (lanes 16-31 contribute 0). The fused C++ op
  ``kimi_k3_noaux_tc_mxfp8_quant`` instead rounds the FP64 quotient of the true sigmoids once, which differs from
  the runner in about 1 of 10^5 weights;
* quantization: MXFP8 (e4m3) with one UE8M0 scale per 32 elements in the linear [M, 112] layout,
  the recipe of ``cvt_warp_fp16_to_mxfp8`` (scale rounded up from ``amax / 448``).

The selection: one warp holds 28 keys per lane, each lane sorts its six largest, and the 16 winners come out of 16
rounds of ``redux.sync.max`` over the lanes' heads plus ``redux.sync.min`` over the candidate ids of the lanes holding
that maximum (the tie-break); the winner's lane shifts its list.

Also the layout of the front's head workspace: an MNNVL multicast (Lamport) buffer whose empty word is ``0x80000000``
(fp32 -0.0, never a pushed word: pushed values have -0.0 replaced by +0.0), two buffers alternating between calls.
Buffer words: ``[buffer][token < 8][rank < W][latent 4*H/(8W) words | logits 4*E/(4W) words]``, then the router
logits' split-K partials ``[buffer][token][rank][cluster rank][expert of the rank]``.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import dsl_user_op
from cutlass.experimental import primitives as prims

NUM_EXPERTS = 896
TOP_K = 16
HIDDEN_SIZE = 3584  # the routed latent
THREADS = HIDDEN_SIZE // 8  # one 8-element vector per thread in a quantization CTA
KEYS_PER_LANE = NUM_EXPERTS // 32
FULL_MASK = 0xFFFFFFFF
REMOVED_KEY = -(2**31)  # below the key of every float
NO_CANDIDATE = 0x7FFFFFFF
LANE_LIST = 6  # sorted keys each lane keeps for the fast selection rounds

assert NUM_EXPERTS % 32 == 0 and NUM_EXPERTS == 2 * THREADS and TOP_K <= 32


# =============================================================================
# PTX the C++ reference uses, emitted verbatim so the results match bit for bit.
# =============================================================================
def _asm(result_type, operands, text, constraints, *, loc, ip):
    from cutlass._mlir.dialects import llvm as _llvm

    return _llvm.inline_asm(
        result_type,
        [op.ir_value(loc=loc, ip=ip) for op in operands],
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def rcp_approx_ftz(a, *, loc=None, ip=None):
    """``rcp.approx.ftz.f32`` (``reciprocal_approximate_ftz``); never constant-folded."""
    from cutlass._mlir.extras import types as _T

    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(a)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def cvt_rp_satfinite_ue8m0(a, *, loc=None, ip=None):
    """UE8M0 byte of ``a`` rounded toward +inf, saturated to finite (``__nv_cvt_float_to_e8m0``)."""
    from cutlass._mlir.extras import types as _T

    pair = cutlass.Int16(
        _asm(
            _T.i16(),
            [cutlass.Float32(a), cutlass.Float32(a)],
            "cvt.rp.satfinite.ue8m0x2.f32 $0, $1, $2;",
            "=h,f,f",
            loc=loc,
            ip=ip,
        )
    )
    return cutlass.Int32(pair) & cutlass.Int32(0xFF)


@dsl_user_op
def cvt_rn_satfinite_e4m3x2(hi, lo, *, loc=None, ip=None):
    """Two e4m3 bytes, ``lo`` in bits 0-7 and ``hi`` in bits 8-15 (``__nv_fp8x2_e4m3(float2)``)."""
    from cutlass._mlir.extras import types as _T

    pair = cutlass.Int16(
        _asm(
            _T.i16(),
            [cutlass.Float32(hi), cutlass.Float32(lo)],
            "cvt.rn.satfinite.e4m3x2.f32 $0, $1, $2;",
            "=h,f,f",
            loc=loc,
            ip=ip,
        )
    )
    return cutlass.Int32(pair) & cutlass.Int32(0xFFFF)


@dsl_user_op
def _biased_score_and_recovered(sig, bias, *, loc=None, ip=None):
    """``(sig + bias, (sig + bias) - bias)`` with round-to-nearest FP32 add and subtract (never
    reassociated): the runner's selection score and the sigmoid it recovers from it."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    res = _asm(
        _llvm.StructType.get_literal([_T.f32(), _T.f32()]),
        [cutlass.Float32(sig), cutlass.Float32(bias)],
        "{\nadd.rn.f32 $0, $2, $3;\nsub.rn.f32 $1, $0, $3;\n}",
        "=&f,=f,f,f",
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(_llvm.extractvalue(_T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(_llvm.extractvalue(_T.f32(), res, [1], loc=loc, ip=ip)),
    )


# =============================================================================
# Routing
# =============================================================================
def sigmoid_accurate(x):
    """``0.5f * tanhf(0.5f * x) + 0.5f`` with the accurate libdevice ``tanhf``. Both scalings by
    0.5 are exact, so contracting the outer multiply-add into an FMA cannot change the result."""
    half = cutlass.Float32(0.5)
    return half * cute.math.tanh(half * x, fastmath=False) + half


def route_key_and_recovered(logit, bias):
    """``(selection key, recovered sigmoid)`` of one expert of one token from its FP32 router logit and
    correction bias, as the runner's routing forms them: the key orders ``sigmoid + bias``, the recovered
    sigmoid ``(sigmoid + bias) - bias`` is what the routing weight is computed from."""
    score, recovered = _biased_score_and_recovered(sigmoid_accurate(logit), bias)
    return selection_key(score), recovered


def selection_key(score):
    """Int32 whose signed order is the order ``cub::Traits<float>::TwiddleIn`` gives the bits of
    ``score`` as unsigned integers (the C++ top-k's comparison key)."""
    bits = score.bitcast(cutlass.Int32)
    return bits ^ ((bits >> cutlass.Int32(31)) & cutlass.Int32(0x7FFFFFFF))


def _select_i32(pred, a, b):
    return cutlass.Int32(cutlass.select_(pred, a, b))


def _round_winner(head, head_slot, lane):
    """One selection round: the largest head over the warp, the lowest expert id among equal heads.
    Returns (winner id, this lane's candidate id)."""
    top = prims.redux_sync(head, prims.ReductionKind.MAX, FULL_MASK)
    candidate = _select_i32(
        head == top, head_slot * cutlass.Int32(32) + lane, cutlass.Int32(NO_CANDIDATE)
    )
    return prims.redux_sync(candidate, prims.ReductionKind.MIN, FULL_MASK), candidate


def _load_lane_keys(s_key, lane):
    return [s_key.load(idx=lane + cutlass.Int32(32 * slot)) for slot in range(KEYS_PER_LANE)]


@cute.jit
def _rounds_exact(s_key, lane):
    """The 16 rounds over all 28 keys of every lane in ``s_key`` (mutates popped slots in place).
    Returns the round-r winner in lane r."""
    expert = cutlass.Int32(0)
    for rank in cutlass.range(TOP_K, unroll=1):
        best = cutlass.Int32(s_key.load(idx=lane))
        best_slot = cutlass.Int32(0)
        for slot in cutlass.range(1, KEYS_PER_LANE, unroll=1):
            val = cutlass.Int32(s_key.load(idx=lane + slot * cutlass.Int32(32)))
            take = val > best
            best = _select_i32(take, val, best)
            best_slot = _select_i32(take, slot, best_slot)
        winner, candidate = _round_winner(best, best_slot, lane)
        expert = _select_i32(lane == rank, winner, expert)
        if candidate == winner:
            s_key.store(cutlass.Int32(REMOVED_KEY), idx=lane + best_slot * cutlass.Int32(32))
    return expert


def _lane_list(lane_keys):
    """The lane's LANE_LIST largest keys and their slots, descending, the lower slot first among equal
    keys (insertion with a strict comparison)."""
    values = [cutlass.Int32(REMOVED_KEY)] * LANE_LIST
    slots = [cutlass.Int32(0)] * LANE_LIST
    for slot, key in enumerate(lane_keys):
        above = [key > v for v in values]
        new_values = [_select_i32(above[0], key, values[0])]
        new_slots = [_select_i32(above[0], cutlass.Int32(slot), slots[0])]
        for i in range(1, LANE_LIST):
            new_values.append(
                _select_i32(above[i - 1], values[i - 1], _select_i32(above[i], key, values[i]))
            )
            new_slots.append(
                _select_i32(
                    above[i - 1], slots[i - 1], _select_i32(above[i], cutlass.Int32(slot), slots[i])
                )
            )
        values, slots = new_values, new_slots
    return values, slots


def _rounds_from_lists(lane_keys, lane):
    """The 16 rounds over each lane's sorted list of its LANE_LIST largest keys, a pop being a shift.
    Returns (the round-r winner in lane r, nonzero in a lane whose list ran empty before a round)."""
    values, slots = _lane_list(lane_keys)
    expert = cutlass.Int32(0)
    emptied = cutlass.Int32(0)
    for rank in range(TOP_K):
        if rank > 0:
            emptied = emptied | _select_i32(
                values[0] == cutlass.Int32(REMOVED_KEY), cutlass.Int32(1), cutlass.Int32(0)
            )
        winner, candidate = _round_winner(values[0], slots[0], lane)
        expert = _select_i32(lane == cutlass.Int32(rank), winner, expert)
        if rank < TOP_K - 1:
            popped = candidate == winner
            for i in range(LANE_LIST - 1):
                values[i] = _select_i32(popped, values[i + 1], values[i])
                slots[i] = _select_i32(popped, slots[i + 1], slots[i])
            values[-1] = _select_i32(popped, cutlass.Int32(REMOVED_KEY), values[-1])
    return expert, emptied


@dsl_user_op
def _mul_rn_f32(a, b, *, loc=None, ip=None):
    from cutlass._mlir.extras import types as _T

    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(a), cutlass.Float32(b)], "mul.rn.f32 $0, $1, $2;", "=f,f,f",
             loc=loc, ip=ip)
    )  # fmt: skip


@dsl_user_op
def _div_rn_f32(a, b, *, loc=None, ip=None):
    from cutlass._mlir.extras import types as _T

    return cutlass.Float32(
        _asm(_T.f32(), [cutlass.Float32(a), cutlass.Float32(b)], "div.rn.f32 $0, $1, $2;", "=f,f,f",
             loc=loc, ip=ip)
    )  # fmt: skip


@dsl_user_op
def cvt_rn_bf16_f32(a, *, loc=None, ip=None):
    """bf16 bits of an fp32 value, round to nearest even."""
    from cutlass._mlir.extras import types as _T

    return cutlass.Int16(
        _asm(_T.i16(), [cutlass.Float32(a)], "cvt.rn.bf16.f32 $0, $1;", "=h,f", loc=loc, ip=ip)
    )


@cute.jit
def _routing_weight(s_recovered, expert, lane, routed_scaling_factor):
    """bf16 bits of the runner's routing weight ``recovered * scale / sum``: FP32, round-to-nearest
    multiply and division, ``sum`` the xor butterfly over the warp (``cg::reduce`` order) of the 16
    recovered sigmoids, lanes 16-31 contributing 0; then round to nearest BF16."""
    selected = lane < cutlass.Int32(TOP_K)
    rec = cutlass.Float32(
        cutlass.select_(selected, s_recovered.load(idx=expert), cutlass.Float32(0.0))
    )
    total = rec
    for offset in (16, 8, 4, 2, 1):
        total = total + cute.arch.shuffle_sync_bfly(total, offset=offset)
    return cvt_rn_bf16_f32(
        _div_rn_f32(_mul_rn_f32(rec, cutlass.Float32(routed_scaling_factor)), total)
    )


@cute.jit
def top16_warp(s_key, s_sigmoid, lane, routed_scaling_factor):
    """Top-16 experts of one token and their routing weights, computed by one whole warp.

    ``s_key`` (Int32 [896]) and ``s_sigmoid`` (Float32 [896], the recovered sigmoids), both from
    :func:`route_key_and_recovered`, hold the token in shared memory. Returns ``(expert_id,
    weight_bf16_bits)``; lane r < 16 holds the rank-r expert, the other lanes hold garbage. All 32
    lanes must call it together.

    Each lane first sorts its LANE_LIST largest keys, so a round costs two ``redux.sync`` and a
    shift. A lane can hold more of the winners than that (P ~ 1.4e-5 per lane for random keys); the
    warp then redoes the rounds over all 28 keys per lane, so the result is always exact.
    """
    lane_keys = _load_lane_keys(s_key, lane)
    expert, emptied = _rounds_from_lists(lane_keys, lane)
    if prims.vote_sync(FULL_MASK, emptied != cutlass.Int32(0), prims.VoteSync.ANY):
        expert = _rounds_exact(s_key, lane)
    return expert, _routing_weight(s_sigmoid, expert, lane, routed_scaling_factor)


# =============================================================================
# MXFP8 quantization
# =============================================================================
def mxfp8_quant_vec8(words):
    """MXFP8 of eight bf16 values given as four Int32 words (element 2i in the low half of word i).

    The four consecutive lanes that share one 32-element scale must call it together. Returns
    ``(q_lo, q_hi, sf_byte)``: the e4m3 bytes of elements 0-3 and 4-7 (element order, little
    endian) and the UE8M0 scale byte of the lane's group.
    """
    values = []
    for w in words:
        values.append((w << cutlass.Int32(16)).bitcast(cutlass.Float32))
        values.append((w & cutlass.Int32(-65536)).bitcast(cutlass.Float32))
    amax = cute.arch.fmax(cute.math.abs(values[0]), cute.math.abs(values[1]))
    for v in values[2:]:
        amax = cute.arch.fmax(amax, cute.math.abs(v))
    for offset in (1, 2):
        amax = cute.arch.fmax(cute.arch.shuffle_sync_bfly(amax, offset=offset), amax)

    sf_byte = cvt_rp_satfinite_ue8m0(amax * rcp_approx_ftz(cutlass.Float32(448.0)))
    # static_cast<float>(__nv_fp8_e8m0): 2^(byte - 127), with byte 0 the fp32 denormal 2^-127.
    sf_bits = cutlass.Int32(
        cutlass.select_(
            sf_byte == cutlass.Int32(0), cutlass.Int32(0x00400000), sf_byte << cutlass.Int32(23)
        )
    )
    sf_bits = cutlass.Int32(
        cutlass.select_(sf_byte == cutlass.Int32(0xFF), cutlass.Int32(0x7FFFFFFF), sf_bits)
    )
    out_scale = cutlass.Float32(
        cutlass.select_(
            amax != cutlass.Float32(0.0),
            rcp_approx_ftz(sf_bits.bitcast(cutlass.Float32)),
            cutlass.Float32(0.0),
        )
    )
    pairs = [
        cvt_rn_satfinite_e4m3x2(values[2 * i + 1] * out_scale, values[2 * i] * out_scale)
        for i in range(4)
    ]
    q_lo = pairs[0] | (pairs[1] << cutlass.Int32(16))
    q_hi = pairs[2] | (pairs[3] << cutlass.Int32(16))
    return q_lo, q_hi, sf_byte


# =============================================================================
# NVFP4 quantization (the TRTLLM-Gen NVFP4 runner's input)
# =============================================================================
NVFP4_SF_VEC_SIZE = 16


@dsl_user_op
def cvt_rn_satfinite_e2m1x8(v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None):
    """Eight e2m1 nibbles, element ``i`` in bits ``4 i .. 4 i + 3`` (``fp32_vec_to_e2m1(float2 (&)[4])``)."""
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Float32(v) for v in (v0, v1, v2, v3, v4, v5, v6, v7)],
            "{\n"
            ".reg .b8 byte0;\n"
            ".reg .b8 byte1;\n"
            ".reg .b8 byte2;\n"
            ".reg .b8 byte3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 byte0, $2, $1;\n"
            "cvt.rn.satfinite.e2m1x2.f32 byte1, $4, $3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 byte2, $6, $5;\n"
            "cvt.rn.satfinite.e2m1x2.f32 byte3, $8, $7;\n"
            "mov.b32 $0, {byte0, byte1, byte2, byte3};\n"
            "}",
            "=r,f,f,f,f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
    )


def e4m3_byte_to_f32(byte):
    """``static_cast<float>(__nv_fp8_e4m3)`` of a non-negative finite E4M3 byte (exact)."""
    exp = (byte >> cutlass.Int32(3)) & cutlass.Int32(15)
    man = byte & cutlass.Int32(7)
    normal = ((exp + cutlass.Int32(120)) << cutlass.Int32(23)) | (man << cutlass.Int32(20))
    # exponent field 0: man * 2^-9, an exact FP32 (2^-9 = 0x3B000000)
    sub = cutlass.Float32(man) * cutlass.Int32(0x3B000000).bitcast(cutlass.Float32)
    return cutlass.Float32(
        cutlass.select_(exp == cutlass.Int32(0), sub, normal.bitcast(cutlass.Float32))
    )


def nvfp4_quant_vec8(words, sf_scale):
    """NVFP4 of eight bf16 values given as four Int32 words (element 2i in the low half of word i), with the global
    scale ``sf_scale`` (FP32): ``cvt_warp_fp16_to_fp4<__nv_bfloat16, 16, false>`` (``quantize_with_block_size``, what
    the TRTLLM-Gen NVFP4 runner's ``fp4_quantize`` runs), the same instructions in the same order.

    The two consecutive lanes that share one 16-element scale must call it together. Returns ``(q, sf_byte)``: the
    e2m1 nibbles of elements 0-7 (element i in bits 4i..4i+3, little endian) and the E4M3 scale byte of the lane's
    group.
    """
    values = []
    for w in words:
        values.append((w << cutlass.Int32(16)).bitcast(cutlass.Float32))
        values.append((w & cutlass.Int32(-65536)).bitcast(cutlass.Float32))
    amax = cute.arch.fmax(cute.math.abs(values[0]), cute.math.abs(values[1]))
    for v in values[2:]:
        amax = cute.arch.fmax(amax, cute.math.abs(v))
    amax = cute.arch.fmax(cute.arch.shuffle_sync_bfly(amax, offset=1), amax)
    # SFValue = SFScaleVal * (vecMax * rcp(6)), rounded to E4M3 (RN, satfinite), back to FP32
    sf_value = _mul_rn_f32(sf_scale, _mul_rn_f32(amax, rcp_approx_ftz(cutlass.Float32(6.0))))
    sf_byte = cvt_rn_satfinite_e4m3x2(cutlass.Float32(0.0), sf_value) & cutlass.Int32(0xFF)
    sf_f32 = e4m3_byte_to_f32(sf_byte)
    # outputScale = vecMax != 0 ? rcp(SFValue * rcp(SFScaleVal)) : 0
    out_scale = cutlass.Float32(
        cutlass.select_(
            amax != cutlass.Float32(0.0),
            rcp_approx_ftz(_mul_rn_f32(sf_f32, rcp_approx_ftz(sf_scale))),
            cutlass.Float32(0.0),
        )
    )
    q = cvt_rn_satfinite_e2m1x8(*[_mul_rn_f32(v, out_scale) for v in values])
    return q, sf_byte


# =============================================================================
# Head workspace layout and its word helpers
# =============================================================================
M_MAX = 32  # token slots of the head workspace (launches of up to 32 rows)
BUFFERS = 2
EMPTY_WORD = -(2**31)  # 0x80000000: fp32 -0.0, never a pushed word


def slot_words(world: int) -> int:
    """Int32 words of one (token, rank) slot: the latent's 8-element vectors, then the logits'."""
    return (HIDDEN_SIZE // world // 8 + NUM_EXPERTS // world // 4) * 4


def buffer_words(world: int) -> int:
    return BUFFERS * M_MAX * world * slot_words(world)


FRONT_SPLIT = 8  # k3_moe_front's cluster size: its router rows reach the route CTAs as this many split-K partials


def partial_words() -> int:
    """Int32 words after the buffers: k3_moe_front's router logits as split-K partials,
    [buffer][token][rank][cluster rank][expert of the rank] (the same size for every world)."""
    return BUFFERS * M_MAX * FRONT_SPLIT * NUM_EXPERTS


def workspace_words(world: int) -> int:
    """The head workspace: the all-gather's buffers, then the front's router partials."""
    return buffer_words(world) + partial_words()


@dsl_user_op
def _pack_bf16x2(hi, lo, *, loc=None, ip=None):
    """(bf16(hi) << 16) | bf16(lo), round to nearest even (``__floats2bfloat162_rn``)."""
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass._mlir.extras import types as _T

    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(), [hi.ir_value(loc=loc, ip=ip), lo.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;", "=r,f,f", has_side_effects=False,
            is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )  # fmt: skip


def _sanitize_bf16x2(word):
    """-0.0 halves become +0.0 (the all-gather's sanitizeBf16Pair), so no word is 0x80000000."""
    word = cutlass.Int32(
        cutlass.select_(
            (word & cutlass.Int32(0xFFFF)) == cutlass.Int32(0x8000),
            word & cutlass.Int32(-65536),
            word,
        )
    )
    return cutlass.Int32(
        cutlass.select_(
            (word & cutlass.Int32(-65536)) == cutlass.Int32(-2147483648),
            word & cutlass.Int32(0xFFFF),
            word,
        )
    )


def _sanitize_f32(word):
    return cutlass.Int32(cutlass.select_(word == cutlass.Int32(EMPTY_WORD), cutlass.Int32(0), word))


@cute.jit
def _poll4(arr, idx):
    """Spin (no back-off) until none of the 4 words at idx is empty; returns them."""
    w0 = cutlass.Int32(EMPTY_WORD)
    w1 = cutlass.Int32(EMPTY_WORD)
    w2 = cutlass.Int32(EMPTY_WORD)
    w3 = cutlass.Int32(EMPTY_WORD)
    pending = cutlass.Boolean(True)
    while pending:
        v = arr.load(idx=idx, vector_size=4, alignment=16, is_volatile=True)
        w0 = cutlass.Int32(v[0])
        w1 = cutlass.Int32(v[1])
        w2 = cutlass.Int32(v[2])
        w3 = cutlass.Int32(v[3])
        empty = cutlass.Int32(EMPTY_WORD)
        pending = (w0 == empty) | (w1 == empty) | (w2 == empty) | (w3 == empty)
    return w0, w1, w2, w3


@dsl_user_op
def warp_inclusive_sum(value, *, loc=None, ip=None):
    """Inclusive prefix sum of an Int32 over the 32 lanes of a full warp (``shfl.sync.up``)."""
    from cutlass._mlir.extras import types as _T

    body = "".join(
        f"shfl.sync.up.b32 t|p, x, {off}, 0, 0xffffffff;\n@p add.s32 x, x, t;\n"
        for off in (1, 2, 4, 8, 16)
    )
    return cutlass.Int32(
        _asm(
            _T.i32(),
            [cutlass.Int32(value)],
            "{\n.reg .b32 x, t;\n.reg .pred p;\nmov.b32 x, $1;\n" + body + "mov.b32 $0, x;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )
