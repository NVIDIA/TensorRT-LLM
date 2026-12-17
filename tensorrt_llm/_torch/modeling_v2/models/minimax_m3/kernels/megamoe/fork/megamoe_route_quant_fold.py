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
# FORKED_FROM: tensorrt_llm/_torch/cute_dsl_kernels/megamoe_route_quant_fold.py@0d95ec46cc
"""One warp routes one decode token and quantizes its row, bit for bit the route-quant seat.

The MegaMoE-local backend's route-quant seat (``noaux_tc_fp4_quantize_stage_out``) runs one launch per decode layer:
CTA t routes token t with ``deepseek_v3_topk_block`` (single group, ``Fp32Weight``) and CTA M + t quantizes row t with
``cvt_warp_fp16_to_fp4<bf16, 16>`` (linear scale factors). The generation-phase token communication can do both
itself (``route_quant_fold``): its exchange CTAs route the rows of their top-k slice and its pushers route and quantize
the rows they push, so the seat's launch goes away. This module holds the per-warp device code both use; every
operation is the seat's instruction, so the results are the seat's bit for bit:

* sigmoid ``0.5 * tanhf(0.5 * x) + 0.5`` (libdevice ``tanhf``, FMA), plus the bias, rounded to nearest;
* the top-k over the packed keys ``(TwiddleIn(score + bias) << 32) | (65535 - expert)``: lane l holds experts
  ``32 i + l`` (i < 4), sorted with the seat's five-swap network, and each of the k rounds takes the warp maximum and
  shifts the winning lane's list, padding it with ``(-inf, expert 96 + l)`` as ``reduceTopK`` does;
* the routing weight ``s * c / (S + 1e-20)`` of ``noAuxTcRoutingWeight``: the FP32 quotient with its exactness test,
  else the FP64 expression; S is the butterfly sum (xor 16 .. 1) of ``cg::reduce``;
* the NVFP4 vector of 8 BF16 values: ``abs.bf16x2`` / ``max.bf16x2`` amax over the lane pair, the E4M3 scale
  ``e4m3(gs * (amax * rcp(6)))``, the output scale ``rcp(sf * rcp(gs))`` (0 for a zero amax) and
  ``cvt.rn.satfinite.e2m1x2``.
"""

import os
import struct
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

#: The seat's switch for its FP64-free routing weight; the fold runs only with the default (FP32 test, FP64 fallback).
NOAUX_TC_FP32_DISABLE_ENV = "TRTLLM_M31_DISABLE_NOAUX_TC_FP32"
#: Experts the fold routes over: the seat's 128-expert tier, four candidates a lane.
RQ_FOLD_EXPERTS = 128
RQ_FOLD_CHUNKS = RQ_FOLD_EXPERTS // 32
#: Top-k widths the fold routes (one lane per selected expert).
RQ_FOLD_MAX_TOPK = 32
#: BF16 elements per lane vector and per scale factor.
RQ_VEC = 8
RQ_SF_VEC = 16


def rq_fold_enabled(environ=os.environ) -> bool:
    """Whether the token communication routes and quantizes in place of the route-quant seat: on unless the seat's
    FP32 routing weight is switched off."""
    return environ.get(NOAUX_TC_FP32_DISABLE_ENV) != "1"


def _f32_hex(value: float) -> str:
    return "0f" + struct.pack(">f", value).hex().upper()


def _f64_hex(value: float) -> str:
    return "0d" + struct.pack(">d", value).hex().upper()


def scaling_factor_as_short_float(factor: float) -> Optional[int]:
    """The FP32 bits of the routed scaling factor when the seat's FP32 weight path applies to it, else None.

    ``scalingFactorAsShortFloat``: a positive double with at most 20 significant bits between 2^-20 and 2^20.
    """
    bits = struct.unpack("<Q", struct.pack("<d", float(factor)))[0]
    exponent = ((bits >> 52) & 0x7FF) - 1023
    mantissa = bits & ((1 << 52) - 1)
    short = (mantissa & ((1 << 33) - 1)) == 0
    in_range = exponent >= -20 and (exponent < 20 or (exponent == 20 and mantissa == 0))
    if (bits >> 63) != 0 or not short or not in_range:
        return None
    return (((exponent + 127) << 23) | (mantissa >> 29)) & 0xFFFFFFFF


_ROUTE_REGS = (
    ".reg .b64 {t0}, {t1}, {t2}, {t3}, {mk}, {pk}, {x};",
    ".reg .b32 {b}, {m}, {hi}, {lo}, {mh}, {ml}, {l2}, {w}, {ch}, {own};",
    ".reg .f32 {v}, {sw}, {ms}, {S}, {o}, {pHi}, {pLo}, {q}, {r}, {e}, {y}, {ulp}, {g}, {t}, {lim};",
    ".reg .f64 {d1}, {d2};",
    ".reg .pred {p}, {pu};",
)
_ROUTE_REG_NAMES = (
    "t0 t1 t2 t3 mk pk x b m hi lo mh ml l2 w ch own v sw ms S o pHi pLo q r e y ulp g t lim d1 d2 p pu"
).split()


def _route_reductions(topk: int, n: dict) -> list:
    """The branch-free part of one token's routing (keys, sort, k rounds, the weight sum) for register map ``n``."""
    lines = []
    for chunk in range(RQ_FOLD_CHUNKS):
        lines += [
            f"mov.b32 {n['b']}, {n['sb'][chunk]};",
            f"shr.s32 {n['m']}, {n['b']}, 31;",
            f"or.b32 {n['m']}, {n['m']}, 0x80000000;",
            f"xor.b32 {n['hi']}, {n['b']}, {n['m']};",
            f"sub.u32 {n['lo']}, {65535 - 32 * chunk}, {n['lane']};",
            f"mov.b64 {n['t%d' % chunk]}, {{{n['lo']}, {n['hi']}}};",
        ]
    lines += [
        f"sub.u32 {n['lo']}, {65535 - 32 * (RQ_FOLD_CHUNKS - 1)}, {n['lane']};",
        f"mov.b32 {n['hi']}, 0x007FFFFF;",
        f"mov.b64 {n['mk']}, {{{n['lo']}, {n['hi']}}};",
    ]
    for a, c in ((0, 2), (1, 3), (0, 1), (2, 3), (1, 2)):
        ta, tc = n[f"t{a}"], n[f"t{c}"]
        lines += [
            f"min.u64 {n['x']}, {ta}, {tc};",
            f"max.u64 {ta}, {ta}, {tc};",
            f"mov.b64 {tc}, {n['x']};",
        ]
    lines += [
        f"mov.b32 {n['idx']}, 0;",
        f"mov.f32 {n['wt']}, 0f00000000;",
        f"mov.f32 {n['ms']}, 0f00000000;",
        f"mov.b64 {n['pk']}, 0;",
    ]
    for kk in range(topk):
        if kk > 0:
            lines += [
                f"setp.eq.u64 {n['pu']}, {n['pk']}, {n['t0']};",
                f"@{n['pu']} mov.b64 {n['t0']}, {n['t1']};",
                f"@{n['pu']} mov.b64 {n['t1']}, {n['t2']};",
                f"@{n['pu']} mov.b64 {n['t2']}, {n['t3']};",
                f"@{n['pu']} mov.b64 {n['t3']}, {n['mk']};",
            ]
        lines += [
            f"mov.b64 {{{n['lo']}, {n['hi']}}}, {n['t0']};",
            f"redux.sync.max.u32 {n['mh']}, {n['hi']}, 0xffffffff;",
            f"setp.eq.u32 {n['p']}, {n['hi']}, {n['mh']};",
            f"selp.b32 {n['l2']}, {n['lo']}, 0, {n['p']};",
            f"redux.sync.max.u32 {n['ml']}, {n['l2']}, 0xffffffff;",
            f"mov.b64 {n['pk']}, {{{n['ml']}, {n['mh']}}};",
            f"sub.u32 {n['w']}, 65535, {n['ml']};",
            f"shr.u32 {n['ch']}, {n['w']}, 5;",
            f"and.b32 {n['own']}, {n['w']}, 31;",
            f"mov.f32 {n['v']}, {n['s'][0]};",
        ]
        for chunk in range(1, RQ_FOLD_CHUNKS):
            lines += [
                f"setp.eq.u32 {n['p']}, {n['ch']}, {chunk};",
                f"@{n['p']} mov.f32 {n['v']}, {n['s'][chunk]};",
            ]
        lines += [
            f"shfl.sync.idx.b32 {n['sw']}, {n['v']}, {n['own']}, 0x1f, 0xffffffff;",
            f"setp.eq.u32 {n['p']}, {n['lane']}, {kk};",
            f"@{n['p']} mov.f32 {n['ms']}, {n['sw']};",
            f"@{n['p']} mov.b32 {n['idx']}, {n['w']};",
        ]
    lines.append(f"mov.f32 {n['S']}, {n['ms']};")
    for mask in (16, 8, 4, 2, 1):
        lines += [
            f"shfl.sync.bfly.b32 {n['o']}, {n['S']}, {mask}, 0x1f, 0xffffffff;",
            f"add.rn.f32 {n['S']}, {n['S']}, {n['o']};",
        ]
    return lines


def _route_weight(topk: int, scaling_factor: float, n: dict, label: str) -> list:
    """The routing weight of lanes below topk (FP32 quotient with its exactness test, else the FP64 expression)."""
    short = scaling_factor_as_short_float(scaling_factor)
    end, pad, fb = f"RQ_END{label}", f"RQ_PAD{label}", f"RQ_FB{label}"
    p, ms, S = n["p"], n["ms"], n["S"]
    lines = [
        f"setp.lt.u32 {p}, {n['lane']}, {topk};",
        f"@!{p} bra {end};",
        f"setp.ne.u32 {p}, {n['pad']}, 0;",
        f"@{p} bra {pad};",
    ]
    if short is not None:
        cf = f"0f{short:08X}"
        pHi, pLo, q, r, e, y, ulp, g, t, lim, b, m = (
            n[k] for k in ("pHi", "pLo", "q", "r", "e", "y", "ulp", "g", "t", "lim", "b", "m")
        )
        lines += [
            f"setp.ge.f32 {p}, {S}, {_f32_hex(2.0**-13)};",
            f"@!{p} bra {fb};",
            f"mul.rn.f32 {pHi}, {ms}, {cf};",
            f"setp.ge.f32 {p}, {pHi}, {_f32_hex(2.0**-60)};",
            f"@!{p} bra {fb};",
            f"neg.f32 {t}, {pHi};",
            f"fma.rn.f32 {pLo}, {ms}, {cf}, {t};",
            f"div.rn.f32 {q}, {pHi}, {S};",
            f"neg.f32 {t}, {q};",
            f"fma.rn.f32 {r}, {t}, {S}, {pHi};",
            f"add.rn.f32 {t}, {r}, {pLo};",
            f"div.rn.f32 {e}, {t}, {S};",
            f"add.rn.f32 {y}, {q}, {e};",
            f"mov.b32 {b}, {y};",
            f"and.b32 {m}, {b}, 0x007FFFFF;",
            f"setp.eq.u32 {p}, {m}, 0;",
            f"@{p} bra {fb};",
            f"and.b32 {m}, {b}, 0x7F800000;",
            f"setp.eq.u32 {p}, {m}, 0x7F800000;",
            f"@{p} bra {fb};",
            f"mov.b32 {ulp}, {m};",
            f"mul.rn.f32 {ulp}, {ulp}, {_f32_hex(2.0**-23)};",
            f"sub.rn.f32 {t}, {y}, {q};",
            f"sub.rn.f32 {g}, {e}, {t};",
            f"abs.f32 {g}, {g};",
            f"mul.rn.f32 {t}, {ulp}, {_f32_hex(0.5)};",
            f"mul.rn.f32 {lim}, {ulp}, {_f32_hex(2.0**-20)};",
            f"sub.rn.f32 {lim}, {t}, {lim};",
            f"setp.lt.f32 {p}, {g}, {lim};",
            f"@!{p} bra {fb};",
            f"mov.f32 {n['wt']}, {y};",
            f"bra {end};",
        ]
    lines += [
        f"{fb}:",
        f"cvt.f64.f32 {n['d1']}, {ms};",
        f"mul.rn.f64 {n['d1']}, {n['d1']}, {_f64_hex(scaling_factor)};",
        f"cvt.f64.f32 {n['d2']}, {S};",
        f"add.rn.f64 {n['d2']}, {n['d2']}, {_f64_hex(1e-20)};",
        f"div.rn.f64 {n['d1']}, {n['d1']}, {n['d2']};",
        f"cvt.rn.f32.f64 {n['wt']}, {n['d1']};",
        f"bra {end};",
        f"{pad}:",
        f"mov.b32 {n['idx']}, -1;",
        f"mov.f32 {n['wt']}, 0f00000000;",
        f"{end}:",
    ]
    return lines


def route_ptx(topk: int, scaling_factor: float, rows: int = 1) -> str:
    """The PTX of ``rows`` tokens' top-k and routing weights over the warp, their reductions interleaved.

    Operands for row i of n: ``$i`` the lane's expert (lane < topk), ``$(n + i)`` its weight, ``$(2n + 8i ..
    2n + 8i + 3)`` score + bias of experts ``32 c + lane``, ``$(2n + 8i + 4 .. + 7)`` their sigmoids; then ``$(10n)``
    the lane and ``$(10n + 1 + i)`` nonzero for a pad row (ids -1, weights 0). Every lane runs the reductions; only
    lanes below topk form a weight.
    """
    if not 1 <= topk <= RQ_FOLD_MAX_TOPK:
        raise ValueError(f"top-{topk} is outside 1..{RQ_FOLD_MAX_TOPK}")
    maps = []
    for row in range(rows):
        n = {name: f"rq{row}_{name}" for name in _ROUTE_REG_NAMES}
        base = 2 * rows + 2 * RQ_FOLD_CHUNKS * row
        n.update(
            idx=f"${row}",
            wt=f"${rows + row}",
            sb=[f"${base + c}" for c in range(RQ_FOLD_CHUNKS)],
            s=[f"${base + RQ_FOLD_CHUNKS + c}" for c in range(RQ_FOLD_CHUNKS)],
            lane=f"${2 * rows + 2 * RQ_FOLD_CHUNKS * rows}",
            pad=f"${2 * rows + 2 * RQ_FOLD_CHUNKS * rows + 1 + row}",
        )
        maps.append(n)
    lines = [reg.format(**n) for n in maps for reg in _ROUTE_REGS]
    per_row = [_route_reductions(topk, n) for n in maps]
    for step in zip(*per_row):
        lines += list(step)
    for row, n in enumerate(maps):
        lines += _route_weight(topk, scaling_factor, n, f"_{row}")
    return "{\n\t" + "\n\t".join(lines) + "\n\t}\n"


#: One 8-element NVFP4 vector (``cvt_warp_fp16_to_fp4<bf16, 16, false>``, linear scale factors): ``$2..$5`` the four
#: BF16 pairs (element 2i in the low half of ``$(2 + i)``), ``$6`` the global scale; ``$0`` the eight E2M1 codes
#: (element 0 in the low nibble), ``$1`` the E4M3 scale byte the even lane of the pair stores. Lanes 2m and 2m + 1 hold
#: one 16-element block, so the whole warp runs it.
QUANT_PTX = (
    "{\n\t"
    + "\n\t".join(
        [
            ".reg .b32 a0, a1, a2, a3, m, o, xb, yb, d2;",
            ".reg .b16 h, hl, hh;",
            ".reg .b8 c0, c1, c2, c3;",
            ".reg .f32 fx, fy, vmax, r6, t, sfv, sfd, rs, os, e0, e1;",
            ".reg .pred p;",
            "abs.bf16x2 a0, $2;",
            "abs.bf16x2 a1, $3;",
            "abs.bf16x2 a2, $4;",
            "abs.bf16x2 a3, $5;",
            "max.bf16x2 m, a0, a1;",
            "max.bf16x2 m, m, a2;",
            "max.bf16x2 m, m, a3;",
            "shfl.sync.bfly.b32 o, m, 1, 0x1f, 0xffffffff;",
            "max.bf16x2 m, o, m;",
            "shl.b32 xb, m, 16;",
            "and.b32 yb, m, 0xFFFF0000;",
            "mov.b32 fx, xb;",
            "mov.b32 fy, yb;",
            "setp.gt.f32 p, fx, fy;",
            "selp.f32 vmax, fx, fy, p;",
            f"rcp.approx.ftz.f32 r6, {_f32_hex(6.0)};",
            "mul.rn.f32 t, vmax, r6;",
            "mul.rn.f32 sfv, $6, t;",
            "cvt.rn.satfinite.e4m3x2.f32 h, 0f00000000, sfv;",
            "cvt.rn.f16x2.e4m3x2 d2, h;",
            "mov.b32 {hl, hh}, d2;",
            "cvt.f32.f16 sfd, hl;",
            "rcp.approx.ftz.f32 rs, $6;",
            "mul.rn.f32 t, sfd, rs;",
            "rcp.approx.ftz.f32 os, t;",
            "setp.neu.f32 p, vmax, 0f00000000;",
            "selp.f32 os, os, 0f00000000, p;",
            "cvt.u32.u16 $1, h;",
            "and.b32 $1, $1, 0xFF;",
        ]
        + [
            line
            for i in range(4)
            for line in (
                f"shl.b32 xb, ${2 + i}, 16;",
                f"and.b32 yb, ${2 + i}, 0xFFFF0000;",
                "mov.b32 e0, xb;",
                "mov.b32 e1, yb;",
                "mul.rn.f32 e0, e0, os;",
                "mul.rn.f32 e1, e1, os;",
                f"cvt.rn.satfinite.e2m1x2.f32 c{i}, e1, e0;",
            )
        ]
        + ["mov.b32 $0, {c0, c1, c2, c3};"]
    )
    + "\n\t}\n"
)


@dsl_user_op
def _asm_f32(ptx: str, x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            ptx,
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def half_of(x: Float32, *, loc=None, ip=None) -> Float32:
    """``0.5f * x`` rounded to nearest (subnormals kept)."""
    return _asm_f32(f"mul.rn.f32 $0, $1, {_f32_hex(0.5)};", x, loc=loc, ip=ip)


@dsl_user_op
def sigmoid_and_bias(t: Float32, bias: Float32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    """``s = fma(0.5, t, 0.5)`` from ``t = tanhf(0.5 x)``, and ``s + bias``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Float32(t).ir_value(loc=loc, ip=ip), Float32(bias).ir_value(loc=loc, ip=ip)],
        f"fma.rn.f32 $0, $2, {_f32_hex(0.5)}, {_f32_hex(0.5)};\n\tadd.rn.f32 $1, $0, $3;",
        "=f,=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def route_core(ptx: str, score_bias, sigmoids, lane: Int32, pad, *, loc=None, ip=None) -> Tuple:
    """Run ``route_ptx`` for one row (``score_bias`` / ``sigmoids`` lists of ``RQ_FOLD_CHUNKS``, ``pad`` an Int32:
    returns (expert, weight)) or for several (lists of such lists and of pads: returns (experts, weights))."""
    multi = isinstance(pad, (list, tuple))
    pads = list(pad) if multi else [pad]
    rows_sb = list(score_bias) if multi else [score_bias]
    rows_s = list(sigmoids) if multi else [sigmoids]
    rows = len(pads)
    operands = []
    for sb_row, s_row in zip(rows_sb, rows_s):
        operands += [Float32(v).ir_value(loc=loc, ip=ip) for v in sb_row]
        operands += [Float32(v).ir_value(loc=loc, ip=ip) for v in s_row]
    operands.append(Int32(lane).ir_value(loc=loc, ip=ip))
    operands += [Int32(p).ir_value(loc=loc, ip=ip) for p in pads]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * rows + [T.f32()] * rows),
        operands,
        ptx,
        ",".join(
            ["=r"] * rows + ["=f"] * rows + ["f"] * (2 * RQ_FOLD_CHUNKS * rows) + ["r"] * (1 + rows)
        ),
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    experts = [Int32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(rows)]
    weights = [
        Float32(llvm.extractvalue(T.f32(), result, [rows + i], loc=loc, ip=ip)) for i in range(rows)
    ]
    if multi:
        return experts, weights
    return experts[0], weights[0]


@dsl_user_op
def quant_vector(words, global_scale: Float32, *, loc=None, ip=None) -> Tuple[Int32, Int32]:
    """Run ``QUANT_PTX`` on four BF16 pairs: the E2M1 word and the scale byte."""
    operands = [Int32(v).ir_value(loc=loc, ip=ip) for v in words]
    operands.append(Float32(global_scale).ir_value(loc=loc, ip=ip))
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        operands,
        QUANT_PTX,
        "=r,=r,r,r,r,r,f",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def ld_global_f32(address: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_u8(address: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.global.u8 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_v4(address: Int64, *, loc=None, ip=None) -> Tuple[Int32, Int32, Int32, Int32]:
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


def _store(ptx: str, constraint: str):
    @dsl_user_op
    def store(address: Int64, value, *, loc=None, ip=None) -> None:
        value_ir = (Float32(value) if constraint == "f" else Int32(value)).ir_value(loc=loc, ip=ip)
        llvm.inline_asm(
            None,
            [Int64(address).ir_value(loc=loc, ip=ip), value_ir],
            ptx,
            "l," + constraint,
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    return store


st_global_b32 = _store("st.global.b32 [$0], $1;", "r")
st_global_f32 = _store("st.global.f32 [$0], $1;", "f")
st_global_u8 = _store("st.global.u8 [$0], $1;", "r")


@dsl_user_op
def bulk_s2g(
    destination: Int64, source_smem: Int32, num_bytes: Int32, *, loc=None, ip=None
) -> None:
    """``cp.async.bulk`` of ``num_bytes`` (a multiple of 16) from shared address ``source_smem`` to ``destination``."""
    llvm.inline_asm(
        None,
        [
            Int64(destination).ir_value(loc=loc, ip=ip),
            Int32(source_smem).ir_value(loc=loc, ip=ip),
            Int32(num_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2;",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared(ptx: str, address: Int32, value: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(address).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        ptx,
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


def st_shared_b32(address: Int32, value: Int32) -> None:
    _st_shared("st.shared.b32 [$0], $1;", address, value)


def st_shared_u8(address: Int32, value: Int32) -> None:
    _st_shared("st.shared.u8 [$0], $1;", address, value)


@cute.jit
def load_route_inputs(logits_row: Int64, bias: Int64, lane: Int32):
    """The lane's router logits and biases of experts ``32 i + lane`` (``logits_row`` / ``bias``: byte addresses of
    the token's FP32 logits and of the FP32 bias). Loads only, so a caller can issue several tokens' loads at once."""
    logits = [Float32(0.0)] * RQ_FOLD_CHUNKS
    biases = [Float32(0.0)] * RQ_FOLD_CHUNKS
    for chunk in cutlass.range_constexpr(RQ_FOLD_CHUNKS):
        expert = Int64(lane + chunk * 32) * Int64(4)
        logits[chunk] = ld_global_f32(logits_row + expert)
        biases[chunk] = ld_global_f32(bias + expert)
    return logits, biases


@cute.jit
def route_loaded(
    route_asm: cutlass.Constexpr, logits, biases, lane: Int32, pad: Int32
) -> Tuple[Int32, Float32]:
    """Route one token over the warp from ``load_route_inputs``: lane k (< topk) gets the k-th expert and weight."""
    score_bias = [Float32(0.0)] * RQ_FOLD_CHUNKS
    sigmoids = [Float32(0.0)] * RQ_FOLD_CHUNKS
    for chunk in cutlass.range_constexpr(RQ_FOLD_CHUNKS):
        sigmoids[chunk], score_bias[chunk] = sigmoid_and_bias(
            cute.math.tanh(half_of(logits[chunk]), fastmath=False), biases[chunk]
        )
    return route_core(route_asm, score_bias, sigmoids, lane, pad)


@dsl_user_op
def consume(values, *, loc=None, ip=None) -> None:
    """An empty side-effecting asm reading ``values``: code after it runs after they are computed (timing stamps)."""
    llvm.inline_asm(
        None,
        [Float32(v).ir_value(loc=loc, ip=ip) for v in values],
        "",
        ",".join(["f"] * len(values)),
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@cute.jit
def sigmoid_rows(loaded):
    """Per row of ``loaded`` ((pad, logits, biases) each): its score + bias list, sigmoid list and pad."""
    score_bias = []
    sigmoids = []
    pads = []
    for row in cutlass.range_constexpr(len(loaded)):
        pad, logits, biases = loaded[row]
        row_sb = [Float32(0.0)] * RQ_FOLD_CHUNKS
        row_s = [Float32(0.0)] * RQ_FOLD_CHUNKS
        for chunk in cutlass.range_constexpr(RQ_FOLD_CHUNKS):
            row_s[chunk], row_sb[chunk] = sigmoid_and_bias(
                cute.math.tanh(half_of(logits[chunk]), fastmath=False), biases[chunk]
            )
        score_bias.append(row_sb)
        sigmoids.append(row_s)
        pads.append(pad)
    return score_bias, sigmoids, pads


@cute.jit
def route_loaded_rows(route_asm: cutlass.Constexpr, loaded, lane: Int32):
    """``route_loaded`` for several rows at once (``loaded``: (pad, logits, biases) per row, ``route_asm`` from
    ``route_ptx(..., rows=len(loaded))``): the rows' reductions run interleaved. Returns (experts, weights) lists."""
    score_bias, sigmoids, pads = sigmoid_rows(loaded)
    return route_core(route_asm, score_bias, sigmoids, lane, pads)


@cute.jit
def route_token(
    route_asm: cutlass.Constexpr,
    logits_row: Int64,
    bias: Int64,
    lane: Int32,
    pad: Int32,
) -> Tuple[Int32, Float32]:
    """Route one token over the warp: lane k (< topk) gets the k-th expert and its weight."""
    logits, biases = load_route_inputs(logits_row, bias, lane)
    return route_loaded(route_asm, logits, biases, lane, pad)


@cute.jit
def quantize_row_vector(row: Int64, vector: Int32, global_scale: Float32) -> Tuple[Int32, Int32]:
    """The E2M1 word and scale byte of BF16 vector ``vector`` (8 elements, 16 bytes) of the row at ``row``."""
    w0, w1, w2, w3 = ld_global_v4(row + Int64(vector) * Int64(16))
    return quant_vector((w0, w1, w2, w3), global_scale)


class RouteQuantFoldProbe:
    """Standalone launch of the fold's per-warp routing and quantization: one warp per stage row.

    Rows below ``num_tokens`` are routed (ids -1, weights 0 where ``pad[t]`` is nonzero) and quantized; the rows past
    them up to ``capacity_rows`` get ids -1 and weights 0, as the seat's stage. Used by the exactness tests.
    """

    def __init__(self, topk: int, hidden: int, scaling_factor: float):
        if hidden % (32 * RQ_VEC) != 0:
            raise ValueError(f"hidden {hidden} is not a whole number of warp vectors")
        self.topk = topk
        self.hidden = hidden
        self.route_asm = route_ptx(topk, scaling_factor)

    @cute.jit
    def __call__(
        self,
        logits: cute.Pointer,
        bias: cute.Pointer,
        x: cute.Pointer,
        global_scale: cute.Pointer,
        pad: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        fp4: cute.Pointer,
        sf: cute.Pointer,
        num_tokens: Int32,
        capacity_rows: Int32,
        stream,
    ):
        self.kernel(logits, bias, x, global_scale, pad, ids, weights, fp4, sf, num_tokens).launch(
            grid=[capacity_rows, 1, 1], block=[32, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        logits: cute.Pointer,
        bias: cute.Pointer,
        x: cute.Pointer,
        global_scale: cute.Pointer,
        pad: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        fp4: cute.Pointer,
        sf: cute.Pointer,
        num_tokens: Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        topk: cutlass.Constexpr[int] = self.topk
        hidden: cutlass.Constexpr[int] = self.hidden
        cell = Int64(row) * Int64(topk) + Int64(lane)
        if row < num_tokens:
            pad_flag = ld_global_u8(pad.toint() + Int64(row))
            expert, weight = route_token(
                self.route_asm,
                logits.toint() + Int64(row) * Int64(RQ_FOLD_EXPERTS * 4),
                bias.toint(),
                lane,
                pad_flag,
            )
            if lane < Int32(topk):
                st_global_b32(ids.toint() + cell * Int64(4), expert)
                st_global_f32(weights.toint() + cell * Int64(4), weight)
            scale = ld_global_f32(global_scale.toint())
            x_row = x.toint() + Int64(row) * Int64(hidden * 2)
            for step in cutlass.range_constexpr(hidden // (32 * RQ_VEC)):
                vector = Int32(step * 32) + lane
                word, sf_byte = quantize_row_vector(x_row, vector, scale)
                st_global_b32(
                    fp4.toint() + Int64(row) * Int64(hidden // 2) + Int64(vector) * Int64(4), word
                )
                if lane % Int32(2) == Int32(0):
                    st_global_u8(
                        sf.toint()
                        + Int64(row) * Int64(hidden // RQ_SF_VEC)
                        + Int64(vector // Int32(2)),
                        sf_byte,
                    )
        else:
            if lane < Int32(topk):
                st_global_b32(ids.toint() + cell * Int64(4), Int32(-1))
                st_global_f32(weights.toint() + cell * Int64(4), Float32(0.0))


class SigmoidSweepProbe:
    """``out[i] = bits(0.5 * tanhf(0.5 * x) + 0.5)`` for ``x = bits(base + i)``: the fold's sigmoid on every input."""

    @cute.jit
    def __call__(self, out: cute.Pointer, base: Int32, count: Int32, stream):
        self.kernel(out, base).launch(
            grid=[count // Int32(256), 1, 1], block=[256, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, out: cute.Pointer, base: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = bidx * Int32(256) + tidx
        x = _bits_to_f32(base + i)
        s, _ = sigmoid_and_bias(cute.math.tanh(half_of(x), fastmath=False), Float32(0.0))
        st_global_f32(out.toint() + Int64(i) * Int64(4), s)


@dsl_user_op
def _bits_to_f32(bits: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(bits).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


def _ptr(tensor: torch.Tensor):
    from cutlass.cute.typing import AddressSpace

    return cute.runtime.make_ptr(
        cutlass.Uint8, tensor.data_ptr(), AddressSpace.gmem, assumed_align=16
    )


def _stream():
    import cuda.bindings.driver as cuda

    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


_PROBES = {}


def route_quant_fold_probe(
    logits: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    global_scale: torch.Tensor,
    topk: int,
    scaling_factor: float,
    capacity_rows: int,
    pad_mask: Optional[torch.Tensor] = None,
):
    """The fold's ids, weights, E2M1 rows and scale rows for ``x`` [M, H] BF16 with ``logits`` [M, 128] FP32."""
    num_tokens, hidden = x.shape
    if logits.shape != (num_tokens, RQ_FOLD_EXPERTS) or logits.dtype != torch.float32:
        raise ValueError(f"logits must be FP32 [{num_tokens}, {RQ_FOLD_EXPERTS}]")
    device = x.device
    ids = torch.full((capacity_rows, topk), 7, dtype=torch.int32, device=device)
    weights = torch.full((capacity_rows, topk), 7.0, dtype=torch.float32, device=device)
    fp4 = torch.zeros((num_tokens, hidden // 2), dtype=torch.uint8, device=device)
    sf = torch.zeros((num_tokens, hidden // RQ_SF_VEC), dtype=torch.uint8, device=device)
    pad = (
        torch.zeros(num_tokens, dtype=torch.uint8, device=device)
        if pad_mask is None
        else pad_mask.to(torch.uint8).contiguous()
    )
    key = (topk, hidden, float(scaling_factor))
    args = (
        _ptr(logits.contiguous()),
        _ptr(bias.contiguous()),
        _ptr(x.contiguous()),
        _ptr(global_scale),
        _ptr(pad),
        _ptr(ids),
        _ptr(weights),
        _ptr(fp4),
        _ptr(sf),
        Int32(num_tokens),
        Int32(capacity_rows),
        _stream(),
    )
    if key not in _PROBES:
        _PROBES[key] = cute.compile(RouteQuantFoldProbe(topk, hidden, scaling_factor), *args)
    _PROBES[key](*args)
    return ids, weights, fp4, sf


def sigmoid_sweep(out: torch.Tensor, base: int) -> None:
    """Fill ``out`` (int32, a multiple of 256) with the fold's sigmoid bits of inputs ``base, base + 1, ...``."""
    count = out.numel()
    if count % 256 != 0:
        raise ValueError("the sweep runs whole 256-input CTAs")
    base32 = base - (1 << 32) if base >= (1 << 31) else base
    args = (_ptr(out), Int32(base32), Int32(count), _stream())
    if "sweep" not in _PROBES:
        _PROBES["sweep"] = cute.compile(SigmoidSweepProbe(), *args)
    _PROBES["sweep"](*args)


__all__ = [
    "NOAUX_TC_FP32_DISABLE_ENV",
    "QUANT_PTX",
    "RQ_FOLD_CHUNKS",
    "RQ_FOLD_EXPERTS",
    "RouteQuantFoldProbe",
    "bulk_s2g",
    "f32_bits",
    "ld_global_f32",
    "ld_global_u8",
    "st_shared_b32",
    "st_shared_u8",
    "SigmoidSweepProbe",
    "half_of",
    "quant_vector",
    "load_route_inputs",
    "quantize_row_vector",
    "route_loaded",
    "route_loaded_rows",
    "sigmoid_rows",
    "consume",
    "route_core",
    "route_ptx",
    "route_quant_fold_probe",
    "route_token",
    "rq_fold_enabled",
    "scaling_factor_as_short_float",
    "sigmoid_and_bias",
    "sigmoid_sweep",
]
