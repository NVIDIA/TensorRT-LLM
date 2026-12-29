# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tep4 decode MoE block's finalize and TP all-reduce in one fp32 Lamport launch.

Under attention TP every rank of the group holds every row, runs its expert window over them,
and the window partials are summed over the group. The stock chain is the trtllm-gen runner's
finalize (`finalizeKernel`: per row, the routing-weighted sum of the row's FC2 outputs in slot
order) and then the all-reduce. Here the runner is entered without its finalize, and one launch
does both on every rank of the 4-rank group, for `rows` rows of hidden 2560:

    local[t] = bf16( sum over slots k = 0..9 in order, skipping -1, of fp32(w[t, k]) * fp32(fc2[perm[t, k]]) )
    out[t]   = bf16( ((fp32(local_0[t]) + fp32(local_1[t])) + fp32(local_2[t])) + fp32(local_3[t]) )

The first line is `finalizeKernel`'s expression (a bf16 x bf16 product is exact in fp32, so the
FMA and the multiply-then-add give the same bits); the second is the one-shot all-reduce with
fp32 accumulation in rank order. A -0.0 lane is published as +0.0 (it is the not-ready marker),
as the stock Lamport kernels do. So the output is bitwise the finalize followed by that
all-reduce, except where every rank's partial of a lane is -0.0.

With a shared addend (`shared`, the launch compiled `with_shared`), each rank also adds a gated
fp32 term before its one rounding:

    local[t] = bf16( fma(sigmoid(fp32(g[t])), shared[t], <the slot-order sum above>) )

`shared[t]` `[rows, 2560]` fp32 is this rank's quarter of the shared expert (its down projection
over a quarter of the intermediate, fp32 out) and `g[t]` the bf16 gate logit; sigmoid is
`1 / (1 + ex2.approx(-g log2 e))` with an IEEE division. Summed over the group, the four quarters
are the whole shared expert gated once per rank: the layer's `routed + sigmoid(g) * shared`, in
fp32 up to the one rounding a rank, in place of the next site's bf16 shared expert and its
gate. Same precision, another work split (the down projection's K is split over the ranks).

Transport: three slots of `[4 ranks, 16 rows, 2560]` bf16 a rank, symmetric over the group,
filled with bf16 -0.0. The slot is chosen on the host (`slot`: the block's index among the
step's trunk MoE launches, mod 3) and so is baked into a captured graph; there is no device
counter and no last-CTA atomic. A writer stores its 16-byte vector into slot `[slot][my rank]
[row]` of the three peers (its own vector stays in registers); a reader polls its own slot for
the three peers' vectors (volatile loads of the high lane of each 32-bit word: a written word
never holds -0.0 there) and writes the marker back into what it read. Any three consecutive
launches use three different slots, and a rank can be at most one launch ahead of a peer's
read, so a slot is never rewritten before its reader has cleaned it.

The plain TP sum (`build_tp_sum`) is called at points the host cannot number the same way across
CUDA graphs and eager steps (a captured host counter would replay its slots, so back-to-back
replays of a graph whose launch count is not a multiple of 3 reuse a slot at the seam). Its slot
comes from the device instead: each CTA (row, `chunk` columns) owns one int32 counter for its
region of the slots, reads it after the PDL wait and, once every thread of the CTA has read it,
writes the next slot (mod 3) back. Every rank runs the same launches with the same rows, so a
region's counter takes the same values on every rank, and consecutive launches that touch a region
use consecutive slots, replayed or eager.

Grid: one CTA a (row, `chunk` columns), `chunk / 8` threads of 8 bf16 lanes. PDL:
`griddepcontrol.wait` before any read; the dependents are released right after the publish, or
with `early` right after the wait (they still wait for this grid's completion before reading
its output).

Collective: every rank of the group launches the same kernel at the same point with the same
rows and slot, and every CTA of a launch must be resident on every rank at once (5 x 16 CTAs of
64 threads at most). A rank whose window holds no FC2 row (`[0, 2560]`, every slot -1) still
takes part: it launches over a one-row zero stand-in that no slot names, so its partial is 0 and
no load reads past an FC2 allocation. Routing weights at a 2-byte offset are copied to aligned storage
first (the kernel reads them in 32-bit pairs); the copy is rank-local, every rank still launches.
"""

from __future__ import annotations

import os
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._errors import RuntimeInitError
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed.mnnvl_memory import TpMnnvlMemory

HIDDEN = 2560
TOP_K = 10
WORLD = 4
#: Rows a launch serves: 1..32 requests of four verify rows.
MAX_ROWS = 128
WIDE_MAX_ROWS = MAX_ROWS
SLOTS = 3
CHUNK = 512
CHUNK_MID = 1280
CHUNKS = (256, 512, 1280)
#: Disjoint symmetric buffer regions per (slot, src_rank) to guarantee 100% <= 1 CTA/SM single-wave
#: residency AND zero cross-regime slot/counter collision across arbitrary mixed row sequences:
#:   Regime 0 (rows 1..28,   chunk=512,  <=140 CTAs): rows [0..27]
#:   Regime 1 (rows 29..64,  chunk=1280, <=128 CTAs): rows [28..91]  (64 rows)
#:   Regime 2 (rows 65..128, Two-Shot,   <=80  CTAs): RS [92..123] (32 rows), AG [124..155] (32 rows)
_SMALL_MAX_ROWS = 28
_MID_ROW_BASE = 28
_MID_MAX_ROWS = 64
_TS_RS_BASE = 92
_TS_AG_BASE = 124
_TOTAL_BUF_ROWS = 160
#: Poll spin limit (~67M spins, aligned with 08__poll_helpers.py) before trapping on a broken peer.
_SPIN_LIMIT = 1 << 26
#: Two bf16 -0.0 lanes (the not-ready marker) as one 32-bit word, and one as a 16-bit word.
_SENTINEL_WORD = -2147450880  # 0x80008000
_NEG_ZERO_BF16_I16 = -32768  # 0x8000


def _resolve_regimes(
    chunk: int, sms: int, world: int, *, optional: bool = False
) -> tuple[int, int, int, int] | None:
    """Keep every launch within one resident wave. Invalid settings always fail."""
    raw_ts = os.environ.get("TRTLLM_QWEN4_EXP_TEP_FINAR_TWOSHOT_MIN_ROWS", "").strip()
    ts_min = int(raw_ts) if raw_ts else None
    safe_ctas = int(sms) - 4
    ctas_small = HIDDEN // int(chunk)
    ctas_mid = HIDDEN // CHUNK_MID
    ts_chunk = CHUNK if (world == 8 and (16 * (HIDDEN // CHUNK)) <= safe_ctas) else CHUNK_MID
    max_ts_ctas = ((MAX_ROWS + world - 1) // world) * (HIDDEN // ts_chunk)
    if safe_ctas < ctas_small or max_ts_ctas > safe_ctas:
        if optional:
            return None
        raise RuntimeError(
            f"tep_finalize_allreduce: insufficient SMs ({sms}) for <=1 CTA/SM residency "
            f"(need >= {max(ctas_small, max_ts_ctas) + 4} for world={world}, chunk={chunk})"
        )
    small_max = min(_SMALL_MAX_ROWS, safe_ctas // ctas_small)
    mid_max = min(_MID_MAX_ROWS, max(small_max, safe_ctas // ctas_mid))
    ts_min = mid_max + 1 if ts_min is None else max(1, min(ts_min, mid_max + 1))
    return small_max, mid_max, ts_min, ts_chunk


# ---------------------------------------------------------------------------- inline PTX ---
def _asm(res, operands, text, constraints, loc, ip):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _struct(n, ty):
    return llvm.StructType.get_literal([ty] * n)


def _unpack(res, n, cls, ty, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ld_b32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_v(addr, loc, ip)], "ld.global.b32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def _ld_b32_volatile(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_v(addr, loc, ip)], "ld.volatile.global.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def _st_next_slot(addr: Int64, slot: Int32, tidx: Int32, *, loc=None, ip=None) -> None:
    """Thread 0 stores `(slot + 1) mod SLOTS` at `addr` (a CTA's slot counter)."""
    _asm(
        None,
        [_v(addr, loc, ip), _v(slot, loc, ip), _v(tidx, loc, ip)],
        "{\n.reg .pred p, q;\n.reg .b32 n;\n"
        f"add.s32 n, $1, 1;\nsetp.ge.s32 q, n, {SLOTS};\n@q mov.b32 n, 0;\n"
        "setp.eq.s32 p, $2, 0;\n@p st.volatile.global.b32 [$0], n;\n}\n",
        "l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _ld_v4(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _st_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip)] + [_v(x, loc, ip) for x in (a, b, c, d)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _st_v4_volatile(
    addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip)] + [_v(x, loc, ip) for x in (a, b, c, d)],
        "st.volatile.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _st_v4_pred(
    addr: Int64,
    row: Int32,
    num_rows: Int32,
    a: Int32,
    b: Int32,
    c: Int32,
    d: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Predicated 16-byte store: writes only when `row < num_rows` (zero branch divergence)."""
    _asm(
        None,
        [_v(addr, loc, ip), _v(row, loc, ip), _v(num_rows, loc, ip)]
        + [_v(x, loc, ip) for x in (a, b, c, d)],
        "{\n.reg .pred p;\nsetp.lt.s32 p, $1, $2;\n"
        "@p st.global.v4.b32 [$0], {$3, $4, $5, $6};\n}\n",
        "l,r,r,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _clamp_row(row: Int32, num_rows: Int32, *, loc=None, ip=None) -> Int32:
    """`row` when `row < num_rows`, else 0 (branch-free guard for ragged Two-Shot tail)."""
    return Int32(
        _asm(
            T.i32(),
            [_v(row, loc, ip), _v(num_rows, loc, ip)],
            "{\n.reg .pred p;\nsetp.lt.s32 p, $1, $2;\nselp.b32 $0, $1, 0, p;\n}\n",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _poll3(a0: Int64, a1: Int64, a2: Int64, *, tag: str = "1S", loc=None, ip=None):
    """Spin until the three 16-byte vectors at a0 / a1 / a2 hold no marker (the high bf16 lane
    of every 32-bit word is checked: 32-bit stores are single-copy atomic and a written lane is
    never -0.0). Returns the 12 words. Uses 3-way parallel predicate tree + `_SPIN_LIMIT` trap."""
    lbl = f"TEPFINAR_POLL3_{tag}"
    loads = "".join(
        f"ld.volatile.global.v4.b32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, "
        f"[${12 + i}];\n"
        for i in range(3)
    )
    checks = []
    for g in range(3):
        w0 = 4 * g
        checks.append(f"and.b32 t, ${w0}, 0xFFFF0000;\nsetp.eq.u32 p{g}, t, 0x80000000;\n")
        for off in range(1, 4):
            checks.append(
                f"and.b32 t, ${w0 + off}, 0xFFFF0000;\nsetp.eq.or.u32 p{g}, t, 0x80000000, p{g};\n"
            )
    checks.append("or.pred p0, p0, p1;\nor.pred p0, p0, p2;\n")
    text = (
        "{\n.reg .pred p0, p1, p2, pt;\n.reg .b32 t;\n.reg .u32 sp;\n"
        "mov.u32 sp, 0;\n"
        f"{lbl}:\n" + loads + "".join(checks) + f"@!p0 bra {lbl}_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        f"bra {lbl};\n{lbl}_DONE:\n}}\n"
    )
    res = _asm(
        _struct(12, T.i32()),
        [_v(a0, loc, ip), _v(a1, loc, ip), _v(a2, loc, ip)],
        text,
        ",".join(["=r"] * 12 + ["l"] * 3),
        loc,
        ip,
    )
    return _unpack(res, 12, Int32, T.i32(), loc, ip)


@dsl_user_op
def _poll7(
    a0: Int64,
    a1: Int64,
    a2: Int64,
    a3: Int64,
    a4: Int64,
    a5: Int64,
    a6: Int64,
    *,
    tag: str = "1S",
    loc=None,
    ip=None,
):
    """Spin until the seven 16-byte vectors at a0..a6 hold no marker. Returns the 28 words.
    Uses 4-way independent predicate tree (4x shorter dependency chain) + `_SPIN_LIMIT` trap."""
    lbl = f"TEPFINAR_POLL7_{tag}"
    loads = "".join(
        f"ld.volatile.global.v4.b32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, "
        f"[${28 + i}];\n"
        for i in range(7)
    )
    checks = []
    # Split 28 words across 4 independent predicates (7 words each) to minimize serial latency
    for g in range(4):
        w0 = 7 * g
        checks.append(f"and.b32 t, ${w0}, 0xFFFF0000;\nsetp.eq.u32 p{g}, t, 0x80000000;\n")
        for off in range(1, 7):
            checks.append(
                f"and.b32 t, ${w0 + off}, 0xFFFF0000;\nsetp.eq.or.u32 p{g}, t, 0x80000000, p{g};\n"
            )
    checks.append("or.pred p0, p0, p1;\nor.pred p2, p2, p3;\nor.pred p0, p0, p2;\n")
    text = (
        "{\n.reg .pred p0, p1, p2, p3, pt;\n.reg .b32 t;\n.reg .u32 sp;\n"
        "mov.u32 sp, 0;\n"
        f"{lbl}:\n" + loads + "".join(checks) + f"@!p0 bra {lbl}_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        f"bra {lbl};\n{lbl}_DONE:\n}}\n"
    )
    res = _asm(
        _struct(28, T.i32()),
        [_v(a, loc, ip) for a in (a0, a1, a2, a3, a4, a5, a6)],
        text,
        ",".join(["=r"] * 28 + ["l"] * 7),
        loc,
        ip,
    )
    return _unpack(res, 28, Int32, T.i32(), loc, ip)


@dsl_user_op
def _unpack_bf16x2(word: Int32, *, loc=None, ip=None):
    res = _asm(
        _struct(2, T.f32()),
        [_v(word, loc, ip)],
        "{\n.reg .b32 t;\nshl.b32 t, $2, 16;\nmov.b32 $0, t;\n"
        "and.b32 t, $2, 0xFFFF0000;\nmov.b32 $1, t;\n}\n",
        "=f,=f,r",
        loc,
        ip,
    )
    return _unpack(res, 2, Float32, T.f32(), loc, ip)


@dsl_user_op
def _pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(lo, loc, ip), _v(hi, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sanitize(word: Int32, *, loc=None, ip=None) -> Int32:
    """Each bf16 -0.0 lane of `word` as +0.0."""
    return Int32(
        _asm(
            T.i32(),
            [_v(word, loc, ip)],
            "{\n.reg .b32 t;\n.reg .pred p, q;\n"
            "and.b32 t, $1, 0xFFFF;\nsetp.eq.u32 p, t, 0x8000;\n"
            "and.b32 t, $1, 0xFFFF0000;\nsetp.eq.u32 q, t, 0x80000000;\n"
            "mov.b32 $0, $1;\n@p and.b32 $0, $0, 0xFFFF0000;\n@q and.b32 $0, $0, 0xFFFF;\n}\n",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _fma(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(a, loc, ip), _v(b, loc, ip), _v(c, loc, ip)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _add(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_v(a, loc, ip), _v(b, loc, ip)], "add.rn.f32 $0, $1, $2;", "=f,f,f", loc, ip)
    )


@dsl_user_op
def _select(pred: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(pred, loc, ip), _v(a, loc, ip), _v(b, loc, ip)],
            "{\n.reg .pred p;\nsetp.ne.s32 p, $1, 0;\nselp.f32 $0, $2, $3, p;\n}\n",
            "=f,r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ld_bf16_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """One bf16 at `addr` (2-byte aligned) as fp32."""
    return Float32(
        _asm(
            T.f32(),
            [_v(addr, loc, ip)],
            "{\n.reg .b16 h, z;\nld.global.b16 h, [$1];\nmov.b16 z, 0;\nmov.b32 $0, {z, h};\n}\n",
            "=f,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    """1 / (1 + 2^(-g log2 e)) in fp32 (ex2.approx, IEEE division)."""
    return Float32(
        _asm(
            T.f32(),
            [_v(g, loc, ip)],
            "{\n.reg .f32 t;\nmul.rn.f32 t, $1, 0fBFB8AA3B;\nex2.approx.ftz.f32 t, t;\n"
            "add.rn.f32 t, t, 0f3F800000;\ndiv.rn.f32 $0, 0f3F800000, t;\n}\n",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bits_f32(word: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(word, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip))


@dsl_user_op
def _mul(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_v(a, loc, ip), _v(b, loc, ip)], "mul.rn.f32 $0, $1, $2;", "=f,f,f", loc, ip)
    )


@dsl_user_op
def _round_bf16(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(a, loc, ip)],
            "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_f32_pred(addr: Int64, r_idx: Int32, num_rows: Int32, val: Float32, *, loc=None, ip=None):
    """Store 1 fp32 iff r_idx < num_rows (unsigned, branch-free)."""
    _asm(
        None,
        [_v(addr, loc, ip), _v(r_idx, loc, ip), _v(num_rows, loc, ip), _v(val, loc, ip)],
        "{ .reg .pred p; setp.lt.u32 p, $1, $2; @p st.global.f32 [$0], $3; }",
        "l,r,r,f",
        loc,
        ip,
    )


# ---- Cross-layer L2 prefetch helpers (Mechanism A1, pure cache hints, 0 bit diff) ----
@dsl_user_op
def _pf_bulk(addr: Int64, nbytes: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(nbytes, loc, ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def _pf_policy_evl(*, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(T.i64(), [], "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;", "=l", loc, ip)
    )


@dsl_user_op
def _pf_bulk_evl(addr: Int64, nbytes: Int32, pol: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(nbytes, loc, ip), _v(pol, loc, ip)],
        "cp.async.bulk.prefetch.L2.global.L2::cache_hint [$0], $1, $2;",
        "l,r,l",
        loc,
        ip,
    )


@dsl_user_op
def _pf_line(addr: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [_v(addr, loc, ip)], "prefetch.global.L2 [$0];", "l", loc, ip)


@dsl_user_op
def _pf_line_evl(addr: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [_v(addr, loc, ip)], "prefetch.global.L2::evict_last [$0];", "l", loc, ip)


_PF_CHUNK = 16384


@cute.jit
def _emit_ar_prefetch(
    tidx: Int32,
    cta: Int32,
    row_idx: Int32,
    grid_rows: Int32,
    p0: Int64,
    n0: Int64,
    p1: Int64,
    n1: Int64,
    p2: Int64,
    n2: Int64,
    ctas_per_row: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int],
    pf_mode: cutlass.Constexpr[int],
    pf_max_chunks: cutlass.Constexpr[int],
):
    """Issue capped fire-and-forget L2 prefetch over up to 3 static weight spans during NVLink poll.
    Capped at `pf_max_chunks` 16KB chunks per CTA so small-batch CTAs never stall retirement on TMA drain."""
    cta_id = row_idx * Int32(ctas_per_row) + cta
    n_ctas = grid_rows * Int32(ctas_per_row)
    pol = _pf_policy_evl() if cutlass.const_expr(pf_mode == 2) else Int64(0)
    if cutlass.const_expr(pf_mode == 1 or pf_mode == 2):
        if tidx == Int32(0):
            issued = Int32(0)
            for ptr, nb64 in ((p0, n0), (p1, n1), (p2, n2)):
                nb = Int32(nb64)
                if nb > Int32(0):
                    nchunks = (nb + Int32(_PF_CHUNK - 1)) // Int32(_PF_CHUNK)
                    idx = cta_id
                    while idx < nchunks:
                        if issued < Int32(pf_max_chunks):
                            off = Int64(idx) * Int64(_PF_CHUNK)
                            rem = nb - Int32(off)
                            sz = Int32(_PF_CHUNK)
                            if rem < Int32(_PF_CHUNK):
                                sz = rem
                            if sz >= Int32(16):
                                if cutlass.const_expr(pf_mode == 1):
                                    _pf_bulk(ptr + off, sz)
                                else:
                                    _pf_bulk_evl(ptr + off, sz, pol)
                            issued = issued + Int32(1)
                        idx = idx + n_ctas
    else:
        max_lines: cutlass.Constexpr = max(1, pf_max_chunks * (_PF_CHUNK // 128) // threads)
        issued = Int32(0)
        tid = cta_id * Int32(threads) + tidx
        stride = n_ctas * Int32(threads)
        for ptr, nb64 in ((p0, n0), (p1, n1), (p2, n2)):
            nb = Int32(nb64)
            if nb > Int32(0):
                nlines = (nb + Int32(127)) // Int32(128)
                idx = tid
                while idx < nlines:
                    if issued < Int32(max_lines):
                        off = Int64(idx) * Int64(128)
                        if cutlass.const_expr(pf_mode == 3):
                            _pf_line(ptr + off)
                        else:
                            _pf_line_evl(ptr + off)
                        issued = issued + Int32(1)
                    idx = idx + stride


def _ss_units(chunk: int) -> int:
    """Partial-sum slots per (row, stream) for deferred-rstd `hc_first_ss` (multiple of 4)."""
    ctas = HIDDEN // int(chunk)
    return ((ctas + 3) // 4) * 4


@cute.jit
def _ss_write_lane0(lane: Int32, idx: Int32, ps: Float32, sm_ss):
    if lane == Int32(0):
        sm_ss[idx] = ps


@cute.jit
def _ss_reduce_store(
    tidx: Int32,
    cta: Int32,
    r_out: Int32,
    r64: Int64,
    num_rows: Int32,
    sm_ss,
    ss_out: Int64,
    nwarps: cutlass.Constexpr[int],
    ctas: cutlass.Constexpr[int],
    units: cutlass.Constexpr[int],
):
    cute.arch.sync_threads()
    if tidx < Int32(4):
        base_idx = tidx * Int32(nwarps)
        tot = sm_ss[base_idx]
        for wi in cutlass.range_constexpr(1, nwarps):
            tot = _add(tot, sm_ss[base_idx + Int32(wi)])
        ss_base = ss_out + (r64 * Int64(4 * units) + Int64(tidx) * Int64(units)) * Int64(4)
        _st_f32_pred(ss_base + Int64(cta) * Int64(4), r_out, num_rows, tot)
        if cta == Int32(0):
            for pu in cutlass.range_constexpr(ctas, units):
                _st_f32_pred(ss_base + Int64(pu) * Int64(4), r_out, num_rows, Float32(0.0))
    cute.arch.sync_threads()


def _hc_store_row(
    k,
    packed4,
    r_out,
    num_rows,
    col,
    tidx,
    cta,
    sm_ss,
    hc_in,
    inj,
    norm_w,
    hc_out,
    y_out,
    ss_out,
    shared,
    gate,
    gate_row_bytes,
):
    """Fused HC inject + pre-rstd rescale + partial sum-of-squares epilogue for one output row.
    Eliminates the standalone `hc_inject_norm` launch and the `[rows, 2560]` block_out HBM roundtrip."""
    r_safe = _clamp_row(r_out, num_rows)
    r64 = Int64(r_safe)
    b = []
    for j in range(4):
        lo, hi = _unpack_bf16x2(packed4[j])
        b.append(lo)
        b.append(hi)
    if k.ext_shared:
        g_sh = _sigmoid(_ld_bf16_f32(gate + r64 * gate_row_bytes))
        shw = _ld_v4(shared + (r64 * Int64(k.hidden) + Int64(col)) * Int64(2))
        sh = []
        for j in range(4):
            slo, shi = _unpack_bf16x2(shw[j])
            sh.append(slo)
            sh.append(shi)
        b = [_round_bf16(_fma(g_sh, sh[e], b[e])) for e in range(8)]
    nwarps = k.threads // 32
    ctas = k.hidden // k.chunk
    units = _ss_units(k.chunk)
    warp = tidx // Int32(32)
    lane = tidx % Int32(32)
    for s in range(4):
        g = _ld_bf16_f32(inj + (r64 * Int64(4) + Int64(s)) * Int64(2))
        hc_off = (r64 * Int64(4 * k.hidden) + Int64(s * k.hidden) + Int64(col)) * Int64(2)
        xw = _ld_v4(hc_in + hc_off)
        ww = _ld_v4(norm_w + (Int64(s * k.hidden) + Int64(col)) * Int64(2))
        xv = []
        wv = []
        for j in range(4):
            xlo, xhi = _unpack_bf16x2(xw[j])
            wlo, whi = _unpack_bf16x2(ww[j])
            xv.append(xlo)
            xv.append(xhi)
            wv.append(wlo)
            wv.append(whi)
        ra = [_round_bf16(_fma(g, b[e], xv[e])) for e in range(8)]
        hco = [_pack_bf16x2(ra[2 * j], ra[2 * j + 1]) for j in range(4)]
        _st_v4_pred(hc_out + hc_off, r_out, num_rows, hco[0], hco[1], hco[2], hco[3])
        yn = [_round_bf16(_mul(ra[e], _add(wv[e], Float32(1.0)))) for e in range(8)]
        yo = [_pack_bf16x2(yn[2 * j], yn[2 * j + 1]) for j in range(4)]
        _st_v4_pred(y_out + hc_off, r_out, num_rows, yo[0], yo[1], yo[2], yo[3])
        p0 = _add(_fma(ra[0], ra[0], _mul(ra[2], ra[2])), _fma(ra[4], ra[4], _mul(ra[6], ra[6])))
        p1 = _add(_fma(ra[1], ra[1], _mul(ra[3], ra[3])), _fma(ra[5], ra[5], _mul(ra[7], ra[7])))
        ps = _add(p0, p1)
        for off in (16, 8, 4, 2, 1):
            ps = _add(ps, cute.arch.shuffle_sync_bfly(ps, offset=off))
        _ss_write_lane0(lane, Int32(s * nwarps) + warp, ps, sm_ss)
    _ss_reduce_store(tidx, cta, r_out, r64, num_rows, sm_ss, ss_out, nwarps, ctas, units)


@dsl_user_op
def _perm_check(index: Int32, rows: Int32, *, loc=None, ip=None):
    """`(valid, safe_index)`: valid = 0 <= index < rows; safe_index = index when valid, else 0."""
    res = _asm(
        _struct(2, T.i32()),
        [_v(index, loc, ip), _v(rows, loc, ip)],
        "{\n.reg .pred p;\nsetp.lt.u32 p, $2, $3;\nselp.b32 $0, 1, 0, p;\nselp.b32 $1, $2, 0, p;\n}\n",
        "=r,=r,r,r",
        loc,
        ip,
    )
    return _unpack(res, 2, Int32, T.i32(), loc, ip)


# ---------------------------------------------------------------------------- trace time ---
def _local_partial(
    k, fc2, fc2_row_bytes, fc2_rows, wts, perm, shared, gate, gate_row_bytes, row, col
):
    """This rank's finalized vector (4 words = 8 bf16 lanes) of (row, col..col+7), with the gated
    shared addend when compiled with one, sanitized."""
    top_k = k.top_k
    pbase = perm + Int64(row) * Int64(top_k * 4)
    wbase = wts + Int64(row) * Int64(top_k * 2)
    idx = [_ld_b32(pbase + Int64(4 * s)) for s in range(top_k)]
    wpairs = [_ld_b32(wbase + Int64(4 * p)) for p in range(top_k // 2)]
    weights = []
    for wp in wpairs:
        lo, hi = _unpack_bf16x2(wp)
        weights += [lo, hi]
    checks = [_perm_check(idx[s], fc2_rows) for s in range(top_k)]
    # Every slot's 16-byte load issues before the first add (an invalid slot loads row 0 and is
    # not added).
    xs = [
        _ld_v4(fc2 + Int64(checks[s][1]) * fc2_row_bytes + Int64(col) * Int64(2))
        for s in range(top_k)
    ]
    acc = [Float32(0.0)] * 8
    for s in range(top_k):
        for j in range(4):
            x_lo, x_hi = _unpack_bf16x2(xs[s][j])
            acc[2 * j] = _select(checks[s][0], _fma(weights[s], x_lo, acc[2 * j]), acc[2 * j])
            acc[2 * j + 1] = _select(
                checks[s][0], _fma(weights[s], x_hi, acc[2 * j + 1]), acc[2 * j + 1]
            )
    if k.has_shared:  # trace time: the compiled launch has the addend or not
        sbase = shared + Int64(row) * Int64(k.hidden * 4) + Int64(col) * Int64(4)
        sw = _ld_v4(sbase) + _ld_v4(sbase + Int64(16))
        sig = _sigmoid(_ld_bf16_f32(gate + Int64(row) * gate_row_bytes))
        acc = [_fma(sig, _bits_f32(sw[i]), acc[i]) for i in range(8)]
    return [_sanitize(_pack_bf16x2(acc[2 * j], acc[2 * j + 1])) for j in range(4)]


def _plain_partial(k, x, x_row_bytes, row, col):
    """The plain form's local vector (4 words = 8 bf16 lanes) of (row, col..col+7): this rank's
    bf16 partial as it is, -0.0 lanes as +0.0 (the transport's not-ready marker)."""
    w = _ld_v4(x + Int64(row) * x_row_bytes + Int64(col) * Int64(2))
    return [_sanitize(w[j]) for j in range(4)]


def _offset(k, slot, src_rank: int, buf_row, col):
    return (
        (Int64(slot) * Int64(k.world) + Int64(src_rank)) * Int64(k.buf_rows * k.hidden * 2)
        + Int64(buf_row) * Int64(k.hidden * 2)
        + Int64(col) * Int64(2)
    )


def _publish(k, local, bufs, slot, row, col):
    buf_row = row + Int32(k.row_base) if k.row_base else row
    off = _offset(k, slot, k.rank, buf_row, col)
    for p in range(k.world):
        if p != k.rank:
            _st_v4_volatile(bufs[p] + off, local[0], local[1], local[2], local[3])


def _reduce_store_clean(
    k,
    local,
    bufs,
    slot,
    row,
    col,
    out,
    num_rows=None,
    tidx=None,
    cta=None,
    sm_ss=None,
    hc_in=0,
    inj=0,
    norm_w=0,
    hc_out=0,
    y_out=0,
    ss_out=0,
    shared=0,
    gate=0,
    gate_row_bytes=0,
):
    own = bufs[k.rank]
    peers = [p for p in range(k.world) if p != k.rank]
    buf_row = row + Int32(k.row_base) if k.row_base else row
    addrs = [own + _offset(k, slot, p, buf_row, col) for p in peers]
    got = _poll3(*addrs) if k.world == 4 else _poll7(*addrs)
    words = {k.rank: list(local)}
    for i, p in enumerate(peers):
        words[p] = [got[4 * i + j] for j in range(4)]
    red = [Float32(0.0)] * 8
    for r in range(k.world):  # rank order 0..world-1, the one-shot all-reduce's fp32 order
        for j in range(4):
            v_lo, v_hi = _unpack_bf16x2(words[r][j])
            red[2 * j] = _add(red[2 * j], v_lo)
            red[2 * j + 1] = _add(red[2 * j + 1], v_hi)
    o = [_pack_bf16x2(red[2 * j], red[2 * j + 1]) for j in range(4)]
    s = Int32(_SENTINEL_WORD)
    for a in addrs:  # self-clean: this thread is the one reader of these peer vectors
        _st_v4_volatile(a, s, s, s, s)
    if k.fuse_hc:
        _hc_store_row(
            k,
            o,
            row,
            num_rows,
            col,
            tidx,
            cta,
            sm_ss,
            hc_in,
            inj,
            norm_w,
            hc_out,
            y_out,
            ss_out,
            shared,
            gate,
            gate_row_bytes,
        )
    else:
        _st_v4(
            out + Int64(row) * Int64(k.hidden * 2) + Int64(col) * Int64(2), o[0], o[1], o[2], o[3]
        )


class _Kernel:
    """Compile-time shape of one launch: the rank, the columns a CTA, PDL and its release
    point, whether a gated fp32 shared addend joins the local sum, and its disjoint `row_base`
    inside the `[SLOTS, world, buf_rows * HIDDEN]` symmetric workspace."""

    def __init__(
        self,
        rank: int,
        chunk: int,
        use_pdl: bool,
        early: bool,
        has_shared: bool,
        plain: bool = False,
        buf_rows: int = _TOTAL_BUF_ROWS,
        world: int = WORLD,
        row_base: int = 0,
        fuse_hc: bool = False,
        ext_shared: bool = False,
        pf_mode: int = 0,
        pf_max_chunks: int = 24,
    ):
        assert HIDDEN % chunk == 0 and chunk % 8 == 0
        assert world in (4, 8), world
        assert not (plain and has_shared), "the plain sum takes no shared addend"
        assert not (has_shared and ext_shared), "quarter and external shared are mutually exclusive"
        assert not (ext_shared and not fuse_hc), "ext_shared requires fuse_hc"
        assert not (fuse_hc and pf_mode != 0), "fuse_hc and pf_mode are mutually exclusive"
        self.rank = int(rank)
        self.world = int(world)
        self.hidden = HIDDEN
        self.top_k = TOP_K
        self.buf_rows = int(buf_rows)
        self.row_base = int(row_base)
        self.plain = bool(plain)
        self.chunk = int(chunk)
        self.threads = self.chunk // 8
        self.use_pdl = bool(use_pdl)
        self.early = bool(use_pdl) and bool(early)
        self.has_shared = bool(has_shared)
        self.fuse_hc = bool(fuse_hc)
        self.ext_shared = bool(ext_shared)
        self.pf_mode = int(pf_mode)
        self.pf_max_chunks = int(pf_max_chunks)

    @cute.jit
    def __call__(
        self,
        fc2: Int64,
        fc2_row_bytes: Int64,
        fc2_rows: Int32,
        wts: Int64,
        perm: Int64,
        shared: Int64,
        gate: Int64,
        gate_row_bytes: Int64,
        out: Int64,
        b0: Int64,
        b1: Int64,
        b2: Int64,
        b3: Int64,
        b4: Int64,
        b5: Int64,
        b6: Int64,
        b7: Int64,
        slot: Int32,
        counters: Int64,
        state: cute.Tensor,
        num_rows: Int32,
        grid_rows: Int32,
        hc_in: Int64,
        inj: Int64,
        norm_w: Int64,
        hc_out: Int64,
        y_out: Int64,
        ss_out: Int64,
        stream: CUstream,
    ):
        # `state` (an unused int32 tensor) lets the TVM-FFI launcher bind the caller's stream.
        self.kernel(
            fc2,
            fc2_row_bytes,
            fc2_rows,
            wts,
            perm,
            shared,
            gate,
            gate_row_bytes,
            out,
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            slot,
            counters,
            state,
            num_rows,
            grid_rows,
            hc_in,
            inj,
            norm_w,
            hc_out,
            y_out,
            ss_out,
        ).launch(
            grid=[self.hidden // self.chunk, grid_rows, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        fc2: Int64,
        fc2_row_bytes: Int64,
        fc2_rows: Int32,
        wts: Int64,
        perm: Int64,
        shared: Int64,
        gate: Int64,
        gate_row_bytes: Int64,
        out: Int64,
        b0: Int64,
        b1: Int64,
        b2: Int64,
        b3: Int64,
        b4: Int64,
        b5: Int64,
        b6: Int64,
        b7: Int64,
        slot: Int32,
        counters: Int64,
        state_tensor: cute.Tensor,
        num_rows: Int32,
        grid_rows: Int32,
        hc_in: Int64,
        inj: Int64,
        norm_w: Int64,
        hc_out: Int64,
        y_out: Int64,
        ss_out: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, by, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        sm_ss = None
        if cutlass.const_expr(self.fuse_hc):
            sm_ss = cutlass.Array(
                Float32, 4 * (self.threads // 32), space=cutlass.AddressSpace.smem, alignment=16
            )
        col = (cta * Int32(self.threads) + tidx) * Int32(8)
        bufs = [b0, b1, b2, b3] if self.world == 4 else [b0, b1, b2, b3, b4, b5, b6, b7]
        row = by
        if cutlass.const_expr(self.plain):
            counter = counters + Int64(row * Int32(self.hidden // self.chunk) + cta) * Int64(4)
            cur_slot = _ld_b32_volatile(counter)
            local = _plain_partial(self, fc2, fc2_row_bytes, row, col)
        else:
            cur_slot = slot
            local = _local_partial(
                self,
                fc2,
                fc2_row_bytes,
                fc2_rows,
                wts,
                perm,
                shared,
                gate,
                gate_row_bytes,
                row,
                col,
            )
        _publish(self, local, bufs, cur_slot, row, col)
        if cutlass.const_expr(self.use_pdl and not self.early):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.pf_mode != 0 and not self.fuse_hc):
            _emit_ar_prefetch(
                tidx,
                cta,
                row,
                grid_rows,
                hc_in,
                inj,
                norm_w,
                hc_out,
                y_out,
                ss_out,
                self.hidden // self.chunk,
                self.threads,
                self.pf_mode,
                self.pf_max_chunks,
            )
        _reduce_store_clean(
            self,
            local,
            bufs,
            cur_slot,
            row,
            col,
            out,
            num_rows=num_rows,
            tidx=tidx,
            cta=cta,
            sm_ss=sm_ss,
            hc_in=hc_in,
            inj=inj,
            norm_w=norm_w,
            hc_out=hc_out,
            y_out=y_out,
            ss_out=ss_out,
            shared=shared,
            gate=gate,
            gate_row_bytes=gate_row_bytes,
        )
        if cutlass.const_expr(self.plain):
            cute.arch.sync_threads()
            _st_next_slot(counter, cur_slot, tidx)


def _twoshot_run(
    k,
    fc2,
    fc2_row_bytes,
    fc2_rows,
    wts,
    perm,
    shared,
    gate,
    gate_row_bytes,
    out,
    bufs,
    cur_slot,
    lr,
    col,
    num_rows,
    rpr,
    tidx=None,
    cta=None,
    sm_ss=None,
    hc_in=0,
    inj=0,
    norm_w=0,
    hc_out=0,
    y_out=0,
    ss_out=0,
):
    """Trace-time Two-Shot Lamport RS+AG helper: publishes all peer slices first (overlapping
    NVLink flight with local slice computation), polls & reduces own slice in rank order,
    then broadcasts own reduced slice and gathers peers' reduced slices."""
    own = bufs[k.rank]
    peers = [p for p in range(k.world) if p != k.rank]

    def _compute_slice(p_idx: int):
        r = Int32(p_idx) * rpr + lr
        safe_r = _clamp_row(r, num_rows)
        if k.plain:
            return _plain_partial(k, fc2, fc2_row_bytes, safe_r, col)
        return _local_partial(
            k, fc2, fc2_row_bytes, fc2_rows, wts, perm, shared, gate, gate_row_bytes, safe_r, col
        )

    # ---- Phase 1: Reduce-Scatter (publish peers FIRST so NVLink transfers overlap own compute) ----
    rs_row = Int32(_TS_RS_BASE) + lr
    rs_pub_off = _offset(k, cur_slot, k.rank, rs_row, col)
    for p in peers:
        loc = _compute_slice(p)
        _st_v4_volatile(bufs[p] + rs_pub_off, loc[0], loc[1], loc[2], loc[3])
    own_local = _compute_slice(k.rank)

    if k.use_pdl and not k.early:
        cute.arch.griddepcontrol_launch_dependents()

    if k.pf_mode != 0 and not k.fuse_hc:
        _emit_ar_prefetch(
            tidx,
            cta,
            lr,
            rpr,
            hc_in,
            inj,
            norm_w,
            hc_out,
            y_out,
            ss_out,
            k.hidden // k.chunk,
            k.threads,
            k.pf_mode,
            k.pf_max_chunks,
        )

    rs_addrs = [own + _offset(k, cur_slot, p, rs_row, col) for p in peers]
    got_rs = _poll3(*rs_addrs, tag="RS") if k.world == 4 else _poll7(*rs_addrs, tag="RS")
    words = {k.rank: list(own_local)}
    for i, p in enumerate(peers):
        words[p] = [got_rs[4 * i + j] for j in range(4)]
    red = [Float32(0.0)] * 8
    for r_idx in range(k.world):
        for j in range(4):
            v_lo, v_hi = _unpack_bf16x2(words[r_idx][j])
            red[2 * j] = _add(red[2 * j], v_lo)
            red[2 * j + 1] = _add(red[2 * j + 1], v_hi)
    reduced = [_sanitize(_pack_bf16x2(red[2 * j], red[2 * j + 1])) for j in range(4)]
    s = Int32(_SENTINEL_WORD)
    for a in rs_addrs:
        _st_v4_volatile(a, s, s, s, s)

    # ---- Phase 2: All-Gather (publish reduced slice, store own slice while AG is in flight, poll) ----
    ag_row = Int32(_TS_AG_BASE) + lr
    ag_pub_off = _offset(k, cur_slot, k.rank, ag_row, col)
    for p in peers:
        _st_v4_volatile(bufs[p] + ag_pub_off, reduced[0], reduced[1], reduced[2], reduced[3])

    my_row = Int32(k.rank) * rpr + lr
    if k.fuse_hc:
        _hc_store_row(
            k,
            reduced,
            my_row,
            num_rows,
            col,
            tidx,
            cta,
            sm_ss,
            hc_in,
            inj,
            norm_w,
            hc_out,
            y_out,
            ss_out,
            shared,
            gate,
            gate_row_bytes,
        )
    else:
        _st_v4_pred(
            out + Int64(_clamp_row(my_row, num_rows)) * Int64(k.hidden * 2) + Int64(col) * Int64(2),
            my_row,
            num_rows,
            reduced[0],
            reduced[1],
            reduced[2],
            reduced[3],
        )

    ag_addrs = [own + _offset(k, cur_slot, p, ag_row, col) for p in peers]
    got_ag = _poll3(*ag_addrs, tag="AG") if k.world == 4 else _poll7(*ag_addrs, tag="AG")
    for a in ag_addrs:
        _st_v4_volatile(a, s, s, s, s)
    for i, p in enumerate(peers):
        pr = Int32(p) * rpr + lr
        if k.fuse_hc:
            _hc_store_row(
                k,
                [got_ag[4 * i], got_ag[4 * i + 1], got_ag[4 * i + 2], got_ag[4 * i + 3]],
                pr,
                num_rows,
                col,
                tidx,
                cta,
                sm_ss,
                hc_in,
                inj,
                norm_w,
                hc_out,
                y_out,
                ss_out,
                shared,
                gate,
                gate_row_bytes,
            )
        else:
            _st_v4_pred(
                out + Int64(_clamp_row(pr, num_rows)) * Int64(k.hidden * 2) + Int64(col) * Int64(2),
                pr,
                num_rows,
                got_ag[4 * i],
                got_ag[4 * i + 1],
                got_ag[4 * i + 2],
                got_ag[4 * i + 3],
            )


class _TwoShotKernel:
    """Single-kernel Two-Shot Lamport Reduce-Scatter + All-Gather for larger decode batches
    (rows <= 128 on world=4 or 8). Uses disjoint rows [_TS_RS_BASE.._TS_AG_BASE-1] for RS and
    [_TS_AG_BASE.._TOTAL_BUF_ROWS-1] for AG. Grid: [HIDDEN // chunk, rpr, 1] -> <=80 CTAs on
    world=8 (chunk=512) and <=64 CTAs on world=4 (chunk=1280), strictly <= 1 CTA/SM."""

    def __init__(
        self,
        rank: int,
        chunk: int,
        use_pdl: bool,
        early: bool,
        has_shared: bool,
        plain: bool = False,
        buf_rows: int = _TOTAL_BUF_ROWS,
        world: int = WORLD,
        fuse_hc: bool = False,
        ext_shared: bool = False,
        pf_mode: int = 0,
        pf_max_chunks: int = 24,
    ):
        assert HIDDEN % chunk == 0 and chunk % 8 == 0
        assert world in (4, 8), world
        assert buf_rows >= _TOTAL_BUF_ROWS, buf_rows
        assert not (plain and has_shared), "the plain sum takes no shared addend"
        assert not (has_shared and ext_shared), "quarter and external shared are mutually exclusive"
        assert not (ext_shared and not fuse_hc), "ext_shared requires fuse_hc"
        assert not (fuse_hc and pf_mode != 0), "fuse_hc and pf_mode are mutually exclusive"
        self.rank = int(rank)
        self.world = int(world)
        self.hidden = HIDDEN
        self.top_k = TOP_K
        self.buf_rows = int(buf_rows)
        self.row_base = 0
        self.plain = bool(plain)
        self.chunk = int(chunk)
        self.threads = self.chunk // 8
        self.use_pdl = bool(use_pdl)
        self.early = bool(use_pdl) and bool(early)
        self.has_shared = bool(has_shared)
        self.fuse_hc = bool(fuse_hc)
        self.ext_shared = bool(ext_shared)
        self.pf_mode = int(pf_mode)
        self.pf_max_chunks = int(pf_max_chunks)

    @cute.jit
    def __call__(
        self,
        fc2: Int64,
        fc2_row_bytes: Int64,
        fc2_rows: Int32,
        wts: Int64,
        perm: Int64,
        shared: Int64,
        gate: Int64,
        gate_row_bytes: Int64,
        out: Int64,
        b0: Int64,
        b1: Int64,
        b2: Int64,
        b3: Int64,
        b4: Int64,
        b5: Int64,
        b6: Int64,
        b7: Int64,
        slot: Int32,
        counters: Int64,
        state: cute.Tensor,
        num_rows: Int32,
        rpr: Int32,
        hc_in: Int64,
        inj: Int64,
        norm_w: Int64,
        hc_out: Int64,
        y_out: Int64,
        ss_out: Int64,
        stream: CUstream,
    ):
        self.kernel(
            fc2,
            fc2_row_bytes,
            fc2_rows,
            wts,
            perm,
            shared,
            gate,
            gate_row_bytes,
            out,
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            slot,
            counters,
            state,
            num_rows,
            rpr,
            hc_in,
            inj,
            norm_w,
            hc_out,
            y_out,
            ss_out,
        ).launch(
            grid=[self.hidden // self.chunk, rpr, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        fc2: Int64,
        fc2_row_bytes: Int64,
        fc2_rows: Int32,
        wts: Int64,
        perm: Int64,
        shared: Int64,
        gate: Int64,
        gate_row_bytes: Int64,
        out: Int64,
        b0: Int64,
        b1: Int64,
        b2: Int64,
        b3: Int64,
        b4: Int64,
        b5: Int64,
        b6: Int64,
        b7: Int64,
        slot: Int32,
        counters: Int64,
        state_tensor: cute.Tensor,
        num_rows: Int32,
        rpr: Int32,
        hc_in: Int64,
        inj: Int64,
        norm_w: Int64,
        hc_out: Int64,
        y_out: Int64,
        ss_out: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, lr, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        sm_ss = None
        if cutlass.const_expr(self.fuse_hc):
            sm_ss = cutlass.Array(
                Float32, 4 * (self.threads // 32), space=cutlass.AddressSpace.smem, alignment=16
            )
        col = (cta * Int32(self.threads) + tidx) * Int32(8)
        bufs = [b0, b1, b2, b3] if self.world == 4 else [b0, b1, b2, b3, b4, b5, b6, b7]
        if cutlass.const_expr(self.plain):
            counter = counters + Int64(lr * Int32(self.hidden // self.chunk) + cta) * Int64(4)
            cur_slot = _ld_b32_volatile(counter)
        else:
            cur_slot = slot
        _twoshot_run(
            self,
            fc2,
            fc2_row_bytes,
            fc2_rows,
            wts,
            perm,
            shared,
            gate,
            gate_row_bytes,
            out,
            bufs,
            cur_slot,
            lr,
            col,
            num_rows,
            rpr,
            tidx=tidx,
            cta=cta,
            sm_ss=sm_ss,
            hc_in=hc_in,
            inj=inj,
            norm_w=norm_w,
            hc_out=hc_out,
            y_out=y_out,
            ss_out=ss_out,
        )
        if cutlass.const_expr(self.plain):
            cute.arch.sync_threads()
            _st_next_slot(counter, cur_slot, tidx)


_COMPILED: dict = {}


def _compile(
    rank: int,
    chunk: int,
    use_pdl: bool,
    early: bool,
    has_shared: bool = False,
    plain: bool = False,
    buf_rows: int = _TOTAL_BUF_ROWS,
    world: int = WORLD,
    two_shot: bool = False,
    row_base: int = 0,
    fuse_hc: bool = False,
    ext_shared: bool = False,
    pf_mode: int = 0,
    pf_max_chunks: int = 24,
):
    """The compiled launch of one shape, once a process."""
    key = (
        int(rank),
        int(chunk),
        bool(use_pdl),
        bool(use_pdl) and bool(early),
        bool(has_shared),
        bool(plain),
        int(buf_rows),
        int(world),
        bool(two_shot),
        int(row_base),
        bool(fuse_hc),
        bool(ext_shared),
        int(pf_mode),
        int(pf_max_chunks) if pf_mode else 0,
    )
    fn = _COMPILED.get(key)
    if fn is None:
        from cutlass.cute import runtime as cute_runtime

        if two_shot:
            kern = _TwoShotKernel(
                rank,
                chunk,
                use_pdl,
                early,
                has_shared,
                plain,
                buf_rows,
                world,
                fuse_hc=fuse_hc,
                ext_shared=ext_shared,
                pf_mode=pf_mode,
                pf_max_chunks=pf_max_chunks,
            )
        else:
            kern = _Kernel(
                rank,
                chunk,
                use_pdl,
                early,
                has_shared,
                plain,
                buf_rows,
                world,
                row_base,
                fuse_hc=fuse_hc,
                ext_shared=ext_shared,
                pf_mode=pf_mode,
                pf_max_chunks=pf_max_chunks,
            )
        z64, z32 = Int64(0), Int32(0)
        state_fake = cute_runtime.make_fake_compact_tensor(
            Int32, (4,), stride_order=(0,), assumed_align=16
        )
        fn = cute.compile(
            kern,
            z64, z64, z32, z64, z64, z64, z64, z64, z64,
            z64, z64, z64, z64, z64, z64, z64, z64,
            z32, z64, state_fake, z32, z32,
            z64, z64, z64, z64, z64, z64,
            stream=cute_runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )  # fmt: skip
        _COMPILED[key] = fn
    return fn


@dataclass
class TepFinar:
    """One rank's workspace and compiled launches across 3 strictly <= 1 CTA/SM disjoint regimes:
    - rows 1..small_max_rows : One-Shot chunk=512  (rows [0..27],   <=140 CTAs)
    - rows ..mid_max_rows    : One-Shot chunk=1280 (rows [28..91],  <=128 CTAs)
    - rows >=twoshot_min_rows: Two-Shot RS+AG      (rows [92..155], <=80 CTAs)"""

    rank: int
    chunk: int
    use_pdl: bool
    early: bool
    buffer: torch.Tensor
    peer_buffers: list
    peers: tuple
    state: torch.Tensor
    fn: object
    empty_fc2: torch.Tensor | None = None
    fn_shared: object = None
    #: Rows a slot holds and a launch serves (`MAX_ROWS`, or up to `WIDE_MAX_ROWS` when built so).
    max_rows: int = MAX_ROWS
    world: int = WORLD
    mnnvl_mem: object = None
    fn_mid: object = None
    fn_shared_mid: object = None
    fn_2shot: object = None
    fn_shared_2shot: object = None
    small_max_rows: int = _SMALL_MAX_ROWS
    mid_max_rows: int = _MID_MAX_ROWS
    twoshot_min_rows: int = _MID_MAX_ROWS + 1
    ts_chunk: int = CHUNK
    fn_hc: object = None
    fn_hc_mid: object = None
    fn_hc_2shot: object = None
    fn_hc_sh: object = None
    fn_hc_sh_mid: object = None
    fn_hc_sh_2shot: object = None
    fn_hc_ext: object = None
    fn_hc_ext_mid: object = None
    fn_hc_ext_2shot: object = None
    pf_fns: dict | None = None

    def ensure_pf_compiled(self, pf_mode: int, pf_max_chunks: int = 24) -> None:
        if self.pf_fns is None:
            self.pf_fns = {}
        key = (int(pf_mode), int(pf_max_chunks))
        if key not in self.pf_fns:
            has_sh = self.fn_shared is not None
            self.pf_fns[key] = (
                _compile(
                    self.rank,
                    self.chunk,
                    self.use_pdl,
                    self.early,
                    False,
                    world=self.world,
                    row_base=0,
                    pf_mode=pf_mode,
                    pf_max_chunks=pf_max_chunks,
                ),
                _compile(
                    self.rank,
                    CHUNK_MID,
                    self.use_pdl,
                    self.early,
                    False,
                    world=self.world,
                    row_base=_MID_ROW_BASE,
                    pf_mode=pf_mode,
                    pf_max_chunks=pf_max_chunks,
                ),
                _compile(
                    self.rank,
                    self.ts_chunk,
                    self.use_pdl,
                    self.early,
                    False,
                    world=self.world,
                    two_shot=True,
                    pf_mode=pf_mode,
                    pf_max_chunks=pf_max_chunks,
                ),
                _compile(
                    self.rank,
                    self.chunk,
                    self.use_pdl,
                    self.early,
                    True,
                    world=self.world,
                    row_base=0,
                    pf_mode=pf_mode,
                    pf_max_chunks=pf_max_chunks,
                )
                if has_sh
                else None,
                _compile(
                    self.rank,
                    CHUNK_MID,
                    self.use_pdl,
                    self.early,
                    True,
                    world=self.world,
                    row_base=_MID_ROW_BASE,
                    pf_mode=pf_mode,
                    pf_max_chunks=pf_max_chunks,
                )
                if has_sh
                else None,
                _compile(
                    self.rank,
                    self.ts_chunk,
                    self.use_pdl,
                    self.early,
                    True,
                    world=self.world,
                    two_shot=True,
                    pf_mode=pf_mode,
                    pf_max_chunks=pf_max_chunks,
                )
                if has_sh
                else None,
            )

    def ss_units(self, rows: int) -> int:
        r = int(rows)
        if r >= self.twoshot_min_rows:
            return _ss_units(self.ts_chunk)
        if r <= self.small_max_rows:
            return _ss_units(self.chunk)
        return _ss_units(CHUNK_MID)

    def ensure_hc_compiled(self, with_shared: bool = False, with_ext_shared: bool = True) -> None:
        if self.fn_hc is None:
            self.fn_hc = _compile(
                self.rank,
                self.chunk,
                self.use_pdl,
                self.early,
                world=self.world,
                row_base=0,
                fuse_hc=True,
            )
            self.fn_hc_mid = _compile(
                self.rank,
                CHUNK_MID,
                self.use_pdl,
                self.early,
                world=self.world,
                row_base=_MID_ROW_BASE,
                fuse_hc=True,
            )
            self.fn_hc_2shot = _compile(
                self.rank,
                self.ts_chunk,
                self.use_pdl,
                self.early,
                world=self.world,
                two_shot=True,
                fuse_hc=True,
            )
        if with_shared and self.fn_hc_sh is None:
            self.fn_hc_sh = _compile(
                self.rank,
                self.chunk,
                self.use_pdl,
                self.early,
                True,
                world=self.world,
                row_base=0,
                fuse_hc=True,
            )
            self.fn_hc_sh_mid = _compile(
                self.rank,
                CHUNK_MID,
                self.use_pdl,
                self.early,
                True,
                world=self.world,
                row_base=_MID_ROW_BASE,
                fuse_hc=True,
            )
            self.fn_hc_sh_2shot = _compile(
                self.rank,
                self.ts_chunk,
                self.use_pdl,
                self.early,
                True,
                world=self.world,
                two_shot=True,
                fuse_hc=True,
            )
        if with_ext_shared and self.fn_hc_ext is None:
            self.fn_hc_ext = _compile(
                self.rank,
                self.chunk,
                self.use_pdl,
                self.early,
                False,
                world=self.world,
                row_base=0,
                fuse_hc=True,
                ext_shared=True,
            )
            self.fn_hc_ext_mid = _compile(
                self.rank,
                CHUNK_MID,
                self.use_pdl,
                self.early,
                False,
                world=self.world,
                row_base=_MID_ROW_BASE,
                fuse_hc=True,
                ext_shared=True,
            )
            self.fn_hc_ext_2shot = _compile(
                self.rank,
                self.ts_chunk,
                self.use_pdl,
                self.early,
                False,
                world=self.world,
                two_shot=True,
                fuse_hc=True,
                ext_shared=True,
            )

    def fused_hc(
        self,
        fc2,
        wts,
        perm,
        rows: int,
        slot: int,
        hc_in,
        inj,
        norm_w,
        shared=None,
        gate=None,
        ext_shared: bool = False,
    ):
        has_q = shared is not None and not ext_shared
        has_e = shared is not None and ext_shared
        if not (
            self.takes(fc2, wts, perm, rows)
            and 0 <= slot < SLOTS
            and hc_in.dtype == torch.bfloat16
            and tuple(hc_in.shape) == (rows, 4 * HIDDEN)
            and hc_in.is_contiguous()
            and hc_in.data_ptr() % 16 == 0
            and inj.dtype == torch.bfloat16
            and tuple(inj.shape) == (rows, 4)
            and inj.is_contiguous()
            and inj.data_ptr() % 2 == 0
            and norm_w.dtype == torch.bfloat16
            and norm_w.numel() == 4 * HIDDEN
            and norm_w.is_contiguous()
            and norm_w.data_ptr() % 16 == 0
            and (not has_q or self.takes_shared(shared, gate, rows))
            and (
                not has_e
                or (
                    gate is not None
                    and shared.dtype == torch.bfloat16
                    and tuple(shared.shape) == (rows, HIDDEN)
                    and shared.is_contiguous()
                    and shared.data_ptr() % 16 == 0
                    and gate.dtype == torch.bfloat16
                    and gate.shape[0] == rows
                    and gate.data_ptr() % 2 == 0
                )
            )
        ):
            raise RuntimeError(f"tep_finar fused_hc: invalid operands at rows={rows}, slot={slot}")
        if fc2.shape[0] == 0:
            if self.empty_fc2 is None or self.empty_fc2.device != fc2.device:
                self.empty_fc2 = torch.zeros((1, HIDDEN), dtype=torch.bfloat16, device=fc2.device)
            fc2 = self.empty_fc2
        if wts.data_ptr() % 4:
            wts = wts.clone()
        r = int(rows)
        units = self.ss_units(r)
        hc_out = torch.empty_like(hc_in)
        y_out = torch.empty_like(hc_in)
        ss_out = torch.empty((r, 4, units), dtype=torch.float32, device=fc2.device)
        p8 = self.peers + (0,) * (8 - len(self.peers))
        has_q = shared is not None and not ext_shared
        has_e = shared is not None and ext_shared
        if r >= self.twoshot_min_rows:
            grid_rows = (r + self.world - 1) // self.world
            launch_fn = (
                self.fn_hc_sh_2shot
                if has_q
                else (self.fn_hc_ext_2shot if has_e else self.fn_hc_2shot)
            )
        elif r <= self.small_max_rows:
            grid_rows = r
            launch_fn = self.fn_hc_sh if has_q else (self.fn_hc_ext if has_e else self.fn_hc)
        else:
            grid_rows = r
            launch_fn = (
                self.fn_hc_sh_mid if has_q else (self.fn_hc_ext_mid if has_e else self.fn_hc_mid)
            )
        launch_fn(
            fc2.data_ptr(),
            fc2.stride(0) * 2,
            fc2.shape[0],
            wts.data_ptr(),
            perm.data_ptr(),
            shared.data_ptr() if (has_q or has_e) else 0,
            gate.data_ptr() if (has_q or has_e) else 0,
            gate.stride(0) * 2 if (has_q or has_e) else 0,
            0,
            p8[0],
            p8[1],
            p8[2],
            p8[3],
            p8[4],
            p8[5],
            p8[6],
            p8[7],
            int(slot),
            0,
            self.state,
            r,
            int(grid_rows),
            hc_in.data_ptr(),
            inj.data_ptr(),
            norm_w.data_ptr(),
            hc_out.data_ptr(),
            y_out.data_ptr(),
            ss_out.data_ptr(),
        )
        return hc_out, y_out, ss_out

    @property
    def max_grid_rows(self) -> int:
        return self.mid_max_rows

    @property
    def workspace_bytes(self) -> int:
        return self.buffer.numel() * self.buffer.element_size()

    def launch_ctas(self, rows: int) -> int:
        r = int(rows)
        if r >= self.twoshot_min_rows:
            return (HIDDEN // self.ts_chunk) * ((r + self.world - 1) // self.world)
        if r <= self.small_max_rows:
            return (HIDDEN // self.chunk) * r
        return (HIDDEN // CHUNK_MID) * r

    def takes(self, fc2: torch.Tensor, wts: torch.Tensor, perm: torch.Tensor, rows: int) -> bool:
        """Whether the launch takes these operands (host values every rank shares at a step)."""
        return (
            1 <= rows <= self.max_rows
            and fc2.dtype == torch.bfloat16
            and fc2.dim() == 2
            and fc2.shape[1] == HIDDEN
            and fc2.stride(1) == 1
            and (fc2.stride(0) * 2) % 16 == 0
            and fc2.data_ptr() % 16 == 0
            and wts.dtype == torch.bfloat16
            and tuple(wts.shape) == (rows, TOP_K)
            and wts.is_contiguous()
            and perm.dtype == torch.int32
            and tuple(perm.shape) == (rows, TOP_K)
            and perm.is_contiguous()
        )

    def takes_shared(self, shared, gate, rows: int) -> bool:
        """Whether the shared-addend launch takes `shared` `[rows, 2560]` fp32 (dense) and its
        gate logit `gate` `[rows, 1]` bf16 at any row pitch (both given)."""
        return (
            self.fn_shared is not None
            and shared is not None
            and gate is not None
            and shared.dtype == torch.float32
            and tuple(shared.shape) == (rows, HIDDEN)
            and shared.is_contiguous()
            and shared.data_ptr() % 16 == 0
            and gate.dtype == torch.bfloat16
            and gate.dim() == 2
            and tuple(gate.shape) == (rows, 1)
            and gate.data_ptr() % 2 == 0
        )

    def __call__(
        self, fc2, wts, perm, rows: int, slot: int, shared=None, gate=None, pf_cfg=None, out=None
    ):
        with_shared = shared is not None or gate is not None
        if not (
            self.takes(fc2, wts, perm, rows)
            and 0 <= slot < SLOTS
            and (not with_shared or self.takes_shared(shared, gate, rows))
        ):
            raise RuntimeError(
                "tep_finalize_allreduce: operands outside the compiled layout: fc2 "
                f"{fc2.dtype} {tuple(fc2.shape)} strides {tuple(fc2.stride())}, wts {wts.dtype} "
                f"{tuple(wts.shape)}, perm {perm.dtype} {tuple(perm.shape)}, rows {rows}, slot {slot}"
                + (
                    f", shared {shared.dtype} {tuple(shared.shape)}, gate {gate.dtype} "
                    f"{tuple(gate.shape)}, shared launch built {self.fn_shared is not None}"
                    if with_shared and shared is not None and gate is not None
                    else (", shared and gate must be given together" if with_shared else "")
                )
            )
        if fc2.shape[0] == 0:
            if self.empty_fc2 is None or self.empty_fc2.device != fc2.device:
                self.empty_fc2 = torch.zeros((1, HIDDEN), dtype=torch.bfloat16, device=fc2.device)
            fc2 = self.empty_fc2
        if wts.data_ptr() % 4:
            wts = wts.clone()  # the kernel loads the weights in 32-bit pairs
        if out is None:
            out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=fc2.device)
        elif not (
            out.dtype == torch.bfloat16
            and tuple(out.shape) == (rows, HIDDEN)
            and out.is_contiguous()
            and out.device == fc2.device
            and out.data_ptr() % 16 == 0
        ):
            raise RuntimeError(
                f"tep_finalize_allreduce: invalid destination out {out.dtype} {tuple(out.shape)}"
            )
        p8 = self.peers + (0,) * (8 - len(self.peers))
        r = int(rows)
        pf_args = (0, 0, 0, 0, 0, 0)
        if pf_cfg is not None:
            pf_mode, spans, pf_max_chunks = pf_cfg
            if spans:
                key = (int(pf_mode), int(pf_max_chunks))
                if self.pf_fns is None or key not in self.pf_fns:
                    self.ensure_pf_compiled(int(pf_mode), int(pf_max_chunks))
                f_sm, f_md, f_2s, fs_sm, fs_md, fs_2s = self.pf_fns[key]
                s3 = list(spans[:3]) + [(0, 0)] * (3 - min(len(spans), 3))
                pf_args = (s3[0][0], s3[0][1], s3[1][0], s3[1][1], s3[2][0], s3[2][1])
                if r >= self.twoshot_min_rows:
                    grid_rows = (r + self.world - 1) // self.world
                    launch_fn = fs_2s if with_shared else f_2s
                elif r <= self.small_max_rows:
                    grid_rows = r
                    launch_fn = fs_sm if with_shared else f_sm
                else:
                    grid_rows = r
                    launch_fn = fs_md if with_shared else f_md
            else:
                pf_cfg = None
        if pf_cfg is None:
            if r >= self.twoshot_min_rows:
                grid_rows = (r + self.world - 1) // self.world
                launch_fn = self.fn_shared_2shot if with_shared else self.fn_2shot
            elif r <= self.small_max_rows:
                grid_rows = r
                launch_fn = self.fn_shared if with_shared else self.fn
            else:
                grid_rows = r
                launch_fn = self.fn_shared_mid if with_shared else self.fn_mid
        launch_fn(
            fc2.data_ptr(),
            fc2.stride(0) * 2,
            fc2.shape[0],
            wts.data_ptr(),
            perm.data_ptr(),
            shared.data_ptr() if with_shared else 0,
            gate.data_ptr() if with_shared else 0,
            gate.stride(0) * 2 if with_shared else 0,
            out.data_ptr(),
            p8[0],
            p8[1],
            p8[2],
            p8[3],
            p8[4],
            p8[5],
            p8[6],
            p8[7],
            int(slot),
            0,
            self.state,
            r,
            int(grid_rows),
            *pf_args,
        )
        return out


class _TepRefused(RuntimeError):
    """All TP ranks declined setup and completed cleanup."""


# A failed fence or collective can leave peer writes in flight until worker teardown.
_retained_targets: list[_TepSetup] = []


@dataclass(eq=False, slots=True)
class _TepSetup:
    """Keep allocations alive across setup, including failures before a producer returns."""

    optional: bool = False
    owner: TpMnnvlMemory | None = None
    buffer: torch.Tensor | None = None
    handle: object | None = None
    op: TepFinar | TepTpSum | None = None
    state: torch.Tensor | None = None
    empty_fc2: torch.Tensor | None = None
    counters: torch.Tensor | None = None
    counters_mid: torch.Tensor | None = None
    counters_2shot: torch.Tensor | None = None
    checks: list = field(default_factory=list)

    def __post_init__(self) -> None:
        # Reserve the worker's reference before any allocation can have outstanding writes.
        _retained_targets.append(self)

    def release(self) -> None:
        """Drop the worker's reference only after checked rollback or handoff."""
        _retained_targets.remove(self)


def _check_ready(
    ok,
    dev,
    error: BaseException | None,
    message: str,
    *,
    setup: _TepSetup | None,
    required: bool = False,
    rollback: bool = False,
) -> bool:
    """Fence local work before the TP decision. Only a confirmed refusal permits fallback."""
    if isinstance(ok, torch.Tensor):
        assert setup is not None
        _check_world_ready(ok, dev, error, message, setup)
        return True

    from tensorrt_llm._torch.distributed.mnnvl_memory import _transport_failed
    from tensorrt_llm._torch.distributed.peer_buffers import (
        _READY,
        _UNSAFE,
        PeerBuffers,
        _setup_cause,
    )

    owner = setup.owner if setup is not None else None
    try:
        if error is not None and _transport_failed(error):
            raise error
        terminal = (
            required
            or isinstance(error, RuntimeInitError)
            or (error is not None and not isinstance(error, Exception))
        )
        try:
            torch.cuda.synchronize(dev)
        except BaseException as exc:
            error = _setup_cause(error, exc)
            terminal = True
        status = ok.decide(_READY if error is None else _UNSAFE if terminal else 0, error)
        if status < 0:
            if isinstance(error, RuntimeInitError) or (
                error is not None and not isinstance(error, Exception)
            ):
                raise error
            raise RuntimeInitError(message) from error
    except BaseException:
        if owner is not None:
            owner.quarantine()
        raise
    if status == _READY:
        return True
    if rollback or owner is not None:
        PeerBuffers._rollback_mnnvl(ok, owner)
    # Only the optional input phase can fail to reserve a holder.
    if setup is not None:
        setup.release()
        if not setup.optional:
            raise _TepRefused(message) from error
    with suppress(Exception):
        reason = f" ({error!r})" if error is not None else ""
        logger.warning(f"{message}. Falling back to stock tp_sum{reason}")
    return False


def _check_world_ready(
    ok, dev, error: BaseException | None, message: str, setup: _TepSetup
) -> None:
    """Mapping-free launchers can have an NCCL-only WORLD group."""
    import torch.distributed as dist

    try:
        if error is not None:
            terminal = isinstance(error, RuntimeInitError) or not isinstance(error, Exception)
            ok.fill_(-1 if terminal else 0)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=dist.group.WORLD)
        torch.cuda.synchronize(dev)
        status = int(ok.item())
        if status < 0:
            if error is not None and not isinstance(error, Exception):
                raise error
            raise RuntimeInitError("Terminal TEP preparation failure") from error
    except BaseException as exc:
        if not isinstance(exc, Exception) or isinstance(exc, RuntimeInitError):
            raise
        raise RuntimeInitError("TEP WORLD readiness reduction failed") from exc
    if not status:
        setup.release()
        if error is not None:
            raise error
        raise RuntimeError(message)


def _alloc_symmetric(shape, world: int, rank: int, dev, mapping, vote, setup: "_TepSetup"):
    """Initialize symmetric bf16 slots and confirm readiness before exposing peer pointers."""
    import torch.distributed as dist

    prepared = err = None
    if mapping is not None and (mapping.is_multi_node() or world > 4):
        from tensorrt_llm._torch.distributed.mnnvl_memory import TpMnnvlMemory

        numel = 1
        for s in shape:
            numel *= int(s)
        try:
            # Reuse the agreed Gloo group and scalar. MPI allocation has its own TP split.
            if vote.pg is not None:
                setup.owner = mem = TpMnnvlMemory(mapping, numel * 2, vote=vote)
            else:
                setup.owner = mem = TpMnnvlMemory(mapping, numel * 2)
            all_buf = mem.as_torch_strided_tensor(torch.bfloat16)
            setup.buffer = buffer = all_buf[rank, :numel].view(shape)
            buffer.view(torch.int16).fill_(_NEG_ZERO_BF16_I16)
            peer_buffers = [all_buf[p, :numel].view(shape) for p in range(world)]
            peers = tuple(int(b.data_ptr()) for b in peer_buffers)
            if not all(p % 16 == 0 for p in peers):
                raise RuntimeError(f"tep_finalize_allreduce: unaligned MNNVL peer buffers: {peers}")
            prepared = buffer, peer_buffers, peers, mem
        except BaseException as exc:
            err = exc
        try:
            if not _check_ready(
                vote,
                dev,
                err,
                "TEP MNNVL symmetric buffer setup failed on a TP rank",
                setup=setup,
                rollback=True,
            ):
                return None
        finally:
            del err
        assert prepared is not None
        return prepared

    import torch.distributed._symmetric_memory as symm_mem

    group = dist.group.WORLD
    ok = vote if vote is not None else torch.ones(1, dtype=torch.int32, device=dev)
    try:
        setup.buffer = buffer = symm_mem.empty(shape, dtype=torch.bfloat16, device=dev)
        buffer.view(torch.int16).fill_(_NEG_ZERO_BF16_I16)
    except BaseException as exc:
        err = exc
    try:
        if not _check_ready(
            ok,
            dev,
            err,
            "tep_finalize_allreduce: symmetric buffer allocation failed on a peer rank",
            setup=setup,
        ):
            return None
    finally:
        del err
    try:
        setup.handle = handle = symm_mem.rendezvous(
            buffer, group=getattr(group, "group_name", group)
        )
    except Exception as exc:
        # Peers may still be inside rendezvous. Only worker-set teardown is safe here.
        raise RuntimeInitError("TEP symmetric memory rendezvous failed") from exc
    err = None
    try:
        peer_buffers = [handle.get_buffer(p, buffer.shape, buffer.dtype) for p in range(world)]
        peers = tuple(int(b.data_ptr()) for b in peer_buffers)
        if not all(p % 16 == 0 for p in peers):
            raise RuntimeError(f"tep_finalize_allreduce: unaligned peer buffers: {peers}")
        prepared = buffer, peer_buffers, peers, None
    except BaseException as exc:
        err = exc
    try:
        if not _check_ready(
            ok,
            dev,
            err,
            "tep_finalize_allreduce: symmetric peer buffer mapping failed on a peer rank",
            setup=setup,
        ):
            return None
    finally:
        del err
    assert prepared is not None
    return prepared


def _check_rank_config_agreement(cfg_tuple, world: int, label: str) -> None:
    """Fail fast if any rank disagrees on chunk / residency regime / twoshot configuration."""
    import torch.distributed as dist

    gathered = [None] * world
    try:
        dist.all_gather_object(gathered, cfg_tuple)
    except Exception as exc:
        raise RuntimeInitError("TEP WORLD configuration exchange failed") from exc
    if len(set(gathered)) != 1:
        raise RuntimeError(f"{label}: rank config mismatch across TP group: {gathered}")


def _build_config(
    rank, world, mapping, chunk, max_rows, use_pdl, early, with_shared, label, setup
) -> tuple | None:
    """Guard local parsing and compare a fixed-width configuration before allocation."""
    import torch.distributed as dist

    vote = None
    if mapping is not None:
        from tensorrt_llm._torch.distributed.peer_buffers import _PeerVote

        vote = _PeerVote.for_tp(mapping)
    error = config = None
    fields = (0,) * 10
    optional = setup is not None and setup.optional
    try:
        assert world in (4, 8), world
        if not dist.is_initialized() or dist.get_world_size() != world or dist.get_rank() != rank:
            raise RuntimeInitError(f"{label}: torch WORLD does not match the ordered TP group")
        raw = os.environ.get("TRTLLM_QWEN4_EXP_TEP_FINAR_CHUNK", "").strip()
        chunk = int(raw) if raw else chunk
        assert chunk in CHUNKS, chunk
        assert 1 <= max_rows <= WIDE_MAX_ROWS, max_rows
        dev = torch.device("cuda", torch.cuda.current_device())
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        regimes = _resolve_regimes(chunk, sms, world, optional=optional)
        if regimes is not None:
            fields = (chunk, *regimes, sms, max_rows, use_pdl, early, with_shared)
            shape = (SLOTS, world, _TOTAL_BUF_ROWS * HIDDEN)
            if setup is None:
                setup = _TepSetup()
            config = (vote, dev, chunk, *regimes, shape, setup)
    except BaseException as exc:
        if vote is None:
            if setup is not None:
                setup.release()
            raise
        error = exc
    agreed = False
    try:
        if vote is None:
            _check_rank_config_agreement(fields[:6], world, label)
        elif not vote.agree(fields, error) or config is None:
            if not optional:
                raise _TepRefused(f"{label}: rank config mismatch across TP group")
            with suppress(Exception):
                logger.warning(
                    "TP sum needs matching settings and sufficient resident CTAs. "
                    "Falling back to stock tp_sum."
                )
            return None
        agreed = True
        return config
    finally:
        del error
        if setup is not None and not agreed:
            setup.release()


def build(
    rank: int,
    use_pdl: bool,
    early: bool = False,
    chunk: int = CHUNK,
    with_shared: bool = False,
    max_rows: int = MAX_ROWS,
    world: int = WORLD,
    mapping=None,
    *,
    setup: _TepSetup | None = None,
) -> TepFinar:
    """Pin the three disjoint-regime slots over the torch/MNNVL TP group (4 or 8 ranks of one
    NVLink domain) and compile strictly <= 1 CTA/SM launches. Collective."""
    direct = setup is None
    config = _build_config(
        rank, world, mapping, chunk, max_rows, use_pdl, early, with_shared, "tep_finar", setup
    )
    assert config is not None
    vote, dev, chunk, small_max, mid_max, ts_min, ts_chunk, shape, setup = config
    ok = vote if vote is not None else torch.ones(1, dtype=torch.int32, device=dev)
    buffers = _alloc_symmetric(shape, world, rank, dev, mapping, vote, setup)
    assert buffers is not None
    buffer, peer_buffers, peers, mnnvl_mem = buffers
    result = err = None
    try:
        setup.state = state = torch.zeros(4, dtype=torch.int32, device=dev)
        setup.empty_fc2 = empty_fc2 = torch.zeros((1, HIDDEN), dtype=torch.bfloat16, device=dev)
        fn = _compile(rank, chunk, use_pdl, early, world=world, row_base=0)
        fn_mid = _compile(rank, CHUNK_MID, use_pdl, early, world=world, row_base=_MID_ROW_BASE)
        fn_2shot = _compile(rank, ts_chunk, use_pdl, early, world=world, two_shot=True)
        fn_shared = (
            _compile(rank, chunk, use_pdl, early, True, world=world, row_base=0)
            if with_shared
            else None
        )
        fn_shared_mid = (
            _compile(rank, CHUNK_MID, use_pdl, early, True, world=world, row_base=_MID_ROW_BASE)
            if with_shared
            else None
        )
        fn_shared_2shot = (
            _compile(rank, ts_chunk, use_pdl, early, True, world=world, two_shot=True)
            if with_shared
            else None
        )
        setup.op = result = TepFinar(
            rank,
            int(chunk),
            bool(use_pdl),
            bool(use_pdl) and bool(early),
            buffer,
            peer_buffers,
            peers,
            state,
            fn,
            empty_fc2=empty_fc2,
            fn_shared=fn_shared,
            max_rows=int(max_rows),
            world=world,
            mnnvl_mem=mnnvl_mem,
            fn_mid=fn_mid,
            fn_shared_mid=fn_shared_mid,
            fn_2shot=fn_2shot,
            fn_shared_2shot=fn_shared_2shot,
            small_max_rows=small_max,
            mid_max_rows=mid_max,
            twoshot_min_rows=ts_min,
            ts_chunk=ts_chunk,
        )
        if vote is None:
            torch.cuda.synchronize(dev)
    except BaseException as exc:
        err = exc
    try:
        ready = _check_ready(
            ok,
            dev,
            err,
            "tep_finalize_allreduce.build failed on a peer rank",
            setup=setup,
        )
    finally:
        del err
    assert ready
    assert result is not None
    if direct:
        setup.release()
    return result


#: Rows the plain sum serves (`build_tp_sum`): 1..32 requests of four verify rows.
TP_SUM_MAX_ROWS = 128
#: Columns a CTA of the plain sum (small regime): 5 CTAs of 64 threads a row.
TP_SUM_CHUNK = CHUNK


@dataclass
class TepTpSum:
    """`build_tp_sum`'s workspace across 3 strictly <= 1 CTA/SM disjoint regimes with independent
    device slot counters (`counters`, `counters_mid`, `counters_2shot`) so arbitrary interleaved
    row counts in eager or CUDA-graph replay never collide."""

    rank: int
    use_pdl: bool
    early: bool
    buffer: torch.Tensor
    peer_buffers: list
    peers: tuple
    state: torch.Tensor
    fn: object
    counters: torch.Tensor
    world: int = WORLD
    mnnvl_mem: object = None
    fn_mid: object = None
    counters_mid: torch.Tensor | None = None
    fn_2shot: object = None
    counters_2shot: torch.Tensor | None = None
    small_max_rows: int = _SMALL_MAX_ROWS
    mid_max_rows: int = _MID_MAX_ROWS
    twoshot_min_rows: int = _MID_MAX_ROWS + 1
    chunk: int = TP_SUM_CHUNK
    ts_chunk: int = CHUNK
    fn_hc: object = None
    fn_hc_mid: object = None
    fn_hc_2shot: object = None
    pf_fns: dict | None = None

    def ensure_pf_compiled(self, pf_mode: int, pf_max_chunks: int = 24) -> None:
        if self.pf_fns is None:
            self.pf_fns = {}
        key = (int(pf_mode), int(pf_max_chunks))
        if key not in self.pf_fns:
            self.pf_fns[key] = (
                _compile(
                    self.rank,
                    self.chunk,
                    self.use_pdl,
                    self.early,
                    plain=True,
                    world=self.world,
                    row_base=0,
                    pf_mode=pf_mode,
                    pf_max_chunks=pf_max_chunks,
                ),
                _compile(
                    self.rank,
                    CHUNK_MID,
                    self.use_pdl,
                    self.early,
                    plain=True,
                    world=self.world,
                    row_base=_MID_ROW_BASE,
                    pf_mode=pf_mode,
                    pf_max_chunks=pf_max_chunks,
                ),
                _compile(
                    self.rank,
                    self.ts_chunk,
                    self.use_pdl,
                    self.early,
                    plain=True,
                    world=self.world,
                    two_shot=True,
                    pf_mode=pf_mode,
                    pf_max_chunks=pf_max_chunks,
                ),
            )

    def ss_units(self, rows: int) -> int:
        r = int(rows)
        if r >= self.twoshot_min_rows:
            return _ss_units(self.ts_chunk)
        if r <= self.small_max_rows:
            return _ss_units(self.chunk)
        return _ss_units(CHUNK_MID)

    def ensure_hc_compiled(self) -> None:
        if self.fn_hc is None:
            self.fn_hc = _compile(
                self.rank,
                self.chunk,
                self.use_pdl,
                self.early,
                plain=True,
                world=self.world,
                row_base=0,
                fuse_hc=True,
            )
            self.fn_hc_mid = _compile(
                self.rank,
                CHUNK_MID,
                self.use_pdl,
                self.early,
                plain=True,
                world=self.world,
                row_base=_MID_ROW_BASE,
                fuse_hc=True,
            )
            self.fn_hc_2shot = _compile(
                self.rank,
                self.ts_chunk,
                self.use_pdl,
                self.early,
                plain=True,
                world=self.world,
                two_shot=True,
                fuse_hc=True,
            )

    def fused_hc(
        self, x: torch.Tensor, hc_in: torch.Tensor, inj: torch.Tensor, norm_w: torch.Tensor
    ):
        rows = int(x.shape[0])
        if not (
            self.takes(x)
            and hc_in.dtype == torch.bfloat16
            and tuple(hc_in.shape) == (rows, 4 * HIDDEN)
            and hc_in.is_contiguous()
            and hc_in.data_ptr() % 16 == 0
            and inj.dtype == torch.bfloat16
            and tuple(inj.shape) == (rows, 4)
            and inj.is_contiguous()
            and inj.data_ptr() % 2 == 0
            and norm_w.dtype == torch.bfloat16
            and norm_w.numel() == 4 * HIDDEN
            and norm_w.is_contiguous()
            and norm_w.data_ptr() % 16 == 0
        ):
            raise RuntimeError(f"tep_tpsum fused_hc: invalid operands at rows={rows}")
        units = self.ss_units(rows)
        hc_out = torch.empty_like(hc_in)
        y_out = torch.empty_like(hc_in)
        ss_out = torch.empty((rows, 4, units), dtype=torch.float32, device=x.device)
        p8 = self.peers + (0,) * (8 - len(self.peers))
        if rows >= self.twoshot_min_rows:
            grid_rows = (rows + self.world - 1) // self.world
            launch_fn = self.fn_hc_2shot
            ctr_ptr = self.counters_2shot.data_ptr()
        elif rows <= self.small_max_rows:
            grid_rows = rows
            launch_fn = self.fn_hc
            ctr_ptr = self.counters.data_ptr()
        else:
            grid_rows = rows
            launch_fn = self.fn_hc_mid
            ctr_ptr = self.counters_mid.data_ptr()
        launch_fn(
            x.data_ptr(),
            x.stride(0) * 2,
            rows,
            0,
            0,
            0,
            0,
            0,
            0,
            p8[0],
            p8[1],
            p8[2],
            p8[3],
            p8[4],
            p8[5],
            p8[6],
            p8[7],
            0,
            ctr_ptr,
            self.state,
            rows,
            int(grid_rows),
            hc_in.data_ptr(),
            inj.data_ptr(),
            norm_w.data_ptr(),
            hc_out.data_ptr(),
            y_out.data_ptr(),
            ss_out.data_ptr(),
        )
        return hc_out, y_out, ss_out

    @property
    def workspace_bytes(self) -> int:
        return self.buffer.numel() * self.buffer.element_size()

    def launch_ctas(self, rows: int) -> int:
        r = int(rows)
        if r >= self.twoshot_min_rows:
            return (HIDDEN // self.ts_chunk) * ((r + self.world - 1) // self.world)
        if r <= self.small_max_rows:
            return (HIDDEN // self.chunk) * r
        return (HIDDEN // CHUNK_MID) * r

    @staticmethod
    def takes(x: torch.Tensor) -> bool:
        """Whether the plain launch takes `x` (host values every rank of the group shares)."""
        return (
            x.dtype == torch.bfloat16
            and x.dim() == 2
            and 1 <= x.shape[0] <= TP_SUM_MAX_ROWS
            and x.shape[1] == HIDDEN
            and x.stride(1) == 1
            and (x.stride(0) * 2) % 16 == 0
            and x.data_ptr() % 16 == 0
        )

    def __call__(
        self, x: torch.Tensor, _slot=None, pf_cfg=None, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`x`'s sum over the group. Collective: every rank calls it at the same point with the
        same rows; the slots come from per-regime device counters, safe in eager or graph replay."""
        if not self.takes(x):
            raise RuntimeError(
                f"tep tp_sum: operand outside the compiled layout: {x.dtype} {tuple(x.shape)} "
                f"strides {tuple(x.stride())}"
            )
        rows = int(x.shape[0])
        if out is None:
            out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=x.device)
        elif not (
            out.dtype == torch.bfloat16
            and tuple(out.shape) == (rows, HIDDEN)
            and out.is_contiguous()
            and out.device == x.device
            and out.data_ptr() % 16 == 0
        ):
            raise RuntimeError(
                f"tep tp_sum: invalid destination out {out.dtype} {tuple(out.shape)}"
            )
        p8 = self.peers + (0,) * (8 - len(self.peers))
        pf_args = (0, 0, 0, 0, 0, 0)
        if pf_cfg is not None:
            pf_mode, spans, pf_max_chunks = pf_cfg
            if spans:
                key = (int(pf_mode), int(pf_max_chunks))
                if self.pf_fns is None or key not in self.pf_fns:
                    self.ensure_pf_compiled(int(pf_mode), int(pf_max_chunks))
                f_sm, f_md, f_2s = self.pf_fns[key]
                s3 = list(spans[:3]) + [(0, 0)] * (3 - min(len(spans), 3))
                pf_args = (s3[0][0], s3[0][1], s3[1][0], s3[1][1], s3[2][0], s3[2][1])
                if rows >= self.twoshot_min_rows:
                    grid_rows = (rows + self.world - 1) // self.world
                    launch_fn = f_2s
                    ctr_ptr = self.counters_2shot.data_ptr()
                elif rows <= self.small_max_rows:
                    grid_rows = rows
                    launch_fn = f_sm
                    ctr_ptr = self.counters.data_ptr()
                else:
                    grid_rows = rows
                    launch_fn = f_md
                    ctr_ptr = self.counters_mid.data_ptr()
            else:
                pf_cfg = None
        if pf_cfg is None:
            if rows >= self.twoshot_min_rows:
                grid_rows = (rows + self.world - 1) // self.world
                launch_fn = self.fn_2shot
                ctr_ptr = self.counters_2shot.data_ptr()
            elif rows <= self.small_max_rows:
                grid_rows = rows
                launch_fn = self.fn
                ctr_ptr = self.counters.data_ptr()
            else:
                grid_rows = rows
                launch_fn = self.fn_mid
                ctr_ptr = self.counters_mid.data_ptr()
        launch_fn(
            x.data_ptr(),
            x.stride(0) * 2,
            rows,
            0,
            0,
            0,
            0,
            0,
            out.data_ptr(),
            p8[0],
            p8[1],
            p8[2],
            p8[3],
            p8[4],
            p8[5],
            p8[6],
            p8[7],
            0,
            ctr_ptr,
            self.state,
            rows,
            int(grid_rows),
            *pf_args,
        )
        return out


def build_tp_sum(
    rank: int,
    use_pdl: bool,
    early: bool = False,
    world: int = WORLD,
    mapping=None,
    *,
    setup: _TepSetup | None = None,
) -> TepTpSum | None:
    """The plain TP sum (`TepTpSum`) over the 4- or 8-rank TP group of one NVLink domain."""
    direct = setup is None
    config = _build_config(
        rank, world, mapping, TP_SUM_CHUNK, MAX_ROWS, use_pdl, early, False, "tep_tpsum", setup
    )
    if config is None:
        return None
    vote, dev, chunk, small_max, mid_max, ts_min, ts_chunk, shape, setup = config
    ok = vote if vote is not None else torch.ones(1, dtype=torch.int32, device=dev)
    buffers = _alloc_symmetric(shape, world, rank, dev, mapping, vote, setup)
    if buffers is None:
        return None
    buffer, peer_buffers, peers, mnnvl_mem = buffers
    result = err = None
    try:
        setup.state = state = torch.zeros(4, dtype=torch.int32, device=dev)
        setup.counters = counters = torch.zeros(
            (_SMALL_MAX_ROWS, HIDDEN // chunk), dtype=torch.int32, device=dev
        )
        setup.counters_mid = counters_mid = torch.zeros(
            (_MID_MAX_ROWS, HIDDEN // CHUNK_MID), dtype=torch.int32, device=dev
        )
        setup.counters_2shot = counters_2shot = torch.zeros(
            (32, HIDDEN // ts_chunk), dtype=torch.int32, device=dev
        )
        fn = _compile(rank, chunk, use_pdl, early, plain=True, world=world, row_base=0)
        fn_mid = _compile(
            rank, CHUNK_MID, use_pdl, early, plain=True, world=world, row_base=_MID_ROW_BASE
        )
        fn_2shot = _compile(rank, ts_chunk, use_pdl, early, plain=True, world=world, two_shot=True)
        setup.op = result = TepTpSum(
            rank,
            bool(use_pdl),
            bool(use_pdl) and bool(early),
            buffer,
            peer_buffers,
            peers,
            state,
            fn,
            counters,
            world=world,
            mnnvl_mem=mnnvl_mem,
            fn_mid=fn_mid,
            counters_mid=counters_mid,
            fn_2shot=fn_2shot,
            counters_2shot=counters_2shot,
            small_max_rows=small_max,
            mid_max_rows=mid_max,
            twoshot_min_rows=ts_min,
            chunk=chunk,
            ts_chunk=ts_chunk,
        )
        if vote is None:
            torch.cuda.synchronize(dev)
    except BaseException as exc:
        err = exc
    try:
        ready = _check_ready(
            ok,
            dev,
            err,
            "tep_finalize_allreduce.build_tp_sum failed on a peer rank",
            setup=setup,
        )
    finally:
        del err
    if not ready:
        return None
    assert result is not None
    if direct:
        setup.release()
    return result


def tp_sum_reference(partials_in_rank_order) -> torch.Tensor:
    """The plain sum every rank gets: each rank's bf16 partial (-0.0 as +0.0) summed in fp32 in
    rank order, rounded once."""
    acc = None
    for p in partials_in_rank_order:
        v = torch.where(p.view(torch.int16) == _NEG_ZERO_BF16_I16, torch.zeros_like(p), p).float()
        acc = v if acc is None else acc + v
    return acc.to(torch.bfloat16)


def _finalize(fc2, wts, perm, shared=None, gate=None) -> torch.Tensor:
    """`finalizeKernel` over one rank's window: fp32, slot order, then (with `shared`) plus
    sigmoid(gate) x shared in fp32, one bf16 rounding, -0.0 as +0.0 (the transport's marker).
    The sigmoid is torch's: the launch's `ex2.approx` form gives the same fp32 at the gate logits
    the tests drive (0, large positive and large negative: 0.5, 1 and 0)."""
    acc = torch.zeros((perm.shape[0], fc2.shape[1]), dtype=torch.float32, device=fc2.device)
    for k in range(perm.shape[1] if fc2.shape[0] else 0):  # an empty window adds nothing
        idx = perm[:, k].long()
        live = (idx >= 0) & (idx < fc2.shape[0])
        rows = fc2[idx.clamp(0, fc2.shape[0] - 1)].float()
        acc = torch.where(live[:, None], acc + wts[:, k : k + 1].float() * rows, acc)
    if shared is not None:
        acc = acc + torch.sigmoid(gate.float()) * shared.float()
    local = acc.to(torch.bfloat16)
    return torch.where(
        local.view(torch.int16) == _NEG_ZERO_BF16_I16, torch.zeros_like(local), local
    )


class TepFinalizeAllReduce(OpWrapper):
    """`tep_finalize_allreduce(fc2, wts, perm, rows, slot, finar, shared=None, gate=None)`: over
    `finar` (`build`), every rank's window FC2 rows `fc2` `[P, 2560]` bf16 (the runner's permuted
    rows, entered without its finalize), the routing weights `wts` `[rows, 10]` bf16 and the slot
    -> FC2 row table `perm` `[rows, 10]` int32 (-1 for a slot another rank's window serves), the
    finalized rows summed over the 4-rank group in fp32, rank order, `[rows, 2560]` bf16, on every
    rank. With `shared` `[rows, 2560]` fp32 and its gate logit `gate` `[rows, 1]` bf16 (a column
    view; `finar` built `with_shared`) each rank adds sigmoid(gate) x shared to its partial before
    its rounding. Every rank calls it at the same point with the same `rows`, `slot` (cycling 0,
    1, 2 over consecutive launches) and the same choice of the shared addend."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=why, spec=dict(world=WORLD, hidden=HIDDEN, rows=rows))
        for rows, why in (
            (4, "tep4 MTP-3 verify: 1 request"),
            (8, "tep4 MTP-3 verify: 2 requests"),
            (12, "tep4 MTP-3 verify: 3 requests"),
            (MAX_ROWS, "tep4 MTP-3 verify: 4 requests, the launch's last"),
        )
    ) + tuple(
        Cell(why=why, spec=dict(world=WORLD, hidden=HIDDEN, rows=rows, shared=True))
        for rows, why in (
            (12, "tep4 MTP-3 verify: 3 requests, shared-expert quarter in the launch"),
            (MAX_ROWS, "tep4 MTP-3 verify: 4 requests, shared-expert quarter in the launch"),
        )
    )

    note = """
    Source: one CuTe DSL kernel compiled per rank at `build` (`--enable-tvm-ffi`), over torch
    symmetric memory on the 4-rank torch group of one NVLink domain. Certified on tep4 GB300
    only: 4 ranks, hidden 2560, top-10, 1 to `MAX_ROWS` rows. Not certified: other world sizes,
    groups across nodes, a stream holding SMs that a launch's resident CTAs wait for.

    The shared-addend launch (cells with `shared`) reads `shared` and `gate` after its PDL wait,
    like every other operand. Its sigmoid is `ex2.approx`-based: bitwise torch's at the gate
    logits the cells drive (0, large positive, large negative), within a few fp32 ulp elsewhere,
    which the one bf16 rounding a rank mostly absorbs.
    """

    def __call__(
        self,
        fc2,
        wts,
        perm,
        rows: int,
        slot: int,
        finar: TepFinar,
        shared=None,
        gate=None,
        pf_cfg=None,
    ) -> torch.Tensor:
        return finar(fc2, wts, perm, rows, slot, shared, gate, pf_cfg=pf_cfg)

    def reference(self, operands_in_rank_order) -> torch.Tensor:
        """Collective (the documented exception to mirroring `__call__`): every rank's
        `(fc2, wts, perm)` or `(fc2, wts, perm, shared, gate)` in rank order; the sum every rank
        gets."""
        parts = [_finalize(*ops) for ops in operands_in_rank_order]
        acc = torch.zeros_like(parts[0], dtype=torch.float32)
        for p in parts:
            acc = acc + p.float()
        return acc.to(torch.bfloat16)

    def is_valid(
        self,
        fc2,
        wts,
        perm,
        rows: int,
        slot: int,
        finar: TepFinar,
        shared=None,
        gate=None,
        pf_cfg=None,
    ) -> None:
        assert finar.takes(fc2, wts, perm, rows) and 0 <= slot < SLOTS
        assert (shared is None) == (gate is None), "shared and gate come together"
        assert shared is None or finar.takes_shared(shared, gate, rows)


tep_finalize_allreduce = TepFinalizeAllReduce()
