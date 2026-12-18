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
#
# Portions of this file are derived from the CUTLASS CuTe DSL Blackwell FMHA example
# (examples/python/CuTeDSL/cute/blackwell/kernel/attention/fmha/fmha.py, CUTLASS v4.8.0):
#
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Paged FP8 context FMHA for sm_107 with several independent softmax streams per SMSP.

One rank's full-attention context call: ``total_q`` new query rows of ``batch`` requests packed
back to back (``cu_q``), ``num_heads`` query heads and ``num_kv_heads`` KV heads of width 64, E4M3
Q ``[total_q, heads, 64]``, E4M3 K / V in the paged pool ``[blocks, kv_heads, 32, 64]`` addressed
through a ``[batch, 2, width]`` block-index table (``table[b, 0, p]`` is the block holding keys
``32 p .. 32 p + 31`` of request ``b``, ``table[b, 1, p]`` the block of their values), BF16 O
``[total_q, heads, 64]``. Request ``b`` has ``kv_lens[b]`` keys; its query rows are its last
``q_len(b)`` positions, so row ``r`` sees keys ``0 .. kv_lens[b] - q_len(b) + r``.

Organisation. One CTA per SM runs ``num_inst`` query instances at once. Instance ``j`` is 128
query rows of one head with its own S (``tile_n`` columns) and O (64 columns) in TMEM and its own
softmax warpgroup; the instances of a CTA are the heads ``num_inst * hg + j`` of one KV group, so
every K / V tile in shared memory feeds all of them. With four instances, every SMSP holds four
independent softmax warps (one per instance), which keeps the MUFU pipe fed while any one of them
waits for its next S tile or for a TMEM load.

Work. The kernel executes an explicit list of work units, eight int32 each, ``(b, m, hg, t0, t1,
mode, slot, 0)``: request ``b``, query rows ``128 m .. 128 m + 127`` of the request, heads
``num_inst * hg + j``, key tiles ``[t0, t1)`` of ``tile_n`` keys. CTA ``k`` runs units
``cta_off[k] .. cta_off[k + 1] - 1`` in order (a host planner balances them and may cut a unit's
key range into several units). ``mode`` 0 writes BF16 O (and, if built with ``write_stats``, the
natural-log row max and the row sum, as the served kernel's softmax statistics); ``mode`` 1 writes
``scale_output * O / l`` in fp32 and ``(m * scale_log2, l)`` of every row to workspace slot ``slot`` for a merge
kernel. A cut never falls inside a unit's masked (diagonal) tiles, so every partial but the last
is mask-free.

Roles (warp ids): warps ``4 j .. 4 j + 3`` softmax of instance ``j`` (thread ``t`` of the
warpgroup owns TMEM lane / query row ``t``); warp ``4 num_inst`` MMA issue and TMEM allocation;
warp ``4 num_inst + 1`` TMA load; the last two warps idle (they complete the warpgroup that
lowers its register budget).

Ownership and progress (cuFlow record, per CTA; all waits are on this CTA's own barriers, every
role walks the same unit list in the same order with the same per-unit counts):

* Q ring (``3 num_inst`` slots of 128 x 64 B, ``q_full`` / ``q_empty``): the load warp fills the
  ``num_inst`` slots of a unit after ``q_empty``, the first unit's before its loop and unit
  ``u + 1``'s at the start of unit ``u``; the MMA warp reads them in every QK of the unit and
  releases them with a ``tcgen05.commit`` after the unit's last QK. Unit ``u + 1`` reuses the
  slots of unit ``u - 2``, which the MMA warp released before it took unit ``u - 1``'s K / V
  (the load warp's earlier copies), so the wait cannot block on the MMA warp's current unit.
* K / V ring (``kv_stage`` slots of ``tile_n`` x 64 B, ``kv_full`` / ``kv_empty``): per unit the
  load warp fills K(t0), then per tile t: V(t), K(t + 1) with one S stage, or K(t + 1), V(t) with
  two; each tile is ``tile_n / 32`` page boxes of 32 tokens (2 KiB) under one ``expect_tx``; a
  page past the request's last page gets a box index past the pool and is zero-filled by the TMA
  unit. The MMA warp consumes in the same order (K(t0) at the unit prologue). K(t) is released
  after the QK of every instance, V(t) after the P.V of every instance (commits).
* V rows past ``kv_lens[b]`` in a request's last tile may hold any bytes (an E4M3 NaN times P = 0
  is NaN in O): the MMA warp zeroes them in shared memory after that slot's ``kv_full`` and
  before its first P.V, then ``fence.proxy.async.shared::cta`` and a warp sync; the slot cannot be
  refilled before its ``kv_empty`` commit, which follows those P.Vs.
* TMEM: instance ``j`` owns ``s_stages * tile_n + 64`` columns from ``j * inst_cols``: S buffers
  ``0 .. s_stages - 1`` of ``tile_n`` columns, then O_j (64). Every S tile of a CTA has a running
  index n (the MMA warp and the softmax warps count the same tiles of the same units); tile n goes
  to buffer ``n % s_stages`` and its P_j (E4M3, ``tile_n / 4`` columns) is stored over the start
  of that buffer. The tcgen05 MMAs of one issuing thread execute in issue order (the in-place P of
  the CUTLASS example relies on the same). QK_j(n + s_stages) overwrites the buffer of P_j(n); it
  is issued after P.V_j(n) (one stage: right after it; two stages: in the next step, which the MMA
  warp reaches only after P.V_j(n)), so no S write overlaps a pending P read; P.V_j(n) is issued
  only after ``p_full[j]`` for P_j(n), which softmax ``j`` arrives after ``tcgen05.wait::st``.
  With two stages QK_j(n + 1) is issued before P.V_j(n) and computes while softmax ``j`` works
  on S_j(n).
* ``s_full[j, b]`` (MMA -> softmax ``j``, by ``tcgen05.commit``) / ``s_empty[j, b]`` (128
  arrivals): once per S tile of buffer b on both sides, parities from the running index. Softmax
  ``j`` arrives on ``s_empty`` once its TMEM loads of the tile completed; the MMA warp waits for it
  before the next QK into that buffer.
* ``p_full[j]`` (128 arrivals) / ``p_empty[j]`` (commit after P.V_j): ``t1 - t0`` uses per unit
  on both sides. Softmax ``j`` waits ``p_empty[j]`` at every step but a unit's first, for
  P.V_j of the previous step, before it may rescale O_j (P.V_j of this step is not issued before
  this step's ``p_full``), and once after a unit's last step (the drain) before its epilogue reads
  O_j. The next unit's first P.V_j (accumulate off) overwrites O_j only after ``p_full[j]`` of that
  unit's first P, which follows the epilogue's ``tcgen05.wait::ld``.
* TMEM (512 columns) is allocated by the MMA warp and freed by it after a named barrier that every
  softmax warp reaches after its last epilogue read; the last MMAs are P.Vs whose completion the
  softmax warps observed in their drains.
* Progress. The load warp waits only on empties released by the MMA warp; the MMA warp waits on
  ``q_full`` / ``kv_full`` (load warp), ``p_full[j]`` and ``s_empty[j, b]`` (softmax ``j``);
  softmax ``j`` waits on ``s_full[j, b]`` and ``p_empty[j]`` (MMA warp). The MMA warp's wait for
  P_j(n) is satisfiable: S_j(n) was committed before it (prologue or an earlier QK), and the
  softmax's ``p_empty`` waits are for P.Vs issued before (n - 1, or the unit's last). The MMA
  warp's ``s_empty`` wait before QK_j(n + s_stages) is for the load of S_j(n), which softmax ``j``
  performs before it arrives P_j(n). No cross-CTA wait exists (partials are merged by a separate
  launch).
* P in shared memory (``p_smem`` build, one S stage). P_j(t) goes to instance ``j``'s E4M3 buffer
  in shared memory (``M_TILE x tile_n``, 128-bit stores of its row by each softmax thread, then
  ``fence.proxy.async.shared::cta``) instead of over S_j, and P.V_j reads it as the A operand
  from shared memory. S_j is then free once softmax ``j`` has loaded it, so per key tile the MMA
  warp waits for V(t) and K(t + 1), issues QK_j(t + 1) for every instance after its
  ``s_empty_j`` (the load of S_j(t)), and then P.V_j(t) for every instance after its
  ``p_full[j]``. Softmax ``j`` writes P_j(t) only after ``p_empty[j]`` for P.V_j(t - 1) (the
  wait it already makes before rescaling O_j), and a unit's first P_j only after the previous
  unit's drain, so no P.V reads a buffer being rewritten. Same MMAs on the same operand values
  in the same order as the TMEM build.
* Programmatic dependent launch. Every warp executes ``griddepcontrol.wait`` before it reads any
  input; the MMA warp issues ``griddepcontrol.launch_dependents`` after its unit loop (a dependent
  grid's own wait returns only after this grid completed and its memory is visible).

Numerics (the ``exp_f16x2`` build differs as its parameter says): S = Q K^T in fp32 on the tensor
core; online softmax in log2 units with the running maximum raised on every increase; P = 2^(s *
scale_log2 - max * scale_log2 + 8) rounded to E4M3; the row sum of the fp32 P in registers; O
accumulated in fp32 on the tensor core and multiplied by ``scale_output / row_sum``. The scales are
read at run time from two device scalars, ``scale_log2`` and ``scale_output`` (the context
preprocess writes them: its BMM1 scale's second entry and its BMM2 scale), so a CUDA-graph replay
sees their current values."""

import math

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

try:  # the ``kf`` build's MMA (``rubin_mma``); the sm100 build does not need it
    import cutlass.utils.rubin_helpers as sm107_utils
except ImportError:  # pragma: no cover - a CUTLASS DSL without the Rubin helpers
    sm107_utils = None

F8 = cutlass.Float8E4M3FN
BF16 = cutlass.BFloat16


@dsl_user_op
def make_rubin_f8_mma(
    a_major, b_major, mn, a_source=tcgen05.OperandSource.SMEM, *, loc=None, ip=None
):
    """Dense FP8 MMA from the CUTLASS DSL Rubin helpers."""
    return sm107_utils.make_trivial_tiled_mma(
        F8,
        F8,
        a_major,
        b_major,
        Float32,
        tcgen05.CtaGroup.ONE,
        (mn[0], mn[1], 64),
        a_source=a_source,
        loc=loc,
        ip=ip,
    )


#: Tokens per KV page, head width, query rows per instance.
PAGE = 32
D = 64
M_TILE = 128
#: int32 fields per work unit.
UNIT_FIELDS = 8
#: Columns of the row-sum accumulator of the ``sum_mma`` build (the smallest MMA N at M 128).
SUM_N = 16
#: Four E4M3 1.0 bytes (0x38), the constant B operand of the ``sum_mma`` build's row-sum MMA.
ONES_E4M3X4 = 0x38383838
#: Page ids one load-warp lane holds per batch (one per lane).
IDS_PER_BATCH = 32
#: P = 2^(s - max + P_PRESCALE_LOG2) uses E4M3's range (max 448) with the maximum raised on every
#: increase: floor(log2(448)).
P_PRESCALE_LOG2 = 8.0
#: Diagnostic trace (``trace=True`` builds): int64 timestamps per work unit, then per-step cycle
#: counts of the first unit of CTA 0 (see ``PagedContextFmhaFmk``).
TRACE_FIELDS = 24
TRACE_STEPS = 64
TRACE_STEP_WORDS = 28 * TRACE_STEPS


@dsl_user_op
def _cvt_f32x4_to_e4m3x4(a, b, c, d, *, loc=None, ip=None) -> Int32:
    """Four fp32 values rounded (satfinite) to E4M3 and packed into one 32-bit word, a lowest."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
            "{\n\t.reg .b16 lo, hi;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\t"
            "mov.b32 $0, {lo, hi};\n\t}\n",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _tc_fence_after_sync(*, loc=None, ip=None) -> Int32:
    """tcgen05.fence::after_thread_sync (orders this thread's next tcgen05 ops after a thread sync)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "{\n\ttcgen05.fence::after_thread_sync;\n\tmov.u32 $0, 0;\n\t}\n",
            "=r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _asm_i32(asm, constraints, args, loc, ip):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [x.ir_value(loc=loc, ip=ip) for x in args],
            asm,
            constraints,
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ex2_f16x2(a, b, *, loc=None, ip=None) -> Int32:
    """2^a and 2^b in fp16, packed into one word (a in the low half); a and b are rounded to fp16
    first (round to nearest)."""
    return _asm_i32(
        "{\n\t.reg .b32 h;\n\tcvt.rn.f16x2.f32 h, $2, $1;\n\tex2.approx.f16x2 $0, h;\n\t}\n",
        "=r,f,f",
        [Float32(a), Float32(b)],
        loc,
        ip,
    )


#: fp16x2 constants of ``_ex2_poly_f16x2``: the argument floor -14 (below it 2^x rounds to E4M3
#: zero), the rounding constant 1536 (fp16 ulp 1), the degree-2 coefficients of 2^f on
#: [-0.5, 0.5] (relative error 2.8e-3 with fp16 Horner), and the integer that turns
#: ``1024 * bits(t) + bits(p)`` into ``bits(p) + 1024 j`` per half (mod 2^32, no carry between
#: halves for j in [-14, 9]).
_POLY_FLOOR = "0xCB00CB00"
_POLY_MAGIC = "0x66006600"
_POLY_C2 = "0x33A133A1"
_POLY_C1 = "0x39A139A1"
_POLY_C0 = "0x3C003C00"
_POLY_K = "0xFE680000"


@dsl_user_op
def _ex2_poly_f16x2(a, b, *, loc=None, ip=None) -> Int32:
    """2^a and 2^b in fp16 on the FMA / ALU pipes instead of MUFU: a and b rounded to fp16 (as in
    ``_ex2_f16x2``), clamped at -14, split into j = round(x) and f = x - j, 2^f by a degree-2
    polynomial in fp16x2, and j added to the exponent fields by one integer multiply-add."""
    return _asm_i32(
        "{\n\t.reg .b32 h, t, j, f, p, c;\n\t"
        "cvt.rn.f16x2.f32 h, $2, $1;\n\t"
        f"mov.b32 c, {_POLY_FLOOR};\n\tmax.f16x2 h, h, c;\n\t"
        f"mov.b32 c, {_POLY_MAGIC};\n\tadd.rn.f16x2 t, h, c;\n\tsub.rn.f16x2 j, t, c;\n\t"
        "sub.rn.f16x2 f, h, j;\n\t"
        f"mov.b32 c, {_POLY_C1};\n\tmov.b32 p, {_POLY_C2};\n\tfma.rn.f16x2 p, f, p, c;\n\t"
        f"mov.b32 c, {_POLY_C0};\n\tfma.rn.f16x2 p, p, f, c;\n\t"
        f"mad.lo.u32 p, t, 1024, p;\n\tadd.u32 $0, p, {_POLY_K};\n\t}}\n",
        "=r,f,f",
        [Float32(a), Float32(b)],
        loc,
        ip,
    )


@dsl_user_op
def _ex2_ablate_f16x2(a, b, *, loc=None, ip=None) -> Int32:
    """Diagnostic stand-in for ``_ex2_f16x2`` without MUFU work (wrong values): a and b rounded
    to fp16, then squared on the fp16 pipe."""
    return _asm_i32(
        "{\n\t.reg .b32 h;\n\tcvt.rn.f16x2.f32 h, $2, $1;\n\tmul.rn.f16x2 $0, h, h;\n\t}\n",
        "=r,f,f",
        [Float32(a), Float32(b)],
        loc,
        ip,
    )


@dsl_user_op
def _cvt_f16x2x2_to_e4m3x4(lo, hi, *, loc=None, ip=None) -> Int32:
    """Two fp16x2 words rounded (satfinite) to E4M3 and packed into one word, lo's low half
    lowest."""
    return _asm_i32(
        "{\n\t.reg .b16 a, b;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 a, $1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 b, $2;\n\t"
        "mov.b32 $0, {a, b};\n\t}\n",
        "=r,r,r",
        [Int32(lo), Int32(hi)],
        loc,
        ip,
    )


@dsl_user_op
def _hadd2(a, b, *, loc=None, ip=None) -> Int32:
    """fp16x2 a + b (round to nearest)."""
    return _asm_i32("add.rn.f16x2 $0, $1, $2;", "=r,r,r", [Int32(a), Int32(b)], loc, ip)


@dsl_user_op
def _f16x2_sum_f32(a, *, loc=None, ip=None) -> Float32:
    """The two fp16 halves of a, converted to fp32 and added."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(a).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 l, h;\n\t.reg .f32 x, y;\n\tmov.b32 {l, h}, $1;\n\t"
            "cvt.f32.f16 x, l;\n\tcvt.f32.f16 y, h;\n\tadd.f32 $0, x, y;\n\t}\n",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _hadd2_tree(words):
    """The fp16x2 sum of ``words`` (a power-of-two count) as a pairwise tree of ``_hadd2``.

    Plain Python at trace time (a static unroll), outside the DSL's control-flow rewrite."""
    while len(words) > 1:
        words = [_hadd2(words[k], words[k + 1]) for k in range(0, len(words), 2)]
    return words[0]


class PagedContextFmhaFmk:
    """Compiled per (heads, KV heads, instances, key tile, options); sizes and pointers are runtime
    arguments.

    :param num_heads: query heads of the rank.
    :param num_kv_heads: KV heads of the rank.
    :param num_inst: query instances per CTA (heads of one KV group run together); 2 or 4.
    :param tile_n: keys per tile (32, 64 or 128); ``num_inst * (s_stages * tile_n + 64) <= 512``
        TMEM columns.
    :param s_stages: S buffers per instance (1 or 2). With 2, QK_j(t + 1) is issued before P.V_j(t)
        and computes while softmax ``j`` works on S_j(t).
    :param kv_stage: K / V ring slots (one key tile of K or V each).
    :param p_smem: P_j in shared memory (one ``M_TILE x tile_n`` E4M3 buffer per instance)
        instead of over S_j in TMEM, with one S stage: the MMA warp then issues QK_j(t + 1) as
        soon as softmax ``j`` has read S_j(t) (``s_empty``), before P.V_j(t), so S_j(t + 1)
        computes while softmax ``j`` works on S_j(t). The same MMAs on the same operand values
        in the same order as the TMEM build, so the output is the same bitwise.
    :param exp_f16x2: the softmax exponent in fp16 pairs (``ex2.approx.f16x2``, two results per
        MUFU instruction, half the exp-unit work of the fp32 build): the fp32 ``s * scale - max``
        is rounded to fp16, 2^x is rounded from fp16 to E4M3 for P, and the row sum adds each
        tile's fp16 values in a pairwise fp16 tree, converted to fp32 per tile. Not bitwise
        equal to the fp32 build (fp16 arguments and results, fp16 tile sums).
    :param qk_first: ``p_smem`` build only (0 off). The MMA warp lags every P.V one key tile
        behind its QK: in step t it issues QK_j(t + 1) once softmax ``j`` has read S_j(t) and
        P.V_j(t - 1) once P_j(t - 1) is in shared memory (a unit's last P.Vs after its loop), so
        the next S tiles are ahead of the previous tile's P.Vs in the tensor core's issue order.
        1: per instance, QK_j(t + 1) then P.V_j(t - 1); 2: the QKs of every instance, then the
        P.Vs. The same MMAs on the same operand values, and every O_j accumulates its P.V_j
        tiles in the same order, so the output is the same bitwise.
    :param lazy_tau: 0 off. Lazy O rescale: the reference maximum that P is taken against moves
        only when a key tile raises the row maximum by more than ``lazy_tau`` (log2 units of the
        scaled score, at most 0.75 so that P = 2^(s - ref + 8) <= 2^8.75 stays below E4M3's 448);
        otherwise O and the row sum keep their scale and P runs up to 2^(8 + tau). The row sum's
        rescale factor and the O rescale are computed only when some row of the warp moved its
        reference. Not bitwise equal to the eager build (other P roundings); the (max, sum)
        statistics stay consistent (log-sum-exp unchanged).
    :param p_store_split: TMEM P store (not ``p_smem``) in this many ``tcgen05.st`` pieces
        (1, 2 or 4) instead of one 16-column store: the same values to the same columns, so
        bitwise equal; fewer consecutive registers per store.
    :param poly_exp: ``exp_f16x2`` build only (0 off): of every 8 fp16x2 exponent words of a key
        tile, ``poly_exp`` are computed by ``_ex2_poly_f16x2`` (FMA / ALU pipes) instead of
        ``ex2.approx.f16x2`` (MUFU), spread evenly. Not bitwise equal (polynomial vs MUFU
        rounding; relative error <= 2.8e-3 before the E4M3 rounding of P).
    :param window: 0 off. Sliding window: the row at position p attends keys p - window < j <= p
        only. A unit starts at the plan's first tile (its first row's lowest key tile); its tiles
        below the first tile every row of the unit attends whole take the masked path with a
        lower limit too, pages wholly below the window of the unit's first row are not read
        (zero-filled, as pages past the last key), and a row with no key yet keeps its max at
        -inf (its P is 0, so its first real max rescales nothing). 0 is the unchanged kernel.
    :param diag_first: ``window`` builds with ``pair_s`` only (off elsewhere). Every role walks a
        unit's key tiles from its last tile (the causal diagonal, where a row's most recent keys
        and usually its maximum are) down to its first, so the row maximum settles on the first
        steps and the lazy rescale rarely fires afterwards. The same products and the same
        statistics, accumulated in another order (O, the row sums and the E4M3 rounding of P
        against another reference), so not bitwise equal to the forward walk.
    :param write_stats: mode-0 units also write the natural-log row max and the row sum.
    :param ablate_mufu: diagnostic build, wrong values: exp2 becomes a multiply (no MUFU), to time
        everything else.
    :param ablate_rescale: diagnostic build, wrong values: O is never rescaled when the row
        maximum grows, to time the rescale.
    :param sum_mma: ``pair_s`` + ``exp_f16x2`` build only. The row sum on the tensor core: after
        P.V_j(t) the MMA warp issues L_j += P_j(t) . 1 (B = a constant ``tile_n x SUM_N`` E4M3
        matrix of ones in shared memory, fp32 accumulator L_j of ``SUM_N`` columns in TMEM after
        the O buffers, committed with P.V_j by the same ``p_empty`` commit), and the softmax keeps
        no row sum in registers: it rescales column 0 of L_j with O_j and reads it after the
        unit's drain. The sum is then the fp32 sum of the E4M3 P values the P.V used (the fp16
        build sums the fp16 values before their E4M3 rounding), so not bitwise equal; it removes
        the per-tile fp16x2 add tree from the softmax warps.
    :param qk_a_tmem: diagnostic ``pair_s`` build (not ``p_smem``), wrong values: 1 issues every QK
        of the pair-S MMA loop with its A operand from TMEM (instance ``j``'s P columns, an E4M3
        ``M_TILE x 64`` tile of the same shape as Q_j) instead of Q_j from shared memory, to time a
        build that keeps Q in TMEM (no Q operand reads from shared memory); 2 issues no QK MMA at
        all (S_j is committed unchanged), to time the schedule without the QK products.
    :param diag_skip: diagnostic ``pair_s`` build (not ``p_smem`` / ``self_issue``), wrong values, a
        bit mask of work left out of every key-tile step (every barrier, commit and wait stays): 2
        the P.V and row-sum MMAs, 4 the softmax's S load from TMEM (S taken as zeros), 8 the
        softmax's P store to TMEM. To attribute the step.
    :param s_ld: the softmax's S load from TMEM. 0: two ``tcgen05.ld.red.max`` of 32 columns
        (the tile maximum from the per-load maxima); 1: one ``tcgen05.ld.red.max`` of 64
        columns; 2: one plain 64-column load, 3: two plain 32-column loads (2 and 3: the tile
        maximum from the registers). The same S values and the same maximum, so bitwise equal.
    :param p_defer: ``pair_s`` build with P in TMEM only (not ``p_smem`` / ``self_issue``). The
        softmax publishes P_j(t) (``tcgen05.wait::st`` + ``p_full``) at the start of its step t + 1,
        right after it has read S_j(t + 1), instead of at the end of step t; a unit's last P at the
        unit's end. The P store's completion wait then overlaps the wait for the next S instead of
        delaying the read of the pair-shared S buffer, and the exponent of step t + 1 overlaps
        P.V_j(t). The same MMAs on the same values in the same per-accumulator order, so bitwise
        equal.
    :param lean_step: the softmax step's scalar path with fewer instructions: the exponent
        offset as one FMA ``m * (-scale) + 8`` (the same value as ``(0 - m) * scale + 8``), no
        ``-inf`` maximum check on tiles without masked keys (their maximum is finite), and with
        ``lazy_tau`` and ``sum_mma`` the rescale factor computed only where O is rescaled; with
        ``p_defer`` the P-store wait on every step (a no-op on a unit's first). The same values,
        so bitwise equal.
    :param diag_own: diagnostic ``pair_s`` build, wrong values: QK_j(n) waits for softmax ``j``'s
        own load of S_j(n - 1) instead of the pair partner's load, so the two instances of a pair
        overwrite each other's S. It times a schedule in which every instance has its own S buffer
        (no pair hand-off per key tile) at the served TMEM budget.
    :param diag_dup: diagnostic ``pair_s`` build, wrong values: every softmax step loads its S
        tile and runs the max / exponent / pack arithmetic twice (the second pass from the first
        pass's maximum) and stores both P results, with one round of barrier waits and arrivals.
        It times a 128-key softmax step (two 64-key sub-steps of work per barrier round).
    :param diag_kv2: diagnostic, same values: the load warp copies every K / V tile twice into
        its ring slot (twice the L2 -> SMEM bytes per tile). It times doubled K / V traffic.
    :param mma2: ``pair_s`` build only. Two MMA warps, one per S pair:
        warp ``4 num_inst`` issues the QKs, P.Vs and row sums of instances 0 and 1, warp
        ``4 num_inst + 2`` (``mma2`` 1) or ``4 num_inst + 3`` (``mma2`` 2: the scheduler partition
        that holds no load or MMA warp) those of instances 2 and 3, each in the served order restricted to its pair.
        Every accumulator is written by one warp in the same order as before, the K / V slots
        are released by a commit of each warp, so the output is the same bitwise; each warp has
        half of the barrier waits and issue work of the single MMA warp.
        ``mma2`` 3 (4) splits by kind instead: warp ``4 num_inst`` issues every QK (Q and K waits,
        K and Q releases), warp ``4 num_inst + 2`` (``+ 3``) every P.V and row sum (V waits and releases),
        so neither blocks the other's chain; still one writer per accumulator in the same order.
        ``mma2`` 5 is 3 with the P.V warp issuing P.V_j(t) only after QK_j(t + 1) was issued
        (diagnostic: the served tensor-queue priority). ``mma2`` 6 also splits the QKs by S pair: warp ``4 num_inst``
        the QKs of instances 0-1, warp ``4 num_inst + 3`` those of 2-3, warp ``4 num_inst + 2`` every P.V and row sum.
    :param ablate_softmax: diagnostic ``sum_mma`` build, wrong values: P is a constant (the
        scores still enter through one compare per word), to time the schedule without the
        exponent and conversion work.
    :param ablate_sum: diagnostic build, wrong values: the row sum skips the tile's values, to
        time the row-sum work.
    :param trace: diagnostic build: ``stats_ptr`` is an int64 buffer of ``num_units *
        TRACE_FIELDS + TRACE_STEP_WORDS`` words. Unit ``u`` gets ``%globaltimer`` values at
        ``u * TRACE_FIELDS + f``: f 0-3 MMA warp (unit start, Q ready, prologue QKs issued, unit
        loop done), f 4-7 load warp (unit start, Q copies issued, page ids read, last K / V copy
        issued), f 8 + j / 12 + j / 16 + j / 20 + j softmax ``j`` row 0 (unit start, unmasked
        steps done, masked steps done, epilogue done). The first unit of CTA 0 also gets
        ``%clock64`` per step ``s < TRACE_STEPS`` at ``num_units * TRACE_FIELDS + (4 g + j) *
        TRACE_STEPS + s``: g 0 softmax ``j`` S ready, g 1 softmax ``j`` P arrived, g 2 MMA saw
        P_j, g 3 MMA committed S_j (the QK writing step s's tile), g 4 softmax ``j`` loaded S, g 5
        (j 0) pair-S MMA warp past the step's K / V waits, (j 1) load warp issued the step's V.
    """

    arch_str = "sm_107"

    def __init__(
        self,
        num_heads: int = 32,
        num_kv_heads: int = 4,
        *,
        num_inst: int = 4,
        tile_n: int = 64,
        kv_stage: int = 12,
        s_stages: int = 1,
        turn_groups: int = 0,
        self_issue: bool = False,
        pair_s: bool = False,
        write_stats: bool = False,
        ablate_mufu: bool = False,
        trace: bool = False,
        p_smem: bool = False,
        exp_f16x2: bool = False,
        rubin_mma: bool = False,
        qk_first: int = 0,
        ablate_rescale: bool = False,
        lazy_tau: float = 0.0,
        p_store_split: int = 1,
        poly_exp: int = 0,
        ablate_sum: bool = False,
        sum_mma: bool = False,
        ablate_softmax: bool = False,
        mma2: int = 0,
        window: int = 0,
        diag_first: bool = False,
        qk_a_tmem: int = 0,
        diag_skip: int = 0,
        s_ld: int = 0,
        p_defer: bool = False,
        lean_step: bool = False,
        diag_own: bool = False,
        diag_dup: bool = False,
        diag_kv2: bool = False,
    ):
        assert num_heads % num_kv_heads == 0
        assert not diag_dup or (pair_s and exp_f16x2 and not (p_smem or self_issue))
        self.diag_dup = bool(diag_dup)
        assert not diag_own or (pair_s and not (p_smem or self_issue)), (
            "the own-S timing diagnostic is a pair-shared-S build"
        )
        self.diag_own = bool(diag_own)
        self.diag_kv2 = bool(diag_kv2)
        assert qk_a_tmem in (0, 1, 2) and (
            qk_a_tmem == 0 or (pair_s and not p_smem and tile_n == D)
        ), "the QK operand diagnostics are pair-shared-S builds with P in TMEM"
        self.qk_a_tmem = int(qk_a_tmem)
        assert (
            0 <= diag_skip < 16
            and diag_skip % 2 == 0
            and (diag_skip == 0 or (pair_s and not (p_smem or self_issue)))
        ), "the step attribution diagnostics are pair-shared-S builds with P in TMEM"
        self.diag_skip = int(diag_skip)
        assert s_ld in (0, 1, 2, 3) and (s_ld == 0 or tile_n == 64)
        self.s_ld = int(s_ld)
        assert not p_defer or (pair_s and not (p_smem or self_issue or trace) and s_stages == 1), (
            "the deferred P publish is a pair-shared-S build with P in TMEM"
        )
        self.p_defer = bool(p_defer)
        self.lean_step = bool(lean_step)
        assert window >= 0
        self.window = int(window)
        self.diag_first = bool(diag_first) and self.window > 0
        assert not self.diag_first or (
            pair_s and not (p_smem or self_issue or trace) and s_stages == 1
        ), "the diagonal-first walk is a pair-shared-S build"
        assert (num_heads // num_kv_heads) % num_inst == 0, "instances must share one KV head"
        assert num_inst in (1, 2, 4) and tile_n in (32, 64, 128) and s_stages in (1, 2)
        assert num_inst * (s_stages * tile_n + D) <= 512, "TMEM columns"
        assert not (trace and write_stats), "the trace build uses the stats buffer"
        assert not (p_smem and s_stages != 1), "P in shared memory frees S after its load"
        assert not (p_smem and (pair_s or self_issue or turn_groups > 1)), (
            "P in shared memory is a build of its own (no pair-shared S, self issue or turn groups)"
        )
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.h_r = num_heads // num_kv_heads
        self.ni = num_inst
        self.tile_n = tile_n
        self.pages_per_tile = tile_n // PAGE
        self.tiles_per_batch = IDS_PER_BATCH // self.pages_per_tile
        self.slot_words = tile_n * D // 4
        self.row_words = D // 4
        self.kv_stage = kv_stage
        self.s_stages = s_stages
        # Softmax turn-taking: the instances form ``turn_groups`` groups whose exp loops run one
        # group at a time (round robin over named barriers 3 ..), so one group's MMA round trip
        # overlaps another group's exps instead of every instance waiting at the same time.
        assert turn_groups in (0, 1, 2, 4) and (turn_groups == 0 or num_inst % turn_groups == 0)
        self.turn_groups = turn_groups if turn_groups > 1 else 0
        # Self issue: the first warp of every softmax warpgroup issues its instance's MMAs (P.V
        # and the next QK) right after a warpgroup barrier, instead of a round trip through the
        # MMA warp; the load warp zeroes the V rows past a request's last key before kv_full.
        assert not (self_issue and (s_stages != 1 or trace or turn_groups > 1))
        self.self_issue = self_issue
        # Pair-shared S: instances 2p and 2p + 1 share S buffer p (QKs alternate between them),
        # every instance has its own P (tile_n / 4 columns) and O, so QK_j(n + 1) waits only for
        # the partner to have read its S, not for P.V_j(n) (P no longer aliases S).
        assert not pair_s or (
            num_inst == 4 and s_stages == 1 and tile_n == 64 and not self_issue and turn_groups < 2
        )
        self.pair_s = pair_s
        self.q_stage = 3 * num_inst
        self.write_stats = write_stats
        self.ablate_mufu = ablate_mufu
        self.trace = trace
        self.p_smem = p_smem
        self.exp_f16x2 = exp_f16x2
        assert qk_first in (0, 1, 2)
        assert not qk_first or p_smem, "QK first needs S free after its load (P in shared memory)"
        self.qk_first = qk_first
        self.ablate_rescale = ablate_rescale
        assert 0.0 <= lazy_tau <= 0.75, "P = 2^(s - ref + 8) must stay below E4M3's 448"
        assert not (lazy_tau and ablate_rescale)
        self.lazy_tau = float(lazy_tau)
        assert p_store_split in (1, 2, 4) and (p_store_split == 1 or not (p_smem or self_issue))
        self.p_store_split = p_store_split
        assert 0 <= poly_exp <= 8 and (poly_exp == 0 or exp_f16x2)
        self.poly_exp = poly_exp
        self.ablate_sum = ablate_sum
        assert not sum_mma or (pair_s and exp_f16x2 and not ablate_sum), (
            "the row-sum MMA is a pair-shared-S fp16-exponent build"
        )
        self.sum_mma = sum_mma
        assert not ablate_softmax or (exp_f16x2 and sum_mma)
        assert mma2 in (0, 1, 2, 3, 4, 5, 6) and (not mma2 or pair_s)
        assert mma2 != 6 or kv_stage % 2 == 0, "mma2 6: K tiles on even ring slots"
        self.mma2 = mma2
        self.ablate_softmax = ablate_softmax
        #: S-full barriers per instance: one per S stage.
        self.s_bars = s_stages
        if sum_mma:
            assert self.col_sum(num_inst - 1) + SUM_N <= 512, "TMEM columns"
        #: The tensor-core FP8 MMAs at Rubin's native K=64 instruction depth (``make_rubin_f8_mma``)
        #: instead of the sm100 K=32 tiled MMA (order-only against it).
        self.rubin_mma = rubin_mma
        self.qk_mma_tiler = (M_TILE, tile_n, D)
        self.pv_mma_tiler = (M_TILE, D, tile_n)
        self.inst_cols = s_stages * tile_n + D

        self.mma_warp_id = 4 * num_inst
        self.load_warp_id = 4 * num_inst + 1
        self.num_warps = 4 * num_inst + 4
        self.threads_per_cta = 32 * self.num_warps
        launch_regs = min(256, (65536 // self.threads_per_cta) // 8 * 8)
        self.num_regs_other = 32
        softmax_regs = (launch_regs * self.threads_per_cta - 128 * self.num_regs_other) // (
            128 * num_inst
        )
        self.num_regs_softmax = min(248, softmax_regs // 8 * 8)
        #: The second MMA warp of the ``mma2`` build (the P.V warp from 3 on): the first idle warp,
        #: or the second for ``mma2`` 2 / 4.
        self.mma_b_warp_id = 4 * num_inst + (3 if mma2 in (2, 4) else 2)
        #: ``mma2`` 5: per-instance "QK issued" counters (64-bit words after the S-full barriers):
        #: the QK warp stores n + 1 after issuing QK_j(n), the P.V warp issues P.V_j(t) only once
        #: QK_j(t + 1) is in the tensor-core queue (the served priority). Monotonic, so a fast QK
        #: warp cannot alias a phase.
        self.qk_iss_bars = num_inst if mma2 == 5 else 0
        tmem_users = 4 * num_inst + (3 if mma2 == 6 else 2 if mma2 else 1)
        self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * tmem_users)
        self.tmem_dealloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * tmem_users)
        self.buffer_align_bytes = 1024

    def f8_mma(self, a_major, b_major, mn, a_source=None):
        """An FP8 tiled MMA (fp32 accumulator, one CTA): ``make_rubin_f8_mma`` under ``rubin_mma``, else the
        sm100 tiled MMA (``a_source`` None: its default, A from shared memory)."""
        if self.rubin_mma:
            if a_source is None:
                return make_rubin_f8_mma(a_major, b_major, mn)
            return make_rubin_f8_mma(a_major, b_major, mn, a_source)
        if a_source is None:
            return sm100_utils.make_trivial_tiled_mma(
                F8, F8, a_major, b_major, Float32, tcgen05.CtaGroup.ONE, mn
            )
        return sm100_utils.make_trivial_tiled_mma(
            F8, F8, a_major, b_major, Float32, tcgen05.CtaGroup.ONE, mn, a_source
        )

    def col_s(self, j):
        if self.pair_s:
            return (j // 2) * self.tile_n
        return j * self.inst_cols

    def col_p(self, j):
        if self.pair_s:
            return 2 * self.tile_n + j * (self.tile_n // 4)
        return j * self.inst_cols

    def col_sum(self, j):
        """First TMEM column of instance ``j``'s row-sum accumulator (``sum_mma``)."""
        return 2 * self.tile_n + self.ni * (self.tile_n // 4) + self.ni * D + j * SUM_N

    def col_o(self, j):
        if self.pair_s:
            return 2 * self.tile_n + self.ni * (self.tile_n // 4) + j * D
        return j * self.inst_cols + self.s_stages * self.tile_n

    # ------------------------------------------------------------------ host side
    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        pool_ptr: cute.Pointer,
        table_ptr: cute.Pointer,
        cu_q_ptr: cute.Pointer,
        kv_lens_ptr: cute.Pointer,
        o_ptr: cute.Pointer,
        units_ptr: cute.Pointer,
        cta_off_ptr: cute.Pointer,
        part_o_ptr: cute.Pointer,
        part_ml_ptr: cute.Pointer,
        stats_ptr: cute.Pointer,
        scale_qk_ptr: cute.Pointer,
        scale_o_ptr: cute.Pointer,
        total_q: Int32,
        batch: Int32,
        num_blocks: Int32,
        table_stride_b: Int32,
        table_stride_kv: Int32,
        num_units: Int32,
        num_ctas: Int32,
        stream,
    ):
        h_q, h_k = self.num_heads, self.num_kv_heads
        q = cute.make_tensor(q_ptr, cute.make_layout((total_q, D, h_q), stride=(h_q * D, 1, D)))
        o = cute.make_tensor(o_ptr, cute.make_layout((total_q, D, h_q), stride=(h_q * D, 1, D)))
        # The pool as boxes of one page of one KV head: (token 32, dim 64, box).
        kv_boxes = cute.make_tensor(
            pool_ptr, cute.make_layout((PAGE, D, h_k * num_blocks), stride=(D, 1, PAGE * D))
        )
        table = cute.make_tensor(table_ptr, cute.make_layout(batch * table_stride_b))
        cu_q = cute.make_tensor(cu_q_ptr, cute.make_layout(batch + 1))
        kv_lens = cute.make_tensor(kv_lens_ptr, cute.make_layout(batch))
        units = cute.make_tensor(units_ptr, cute.make_layout(num_units * UNIT_FIELDS))
        cta_off = cute.make_tensor(cta_off_ptr, cute.make_layout(num_ctas + 1))
        scale_qk = cute.make_tensor(scale_qk_ptr, cute.make_layout(1))
        scale_o = cute.make_tensor(scale_o_ptr, cute.make_layout(1))

        cta_group = tcgen05.CtaGroup.ONE
        K = OperandMajorMode.K
        qk_tiled_mma = self.f8_mma(K, K, self.qk_mma_tiler[:2])
        pv_tiled_mma = self.fresh_pv_mma()
        # The K operand of one page (N = 32): the shape of one TMA box in shared memory.
        qk_box_mma = self.f8_mma(K, K, (M_TILE, PAGE))
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (qk_tiled_mma.thr_id.shape,)
        )

        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma, self.qk_mma_tiler, F8, self.q_stage
        )
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma, self.qk_mma_tiler, F8, self.kv_stage
        )
        p_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma, self.pv_mma_tiler, F8, 1
        )
        # P_j buffers in shared memory (``p_smem``): one stage per instance.
        p_smem_layout_staged = p_tmem_layout_staged
        if cutlass.const_expr(self.p_smem):
            p_smem_layout_staged = sm100_utils.make_smem_layout_a(
                pv_tiled_mma, self.pv_mma_tiler, F8, self.ni
            )
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma, self.pv_mma_tiler, F8, self.kv_stage
        )
        # The constant ones operand of the row-sum MMA (``sum_mma``; else an unused stand-in).
        ones_smem_layout_staged = p_tmem_layout_staged
        if cutlass.const_expr(self.sum_mma):
            ones_smem_layout_staged = sm100_utils.make_smem_layout_b(
                self.fresh_sum_mma(), (M_TILE, SUM_N, self.tile_n), F8, 1
            )
        box_shape = cute.dice((M_TILE, PAGE, D), (None, 1, 1))
        box_shape = qk_box_mma.partition_shape_B(box_shape)
        box_atom = sm100_utils.make_smem_layout_atom(sm100_utils.SmemLayoutAtomKind.K_SW64, F8)
        box_smem_layout_staged = tcgen05.tile_to_mma_shape(
            box_atom, cute.append(box_shape, self.pages_per_tile * self.kv_stage), order=(1, 2, 3)
        )

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
        q_smem_layout = cute.select(q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op, q, q_smem_layout, self.qk_mma_tiler, qk_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )  # fmt: skip
        box_smem_layout = cute.select(box_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_kv, tma_tensor_kv = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, kv_boxes, box_smem_layout, (M_TILE, PAGE, D), qk_box_mma,
            self.cluster_layout_vmnk.shape,
        )  # fmt: skip
        self.q_bytes = cute.size_in_bytes(F8, q_smem_layout)
        self.kv_bytes = self.pages_per_tile * cute.size_in_bytes(F8, box_smem_layout)

        ni = self.ni

        if cutlass.const_expr(self.p_smem):

            @cute.struct
            class SharedStorageP:
                q_full: cute.struct.MemRange[Int64, self.q_stage]
                q_empty: cute.struct.MemRange[Int64, self.q_stage]
                kv_full: cute.struct.MemRange[Int64, self.kv_stage]
                kv_empty: cute.struct.MemRange[Int64, self.kv_stage]
                s_full: cute.struct.MemRange[Int64, ni * self.s_bars + self.qk_iss_bars]
                s_empty: cute.struct.MemRange[Int64, ni * self.s_bars]
                p_full: cute.struct.MemRange[Int64, ni]
                p_empty: cute.struct.MemRange[Int64, ni]
                kz_full: cute.struct.MemRange[Int64, 1]
                tmem_holding_buf: Int32
                sQ: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(q_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sK: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(k_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sP: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(p_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]

            self.shared_storage = SharedStorageP
        elif cutlass.const_expr(self.sum_mma):

            @cute.struct
            class SharedStorageL:
                q_full: cute.struct.MemRange[Int64, self.q_stage]
                q_empty: cute.struct.MemRange[Int64, self.q_stage]
                kv_full: cute.struct.MemRange[Int64, self.kv_stage]
                kv_empty: cute.struct.MemRange[Int64, self.kv_stage]
                s_full: cute.struct.MemRange[Int64, ni * self.s_bars + self.qk_iss_bars]
                s_empty: cute.struct.MemRange[Int64, ni * self.s_bars]
                p_full: cute.struct.MemRange[Int64, ni]
                p_empty: cute.struct.MemRange[Int64, ni]
                kz_full: cute.struct.MemRange[Int64, 1]
                tmem_holding_buf: Int32
                sQ: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(q_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sK: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(k_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sOnes: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(ones_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]

            self.shared_storage = SharedStorageL
        else:

            @cute.struct
            class SharedStorage:
                q_full: cute.struct.MemRange[Int64, self.q_stage]
                q_empty: cute.struct.MemRange[Int64, self.q_stage]
                kv_full: cute.struct.MemRange[Int64, self.kv_stage]
                kv_empty: cute.struct.MemRange[Int64, self.kv_stage]
                s_full: cute.struct.MemRange[Int64, ni * self.s_bars + self.qk_iss_bars]
                s_empty: cute.struct.MemRange[Int64, ni * self.s_bars]
                p_full: cute.struct.MemRange[Int64, ni]
                p_empty: cute.struct.MemRange[Int64, ni]
                kz_full: cute.struct.MemRange[Int64, 1]
                tmem_holding_buf: Int32
                sQ: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(q_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sK: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(k_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]

            self.shared_storage = SharedStorage

        self.kernel(
            qk_tiled_mma,
            pv_tiled_mma,
            qk_box_mma,
            tma_atom_q,
            tma_tensor_q,
            tma_atom_kv,
            tma_tensor_kv,
            o,
            table,
            cu_q,
            kv_lens,
            units,
            cta_off,
            part_o_ptr,
            part_ml_ptr,
            stats_ptr,
            scale_qk,
            scale_o,
            table_stride_b,
            table_stride_kv,
            q_smem_layout_staged,
            k_smem_layout_staged,
            p_tmem_layout_staged,
            v_smem_layout_staged,
            box_smem_layout_staged,
            p_smem_layout_staged,
            ones_smem_layout_staged,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    # ------------------------------------------------------------------ device side
    @cute.kernel
    def kernel(
        self,
        qk_tiled_mma: cute.TiledMma,
        pv_tiled_mma: cute.TiledMma,
        qk_box_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ: cute.Tensor,
        tma_atom_kv: cute.CopyAtom,
        mKV: cute.Tensor,
        mO: cute.Tensor,
        table: cute.Tensor,
        cu_q: cute.Tensor,
        kv_lens: cute.Tensor,
        units: cute.Tensor,
        cta_off: cute.Tensor,
        part_o_ptr: cute.Pointer,
        part_ml_ptr: cute.Pointer,
        stats_ptr: cute.Pointer,
        scale_qk: cute.Tensor,
        scale_o: cute.Tensor,
        table_stride_b: Int32,
        table_stride_kv: Int32,
        q_smem_layout_staged: cute.ComposedLayout,
        k_smem_layout_staged: cute.ComposedLayout,
        p_tmem_layout_staged: cute.ComposedLayout,
        v_smem_layout_staged: cute.ComposedLayout,
        box_smem_layout_staged: cute.ComposedLayout,
        p_smem_layout_staged: cute.ComposedLayout,
        ones_smem_layout_staged: cute.ComposedLayout,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        ni = self.ni

        if warp_idx == self.load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_q)
            cpasync.prefetch_descriptor(tma_atom_kv)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        q_full = storage.q_full.data_ptr()
        q_empty = storage.q_empty.data_ptr()
        kv_full = storage.kv_full.data_ptr()
        kv_empty = storage.kv_empty.data_ptr()
        s_full = storage.s_full.data_ptr()
        s_empty = storage.s_empty.data_ptr()
        p_full = storage.p_full.data_ptr()
        p_empty = storage.p_empty.data_ptr()
        kz_full = storage.kz_full.data_ptr()
        kv_empty_count = ni if self.self_issue else 1
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.q_stage):
                    cute.arch.mbarrier_init(q_full + i, 1)
                    cute.arch.mbarrier_init(q_empty + i, 1)
                for i in cutlass.range_constexpr(self.kv_stage):
                    cute.arch.mbarrier_init(kv_full + i, 1)
                    if cutlass.const_expr(self.mma2 in (1, 2)):
                        # Each of the two MMA warps releases every K / V slot.
                        cute.arch.mbarrier_init(kv_empty + i, 2)
                    elif cutlass.const_expr(self.mma2 == 6):
                        # K tiles (even slots) are read by both QK warps, V tiles by the P.V warp.
                        cute.arch.mbarrier_init(kv_empty + i, 2 if i % 2 == 0 else 1)
                    else:
                        cute.arch.mbarrier_init(kv_empty + i, kv_empty_count)
                cute.arch.mbarrier_init(kz_full, 1)
                for i in cutlass.range_constexpr(ni * self.s_bars):
                    cute.arch.mbarrier_init(s_full + i, 1)
                    cute.arch.mbarrier_init(s_empty + i, 128)
                for i in cutlass.range_constexpr(self.qk_iss_bars):
                    cute.arch.store(s_full + ni * self.s_bars + i, Int64(0))
                for i in cutlass.range_constexpr(ni):
                    cute.arch.mbarrier_init(p_full + i, 128)
                    cute.arch.mbarrier_init(p_empty + i, 1)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            arch=self.arch_str,
        )
        pipeline_init_arrive(is_relaxed=True)

        sQ = storage.sQ.get_tensor(q_smem_layout_staged.outer, swizzle=q_smem_layout_staged.inner)
        sK = storage.sK.get_tensor(k_smem_layout_staged.outer, swizzle=k_smem_layout_staged.inner)
        # V and the page boxes are views of the same ring bytes (see the module docstring).
        sV = storage.sK.get_tensor(v_smem_layout_staged.outer, swizzle=v_smem_layout_staged.inner)
        sBox = storage.sK.get_tensor(
            box_smem_layout_staged.outer, swizzle=box_smem_layout_staged.inner
        )
        sP = None
        if cutlass.const_expr(self.p_smem):
            sP = storage.sP.get_tensor(
                p_smem_layout_staged.outer, swizzle=p_smem_layout_staged.inner
            )
        ring_words = cute.make_tensor(
            cute.recast_ptr(storage.sK.data_ptr(), dtype=Int32),
            cute.make_layout(self.kv_stage * self.slot_words),
        )

        qk_thr_mma = qk_tiled_mma.get_slice(0)
        pv_thr_mma = pv_tiled_mma.get_slice(0)
        tSrQ = qk_thr_mma.make_fragment_A(sQ)
        tSrK = qk_thr_mma.make_fragment_B(sK)
        tOrV = pv_thr_mma.make_fragment_B(sV)
        gBox = cute.flat_divide(mKV, (PAGE, D))
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_kv,
            0,
            cute.make_layout(1),
            cute.group_modes(sBox, 0, 3),
            cute.group_modes(qk_box_mma.get_slice(0).partition_B(gBox), 0, 3),
        )

        # Every role reads the unit list, cu_q / kv_lens (and the load warp Q, the table and the
        # pool) from here on, so every warp waits for the grids this launch depends on.
        cute.arch.griddepcontrol_wait()
        pipeline_init_wait()

        u_begin = cta_off[bidx]
        u_end = cta_off[bidx + 1]
        trace = None
        step_base = Int32(0)
        if cutlass.const_expr(self.trace):
            step_base = cute.size(units) // UNIT_FIELDS * TRACE_FIELDS
            trace = cute.make_tensor(
                cute.recast_ptr(stats_ptr, dtype=Int64),
                cute.make_layout(step_base + TRACE_STEP_WORDS),
            )

        # //////////////////////////////////////////////////////////////// IDLE
        if warp_idx >= self.load_warp_id + 1:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

        # //////////////////////////////////////////////////////////////// LOAD
        if warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            lane = cute.arch.lane_idx()
            oob_box = cute.size(mKV, mode=[2])
            tpb = self.tiles_per_batch
            q_base = Int32(0)
            q_ph = Int32(1)
            kv_idx = Int32(0)
            kv_ph = Int32(1)
            kz_ph = Int32(0)
            q_ring = (tma_atom_q, mQ, sQ, qk_thr_mma, units, cu_q, q_full, q_empty)
            if u_begin < u_end:
                q_base, q_ph = self.load_q(q_ring, u_begin, q_base, q_ph)
            for u in cutlass.range(u_begin, u_end, 1, unroll=1):
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 4] = cute.arch.globaltimer()
                b = units[u * UNIT_FIELDS + 0]
                hg = units[u * UNIT_FIELDS + 2]
                t0 = units[u * UNIT_FIELDS + 3]
                t1 = units[u * UNIT_FIELDS + 4]
                kv_len = kv_lens[b]
                num_pages = (kv_len + PAGE - 1) // PAGE
                # First page the unit reads (a sliding window's first row's lowest key; 0 else).
                p_min = Int32(0)
                if cutlass.const_expr(self.window > 0):
                    m_u = units[u * UNIT_FIELDS + 1]
                    lo_key = kv_len - (cu_q[b + 1] - cu_q[b]) + m_u * M_TILE - self.window + 1
                    p_min = cutlass.max(lo_key, 0) // PAGE
                kvh = (hg * ni) // self.h_r
                # Q of the next unit (this unit's was issued one unit earlier).
                if u + 1 < u_end:
                    q_base, q_ph = self.load_q(q_ring, u + 1, q_base, q_ph)
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 5] = cute.arch.globaltimer()
                # Page ids of key tiles [tpb * bj, tpb * (bj + 1)): one K id and one V id per lane;
                # the next batch is read one batch ahead of its use.
                # (``diag_first``: the walk goes down from t1 - 1, the next batch is bj - 1.)
                t_first = t0
                bstep = 1
                if cutlass.const_expr(self.diag_first):
                    t_first = t1 - 1
                    bstep = -1
                bj = t_first // tpb
                kid, vid = self.load_page_ids(
                    table, b, bj, num_pages, lane, table_stride_b, table_stride_kv, p_min
                )
                kid_n, vid_n = self.load_page_ids(
                    table, b, bj + bstep, num_pages, lane, table_stride_b, table_stride_kv, p_min
                )
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        # (the ids enter the value so the stamp follows the loads)
                        trace[u * TRACE_FIELDS + 6] = (
                            Int64(kid + kid_n) * Int64(0) + cute.arch.globaltimer()
                        )
                kv_ring = (tma_atom_kv, tBgB, tBsB, kvh, oob_box, kv_full, kv_empty)
                # K(t0), then per tile t: V(t), K(t + 1) (one S stage) or K(t + 1), V(t) (two).
                kv_idx, kv_ph = self.load_tile(kv_ring, kid, t_first, kv_idx, kv_ph)
                for st in cutlass.range(t0, t1, 1, unroll=1):
                    # st: the step (st - t0 tiles walked before); t: its key tile.
                    t = st
                    t_nx = st + 1
                    if cutlass.const_expr(self.diag_first):
                        t = t0 + t1 - 1 - st
                        t_nx = t - 1
                    if t // tpb != bj:
                        bj = t // tpb
                        kid = kid_n
                        vid = vid_n
                        kid_n, vid_n = self.load_page_ids(
                            table,
                            b,
                            bj + bstep,
                            num_pages,
                            lane,
                            table_stride_b,
                            table_stride_kv,
                            p_min,
                        )
                    kid_next = cutlass.select_(t_nx // tpb == bj, kid, kid_n)
                    if cutlass.const_expr(self.s_stages == 2):
                        if t + 1 < t1:
                            kv_idx, kv_ph = self.load_tile(kv_ring, kid_next, t + 1, kv_idx, kv_ph)
                        kv_idx, kv_ph = self.load_tile(kv_ring, vid, t, kv_idx, kv_ph)
                    else:
                        if cutlass.const_expr(self.self_issue):
                            rows_valid = kv_len - t * self.tile_n
                            if rows_valid < self.tile_n:
                                kv_idx, kv_ph, kz_ph = self.load_tile_zero(
                                    kv_ring,
                                    vid,
                                    t,
                                    kv_idx,
                                    kv_ph,
                                    kz_full,
                                    kz_ph,
                                    ring_words,
                                    rows_valid,
                                    lane,
                                )
                            else:
                                kv_idx, kv_ph = self.load_tile(kv_ring, vid, t, kv_idx, kv_ph)
                        else:
                            kv_idx, kv_ph = self.load_tile(kv_ring, vid, t, kv_idx, kv_ph)
                        if cutlass.const_expr(self.trace):
                            if (bidx == 0) & (u == u_begin) & (lane == 0) & (t - t0 < TRACE_STEPS):
                                trace[step_base + 21 * TRACE_STEPS + t - t0] = cute.arch.clock64()
                        if st + 1 < t1:
                            kv_idx, kv_ph = self.load_tile(kv_ring, kid_next, t_nx, kv_idx, kv_ph)
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 7] = cute.arch.globaltimer()

        # //////////////////////////////////////////////////////////////// MMA
        is_mma_b = False
        is_mma_c = False
        if cutlass.const_expr(self.mma2):
            is_mma_b = warp_idx == self.mma_b_warp_id
        if cutlass.const_expr(self.mma2 == 6):
            is_mma_c = warp_idx == self.mma_warp_id + 3
        if (warp_idx == self.mma_warp_id) | is_mma_b | is_mma_c:
            if warp_idx == self.mma_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_other)
            # allocate / free act on the allocator warp (the MMA warp) only.
            tmem.allocate(512)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tStS, tOtO, tOrP = self.make_tmem_tensors(
                qk_thr_mma, pv_thr_mma, p_tmem_layout_staged, tmem_ptr
            )
            tOrPs = None
            if cutlass.const_expr(self.p_smem):
                tOrPs = pv_thr_mma.make_fragment_A(sP)
            lane = cute.arch.lane_idx()
            q_base = Int32(0)
            q_ph = Int32(0)
            kv_idx = Int32(0)
            kv_ph = Int32(0)
            p_ph = Int32(0)
            # S tiles of this CTA's earlier units (the softmax warps count the same).
            n0 = Int32(0)
            u_stop = u_end
            if cutlass.const_expr(self.self_issue or self.pair_s):
                u_stop = u_begin
            sum_ops = None
            if cutlass.const_expr(self.sum_mma):
                sOnes = storage.sOnes.get_tensor(
                    ones_smem_layout_staged.outer, swizzle=ones_smem_layout_staged.inner
                )
                # Every byte E4M3 1.0, so the swizzle of the layout does not matter.
                ones_words = cute.make_tensor(
                    cute.recast_ptr(storage.sOnes.data_ptr(), dtype=Int32),
                    cute.make_layout(cute.cosize(ones_smem_layout_staged) // 4),
                )
                for w in cutlass.range(lane, cute.cosize(ones_smem_layout_staged) // 4, 32,
                                       unroll=1):  # fmt: skip
                    ones_words[w] = Int32(ONES_E4M3X4)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                sum_thr = self.fresh_sum_mma().get_slice(0)
                tLrP_fake = sum_thr.make_fragment_A(
                    cute.make_tensor(tmem_ptr, p_tmem_layout_staged.outer)
                )[None, None, None, 0]
                tLtL_fake = sum_thr.make_fragment_C(sum_thr.partition_shape_C((M_TILE, SUM_N)))
                tLrPs = [
                    cute.make_tensor(cute.recast_ptr(tmem_ptr + self.col_p(j),
                                                     dtype=tLrP_fake.dtype), tLrP_fake.layout)
                    for j in range(ni)
                ]  # fmt: skip
                sum_ops = (
                    [cute.make_tensor(tmem_ptr + self.col_sum(j), tLtL_fake.layout)
                     for j in range(ni)],
                    tLrPs,
                    sum_thr.make_fragment_B(sOnes)[None, None, None, 0],
                )  # fmt: skip
            if cutlass.const_expr(self.pair_s):
                pair_args = (
                    u_begin, u_end, units, kv_lens, q_full, q_empty, kv_full, kv_empty, s_full,
                    s_empty, p_full, p_empty, qk_tiled_mma, pv_tiled_mma, tStS, tOtO, tOrP, tSrQ,
                    tSrK, tOrV, ring_words, lane, sum_ops, (trace, step_base, bidx),
                )  # fmt: skip
                if cutlass.const_expr(self.mma2 == 6):
                    if is_mma_b:
                        self.mma_pair_loop(*pair_args, do_qk=False)
                    elif is_mma_c:
                        self.mma_pair_loop(*pair_args, pairs=(1,), do_pv=False)
                    else:
                        self.mma_pair_loop(*pair_args, pairs=(0,), do_pv=False)
                elif cutlass.const_expr(self.mma2 >= 3):
                    if is_mma_b:
                        self.mma_pair_loop(*pair_args, do_qk=False)
                    else:
                        self.mma_pair_loop(*pair_args, do_pv=False)
                elif cutlass.const_expr(self.mma2):
                    if is_mma_b:
                        self.mma_pair_loop(*pair_args, pairs=(1,))
                    else:
                        self.mma_pair_loop(*pair_args, pairs=(0,))
                else:
                    self.mma_pair_loop(*pair_args, pairs=(0, 1))
            for u in cutlass.range(u_begin, u_stop, 1, unroll=1):
                rec = (bidx == 0) & (u == u_begin)
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 0] = cute.arch.globaltimer()
                b = units[u * UNIT_FIELDS + 0]
                t0 = units[u * UNIT_FIELDS + 3]
                t1 = units[u * UNIT_FIELDS + 4]
                kv_len = kv_lens[b]
                last_tile = (kv_len - 1) // self.tile_n
                for j in cutlass.range_constexpr(ni):
                    cute.arch.mbarrier_wait(q_full + q_base + j, q_ph)
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 1] = cute.arch.globaltimer()
                # Prologue: S_j(t0) for every instance.
                cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                k_slot = kv_idx
                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                for j in cutlass.range_constexpr(ni):
                    self.issue_qk(qk_tiled_mma, tStS[j], tSrQ[None, None, None, q_base + j],
                                  tSrK[None, None, None, k_slot], s_full, s_empty, j, n0)  # fmt: skip
                self.commit(kv_empty + k_slot)
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 2] = cute.arch.globaltimer()
                # ``qk_first``: the V slot of the previous key tile (its P.Vs are issued one step
                # later).
                v_prev = Int32(0)
                for t in cutlass.range(t0, t1, 1, unroll=1):
                    n = n0 + t - t0
                    has_next = t + 1 < t1
                    k_slot = kv_idx
                    v_slot = kv_idx
                    if cutlass.const_expr(self.qk_first > 0):
                        v_prev = self.mma_step_qk_first(
                            (qk_tiled_mma, pv_tiled_mma, tStS, tOtO, tSrQ, tSrK, tOrV, tOrPs),
                            (kv_full, kv_empty, s_full, s_empty, p_full, p_empty),
                            (t, t0, n, has_next, last_tile, kv_len, q_base, kv_idx, kv_ph, p_ph,
                             v_prev),
                            ring_words, lane, (trace, step_base, rec),
                        )  # fmt: skip
                        kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                        if has_next:
                            kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                        if t > t0:
                            p_ph ^= 1
                    elif cutlass.const_expr(self.p_smem):
                        self.mma_step_p_smem(
                            (qk_tiled_mma, pv_tiled_mma, tStS, tOtO, tSrQ, tSrK, tOrV, tOrPs),
                            (kv_full, kv_empty, s_full, s_empty, p_full, p_empty),
                            (t, t0, n, has_next, last_tile, kv_len, q_base, kv_idx, kv_ph, p_ph),
                            ring_words, lane, (trace, step_base, rec),
                        )  # fmt: skip
                        kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                        if has_next:
                            kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                        p_ph ^= 1
                    else:
                        if cutlass.const_expr(self.s_stages == 2):
                            if has_next:
                                cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                            v_slot = kv_idx
                            cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                            kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                        else:
                            cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                            kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                            k_slot = kv_idx
                            if has_next:
                                cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                        if t == last_tile:
                            # Zero the V rows past the request's last key (any bytes, see the record).
                            rows_valid = kv_len - t * self.tile_n
                            if rows_valid < self.tile_n:
                                n_words = (self.tile_n - rows_valid) * self.row_words
                                base = v_slot * self.slot_words + rows_valid * self.row_words
                                for w in cutlass.range(lane, n_words, 32, unroll=1):
                                    ring_words[base + w] = Int32(0)
                                cute.arch.fence_proxy("async.shared", space="cta")
                                cute.arch.sync_warp()
                        for j in cutlass.range_constexpr(ni):
                            if cutlass.const_expr(self.s_stages == 2):
                                if has_next:
                                    self.issue_qk(qk_tiled_mma, tStS[j],
                                                  tSrQ[None, None, None, q_base + j],
                                                  tSrK[None, None, None, k_slot],
                                                  s_full, s_empty, j, n + 1)  # fmt: skip
                            cute.arch.mbarrier_wait(p_full + j, p_ph)
                            if cutlass.const_expr(self.trace):
                                if rec & (lane == 0) & (t - t0 < TRACE_STEPS):
                                    trace[step_base + (8 + j) * TRACE_STEPS + t - t0] = (
                                        cute.arch.clock64()
                                    )
                            self.issue_pv(pv_tiled_mma, tOtO[j], tOrP[j],
                                          tOrV[None, None, None, v_slot], t > t0, n)  # fmt: skip
                            self.commit(p_empty + j)
                            if cutlass.const_expr(self.s_stages == 1):
                                if has_next:
                                    self.issue_qk(qk_tiled_mma, tStS[j],
                                                  tSrQ[None, None, None, q_base + j],
                                                  tSrK[None, None, None, k_slot],
                                                  s_full, s_empty, j, n + 1)  # fmt: skip
                            if cutlass.const_expr(self.trace):
                                if rec & (lane == 0) & (t - t0 < TRACE_STEPS):
                                    trace[step_base + (12 + j) * TRACE_STEPS + t - t0] = (
                                        cute.arch.clock64()
                                    )
                        p_ph ^= 1
                        self.commit(kv_empty + v_slot)
                        if has_next:
                            self.commit(kv_empty + k_slot)
                if cutlass.const_expr(self.qk_first > 0):
                    # The unit's last P.Vs (key tile t1 - 1, V in ``v_prev``).
                    for j in cutlass.range_constexpr(ni):
                        cute.arch.mbarrier_wait(p_full + j, p_ph)
                        self.gemm_pv(pv_tiled_mma, tOtO[j], tOrPs[None, None, None, j],
                                     tOrV[None, None, None, v_prev], t1 - 1 > t0)  # fmt: skip
                        self.commit(p_empty + j)
                    self.commit(kv_empty + v_prev)
                    p_ph ^= 1
                n0 += t1 - t0
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 3] = cute.arch.globaltimer()
                for j in cutlass.range_constexpr(ni):
                    self.commit(q_empty + q_base + j)
                q_base += ni
                if q_base == self.q_stage:
                    q_base = Int32(0)
                    q_ph ^= 1
            if is_mma_b | is_mma_c:
                self.tmem_dealloc_barrier.arrive()
            else:
                cute.arch.griddepcontrol_launch_dependents()
                tmem.relinquish_alloc_permit()
                self.tmem_dealloc_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        # //////////////////////////////////////////////////////////////// SOFTMAX
        if warp_idx < self.mma_warp_id:
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            if cutlass.const_expr(self.turn_groups > 0):
                # The last group opens group 0's first turn.
                if warp_idx // 4 // (ni // self.turn_groups) == self.turn_groups - 1:
                    self.turn_arrive(0)
            self.softmax(
                warp_idx // 4,
                tidx % 128,
                tmem_ptr,
                qk_thr_mma,
                pv_thr_mma,
                (s_full, s_empty, p_full, p_empty, sP),
                (units, u_begin, u_end, cu_q, kv_lens, mO, part_o_ptr, part_ml_ptr, stats_ptr),
                (scale_qk, scale_o),
                (trace, step_base, bidx),
                (
                    qk_tiled_mma,
                    pv_tiled_mma,
                    tSrQ,
                    tSrK,
                    tOrV,
                    p_tmem_layout_staged,
                    q_full,
                    q_empty,
                    kv_full,
                    kv_empty,
                    warp_idx % 4 == (warp_idx // 4) % 4,
                ),
            )
            if cutlass.const_expr(self.turn_groups > 0):
                # Group 0 takes the turn the last group's last loop opened (balances the barrier).
                if warp_idx // 4 // (ni // self.turn_groups) == 0:
                    self.turn_wait(0)
            self.tmem_dealloc_barrier.arrive()
        return

    # ------------------------------------------------------------------ helpers
    @cute.jit
    def ring_advance(self, idx, ph, stages: int):
        idx += 1
        if idx == stages:
            idx = Int32(0)
            ph ^= 1
        return idx, ph

    def turn_threads(self):
        return 2 * 128 * (self.ni // self.turn_groups)

    @cute.jit
    def turn_wait(self, g):
        cute.arch.barrier(barrier_id=8 + g, number_of_threads=self.turn_threads())

    @cute.jit
    def turn_arrive(self, g):
        cute.arch.barrier_arrive(barrier_id=8 + g, number_of_threads=self.turn_threads())

    @cute.jit
    def commit(self, mbar_ptr):
        with cute.arch.elect_one():
            tcgen05.commit(mbar_ptr)

    @cute.jit
    def load_q(self, q_ring, u, q_base, q_ph):
        """Copy the Q tiles of unit ``u`` (one per instance) into Q slots ``q_base ..``."""
        tma_atom_q, mQ, sQ, qk_thr_mma, units, cu_q, q_full, q_empty = q_ring
        ni = self.ni
        b = units[u * UNIT_FIELDS + 0]
        m = units[u * UNIT_FIELDS + 1]
        hg = units[u * UNIT_FIELDS + 2]
        q0 = cu_q[b]
        mQ_ = cute.domain_offset((q0 + m * M_TILE, 0, 0), mQ)
        gQ = cute.flat_divide(mQ_, (M_TILE, D))
        tSgQ = qk_thr_mma.partition_A(gQ)
        tQsQ, tQgQ = cpasync.tma_partition(
            tma_atom_q,
            0,
            cute.make_layout(1),
            cute.group_modes(sQ, 0, 3),
            cute.group_modes(tSgQ, 0, 3),
        )
        for j in cutlass.range_constexpr(ni):
            cute.arch.mbarrier_wait(q_empty + q_base + j, q_ph)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(q_full + q_base + j, self.q_bytes)
            cute.copy(
                tma_atom_q,
                tQgQ[None, 0, 0, hg * ni + j],
                tQsQ[None, q_base + j],
                tma_bar_ptr=q_full + q_base + j,
            )
        q_base += ni
        if q_base == self.q_stage:
            q_base = Int32(0)
            q_ph ^= 1
        return q_base, q_ph

    @cute.jit
    def load_tile(self, kv_ring, ids, x, kv_idx, kv_ph):
        """Copy key tile ``x`` (K or V, by ``ids``) of the unit into ring slot ``kv_idx``."""
        tma_atom_kv, tBgB, tBsB, kvh, oob_box, kv_full, kv_empty = kv_ring
        cute.arch.mbarrier_wait(kv_empty + kv_idx, kv_ph)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                kv_full + kv_idx, self.kv_bytes * (2 if self.diag_kv2 else 1)
            )
        for p in cutlass.range_constexpr(self.pages_per_tile * (2 if self.diag_kv2 else 1)):
            pg = p % self.pages_per_tile
            pid = cute.arch.shuffle_sync(ids, (x % self.tiles_per_batch) * self.pages_per_tile + pg)
            box = cutlass.select_(pid >= 0, pid * self.num_kv_heads + kvh, oob_box)
            cute.copy(
                tma_atom_kv,
                tBgB[None, 0, 0, box],
                tBsB[None, kv_idx * self.pages_per_tile + pg],
                tma_bar_ptr=kv_full + kv_idx,
            )
        return self.ring_advance(kv_idx, kv_ph, self.kv_stage)

    @cute.jit
    def mma_pair_loop(
        self,
        u_begin,
        u_end,
        units,
        kv_lens,
        q_full,
        q_empty,
        kv_full,
        kv_empty,
        s_full,
        s_empty,
        p_full,
        p_empty,
        qk_tiled_mma,
        pv_tiled_mma,
        tStS,
        tOtO,
        tOrP,
        tSrQ,
        tSrK,
        tOrV,
        ring_words,
        lane,
        sum_ops=None,
        tr=None,
        pairs: cutlass.Constexpr = (0, 1),
        do_qk: cutlass.Constexpr = True,
        do_pv: cutlass.Constexpr = True,
    ):
        """MMA warp with pair-shared S buffers (``pairs``: the S pairs this warp serves). Per key tile t: QK_0(t + 1),
        QK_2(t + 1), P.V_0(t), P.V_2(t), QK_1(t + 1), QK_3(t + 1), P.V_1(t), P.V_3(t). QK of the even
        instance of a pair at S tile n waits until the odd one read its S tile n - 1, QK of the
        odd one until the even one read tile n (the pair's buffer alternates between them).
        ``do_qk`` / ``do_pv`` False: this warp leaves the QKs (with their Q and K waits and
        releases) / the P.Vs and row sums (with their V waits and releases) to the other warp."""
        ni = self.ni
        q_base = Int32(0)
        q_ph = Int32(0)
        kv_idx = Int32(0)
        kv_ph = Int32(0)
        p_ph = Int32(0)
        n0 = Int32(0)
        trace, step_base, bidx = tr
        for u in cutlass.range(u_begin, u_end, 1, unroll=1):
            rec = (bidx == 0) & (u == u_begin) & (lane == 0)
            b = units[u * UNIT_FIELDS + 0]
            t0 = units[u * UNIT_FIELDS + 3]
            t1 = units[u * UNIT_FIELDS + 4]
            kv_len = kv_lens[b]
            last_tile = (kv_len - 1) // self.tile_n
            for j in cutlass.range_constexpr(ni):
                if cutlass.const_expr(j // 2 in pairs and do_qk):
                    cute.arch.mbarrier_wait(q_full + q_base + j, q_ph)
            if cutlass.const_expr(do_qk):
                cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
            k_slot = kv_idx
            kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
            for j in cutlass.range_constexpr(ni):
                jj = (0, 2, 1, 3)[j]
                if cutlass.const_expr(jj // 2 in pairs and do_qk):
                    self.pair_qk(qk_tiled_mma, tStS[jj], tSrQ[None, None, None, q_base + jj],
                                 tSrK[None, None, None, k_slot], s_full, s_empty, jj, n0,
                                 tOrP[jj][0] if self.qk_a_tmem else None)  # fmt: skip
                    if cutlass.const_expr(self.qk_iss_bars > 0):
                        cute.arch.store(s_full + ni * self.s_bars + jj, Int64(n0 + 1),
                                        sem="relaxed", scope="cta")  # fmt: skip
            if cutlass.const_expr(do_qk):
                self.commit(kv_empty + k_slot)
            for st in cutlass.range(t0, t1, 1, unroll=1):
                # st: the step; t: its key tile (``diag_first``: from t1 - 1 down).
                t = st
                if cutlass.const_expr(self.diag_first):
                    t = t0 + t1 - 1 - st
                n = n0 + st - t0
                has_next = st + 1 < t1
                if cutlass.const_expr(do_pv):
                    cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                v_slot = kv_idx
                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                k_slot = kv_idx
                if has_next:
                    if cutlass.const_expr(do_qk):
                        cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                    kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                if cutlass.const_expr(self.trace and 0 in pairs and do_qk):
                    if rec & (t - t0 < TRACE_STEPS):
                        trace[step_base + 20 * TRACE_STEPS + t - t0] = cute.arch.clock64()
                if cutlass.const_expr(do_pv):
                    if t == last_tile:
                        rows_valid = kv_len - t * self.tile_n
                        if rows_valid < self.tile_n:
                            n_words = (self.tile_n - rows_valid) * self.row_words
                            base = v_slot * self.slot_words + rows_valid * self.row_words
                            for w in cutlass.range(lane, n_words, 32, unroll=1):
                                ring_words[base + w] = Int32(0)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                for h in cutlass.range_constexpr(2):
                    if cutlass.const_expr(do_qk):
                        if has_next:
                            for pi in cutlass.range_constexpr(len(pairs)):
                                jj = 2 * pairs[pi] + h
                                self.pair_qk(qk_tiled_mma, tStS[jj],
                                             tSrQ[None, None, None, q_base + jj],
                                             tSrK[None, None, None, k_slot], s_full, s_empty, jj,
                                             n + 1,
                                             tOrP[jj][0] if self.qk_a_tmem else None)  # fmt: skip
                                if cutlass.const_expr(self.qk_iss_bars > 0):
                                    cute.arch.store(s_full + ni * self.s_bars + jj, Int64(n + 2),
                                                    sem="relaxed", scope="cta")  # fmt: skip
                                if cutlass.const_expr(self.trace):
                                    if rec & (t + 1 - t0 < TRACE_STEPS):
                                        trace[step_base + (12 + jj) * TRACE_STEPS + t + 1 - t0] = (
                                            cute.arch.clock64()
                                        )
                    for pi in cutlass.range_constexpr(len(pairs) if do_pv else 0):
                        jj = 2 * pairs[pi] + h
                        if cutlass.const_expr(self.qk_iss_bars > 0):
                            if has_next:
                                iss = cute.arch.load(s_full + ni * self.s_bars + jj, Int64,
                                                     sem="relaxed", scope="cta")  # fmt: skip
                                while iss < Int64(n + 2):
                                    iss = cute.arch.load(s_full + ni * self.s_bars + jj, Int64,
                                                         sem="relaxed", scope="cta")  # fmt: skip
                        cute.arch.mbarrier_wait(p_full + jj, p_ph)
                        if cutlass.const_expr(self.trace):
                            if rec & (t - t0 < TRACE_STEPS):
                                trace[step_base + (8 + jj) * TRACE_STEPS + t - t0] = (
                                    cute.arch.clock64()
                                )
                        if cutlass.const_expr(not self.diag_skip & 2):
                            self.gemm_pv(pv_tiled_mma, tOtO[jj], tOrP[jj][0],
                                         tOrV[None, None, None, v_slot], st > t0)  # fmt: skip
                        if cutlass.const_expr(self.sum_mma and not self.diag_skip & 2):
                            # L_j (+)= P_j(t) . 1, in the same commit group as P.V_j(t).
                            self.gemm_sum(sum_ops[0][jj], sum_ops[1][jj], sum_ops[2], st > t0)
                        self.commit(p_empty + jj)
                p_ph ^= 1
                if cutlass.const_expr(do_pv):
                    self.commit(kv_empty + v_slot)
                if cutlass.const_expr(do_qk):
                    if has_next:
                        self.commit(kv_empty + k_slot)
            n0 += t1 - t0
            for j in cutlass.range_constexpr(ni):
                if cutlass.const_expr(j // 2 in pairs and do_qk):
                    self.commit(q_empty + q_base + j)
            q_base += ni
            if q_base == self.q_stage:
                q_base = Int32(0)
                q_ph ^= 1
        return q_base, q_ph, kv_idx, kv_ph

    @cute.jit
    def pair_qk(
        self, tiled_mma, tStS_j, tSrQ, tSrK, s_full, s_empty, j: cutlass.Constexpr, n, tA=None
    ):
        """S tile ``n`` of instance ``j`` into its pair's buffer, once the previous user of the
        buffer (partner tile n - 1 for an even j, partner tile n for an odd j) has read it."""
        if cutlass.const_expr(self.diag_own):
            if n > 0:
                cute.arch.mbarrier_wait(s_empty + j, (n - 1) & 1)
        elif cutlass.const_expr(j % 2 == 0):
            if n > 0:
                cute.arch.mbarrier_wait(s_empty + j + 1, (n - 1) & 1)
        else:
            cute.arch.mbarrier_wait(s_empty + j - 1, n & 1)
        if cutlass.const_expr(self.qk_a_tmem == 1):
            self.gemm_qk_tmem_a(tStS_j, tA, tSrK)
        elif cutlass.const_expr(self.qk_a_tmem == 0):
            self.gemm_qk(tiled_mma, tStS_j, tSrQ, tSrK)
        self.commit(s_full + j)

    @cute.jit
    def load_tile_zero(
        self, kv_ring, ids, x, kv_idx, kv_ph, kz_full, kz_ph, ring_words, rows_valid, lane
    ):
        """``load_tile`` for a V tile with rows past the request's last key: the copy completes on
        ``kz_full``, this warp zeroes those rows, then arrives on the slot's ``kv_full``."""
        tma_atom_kv, tBgB, tBsB, kvh, oob_box, kv_full, kv_empty = kv_ring
        cute.arch.mbarrier_wait(kv_empty + kv_idx, kv_ph)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(kz_full, self.kv_bytes)
        for p in cutlass.range_constexpr(self.pages_per_tile):
            pid = cute.arch.shuffle_sync(ids, (x % self.tiles_per_batch) * self.pages_per_tile + p)
            box = cutlass.select_(pid >= 0, pid * self.num_kv_heads + kvh, oob_box)
            cute.copy(
                tma_atom_kv,
                tBgB[None, 0, 0, box],
                tBsB[None, kv_idx * self.pages_per_tile + p],
                tma_bar_ptr=kz_full,
            )
        cute.arch.mbarrier_wait(kz_full, kz_ph)
        kz_ph ^= 1
        n_words = (self.tile_n - rows_valid) * self.row_words
        base = kv_idx * self.slot_words + rows_valid * self.row_words
        for w in cutlass.range(lane, n_words, 32, unroll=1):
            ring_words[base + w] = Int32(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(kv_full + kv_idx)
        kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
        return kv_idx, kv_ph, kz_ph

    @cute.jit
    def issue_qk(self, tiled_mma, tStS_j, tSrQ, tSrK, s_full, s_empty, j: cutlass.Constexpr, n):
        """S tile ``n`` of instance ``j`` into its S buffer ``n % s_stages``, once softmax ``j``
        has read that buffer's previous tile; commits ``s_full``."""
        sb = n % self.s_stages
        idx = j * self.s_stages + sb
        cute.arch.mbarrier_wait(s_empty + idx, ((n // self.s_stages) & 1) ^ 1)
        tS = cute.make_tensor(tStS_j.iterator + sb * self.tile_n, tStS_j.layout)
        self.gemm_qk(tiled_mma, tS, tSrQ, tSrK)
        self.commit(s_full + idx)

    @cute.jit
    def issue_pv(self, tiled_mma, tOtO_j, tOrP_j, tOrV, accumulate, n):
        """O_j (+)= P_j(n) V, P_j(n) in S buffer ``n % s_stages``."""
        if cutlass.const_expr(self.s_stages == 2):
            if n % 2 == 0:
                self.gemm_pv(tiled_mma, tOtO_j, tOrP_j[0], tOrV, accumulate)
            else:
                self.gemm_pv(tiled_mma, tOtO_j, tOrP_j[1], tOrV, accumulate)
        else:
            self.gemm_pv(tiled_mma, tOtO_j, tOrP_j[0], tOrV, accumulate)

    @cute.jit
    def mma_step_p_smem(self, mmas, bars, step, ring_words, lane, tr):
        """One key tile ``t`` of the MMA warp in the ``p_smem`` build: wait V(t) and K(t + 1),
        issue QK_j(t + 1) for every instance once softmax ``j`` has read S_j(t), then P.V_j(t)
        once P_j(t) is in shared memory; release the K / V slots. The caller advances the ring
        (V(t), then K(t + 1) when there is one) and the P parity."""
        qk_tiled_mma, pv_tiled_mma, tStS, tOtO, tSrQ, tSrK, tOrV, tOrPs = mmas
        kv_full, kv_empty, s_full, s_empty, p_full, p_empty = bars
        t, t0, n, has_next, last_tile, kv_len, q_base, kv_idx, kv_ph, p_ph = step
        trace, step_base, rec = tr
        v_slot = kv_idx
        cute.arch.mbarrier_wait(kv_full + v_slot, kv_ph)
        k_slot, k_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
        if has_next:
            cute.arch.mbarrier_wait(kv_full + k_slot, k_ph)
        if t == last_tile:
            # Zero the V rows past the request's last key (any bytes, see the record).
            rows_valid = kv_len - t * self.tile_n
            if rows_valid < self.tile_n:
                n_words = (self.tile_n - rows_valid) * self.row_words
                base = v_slot * self.slot_words + rows_valid * self.row_words
                for w in cutlass.range(lane, n_words, 32, unroll=1):
                    ring_words[base + w] = Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
        if has_next:
            for j in cutlass.range_constexpr(self.ni):
                self.issue_qk(qk_tiled_mma, tStS[j], tSrQ[None, None, None, q_base + j],
                              tSrK[None, None, None, k_slot], s_full, s_empty, j, n + 1)  # fmt: skip
                if cutlass.const_expr(self.trace):
                    if rec & (lane == 0) & (t - t0 < TRACE_STEPS):
                        trace[step_base + (12 + j) * TRACE_STEPS + t - t0] = cute.arch.clock64()
        for j in cutlass.range_constexpr(self.ni):
            cute.arch.mbarrier_wait(p_full + j, p_ph)
            if cutlass.const_expr(self.trace):
                if rec & (lane == 0) & (t - t0 < TRACE_STEPS):
                    trace[step_base + (8 + j) * TRACE_STEPS + t - t0] = cute.arch.clock64()
            self.gemm_pv(pv_tiled_mma, tOtO[j], tOrPs[None, None, None, j],
                         tOrV[None, None, None, v_slot], t > t0)  # fmt: skip
            self.commit(p_empty + j)
        self.commit(kv_empty + v_slot)
        if has_next:
            self.commit(kv_empty + k_slot)

    @cute.jit
    def mma_step_qk_first(self, mmas, bars, step, ring_words, lane, tr):
        """One key tile ``t`` of the MMA warp in the ``qk_first`` build: wait V(t) and K(t + 1)
        (ring order), issue QK_j(t + 1) once softmax ``j`` has read S_j(t), and P.V_j(t - 1)
        (V(t - 1) in slot ``v_prev``) once P_j(t - 1) is in shared memory; release K(t + 1) and
        V(t - 1). Returns V(t)'s slot. The caller advances the ring and, for t > t0, the P
        parity."""
        qk_tiled_mma, pv_tiled_mma, tStS, tOtO, tSrQ, tSrK, tOrV, tOrPs = mmas
        kv_full, kv_empty, s_full, s_empty, p_full, p_empty = bars
        t, t0, n, has_next, last_tile, kv_len, q_base, kv_idx, kv_ph, p_ph, v_prev = step
        trace, step_base, rec = tr
        v_slot = kv_idx
        cute.arch.mbarrier_wait(kv_full + v_slot, kv_ph)
        k_slot, k_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
        if has_next:
            cute.arch.mbarrier_wait(kv_full + k_slot, k_ph)
        if t == last_tile:
            # Zero the V rows past the request's last key (any bytes, see the record); its P.V
            # is issued in a later step.
            rows_valid = kv_len - t * self.tile_n
            if rows_valid < self.tile_n:
                n_words = (self.tile_n - rows_valid) * self.row_words
                base = v_slot * self.slot_words + rows_valid * self.row_words
                for w in cutlass.range(lane, n_words, 32, unroll=1):
                    ring_words[base + w] = Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
        if cutlass.const_expr(self.qk_first == 2):
            if has_next:
                for j in cutlass.range_constexpr(self.ni):
                    self.issue_qk(qk_tiled_mma, tStS[j], tSrQ[None, None, None, q_base + j],
                                  tSrK[None, None, None, k_slot], s_full, s_empty, j, n + 1)  # fmt: skip
                    if cutlass.const_expr(self.trace):
                        if rec & (lane == 0) & (t - t0 < TRACE_STEPS):
                            trace[step_base + (12 + j) * TRACE_STEPS + t - t0] = cute.arch.clock64()
            if t > t0:
                for j in cutlass.range_constexpr(self.ni):
                    cute.arch.mbarrier_wait(p_full + j, p_ph)
                    if cutlass.const_expr(self.trace):
                        if rec & (lane == 0) & (t - t0 < TRACE_STEPS + 1):
                            trace[step_base + (8 + j) * TRACE_STEPS + t - t0 - 1] = (
                                cute.arch.clock64()
                            )
                    self.gemm_pv(pv_tiled_mma, tOtO[j], tOrPs[None, None, None, j],
                                 tOrV[None, None, None, v_prev], t - 1 > t0)  # fmt: skip
                    self.commit(p_empty + j)
        else:
            for j in cutlass.range_constexpr(self.ni):
                if has_next:
                    self.issue_qk(qk_tiled_mma, tStS[j], tSrQ[None, None, None, q_base + j],
                                  tSrK[None, None, None, k_slot], s_full, s_empty, j, n + 1)  # fmt: skip
                    if cutlass.const_expr(self.trace):
                        if rec & (lane == 0) & (t - t0 < TRACE_STEPS):
                            trace[step_base + (12 + j) * TRACE_STEPS + t - t0] = cute.arch.clock64()
                if t > t0:
                    cute.arch.mbarrier_wait(p_full + j, p_ph)
                    if cutlass.const_expr(self.trace):
                        if rec & (lane == 0) & (t - t0 < TRACE_STEPS + 1):
                            trace[step_base + (8 + j) * TRACE_STEPS + t - t0 - 1] = (
                                cute.arch.clock64()
                            )
                    self.gemm_pv(pv_tiled_mma, tOtO[j], tOrPs[None, None, None, j],
                                 tOrV[None, None, None, v_prev], t - 1 > t0)  # fmt: skip
                    self.commit(p_empty + j)
        if t > t0:
            self.commit(kv_empty + v_prev)
        if has_next:
            self.commit(kv_empty + k_slot)
        return v_slot

    @cute.jit
    def store_p_smem(self, sP, rP, inst, row):
        """Row ``row`` of P_inst (``tile_n`` E4M3 in key order, packed four to a word in ``rP``)
        into its shared-memory buffer, then make it visible to the tensor core."""
        dst = sP[((row, None), 0, None, inst)]
        src = cute.make_tensor(
            cute.recast_ptr(rP.iterator, dtype=F8),
            cute.make_layout(dst.shape, stride=(1, cute.size(dst, mode=[0]))),
        )
        cute.autovec_copy(src, dst)
        cute.arch.fence_proxy("async.shared", space="cta")

    @cute.jit
    def load_page_ids(self, table, b, bj, num_pages, lane, stride_b, stride_kv, p_min):
        """Lane ``l``: the K and V blocks of page ``32 bj + l`` of request ``b``, -1 past its last
        page and below ``p_min`` (a sliding window's first page; the table is not read there)."""
        page = bj * IDS_PER_BATCH + lane
        kid = Int32(-1)
        vid = Int32(-1)
        if (page < num_pages) & (page >= p_min):
            kid = table[b * stride_b + page]
            vid = table[b * stride_b + stride_kv + page]
        return kid, vid

    def make_tmem_tensors(self, qk_thr_mma, pv_thr_mma, p_tmem_layout_staged, tmem_ptr):
        """Per instance: S buffer 0 (fp32, tile_n columns; buffer 1 follows it), O (fp32, 64
        columns, after the S buffers), P per S buffer (E4M3 over its start; none in the
        ``p_smem`` build, whose P is in shared memory)."""
        tStS_fake = qk_thr_mma.make_fragment_C(
            qk_thr_mma.partition_shape_C((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        )
        tOtO_fake = pv_thr_mma.make_fragment_C(
            pv_thr_mma.partition_shape_C((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        )
        tOrP_fake = None
        if not self.p_smem:
            tP = cute.make_tensor(tmem_ptr, p_tmem_layout_staged.outer)
            tOrP_fake = pv_thr_mma.make_fragment_A(tP)[None, None, None, 0]
        tStS, tOtO, tOrP = [], [], []
        for j in range(self.ni):
            base = self.col_p(j)
            tStS.append(cute.make_tensor(tmem_ptr + self.col_s(j), tStS_fake.layout))
            tOtO.append(cute.make_tensor(tmem_ptr + self.col_o(j), tOtO_fake.layout))
            if self.p_smem:
                continue
            tOrP.append(
                [
                    cute.make_tensor(
                        cute.recast_ptr(tmem_ptr + base + sb * self.tile_n, dtype=tOrP_fake.dtype),
                        tOrP_fake.layout,
                    )
                    for sb in range(self.s_stages)
                ]
            )
        return tStS, tOtO, tOrP

    def fresh_qk_mma(self):
        """A new QK tiled MMA: its runtime fields (accumulate) start from the atom's value in the
        region where it is built, so no update from another region is used."""
        return self.f8_mma(OperandMajorMode.K, OperandMajorMode.K, self.qk_mma_tiler[:2])

    def fresh_sum_mma(self):
        """The row-sum MMA of the ``sum_mma`` build: P from TMEM times the ones in shared memory."""
        return self.f8_mma(
            OperandMajorMode.K, OperandMajorMode.MN, (M_TILE, SUM_N), tcgen05.OperandSource.TMEM
        )

    @cute.jit
    def gemm_sum(self, tLtL, tLrP, tLrOnes, accumulate):
        tiled_mma = self.fresh_sum_mma()
        for k in cutlass.range_constexpr(cute.size(tLrP, mode=[2])):
            tiled_mma.set(tcgen05.Field.ACCUMULATE, accumulate if k == 0 else True)
            cute.gemm(tiled_mma, tLtL, tLrP[None, None, k], tLrOnes[None, None, k], tLtL)

    def fresh_pv_mma(self):
        """A new P.V tiled MMA: P from TMEM, or from shared memory in the ``p_smem`` build."""
        source = tcgen05.OperandSource.SMEM if self.p_smem else tcgen05.OperandSource.TMEM
        return self.f8_mma(OperandMajorMode.K, OperandMajorMode.MN, self.pv_mma_tiler[:2], source)

    @cute.jit
    def gemm_qk(self, tiled_mma, tStS, tSrQ, tSrK):
        tiled_mma = self.fresh_qk_mma()
        for k in cutlass.range_constexpr(cute.size(tSrQ, mode=[2])):
            tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
            cute.gemm(tiled_mma, tStS, tSrQ[None, None, k], tSrK[None, None, k], tStS)

    @cute.jit
    def gemm_qk_tmem_a(self, tStS, tA, tSrK):
        """``qk_a_tmem`` 1 (diagnostic): S = A . K^T with A an E4M3 ``M_TILE x D`` TMEM tile."""
        tiled_mma = self.f8_mma(
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.qk_mma_tiler[:2],
            tcgen05.OperandSource.TMEM,
        )
        for k in cutlass.range_constexpr(cute.size(tA, mode=[2])):
            tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
            cute.gemm(tiled_mma, tStS, tA[None, None, k], tSrK[None, None, k], tStS)

    @cute.jit
    def gemm_pv(self, tiled_mma, tOtO, tOrP, tOrV, accumulate):
        tiled_mma = self.fresh_pv_mma()
        for k in cutlass.range_constexpr(cute.size(tOrP, mode=[2])):
            tiled_mma.set(tcgen05.Field.ACCUMULATE, accumulate if k == 0 else True)
            cute.gemm(tiled_mma, tOtO, tOrP[None, None, k], tOrV[None, None, k], tOtO)

    @cute.jit
    def ex2(self, x):
        if cutlass.const_expr(self.ablate_mufu):
            return x * Float32(0.5)
        return cute.math.exp2(x, fastmath=True)

    def ex2_word(self, w: int, a, b):
        """Exponent word ``w`` of a key tile (``exp_f16x2``): ``poly_exp`` of every 8 words on the
        FMA / ALU pipes, the others on MUFU."""
        if self.ablate_mufu:
            return _ex2_ablate_f16x2(a, b)
        if (w * self.poly_exp) % 8 < self.poly_exp:
            return _ex2_poly_f16x2(a, b)
        return _ex2_f16x2(a, b)

    # ------------------------------------------------------------------ softmax
    @cute.jit
    def softmax(self, inst, row, tmem_ptr, qk_thr_mma, pv_thr_mma, bars, work, scales, tr, iss):
        """Softmax warpgroup of instance ``inst``; thread ``row`` owns TMEM lane / query row
        ``row`` of every unit."""
        s_full, s_empty, p_full, p_empty, sP = bars
        units, u_begin, u_end, cu_q, kv_lens, mO, part_o_ptr, part_ml_ptr, stats_ptr = work
        s_full_j = s_full + inst * self.s_bars
        s_empty_j = s_empty + inst * self.s_bars
        p_full_j = p_full + inst
        p_empty_j = p_empty + inst
        n = self.tile_n
        base_col = inst * self.inst_cols
        tStS_fake = qk_thr_mma.make_fragment_C(
            qk_thr_mma.partition_shape_C((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        )
        tStS = cute.make_tensor(tmem_ptr + self.col_s(inst), tStS_fake.layout)
        tOtO_fake = pv_thr_mma.make_fragment_C(
            pv_thr_mma.partition_shape_C((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        )
        tOtO = cute.make_tensor(tmem_ptr + self.col_o(inst), tOtO_fake.layout)
        # The row-sum accumulator (``sum_mma``; else an unused alias of O).
        tLtL = tOtO
        if cutlass.const_expr(self.sum_mma):
            sum_thr = self.fresh_sum_mma().get_slice(0)
            tLtL_fake = sum_thr.make_fragment_C(sum_thr.partition_shape_C((M_TILE, SUM_N)))
            tLtL = cute.make_tensor(tmem_ptr + self.col_sum(inst), tLtL_fake.layout)
        # S loads with the per-32-column max (tcgen05.ld.red.max; ``s_ld`` picks the form).
        if cutlass.const_expr(self.s_ld == 1):
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(
                    tcgen05.copy.Repetition(64), redOp=tcgen05.TmemLoadRedOp.MAX
                ),
                Float32,
            )
        elif cutlass.const_expr(self.s_ld == 2):
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(64)), Float32
            )
        elif cutlass.const_expr(self.s_ld == 3):
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32
            )
        else:
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(
                    tcgen05.copy.Repetition(32), redOp=tcgen05.TmemLoadRedOp.MAX
                ),
                Float32,
            )
        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tStS)
        thr_tmem_load = tiled_tmem_load.get_slice(row)
        tTMEM_LOADtS = thr_tmem_load.partition_S(tStS)
        cS = cute.make_identity_tensor((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        tScS = qk_thr_mma.partition_C(cS)
        tTMEM_LOADcS = thr_tmem_load.partition_D(tScS)
        # P (E4M3, tile_n / 4 columns) over the start of S.
        p_cols = n // 4
        tStS_P = cute.make_tensor(
            tmem_ptr + self.col_p(inst),
            cute.composition(tStS.layout, cute.make_layout((M_TILE, p_cols))),
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(p_cols)), Float32
        )
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tStS_P)
        thr_tmem_store = tiled_tmem_store.get_slice(row)
        tTMEM_STOREtP = thr_tmem_store.partition_D(tStS_P)
        tScS_P = cute.make_tensor(
            tScS.iterator, cute.composition(tScS.layout, cute.make_layout((M_TILE, p_cols)))
        )
        tTMEM_STOREcP = thr_tmem_store.partition_S(tScS_P)
        if cutlass.const_expr(self.p_store_split > 1):
            # P stored in ``p_store_split`` pieces of ``p_cols / p_store_split`` columns each.
            pc = p_cols // self.p_store_split
            tStS_Pq = cute.make_tensor(
                tmem_ptr + self.col_p(inst),
                cute.composition(tStS.layout, cute.make_layout((M_TILE, pc))),
            )
            tiled_tmem_store = tcgen05.make_tmem_copy(
                cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(pc)), Float32),
                tStS_Pq,
            )
            thr_tmem_store = tiled_tmem_store.get_slice(row)
            tTMEM_STOREtP = thr_tmem_store.partition_D(tStS_Pq)
            tTMEM_STOREcP = thr_tmem_store.partition_S(
                cute.make_tensor(
                    tScS.iterator, cute.composition(tScS.layout, cute.make_layout((M_TILE, pc)))
                )
            )
        n_chunks = cute.size(tTMEM_LOADtS, mode=[1])

        scale = scales[0][0]
        scale_out = scales[1][0]
        # Lazy rescale threshold in raw score units (``lazy_tau`` / scale).
        tau_raw = Float32(0.0)
        if cutlass.const_expr(self.lazy_tau > 0.0):
            tau_raw = Float32(self.lazy_tau) / scale
        # ``lean_step``: the exponent offset's negated scale, once per warp.
        nscale = Float32(0.0) - scale
        trace, step_base, bidx = tr
        # S tiles of this CTA's earlier units (the MMA warp counts the same); P.V completions
        # waited so far (parity).
        n0 = Int32(0)
        pe_ph = Int32(0)
        # Self-issue state (the issuing warp walks the Q and K / V rings like the MMA warp).
        (qk_tiled_mma, pv_tiled_mma, tSrQ, tSrK, tOrV, p_tmem_layout_staged,
         q_full, q_empty, kv_full, kv_empty, is_issuer) = iss  # fmt: skip
        tP_i = None
        if cutlass.const_expr(self.self_issue):
            tP_fake = cute.make_tensor(tmem_ptr, p_tmem_layout_staged.outer)
            tOrP_fake = pv_thr_mma.make_fragment_A(tP_fake)[None, None, None, 0]
            tP_i = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + base_col, dtype=tOrP_fake.dtype), tOrP_fake.layout
            )
        q_base = Int32(0)
        q_ph = Int32(0)
        kv_idx = Int32(0)
        kv_ph = Int32(0)
        for u in cutlass.range(u_begin, u_end, 1, unroll=1):
            rec = (bidx == 0) & (u == u_begin) & (row == 0)
            if cutlass.const_expr(self.trace):
                if row == 0:
                    trace[u * TRACE_FIELDS + 8 + inst] = cute.arch.globaltimer()
            b = units[u * UNIT_FIELDS + 0]
            m = units[u * UNIT_FIELDS + 1]
            hg = units[u * UNIT_FIELDS + 2]
            t0 = units[u * UNIT_FIELDS + 3]
            t1 = units[u * UNIT_FIELDS + 4]
            mode = units[u * UNIT_FIELDS + 5]
            slot = units[u * UNIT_FIELDS + 6]
            q0 = cu_q[b]
            q_len = cu_q[b + 1] - q0
            kv_len = kv_lens[b]
            off = kv_len - q_len
            r_req = m * M_TILE + row
            # Row r keeps keys k <= min(off + r, kv_len - 1); tiles from first_masked on need it.
            key_limit = cutlass.min(off + r_req, kv_len - 1)
            first_masked = (off + m * M_TILE + 1) // n
            t_mid = cutlass.max(t0, cutlass.min(t1, first_masked))
            key_low = Int32(0)
            t_a = t0
            if cutlass.const_expr(self.window > 0):
                # Row r keeps keys k >= off + r - window + 1; tiles below t_lof need that limit.
                key_low = cutlass.min(off + r_req - self.window + 1, key_limit)
                t_lof = (cutlass.max(off + m * M_TILE + M_TILE - self.window, 0) + n - 1) // n
                t_a = cutlass.max(t0, cutlass.min(t_mid, t_lof))
            row_max = -Float32.inf
            row_sum = Float32(0.0)
            if cutlass.const_expr(self.self_issue):
                if is_issuer:
                    # Prologue: S(t0) of this instance (P.V of the previous unit was issued
                    # before by this thread, so it has read its P before this QK writes S).
                    cute.arch.mbarrier_wait(q_full + q_base + inst, q_ph)
                    cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                    k_slot = kv_idx
                    kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                    _tc_fence_after_sync()
                    self.gemm_qk(qk_tiled_mma, tStS, tSrQ[None, None, None, q_base + inst],
                                 tSrK[None, None, None, k_slot])  # fmt: skip
                    self.commit(s_full_j)
                    self.commit(kv_empty + k_slot)
            istate = (qk_tiled_mma, pv_tiled_mma, tSrQ, tSrK, tOrV, tP_i, tOtO, tStS, q_base,
                   kv_full, kv_empty, is_issuer)  # fmt: skip
            if cutlass.const_expr(self.diag_first):
                # Step k takes key tile t1 - 1 - k: the causal-diagonal tiles [t_mid, t1) first,
                # then the unmasked ones, then the window's low-edge tiles [t0, t_a).
                for k in cutlass.range(0, t1 - t_mid, 1, unroll=1):
                    t = t1 - 1 - k
                    row_max, row_sum, pe_ph, kv_idx, kv_ph = self.softmax_step(
                        True, k == 0, t, key_limit, key_low, row_max, row_sum, n0 + k, pe_ph, scale,
                        (s_full_j, s_empty_j, p_full_j, p_empty_j),
                        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store, tTMEM_STOREtP,
                         tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP, tLtL),
                        (trace, step_base, rec, k, inst),
                        (istate, kv_idx, kv_ph, t > t0, k > 0),
                        tau_raw,
                        nscale,
                    )  # fmt: skip
                for k in cutlass.range(t1 - t_mid, t1 - t_a, 1, unroll=1):
                    t = t1 - 1 - k
                    row_max, row_sum, pe_ph, kv_idx, kv_ph = self.softmax_step(
                        False, k == 0, t, key_limit, key_low, row_max, row_sum, n0 + k, pe_ph, scale,
                        (s_full_j, s_empty_j, p_full_j, p_empty_j),
                        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store, tTMEM_STOREtP,
                         tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP, tLtL),
                        (trace, step_base, rec, k, inst),
                        (istate, kv_idx, kv_ph, t > t0, k > 0),
                        tau_raw,
                        nscale,
                    )  # fmt: skip
                for k in cutlass.range(t1 - t_a, t1 - t0, 1, unroll=1):
                    t = t1 - 1 - k
                    row_max, row_sum, pe_ph, kv_idx, kv_ph = self.softmax_step(
                        True, k == 0, t, key_limit, key_low, row_max, row_sum, n0 + k, pe_ph, scale,
                        (s_full_j, s_empty_j, p_full_j, p_empty_j),
                        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store, tTMEM_STOREtP,
                         tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP, tLtL),
                        (trace, step_base, rec, k, inst),
                        (istate, kv_idx, kv_ph, t > t0, k > 0),
                        tau_raw,
                        nscale,
                    )  # fmt: skip
            else:
                if cutlass.const_expr(self.window > 0):
                    for t in cutlass.range(t0, t_a, 1, unroll=1):
                        row_max, row_sum, pe_ph, kv_idx, kv_ph = self.softmax_step(
                            True, t == t0, t, key_limit, key_low, row_max, row_sum, n0 + t - t0,
                            pe_ph, scale,
                            (s_full_j, s_empty_j, p_full_j, p_empty_j),
                            (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store,
                             tTMEM_STOREtP, tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP, tLtL),
                            (trace, step_base, rec, t - t0, inst),
                            (istate, kv_idx, kv_ph, t + 1 < t1, t > t0),
                            tau_raw,
                            nscale,
                        )  # fmt: skip
                for t in cutlass.range(t_a, t_mid, 1, unroll=1):
                    row_max, row_sum, pe_ph, kv_idx, kv_ph = self.softmax_step(
                        False, t == t0, t, key_limit, key_low, row_max, row_sum, n0 + t - t0, pe_ph,
                        scale,
                        (s_full_j, s_empty_j, p_full_j, p_empty_j),
                        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store,
                         tTMEM_STOREtP, tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP, tLtL),
                        (trace, step_base, rec, t - t0, inst),
                        (istate, kv_idx, kv_ph, t + 1 < t1, t > t0),
                        tau_raw,
                        nscale,
                    )  # fmt: skip
                if cutlass.const_expr(self.trace):
                    if row == 0:
                        trace[u * TRACE_FIELDS + 12 + inst] = cute.arch.globaltimer()
                for t in cutlass.range(t_mid, t1, 1, unroll=1):
                    row_max, row_sum, pe_ph, kv_idx, kv_ph = self.softmax_step(
                        True, t == t0, t, key_limit, key_low, row_max, row_sum, n0 + t - t0, pe_ph,
                        scale,
                        (s_full_j, s_empty_j, p_full_j, p_empty_j),
                        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store,
                         tTMEM_STOREtP, tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP, tLtL),
                        (trace, step_base, rec, t - t0, inst),
                        (istate, kv_idx, kv_ph, t + 1 < t1, t > t0),
                        tau_raw,
                        nscale,
                    )  # fmt: skip
                if cutlass.const_expr(self.trace):
                    if row == 0:
                        trace[u * TRACE_FIELDS + 16 + inst] = cute.arch.globaltimer()
            if cutlass.const_expr(self.self_issue):
                if is_issuer:
                    # The unit's last QK has been issued: release this instance's Q slot.
                    self.commit(q_empty + q_base + inst)
                q_base += self.ni
                if q_base == self.q_stage:
                    q_base = Int32(0)
                    q_ph ^= 1
            if cutlass.const_expr(self.p_defer):
                # The unit's last P_j: complete, then publish.
                cute.arch.fence_view_async_tmem_store()
                cute.arch.mbarrier_arrive(p_full_j)
            # Drain: the unit's last P.V of this instance has completed.
            cute.arch.mbarrier_wait(p_empty_j, pe_ph)
            pe_ph ^= 1
            n0 += t1 - t0
            head = hg * self.ni + inst
            r_local = row
            row_ok = m * M_TILE + r_local < q_len
            if cutlass.const_expr(self.sum_mma):
                row_sum = self.load_sum(tLtL, row)
            inv = Float32(0.0)
            if row_sum > Float32(0.0):
                inv = Float32(1.0) / row_sum
            if mode == 0:
                o_row = mO.iterator + ((q0 + m * M_TILE + r_local) * self.num_heads + head) * D
                self.store_o(pv_thr_mma, tOtO, o_row, scale_out * inv, row_ok, row)
                if cutlass.const_expr(self.write_stats):
                    if row_ok:
                        st = cute.make_tensor(
                            stats_ptr + ((q0 + m * M_TILE + r_local) * self.num_heads + head) * 2,
                            cute.make_layout(2),
                        )
                        st[0] = row_max * scale * Float32(math.log(2.0))
                        st[1] = row_sum * Float32(2.0**-P_PRESCALE_LOG2)
            else:
                prow = (slot * self.ni + inst) * M_TILE + r_local
                self.store_partial(pv_thr_mma, tOtO, part_o_ptr + prow * D, scale_out * inv, row)
                ml = cute.make_tensor(part_ml_ptr + prow * 2, cute.make_layout(2))
                ml[0] = row_max * scale
                ml[1] = row_sum
            if cutlass.const_expr(self.trace):
                if row == 0:
                    trace[u * TRACE_FIELDS + 20 + inst] = cute.arch.globaltimer()

    @cute.jit
    def softmax_step(
        self,
        masked: cutlass.Constexpr,
        is_first,
        t,
        key_limit,
        key_low,
        row_max,
        row_sum,
        n_step,
        pe_ph,
        scale,
        bars,
        atoms,
        tr,
        isx,
        tau_raw,
        nscale=None,
    ):
        s_full_j, s_empty_j, p_full_j, p_empty_j = bars
        istate, kv_idx, kv_ph, has_next, acc_pv = isx
        trace, step_base, rec, step, inst = tr
        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store, tTMEM_STOREtP,
         tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP, tLtL) = atoms  # fmt: skip
        n = self.tile_n
        sb = n_step % self.s_stages
        cute.arch.mbarrier_wait(s_full_j + sb, (n_step // self.s_stages) & 1)
        if cutlass.const_expr(self.trace):
            if rec & (step < TRACE_STEPS):
                trace[step_base + inst * TRACE_STEPS + step] = cute.arch.clock64()
        # ``diag_dup``: the step's S load and softmax arithmetic run twice per barrier round
        # (the barrier traffic of a 128-key step at the 64-key step's work per tile x 2).
        rPs_reps = []
        moved_any = False
        for rep in cutlass.range_constexpr(2 if self.diag_dup else 1):
            rS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, Float32)
            rMax = cute.make_rmem_tensor(cute.make_layout((1, n_chunks)), Float32)
            tS = cute.make_tensor(tTMEM_LOADtS.iterator + sb * n, tTMEM_LOADtS.layout)
            if cutlass.const_expr(self.diag_skip & 4):
                rS.fill(0.0)
                rMax.fill(0.0)
            elif cutlass.const_expr(self.s_ld >= 2):
                for c in cutlass.range_constexpr(n_chunks):
                    cute.copy(tiled_tmem_load, tS[None, c, 0, 0], rS[None, c, 0, 0])
                cute.arch.fence_view_async_tmem_load()
                rMax[0] = rS.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
                for c in cutlass.range_constexpr(1, n_chunks):
                    rMax[c] = rMax[0]
            else:
                for c in cutlass.range_constexpr(n_chunks):
                    cute.copy_atom_call(
                        tiled_tmem_load, tS[None, c, 0, 0], (rS[None, c, 0, 0], rMax[None, c])
                    )
                cute.arch.fence_view_async_tmem_load()
            if cutlass.const_expr(rep == 0):
                if cutlass.const_expr(not self.self_issue):
                    cute.arch.mbarrier_arrive(s_empty_j + sb)
                if cutlass.const_expr(self.p_defer):
                    if cutlass.const_expr(self.lean_step):
                        # No P store is outstanding on a unit's first step: the wait is then a no-op.
                        cute.arch.fence_view_async_tmem_store()
                        if not is_first:
                            cute.arch.mbarrier_arrive(p_full_j)
                    else:
                        if not is_first:
                            # P_j(t - 1), stored at the end of the previous step: complete, then publish.
                            cute.arch.fence_view_async_tmem_store()
                            cute.arch.mbarrier_arrive(p_full_j)
                if cutlass.const_expr(self.trace):
                    if rec & (step < TRACE_STEPS):
                        trace[step_base + (16 + inst) * TRACE_STEPS + step] = cute.arch.clock64()
            tile_max = -Float32.inf
            if cutlass.const_expr(masked):
                # Register i of a 32x32b TMEM load holds column i of this thread's row.
                lim = key_limit - t * n
                for i in cutlass.range_constexpr(cute.size(rS)):
                    rS[i] = cutlass.select_(lim < i, -Float32.inf, rS[i])
                if cutlass.const_expr(self.window > 0):
                    lo = key_low - t * n
                    for i in cutlass.range_constexpr(cute.size(rS)):
                        rS[i] = cutlass.select_(i < lo, -Float32.inf, rS[i])
                tile_max = rS.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
            else:
                tile_max = rMax.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
            old_max = row_max
            new_max = cute.arch.fmax(tile_max, row_max)
            if cutlass.const_expr(self.lazy_tau > 0.0):
                # Keep the reference unless the tile raises it by more than tau (row_max -inf: any
                # finite tile max moves it).
                new_max = cutlass.select_(new_max > row_max + tau_raw, new_max, row_max)
            m_use = new_max
            if cutlass.const_expr(self.lean_step and not masked):
                # Every key of the tile is valid: its maximum, and so new_max, is finite.
                pass
            elif cutlass.const_expr(self.window > 0):
                # A row with no key yet keeps max -inf; its P is taken against 0 (every P is 0).
                m_use = cutlass.select_(new_max == -Float32.inf, Float32(0.0), new_max)
            else:
                if new_max == -Float32.inf:
                    new_max = Float32(0.0)
                m_use = new_max
            acc_log2 = scale * (old_max - m_use)
            neg = Float32(0.0)
            if cutlass.const_expr(self.lean_step):
                neg = m_use * nscale + Float32(P_PRESCALE_LOG2)
            else:
                neg = (Float32(0.0) - m_use) * scale + Float32(P_PRESCALE_LOG2)
            late_corr = self.lean_step and self.lazy_tau > 0.0 and self.sum_mma
            corr = Float32(1.0)
            moved = False
            if cutlass.const_expr(self.lazy_tau > 0.0):
                # Some row of this warp moved its reference: only then the rescale factor and the
                # O rescale (warp-uniform branch).
                moved = cute.arch.vote_ballot_sync(old_max != new_max) != 0
                if cutlass.const_expr(not late_corr):
                    if moved:
                        corr = cute.math.exp2(acc_log2, fastmath=True)
            n_pieces = self.p_store_split
            rPs = [cute.make_rmem_tensor(tTMEM_STOREcP.shape, Float32) for _ in range(n_pieces)]
            rPs_i32 = [cute.recast_tensor(x, Int32) for x in rPs]
            rP = rPs[0]
            rPs_reps.append(rPs)
            words_per_piece = (n // 4) // n_pieces
            if cutlass.const_expr(self.turn_groups > 0):
                self.turn_wait(inst // (self.ni // self.turn_groups))
            new_sum = Float32(0.0)
            if cutlass.const_expr(self.exp_f16x2):
                words = []
                for i in cutlass.range_constexpr(0, cute.size(rS), 4):
                    a0, a1 = cute.arch.fma_packed_f32x2(
                        (rS[i], rS[i + 1]), (scale, scale), (neg, neg)
                    )
                    a2, a3 = cute.arch.fma_packed_f32x2(
                        (rS[i + 2], rS[i + 3]), (scale, scale), (neg, neg)
                    )
                    w = i // 2
                    if cutlass.const_expr(self.ablate_softmax):
                        rPs_i32[(i // 4) // words_per_piece][(i // 4) % words_per_piece] = (
                            cutlass.select_(a0 > a3, Int32(0x30303031), Int32(0x30303030))
                        )
                    else:
                        e01 = self.ex2_word(w, a0, a1)
                        e23 = self.ex2_word(w + 1, a2, a3)
                        rPs_i32[(i // 4) // words_per_piece][(i // 4) % words_per_piece] = (
                            _cvt_f16x2x2_to_e4m3x4(e01, e23)
                        )
                        words.append(e01)
                        words.append(e23)
                # The tile's sum: a pairwise fp16x2 tree, then the two halves in fp32 (``sum_mma``:
                # on the tensor core, nothing here).
                if cutlass.const_expr(self.sum_mma):
                    new_sum = row_sum
                elif cutlass.const_expr(self.ablate_sum):
                    new_sum = row_sum * corr + Float32(1.0)
                elif cutlass.const_expr(self.lazy_tau > 0.0):
                    new_sum = row_sum * corr + _f16x2_sum_f32(_hadd2_tree(words))
                else:
                    new_sum = row_sum * cute.math.exp2(acc_log2, fastmath=True) + _f16x2_sum_f32(
                        _hadd2_tree(words)
                    )
            else:
                half = Float32(0.0)
                if cutlass.const_expr(self.lazy_tau > 0.0):
                    half = corr * Float32(0.5)
                else:
                    half = cute.math.exp2(acc_log2, fastmath=True) * Float32(0.5)
                sum2 = (row_sum * half, row_sum * half)
                for i in cutlass.range_constexpr(0, cute.size(rS), 4):
                    a0, a1 = cute.arch.fma_packed_f32x2(
                        (rS[i], rS[i + 1]), (scale, scale), (neg, neg)
                    )
                    a2, a3 = cute.arch.fma_packed_f32x2(
                        (rS[i + 2], rS[i + 3]), (scale, scale), (neg, neg)
                    )
                    e0 = self.ex2(a0)
                    e1 = self.ex2(a1)
                    e2 = self.ex2(a2)
                    e3 = self.ex2(a3)
                    sum2 = cute.arch.add_packed_f32x2(sum2, (e0, e1))
                    sum2 = cute.arch.add_packed_f32x2(sum2, (e2, e3))
                    rPs_i32[(i // 4) // words_per_piece][(i // 4) % words_per_piece] = (
                        _cvt_f32x4_to_e4m3x4(e0, e1, e2, e3)
                    )
                new_sum = sum2[0] + sum2[1]
            if cutlass.const_expr(self.turn_groups > 0):
                g = inst // (self.ni // self.turn_groups)
                self.turn_arrive((g + 1) % self.turn_groups)
            if cutlass.const_expr(self.diag_dup):
                moved_any = moved if rep == 0 else (moved_any | moved)
                row_max = new_max
        if cutlass.const_expr(self.diag_dup):
            moved = moved_any
        if not is_first:
            # P.V of the previous step has completed: O is stable until this step's P arrives.
            cute.arch.mbarrier_wait(p_empty_j, pe_ph)
            pe_ph ^= 1
            if cutlass.const_expr(self.lazy_tau > 0.0):
                if moved:
                    if cutlass.const_expr(late_corr):
                        corr = cute.math.exp2(scale * (old_max - m_use), fastmath=True)
                    self.rescale_o(pv_thr_mma, tOtO, corr, row)
                    if cutlass.const_expr(self.sum_mma):
                        self.rescale_sum(tLtL, corr, row)
            elif cutlass.const_expr(not self.ablate_rescale):
                if cute.arch.vote_ballot_sync(old_max != new_max) != 0:
                    self.rescale_o(pv_thr_mma, tOtO, cute.math.exp2(acc_log2, fastmath=True), row)
        if cutlass.const_expr(self.p_smem):
            self.store_p_smem(sP, rP, inst, row)
        else:
            if cutlass.const_expr(not self.diag_skip & 8):
                for rp in cutlass.range_constexpr(len(rPs_reps)):
                    for q in cutlass.range_constexpr(n_pieces):
                        tP = cute.make_tensor(
                            tTMEM_STOREtP.iterator + sb * n + q * words_per_piece,
                            tTMEM_STOREtP.layout,
                        )
                        cute.copy(tiled_tmem_store, rPs_reps[rp][q], tP)
                if cutlass.const_expr(not self.p_defer):
                    cute.arch.fence_view_async_tmem_store()
        if cutlass.const_expr(self.self_issue):
            (qk_tiled_mma, pv_tiled_mma, tSrQ, tSrK, tOrV, tP_i, tOtO_i, tStS_m, q_base,
             kv_full, kv_empty, is_issuer) = istate  # fmt: skip
            # Every thread of the warpgroup has stored its P row and read S / O.
            cute.arch.barrier(barrier_id=3 + inst, number_of_threads=128)
            if is_issuer:
                _tc_fence_after_sync()
                cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                v_slot = kv_idx
                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                k_slot = kv_idx
                if has_next:
                    cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                    kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                self.gemm_pv(pv_tiled_mma, tOtO_i, tP_i, tOrV[None, None, None, v_slot],
                             acc_pv)  # fmt: skip
                self.commit(p_empty_j)
                self.commit(kv_empty + v_slot)
                if has_next:
                    self.gemm_qk(qk_tiled_mma, tStS_m, tSrQ[None, None, None, q_base + inst],
                                 tSrK[None, None, None, k_slot])  # fmt: skip
                    self.commit(s_full_j + sb)
                    self.commit(kv_empty + k_slot)
        elif cutlass.const_expr(not self.p_defer):
            cute.arch.mbarrier_arrive(p_full_j)
        if cutlass.const_expr(self.trace):
            if rec & (step < TRACE_STEPS):
                trace[step_base + (4 + inst) * TRACE_STEPS + step] = cute.arch.clock64()
        return new_max, new_sum, pe_ph, kv_idx, kv_ph

    @cute.jit
    def rescale_o(self, thr_mma, tOtO, scale, row):
        """O *= scale for this thread's row (16 columns at a time through registers)."""
        corr = 16
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        st_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        tiled_st = tcgen05.make_tmem_copy(st_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        thr_st = tiled_st.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        tSTtO = thr_st.partition_D(tOtO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            cute.copy(tiled_st, r, cute.make_tensor(tSTtO.iterator + i * corr, tSTtO.layout))

    def sum_view(self, tLtL):
        """(rows, 1) views of column 0 of a row-sum accumulator (TMEM) and of its coordinates
        (``sum_mma``)."""
        sum_thr = self.fresh_sum_mma().get_slice(0)
        tLcL = sum_thr.partition_C(cute.make_identity_tensor((M_TILE, SUM_N)))
        one = cute.make_layout((M_TILE, 1))
        tL = cute.make_tensor(tLtL.iterator, cute.composition(tLtL.layout, one))
        tLc = cute.make_tensor(tLcL.iterator, cute.composition(tLcL.layout, one))
        return tL, tLc

    @cute.jit
    def load_sum(self, tLtL, row):
        """Column 0 of the row-sum accumulator for this thread's row (waits for the load)."""
        ld_atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(1)), Float32)
        tL, tLc = self.sum_view(tLtL)
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tL)
        thr_ld = tiled_ld.get_slice(row)
        r = cute.make_rmem_tensor(thr_ld.partition_D(tLc).shape, Float32)
        cute.copy(tiled_ld, thr_ld.partition_S(tL), r)
        cute.arch.fence_view_async_tmem_load()
        return r[0]

    @cute.jit
    def rescale_sum(self, tLtL, scale, row):
        """Column 0 of the row-sum accumulator *= scale for this thread's row."""
        v = self.load_sum(tLtL, row) * scale
        st_atom = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(1)), Float32)
        tL, tLc = self.sum_view(tLtL)
        tiled_st = tcgen05.make_tmem_copy(st_atom, tL)
        thr_st = tiled_st.get_slice(row)
        r = cute.make_rmem_tensor(thr_st.partition_S(tLc).shape, Float32)
        r[0] = v
        cute.copy(tiled_st, r, thr_st.partition_D(tL))

    @cute.jit
    def store_o(self, thr_mma, tOtO, dst_ptr, scale, row_ok, row):
        """O * scale to BF16 into this thread's 64-element output row at ``dst_ptr`` (16 columns
        per TMEM load, 32-byte row pieces)."""
        corr = 16
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            rb = cute.make_rmem_tensor(cute.make_layout(corr), BF16)
            rb.store(r.load().to(BF16))
            if row_ok:
                # A row starts at a multiple of 64 elements (128 B), a piece at 32 B.
                dst = cute.make_tensor((dst_ptr + i * corr).align(32), cute.make_layout(corr))
                cute.autovec_copy(rb, dst)
        # Every O read of this unit is complete before this thread's next P commit.
        cute.arch.fence_view_async_tmem_load()

    @cute.jit
    def store_partial(self, thr_mma, tOtO, dst_ptr, scale, row):
        """O * scale in fp32 to this thread's 64-float workspace row at ``dst_ptr``."""
        corr = 16
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            dst = cute.make_tensor(dst_ptr + i * corr, cute.make_layout(r.shape))
            cute.autovec_copy(r, dst)
        cute.arch.fence_view_async_tmem_load()
