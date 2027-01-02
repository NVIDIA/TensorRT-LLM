# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Self-sampling GVR top-K decode kernels (CuTe DSL, Blackwell sm_100a).

The per-row (varlen) launches compile the bitmap emit in at every envelope; the host side is
:mod:`gvr_topk_decode_host`.

Sample-calibrated threshold ladders for exact single-pass top-K: the kernel
derives its selection threshold from an in-kernel sample of the row itself
(one sample histogram yields a bracketed ladder of candidate thresholds,
resolved and harvested in a single streaming pass); exactness is guaranteed
by count-crossing invariants, never by the estimate; the temporal hint
(pre_idx) survives only as a degenerate-case anchor.

Four kernel families -- sampling-ladder slab/streaming (main),
register-resident (reg), cluster streaming (clus), clustered
register-resident (regclus). The shared units and the main family are
here; reg, clus and regclus each live in ``gvr_topk_decode_<family>.py``
and are re-exported here. Collision symbols carry a ``__<family>`` suffix.

Every family is deterministic (``fused_k`` = the top-K on the main kernel; ``det=True`` on the clus
constructor): the selected set is {score > tau} plus the smallest indices among {score == tau} and the
output order is a fixed function of the input per route (register families: slot order; main R=1
and clus: per-warp staging segments in program order; SPLIT merge CTA: bitmap / bitonic
canonicalizer).
"""

import operator
import sys
from typing import Any

import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cmath
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import arith as mlir_arith
from cutlass._mlir.dialects import llvm, nvvm
from cutlass._mlir.dialects import llvm as mlir_llvm
from cutlass._mlir.dialects import math as mlir_math
from cutlass.cute import runtime as _crt
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims
from cutlass.utils.smem_allocator import SmemAllocator

# `C.` references throughout resolve against this module itself.
C = sys.modules[__name__]

# EARLY RELEASE (enable_early_release): varlen launches with the paged-pool remap epilogue release their
# dependent grid right after their own grid-dependency wait. Their consumer (the sparse MLA, which reads the pool rows
# only after its own wait) then becomes resident and runs its prologue on the SMs the SPLIT parts free while the merge
# CTAs finish.
_EARLY_RELEASE = False


def enable_early_release() -> None:
    """Turn on EARLY RELEASE for this process's varlen remap launches (call before warmup and CUDA
    graph capture). Only for launches whose dependent reads their output after its grid-dependency wait."""
    global _EARLY_RELEASE
    _EARLY_RELEASE = True


# ROW SPLIT (GvrMainKernel psplit): rows per lane of the in-kernel (row, part) map (launch rows <= 32 * PS_RMAX),
# parts per row cap, and the workspace layout: one u32 arrival counter per row in [0, PS_CNT_BYTES), then one
# part slot per CTA (GvrMainKernel.ps_slot_bytes each).
PS_RMAX = 8
PS_PMAX = 64
PS_CNT_BYTES = 2048


@cute.jit
def paged_pool_index(tok, block_table, req, block_size, max_blocks, stride_factor, layer_term):
    """convertReqIndexToGlobal of one local index: -1 for tok < 0, a block past the table or a padded (< 0) table
    entry, else block_table[req, tok // block_size] * stride_factor + tok % block_size + layer_term."""
    glob = cutlass.Int32(-1)
    if tok >= cutlass.Int32(0):
        blk_id = tok // block_size
        if blk_id < max_blocks:
            base = block_table[req, blk_id]
            if base >= cutlass.Int32(0):
                glob = base * stride_factor + (tok - blk_id * block_size) + layer_term
    return glob


@cute.jit
def fused_canonical_store(staging, output, tid, blk: cutlass.Constexpr, fk: cutlass.Constexpr):
    active = min(fk, blk, 512)
    items = fk // active
    log_k = fk.bit_length() - 1  # Python int: hoisted out of the dynamic region below
    cute.arch.barrier()
    if tid < cutlass.Int32(active):
        keys = cute.make_rmem_tensor((items,), cutlass.Uint32)
        next_keys = cute.make_rmem_tensor((items,), cutlass.Uint32)
        for item in cutlass.range_constexpr(items):
            keys[item] = cutlass.Uint32(staging[tid + cutlass.Int32(item * active)])
        for level in cutlass.range_constexpr(log_k):
            for step in cutlass.range_constexpr(level + 1):
                distance = 1 << (level - step)
                size = 1 << (level + 1)
                if cutlass.const_expr(distance >= 32 and distance < active):
                    for item in cutlass.range_constexpr(items):
                        staging[tid + cutlass.Int32(item * active)] = cutlass.Int32(keys[item])
                    prims.barrier_cta_sync(1, thread_count=active)
                for item in cutlass.range_constexpr(items):
                    index = tid + cutlass.Int32(item * active)
                    other = cutlass.Uint32(0)
                    if cutlass.const_expr(distance < 32):
                        other = cutlass.Uint32(
                            cute.arch.shuffle_sync(
                                keys[item], (tid & cutlass.Int32(31)) ^ cutlass.Int32(distance)
                            )
                        )
                    elif cutlass.const_expr(distance < active):
                        other = cutlass.Uint32(staging[index ^ cutlass.Int32(distance)])
                    else:
                        other = keys[item ^ (distance // active)]
                    lower = (index & cutlass.Int32(distance)) == cutlass.Int32(0)
                    ascending = (index & cutlass.Int32(size)) == cutlass.Int32(0)
                    value = keys[item]
                    if lower == ascending:
                        if cutlass.Uint32(other) < cutlass.Uint32(value):
                            value = other
                    else:
                        if cutlass.Uint32(other) > cutlass.Uint32(value):
                            value = other
                    next_keys[item] = value
                if cutlass.const_expr(distance >= 32 and distance < active):
                    prims.barrier_cta_sync(1, thread_count=active)
                for item in cutlass.range_constexpr(items):
                    keys[item] = next_keys[item]
        for item in cutlass.range_constexpr(items):
            output[tid + cutlass.Int32(item * active)] = cutlass.Int32(keys[item])
    cute.arch.barrier()


"""Device-helper library shared by the main / reg / clus / regclus families.

Conventions
-----------
* Crossing-scan helpers write their scalar outputs into an Int32 smem tensor
  `s_res` using the slot map RES_B=0, RES_M=1, RES_ABOVE=2, RES_TOT=3,
  RES_B2=4, RES_B3=5. Slots are written ONLY on a pin.
* Histograms are Int32 smem tensors: adds/scans are bit-identical mod 2^32,
  and totals stay below 2^31 by dispatch domain.
* Warp-0-only helpers (find_cross / scan_cross0 / merge_scan0) contain NO
  barrier; scan_cross and scan_cross_w contain EXACTLY ONE internal barrier;
  gather_hint contains EXACTLY TWO. Do not add or drop any.
* All warp collectives use the full mask FULLM = 0xffffffff.
"""
MAXC = 160  # multi-CTA SPLIT row cap
GCAP = 16384  # per-row slab capacity in int2
QUADC_CLUS = 288  # clus + gvr_main gate
IDXB = 22  # packed candidate index bits
IDXM = (1 << IDXB) - 1
GVR_WS_OFF_OFF = MAXC * 8  # workspace g_off byte offset
GVR_WS_BUF_OFF = 2048  # workspace g_buf byte offset
SENT_LO = -3.0e38
SENT_HI = 3.0e38
RES_B = 0
RES_M = 1
RES_ABOVE = 2
RES_TOT = 3
RES_B2 = 4
RES_B3 = 5


@cute.jit
def fused_canonical_store_wide(staging, output, tid, blk: cutlass.Constexpr, fk: cutlass.Constexpr):
    active = min(fk, blk, 1024)  # DET WIDE SORT
    items = fk // active
    log_k = fk.bit_length() - 1  # Python int: hoisted out of the dynamic region below
    cute.arch.barrier()
    if tid < cutlass.Int32(active):
        keys = cute.make_rmem_tensor((items,), cutlass.Uint32)
        next_keys = cute.make_rmem_tensor((items,), cutlass.Uint32)
        for item in cutlass.range_constexpr(items):
            keys[item] = cutlass.Uint32(staging[tid + cutlass.Int32(item * active)])
        for level in cutlass.range_constexpr(log_k):
            for step in cutlass.range_constexpr(level + 1):
                distance = 1 << (level - step)
                size = 1 << (level + 1)
                if cutlass.const_expr(distance >= 32 and distance < active):
                    for item in cutlass.range_constexpr(items):
                        staging[tid + cutlass.Int32(item * active)] = cutlass.Int32(keys[item])
                    prims.barrier_cta_sync(1, thread_count=active)
                for item in cutlass.range_constexpr(items):
                    index = tid + cutlass.Int32(item * active)
                    other = cutlass.Uint32(0)
                    if cutlass.const_expr(distance < 32):
                        other = cutlass.Uint32(
                            cute.arch.shuffle_sync(
                                keys[item], (tid & cutlass.Int32(31)) ^ cutlass.Int32(distance)
                            )
                        )
                    elif cutlass.const_expr(distance < active):
                        other = cutlass.Uint32(staging[index ^ cutlass.Int32(distance)])
                    else:
                        other = keys[item ^ (distance // active)]
                    lower = (index & cutlass.Int32(distance)) == cutlass.Int32(0)
                    ascending = (index & cutlass.Int32(size)) == cutlass.Int32(0)
                    value = keys[item]
                    if lower == ascending:
                        if cutlass.Uint32(other) < cutlass.Uint32(value):
                            value = other
                    else:
                        if cutlass.Uint32(other) > cutlass.Uint32(value):
                            value = other
                    next_keys[item] = value
                if cutlass.const_expr(distance >= 32 and distance < active):
                    prims.barrier_cta_sync(1, thread_count=active)
                for item in cutlass.range_constexpr(items):
                    keys[item] = next_keys[item]
        for item in cutlass.range_constexpr(items):
            output[tid + cutlass.Int32(item * active)] = cutlass.Int32(keys[item])
    cute.arch.barrier()


# ===========================================================================
# ==== shared device units =====================================
# ===========================================================================
"""Device-helper library shared by the main / reg / clus / regclus families.

Conventions
-----------
* Crossing-scan helpers write their scalar outputs into an Int32 smem tensor
  `s_res` using the slot map RES_B=0, RES_M=1, RES_ABOVE=2, RES_TOT=3,
  RES_B2=4, RES_B3=5. Slots are written ONLY on a pin.
* Histograms are Int32 smem tensors: adds/scans are bit-identical mod 2^32,
  and totals stay below 2^31 by dispatch domain.
* Warp-0-only helpers (find_cross / scan_cross0 / merge_scan0) contain NO
  barrier; scan_cross and scan_cross_w contain EXACTLY ONE internal barrier;
  gather_hint contains EXACTLY TWO. Do not add or drop any.
* All warp collectives use the full mask FULLM = 0xffffffff.
"""


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
MAXC = 160  # multi-CTA SPLIT row cap
GCAP = 16384  # per-row slab capacity in int2
QUADC_CLUS = 288  # clus + gvr_main gate
IDXB = 22  # packed candidate index bits
IDXM = (1 << IDXB) - 1
GVR_WS_OFF_OFF = MAXC * 8  # workspace g_off byte offset
GVR_WS_BUF_OFF = 2048  # workspace g_buf byte offset

# degenerate-hint sentinels (exact-equality flag values)
SENT_LO = -3.0e38
SENT_HI = 3.0e38

# s_res slot map (see module docstring)
RES_B = 0
RES_M = 1
RES_ABOVE = 2
RES_TOT = 3
RES_B2 = 4
RES_B3 = 5


# ---------------------------------------------------------------------------
# float <-> u32 bitcasts
# ---------------------------------------------------------------------------
def u32_of_f32(v):
    """Raw fp32 bits as Uint32 (bit-cast, no conversion)."""
    return cutlass.Uint32(llvm.bitcast(cutlass.Uint32.mlir_type, v.ir_value()))


def i32_of_f32(v):
    return cutlass.Int32(llvm.bitcast(cutlass.Int32.mlir_type, v.ir_value()))


def f32_of_u32(u):
    """Uint32 bit pattern as Float32 (bit-cast)."""
    return cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, u.ir_value()))


def f32_of_i32(i):
    return cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, i.ir_value()))


# ---------------------------------------------------------------------------
# fkey / invkey — order-preserving float->u32 radix key.
# fkey:   u ^ (((int32)u >> 31) | 0x80000000)  [arithmetic-shift sign trick,
#         spelled 0 - (u >> 31) on Uint32]
# invkey: (K & 0x80000000) ? K ^ 0x80000000 : ~K   [exact inverse]
# Monotone over all finite floats and +-inf; min identity 0xffffffff, max 0.
# ---------------------------------------------------------------------------
def fkey_bits(u):
    """fkey on raw fp32 bits already held as Uint32."""
    neg = cutlass.Uint32(0) - (u >> cutlass.Uint32(31))  # 0 or 0xFFFFFFFF
    return u ^ (neg | cutlass.Uint32(0x80000000))


def fkey(x):
    """CUDA fkey(float). x: dynamic Float32 -> Uint32 key."""
    return fkey_bits(u32_of_f32(x))


def invkey_bits(K):
    """CUDA invkey without the final bitcast: key -> fp32 bits."""
    s = K >> cutlass.Uint32(31)  # 1 iff key top bit set
    m = (s - cutlass.Uint32(1)) | cutlass.Uint32(0x80000000)
    # s==1 -> m=0x80000000 (K^0x80000000); s==0 -> m=0xFFFFFFFF (~K)
    return K ^ m


def invkey(K):
    """CUDA invkey(uint32). K: dynamic Uint32 key -> Float32."""
    return f32_of_u32(invkey_bits(K))


# ---------------------------------------------------------------------------
# warp redux wrappers. Values passed to the u32 forms MUST be genuine
# cutlass.Uint32 — an Int32 silently lowers to redux.sync.{min,max}.s32.
# ---------------------------------------------------------------------------
def warp_min_u32(v):
    """__reduce_min_sync(FULLM, v) -> redux.sync.min.u32 (single inst)."""
    return cute.arch.warp_redux_sync(v, "min")


def warp_max_u32(v):
    """__reduce_max_sync(FULLM, v) -> redux.sync.max.u32."""
    return cute.arch.warp_redux_sync(v, "max")


def warp_add_i32(v):
    """__reduce_add_sync on Int32 (scan_cross_w two-redux stage)."""
    return cute.arch.warp_redux_sync(v, "add")


def fmin_f32(a, b):
    """fminf -> native min.f32."""
    return cute.arch.fmin(a, b)


def fmax_f32(a, b):
    """fmaxf -> max.f32."""
    return cute.arch.fmax(a, b)


# ---------------------------------------------------------------------------
# ballot / popc / clz / ffs wrappers
# ---------------------------------------------------------------------------
def ballot(pred):
    """__ballot_sync(FULLM, pred) -> Int32 mask."""
    return cute.arch.vote_ballot_sync(pred)


def popc(x):
    return cute.arch.popc(x)


def clz_i32(x):
    """__clz as Int32."""
    return cutlass.Int32(cute.arch.clz(x))


def ffs_m1(x):
    """__ffs(x) - 1 for x != 0 (bit index of lowest set bit).

    Spelled popc((x & -x) - 1). Caller must guarantee x != 0 (every use is
    inside a mask-walk loop).
    """
    return cutlass.Int32(cute.arch.popc((x & (cutlass.Int32(0) - x)) - cutlass.Int32(1)))


@cute.jit
def hi_bit_or_zero(msk):
    """CUDA `msk ? (31 - __clz(msk)) : 0`."""
    r = cutlass.Int32(0)
    if msk != cutlass.Int32(0):
        r = cutlass.Int32(31) - clz_i32(msk)
    return r


# ---------------------------------------------------------------------------
# warp shfl scans (plus the TWO-interleaved variant gvr_topk_reg needs)
# ---------------------------------------------------------------------------
@cute.jit
def _shfl_up_add(val, lane, offset: cutlass.Constexpr):
    """Inclusive-scan step: val += shfl_up(val, offset) gated lane >= offset.

    Native shfl.sync.up (mask_and_clamp=0, the __shfl_up_sync lowering):
    hardware clamps the source lane, deleting the VIMNMX+VIADD software
    clamp of the previous idx-kind spelling. Lanes < offset receive an
    undefined-but-discarded value (the gate keeps the result identical).
    """
    other = cute.arch.shuffle_sync_up(val, offset, mask_and_clamp=0)
    if lane >= cutlass.Int32(offset):
        val = val + other
    return val


@cute.jit
def _shfl_down_add(val, lane, offset: cutlass.Constexpr):
    """Suffix-scan step: val += shfl_down(val, offset) gated lane+offset < 32.

    Native shfl.sync.down (mask_and_clamp=31 = __shfl_down_sync lowering);
    hardware clamps, gate discards out-of-range lanes as before.
    """
    other = cute.arch.shuffle_sync_down(val, offset, mask_and_clamp=31)
    if lane + cutlass.Int32(offset) < cutlass.Int32(32):
        val = val + other
    return val


@cute.jit
def warp_incl_scan_add(val, lane):
    """5-step inclusive __shfl_up_sync add scan."""
    for o in [1, 2, 4, 8, 16]:
        val = _shfl_up_add(val, lane, o)
    return val


@cute.jit
def warp_incl_scan_add2(v1, v2, lane):
    """TWO interleaved inclusive shfl_up scans.

    Per step o: shfl(v1); gated add; shfl(v2); gated add — the two dependency
    chains interleave so the second scan hides under the first's shfl latency
    exactly as the CUDA dual-scan loop does.
    """
    for o in [1, 2, 4, 8, 16]:
        z1 = cute.arch.shuffle_sync_up(v1, o, mask_and_clamp=0)
        if lane >= cutlass.Int32(o):
            v1 = v1 + z1
        z2 = cute.arch.shuffle_sync_up(v2, o, mask_and_clamp=0)
        if lane >= cutlass.Int32(o):
            v2 = v2 + z2
    return v1, v2


@cute.jit
def warp_suffix_scan_add(val, lane):
    """5-step __shfl_down_sync suffix add scan."""
    for o in [1, 2, 4, 8, 16]:
        val = _shfl_down_add(val, lane, o)
    return val


# ---------------------------------------------------------------------------
# CTA-scope shared-memory atomics (return the OLD value; never sys scope)
# ---------------------------------------------------------------------------
def atomic_add_cta(ptr, val):
    """shared atomicAdd returning old value. ptr: cute Pointer

    (e.g. `s_hist.iterator + bin_idx`), val: Int32.
    """
    return cutlass.Int32(cute.arch.atomic_add(ptr, val, sem="relaxed", scope="cta"))


def atomic_min_cta(ptr, val):
    """shared atomicMin (s_kmin seeds). Unsigned iff val is Uint32."""
    return cute.arch.atomic_min(ptr, val, sem="relaxed", scope="cta")


def atomic_max_cta(ptr, val):
    """shared atomicMax (s_kmax seeds)."""
    return cute.arch.atomic_max(ptr, val, sem="relaxed", scope="cta")


def atomic_or_cta(ptr, val):
    """shared atomicOr (gvr_topk_reg bitmap path)."""
    return cute.arch.atomic_or(ptr, val, sem="relaxed", scope="cta")


# ---------------------------------------------------------------------------
# gpu-scope fences + global u64 atomicAdd (SPLIT slab protocol)
# ---------------------------------------------------------------------------
def threadfence_gpu():
    """__threadfence() == fence.acq_rel.gpu — required on BOTH the release and
    acquire sides of the slab hand-off."""
    cute.arch.fence_acq_rel_gpu()


def atomic_add_u64_gpu(ptr, val):
    """atom.global.add.u64 returning the OLD value (arrival RMW).

    ptr: cute Pointer to an Int64 gmem word; val: cutlass.Int64.
    Packed arrival word: `cutlass.Int64(1 << 32) + cutlass.Int64(myn)`.
    """
    return cutlass.Int64(cute.arch.atomic_add(ptr, val))


# ---------------------------------------------------------------------------
# saturating converts (native ctors emit cvt.rzi.{u32,s32}.f32)
# ---------------------------------------------------------------------------
def f2u_rz(v):
    """__float2uint_rz: saturating (neg/-inf -> 0, huge -> 0xffffffff, NaN -> 0).

    Dynamic values only — host constants raise OverflowError on inf.
    """
    return cutlass.Uint32(v)


def f2s_rz(v):
    """__float2int_rz: saturating (-inf -> INT_MIN, huge -> INT_MAX, NaN -> 0)."""
    return cutlass.Int32(v)


# ---------------------------------------------------------------------------
# L2 prefetch escape hatch
# ---------------------------------------------------------------------------
@dsl_user_op
def _prefetch_l2(gaddr, *, loc=None, ip=None):
    """prefetch.global.L2 [gaddr]; gaddr is a byte address (Int64)."""
    llvm.inline_asm(
        res=None,
        operands_=[gaddr.ir_value(loc=loc, ip=ip)],
        asm_string="prefetch.global.L2 [$0];",
        constraints="l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# global loads: 128-bit ldg (read-only) / plain, scalar forms, and __ldcg
# (L2-direct) vector forms for the slab consume
# ---------------------------------------------------------------------------
def g2r_atom_f32(bits: int, invariant: bool = True):
    """CopyG2ROp atom: bits=128 -> LDG.E.128[.CONSTANT], bits=32 -> scalar."""
    return cute.make_copy_atom(
        cute.nvgpu.CopyG2ROp(), cutlass.Float32, num_bits_per_copy=bits, invariant=invariant
    )


@dsl_user_op
def _ld_g_nc_v4_f32(gaddr, *, loc=None, ip=None):
    """Pinned `ld.global.nc.v4.f32` (CUDA `__ldg(const float4*)`).

    The asm boundary pins the four-scalar-f32 shape: NVVM otherwise rewrites
    adjacent 128-bit f32 copy-atom loads into v2.b64 register-pair loads,
    whose even-aligned pair constraint fragments allocation at the
    64-register wall and induces spills."""
    from cutlass._mlir import ir as _ir

    st = _ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    r = mlir_llvm.inline_asm(
        st,
        [gaddr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(mlir_llvm.extractvalue(T.f32(), r, [i], loc=loc, ip=ip)) for i in range(4)
    )


def ld_g_f32x4(copy_atom, base_addr, v_idx, frag):
    """Load float4 #v_idx (16B units) from gmem byte base into frag[0..3].

    base_addr: Int64 byte address; frag: (4,) f32 fragment. Issue ALL batch
    members before consuming any. Pinned-asm form (see _ld_g_nc_v4_f32);
    copy_atom kept for call-site compatibility.
    """
    v0, v1, v2, v3 = _ld_g_nc_v4_f32(base_addr + cutlass.Int64(v_idx) * cutlass.Int64(16))
    frag[0] = v0
    frag[1] = v1
    frag[2] = v2
    frag[3] = v3


def ldg_f32(base_addr, idx):
    """__ldg(X + idx): scalar read-only 4B gather."""
    atom = g2r_atom_f32(32, invariant=True)
    p = cute.make_ptr(
        cutlass.Float32,
        base_addr + cutlass.Int64(idx) * cutlass.Int64(4),
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    frag = cute.make_rmem_tensor((1,), cutlass.Float32)
    cute.copy(atom, cute.make_tensor(p, cute.make_layout((1,))), frag)
    return frag[0]


def ld_g_i32(base_addr, idx):
    """plain P[idx] scalar int32 load."""
    p = cute.make_ptr(
        cutlass.Int32,
        base_addr + cutlass.Int64(idx) * cutlass.Int64(4),
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    return cutlass.Int32(cute.arch.load(p, cutlass.Int32))


@dsl_user_op
def _ldcg_v2_i32(gaddr, *, loc=None, ip=None):
    """__ldcg on an int2 (8B slab word): ld.global.cg.v2.u32 -> (x, y).

    x = value bits, y = index (workspace g_buf layout).
    gaddr: Int64 byte address, 8B-aligned.
    """
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [gaddr.ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [0])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [1])),
    )


@dsl_user_op
def _ldcg_v4_i32(gaddr, *, loc=None, ip=None):
    """ld.global.cg.v4.b32 (16B L2-direct load), returns 4 Int32."""
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [gaddr.ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(cutlass.Int32(llvm.extractvalue(T.i32(), ret, [i])) for i in range(4))


# ---------------------------------------------------------------------------
# 128-bit shared-memory ld/st (copy-atom spelling) + ulonglong2 read
# ---------------------------------------------------------------------------
def smem_atom_i32_128():
    """CopyUniversalOp atom for ld/st.shared.v4.b32 on Int32 smem."""
    return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128)


def _smem_v4_tensor(base_addr, byte_off):
    """4-elt Int32 smem tensor at 16B-aligned base_addr+byte_off (Int32 addr)."""
    p = cute.make_ptr(cutlass.Int32, base_addr + byte_off, cute.AddressSpace.smem, assumed_align=16)
    return cute.make_tensor(p, cute.make_layout((4,)))


def lds128_i32(copy_atom, base_addr, byte_off, frag):
    """ld.shared.v4.b32 -> frag(4, Int32)."""
    cute.copy(copy_atom, _smem_v4_tensor(base_addr, byte_off), frag)


def sts128_i32(copy_atom, frag, base_addr, byte_off):
    """st.shared.v4.b32 <- frag(4, Int32)."""
    cute.copy(copy_atom, frag, _smem_v4_tensor(base_addr, byte_off))


@dsl_user_op
def _lds_v2_u64(saddr, *, loc=None, ip=None):
    """ulonglong2 16B smem read (quad-rank path): (lo, hi)."""
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i64(), T.i64()]),
        [saddr.ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.u64 {$0, $1}, [$2];",
        "=l,=l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint64(llvm.extractvalue(T.i64(), ret, [0])),
        cutlass.Uint64(llvm.extractvalue(T.i64(), ret, [1])),
    )


# ---------------------------------------------------------------------------
# DSMEM op set. mapa returns a byte-addressed Int32 in the PEER's shared
# window; offset arithmetic is applied after one mapa per rank.
# ---------------------------------------------------------------------------


@dsl_user_op
def _mapa_shared_cluster_addr(addr_i32, peer_rank, *, loc=None, ip=None):
    """mapa of a raw Int32 shared-window byte address (already .toint()'d)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [addr_i32.ir_value(loc=loc, ip=ip), peer_rank.ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_cluster_i32(mapped_addr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [mapped_addr.ir_value(loc=loc, ip=ip)],
            "ld.shared::cluster.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_cluster_v4_u32(mapped_addr, *, loc=None, ip=None):
    """Single-shot remote 16B DSMEM load."""
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [mapped_addr.ir_value(loc=loc, ip=ip)],
        "ld.shared::cluster.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [0])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [1])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [2])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [3])),
    )


@dsl_user_op
def _st_shared_cluster_i32(mapped_addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[mapped_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="st.shared::cluster.u32 [$0], $1;",
        constraints="r,r",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_cluster_u64(mapped_addr, val, *, loc=None, ip=None):
    """ONE packed 8B DSMEM candidate push (never split into two 4B stores).

    val = (Uint64(key) << 32) | Uint64(idx_bits).
    """
    llvm.inline_asm(
        res=None,
        operands_=[mapped_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="st.shared::cluster.u64 [$0], $1;",
        constraints="r,l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# aligned cluster barrier (cg::cluster.sync() ==
# barrier.cluster.{arrive,wait}.aligned). Writers use the FULL (releasing)
# arrive — cluster_arrive_relaxed has NO release and races DSMEM. Never
# substitute the non-aligned cute.arch forms.
# ---------------------------------------------------------------------------
@dsl_user_op
def _cluster_arrive_aligned(*, loc=None, ip=None):
    nvvm.cluster_arrive(aligned=True, loc=loc, ip=ip)


@dsl_user_op
def _cluster_wait_aligned(*, loc=None, ip=None):
    nvvm.cluster_wait(aligned=True, loc=loc, ip=ip)


@cute.jit
def _cluster_sync_aligned():
    """cg::cluster_group::sync()."""
    _cluster_arrive_aligned()
    _cluster_wait_aligned()


# ===========================================================================
# find_cross<NB_=1024>
# highest bin B with sum_{j>=B} hist[j] >= target; also total, m = hist[B],
# above = sum_{j>B}. Warp-parallel (warp 0 only), bank-conflict free via the
# rotated indexing hist[lane*BPL + ((j+lane) & (BPL-1))] — DO NOT drop it.
# Non-destructive. NO barrier inside.
# Writes s_res[RES_B/RES_M/RES_ABOVE] from the single pinning lane and
# s_res[RES_TOT] from lane 0.
# ===========================================================================
@cute.jit
def find_cross(s_hist, target, tidx, s_res, nb: cutlass.Constexpr):
    BPL = nb // 32  # python int at trace time
    if tidx < cutlass.Int32(32):
        lane = tidx
        # per-lane span sum with rotated bank-skew indexing
        part = cutlass.Int32(0)
        for j in cutlass.range_constexpr(BPL):
            idx = lane * cutlass.Int32(BPL) + ((cutlass.Int32(j) + lane) & cutlass.Int32(BPL - 1))
            part = part + s_hist[idx]
        # 5-step suffix scan: v = sum of part over lanes >= lane
        v = warp_suffix_scan_add(part, lane)
        if lane == cutlass.Int32(0):
            s_res[RES_TOT] = v
        # level 1: highest lane whose suffix still reaches target
        msk = ballot(v >= target)
        L = hi_bit_or_zero(msk)
        aboveL = cute.arch.shuffle_sync(v - part, L)
        # level 2: one bin per lane inside lane L's span
        h = cutlass.Int32(0)
        if lane < cutlass.Int32(BPL):
            h = s_hist[L * cutlass.Int32(BPL) + lane]
        w = warp_suffix_scan_add(h, lane)
        msk2 = ballot((aboveL + w) >= target)
        J = hi_bit_or_zero(msk2)
        if lane == J:  # pinning lane
            s_res[RES_B] = L * cutlass.Int32(BPL) + J
            s_res[RES_M] = h
            s_res[RES_ABOVE] = aboveL + (w - h)


# ===========================================================================
# scan_cross0<NB_, ZERO, TWO, THREE, ADD>
# Warp-0-only vectorized suffix scan (streaming workhorse, NB_=256 at every
# production call site). Contains NO barrier — the caller pays exactly one
# after it. Leaves hist[j] = per-bin OUTPUT CURSOR (count strictly above
# bin j), or ZEROS when zero=True (folds the next phase's histogram clear).
# two/three pin extra crossing bins for target2/target3 into RES_B2/RES_B3.
# addf folds the per-rank bin-offset vector s_addv into the cursors.
# HOLD register guard: NV<=2 holds the span in regs across the scan; wider
# instantiations re-READ their span (no barrier needed — each lane only
# touches its own span).
# ===========================================================================
@cute.jit
def scan_cross0(
    s_hist,
    target,
    tidx,
    s_res,
    target2,
    target3,
    s_addv,
    nb: cutlass.Constexpr,
    zero: cutlass.Constexpr,
    two: cutlass.Constexpr = False,
    three: cutlass.Constexpr = False,
    addf: cutlass.Constexpr = False,
):
    BPT = nb // 32  # bins per lane (trace-time int)
    NV = BPT // 4  # 16B vectors per lane
    HOLD = NV <= 2  # register-pressure guard
    if tidx < cutlass.Int32(32):
        lane = tidx
        atom = smem_atom_i32_128()
        hbase = s_hist.iterator.toint()
        # pass 1: span sum via NV uint4 LDS.128
        frags = [cute.make_rmem_tensor((4,), cutlass.Int32) for _ in range(NV)]
        sm = cutlass.Int32(0)
        for q in cutlass.range_constexpr(NV):
            boff = (lane * cutlass.Int32(NV) + cutlass.Int32(q)) * cutlass.Int32(16)
            lds128_i32(atom, hbase, boff, frags[q])
            sm = sm + frags[q][0] + frags[q][1] + frags[q][2] + frags[q][3]
        # 5-step inclusive shfl_up scan
        w = warp_incl_scan_add(sm, lane)
        tot = cute.arch.shuffle_sync(w, cutlass.Int32(31))
        after = tot - w  # bins strictly above my span
        if lane == cutlass.Int32(0):
            s_res[RES_TOT] = tot
        base = lane * cutlass.Int32(BPT)
        # pass 2: descending vector walk
        for q in cutlass.range_constexpr(NV - 1, -1, -1):
            if cutlass.const_expr(HOLD):
                vv = frags[q]
            else:
                vv = cute.make_rmem_tensor((4,), cutlass.Int32)  # re-read span
                boff = (lane * cutlass.Int32(NV) + cutlass.Int32(q)) * cutlass.Int32(16)
                lds128_i32(atom, hbase, boff, vv)
            o4 = cute.make_rmem_tensor((4,), cutlass.Int32)
            for j in cutlass.range_constexpr(3, -1, -1):
                cq = vv[j]
                if cutlass.const_expr(zero):
                    o4[j] = cutlass.Int32(0)
                else:
                    o4[j] = after
                gb = base + cutlass.Int32(4 * q + j)
                cross = cutlass.Int32(0)
                if after < target:
                    if (after + cq) >= target:
                        cross = cutlass.Int32(1)
                    if gb == cutlass.Int32(0):
                        cross = cutlass.Int32(1)
                if cross != cutlass.Int32(0):
                    s_res[RES_B] = gb
                    s_res[RES_ABOVE] = after
                    s_res[RES_M] = cq
                if cutlass.const_expr(two):
                    cross2 = cutlass.Int32(0)
                    if after < target2:
                        if (after + cq) >= target2:
                            cross2 = cutlass.Int32(1)
                        if gb == cutlass.Int32(0):
                            cross2 = cutlass.Int32(1)
                    if cross2 != cutlass.Int32(0):
                        s_res[RES_B2] = gb
                if cutlass.const_expr(three):
                    cross3 = cutlass.Int32(0)
                    if after < target3:
                        if (after + cq) >= target3:
                            cross3 = cutlass.Int32(1)
                        if gb == cutlass.Int32(0):
                            cross3 = cutlass.Int32(1)
                    if cross3 != cutlass.Int32(0):
                        s_res[RES_B3] = gb
                after = after + cq
            if cutlass.const_expr(addf):  # fold per-rank bin offset
                av = cute.make_rmem_tensor((4,), cutlass.Int32)
                aoff = (lane * cutlass.Int32(NV) + cutlass.Int32(q)) * cutlass.Int32(16)
                lds128_i32(atom, s_addv.iterator.toint(), aoff, av)
                for j in cutlass.range_constexpr(4):
                    o4[j] = o4[j] + av[j]
            boff = (lane * cutlass.Int32(NV) + cutlass.Int32(q)) * cutlass.Int32(16)
            sts128_i32(atom, o4, hbase, boff)


# ===========================================================================
# scan_cross<BLK, NB_, TWO>
# Block-parallel suffix scan over NB_ (<= BLK) bins. Leaves hist[j] = OUTPUT
# CURSOR (count in bins > j) and pins the crossing bin. Warps that hold no
# bin skip the body. EXACTLY ONE internal barrier; the caller pays its usual
# publish barrier after. Used by the gvr_clus whole-row degenerate path.
# ===========================================================================
@cute.jit
def scan_cross(
    s_hist,
    s_ws,
    target,
    tidx,
    s_res,
    target2,
    blk: cutlass.Constexpr,
    nb: cutlass.Constexpr,
    two: cutlass.Constexpr = False,
):
    NWU = nb // 32
    lane = tidx & cutlass.Int32(31)
    wid = tidx >> cutlass.Int32(5)
    c = cutlass.Int32(0)
    w = cutlass.Int32(0)
    if tidx < cutlass.Int32(nb):
        c = s_hist[tidx]
        w = warp_incl_scan_add(c, lane)
        if lane == cutlass.Int32(31):
            s_ws[wid] = w
    cute.arch.barrier()  # the ONE internal barrier
    if tidx < cutlass.Int32(nb):
        v2 = cutlass.Int32(0)
        if lane < cutlass.Int32(NWU):
            v2 = s_ws[lane]
        pre = warp_incl_scan_add(v2, lane)
        tot = cute.arch.shuffle_sync(pre, cutlass.Int32(31))
        off = cute.arch.shuffle_sync(pre - v2, wid)
        after = tot - (off + w)
        if tidx == cutlass.Int32(0):
            s_res[RES_TOT] = tot
        s_hist[tidx] = after  # output cursor
        cross = cutlass.Int32(0)
        if after < target:
            if (after + c) >= target:
                cross = cutlass.Int32(1)
            if tidx == cutlass.Int32(0):
                cross = cutlass.Int32(1)
        if cross != cutlass.Int32(0):
            s_res[RES_B] = tidx
            s_res[RES_ABOVE] = after
            s_res[RES_M] = c
        if cutlass.const_expr(two):
            cross2 = cutlass.Int32(0)
            if after < target2:
                if (after + c) >= target2:
                    cross2 = cutlass.Int32(1)
                if tidx == cutlass.Int32(0):
                    cross2 = cutlass.Int32(1)
            if cross2 != cutlass.Int32(0):
                s_res[RES_B2] = tidx


# ===========================================================================
# scan_cross_w<BLK, NB_>
# Register-path block-parallel suffix scan for NB_ >= BLK: every thread owns
# a private contiguous BPT = NB_/BLK span, so its read->write needs no
# barrier. EXACTLY ONE internal barrier. The second stage is TWO REDUCTIONS,
# not a scan: tot = redux_add(vv), off = redux_add((lane < wid) ? vv : 0) —
# wid is warp-uniform so the masked operand stays convergent.
# ===========================================================================
@cute.jit
def scan_cross_w(
    s_hist,
    s_ws,
    target,
    tidx,
    s_res,
    blk: cutlass.Constexpr,
    nb: cutlass.Constexpr,
):
    BPT = nb // blk
    NW = blk // 32
    lane = tidx & cutlass.Int32(31)
    wid = tidx >> cutlass.Int32(5)
    loc = cute.make_rmem_tensor((BPT,), cutlass.Int32)
    base = tidx * cutlass.Int32(BPT)
    sm = cutlass.Int32(0)
    for i in cutlass.range_constexpr(BPT):
        loc[i] = s_hist[base + cutlass.Int32(i)]
    for i in cutlass.range_constexpr(BPT):
        sm = sm + loc[i]
    w = warp_incl_scan_add(sm, lane)
    if lane == cutlass.Int32(31):
        s_ws[wid] = w
    cute.arch.barrier()  # the ONE internal barrier
    vv = cutlass.Int32(0)
    if lane < cutlass.Int32(NW):
        vv = s_ws[lane]
    tot = cutlass.Int32(warp_add_i32(vv))
    sel = cutlass.Int32(0)
    if lane < wid:
        sel = vv
    off = cutlass.Int32(warp_add_i32(sel))
    after = tot - (off + w)
    if tidx == cutlass.Int32(0):
        s_res[RES_TOT] = tot
    for i in cutlass.range_constexpr(BPT - 1, -1, -1):
        cq = loc[i]
        s_hist[base + cutlass.Int32(i)] = after  # per-bin OUTPUT CURSOR
        gb = base + cutlass.Int32(i)
        cross = cutlass.Int32(0)
        if after < target:
            if (after + cq) >= target:
                cross = cutlass.Int32(1)
            if gb == cutlass.Int32(0):
                cross = cutlass.Int32(1)
        if cross != cutlass.Int32(0):
            s_res[RES_B] = gb
            s_res[RES_ABOVE] = after
            s_res[RES_M] = cq
        after = after + cq


# ===========================================================================
# gather_hint == GVR_GATHER_HINT(GM_, GX_, KPTV)
# LAZY block-wide (min,max) of logits[pre_idx[j]] over all k hint slots, in
# fkey space, returned as floats. Off the hot path by design: two dependent
# memory round trips (k coalesced P[j] words, then k scattered __ldg 4B
# gathers). Contains EXACTLY 2 barriers — call sites must be block-uniform.
# Outputs are block-uniform (every thread computes them).
# NaN-safe degeneracy guard: if !(GM < GX) both become sentinels.
#
# x_addr / p_addr: Int64 byte base addresses of THIS ROW of logits/pre_idx
# (pass `t.iterator.toint() + row * stride_bytes`). s_wmn/s_wmx: Uint32 smem
# tensors of >= blk//32 slots. Returns (gm, gx) Float32.
# Both round trips are issued as predicated flat batches.
# ===========================================================================
@cute.jit
def gather_hint(
    x_addr, p_addr, k, n, tidx, s_wmn, s_wmx, blk: cutlass.Constexpr, kpt: cutlass.Constexpr
):
    NW = blk // 32
    lane = tidx & cutlass.Int32(31)
    # batch A: KPT coalesced pre_idx loads, predicated flat
    pvs = []
    for t in cutlass.range_constexpr(kpt):
        pv = cutlass.Int32(-1)
        j = tidx + cutlass.Int32(t * blk)
        if j < k:
            pv = ld_g_i32(p_addr, j)
        pvs.append(pv)
    # batch B: KPT scattered read-only gathers, predicated flat
    xs = []
    for t in cutlass.range_constexpr(kpt):
        xv = cutlass.Float32(0.0)
        if cutlass.Uint32(pvs[t]) < cutlass.Uint32(n):  # (unsigned)p < (unsigned)n
            xv = ldg_f32(x_addr, pvs[t])
        xs.append(xv)
    # fold
    glmin = cutlass.Uint32(0xFFFFFFFF)
    glmax = cutlass.Uint32(0)
    for t in cutlass.range_constexpr(kpt):
        if cutlass.Uint32(pvs[t]) < cutlass.Uint32(n):
            u2 = fkey(xs[t])
            if u2 < glmin:
                glmin = u2
            if u2 > glmax:
                glmax = u2
    # warp redux + staging
    glmin = warp_min_u32(glmin)
    glmax = warp_max_u32(glmax)
    if lane == cutlass.Int32(0):
        s_wmn[tidx >> cutlass.Int32(5)] = glmin
        s_wmx[tidx >> cutlass.Int32(5)] = glmax
    cute.arch.barrier()  # barrier 1/2
    # cross-warp redux by EVERY thread — block-uniform outputs
    a2 = cutlass.Uint32(0xFFFFFFFF)
    c2 = cutlass.Uint32(0)
    if lane < cutlass.Int32(NW):
        a2 = s_wmn[lane]
        c2 = s_wmx[lane]
    gm = invkey(warp_min_u32(a2))
    gx = invkey(warp_max_u32(c2))
    # NaN-safe degeneracy guard: !(GM < GX) — NaN compares false
    ok = cutlass.Int32(0)
    if gm < gx:
        ok = cutlass.Int32(1)
    if ok == cutlass.Int32(0):
        gm = cutlass.Float32(SENT_LO)
        gx = cutlass.Float32(SENT_HI)
    cute.arch.barrier()  # barrier 2/2
    return gm, gx


# ===========================================================================
# Degenerate FP32 rows (whole-row exact top-K)
# ===========================================================================
# A row whose crossing class outgrows the staging (tie-heavy logits: zero-filled KV, constant or
# few-level scores) gets its top-K from the whole row. ``tie_degen_row`` probes the row for a
# dominant key and counts, per row segment, the keys above it and the ties. When the K-th key is
# the dominant key (all-equal rows included) a second pass writes the row's top-K from the
# segments that hold any of it. Otherwise the K-th key is radix-narrowed, over the keys above the
# dominant key (staged while they fit) or over vector passes of the row, and the same two passes
# emit the result. Positions come from the segment prefix counts, so each class lands in index
# order: the output is a fixed function of the row and the tie class keeps its smallest indices,
# as the deterministic builds require. The main kernel leaves a row without a dominant key to its
# own radix narrowing (``fallback``); the cluster kernel takes every degenerate row here.
TIE_VU = 4  # default 16-byte vectors per lane per warp step of the row passes (``vu``)


@cute.jit
def _tie_seg_count(
    x_addr,
    n,
    thr,
    tie_m,
    s_seg,
    s_tbl,
    seg_sh,
    nseg,
    tidx,
    lane,
    blk: cutlass.Constexpr,
    vu: cutlass.Constexpr,
):
    """Count, per segment of 2^seg_sh vectors, the keys above ``thr`` (Int64) and (tie_m != 0) the
    ties; leave the exclusive prefix counts of segment s at s_seg[2s], s_seg[2s + 1] for
    s <= nseg and return the totals. ``s_tbl`` holds 2 * blk / 32 Int32 warp totals."""
    NW = blk // 32
    wid = tidx >> Int32(5)
    nv = (n + Int32(3)) >> Int32(2)
    atom = g2r_atom_f32(128, invariant=True)
    fr = [cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(vu)]
    s = wid
    while s < nseg:
        v0 = s << seg_sh
        v1 = v0 + (Int32(1) << seg_sh)
        if v1 > nv:
            v1 = nv
        c1 = Int32(0)
        c2 = Int32(0)
        vb = v0
        while vb < v1:
            for uu in cutlass.range_constexpr(vu):
                vc = vb + lane + Int32(32 * uu)
                if vc >= nv:
                    vc = nv - Int32(1)
                ld_g_f32x4(atom, x_addr, vc, fr[uu])
            for uu in cutlass.range_constexpr(vu):
                e0 = (vb + lane + Int32(32 * uu)) << Int32(2)
                for q in cutlass.range_constexpr(4):
                    ku = Int64(fkey(fr[uu][q]))
                    if e0 + Int32(q) < n:
                        if ku > thr:
                            c1 = c1 + Int32(1)
                        if tie_m != Int32(0):
                            if ku == thr:
                                c2 = c2 + Int32(1)
            vb = vb + Int32(32 * vu)
        c1 = Int32(warp_add_i32(c1))
        c2 = Int32(warp_add_i32(c2))
        if lane == Int32(0):
            s_seg[s * Int32(2)] = c1
            s_seg[s * Int32(2) + Int32(1)] = c2
        s = s + Int32(NW)
    cute.arch.barrier()  # ---- barrier (tie segment counts) ----
    # exclusive prefix over the segments: thread t folds the run [t * rn, (t + 1) * rn)
    rn = (nseg + Int32(blk - 1)) // Int32(blk)
    a1 = Int32(0)
    a2 = Int32(0)
    j = Int32(0)
    while j < rn:
        sj = tidx * rn + j
        if sj < nseg:
            a1 = a1 + s_seg[sj * Int32(2)]
            a2 = a2 + s_seg[sj * Int32(2) + Int32(1)]
        j = j + Int32(1)
    i1, i2 = warp_incl_scan_add2(a1, a2, lane)
    if lane == Int32(31):
        s_tbl[wid * Int32(2)] = i1
        s_tbl[wid * Int32(2) + Int32(1)] = i2
    cute.arch.barrier()  # ---- barrier (tie segment warp totals) ----
    t1 = Int32(0)
    t2 = Int32(0)
    if lane < Int32(NW):
        t1 = s_tbl[lane * Int32(2)]
        t2 = s_tbl[lane * Int32(2) + Int32(1)]
    w1, w2 = warp_incl_scan_add2(t1, t2, lane)
    tot1 = cute.arch.shuffle_sync(w1, Int32(31))
    tot2 = cute.arch.shuffle_sync(w2, Int32(31))
    p1 = cute.arch.shuffle_sync(w1 - t1, wid) + i1 - a1
    p2 = cute.arch.shuffle_sync(w2 - t2, wid) + i2 - a2
    j = Int32(0)
    while j < rn:
        sj = tidx * rn + j
        if sj < nseg:
            q1 = s_seg[sj * Int32(2)]
            q2 = s_seg[sj * Int32(2) + Int32(1)]
            s_seg[sj * Int32(2)] = p1
            s_seg[sj * Int32(2) + Int32(1)] = p2
            p1 = p1 + q1
            p2 = p2 + q2
        j = j + Int32(1)
    if tidx == Int32(0):
        s_seg[nseg * Int32(2)] = tot1
        s_seg[nseg * Int32(2) + Int32(1)] = tot2
    cute.arch.barrier()  # ---- barrier (tie segment prefixes) ----
    return tot1, tot2


@cute.jit
def _tie_seg_write(
    x_addr,
    n,
    thr,
    tie_m,
    n_a,
    n_t,
    base2,
    out_row,
    s_seg,
    s_stg,
    seg_sh,
    nseg,
    tidx,
    lane,
    blk: cutlass.Constexpr,
    stage: cutlass.Constexpr,
    vu: cutlass.Constexpr,
    index_base=0,
    cluster_stage: cutlass.Constexpr = False,
):
    """Second pass after ``_tie_seg_count`` (same thr, tie_m): the keys above ``thr`` land at
    out_row[p] for p < n_a (``stage``: as key << 32 | idx at s_stg[p] for p < n_a) and the ties
    at out_row[base2 + p] for p < n_t, p being the rank in the class by index. Only the segments
    holding such positions are read."""
    NW = blk // 32
    wid = tidx >> Int32(5)
    nv = (n + Int32(3)) >> Int32(2)
    atom = g2r_atom_f32(128, invariant=True)
    fr = [cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(vu)]
    s = wid
    while s < nseg:
        p1 = s_seg[s * Int32(2)]
        p2 = s_seg[s * Int32(2) + Int32(1)]
        e1 = s_seg[s * Int32(2) + Int32(2)]
        e2 = s_seg[s * Int32(2) + Int32(3)]
        if e1 > n_a:
            e1 = n_a
        if e2 > n_t:
            e2 = n_t
        wk = Int32(0)
        if p1 < e1:
            wk = Int32(1)
        if p2 < e2:
            wk = Int32(1)
        if wk != Int32(0):
            v0 = s << seg_sh
            v1 = v0 + (Int32(1) << seg_sh)
            if v1 > nv:
                v1 = nv
            vb = v0
            while vb < v1:
                for uu in cutlass.range_constexpr(vu):
                    vc = vb + lane + Int32(32 * uu)
                    if vc >= nv:
                        vc = nv - Int32(1)
                    ld_g_f32x4(atom, x_addr, vc, fr[uu])
                for uu in cutlass.range_constexpr(vu):
                    e0 = (vb + lane + Int32(32 * uu)) << Int32(2)
                    c1 = Int32(0)
                    c2 = Int32(0)
                    for q in cutlass.range_constexpr(4):
                        ku = Int64(fkey(fr[uu][q]))
                        if e0 + Int32(q) < n:
                            if ku > thr:
                                c1 = c1 + Int32(1)
                            if tie_m != Int32(0):
                                if ku == thr:
                                    c2 = c2 + Int32(1)
                    i1, i2 = warp_incl_scan_add2(c1, c2, lane)
                    q1 = p1 + i1 - c1
                    q2 = p2 + i2 - c2
                    for q in cutlass.range_constexpr(4):
                        kq = fkey(fr[uu][q])
                        ku = Int64(kq)
                        e = e0 + Int32(q)
                        if e < n:
                            if ku > thr:
                                if q1 < e1:
                                    if cutlass.const_expr(stage):
                                        word = (
                                            cutlass.Uint64(kq) << cutlass.Uint64(32)
                                        ) | cutlass.Uint64(Uint32(index_base + e))
                                        if cutlass.const_expr(cluster_stage):
                                            _st_shared_cluster_u64(s_stg + q1 * Int32(8), word)
                                        else:
                                            s_stg[q1] = word
                                    else:
                                        out_row[q1] = index_base + e
                                q1 = q1 + Int32(1)
                            if tie_m != Int32(0):
                                if ku == thr:
                                    if q2 < e2:
                                        out_row[base2 + q2] = index_base + e
                                    q2 = q2 + Int32(1)
                    p1 = p1 + cute.arch.shuffle_sync(i1, Int32(31))
                    p2 = p2 + cute.arch.shuffle_sync(i2, Int32(31))
                vb = vb + Int32(32 * vu)
                if p1 >= e1:
                    if p2 >= e2:
                        vb = v1  # the segment's share of both classes is written
        s = s + Int32(NW)
    cute.arch.barrier()  # ---- barrier (tie segment writes) ----


@cute.jit
def _tie_staged_pass(
    s_stg, cnt, thr, tie_m, n_a, n_t, out_row, s_tbl, tidx, lane, blk: cutlass.Constexpr
):
    """Emit from the index-ordered staged list s_stg[0, cnt) (key << 32 | idx): keys above ``thr``
    at out_row[0, n_a) and (tie_m != 0) ties at out_row[n_a, n_a + n_t), each in index order."""
    NW = blk // 32
    wid = tidx >> Int32(5)
    run1 = Int32(0)
    run2 = Int32(0)
    base = Int32(0)
    while base < cnt:
        j = base + tidx
        c1 = Int32(0)
        c2 = Int32(0)
        e = Int32(0)
        if j < cnt:
            w = s_stg[j]
            ku = Int64(Uint32(w >> cutlass.Uint64(32)))
            e = Int32(Uint32(w & cutlass.Uint64(0xFFFFFFFF)))
            if ku > thr:
                c1 = Int32(1)
            if tie_m != Int32(0):
                if ku == thr:
                    c2 = Int32(1)
        s1, s2 = warp_incl_scan_add2(c1, c2, lane)
        if lane == Int32(31):
            s_tbl[wid * Int32(2)] = s1
            s_tbl[wid * Int32(2) + Int32(1)] = s2
        cute.arch.barrier()  # ---- barrier (tie staged warp totals) ----
        t1 = Int32(0)
        t2 = Int32(0)
        if lane < Int32(NW):
            t1 = s_tbl[lane * Int32(2)]
            t2 = s_tbl[lane * Int32(2) + Int32(1)]
        i1, i2 = warp_incl_scan_add2(t1, t2, lane)
        pos1 = run1 + (s1 - c1) + cute.arch.shuffle_sync(i1 - t1, wid)
        pos2 = run2 + (s2 - c2) + cute.arch.shuffle_sync(i2 - t2, wid)
        if c1 != Int32(0):
            if pos1 < n_a:
                out_row[pos1] = e
        if c2 != Int32(0):
            if pos2 < n_t:
                out_row[n_a + pos2] = e
        run1 = run1 + cute.arch.shuffle_sync(i1, Int32(31))
        run2 = run2 + cute.arch.shuffle_sync(i2, Int32(31))
        cute.arch.barrier()  # ---- barrier (tie staged table reuse) ----
        base = base + Int32(blk)


@cute.jit
def _radix_bin_hi(lower: Uint32, upper: Uint32, shift: Uint32) -> Uint32:
    """Intersect the selected bin with the score range before adding its width."""
    span = (Uint32(1) << shift) - Uint32(1)
    if upper - lower > span:
        upper = lower + span
    return upper


@cute.jit
def _tie_narrow(
    x_addr,
    n,
    s_stg,
    use_stg,
    rlo,
    rhi,
    above2,
    need2,
    m2,
    s_hist,
    s_res,
    s_wmn,
    s_wmx,
    tidx,
    lane,
    blk: cutlass.Constexpr,
    nbs: cutlass.Constexpr,
    vu: cutlass.Constexpr,
):
    """Radix-narrow the K-th key inside [rlo, rhi] over the row, or over the staged keys
    s_stg[0, m2) when use_stg != 0; m2 keys lie in the range and need2 of them are wanted.

    Each level also reduces the min/max key in range: a single key pins the K-th key, else the
    range shrinks to [min, max]. Returns (ethr, tie_m, above2, need2) in the convention of the
    degenerate emits: keys above ethr are taken, and need2 ties at ethr when tie_m != 0.
    """
    NW = blk // 32
    LB = nbs.bit_length() - 1
    wid = tidx >> Int32(5)
    nv = (n + Int32(3)) >> Int32(2)
    atom = g2r_atom_f32(128, invariant=True)
    fr = [cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(vu)]
    stg_n = m2
    if tidx < Int32(nbs):
        s_hist[tidx] = Int32(0)
    cute.arch.barrier()  # ---- barrier (tie narrowing init) ----
    ethr = Int64(0)
    tie_m = Int32(1)
    brk = Int32(0)
    lev = Int32(0)
    while brk == Int32(0):
        if need2 == m2:
            ethr = Int64(Uint32(rlo)) - Int64(1)
            above2 = above2 + m2
            need2 = Int32(0)
            tie_m = Int32(0)
            brk = Int32(1)
        elif Uint32(rlo) >= Uint32(rhi):
            ethr = Int64(Uint32(rlo))
            brk = Int32(1)
        elif lev >= Int32(8):
            ethr = Int64(Uint32(rlo))
            brk = Int32(1)
        else:
            d2 = Uint32(rhi) - Uint32(rlo)
            sh2 = Int32(32) - clz_i32(Int32(d2 | Uint32(1))) - Int32(LB)
            if sh2 < Int32(0):
                sh2 = Int32(0)
            sh2u = Uint32(sh2)
            lv_mn = Uint32(0xFFFFFFFF)
            lv_mx = Uint32(0)
            if use_stg != Int32(0):
                j = tidx
                while j < stg_n:
                    uq = Uint32(s_stg[j] >> cutlass.Uint64(32))
                    if uq >= Uint32(rlo):
                        if uq <= Uint32(rhi):
                            du = (uq - Uint32(rlo)) >> sh2u
                            if du > Uint32(nbs - 1):
                                du = Uint32(nbs - 1)
                            atomic_add_cta(s_hist.iterator + Int32(du), Int32(1))
                            if uq < lv_mn:
                                lv_mn = uq
                            if uq > lv_mx:
                                lv_mx = uq
                    j = j + Int32(blk)
            else:
                vb = Int32(0)
                while vb < nv:
                    for uu in cutlass.range_constexpr(vu):
                        vc = vb + tidx + Int32(uu * blk)
                        if vc >= nv:
                            vc = nv - Int32(1)
                        ld_g_f32x4(atom, x_addr, vc, fr[uu])
                    for uu in cutlass.range_constexpr(vu):
                        e0 = (vb + tidx + Int32(uu * blk)) << Int32(2)
                        for q in cutlass.range_constexpr(4):
                            uq = fkey(fr[uu][q])
                            if e0 + Int32(q) < n:
                                if uq >= Uint32(rlo):
                                    if uq <= Uint32(rhi):
                                        du = (uq - Uint32(rlo)) >> sh2u
                                        if du > Uint32(nbs - 1):
                                            du = Uint32(nbs - 1)
                                        atomic_add_cta(s_hist.iterator + Int32(du), Int32(1))
                                        if uq < lv_mn:
                                            lv_mn = uq
                                        if uq > lv_mx:
                                            lv_mx = uq
                    vb = vb + Int32(vu * blk)
            lv_mn = warp_min_u32(lv_mn)
            lv_mx = warp_max_u32(lv_mx)
            if lane == Int32(0):
                s_wmn[wid] = lv_mn
                s_wmx[wid] = lv_mx
            cute.arch.barrier()  # ---- barrier (tie level hist) ----
            # read before the level-scan barrier: the next level rewrites them
            lv_amn = Uint32(0xFFFFFFFF)
            lv_amx = Uint32(0)
            if lane < Int32(NW):
                lv_amn = s_wmn[lane]
                lv_amx = s_wmx[lane]
            lv_mn = warp_min_u32(lv_amn)
            lv_mx = warp_max_u32(lv_amx)
            scan_cross0(s_hist, need2, tidx, s_res, Int32(0), Int32(0), s_hist, nb=nbs, zero=True)
            cute.arch.barrier()  # ---- barrier (tie level scan) ----
            above2 = above2 + s_res[RES_ABOVE]
            need2 = need2 - s_res[RES_ABOVE]
            m2 = s_res[RES_M]
            sB = s_res[RES_B]
            nlo = Uint32(rlo) + (Uint32(sB) << sh2u)
            # the range is not bin aligned: the crossing bin may reach past rhi (or past 2^32)
            rhi = _radix_bin_hi(nlo, rhi, sh2u)
            rlo = nlo
            # the crossing bin's keys lie in this level's key range; one key there is the K-th key
            if lv_mn == lv_mx:
                rlo = lv_mn
                rhi = lv_mn
            else:
                if Uint32(rlo) < lv_mn:
                    rlo = lv_mn
                if Uint32(rhi) > lv_mx:
                    rhi = lv_mx
            lev = lev + Int32(1)
    return ethr, tie_m, above2, need2


@cute.jit
def _tie_probe(x_addr, n, s_wmn, s_wmx, tidx, lane, blk: cutlass.Constexpr):
    """Return (1, key) when one key holds a 1/32 share of a one-element-per-thread probe of the
    FP32 row, else (0, 0). The candidate is the warp-leader key with the most votes inside its
    warp. s_wmn / s_wmx (blk / 32 words each) are scratch."""
    NW = blk // 32
    wid = tidx >> Int32(5)
    s_cnt = cute.make_tensor(
        cute.make_ptr(
            cutlass.Int32, s_wmx.iterator.toint(), cute.AddressSpace.smem, assumed_align=16
        ),
        cute.make_layout((NW,)),
    )
    tkey = Uint32(0)
    thave = Int32(0)
    pr_u = fkey(ldg_f32(x_addr, tidx * (n // Int32(blk))))
    pr_lead = cute.arch.shuffle_sync(pr_u, Int32(0))
    pr_votes = Int32(popc(ballot(pr_u == pr_lead)))
    if lane == Int32(0):
        s_wmn[wid] = pr_lead
        s_cnt[wid] = pr_votes
    cute.arch.barrier()  # ---- barrier (tie probe votes) ----
    pr_f = Int32(0)
    if lane < Int32(NW):
        pr_f = s_cnt[lane]
    pr_best = Int32(warp_max_u32(Uint32(pr_f)))
    pr_cand = s_wmn[ffs_m1(ballot(pr_f == pr_best))]
    pr_hits = Int32(popc(ballot(pr_u == pr_cand)))
    cute.arch.barrier()  # ---- barrier (tie probe candidate) ----
    if lane == Int32(0):
        s_cnt[wid] = pr_hits
    cute.arch.barrier()  # ---- barrier (tie probe counts) ----
    pr_t = Int32(0)
    if lane < Int32(NW):
        pr_t = s_cnt[lane]
    pr_tot = Int32(warp_add_i32(pr_t))
    if pr_tot * Int32(32) >= Int32(blk):
        thave = Int32(1)
        tkey = pr_cand
    cute.arch.barrier()  # ---- barrier (tie probe read) ----
    return thave, tkey


@cute.jit
def _tie_prefix_length(
    x_addr, n, s_wmn, s_ws, tidx, lane, rank, blk: cutlass.Constexpr, cs: cutlass.Constexpr
):
    """Find an exactly uniform prefix, rounded down to a float4 boundary at the first differing vector."""
    bits = u32_of_f32(ldg_f32(x_addr, Int32(0)))
    vec = cute.make_rmem_tensor((4,), cutlass.Float32)
    atom = g2r_atom_f32(128, invariant=True)
    nv = n >> Int32(2)
    first = n
    v = rank * Int32(blk) + tidx
    while v < nv:
        ld_g_f32x4(atom, x_addr, v, vec)
        diff = Uint32(0)
        for j in cutlass.range_constexpr(4):
            diff = diff | (u32_of_f32(vec[j]) ^ bits)
        if diff != Uint32(0):
            first = v * Int32(4)
            v = nv
        v = v + Int32(blk * cs)
    i = nv * Int32(4) + tidx
    if i < n and rank == Int32(0):
        if u32_of_f32(ldg_f32(x_addr, i)) != bits:
            first = min(first, i)
    local = warp_min_u32(Uint32(first))
    if lane == Int32(0):
        s_wmn[tidx >> Int32(5)] = local
    cute.arch.barrier()
    val = Uint32(n)
    if lane < Int32(blk // 32):
        val = s_wmn[lane]
    end = Int32(warp_min_u32(val))
    if cutlass.const_expr(cs > 1):
        if tidx == Int32(0):
            s_ws[0] = end
        _cluster_sync_aligned()
        for r in cutlass.range_constexpr(cs):
            remote = _mapa_shared_cluster_addr(s_ws.iterator.toint(), Int32(r))
            end = min(end, _ld_shared_cluster_i32(remote))
    return end


@cute.jit
def _tie_candidate_row(
    x_addr,
    n,
    k,
    out_row,
    s_hist,
    sbase,
    tidx,
    lane,
    rank,
    blk: cutlass.Constexpr,
    cs: cutlass.Constexpr,
    stg_bytes: cutlass.Constexpr,
    stage_cap: cutlass.Constexpr = 0,
):
    """Verify a candidate on contiguous rank slices and emit the smallest boundary indices.

    Each CTA owns whole aligned vectors. Its segment prefixes locate both classes within
    the slice. Prefix sums of the CTA counts then locate them in the row. A failed check
    leaves the output alone for the full radix selection. A negative result tells a cluster
    how many greater keys were staged for its existing rank-zero refinement.
    """
    VE = 4
    VU = 1
    SEG_MAX = min(2048, (stg_bytes - 16) // 8 - 1)
    s_seg = cute.make_tensor(
        cute.make_ptr(Int32, sbase, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((2 * SEG_MAX + 2,)),
    )
    handled = Int32(0)
    if n > k:
        # One lane probes the tie key. Publish it at the existing segment-setup barrier.
        if tidx == Int32(0):
            middle = ldg_f32(x_addr, n >> Int32(1))
            quarter = ldg_f32(x_addr, n >> Int32(2))
            if u32_of_f32(middle) != u32_of_f32(quarter):
                middle = ldg_f32(x_addr, Int32(0))
            s_hist[0] = Int32(fkey(middle))
        nv = (n + Int32(VE - 1)) // Int32(VE)
        span = (nv + Int32(cs - 1)) // Int32(cs)
        first = min(rank * span, nv) * Int32(VE)
        local_n = max(Int32(0), min(n - first, span * Int32(VE)))
        addr = x_addr + Int64(first) * Int64(16 // VE)
        local_nv = (local_n + Int32(VE - 1)) // Int32(VE)
        shift = Int32(5)
        while (local_nv + (Int32(1) << shift) - Int32(1)) >> shift > Int32(SEG_MAX):
            shift = shift + Int32(1)
        nseg = (local_nv + (Int32(1) << shift) - Int32(1)) >> shift
        cute.arch.barrier()
        key = Uint32(s_hist[0])
        gt, eq = _tie_seg_count(
            addr, local_n, Int64(key), Int32(1), s_seg, s_hist, shift, nseg, tidx, lane, blk, VU
        )
        before_gt = Int32(0)
        before_eq = Int32(0)
        total_gt = gt
        total_eq = eq
        if cutlass.const_expr(cs > 1):
            # A fixed offset permits every peer to read even a shorter final slice.
            pub = sbase + Int32((2 * SEG_MAX + 2) * 4)
            counts = cute.make_tensor(
                cute.make_ptr(Int32, pub, cute.AddressSpace.smem, assumed_align=4),
                cute.make_layout((2,)),
            )
            if tidx == Int32(0):
                counts[0] = gt
                counts[1] = eq
            _cluster_sync_aligned()
            total_gt = Int32(0)
            total_eq = Int32(0)
            for r in cutlass.range_constexpr(cs):
                remote = _mapa_shared_cluster_addr(pub, Int32(r))
                ag = _ld_shared_cluster_i32(remote)
                ae = _ld_shared_cluster_i32(remote + Int32(4))
                if Int32(r) < rank:
                    before_gt = before_gt + ag
                    before_eq = before_eq + ae
                total_gt = total_gt + ag
                total_eq = total_eq + ae
        if total_gt < k and k <= total_gt + total_eq:
            handled = Int32(1)
            if total_eq == n:
                j = rank * Int32(blk) + tidx
                while j < k:
                    out_row[j] = j
                    j = j + Int32(blk * cs)
            else:
                if cutlass.const_expr(cs > 1):
                    dest = cute.make_tensor(out_row.iterator + before_gt, out_row.layout)
                else:
                    dest = out_row
                _tie_seg_write(
                    addr,
                    local_n,
                    Int64(key),
                    Int32(1),
                    gt,
                    max(Int32(0), k - total_gt - before_eq),
                    total_gt + before_eq - before_gt,
                    dest,
                    s_seg,
                    s_seg,
                    shift,
                    nseg,
                    tidx,
                    lane,
                    blk,
                    False,
                    VU,
                    first,
                )
        elif cutlass.const_expr(cs > 1 and stage_cap > 0):
            if total_gt >= k and total_gt <= Int32(stage_cap):
                # The boundary lies among the greater keys. Send just those candidates
                # to rank zero's existing crossing-bin refinement.
                remote = _mapa_shared_cluster_addr(sbase + Int32(stg_bytes), Int32(0))
                _tie_seg_write(
                    addr,
                    local_n,
                    Int64(key),
                    Int32(0),
                    gt,
                    Int32(0),
                    Int32(0),
                    out_row,
                    s_seg,
                    remote + before_gt * Int32(8),
                    shift,
                    nseg,
                    tidx,
                    lane,
                    blk,
                    True,
                    VU,
                    first,
                    True,
                )
                handled = -total_gt
    cute.arch.barrier()
    return handled


@cute.jit
def tie_degen_row(
    x_addr,
    n,
    k,
    out_row,
    s_hist,
    s_res,
    s_wmn,
    s_wmx,
    stg_addr,
    tidx,
    lane,
    blk: cutlass.Constexpr,
    nbs: cutlass.Constexpr,
    stg_bytes: cutlass.Constexpr,
    vu: cutlass.Constexpr = TIE_VU,
    fallback: cutlass.Constexpr = False,
):
    """Write the exact top-K of the FP32 row [x_addr, n) to out_row[0, k) (see the block comment).

    ``s_hist`` (nbs >= 2 * blk / 32 Int32 words), ``s_res``, ``s_wmn`` and ``s_wmx`` (blk / 32
    words each) and the ``stg_bytes`` of shared memory at ``stg_addr`` are scratch. Short rows
    (n <= k) reach the degenerate path as a zero-work pass with n = 0 and are left alone.
    With ``fallback``, a row without a dominant key is left to the caller: returns 0 (else 1).
    """
    SEG_MAX = min(2048, stg_bytes // 16)  # segments; half the scratch at most
    SEG_BYTES = ((2 * SEG_MAX + 2) * 4 + 15) // 16 * 16
    STG_CAP = (stg_bytes - SEG_BYTES) // 8
    handled = Int32(1)
    cute.arch.barrier()  # ---- barrier (tie row entry: scratch reuse) ----
    if n > k:
        s_seg = cute.make_tensor(
            cute.make_ptr(cutlass.Int32, stg_addr, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((2 * SEG_MAX + 2,)),
        )
        s_stg = cute.make_tensor(
            cute.make_ptr(
                cutlass.Uint64,
                stg_addr + Int32(SEG_BYTES),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((STG_CAP,)),
        )
        nv = (n + Int32(3)) >> Int32(2)
        seg_sh = Int32((32 * vu).bit_length() - 1)
        while (nv + (Int32(1) << seg_sh) - Int32(1)) >> seg_sh > Int32(SEG_MAX):
            seg_sh = seg_sh + Int32(1)
        nseg = (nv + (Int32(1) << seg_sh) - Int32(1)) >> seg_sh
        thave, tkey = _tie_probe(x_addr, n, s_wmn, s_wmx, tidx, lane, blk)
        if cutlass.const_expr(fallback):
            if thave == Int32(0):
                handled = Int32(0)
        if handled != Int32(0):
            rlo = Uint32(0)
            rhi = Uint32(0xFFFFFFFF)
            above2 = Int32(0)
            need2 = k
            m2 = n
            use_stg = Int32(0)
            done = Int32(0)
            if thave != Int32(0):
                gt, eq = _tie_seg_count(
                    x_addr,
                    n,
                    Int64(tkey),
                    Int32(1),
                    s_seg,
                    s_hist,
                    seg_sh,
                    nseg,
                    tidx,
                    lane,
                    blk,
                    vu,
                )
                if eq == n:
                    j = tidx
                    while j < k:
                        out_row[j] = j
                        j = j + Int32(blk)
                    done = Int32(1)
                elif gt < k:
                    if gt + eq >= k:
                        # the K-th key is tkey: every key above it, then the first k - gt ties
                        _tie_seg_write(
                            x_addr,
                            n,
                            Int64(tkey),
                            Int32(1),
                            gt,
                            k - gt,
                            gt,
                            out_row,
                            s_seg,
                            s_stg,
                            seg_sh,
                            nseg,
                            tidx,
                            lane,
                            blk,
                            False,
                            vu,
                        )
                        done = Int32(1)
                    else:
                        rhi = tkey - Uint32(1)
                        above2 = gt + eq
                        need2 = k - above2
                        m2 = n - above2
                else:
                    rlo = tkey + Uint32(1)
                    m2 = gt
                    if gt <= Int32(STG_CAP):
                        _tie_seg_write(
                            x_addr,
                            n,
                            Int64(tkey),
                            Int32(0),
                            gt,
                            Int32(0),
                            Int32(0),
                            out_row,
                            s_seg,
                            s_stg,
                            seg_sh,
                            nseg,
                            tidx,
                            lane,
                            blk,
                            True,
                            vu,
                        )
                        use_stg = Int32(1)
            if done == Int32(0):
                ethr, tie_m, above2, need2 = _tie_narrow(
                    x_addr,
                    n,
                    s_stg,
                    use_stg,
                    rlo,
                    rhi,
                    above2,
                    need2,
                    m2,
                    s_hist,
                    s_res,
                    s_wmn,
                    s_wmx,
                    tidx,
                    lane,
                    blk,
                    nbs,
                    vu,
                )
                n_a = k
                n_t = Int32(0)
                if tie_m != Int32(0):
                    n_a = above2
                    n_t = need2
                if use_stg != Int32(0):
                    _tie_staged_pass(
                        s_stg, m2, ethr, tie_m, n_a, n_t, out_row, s_hist, tidx, lane, blk
                    )
                else:
                    _tie_seg_count(
                        x_addr, n, ethr, tie_m, s_seg, s_hist, seg_sh, nseg, tidx, lane, blk, vu
                    )
                    _tie_seg_write(
                        x_addr,
                        n,
                        ethr,
                        tie_m,
                        n_a,
                        n_t,
                        n_a,
                        out_row,
                        s_seg,
                        s_stg,
                        seg_sh,
                        nseg,
                        tidx,
                        lane,
                        blk,
                        False,
                        vu,
                    )
    cute.arch.barrier()  # ---- barrier (tie row emitted) ----
    return handled


# ===========================================================================
# ==== family: main ============================================
# ===========================================================================
"""gvr_main — streaming self-sampling GVR top-K.

Ctor knobs (compile-time, mirror of the CUDA template params):
    BLK ∈ {1024, 512, 256}, U ∈ {1,2,4,8}, MINB ∈ {1,2,4}, NBS = 256,
    KPT ∈ {1,2,4,8}, SPLIT ∈ {True, False}
Derived constexprs (bit-identical to the CUDA):
    HB=NBS; KBIG=(KPT>=2 && KPT*BLK>=2048); SCPB=(BLK>=1024)?(SPLIT?8192:16384)
    :(KBIG?8192:4096); CMPB=(BLK>=1024)?(KBIG?4096:2048):1024; SHD=!SPLIT;
    VSTG=SPLIT||BLK>=512; PFD=(MINB<=2)?min(U,4):0; PF=PFD>0; NATT=SPLIT?1:3.

Signature (ABI parity with the CUDA form incl. dead SCAP_/CMP_):
    run(logits[b,npad] f32, pre_idx[b,k] i32, out[b,k] i32,
        n, npad, k, SCAP_, CMP_, R, SMP, TGT, Q, SS2, TGT2, ws)
Grid dim3(R, b) native 2-D; block BLK; min_blocks_per_mp=MINB is the
64-register wall; smem via one SmemAllocator blob (all extents compile-time),
dynamic-equivalent region byte-identical to the host dispatch formula:
(SCPB+4)*(VSTG?8:4) + (CMPB+1)*8.

int2 staging convention: an int2 (x=value bits, y=index) is ONE little-endian
Uint64 = (idx << 32) | value_bits, so cbuf2 / g_buf traffic is single u64
ld/st (__ldcg = _ldcg_v2_i32).

Barrier placement mirrors the CUDA source one-for-one (plus exactly 2 inside
each gather_hint expansion); scan_cross0 contains NO internal barrier. Do not
add or drop barriers.
"""


GCAP__main = C.GCAP
IDXB__main = C.IDXB
IDXM__main = C.IDXM
QUADC_CLUS__main = C.QUADC_CLUS

_NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# single-rounding fma.rn.f32, used at every CUDA fmaf() site: T/Tk/T3 rung
# math, HIC, window terms. (x-T)*SC classify shapes stay plain sub+mul
# (structurally uncontractible).
# ---------------------------------------------------------------------------
@dsl_user_op
def _fmaf(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        mlir_math.fma(
            a.ir_value(loc=loc, ip=ip),
            b.ir_value(loc=loc, ip=ip),
            c.ir_value(loc=loc, ip=ip),
            fastmath=mlir_arith.FastMathFlags.none,
            loc=loc,
            ip=ip,
        )
    )


def _st_g_u64(addr_i64, val_u64):
    """plain st.global.u64 (slab publish, g_don restore)."""
    p = cute.make_ptr(cutlass.Uint64, addr_i64, cute.AddressSpace.gmem, assumed_align=8)
    t = cute.make_tensor(p, cute.make_layout((1,)))
    t[0] = val_u64


def _st_g_u32(addr_i64, val_i32):
    """plain st.global.u32 (g_off restore)."""
    p = cute.make_ptr(cutlass.Int32, addr_i64, cute.AddressSpace.gmem, assumed_align=4)
    t = cute.make_tensor(p, cute.make_layout((1,)))
    t[0] = val_i32


@dsl_user_op
def _st_s_v2_u32(saddr_i32, lo_u32, hi_u32, *, loc=None, ip=None):
    """st.shared.v2.u32 [saddr], {lo, hi} — the CUDA make_int2 STS.64 spelling.
    Byte-identical to the little-endian u64 pack ((hi << 32) | lo) but keeps
    the two words as independent 32-bit registers, so ptxas can coalesce the
    emission bit-walk's loop-carried (xv, idx) pair straight into the store
    pair."""
    mlir_llvm.inline_asm(
        res=None,
        operands_=[
            saddr_i32.ir_value(loc=loc, ip=ip),
            lo_u32.ir_value(loc=loc, ip=ip),
            hi_u32.ir_value(loc=loc, ip=ip),
        ],
        asm_string="st.shared.v2.u32 [$0], {$1, $2};",
        constraints="r,r,r",
        has_side_effects=True,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pin_i64(v, *, loc=None, ip=None):
    """Opaque identity mov.b64: pins a loop-invariant Int64 so NVVM cannot
    rematerialize its defining chain (param ld.const + %ctaid reads + mul/add)
    into every scf region body."""
    return cutlass.Int64(
        mlir_llvm.inline_asm(
            T.i64(),
            [v.ir_value(loc=loc, ip=ip)],
            "mov.b64 $0, $1;",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pin_i32(v, *, loc=None, ip=None):
    """Opaque identity mov.b32 (Int32 twin of _pin_i64)."""
    return cutlass.Int32(
        mlir_llvm.inline_asm(
            T.i32(),
            [v.ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _ldg_f32_rs(base_addr, idx, sc4):
    """__ldg(X + idx) with the byte stride riding a register.

    Identical to ldg_f32 except `* 4` multiplies a caller-held Int32: the
    row base is uniformized into URx by ptxas, IMAD.WIDE cannot encode an
    immediate stride next to a UR addend, and a constant stride register
    would otherwise be re-materialized inside the survivor walk. The caller
    loads the 4 from smem (LDS results are opaque to ptxas value-tracking;
    asm movs and shfl are not), so the register stays live and the remat
    disappears."""
    atom = C.g2r_atom_f32(32, invariant=True)
    p = cute.make_ptr(
        cutlass.Float32,
        base_addr + cutlass.Int64(idx) * cutlass.Int64(sc4),
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    frag = cute.make_rmem_tensor((1,), cutlass.Float32)
    cute.copy(atom, cute.make_tensor(p, cute.make_layout((1,))), frag)
    return frag[0]


@dsl_user_op
def _smem_addr_reg(addr, *, loc=None, ip=None):
    """Pin a CTA-shared 32-bit byte address in ONE register.

    Identity `mov` behind an asm boundary: without it LLVM re-folds the
    `mov.b32 %r, __dynamic_shmem__0` symbol materialisation into EVERY use
    site inside the divergent emission bit-walk (one extra IMAD.MOV per
    survivor). The asm result is not duplicable, so the shared window is
    materialised exactly once. Value-identical: a plain register copy."""
    return cutlass.Int32(
        mlir_llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "mov.u32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _red_shared_add1(addr, *, loc=None, ip=None):
    """CUDA `atomicAdd(&hist[bin], 1u)` with the result unused.

    `red` (not `atom`) is the result-less spelling — ptxas lowers it to the
    same ATOMS.POPC.INC.32 RZ the CUDA arm emits. Same ordering contract as
    atomic_add_cta (.relaxed scope .cta). Takes the final shared byte
    address as a plain Int32 so ptxas fuses the shl+add into one LEA
    against the pinned `_smem_addr_reg` base."""
    mlir_llvm.inline_asm(
        res=None,
        operands_=[addr.ir_value(loc=loc, ip=ip)],
        asm_string="red.relaxed.cta.shared.add.u32 [$0], 1;",
        constraints="r",
        has_side_effects=True,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _hist_add_warp_coalesced_cta(hist_addr, bin_key, *, loc=None, ip=None):
    """Warp-coalesced CTA-scope shared histogram increment (all 32 lanes must execute).

    ``bin_key`` is a non-negative bin index for active lanes and ``-1`` for inactive lanes.
    """
    mlir_llvm.inline_asm(
        res=None,
        operands_=[
            hist_addr.ir_value(loc=loc, ip=ip),
            bin_key.ir_value(loc=loc, ip=ip),
        ],
        asm_string=(
            "{\n"
            ".reg .pred p_val, p_same, p_all, p_lead;\n"
            ".reg .b32 b0, mm, tmp, addr;\n"
            "setp.ge.s32 p_val, $1, 0;\n"
            "shfl.sync.idx.b32 b0, $1, 0, 0x1f, 0xffffffff;\n"
            "setp.eq.s32 p_same, $1, b0;\n"
            "vote.sync.all.pred p_all, p_same, 0xffffffff;\n"
            "@!p_all bra L_gvr_mixed;\n"
            "mov.u32 tmp, %laneid;\n"
            "setp.eq.and.u32 p_lead, tmp, 0, p_val;\n"
            "shl.b32 addr, b0, 2;\n"
            "add.u32 addr, $0, addr;\n"
            "@p_lead red.relaxed.cta.shared.add.u32 [addr], 32;\n"
            "bra L_gvr_done;\n"
            "L_gvr_mixed:\n"
            "match.any.sync.b32 mm, $1, 0xffffffff;\n"
            "mov.u32 tmp, %lanemask_lt;\n"
            "and.b32 tmp, mm, tmp;\n"
            "setp.eq.and.u32 p_lead, tmp, 0, p_val;\n"
            "popc.b32 tmp, mm;\n"
            "shl.b32 addr, $1, 2;\n"
            "add.u32 addr, $0, addr;\n"
            "@p_lead red.relaxed.cta.shared.add.u32 [addr], tmp;\n"
            "L_gvr_done:\n"
            "}"
        ),
        constraints="r,r",
        has_side_effects=True,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _hist_try_add128_cta(hist_addr, b0, b1, b2, b3, *, loc=None, ip=None):
    """Fast-path warp-wide 128-element coalesce: returns 1 if all 128 keys are identical."""
    return cutlass.Int32(
        mlir_llvm.inline_asm(
            T.i32(),
            [
                hist_addr.ir_value(loc=loc, ip=ip),
                b0.ir_value(loc=loc, ip=ip),
                b1.ir_value(loc=loc, ip=ip),
                b2.ir_value(loc=loc, ip=ip),
                b3.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .pred p_same, p_all, p_val, p_lead;\n"
            ".reg .b32 ref, tmp, addr;\n"
            "shfl.sync.idx.b32 ref, $2, 0, 0x1f, 0xffffffff;\n"
            "setp.eq.s32 p_same, $2, ref;\n"
            "setp.eq.and.s32 p_same, $3, ref, p_same;\n"
            "setp.eq.and.s32 p_same, $4, ref, p_same;\n"
            "setp.eq.and.s32 p_same, $5, ref, p_same;\n"
            "vote.sync.all.pred p_all, p_same, 0xffffffff;\n"
            "setp.ge.s32 p_val, ref, 0;\n"
            "mov.u32 tmp, %laneid;\n"
            "setp.eq.and.u32 p_lead, tmp, 0, p_val;\n"
            "and.pred p_lead, p_lead, p_all;\n"
            "shl.b32 addr, ref, 2;\n"
            "add.u32 addr, $1, addr;\n"
            "@p_lead red.relaxed.cta.shared.add.u32 [addr], 128;\n"
            "selp.u32 $0, 1, 0, p_all;\n"
            "}",
            "=r,r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_s_u32(saddr_i32, val_u32, *, loc=None, ip=None):
    """DET VEC: st.shared.u32 [saddr], val (raw address: lets a select pick a trash slot without a branch)."""
    mlir_llvm.inline_asm(
        res=None,
        operands_=[saddr_i32.ir_value(loc=loc, ip=ip), val_u32.ir_value(loc=loc, ip=ip)],
        asm_string="st.shared.u32 [$0], $1;",
        constraints="r,r",
        has_side_effects=True,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v2_u32(saddr, *, loc=None, ip=None):
    """DET LEAN: ld.shared.v2.u32 {lo, hi} at a plain Int32 byte address (staged value bits, idx)."""
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [saddr.ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.u32 {$0, $1}, [$2];",
        "=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [0])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [1])),
    )


@dsl_user_op
def _lds_v4_u32(saddr, *, loc=None, ip=None):
    """DET LBM: ld.shared.v4.u32 at a plain Int32 byte address -> four Int32 words."""
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [saddr.ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [0])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [1])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [2])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [3])),
    )


@dsl_user_op
def _sts_v4_u32(saddr, a, b, c, d, *, loc=None, ip=None):
    """DET LBM: st.shared.v4.u32 [saddr], {a, b, c, d}."""
    mlir_llvm.inline_asm(
        res=None,
        operands_=[
            saddr.ir_value(loc=loc, ip=ip),
            a.ir_value(loc=loc, ip=ip),
            b.ir_value(loc=loc, ip=ip),
            c.ir_value(loc=loc, ip=ip),
            d.ir_value(loc=loc, ip=ip),
        ],
        asm_string="st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        constraints="r,r,r,r,r",
        has_side_effects=True,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_v4_u32_same(saddr, val, *, loc=None, ip=None):
    """DET LBM: st.shared.v4.u32 [saddr], {val, val, val, val}."""
    mlir_llvm.inline_asm(
        res=None,
        operands_=[saddr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="st.shared.v4.u32 [$0], {$1, $1, $1, $1};",
        constraints="r,r",
        has_side_effects=True,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _red_shared_or(addr, val, *, loc=None, ip=None):
    """DET LBM: `red.shared.or.b32 [addr], val` (result unused), addr/val plain Int32."""
    mlir_llvm.inline_asm(
        res=None,
        operands_=[addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="red.relaxed.cta.shared.or.b32 [$0], $1;",
        constraints="r,r",
        has_side_effects=True,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ptx_exit(*, loc=None, ip=None):
    """ROW SPLIT: `exit;` -- the calling thread retires (idle CTAs leave before any shared-memory or barrier work)."""
    mlir_llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="exit;",
        constraints="",
        has_side_effects=True,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _ps_cdiv(t, c, rc):
    """ROW SPLIT: ceil(t / c) for 0 <= t, 1 <= c <= 2^20 through rc = rcp.approx(c) and one-step fixups (exact)."""
    num = t + c - cutlass.Int32(1)
    q = cutlass.Int32(cutlass.Float32(num) * rc)
    if q * c > num:
        q = q - cutlass.Int32(1)
    if (q + cutlass.Int32(1)) * c <= num:
        q = q + cutlass.Int32(1)
    return q


class GvrMainKernel:
    """gvr_main<BLK, U, MINB, NBS, KPT, SPLIT> — streaming self-sampling GVR."""

    guarded_score_flags = False
    staged_final_bin = False

    def __init__(
        self,
        blk: int,
        u: int,
        minb: int,
        nbs: int,
        kpt: int,
        split: bool,
        next_n: int = 1,
        cr_shift: int = 0,
        r_const: int = 1,
        hint_free: bool = False,
        prefill: bool = False,
        fused_k: int = 0,
        remap: bool = False,
        psplit: bool = False,
        ps_guard: int = 1,
        early_release: bool = False,
        bitmap_log_width: int = 0,
        wide_bitmap_rows: bool = False,
        rescue: bool = False,
        prefetch_next_tile: bool = False,
        probe_sample_max: bool = False,
        short_request_guard: bool = False,
    ) -> None:
        self.short_request_guard = short_request_guard
        self.probe_sample_max = probe_sample_max
        self.prefetch_next_tile = prefetch_next_tile
        # Programmatic dependent launch: every CTA waits for the producer of the scores before its
        # first read. EARLY RELEASE: every CTA releases the dependent grid right after that wait.
        self.early_release = bool(early_release)
        # REMAP (decode only): after the row's ascending emit, the writer CTA maps every local index to its
        # paged-pool index in place (convertReqIndexToGlobal's integers): pre_idx carries the block table, the dead
        # varlen scalars SMP / TGT / Q / TGT2 carry stride factor, layer offset (x block size), blocks per request and
        # block size; row r serves request r // next_n.
        self.remap = bool(remap)
        assert not self.remap or (hint_free and not prefill)
        self.rescue = rescue
        self.fused_k = int(fused_k)  # compile-time top-K
        assert nbs == 256, "SNB must stay 256"
        assert blk in (256, 512, 1024) and u in (1, 2, 4, 8)
        assert kpt in (1, 2, 4, 8) and minb in (1, 2, 4)
        self.blk = blk
        self.u = u
        self.minb = minb
        self.nbs = nbs
        self.kpt = kpt
        self.split = bool(split)
        # ASCENDING EMIT (decode REMAP on a non-SPLIT launch, e.g. the DEP row-split launch of
        # TRTLLM_K31_DEP_GVR_FUSED_REMAP): every row takes the ascending emit (bitmap, or the bitonic canonicalizer)
        # in place of the segment-order copy, so the REMAP epilogue writes its pool rows in ascending local order, as
        # the SPLIT merge CTA does. The selected set is unchanged. No other launch compiles REMAP without SPLIT.
        self.asc_emit = self.remap and not self.split
        # ---- per-row varlen mode (production heuristicTopKDecode contract) --
        # n and the sampling-ladder scalars are re-derived PER ROW inside the
        # kernel from a device kv_lens tensor (route_dynamic formula mirror);
        # the scalar n/SMP/TGT/Q/SS2/TGT2 launch args are dead.  next_n /
        # cr_shift (log2 compressRatio: 0 = DSv3.2, 2 = DSv4) / r_const (the
        # frozen grid.x) are compile-time so their divisions strength-reduce.
        self.next_n = int(next_n)
        self.cr_shift = int(cr_shift)
        self.r_const = int(r_const)
        # hint-free: gather_hint sites compiled out (sentinel pass-through)
        self.hint_free = bool(hint_free)
        # prefill: per-row [ks, ke) window riding the kv_lens/pre_idx ABI slots,
        # base rounded down to 16B with the <=3 lead lanes masked, one CTA per
        # row (no SPLIT); every edit is const_expr-gated so other codegen is unchanged.
        self.prefill = bool(prefill)
        if self.prefill:
            assert self.hint_free and self.next_n == 1 and self.cr_shift == 0 and not self.split
        assert self.next_n >= 1 and self.cr_shift in (0, 2) and self.r_const >= 1
        # TSH-floor staging arm.  The CUDA form is a grid-uniform runtime gate
        # over (b > 15 && k <= 1024 && n4 <= 32768); here the machinery is
        # compiled in whenever SPLIT and gated per row at runtime
        # (tsh_en && n4 <= 32768) — mirroring the CUDA runtime gate.
        self.tshg = bool(split)
        # derived constexprs (bit-identical to the CUDA)
        self.hb = nbs
        self.kbig = (kpt >= 2) and (kpt * blk >= 2048)
        self.sampling_cap = (
            (8192 if split else 16384) if blk >= 1024 else (8192 if self.kbig else 4096)
        )
        self.scpb = (
            (8192 if split else (20480 if self.fused_k >= 2048 else 16384))
            if blk >= 1024
            else (8192 if self.kbig else 4096)
        )  # DET OVF
        # Reserve staging headroom for uneven warp counts without changing
        # the sampling threshold or the unsampled-row cutoff.
        if blk < 1024 and self.fused_k >= 1024:
            self.scpb += self.fused_k
        self.cmpb = (4096 if self.kbig else 2048) if blk >= 1024 else 1024
        if blk == 256 and self.fused_k >= 2048:
            # Keep four CTAs within 192 KiB at K=2048. Larger crossing bins
            # retain the exact narrowing fallback.
            self.cmpb = 768
        self.shd = not split
        self.vstg = split or blk >= 512
        self.pfd = (u if u < 4 else 4) if minb <= 2 else 0
        self.pf = self.pfd > 0
        self.natt = 1 if split else 3
        # smem blob byte map: cbuf/cbuf2 alias @0,
        # ck64 @ 4*(VSTG ? 2*(SCPB+4) : SCPB+4), size (CMPB+1)*8
        self.ck_off = 4 * ((2 * (self.scpb + 4)) if self.vstg else (self.scpb + 4))
        assert self.ck_off % 16 == 0, "ck64 must stay 16B aligned (ulonglong2)"
        self.dyn_bytes = self.ck_off + (self.cmpb + 1) * 8
        # Both the bitmap and its prefix table must fit the shared blob.
        self.bitmap_log_width = (
            bitmap_log_width if (8 * blk << bitmap_log_width) <= self.dyn_bytes else 0
        )
        self.wide_bitmap_rows = wide_bitmap_rows and self.bitmap_log_width > 0
        self.lb = self.nbs.bit_length() - 1  # log2(NBS)=8
        # degen B (no prefill window): ``tie_degen_row`` over the blob, minus the output alias at
        # its end.
        self.tie_stg_bytes = self.dyn_bytes if self.split else self.ck_off - 4 * self.fused_k
        self.tie_fix = not self.prefill and self.tie_stg_bytes >= 16 * 1024
        # ROW SPLIT (det varlen decode, one CTA per row): the launch has a fixed CTA count (grid.y, carried in the dead
        # scap slot) and every CTA maps itself to a (row, part) from kv_lens, so a long row's attempt-0 row pass runs
        # over several CTAs, each on a contiguous range of the row's tiles. Every part derives the same sample ladder,
        # threshold and histogram window as the one-CTA row. The parts publish their per-warp staging segments,
        # counts and histogram, and the last part to arrive rebuilds the one-CTA state (each warp's segment = its
        # parts' segments in tile order) before the unchanged verify / classify / emit code. A segment overflow
        # leaves the staging to the existing re-pass / re-sweep paths of the full row, so rows come out bitwise
        # equal to the one-CTA launch.
        self.psplit = bool(psplit)
        # launches whose longest row has fewer row-pass tiles than this keep one CTA per row (no map search)
        self.ps_guard = max(int(ps_guard), 1)
        if self.psplit:
            assert hint_free and not prefill and not split and blk in (512, 1024), (
                "ROW SPLIT: det varlen hint-free decode, one 512- or 1024-thread CTA per row (vector staging)"
            )
            nw = blk // 32
            wseg_cap = (
                ((self.scpb - ((self.fused_k // 2) if self.vstg else self.fused_k)) // nw) // 32
            ) * 32
            # part slot: per-warp counts + overflow flags, histogram, per-warp staging segments
            self.ps_ent_off = 4 * (2 * nw + nbs)
            self.ps_slot_bytes = self.ps_ent_off + 8 * nw * wseg_cap
            # 1024 threads keep one histogram per warp (DET WHIST): parts publish their warps' sum and the merger
            # seeds warp 0's row with the merged histogram (the WHIST reduce after the row pass then yields it)
            self.ps_whist = blk >= 1024
            # merge tables (per-part counts, per-part offsets), free between the row pass and classification: the
            # ck64 region, or (where the per-warp histograms alias ck64) the staging tail past the warp segments
            if self.ps_whist:
                self.ps_tab_off = 8 * nw * wseg_cap
                avail = 8 * (self.scpb + 4) - self.ps_tab_off
            else:
                self.ps_tab_off = self.ck_off
                avail = (self.cmpb + 1) * 8
            self.ps_pmax = 1 << ((min(PS_PMAX, avail // (2 * nw * 4))).bit_length() - 1)
            assert self.ps_pmax >= 16

    # ------------------------------------------------------------------
    # GVR_EMITC: classify+stage one survivor.
    # Returns pos+1. Branchless trash slot min(pos, SCPB).
    # ------------------------------------------------------------------
    @cute.jit
    def _emitc(self, xv, idx, pos, TF, SC, hb, cb2, s_hist, s_cbuf, s_cbuf2):
        SCPB = self.scpb
        NBS = self.nbs
        if cutlass.const_expr(not self.split):
            bn_u = C.f2u_rz((xv - TF) * SC)  # saturating cvt.rzi
            if bn_u > cutlass.Uint32(NBS - 1):
                bn_u = cutlass.Uint32(NBS - 1)
            bn = cutlass.Int32(bn_u)
            if cutlass.const_expr(self.vstg):
                # result unused -> resultless red off the pinned hist base
                # (no per-site smem-base refold)
                _red_shared_add1(hb + (bn << cutlass.Int32(2)))
            else:
                # VSTG=False tuples sit at the 64-register wall: a plain
                # atomic add, no pinned base here
                C.atomic_add_cta(s_hist.iterator + bn, cutlass.Int32(1))
            if cutlass.const_expr(not self.vstg):
                ps = pos
                if ps > cutlass.Int32(SCPB):
                    ps = cutlass.Int32(SCPB)  # trash slot (IMNMX)
                s_cbuf[ps] = cutlass.Int32(
                    (bn_u << cutlass.Uint32(IDXB__main)) | cutlass.Uint32(idx)
                )
        if cutlass.const_expr(self.vstg):
            ps = pos
            if ps > cutlass.Int32(SCPB):
                ps = cutlass.Int32(SCPB)
            # int2 {value bits, idx} via st.shared.v2.u32 — same bytes as the
            # (idx << 32) | bits u64 pack (+0=bits, +4=idx), but no i64
            # materialization inside the bit-walk; address = one LEA off the
            # pinned cb2 base
            _st_s_v2_u32(cb2 + ps * cutlass.Int32(8), C.u32_of_f32(xv), cutlass.Uint32(idx))
        return pos + cutlass.Int32(1)

    # ------------------------------------------------------------------
    # two-predicate warp-ballot emit step (shared by P6 and both degen
    # emits): q1 winners to out[base1+p] p<cap1, q2 ties to out[base2+p]
    # p<cap2. s_scal[1]=s_o1, s_scal[2]=s_o2.
    # ------------------------------------------------------------------
    @cute.jit
    def _ballot_pair_emit(self, p1, p2, idv, base1, cap1, base2, cap2, out_row, s_scal, lane):
        n1 = C.ballot(p1 != cutlass.Int32(0))
        n2 = C.ballot(p2 != cutlass.Int32(0))
        b1 = cutlass.Int32(0)
        b2 = cutlass.Int32(0)
        if lane == cutlass.Int32(0):
            if n1 != cutlass.Int32(0):
                b1 = C.atomic_add_cta(s_scal.iterator + 1, cutlass.Int32(C.popc(n1)))
            if n2 != cutlass.Int32(0):
                b2 = C.atomic_add_cta(s_scal.iterator + 2, cutlass.Int32(C.popc(n2)))
        b1 = cute.arch.shuffle_sync(b1, cutlass.Int32(0))
        b2 = cute.arch.shuffle_sync(b2, cutlass.Int32(0))
        lm = cutlass.Int32(cute.arch.lanemask_lt())
        if p1 != cutlass.Int32(0):
            p = b1 + cutlass.Int32(C.popc(n1 & lm))
            if p < cap1:
                out_row[base1 + p] = idv
        if p2 != cutlass.Int32(0):
            p = b2 + cutlass.Int32(C.popc(n2 & lm))
            if p < cap2:
                out_row[base2 + p] = idv

    # ------------------------------------------------------------------
    # ROW SPLIT: publish this part's attempt-0 row-pass state; the last part to arrive rebuilds the one-CTA state
    # (s_wcnt counts + overflow flags, the histogram(s), and every warp segment of s_cbuf2 when no segment overflows)
    # and returns with s_scal[3] == parts - 1; the other parts return with zeroed counts and histogram.
    # ------------------------------------------------------------------
    @cute.jit
    def _ps_publish_merge(
        self,
        ws_addr,
        by,
        row64,
        ps_part,
        ps_np,
        s_wcnt,
        s_hist,
        s_cbuf2,
        s_scal,
        sbase,
        TF,
        SC,
        tidx,
        lane,
        wid,
    ):
        # s_hist: the CTA histogram, or with ps_whist the per-warp histograms [NW, NBS] (row-pass state); TF / SC:
        # the attempt's histogram window (per-warp histograms are rebuilt from the merged entries)
        BLK = self.blk
        NW = BLK // 32
        NBS = self.nbs
        WSEG_CAP = (
            ((self.scpb - ((self.fused_k // 2) if self.vstg else self.fused_k)) // NW) // 32
        ) * 32
        SB = self.ps_slot_bytes
        EO = self.ps_ent_off
        slots = ws_addr + cutlass.Int64(PS_CNT_BYTES)
        slot = slots + cutlass.Int64(by) * cutlass.Int64(SB)
        # ---- publish: per-warp counts + overflow flags, histogram, per-warp staging segments ----
        if tidx < cutlass.Int32(2 * NW):
            C._st_g_u32(slot + cutlass.Int64(tidx) * cutlass.Int64(4), s_wcnt[tidx])
        if tidx < cutlass.Int32(NBS):
            hv = s_hist[tidx]
            if cutlass.const_expr(self.ps_whist):
                for w_ in cutlass.range_constexpr(1, NW):
                    hv = hv + s_hist[w_ * NBS + tidx]
            C._st_g_u32(
                slot + cutlass.Int64(2 * NW * 4) + cutlass.Int64(tidx) * cutlass.Int64(4), hv
            )
        pc = s_wcnt[wid]
        if pc > cutlass.Int32(WSEG_CAP):
            pc = cutlass.Int32(WSEG_CAP)
        j = lane
        while j < pc:
            q = wid * cutlass.Int32(WSEG_CAP) + j
            C._st_g_u64(slot + cutlass.Int64(EO) + cutlass.Int64(q) * cutlass.Int64(8), s_cbuf2[q])
            j = j + cutlass.Int32(32)
        cute.arch.barrier()  # ---- barrier (ROW SPLIT publish) ----
        if tidx == cutlass.Int32(0):  # release + arrival
            C.threadfence_gpu()
            pcnt = cute.make_ptr(
                cutlass.Int32,
                ws_addr + row64 * cutlass.Int64(4),
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            s_scal[3] = cutlass.Int32(cute.arch.atomic_add(pcnt, cutlass.Int32(1)))
        cute.arch.barrier()  # ---- barrier (ROW SPLIT arrival) ----
        last = cutlass.Int32(0)
        if s_scal[3] == ps_np - cutlass.Int32(1):
            last = cutlass.Int32(1)
        NH = NW * NBS if self.ps_whist else NBS  # histogram words to clear
        PM = self.ps_pmax
        if last == cutlass.Int32(0):
            if tidx < cutlass.Int32(2 * NW):
                s_wcnt[tidx] = cutlass.Int32(0)
            for z_ in cutlass.range_constexpr((NH + BLK - 1) // BLK):
                if tidx + cutlass.Int32(z_ * BLK) < cutlass.Int32(NH):
                    s_hist[tidx + cutlass.Int32(z_ * BLK)] = cutlass.Int32(0)
        else:
            C.threadfence_gpu()  # acquire
            if tidx == cutlass.Int32(0):  # ZERO-RESTORE the row's arrival counter
                C._st_g_u32(ws_addr + row64 * cutlass.Int64(4), cutlass.Int32(0))
            if tidx < cutlass.Int32(2 * NW):
                s_wcnt[tidx] = cutlass.Int32(0)
            for z_ in cutlass.range_constexpr((NH + BLK - 1) // BLK):
                if tidx + cutlass.Int32(z_ * BLK) < cutlass.Int32(NH):
                    s_hist[tidx + cutlass.Int32(z_ * BLK)] = cutlass.Int32(0)
            cute.arch.barrier()  # ---- barrier (ROW SPLIT merge init) ----
            # tab[p * NW + w] = count of warp w in part p; tab[PM * NW + p * NW + w] = its offset in segment w
            tab = cute.make_tensor(
                cute.make_ptr(
                    cutlass.Int32,
                    sbase + cutlass.Int32(self.ps_tab_off),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((2 * PM * NW,)),
            )
            first = cutlass.Int64(by - ps_part)
            i = tidx
            while i < ps_np * cutlass.Int32(NW // 4):
                p_ = i // cutlass.Int32(NW // 4)
                c_ = i - p_ * cutlass.Int32(NW // 4)
                v0, v1, v2, v3 = C._ldcg_v4_i32(
                    slots
                    + (first + cutlass.Int64(p_)) * cutlass.Int64(SB)
                    + cutlass.Int64(c_) * cutlass.Int64(16)
                )
                w4 = c_ * cutlass.Int32(4)
                tab[p_ * cutlass.Int32(NW) + w4] = v0
                tab[p_ * cutlass.Int32(NW) + w4 + cutlass.Int32(1)] = v1
                tab[p_ * cutlass.Int32(NW) + w4 + cutlass.Int32(2)] = v2
                tab[p_ * cutlass.Int32(NW) + w4 + cutlass.Int32(3)] = v3
                C.atomic_add_cta(s_wcnt.iterator + w4, v0)
                C.atomic_add_cta(s_wcnt.iterator + (w4 + cutlass.Int32(1)), v1)
                C.atomic_add_cta(s_wcnt.iterator + (w4 + cutlass.Int32(2)), v2)
                C.atomic_add_cta(s_wcnt.iterator + (w4 + cutlass.Int32(3)), v3)
                i = i + cutlass.Int32(BLK)
            i = tidx
            while i < ps_np * cutlass.Int32(NBS // 4):
                p_ = i // cutlass.Int32(NBS // 4)
                c_ = i - p_ * cutlass.Int32(NBS // 4)
                h0, h1, h2, h3 = C._ldcg_v4_i32(
                    slots
                    + (first + cutlass.Int64(p_)) * cutlass.Int64(SB)
                    + cutlass.Int64(2 * NW * 4)
                    + cutlass.Int64(c_) * cutlass.Int64(16)
                )
                b4 = c_ * cutlass.Int32(4)
                if h0 != cutlass.Int32(0):
                    C.atomic_add_cta(s_hist.iterator + b4, h0)
                if h1 != cutlass.Int32(0):
                    C.atomic_add_cta(s_hist.iterator + (b4 + cutlass.Int32(1)), h1)
                if h2 != cutlass.Int32(0):
                    C.atomic_add_cta(s_hist.iterator + (b4 + cutlass.Int32(2)), h2)
                if h3 != cutlass.Int32(0):
                    C.atomic_add_cta(s_hist.iterator + (b4 + cutlass.Int32(3)), h3)
                i = i + cutlass.Int32(BLK)
            cute.arch.barrier()  # ---- barrier (ROW SPLIT counts) ----
            # warp wid owns segment wid: exclusive offsets of its parts in tile order, overflow flag
            tot = s_wcnt[wid]
            carry = cutlass.Int32(0)
            base = cutlass.Int32(0)
            while base < ps_np:
                p_ = base + lane
                cv = cutlass.Int32(0)
                if p_ < ps_np:
                    cv = tab[p_ * cutlass.Int32(NW) + wid]
                inc = C.warp_incl_scan_add(cv, lane)
                if p_ < ps_np:
                    tab[cutlass.Int32(PM * NW) + p_ * cutlass.Int32(NW) + wid] = carry + inc - cv
                carry = carry + cute.arch.shuffle_sync(inc, cutlass.Int32(31))
                base = base + cutlass.Int32(32)
            if lane == cutlass.Int32(0):
                ov = cutlass.Int32(0)
                if tot > cutlass.Int32(WSEG_CAP):
                    ov = cutlass.Int32(1)
                s_wcnt[cutlass.Int32(NW) + wid] = ov
            cute.arch.barrier()  # ---- barrier (ROW SPLIT offsets) ----
            ovv = cutlass.Int32(0)
            if lane < cutlass.Int32(NW):
                ovv = s_wcnt[cutlass.Int32(NW) + lane]
            anyov = C.ballot(ovv != cutlass.Int32(0))
            if anyov == cutlass.Int32(0):
                if cutlass.const_expr(self.ps_whist):
                    # per-warp histograms: rebuilt below from each warp's merged segment (the emit reads them as
                    # per-warp bin counts); the summed row 0 only stands in when a segment overflows
                    if tidx < cutlass.Int32(NBS):
                        s_hist[tidx] = cutlass.Int32(0)
                    cute.arch.barrier()  # ---- barrier (ROW SPLIT per-warp histograms) ----
                # every segment fits: segment w = the parts' segments w in tile (= part) order; four entries per lane
                # per round so their L2 loads are in flight together
                e = lane
                while e < tot:
                    gxs = [cutlass.Int32(0) for _ in range(4)]
                    gys = [cutlass.Int32(0) for _ in range(4)]
                    for u_ in cutlass.range_constexpr(4):
                        eu = e + cutlass.Int32(32 * u_)
                        if eu < tot:
                            lo_ = cutlass.Int32(0)
                            hi_ = ps_np - cutlass.Int32(1)
                            while lo_ < hi_:
                                mid = (lo_ + hi_ + cutlass.Int32(1)) >> cutlass.Int32(1)
                                if (
                                    tab[cutlass.Int32(PM * NW) + mid * cutlass.Int32(NW) + wid]
                                    <= eu
                                ):
                                    lo_ = mid
                                else:
                                    hi_ = mid - cutlass.Int32(1)
                            src_j = eu - tab[cutlass.Int32(PM * NW) + lo_ * cutlass.Int32(NW) + wid]
                            gxs[u_], gys[u_] = C._ldcg_v2_i32(
                                slots
                                + (first + cutlass.Int64(lo_)) * cutlass.Int64(SB)
                                + cutlass.Int64(EO)
                                + cutlass.Int64(wid * cutlass.Int32(WSEG_CAP) + src_j)
                                * cutlass.Int64(8)
                            )
                    for u_ in cutlass.range_constexpr(4):
                        eu = e + cutlass.Int32(32 * u_)
                        if eu < tot:
                            s_cbuf2[wid * cutlass.Int32(WSEG_CAP) + eu] = (
                                cutlass.Uint64(cutlass.Uint32(gys[u_])) << cutlass.Uint64(32)
                            ) | cutlass.Uint64(cutlass.Uint32(gxs[u_]))
                            if cutlass.const_expr(self.ps_whist):
                                # the row pass's bin of this entry (GVR_EMITC), into this warp's histogram
                                bn_u = C.f2u_rz((C.f32_of_i32(gxs[u_]) - TF) * SC)
                                if bn_u > cutlass.Uint32(NBS - 1):
                                    bn_u = cutlass.Uint32(NBS - 1)
                                C.atomic_add_cta(
                                    s_hist.iterator
                                    + (wid * cutlass.Int32(NBS) + cutlass.Int32(bn_u)),
                                    cutlass.Int32(1),
                                )
                    e = e + cutlass.Int32(128)
        cute.arch.barrier()  # ---- barrier (ROW SPLIT merge) ----

    @cute.jit
    def _plateau_compare(self, value, pivot):
        bits = C.i32_of_f32(value)
        above = bits > cutlass.Int32(0)
        equal = bits == cutlass.Int32(0)
        if cutlass.const_expr(self.probe_sample_max):
            key = C.fkey(value)
            above = key > pivot
            equal = key == pivot
        return above, equal

    # Each thread scans eight vectors of four scores. Kind 0 stages keys above the plateau
    # and counts matches. Kind 1 counts keys at eight thresholds. Kind 2 stages keys at or
    # above kt0. The caller reduces the per-thread counts.
    @cute.jit
    def _plat_sweep(
        self,
        atom128,
        x_addr,
        n,
        plead,
        tidx,
        lane,
        s_scal,
        s_cbuf,
        s_cbuf2,
        s_bins,
        kt0,
        kt1,
        kt2,
        kt3,
        kt4,
        kt5,
        kt6,
        kt7,
        kind: cutlass.Constexpr,
        pcap: cutlass.Constexpr,
    ):
        BLK = self.blk
        PLU = 8
        g_ = cutlass.Int32(0)
        e_ = cutlass.Int32(0)
        cn = cute.make_rmem_tensor((8,), cutlass.Int32)
        for j in cutlass.range_constexpr(8):
            cn[j] = cutlass.Int32(0)
        p_full = cutlass.Int32(0)  # warp-uniform: the list cursor reached pcap
        pv = [cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(PLU)]
        pn4 = n >> cutlass.Int32(2)  # whole float4 vectors of [0, n)
        pvb = plead >> cutlass.Int32(2)  # CTA-uniform sweep base (float4 index)
        while pvb < pn4:
            for uu in cutlass.range_constexpr(PLU):
                pvi = pvb + tidx + cutlass.Int32(uu * BLK)
                if pvi >= pn4:
                    pvi = pn4 - cutlass.Int32(1)  # clamped address, masked below
                C.ld_g_f32x4(atom128, x_addr, pvi, pv[uu])
            pm = cutlass.Int32(0)  # list bits (uu * 4 + q) of this thread's scores
            pb0 = cutlass.Int32(0)
            if cutlass.const_expr(kind == 0):
                pb0 = s_bins[0]  # reference raw bits of x[plead], staged by caller
            for uu in cutlass.range_constexpr(PLU):
                pvi = pvb + tidx + cutlass.Int32(uu * BLK)
                pvok = cutlass.Int32(pvi < pn4)
                for q in cutlass.range_constexpr(4):
                    pok = pvok
                    if cutlass.const_expr(self.prefill):
                        pok = pok & cutlass.Int32(
                            ((pvi << cutlass.Int32(2)) + cutlass.Int32(q)) >= plead
                        )
                    if cutlass.const_expr(kind == 0):
                        pb = C.i32_of_f32(pv[uu][q])
                        above_pivot, at_pivot = self._plateau_compare(pv[uu][q], kt0)
                        pm = pm | ((pok & cutlass.Int32(above_pivot)) << cutlass.Int32(uu * 4 + q))
                        e_ = e_ + (pok & cutlass.Int32(at_pivot))
                        e_ = e_ | ((pok & cutlass.Int32(pb != pb0)) << cutlass.Int32(31))
                    if cutlass.const_expr(kind == 1):
                        # keys below kt7 (most of the row) cost one compare; the rest go to one of 8 shared bins
                        pk_ = C.fkey(pv[uu][q])
                        e_ = e_ + (pok & cutlass.Int32(pk_ == cutlass.Uint32(0x80000000)))
                        if (pok & cutlass.Int32(pk_ >= kt7)) != cutlass.Int32(0):
                            pvkb_ = cutlass.Int32(
                                0
                            )  # = #(thresholds above the key), 3 compares over the descending kt0..kt7
                            pvs1 = cutlass.Int32(pk_ < kt3)
                            pvta = kt1
                            if pvs1 != cutlass.Int32(0):
                                pvta = kt5
                            pvs2 = cutlass.Int32(pk_ < pvta)
                            pvtb = kt0
                            if pvs1 != cutlass.Int32(0):
                                pvtb = kt4
                                if pvs2 != cutlass.Int32(0):
                                    pvtb = kt6
                            else:
                                if pvs2 != cutlass.Int32(0):
                                    pvtb = kt2
                            pvkb_ = (
                                pvs1 * cutlass.Int32(4)
                                + pvs2 * cutlass.Int32(2)
                                + cutlass.Int32(pk_ < pvtb)
                            )
                            C.atomic_add_cta(s_bins.iterator + pvkb_, cutlass.Int32(1))
                    if cutlass.const_expr(kind == 2):
                        pk_ = C.fkey(pv[uu][q])
                        pm = pm | ((pok & cutlass.Int32(pk_ >= kt0)) << cutlass.Int32(uu * 4 + q))
            if cutlass.const_expr(kind != 1):
                pc = cutlass.Int32(C.popc(pm))
                g_ = g_ + pc
                if p_full == cutlass.Int32(0):  # warp-uniform
                    pany = C.ballot(pm != cutlass.Int32(0))
                    if pany != cutlass.Int32(0):  # warp-uniform
                        pinc = C.warp_incl_scan_add(pc, lane)
                        pbw = cutlass.Int32(0)
                        if lane == cutlass.Int32(31):
                            pbw = C.atomic_add_cta(s_scal.iterator + 1, pinc)
                        pbw = cute.arch.shuffle_sync(pbw, cutlass.Int32(31))
                        pwt = cute.arch.shuffle_sync(pinc, cutlass.Int32(31))
                        pp = pbw + pinc - pc
                        while pm != cutlass.Int32(0):
                            pbit = C.ffs_m1(pm)
                            pm = pm & (pm - cutlass.Int32(1))
                            if pp < cutlass.Int32(pcap):
                                puu = pbit >> cutlass.Int32(2)
                                pj = (
                                    (pvb + tidx + puu * cutlass.Int32(BLK)) << cutlass.Int32(2)
                                ) + (pbit & cutlass.Int32(3))
                                if cutlass.const_expr(self.vstg):
                                    s_cbuf2[pp] = (
                                        cutlass.Uint64(cutlass.Uint32(pj)) << cutlass.Uint64(32)
                                    ) | (cutlass.Uint64(C.u32_of_f32(C.ldg_f32(x_addr, pj))))
                                else:
                                    s_cbuf[pp] = pj
                            pp = pp + cutlass.Int32(1)
                        if pbw + pwt >= cutlass.Int32(pcap):
                            p_full = cutlass.Int32(1)
            pvb = pvb + cutlass.Int32(PLU * BLK)
        if (tidx >> cutlass.Int32(5)) == cutlass.Int32(
            0
        ):  # warp 0: the < 4 scores past the last whole float4
            ptj = (pn4 << cutlass.Int32(2)) + lane
            ptok = cutlass.Int32(0)
            if ptj < n:
                ptok = cutlass.Int32(1)
                if cutlass.const_expr(self.prefill):
                    ptok = cutlass.Int32(ptj >= plead)
            ptc = ptj
            if ptc > n - cutlass.Int32(1):
                ptc = n - cutlass.Int32(1)
            ptx = C.ldg_f32(x_addr, ptc)
            ptg = cutlass.Int32(0)
            if cutlass.const_expr(kind == 0):
                ptb_ = C.i32_of_f32(ptx)
                above_pivot, at_pivot = self._plateau_compare(ptx, kt0)
                ptg = ptok & cutlass.Int32(above_pivot)
                e_ = e_ + (ptok & cutlass.Int32(at_pivot))
                e_ = e_ | ((ptok & cutlass.Int32(ptb_ != s_bins[0])) << cutlass.Int32(31))
            if cutlass.const_expr(kind == 1):
                ptk = C.fkey(ptx)
                e_ = e_ + (ptok & cutlass.Int32(ptk == cutlass.Uint32(0x80000000)))
                if (ptok & cutlass.Int32(ptk >= kt7)) != cutlass.Int32(0):
                    pwkb_ = cutlass.Int32(
                        0
                    )  # = #(thresholds above the key), 3 compares over the descending kt0..kt7
                    pws1 = cutlass.Int32(ptk < kt3)
                    pwta = kt1
                    if pws1 != cutlass.Int32(0):
                        pwta = kt5
                    pws2 = cutlass.Int32(ptk < pwta)
                    pwtb = kt0
                    if pws1 != cutlass.Int32(0):
                        pwtb = kt4
                        if pws2 != cutlass.Int32(0):
                            pwtb = kt6
                    else:
                        if pws2 != cutlass.Int32(0):
                            pwtb = kt2
                    pwkb_ = (
                        pws1 * cutlass.Int32(4)
                        + pws2 * cutlass.Int32(2)
                        + cutlass.Int32(ptk < pwtb)
                    )
                    C.atomic_add_cta(s_bins.iterator + pwkb_, cutlass.Int32(1))
            if cutlass.const_expr(kind == 2):
                ptg = ptok & cutlass.Int32(C.fkey(ptx) >= kt0)
            if cutlass.const_expr(kind != 1):
                g_ = g_ + ptg
                ptm = C.ballot(ptg != cutlass.Int32(0))
                if ptm != cutlass.Int32(0):
                    ptw = cutlass.Int32(0)
                    if lane == cutlass.Int32(0):
                        ptw = C.atomic_add_cta(s_scal.iterator + 1, cutlass.Int32(C.popc(ptm)))
                    ptw = cute.arch.shuffle_sync(ptw, cutlass.Int32(0))
                    if ptg != cutlass.Int32(0):
                        pp = ptw + cutlass.Int32(
                            C.popc(ptm & cutlass.Int32(cute.arch.lanemask_lt()))
                        )
                        if pp < cutlass.Int32(pcap):
                            if cutlass.const_expr(self.vstg):
                                s_cbuf2[pp] = (
                                    cutlass.Uint64(cutlass.Uint32(ptj)) << cutlass.Uint64(32)
                                ) | (cutlass.Uint64(C.u32_of_f32(ptx)))
                            else:
                                s_cbuf[pp] = ptj
        if cutlass.const_expr(kind == 0):
            cn[0] = (e_ >> cutlass.Int32(31)) & cutlass.Int32(1)
            e_ = e_ & cutlass.Int32(0x7FFFFFFF)
        return g_, e_, cn[0], cn[1], cn[2], cn[3], cn[4], cn[5], cn[6], cn[7]

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        pre_idx: cute.Tensor,
        out: cute.Tensor,
        ws: cute.Tensor,
        n: cutlass.Int32,
        npad: cutlass.Int32,
        k: cutlass.Int32,
        scap_dead: cutlass.Int32,
        cmp_dead: cutlass.Int32,
        R: cutlass.Int32,
        SMP: cutlass.Int32,
        TGT: cutlass.Int32,
        Q: cutlass.Int32,
        SS2: cutlass.Int32,
        TGT2: cutlass.Int32,
        kv_lens: cute.Tensor,
        aim_base: cutlass.Int32,
        sfac: cutlass.Int32,
        amin: cutlass.Int32,
        sd_en: cutlass.Int32,
        tsh_en: cutlass.Int32,
    ):
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.early_release):
            cute.arch.griddepcontrol_launch_dependents()
        xv = cutlass.Float32(
            0.0
        )  # DET: typed predeclaration (a dynamic branch assigns it; the DSL hoists to None otherwise)
        bq = cutlass.Int32(
            0
        )  # DET: typed predeclaration (a dynamic branch assigns it; the DSL hoists to None otherwise)
        idv = cutlass.Int32(
            0
        )  # DET: typed predeclaration (a dynamic branch assigns it; the DSL hoists to None otherwise)
        rm_sf = SMP  # REMAP: the varlen prologue below reassigns the dead sampling scalars
        rm_loff = TGT
        rm_maxb = Q
        rm_bs = TGT2
        BLK = self.blk
        U = self.u
        NBS = self.nbs
        KPT = self.kpt
        SCPB = self.scpb
        CMPB = self.cmpb
        PFD = self.pfd
        NATT = self.natt
        NW = BLK // 32
        WSEG_CAP = (
            ((SCPB - ((self.fused_k // 2) if self.vstg else self.fused_k)) // NW) // 32
        ) * 32  # DET WSEG: per-warp segment (below the staging alias)

        tidx, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()  # 2-D grid (part, row)
        row = by
        part = cutlass.Int32(0)
        if cutlass.const_expr(self.split):
            part = bx
        lane = tidx & cutlass.Int32(31)
        wid = tidx >> cutlass.Int32(5)  # DET WSEG

        if cutlass.const_expr(self.psplit):
            # ===== ROW SPLIT: (row, part) of this CTA, a pure function of kv_lens and the launch =====
            # Every warp derives the same map: tiles per row (row-pass tiles of BLK*U vectors; short rows 1), the
            # smallest chunk ps_c (tiles, at most ps_pmax parts per row) whose part count fits the launch,
            # parts per row = ceil(tiles / ps_c) in row order, and this CTA's slot in that order. CTAs past the
            # last part have no row and exit at once.
            ps_lstep = (BLK * U).bit_length() - 1
            ps_g = scap_dead
            ps_rows = cutlass.Int32(logits.shape[0])
            ps_rpl = (ps_rows + cutlass.Int32(31)) >> cutlass.Int32(5)
            ps_t = cute.make_rmem_tensor((PS_RMAX,), cutlass.Int32)
            ps_tsum = cutlass.Int32(0)
            ps_tmax = cutlass.Int32(1)
            scan_plan = cutlass.Int32(1)
            if cutlass.const_expr(self.short_request_guard):
                # One lane reads each request. All six verify rows fit the original tile if
                # the last token fits, so short batches need no per-row partition search.
                if ps_rows <= cutlass.Int32(32 * self.next_n):
                    length = cutlass.Int32(0)
                    if lane * cutlass.Int32(self.next_n) < ps_rows:
                        length = kv_lens[lane] >> cutlass.Int32(self.cr_shift)
                    largest = cutlass.Int32(C.warp_max_u32(cutlass.Uint32(length)))
                    if largest <= cutlass.Int32((self.ps_guard - 1) * 4 * BLK * U):
                        scan_plan = cutlass.Int32(0)
                        if cutlass.const_expr(self.blk == 512):
                            # A 55-pair stride covers all offsets in a 64-token page
                            # with fewer samples when one CTA handles the entire row.
                            sfac = cutlass.Int32(64)
                            aim_base = cutlass.Int32(55 * 64 + 32)
            if scan_plan != cutlass.Int32(0):
                for j_ in cutlass.range_constexpr(PS_RMAX):
                    ps_r = lane * ps_rpl + cutlass.Int32(j_)
                    ps_tj = cutlass.Int32(0)
                    if cutlass.Int32(j_) < ps_rpl:
                        if ps_r < ps_rows:
                            ps_kv = kv_lens[ps_r // cutlass.Int32(self.next_n)]
                            ps_nv = (
                                ps_kv
                                - cutlass.Int32(self.next_n)
                                + ps_r % cutlass.Int32(self.next_n)
                                + cutlass.Int32(1)
                            ) >> cutlass.Int32(self.cr_shift)
                            if ps_nv > npad:
                                ps_nv = npad
                            ps_tj = cutlass.Int32(1)
                            if ps_nv > k:
                                ps_tj = (
                                    (ps_nv >> cutlass.Int32(2)) + cutlass.Int32((BLK * U) - 1)
                                ) >> cutlass.Int32(ps_lstep)
                    ps_t[j_] = ps_tj
                    ps_tsum = ps_tsum + ps_tj
                    if ps_tj > ps_tmax:
                        ps_tmax = ps_tj
                ps_tsum = cutlass.Int32(C.warp_add_i32(ps_tsum))
                ps_tmax = cutlass.Int32(C.warp_max_u32(cutlass.Uint32(ps_tmax)))
            # GUARD: split only when the longest row has at least ps_guard tiles; otherwise every row is its own
            # single part (row = CTA index), as in the one-CTA launch
            ps_c = ps_tmax
            ps_idle = cutlass.Int32(1)
            ps_part = cutlass.Int32(0)
            ps_np = cutlass.Int32(1)
            if ps_tmax < cutlass.Int32(self.ps_guard):
                if by < ps_rows:
                    ps_idle = cutlass.Int32(0)
                    row = by
            else:
                # chunk: the smallest ps_c >= the lower bounds (total / CTAs and the parts cap) whose parts fit the
                # launch (binary search: the part count is non-increasing in ps_c; ps_c = tmax always fits)
                ps_lo = (ps_tsum + ps_g - cutlass.Int32(1)) // ps_g
                ps_pl = (ps_tmax + cutlass.Int32(self.ps_pmax - 1)) >> cutlass.Int32(
                    self.ps_pmax.bit_length() - 1
                )
                if ps_lo < ps_pl:
                    ps_lo = ps_pl
                if ps_lo < cutlass.Int32(1):
                    ps_lo = cutlass.Int32(1)
                if ps_lo > ps_tmax:
                    ps_lo = ps_tmax
                ps_hi = ps_tmax
                while ps_lo < ps_hi:
                    ps_mid = (ps_lo + ps_hi) >> cutlass.Int32(1)
                    ps_rc = cute.arch.rcp_approx(cutlass.Float32(ps_mid))
                    ps_s = cutlass.Int32(0)
                    for j_ in cutlass.range_constexpr(PS_RMAX):
                        ps_s = ps_s + _ps_cdiv(ps_t[j_], ps_mid, ps_rc)
                    ps_s = cutlass.Int32(C.warp_add_i32(ps_s))
                    if ps_s <= ps_g:
                        ps_hi = ps_mid
                    else:
                        ps_lo = ps_mid + cutlass.Int32(1)
                ps_c = ps_lo
                ps_rc = cute.arch.rcp_approx(cutlass.Float32(ps_c))
                ps_s = cutlass.Int32(0)
                for j_ in cutlass.range_constexpr(PS_RMAX):
                    ps_s = ps_s + _ps_cdiv(ps_t[j_], ps_c, ps_rc)
                ps_inc = C.warp_incl_scan_add(ps_s, lane)
                ps_b = ps_inc - ps_s
                ps_own = cutlass.Int32(0)
                if by >= ps_b:
                    if by < ps_inc:
                        ps_own = cutlass.Int32(1)
                ps_m = C.ballot(ps_own != cutlass.Int32(0))
                if ps_m != cutlass.Int32(0):
                    ps_idle = cutlass.Int32(0)
                    ps_src = C.ffs_m1(ps_m)
                    f_row = cutlass.Int32(0)
                    f_part = cutlass.Int32(0)
                    f_np = cutlass.Int32(1)
                    ps_acc = ps_b
                    for j_ in cutlass.range_constexpr(PS_RMAX):
                        ps_pj = _ps_cdiv(ps_t[j_], ps_c, ps_rc)
                        if by >= ps_acc:
                            if by < ps_acc + ps_pj:
                                f_row = lane * ps_rpl + cutlass.Int32(j_)
                                f_part = by - ps_acc
                                f_np = ps_pj
                        ps_acc = ps_acc + ps_pj
                    row = cute.arch.shuffle_sync(f_row, ps_src)
                    ps_part = cute.arch.shuffle_sync(f_part, ps_src)
                    ps_np = cute.arch.shuffle_sync(f_np, ps_src)
            if ps_idle != cutlass.Int32(0):
                _ptx_exit()  # CTA-uniform: no row for this CTA

        # ================= per-row varlen prologue (varlen mode only) =========
        # Production contract: row r serves request r // next_n with
        # kv_len = kv_lens[r // next_n], n = (kv_len - next_n + r % next_n + 1)
        # >> cr_shift.  The sampling-ladder scalars are then re-derived from
        # this row's n by the EXACT route_dynamic() host formulas (the scalar
        # launch args are dead).  n <= k rows have no runtime
        # `return` in CuTe DSL: they run the body as a zero-work pass
        # (n = 0, TGT = INT_MAX so no rung ever accepts) and the identity/pad
        # emission happens in the epilogue at the end of the kernel.  Every
        # value below is a pure function of `row`, so all R split CTAs of a
        # row (and all threads) compute identical scalars — grid-uniform per
        # row by construction.
        short = cutlass.Int32(0)
        n_row = cutlass.Int32(0)
        tsh_run = cutlass.Int32(1)
        # prefill window offset: lead = ks & 3 low lanes masked, col0 = ks
        # rounded down to a float4 boundary (declared before the dynamic ifs
        # per the scoping rule; stay 0 in every non-prefill compile).
        lead = cutlass.Int32(0)
        col0 = cutlass.Int32(0)
        if cutlass.const_expr(self.prefill):
            # ks/ke are already compressed column units (kv_lens = row_starts,
            # pre_idx = row_ends); the clamps are for memory safety only.
            ks = kv_lens[row]
            ke = pre_idx[row]
            if ks < cutlass.Int32(0):
                ks = cutlass.Int32(0)
            if ke > npad:
                ke = npad
            if ks > ke:
                ks = ke
            nv = ke - ks
            lead = ks & cutlass.Int32(3)
            col0 = ks - lead
            if col0 > npad - cutlass.Int32(4):
                col0 = npad - cutlass.Int32(4)
        else:
            req = row // cutlass.Int32(self.next_n)
            rr = row % cutlass.Int32(self.next_n)
            kvl = kv_lens[req]
            nv = (kvl - cutlass.Int32(self.next_n) + rr + cutlass.Int32(1)) >> cutlass.Int32(
                self.cr_shift
            )
            if nv < cutlass.Int32(0):
                nv = cutlass.Int32(0)
            if nv > npad:
                nv = npad
            if cutlass.const_expr(self.guarded_score_flags):
                # Guarded rows have 64 scores per page. Use the sparse sample only when
                # the causal row spans more pages than there are output indices.
                if nv > k * cutlass.Int32(64):
                    flag_index = (cutlass.Int64(row) + 1) * cutlass.Int64(npad) - 1
                    if C.ld_g_i32(logits.iterator.toint(), flag_index) == cutlass.Int32(0):
                        aim_base = cutlass.Int32(3120)
                        sfac = cutlass.Int32(32)
                        sd_en = cutlass.Int32(1)
        n_row = nv
        if nv <= k:
            short = cutlass.Int32(1)
            n = cutlass.Int32(0)
            SMP = cutlass.Int32(0)
            SS2 = cutlass.Int32(1)
            # "never accepts" sentinels; 2^30-1 so the TGT*2 scan target
            # stays positive (0x7FFFFFFF would overflow to -2 and flip
            # every tot0 >= TGT*2 gate on the all-zero histogram)
            TGT = cutlass.Int32(0x3FFFFFFF)
            TGT2 = cutlass.Int32(0x3FFFFFFF)
            Q = cutlass.Int32(0)
        if short == cutlass.Int32(0):
            if cutlass.const_expr(self.prefill):
                # scan extent from the rounded-down base col0 spans the
                # lead pad plus the real window: [col0, ke) = nv + lead.
                n = nv + lead
            else:
                n = nv
            n4v = n >> cutlass.Int32(2)
            # Ladder-scalar baselines only: the real SMP/SS2/TGT/TGT2 are
            # derived by warp0 alone in the block below (bit-identical
            # formulas) and published through s_lad — every thread's local
            # copies here are overwritten by the post-barrier smem read.
            SMP = cutlass.Int32(0)
            SS2 = cutlass.Int32(1)
            TGT = cutlass.Int32(0)
            TGT2 = cutlass.Int32(0)
            if cutlass.const_expr(self.split):
                Q = (n4v + cutlass.Int32(self.r_const - 1)) // cutlass.Int32(self.r_const)
            else:
                Q = cutlass.Int32(0)
        # per-row TSH-floor runtime gate (CUDA parity: b>15 && k<=1024 in
        # tsh_en, n4 <= 32768 per row)
        tsh_run = cutlass.Int32(0)
        if tsh_en != cutlass.Int32(0):
            if (n >> cutlass.Int32(2)) <= cutlass.Int32(32768):
                tsh_run = cutlass.Int32(1)

        # ---- shared memory (one blob, compile-time offsets) ----
        smem = SmemAllocator()
        s_hist = smem.allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((self.hb,), order=(0,)), byte_alignment=128
        )
        s_ws = smem.allocate_tensor(  # unused; byte parity  # noqa: F841
            cutlass.Uint32, cute.make_ordered_layout((NW,), order=(0,)), byte_alignment=16
        )
        s_wmn = smem.allocate_tensor(
            cutlass.Uint32, cute.make_ordered_layout((NW,), order=(0,)), byte_alignment=16
        )
        s_wmx = smem.allocate_tensor(
            cutlass.Uint32, cute.make_ordered_layout((NW,), order=(0,)), byte_alignment=16
        )
        # crossing-scan result slots (RES_B/M/ABOVE/TOT/B2/B3)
        s_res = smem.allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((8,), order=(0,)), byte_alignment=16
        )
        # scalar block: [0]=s_bufn [1]=s_o1 [2]=s_o2 [3]=s_base
        s_scal = smem.allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((4,), order=(0,)), byte_alignment=16
        )
        s_pk = smem.allocate_tensor(
            cutlass.Int64, cute.make_ordered_layout((1,), order=(0,)), byte_alignment=8
        )
        s_tsh = smem.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((1,), order=(0,)), byte_alignment=4
        )
        # STATIC smem word for the walk's byte stride — kept out of the blob
        # so dyn_bytes stays equal to the CUDA dispatch's smem. blk==512 VSTG
        # only.
        if cutlass.const_expr(self.vstg and self.blk == 512):
            s_x4 = smem.allocate_tensor(
                cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)), byte_alignment=4
            )
        if cutlass.const_expr(
            not self.split
        ):  # DET WSEG: per-warp counts [0, NW) and overflow flags [NW, 2NW)
            s_wcnt = smem.allocate_tensor(
                cutlass.Int32,
                cute.make_ordered_layout((2 * NW,), order=(0,)),
                byte_alignment=16,
            )
        s_trash = smem.allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((64,), order=(0,)), byte_alignment=16
        )  # DET VEC/LEAN: trash slots for rejected lanes (per lane)
        s_kmm = smem.allocate_tensor(  # [0]=kmin [1]=kmax
            cutlass.Uint32, cute.make_ordered_layout((2,), order=(0,)), byte_alignment=8
        )
        # ladder broadcast slots: [0]=SMP [1]=SS2 [2]=TGT [3]=TGT2
        # (static like s_x4, so dyn_bytes keeps CUDA dispatch parity)
        s_lad = smem.allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((4,), order=(0,)), byte_alignment=16
        )
        if cutlass.const_expr(self.psplit):
            # Keep the part, part count and request ID in shared storage across the row scan.
            s_ps = smem.allocate_tensor(
                cutlass.Int32, cute.make_ordered_layout((3,), order=(0,)), byte_alignment=8
            )
            if tidx == cutlass.Int32(0):
                s_ps[2] = row // cutlass.Int32(self.next_n)
                s_ps[0] = ps_part
                s_ps[1] = ps_np
        if cutlass.const_expr(self.prefill):
            # per-row lead (0..3) broadcast slot: warp0 publishes it under the
            # existing s_lad barrier; every masked-lane site reloads it from
            # smem so no live register is carried on the 64-register arms.
            s_lead = smem.allocate_tensor(
                cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)), byte_alignment=4
            )
        blob = smem.allocate_tensor(  # dynamic-equivalent region
            cutlass.Int8, cute.make_ordered_layout((self.dyn_bytes,), order=(0,)), byte_alignment=16
        )
        sbase = blob.iterator.toint()
        s_lbm = cute.make_tensor(  # DET LBM: whole blob as Int32 words (bitmap after the last emit)
            cute.make_ptr(cutlass.Int32, sbase, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((self.dyn_bytes // 4,)),
        )
        s_cbuf = cute.make_tensor(
            cute.make_ptr(cutlass.Int32, sbase, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((SCPB + 4,)),
        )
        s_cbuf2 = cute.make_tensor(
            cute.make_ptr(cutlass.Uint64, sbase, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((SCPB + 4,)),
        )
        ck_addr = sbase + cutlass.Int32(self.ck_off)
        if cutlass.const_expr(self.blk >= 1024):
            if cutlass.const_expr(
                (self.cmpb + 1) * 8 >= NW * NBS * 4
            ):  # DET WHIST32: u32 counters alias the ck64 buffer when it is large enough
                s_whist = cute.make_tensor(
                    cute.make_ptr(cutlass.Int32, ck_addr, cute.AddressSpace.smem, assumed_align=16),
                    cute.make_layout((NW * NBS,)),
                )
            else:
                s_whist = smem.allocate_tensor(
                    cutlass.Int32,
                    cute.make_ordered_layout((NW * NBS,), order=(0,)),
                    byte_alignment=16,
                )
        s_ck64 = cute.make_tensor(
            cute.make_ptr(cutlass.Uint64, ck_addr, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((CMPB + 1,)),
        )

        # emission smem bases pinned ONCE, outside the attempt/tile loops
        # (asm identity mov) — LLVM otherwise refolds the shared-window
        # materialisation into every _emitc site inside the divergent
        # bit-walk. VSTG-only: the VSTG=False tuples use the unpinned
        # bases (64-register wall).
        hb_pin = cutlass.Int32(0)
        cb2_pin = cutlass.Int32(0)
        if cutlass.const_expr(self.vstg):
            if cutlass.const_expr(
                (not self.split) and self.blk >= 1024
            ):  # DET WHIST: this warp's histogram base
                hb_pin = _smem_addr_reg(s_whist.iterator.toint() + wid * cutlass.Int32(NBS * 4))
            else:
                hb_pin = _smem_addr_reg(s_hist.iterator.toint())
            cb2_pin = _smem_addr_reg(s_cbuf2.iterator.toint())
        # park the stride 4 in the dedicated smem word and load it back —
        # the LDS result is opaque to ptxas, so the walk's stride register
        # cannot be re-materialized in-loop (asm-mov and shfl forms are
        # folded by ptxas value-tracking). blk==512 family ONLY: the other
        # arms sit at the 64-register wall. Threads are converged here
        # (kernel prologue), so the one extra barrier is safe.
        x4_pin = cutlass.Int32(4)
        if cutlass.const_expr(self.vstg and self.blk == 512):
            if tidx == cutlass.Int32(0):
                s_x4[0] = cutlass.Int32(4)
            cute.arch.barrier()
            x4_pin = s_x4[0]

        # ---- row bases ----
        row64 = cutlass.Int64(row)
        # _pin_i64: keep the row base a REGISTER across the attempt/tile scf
        # regions (NVVM otherwise re-derives ld.param+%ctaid.y+mul per region)
        if cutlass.const_expr(self.prefill):
            # base rounded down to the col0 float4 boundary (16B aligned since
            # the row base is 16B aligned and col0 is a multiple of 4).
            x_addr = _pin_i64(
                logits.iterator.toint()
                + (row64 * cutlass.Int64(npad) + cutlass.Int64(col0)) * cutlass.Int64(4)
            )
        else:
            x_addr = _pin_i64(
                logits.iterator.toint() + row64 * cutlass.Int64(npad) * cutlass.Int64(4)
            )
        # pre_idx is REQUEST-level [num_rows/next_n, k] — a request's next_n
        # rows share one hint row (production contract). In prefill the
        # pre_idx slot is 1-D row_ends (already consumed in the prologue), so
        # this dead hint pointer is compiled out.
        if cutlass.const_expr(not self.prefill):
            prow64 = cutlass.Int64(row // cutlass.Int32(self.next_n))
            p_addr = pre_idx.iterator.toint() + prow64 * cutlass.Int64(k) * cutlass.Int64(4)
        alias_res = 0  # DET ALIAS (main): list entries covered by the staging alias
        if cutlass.const_expr(self.split):
            out_row = smem.allocate_tensor(
                cutlass.Int32,
                cute.make_ordered_layout((self.fused_k,), order=(0,)),
                byte_alignment=16,
            )
        else:
            alias_res = (self.fused_k // 2) if self.vstg else self.fused_k
            out_row = cute.make_tensor(
                cute.make_ptr(
                    cutlass.Int32,
                    sbase + cutlass.Int32(self.ck_off - self.fused_k * 4),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((self.fused_k,)),
            )  # DET ALIAS (main)
        ws_addr = ws.iterator.toint()
        gdon_addr = ws_addr  # slab views
        goff_addr = ws_addr + cutlass.Int64(C.GVR_WS_OFF_OFF)
        gbuf_addr = ws_addr + cutlass.Int64(C.GVR_WS_BUF_OFF)
        # SPLIT only: row-slab base pinned like x_addr above; the
        # publish/gather/P5/degen consumers spell gbuf_row + i*8 instead of
        # re-deriving gbuf_addr + (row64*GCAP__main + i)*8 per candidate
        # (value-identical by i64 distributivity).
        gbuf_row = cutlass.Int64(0)
        if cutlass.const_expr(self.split):
            gbuf_row = _pin_i64(gbuf_addr + row64 * cutlass.Int64(GCAP__main) * cutlass.Int64(8))

        n4 = n >> cutlass.Int32(2)
        c0 = cutlass.Int32(0)
        c1 = n4
        if cutlass.const_expr(self.split):
            c0 = part * Q
            c1 = c0 + Q
            if c1 > n4:
                c1 = n4
        tail0 = n4 << cutlass.Int32(2)
        tailn = cutlass.Int32(0)
        if part == cutlass.Int32(0):
            tailn = n - tail0
        if cutlass.const_expr(self.psplit):
            # ROW SPLIT: this part's attempt-0 tiles [ps_part * ps_c, (ps_part + 1) * ps_c); the last part also takes
            # the scalar tail (warp 0 appends it after its last tile, as in the one-CTA pass)
            if ps_np > cutlass.Int32(1):
                c0 = ps_part * ps_c * cutlass.Int32(BLK * U)
                c1 = c0 + ps_c * cutlass.Int32(BLK * U)
                if c1 > n4:
                    c1 = n4
                if ps_part != ps_np - cutlass.Int32(1):
                    tailn = cutlass.Int32(0)

        if tidx == cutlass.Int32(0):
            s_scal[0] = cutlass.Int32(0)  # s_bufn
            s_res[C.RES_B2] = cutlass.Int32(-1)
            s_res[C.RES_B3] = cutlass.Int32(-1)
        if tidx < cutlass.Int32(self.hb):  # HB<=BLK always
            s_hist[tidx] = cutlass.Int32(0)

        # ===== varlen: warp0-only ladder mirror + register-free L2 hints =====
        # The sampling-ladder scalars are a pure function of the row; issuing
        # the mirror chain (runtime divides + isqrt fixups) per thread costs
        # more instructions than the rest of the kernel on 1-row launches.
        # warp0 alone walks the chain and publishes the four derived scalars
        # through s_lad; the other warps spend the wait issuing L2 prefetch
        # hints for this CTA's own P3 slice (register-free, so zero pressure
        # on the 64-register arms — the PRIME-LATE register loads below are
        # untouched and simply hit L2).  Values are bit-identical to the
        # per-thread derivation this replaces.
        if cutlass.const_expr(
            (not self.split) and self.vstg and self.blk >= 1024
        ):  # DET WHIST: zero the per-warp histograms
            for z_ in cutlass.range_constexpr((NW * NBS) // BLK):
                s_whist[tidx + cutlass.Int32(z_ * BLK)] = cutlass.Int32(0)
        if tidx < cutlass.Int32(32):
            if short == cutlass.Int32(0):
                x6 = cutlass.Int32(6) * n
                ri = cutlass.Int32(cmath.sqrt(cutlass.Float32(x6)))
                if ri * ri > x6:
                    ri = ri - cutlass.Int32(1)
                if (ri + cutlass.Int32(1)) * (ri + cutlass.Int32(1)) <= x6:
                    ri = ri + cutlass.Int32(1)
                r6 = ri
                if x6 - ri * ri > ri:
                    r6 = ri + cutlass.Int32(1)
                aim = aim_base
                if r6 > aim:
                    aim = r6
                if cutlass.const_expr(self.r_const > 1):
                    if aim < amin:
                        aim = amin
                scap_c = cutlass.Int32(self.sampling_cap)
                if aim > (scap_c >> cutlass.Int32(1)):
                    aim = scap_c >> cutlass.Int32(1)
                if aim < k:
                    aim = k
                n4w = n >> cutlass.Int32(2)
                gate = cutlass.Int32(0)
                if n > scap_c:
                    gate = cutlass.Int32(1)
                if sd_en != cutlass.Int32(0):
                    if n <= scap_c:
                        if n > (k << cutlass.Int32(1)):
                            gate = cutlass.Int32(1)
                if n4w < cutlass.Int32(4):
                    gate = cutlass.Int32(0)
                if gate != cutlass.Int32(0):
                    sel = cutlass.Int32(
                        cutlass.Float32(sfac * n) * cute.arch.rcp_approx(cutlass.Float32(aim))
                    )
                    if sel < cutlass.Int32(256):
                        sel = cutlass.Int32(256)
                    nh = n >> cutlass.Int32(1)
                    if sel > nh:
                        sel = nh
                    pairs = sel >> cutlass.Int32(3)
                    if pairs < cutlass.Int32(1):
                        pairs = cutlass.Int32(1)
                    half = n4w >> cutlass.Int32(1)
                    if half < cutlass.Int32(1):
                        half = cutlass.Int32(1)
                    if pairs > half:
                        pairs = half
                    SS2 = cutlass.Int32(
                        cutlass.Float32(half) * cute.arch.rcp_approx(cutlass.Float32(pairs))
                    )
                    if SS2 < cutlass.Int32(1):
                        SS2 = cutlass.Int32(1)
                    SMP = cutlass.Int32(
                        cutlass.Float32(half) * cute.arch.rcp_approx(cutlass.Float32(SS2))
                    )
                    if SMP * SS2 > half:
                        SMP = SMP - cutlass.Int32(1)
                    if SMP < cutlass.Int32(1):
                        SMP = cutlass.Int32(1)
                    rn_ = cute.arch.rcp_approx(cutlass.Float32(n))
                    smp8f = cutlass.Float32(SMP) * cutlass.Float32(8.0)
                    TGT = cutlass.Int32(cutlass.Float32(aim) * smp8f * rn_)
                    if TGT < cutlass.Int32(1):
                        TGT = cutlass.Int32(1)
                    TGT2 = cutlass.Int32(cutlass.Float32(k) * smp8f * rn_)
                    if TGT2 < cutlass.Int32(1):
                        TGT2 = cutlass.Int32(1)
            if tidx == cutlass.Int32(0):
                s_lad[0] = SMP
                s_lad[1] = SS2
                s_lad[2] = TGT
                s_lad[3] = TGT2
                if cutlass.const_expr(self.prefill):
                    s_lead[0] = lead
        if cutlass.const_expr(self.prefill):
            plim4 = n4 - cutlass.Int32(1)
            if plim4 < cutlass.Int32(0):
                plim4 = cutlass.Int32(0)
        elif cutlass.const_expr(self.wide_bitmap_rows):
            # Masked lanes can reuse the last float4 of this SPLIT slice. A padded
            # row may end much farther away. Vector zero is safe for an empty row.
            plim4 = max(Int32(0), c1 - Int32(1))
        else:
            plim4 = (npad >> cutlass.Int32(2)) - cutlass.Int32(1)
        for uu in cutlass.range_constexpr(U):
            pic = c0 + tidx + cutlass.Int32(uu * BLK)
            if pic >= c1:
                pic = plim4
            C._prefetch_l2(x_addr + cutlass.Int64(pic) * cutlass.Int64(16))
        cute.arch.barrier()  # publish s_lad (also covers the smem inits)
        SMP = s_lad[0]
        SS2 = s_lad[1]
        TGT = s_lad[2]
        TGT2 = s_lad[3]

        # ============ P1: sample prefetch (hint gather LAZY) =================
        atom128 = C.g2r_atom_f32(128, invariant=True)
        fsa = cute.make_rmem_tensor((4,), cutlass.Float32)
        fsb = cute.make_rmem_tensor((4,), cutlass.Float32)
        shas = cutlass.Int32(0)
        if tidx < SMP:
            shas = cutlass.Int32(1)
        if shas != cutlass.Int32(0):
            p4 = tidx * SS2 * cutlass.Int32(2)
            C.ld_g_f32x4(atom128, x_addr, p4, fsa)
            C.ld_g_f32x4(atom128, x_addr, p4 + cutlass.Int32(1), fsb)
            if cutlass.const_expr(self.prefill):
                # only thread 0's float4 0 holds the <=3 lead lanes; substitute
                # lane 3 (a -inf would drive f2s_rz to INT_MIN and index the
                # sample histogram out of bounds).
                if tidx == cutlass.Int32(0):
                    ld_ = s_lead[0]
                    for q in cutlass.range_constexpr(3):
                        if cutlass.Int32(q) < ld_:
                            fsa[q] = fsa[3]

        # ============ P2: quantile rung from the sample ======================
        smn = cutlass.Float32(float("inf"))
        smx = cutlass.Float32(float("-inf"))
        if shas != cutlass.Int32(0):
            for t in cutlass.range_constexpr(4):
                smn = C.fmin_f32(smn, fsa[t])
                smx = C.fmax_f32(smx, fsa[t])
            for t in cutlass.range_constexpr(4):
                smn = C.fmin_f32(smn, fsb[t])
                smx = C.fmax_f32(smx, fsb[t])
        fma_ = cute.make_rmem_tensor((4,), cutlass.Float32)  # strided-tail pair bufs
        fmb_ = cute.make_rmem_tensor((4,), cutlass.Float32)
        j = tidx + cutlass.Int32(BLK)  # strided tail
        while j < SMP:
            p4 = j * SS2 * cutlass.Int32(2)
            C.ld_g_f32x4(atom128, x_addr, p4, fma_)
            C.ld_g_f32x4(atom128, x_addr, p4 + cutlass.Int32(1), fmb_)
            for t in cutlass.range_constexpr(4):
                smn = C.fmin_f32(smn, fma_[t])
                smx = C.fmax_f32(smx, fma_[t])
            for t in cutlass.range_constexpr(4):
                smn = C.fmin_f32(smn, fmb_[t])
                smx = C.fmax_f32(smx, fmb_[t])
            j = j + cutlass.Int32(BLK)
        a0 = C.warp_min_u32(C.fkey(smn))
        c0m = C.warp_max_u32(C.fkey(smx))
        if lane == cutlass.Int32(0):
            s_wmn[tidx >> cutlass.Int32(5)] = a0
            s_wmx[tidx >> cutlass.Int32(5)] = c0m
        cute.arch.barrier()  # ---- barrier (sample redux publish) ----

        # PRIME-LATE prefetch block: strictly after the barrier.
        # prefill clamps to the last in-window float4 (see plim4 note above).
        lim4 = plim4
        pf = [cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(max(PFD, 1))]
        if cutlass.const_expr(self.pf):
            fullsl = cutlass.Int32(0)
            if (c1 - c0) >= cutlass.Int32(BLK * U):
                fullsl = cutlass.Int32(1)
            if fullsl != cutlass.Int32(0):  # prime, full slice
                for uu in cutlass.range_constexpr(PFD):
                    C.ld_g_f32x4(atom128, x_addr, c0 + tidx + cutlass.Int32(uu * BLK), pf[uu])
            else:  # clamped prime
                for uu in cutlass.range_constexpr(PFD):
                    i_ = c0 + tidx + cutlass.Int32(uu * BLK)
                    ic = i_
                    if ic >= c1:
                        ic = lim4
                    C.ld_g_f32x4(atom128, x_addr, ic, pf[uu])
            # asm prefetch site #1: gate (c1-c0)>=2*BLK*U && SMP>=160
            g1 = cutlass.Int32(0)
            if (c1 - c0) >= cutlass.Int32(2 * BLK * U):
                if SMP >= cutlass.Int32(160):
                    g1 = cutlass.Int32(1)
            if g1 != cutlass.Int32(0):
                for uu in cutlass.range_constexpr(PFD, U):
                    C._prefetch_l2(
                        x_addr
                        + cutlass.Int64(c0 + tidx + cutlass.Int32(uu * BLK)) * cutlass.Int64(16)
                    )
        if cutlass.const_expr((not self.pf) and (not self.split)):
            fullsl = cutlass.Int32(0)
            if (c1 - c0) >= cutlass.Int32(BLK * U):
                fullsl = cutlass.Int32(1)
            if fullsl != cutlass.Int32(0):  # prefetch site #2
                for uu in cutlass.range_constexpr(U):
                    C._prefetch_l2(
                        x_addr
                        + cutlass.Int64(c0 + tidx + cutlass.Int32(uu * BLK)) * cutlass.Int64(16)
                    )
            else:
                if SMP > cutlass.Int32(0):  # prefetch site #3
                    for uu in cutlass.range_constexpr(U):
                        i_ = c0 + tidx + cutlass.Int32(uu * BLK)
                        ic = i_
                        if ic >= c1:
                            ic = lim4
                        C._prefetch_l2(x_addr + cutlass.Int64(ic) * cutlass.Int64(16))

        # cross-warp sample reduce
        av = cutlass.Uint32(0xFFFFFFFF)
        cv = cutlass.Uint32(0)
        if lane < cutlass.Int32(NW):
            av = s_wmn[lane]
            cv = s_wmx[lane]
        SMIN = C.invkey(C.warp_min_u32(av))
        SMAX = C.invkey(C.warp_max_u32(cv))

        GMIN = cutlass.Float32(C.SENT_LO)  # sentinels
        GMAX = cutlass.Float32(C.SENT_HI)
        T = cutlass.Float32(_NEG_INF)
        HIC = cutlass.Float32(_NEG_INF)
        w = cutlass.Float32(0.0)
        sok = cutlass.Int32(0)
        if SMP > cutlass.Int32(0):
            if SMAX > SMIN:
                sok = cutlass.Int32(1)
        if sok != cutlass.Int32(0):  # sample histogram
            w = (SMAX - SMIN) * cutlass.Float32(1.0 / 256.0)
            # rcp.approx.ftz.f32 = the CUDA arm's --use_fast_math 1.0f/w
            # (bare MUFU.RCP, no Newton refinement) — bitwise-aligned scale
            sc_s = cute.arch.rcp_approx(w)
            if shas != cutlass.Int32(0):
                for t in cutlass.range_constexpr(4):
                    bq = C.f2s_rz((fsa[t] - SMIN) * sc_s)
                    if bq > cutlass.Int32(NBS - 1):
                        bq = cutlass.Int32(NBS - 1)
                    C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                for t in cutlass.range_constexpr(4):
                    bq = C.f2s_rz((fsb[t] - SMIN) * sc_s)
                    if bq > cutlass.Int32(NBS - 1):
                        bq = cutlass.Int32(NBS - 1)
                    C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
            j = tidx + cutlass.Int32(BLK)  # tail re-loads
            while j < SMP:
                p4 = j * SS2 * cutlass.Int32(2)
                C.ld_g_f32x4(atom128, x_addr, p4, fma_)
                C.ld_g_f32x4(atom128, x_addr, p4 + cutlass.Int32(1), fmb_)
                for t in cutlass.range_constexpr(4):
                    bq = C.f2s_rz((fma_[t] - SMIN) * sc_s)
                    if bq > cutlass.Int32(NBS - 1):
                        bq = cutlass.Int32(NBS - 1)
                    C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                for t in cutlass.range_constexpr(4):
                    bq = C.f2s_rz((fmb_[t] - SMIN) * sc_s)
                    if bq > cutlass.Int32(NBS - 1):
                        bq = cutlass.Int32(NBS - 1)
                    C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                j = j + cutlass.Int32(BLK)
        cute.arch.barrier()  # ---- barrier (sample histogram) ----
        # triple-target ZERO scan: TGT / TGT2 / 2*TGT
        # (THREE = SHD || gated-SPLIT)
        C.scan_cross0(
            s_hist,
            TGT,
            tidx,
            s_res,
            TGT2,
            TGT * cutlass.Int32(2),
            s_hist,
            nb=NBS,
            zero=True,
            two=True,
            three=(self.shd or self.tshg),
        )
        cute.arch.barrier()  # ---- barrier (scan publish) ----

        tot0 = s_res[C.RES_TOT]
        b1v = s_res[C.RES_B]
        if sok != cutlass.Int32(0):
            if tot0 >= TGT:
                T = _fmaf(cutlass.Float32(b1v), w, SMIN)
        Trung = T  # snapshot
        needg = cutlass.Int32(1)  # degenerate sample
        if T > cutlass.Float32(_NEG_INF):
            needg = cutlass.Int32(0)
        if needg != cutlass.Int32(0):
            if cutlass.const_expr(not self.hint_free):
                GMIN, GMAX = C.gather_hint(
                    x_addr, p_addr, k, n, tidx, s_wmn, s_wmx, blk=BLK, kpt=KPT
                )  # 2 barriers inside
            T = GMIN
        if sok != cutlass.Int32(0):  # HIC tighten
            if tot0 >= TGT:
                b2v = s_res[C.RES_B2]
                if b2v >= cutlass.Int32(0):
                    Tk = _fmaf(cutlass.Float32(b2v), w, SMIN)
                    anch = T
                    if cutlass.const_expr(not self.split):
                        anch = C.fmin_f32(T, Trung)
                    d_ = C.fmax_f32(Tk - anch, cutlass.Float32(0.0))
                    HIC = C.fmax_f32(
                        _fmaf(cutlass.Float32(4.0), d_, T), _fmaf(cutlass.Float32(8.0), w, T)
                    )
        if cutlass.const_expr(self.shd or self.tshg):  # TSH floor (+gated SPLIT)
            if tidx == cutlass.Int32(0):
                t5 = cutlass.Float32(_NEG_INF)
                if sok != cutlass.Int32(0):
                    if tot0 >= TGT * cutlass.Int32(2):
                        b3v = s_res[C.RES_B3]
                        if b3v >= cutlass.Int32(0):
                            if T > GMIN:
                                T3 = _fmaf(cutlass.Float32(b3v), w, SMIN)
                                if T3 < T:
                                    t5 = T3
                s_tsh[0] = t5

        if cutlass.const_expr(self.tshg):
            # TSH-FLOOR STAGING: SPLIT has no retry ladder, so staging at a
            # rung that overshoots (count(>=T) < k) would leave the LAST CTA a
            # single-CTA whole-row narrowing.  Stage at the sample's
            # rank-(2*TGT) floor instead: staged population ~aim -> ~2*aim,
            # and the merged histogram contains the k-crossing whenever
            # count(>=TSH) >= k.  TSH miss falls to GMIN/degen unchanged.
            cute.arch.barrier()
            t5s = s_tsh[0]
            # per-row runtime gate (tsh_run, from the varlen prologue)
            if tsh_run != cutlass.Int32(0):
                if t5s > cutlass.Float32(_NEG_INF):
                    if t5s < T:
                        T = t5s

        if cutlass.const_expr(self.psplit or (self.remap and self.probe_sample_max)):
            # The ladder slots are free after the sampling pass. The rescue path may need these
            # CTA-uniform scalars after several full-row scans.
            if tidx == 0:
                s_lad[0] = C.i32_of_f32(Trung)
                s_lad[1] = C.i32_of_f32(w)
                s_lad[2] = C.i32_of_f32(SMAX)
            cute.arch.barrier()

        # ============ attempt loop — MUST NOT unroll ============
        listN = cutlass.Int32(0)
        above = cutlass.Int32(0)
        m = cutlass.Int32(0)
        need = cutlass.Int32(0)
        B = cutlass.Int32(0)
        SC = cutlass.Float32(1.0)
        TF = T
        complete = cutlass.Int32(0)
        valid = cutlass.Int32(0)
        fromg = cutlass.Int32(0)
        alive = cutlass.Int32(1)
        fs_sort = cutlass.Int32(0)  # DET WSEG: 1 -> an atomic-ordered path ran, sort the staging
        if cutlass.const_expr(self.split):
            fs_sort = cutlass.Int32(1)
        wbase = cutlass.Int32(0)
        wend = cutlass.Int32(0)
        wovf = cutlass.Int32(0)
        wany_ovf = cutlass.Int32(0)
        wdense = cutlass.Int32(0)  # DET OVF
        wsegb = wid * cutlass.Int32(WSEG_CAP)  # DET OVF
        p5_cursor = cutlass.Int32(
            0
        )  # DET WSEG hook: 1 -> per-bin cursor emit over the segments (a canonicalizer fixes the order)

        fr = [
            cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(max(U - PFD, 1))
        ]  # explicit batch
        att = cutlass.Int32(0)
        running = cutlass.Int32(1)
        if cutlass.const_expr(self.tie_fix and self.shd):
            # A collapsed sample uses the floor. For a nonuniform sample, keep streaming
            # unless the dominant observed bin already exceeds the crossing-list capacity.
            if n > cutlass.Int32(SCPB):
                if T == cutlass.Float32(C.SENT_LO):
                    running = cutlass.Int32(0)
                elif sok != cutlass.Int32(0):
                    if tot0 >= TGT:
                        if s_res[C.RES_M] > max(tot0 >> Int32(1), Int32(CMPB)):
                            running = cutlass.Int32(0)
        if cutlass.const_expr(self.psplit):
            # Only the final publisher may classify a partitioned row and remap its output.
            if s_ps[1] > cutlass.Int32(1):
                running = cutlass.Int32(1)
            # ROW SPLIT: short rows skip the zero-work ladder and classification: the short-row epilogue below
            # writes every one of their k outputs
            if short != cutlass.Int32(0):
                running = cutlass.Int32(0)
                alive = cutlass.Int32(0)
        while running != cutlass.Int32(0):
            if cutlass.const_expr(not self.split):  # SPLIT never retries (NATT=1)
                if att > cutlass.Int32(0):  # retry reset
                    if cutlass.const_expr(self.pf):
                        # exactness: re-prime pf[] (holds stale roll data)
                        fullsl = cutlass.Int32(0)
                        if (c1 - c0) >= cutlass.Int32(BLK * U):
                            fullsl = cutlass.Int32(1)
                        if fullsl != cutlass.Int32(0):
                            for uu in cutlass.range_constexpr(PFD):
                                C.ld_g_f32x4(
                                    atom128, x_addr, c0 + tidx + cutlass.Int32(uu * BLK), pf[uu]
                                )
                        else:
                            for uu in cutlass.range_constexpr(PFD):
                                i_ = c0 + tidx + cutlass.Int32(uu * BLK)
                                ic = i_
                                if ic >= c1:
                                    ic = lim4
                                C.ld_g_f32x4(atom128, x_addr, ic, pf[uu])
                    if tidx < cutlass.Int32(NBS):
                        s_hist[tidx] = cutlass.Int32(0)
                    if cutlass.const_expr(
                        (not self.split) and self.vstg and self.blk >= 1024
                    ):  # DET WHIST: zero the per-warp histograms
                        for z_ in cutlass.range_constexpr((NW * NBS) // BLK):
                            s_whist[tidx + cutlass.Int32(z_ * BLK)] = cutlass.Int32(0)
                    if tidx == cutlass.Int32(0):
                        s_scal[0] = cutlass.Int32(0)
                    cute.arch.barrier()  # ---- barrier (retry reset) ----

            TF = T  # window
            hi = C.fmax_f32(GMAX, T)
            if HIC > T:
                if HIC < hi:
                    hi = HIC
            WD = (hi - T) * cutlass.Float32(1.0 / 256.0)
            wdok = cutlass.Int32(0)
            if WD > cutlass.Float32(0.0):
                wdok = cutlass.Int32(1)
            if wdok == cutlass.Int32(0):
                WD = cutlass.Float32(1e-30)
            # CUDA compiles its own `1.0f / WD` here to a bare MUFU.RCP
            # (approximate); div.rn's dependent rcp+Newton+CALL chain
            # serializes the attempt prologue. blk==512 ONLY: the
            # (256,8,4,·) family uses the div.rn division below.
            if cutlass.const_expr(self.blk == 512):
                SC = cute.arch.rcp_approx(WD)
            else:
                SC = cutlass.Float32(1.0) / WD

            # ---- P3 row pass ----
            span = c1 - c0
            step = cutlass.Int32(BLK * U)
            nFull = cutlass.Int32(0)
            rem = cutlass.Int32(0)
            if span > cutlass.Int32(0):  # peel
                nFull = span // step
                rem = span - nFull * step
            # _pin_i32: the isfull peel predicate reads nFull every tile iter;
            # unpinned, NVVM re-derives the whole ld.param+shr/sel div chain
            # at the loop head
            nFull = _pin_i32(nFull)
            nIt = nFull
            if rem > cutlass.Int32(0):
                nIt = nIt + cutlass.Int32(1)
            # _pin_i32: stop NVVM re-deriving the ceil-div bound (ld.param n +
            # shr/sel chain) inside the tile-loop condition region per iter
            nIt = _pin_i32(nIt)
            wsegb = wid * cutlass.Int32(WSEG_CAP)  # DET OVF
            wdense = cutlass.Int32(0)
            wbase = wid * cutlass.Int32(
                WSEG_CAP
            )  # DET WSEG: per-attempt segment base / end / overflow
            wend = wbase + cutlass.Int32(WSEG_CAP)
            wovf = cutlass.Int32(0)

            it = cutlass.Int32(0)
            while it < nIt:
                i0 = c0 + it * step + tidx
                M = cutlass.Int32(0)
                isfull = cutlass.Int32(0)
                if it < nFull:
                    isfull = cutlass.Int32(1)
                if isfull != cutlass.Int32(0):  # full body
                    for uu in cutlass.range_constexpr(PFD, U):
                        C.ld_g_f32x4(atom128, x_addr, i0 + cutlass.Int32(uu * BLK), fr[uu - PFD])
                    for uu in cutlass.range_constexpr(U):
                        if cutlass.const_expr(uu < PFD):
                            vv = pf[uu]
                        else:
                            vv = fr[uu - PFD]
                        for q in cutlass.range_constexpr(4):
                            M = M | (cutlass.Int32(vv[q] >= TF) << cutlass.Int32(uu * 4 + q))
                else:  # partial body
                    for uu in cutlass.range_constexpr(PFD, U):
                        i_ = i0 + cutlass.Int32(uu * BLK)
                        ic = i_
                        if ic >= c1:
                            ic = lim4  # clamped address
                        C.ld_g_f32x4(atom128, x_addr, ic, fr[uu - PFD])
                    for uu in cutlass.range_constexpr(U):
                        if cutlass.const_expr(uu < PFD):
                            vv = pf[uu]
                        else:
                            vv = fr[uu - PFD]
                        i_ = i0 + cutlass.Int32(uu * BLK)
                        okq = cutlass.Int32(0)
                        if i_ < c1:
                            okq = cutlass.Int32(1)
                        if okq != cutlass.Int32(0):  # ok-gated (+inf-pad escape)
                            for q in cutlass.range_constexpr(4):
                                M = M | (cutlass.Int32(vv[q] >= TF) << cutlass.Int32(uu * 4 + q))
                if cutlass.const_expr(self.prefill):
                    # the <=lead lead lanes live only in bits 0..lead-1 of the
                    # i0==0 tile (float4 0, thread 0, part 0); clear them so the
                    # reservation, survivor walk and re-reads never see them.
                    if i0 == cutlass.Int32(0):
                        M = M & (cutlass.Int32(-1) << s_lead[0])
                # prefetch roll-forward BEFORE reservation/walk
                if cutlass.const_expr(self.pf):
                    hasnext = cutlass.Int32(0)
                    if it + cutlass.Int32(1) < nIt:
                        hasnext = cutlass.Int32(1)
                    if hasnext != cutlass.Int32(0):
                        j0 = i0 + step
                        infull = cutlass.Int32(0)  # warp-uniform peel
                        if it + cutlass.Int32(1) < nFull:
                            infull = cutlass.Int32(1)
                        if infull != cutlass.Int32(0):
                            for uu in cutlass.range_constexpr(PFD):
                                C.ld_g_f32x4(atom128, x_addr, j0 + cutlass.Int32(uu * BLK), pf[uu])
                        else:
                            for uu in cutlass.range_constexpr(PFD):
                                j_ = j0 + cutlass.Int32(uu * BLK)
                                jc = j_
                                if jc >= c1:
                                    jc = lim4
                                C.ld_g_f32x4(atom128, x_addr, jc, pf[uu])
                if cutlass.const_expr(self.prefetch_next_tile):
                    # Decode streams long rows two tiles ahead. Prefill looks ahead one tile.
                    distance = cutlass.const_expr(1 if self.prefill else 2)
                    fetch = it + cutlass.Int32(distance) < nFull
                    if cutlass.const_expr(not self.prefill):
                        fetch = (nFull > cutlass.Int32(24)) & fetch
                    if fetch:
                        for uu in cutlass.range_constexpr(U):
                            C._prefetch_l2(
                                x_addr
                                + cutlass.Int64(
                                    i0 + cutlass.Int32(distance) * step + cutlass.Int32(uu * BLK)
                                )
                                * cutlass.Int64(16)
                            )
                # warp-aggregated reservation
                cnt = cutlass.Int32(C.popc(M))
                inc = C.warp_incl_scan_add(cnt, lane)
                bpos = cutlass.Int32(0)
                pos = cutlass.Int32(0)
                if cutlass.const_expr(self.split):
                    if lane == cutlass.Int32(31):
                        if inc != cutlass.Int32(0):
                            bpos = C.atomic_add_cta(s_scal.iterator + 0, inc)
                    pos = cute.arch.shuffle_sync(bpos, cutlass.Int32(31)) + (inc - cnt)
                else:  # DET WSEG: per-warp private segment, program order, no atomic
                    pos = wbase + (inc - cnt)
                    wtot_ = cute.arch.shuffle_sync(inc, cutlass.Int32(31))
                    wbase = wbase + wtot_
                    if wbase > wend:
                        wovf = cutlass.Int32(1)
                    if (
                        pos + cnt > wend
                    ):  # a lane whose run crosses the segment end writes the trash slot
                        pos = cutlass.Int32(SCPB)
                # survivor bit-walk, software-pipelined ONE deep;
                # reload X[idx] — do NOT hold the U float4s (spills)
                if M != cutlass.Int32(0):
                    bp = C.ffs_m1(M)
                    M = M & (M - cutlass.Int32(1))
                    idx = (
                        (i0 + (bp >> cutlass.Int32(2)) * cutlass.Int32(BLK)) << cutlass.Int32(2)
                    ) + (bp & cutlass.Int32(3))
                    if cutlass.const_expr(self.vstg and self.blk == 512):
                        xv = _ldg_f32_rs(x_addr, idx, x4_pin)
                    else:
                        xv = C.ldg_f32(x_addr, idx)
                    while M != cutlass.Int32(0):
                        bp2 = C.ffs_m1(M)
                        M = M & (M - cutlass.Int32(1))
                        idx2 = (
                            (i0 + (bp2 >> cutlass.Int32(2)) * cutlass.Int32(BLK))
                            << cutlass.Int32(2)
                        ) + (bp2 & cutlass.Int32(3))
                        if cutlass.const_expr(self.vstg and self.blk == 512):
                            xv2 = _ldg_f32_rs(x_addr, idx2, x4_pin)
                        else:
                            xv2 = C.ldg_f32(x_addr, idx2)
                        pos = self._emitc(
                            xv, idx, pos, TF, SC, hb_pin, cb2_pin, s_hist, s_cbuf, s_cbuf2
                        )
                        idx = idx2
                        xv = xv2
                    pos = self._emitc(
                        xv, idx, pos, TF, SC, hb_pin, cb2_pin, s_hist, s_cbuf, s_cbuf2
                    )
                it = it + cutlass.Int32(1)
            # scalar tail, part 0 only
            i = tidx
            if cutlass.const_expr(self.split):
                i = tidx
                while i < tailn:
                    x = C.ldg_f32(x_addr, tail0 + i)
                    if x >= TF:
                        post = C.atomic_add_cta(s_scal.iterator + 0, cutlass.Int32(1))
                        post = self._emitc(
                            x, tail0 + i, post, TF, SC, hb_pin, cb2_pin, s_hist, s_cbuf, s_cbuf2
                        )
                    i = i + cutlass.Int32(BLK)
            else:  # DET WSEG: warp 0 appends the tail (<= 3 elements) to its own segment, ballot-ordered
                if wid == cutlass.Int32(0):
                    ti = cutlass.Int32(0)
                    tx = cutlass.Float32(_NEG_INF)
                    tsel = cutlass.Int32(0)
                    nt = cutlass.Int32(0)
                    post = cutlass.Int32(0)
                    while ti < tailn:
                        tx = cutlass.Float32(_NEG_INF)
                        tsel = cutlass.Int32(0)
                        if ti + lane < tailn:
                            tx = C.ldg_f32(x_addr, tail0 + ti + lane)
                            if tx >= TF:
                                tsel = cutlass.Int32(1)
                        nt = C.ballot(tsel == cutlass.Int32(1))
                        if tsel == cutlass.Int32(1):
                            post = wbase + cutlass.Int32(
                                C.popc(nt & cutlass.Int32(cute.arch.lanemask_lt()))
                            )
                            if post >= wend:
                                post = cutlass.Int32(SCPB)
                            post = self._emitc(
                                tx,
                                tail0 + ti + lane,
                                post,
                                TF,
                                SC,
                                hb_pin,
                                cb2_pin,
                                s_hist,
                                s_cbuf,
                                s_cbuf2,
                            )
                        wbase = wbase + cutlass.Int32(C.popc(nt))
                        if wbase > wend:
                            wovf = cutlass.Int32(1)
                        ti = ti + cutlass.Int32(32)
                if lane == cutlass.Int32(
                    0
                ):  # publish the warp's count and overflow flag before the row-pass barrier
                    s_wcnt[wid] = wbase - wid * cutlass.Int32(WSEG_CAP)
                    s_wcnt[cutlass.Int32(NW) + wid] = wovf
            cute.arch.barrier()  # ---- barrier (row pass) ----
            if cutlass.const_expr(self.psplit):
                # ROW SPLIT: attempt 0 of a split row -> publish this part; the last part to arrive merges
                ps_np_ = cutlass.Int32(1)
                if att == cutlass.Int32(0):
                    ps_np_ = s_ps[1]
                if ps_np_ > cutlass.Int32(1):
                    _, ps_by, _ = cute.arch.block_idx()
                    self._ps_publish_merge(
                        ws_addr,
                        ps_by,
                        row64,
                        s_ps[0],
                        ps_np_,
                        s_wcnt,
                        s_whist if self.ps_whist else s_hist,
                        s_cbuf2,
                        s_scal,
                        sbase,
                        TF,
                        SC,
                        tidx,
                        lane,
                        wid,
                    )
                    if s_scal[3] != ps_np_ - cutlass.Int32(1):
                        # not the last part: this CTA is done; the zeroed counts / histogram run the verify below as
                        # an empty exhausted ladder (no retry, no output)
                        alive = cutlass.Int32(0)
                        att = cutlass.Int32(NATT - 1)
                    else:
                        # the merger now holds the one-CTA attempt-0 state; later passes (overflow re-pass, retries,
                        # re-sweeps) cover the whole row
                        c0 = cutlass.Int32(0)
                        c1 = n4
                        tailn = n - tail0
                        span = c1 - c0
                        nFull = cutlass.Int32(0)
                        rem = cutlass.Int32(0)
                        if span > cutlass.Int32(0):
                            nFull = span // step
                            rem = span - nFull * step
                        nFull = _pin_i32(nFull)
                        nIt = nFull
                        if rem > cutlass.Int32(0):
                            nIt = nIt + cutlass.Int32(1)
                        nIt = _pin_i32(nIt)
            myn = s_scal[0]

            wany_ovf = cutlass.Int32(0)
            if cutlass.const_expr(
                not self.split
            ):  # DET WSEG: total = sum of the warp counts, overflow = OR of the flags
                myn = cutlass.Int32(0)
                wv_ = cutlass.Int32(0)
                wo_ = cutlass.Int32(0)
                if lane < cutlass.Int32(NW):
                    wv_ = s_wcnt[lane]
                    wo_ = s_wcnt[cutlass.Int32(NW) + lane]
                myn = cutlass.Int32(
                    C.warp_add_i32(wv_)
                )  # redux.sync.add: one instruction instead of a 5-step scan
                wany_ovf = cutlass.Int32(C.ballot(wo_ != cutlass.Int32(0)) != cutlass.Int32(0))
            wdense = cutlass.Int32(0)
            if cutlass.const_expr(not self.split):
                if wany_ovf != cutlass.Int32(0):
                    if myn <= cutlass.Int32(SCPB - alias_res):
                        wdense = cutlass.Int32(1)
                if wdense != cutlass.Int32(0):  # CTA-uniform
                    wi_ = cutlass.Int32(C.warp_incl_scan_add(wv_, lane))
                    wsegb = cute.arch.shuffle_sync(wi_, wid) - cute.arch.shuffle_sync(wv_, wid)
                    wbase = wsegb
                    wend = wsegb + cute.arch.shuffle_sync(wv_, wid)
                    wovf = cutlass.Int32(0)
                    # Exact warp prefixes recover a list that fits the total buffer,
                    # even when an individual fixed segment overflows.
                    if cutlass.const_expr(self.vstg and self.blk >= 1024):
                        z_ = lane
                        while z_ < cutlass.Int32(NBS):
                            s_whist[wid * cutlass.Int32(NBS) + z_] = cutlass.Int32(0)
                            z_ = z_ + cutlass.Int32(32)
                    else:
                        if tidx < cutlass.Int32(NBS):
                            s_hist[tidx] = cutlass.Int32(0)
                    cute.arch.barrier()  # ---- barrier (DET OVF reset) ----
                    if cutlass.const_expr(self.pf):
                        fullsl = cutlass.Int32(0)
                        if (c1 - c0) >= cutlass.Int32(BLK * U):
                            fullsl = cutlass.Int32(1)
                        if fullsl != cutlass.Int32(0):
                            for uu in cutlass.range_constexpr(PFD):
                                C.ld_g_f32x4(
                                    atom128, x_addr, c0 + tidx + cutlass.Int32(uu * BLK), pf[uu]
                                )
                        else:
                            for uu in cutlass.range_constexpr(PFD):
                                i_ = c0 + tidx + cutlass.Int32(uu * BLK)
                                ic = i_
                                if ic >= c1:
                                    ic = lim4
                                C.ld_g_f32x4(atom128, x_addr, ic, pf[uu])
                    it = cutlass.Int32(0)
                    while it < nIt:
                        i0 = c0 + it * step + tidx
                        M = cutlass.Int32(0)
                        isfull = cutlass.Int32(0)
                        if it < nFull:
                            isfull = cutlass.Int32(1)
                        if isfull != cutlass.Int32(0):  # full body
                            for uu in cutlass.range_constexpr(PFD, U):
                                C.ld_g_f32x4(
                                    atom128, x_addr, i0 + cutlass.Int32(uu * BLK), fr[uu - PFD]
                                )
                            for uu in cutlass.range_constexpr(U):
                                if cutlass.const_expr(uu < PFD):
                                    vv = pf[uu]
                                else:
                                    vv = fr[uu - PFD]
                                for q in cutlass.range_constexpr(4):
                                    M = M | (
                                        cutlass.Int32(vv[q] >= TF) << cutlass.Int32(uu * 4 + q)
                                    )
                        else:  # partial body
                            for uu in cutlass.range_constexpr(PFD, U):
                                i_ = i0 + cutlass.Int32(uu * BLK)
                                ic = i_
                                if ic >= c1:
                                    ic = lim4  # clamped address
                                C.ld_g_f32x4(atom128, x_addr, ic, fr[uu - PFD])
                            for uu in cutlass.range_constexpr(U):
                                if cutlass.const_expr(uu < PFD):
                                    vv = pf[uu]
                                else:
                                    vv = fr[uu - PFD]
                                i_ = i0 + cutlass.Int32(uu * BLK)
                                okq = cutlass.Int32(0)
                                if i_ < c1:
                                    okq = cutlass.Int32(1)
                                if okq != cutlass.Int32(0):  # ok-gated (+inf-pad escape)
                                    for q in cutlass.range_constexpr(4):
                                        M = M | (
                                            cutlass.Int32(vv[q] >= TF) << cutlass.Int32(uu * 4 + q)
                                        )
                        if cutlass.const_expr(self.prefill):
                            if i0 == cutlass.Int32(0):
                                M = M & (cutlass.Int32(-1) << s_lead[0])
                        if cutlass.const_expr(self.pf):
                            hasnext = cutlass.Int32(0)
                            if it + cutlass.Int32(1) < nIt:
                                hasnext = cutlass.Int32(1)
                            if hasnext != cutlass.Int32(0):
                                j0 = i0 + step
                                infull = cutlass.Int32(0)  # warp-uniform peel
                                if it + cutlass.Int32(1) < nFull:
                                    infull = cutlass.Int32(1)
                                if infull != cutlass.Int32(0):
                                    for uu in cutlass.range_constexpr(PFD):
                                        C.ld_g_f32x4(
                                            atom128,
                                            x_addr,
                                            j0 + cutlass.Int32(uu * BLK),
                                            pf[uu],
                                        )
                                else:
                                    for uu in cutlass.range_constexpr(PFD):
                                        j_ = j0 + cutlass.Int32(uu * BLK)
                                        jc = j_
                                        if jc >= c1:
                                            jc = lim4
                                        C.ld_g_f32x4(atom128, x_addr, jc, pf[uu])
                        cnt = cutlass.Int32(C.popc(M))
                        inc = C.warp_incl_scan_add(cnt, lane)
                        bpos = cutlass.Int32(0)
                        pos = cutlass.Int32(0)
                        if cutlass.const_expr(self.split):
                            if lane == cutlass.Int32(31):
                                if inc != cutlass.Int32(0):
                                    bpos = C.atomic_add_cta(s_scal.iterator + 0, inc)
                            pos = cute.arch.shuffle_sync(bpos, cutlass.Int32(31)) + (inc - cnt)
                        else:  # DET WSEG: per-warp private segment, program order, no atomic
                            pos = wbase + (inc - cnt)
                            wtot_ = cute.arch.shuffle_sync(inc, cutlass.Int32(31))
                            wbase = wbase + wtot_
                            if wbase > wend:
                                wovf = cutlass.Int32(1)
                            if (
                                pos + cnt > wend
                            ):  # a lane whose run crosses the segment end writes the trash slot
                                pos = cutlass.Int32(SCPB)
                        if M != cutlass.Int32(0):
                            bp = C.ffs_m1(M)
                            M = M & (M - cutlass.Int32(1))
                            idx = (
                                (i0 + (bp >> cutlass.Int32(2)) * cutlass.Int32(BLK))
                                << cutlass.Int32(2)
                            ) + (bp & cutlass.Int32(3))
                            if cutlass.const_expr(self.vstg and self.blk == 512):
                                xv = _ldg_f32_rs(x_addr, idx, x4_pin)
                            else:
                                xv = C.ldg_f32(x_addr, idx)
                            while M != cutlass.Int32(0):
                                bp2 = C.ffs_m1(M)
                                M = M & (M - cutlass.Int32(1))
                                idx2 = (
                                    (i0 + (bp2 >> cutlass.Int32(2)) * cutlass.Int32(BLK))
                                    << cutlass.Int32(2)
                                ) + (bp2 & cutlass.Int32(3))
                                if cutlass.const_expr(self.vstg and self.blk == 512):
                                    xv2 = _ldg_f32_rs(x_addr, idx2, x4_pin)
                                else:
                                    xv2 = C.ldg_f32(x_addr, idx2)
                                pos = self._emitc(
                                    xv,
                                    idx,
                                    pos,
                                    TF,
                                    SC,
                                    hb_pin,
                                    cb2_pin,
                                    s_hist,
                                    s_cbuf,
                                    s_cbuf2,
                                )
                                idx = idx2
                                xv = xv2
                            pos = self._emitc(
                                xv, idx, pos, TF, SC, hb_pin, cb2_pin, s_hist, s_cbuf, s_cbuf2
                            )
                        it = it + cutlass.Int32(1)
                    i = tidx  # DET WSEG: both tail branches define i
                    if cutlass.const_expr(self.split):
                        i = tidx
                        while i < tailn:
                            x = C.ldg_f32(x_addr, tail0 + i)
                            if x >= TF:
                                post = C.atomic_add_cta(s_scal.iterator + 0, cutlass.Int32(1))
                                post = self._emitc(
                                    x,
                                    tail0 + i,
                                    post,
                                    TF,
                                    SC,
                                    hb_pin,
                                    cb2_pin,
                                    s_hist,
                                    s_cbuf,
                                    s_cbuf2,
                                )
                            i = i + cutlass.Int32(BLK)
                    else:  # DET WSEG: warp 0 appends the tail (<= 3 elements) to its own segment, ballot-ordered
                        if wid == cutlass.Int32(0):
                            ti = cutlass.Int32(0)
                            tx = cutlass.Float32(_NEG_INF)
                            tsel = cutlass.Int32(0)
                            nt = cutlass.Int32(0)
                            post = cutlass.Int32(0)
                            while ti < tailn:
                                tx = cutlass.Float32(_NEG_INF)
                                tsel = cutlass.Int32(0)
                                if ti + lane < tailn:
                                    tx = C.ldg_f32(x_addr, tail0 + ti + lane)
                                    if tx >= TF:
                                        tsel = cutlass.Int32(1)
                                nt = C.ballot(tsel == cutlass.Int32(1))
                                if tsel == cutlass.Int32(1):
                                    post = wbase + cutlass.Int32(
                                        C.popc(nt & cutlass.Int32(cute.arch.lanemask_lt()))
                                    )
                                    if post >= wend:
                                        post = cutlass.Int32(SCPB)
                                    post = self._emitc(
                                        tx,
                                        tail0 + ti + lane,
                                        post,
                                        TF,
                                        SC,
                                        hb_pin,
                                        cb2_pin,
                                        s_hist,
                                        s_cbuf,
                                        s_cbuf2,
                                    )
                                wbase = wbase + cutlass.Int32(C.popc(nt))
                                if wbase > wend:
                                    wovf = cutlass.Int32(1)
                                ti = ti + cutlass.Int32(32)
                    cute.arch.barrier()  # ---- barrier (DET OVF re-sweep) ----
            if cutlass.const_expr(
                (not self.split) and (not self.split) and self.vstg and self.blk >= 1024
            ):  # DET WHIST32: CTA histogram = sum of the per-warp u32 histograms
                if tidx < cutlass.Int32(NBS):
                    hs_ = cutlass.Int32(0)
                    for w_ in cutlass.range_constexpr(NW):
                        hs_ = hs_ + s_whist[w_ * NBS + tidx]
                    s_hist[tidx] = hs_
                cute.arch.barrier()  # ---- barrier (DET WHIST reduce) ----
            if cutlass.const_expr(self.split):
                if tidx == cutlass.Int32(0):
                    pgo = cute.make_ptr(
                        cutlass.Int32,
                        goff_addr + row64 * cutlass.Int64(4),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    )
                    s_scal[3] = cutlass.Int32(cute.arch.atomic_add(pgo, myn))
                cute.arch.barrier()  # ---- barrier (slab offset) ----
                base = s_scal[3]
                if myn <= cutlass.Int32(SCPB):  # coalesced publish
                    i = tidx
                    while i < myn:
                        p = base + i
                        if p < cutlass.Int32(GCAP__main):
                            _st_g_u64(gbuf_row + cutlass.Int64(p) * cutlass.Int64(8), s_cbuf2[i])
                        i = i + cutlass.Int32(BLK)
                else:  # overflow re-sweep
                    if tidx == cutlass.Int32(0):
                        s_scal[0] = cutlass.Int32(0)
                    cute.arch.barrier()  # ---- barrier (overflow reset) ----
                    lo2 = c0 << cutlass.Int32(2)
                    hi2 = c1 << cutlass.Int32(2)
                    rtail = tailn
                    if cutlass.const_expr(self.rescue):
                        if base + myn > cutlass.Int32(GCAP__main):
                            # The merge reads the original row when the slabs exceed capacity.
                            hi2 = lo2
                            rtail = cutlass.Int32(0)
                    i = lo2 + tidx
                    while i < hi2:
                        x = C.ldg_f32(x_addr, i)
                        if x >= TF:
                            pq = C.atomic_add_cta(s_scal.iterator + 0, cutlass.Int32(1))
                            p = base + pq
                            if p < cutlass.Int32(GCAP__main):
                                _st_g_u64(
                                    gbuf_row + cutlass.Int64(p) * cutlass.Int64(8),
                                    (cutlass.Uint64(cutlass.Uint32(i)) << cutlass.Uint64(32))
                                    | cutlass.Uint64(C.u32_of_f32(x)),
                                )
                        i = i + cutlass.Int32(BLK)
                    i = tidx  # true tail
                    while i < rtail:
                        x = C.ldg_f32(x_addr, tail0 + i)
                        if x >= TF:
                            pq = C.atomic_add_cta(s_scal.iterator + 0, cutlass.Int32(1))
                            p = base + pq
                            if p < cutlass.Int32(GCAP__main):
                                _st_g_u64(
                                    gbuf_row + cutlass.Int64(p) * cutlass.Int64(8),
                                    (
                                        cutlass.Uint64(cutlass.Uint32(tail0 + i))
                                        << cutlass.Uint64(32)
                                    )
                                    | cutlass.Uint64(C.u32_of_f32(x)),
                                )
                        i = i + cutlass.Int32(BLK)
                cute.arch.barrier()  # ---- barrier (slab publish) ----
                if tidx == cutlass.Int32(0):  # release + RMW
                    C.threadfence_gpu()
                    pdon = cute.make_ptr(
                        cutlass.Int64,
                        gdon_addr + row64 * cutlass.Int64(8),
                        cute.AddressSpace.gmem,
                        assumed_align=8,
                    )
                    s_pk[0] = C.atomic_add_u64_gpu(
                        pdon, cutlass.Int64(1 << 32) + cutlass.Int64(myn)
                    )
                cute.arch.barrier()  # ---- barrier (arrival word) ----
                pk = s_pk[0]
                alive = cutlass.Int32(0)  # last-CTA test
                if cutlass.Int32(pk >> cutlass.Int64(32)) == R - cutlass.Int32(1):
                    alive = cutlass.Int32(1)
                if alive != cutlass.Int32(0):
                    C.threadfence_gpu()  # acquire
                    if tidx == cutlass.Int32(0):  # ZERO-RESTORE
                        _st_g_u32(goff_addr + row64 * cutlass.Int64(4), cutlass.Int32(0))
                        _st_g_u64(gdon_addr + row64 * cutlass.Int64(8), cutlass.Uint64(0))
                    total = cutlass.Int32(pk & cutlass.Int64(0xFFFFFFFF)) + myn
                    if total <= cutlass.Int32(GCAP__main):  # one-pass consume
                        listN = total
                        if total > cutlass.Int32(SCPB - alias_res):  # DET ALIAS
                            fromg = cutlass.Int32(1)
                        i = tidx
                        while i < listN:
                            gvx, gvy = C._ldcg_v2_i32(
                                gbuf_row + cutlass.Int64(i) * cutlass.Int64(8)
                            )
                            if fromg == cutlass.Int32(0):
                                s_cbuf2[i] = (
                                    cutlass.Uint64(cutlass.Uint32(gvy)) << cutlass.Uint64(32)
                                ) | cutlass.Uint64(cutlass.Uint32(gvx))
                            bq = C.f2s_rz((C.f32_of_i32(gvx) - TF) * SC)
                            if bq > cutlass.Int32(NBS - 1):
                                bq = cutlass.Int32(NBS - 1)
                            _red_shared_add1(hb_pin + (bq << cutlass.Int32(2)))
                            i = i + cutlass.Int32(BLK)
                        cute.arch.barrier()  # ---- barrier (slab histogram) ----
                        C.scan_cross0(
                            s_hist,
                            k,
                            tidx,
                            s_res,
                            cutlass.Int32(0),
                            cutlass.Int32(0),
                            s_hist,
                            nb=NBS,
                            zero=False,
                        )
                        cute.arch.barrier()  # ---- barrier (scan publish) ----
                        if s_res[C.RES_TOT] >= k:
                            valid = cutlass.Int32(1)
                            complete = cutlass.Int32(1)
                            above = s_res[C.RES_ABOVE]
                            m = s_res[C.RES_M]
                            need = k - above
                            B = s_res[C.RES_B]
                running = cutlass.Int32(0)  # break (NATT==1)
            else:
                C.scan_cross0(
                    s_hist,
                    k,
                    tidx,
                    s_res,
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    s_hist,
                    nb=NBS,
                    zero=False,
                )
                cute.arch.barrier()  # ---- barrier (verify scan) ----
                tot = s_res[C.RES_TOT]
                acc = cutlass.Int32(0)
                if tot >= k:
                    acc = cutlass.Int32(1)
                if acc != cutlass.Int32(0):  # accept
                    valid = cutlass.Int32(1)
                    complete = cutlass.Int32(0)
                    if myn <= cutlass.Int32(
                        SCPB - alias_res
                    ):  # DET ALIAS: list must stay below the staging alias
                        complete = cutlass.Int32(1)
                    if wany_ovf != cutlass.Int32(
                        0
                    ):  # DET WSEG: a warp segment overflowed -> incomplete list (re-sweep + sort)
                        if wdense == cutlass.Int32(0):  # DET OVF
                            complete = cutlass.Int32(0)
                    listN = myn
                    above = s_res[C.RES_ABOVE]
                    m = s_res[C.RES_M]
                    need = k - above
                    B = s_res[C.RES_B]
                    running = cutlass.Int32(0)
                else:
                    if att == cutlass.Int32(NATT - 1):  # ladder exhausted
                        running = cutlass.Int32(0)
                    else:
                        tshtaken = cutlass.Int32(0)  # TSH retry
                        if cutlass.const_expr(self.shd):
                            if att == cutlass.Int32(0):
                                T5 = s_tsh[0]
                                if T5 > cutlass.Float32(_NEG_INF):
                                    if T5 < TF:
                                        T = T5
                                        tshtaken = cutlass.Int32(1)
                        if tshtaken != cutlass.Int32(0):
                            cute.arch.barrier()  # ---- barrier (TSH retry) ----
                        else:
                            if GMIN == cutlass.Float32(C.SENT_LO):
                                if cutlass.const_expr(not self.hint_free):
                                    GMIN, GMAX = C.gather_hint(
                                        x_addr,
                                        p_addr,
                                        k,
                                        n,
                                        tidx,
                                        s_wmn,
                                        s_wmx,
                                        blk=BLK,
                                        kpt=KPT,
                                    )
                            floorhit = cutlass.Int32(1)
                            if T > GMIN:
                                floorhit = cutlass.Int32(0)
                            if floorhit != cutlass.Int32(0):
                                running = cutlass.Int32(0)
                            else:
                                T = GMIN
                                cute.arch.barrier()  # ---- barrier (floor retry) ----
            att = att + cutlass.Int32(1)

        # ============ classification ============
        if alive != cutlass.Int32(0):
            whole = cutlass.Int32(0)
            if valid != cutlass.Int32(0):
                if need >= m:
                    whole = cutlass.Int32(1)
            lim1 = above
            if whole != cutlass.Int32(0):
                lim1 = above + m
            degen = cutlass.Int32(0)
            if valid == cutlass.Int32(0):
                degen = cutlass.Int32(1)
            if m > cutlass.Int32(CMPB):
                degen = cutlass.Int32(1)
            if cutlass.const_expr(
                not self.split
            ):  # DET WSEG: SPLIT keeps fs_sort a compile-time 1 (foldable epilogue)
                if degen != cutlass.Int32(0):  # degenerate rows keep atomics -> sort
                    fs_sort = cutlass.Int32(1)
                if complete == cutlass.Int32(0):  # incomplete list -> re-sweep with atomics -> sort
                    fs_sort = cutlass.Int32(1)
            mc = cutlass.Int32(0)
            if degen == cutlass.Int32(0):
                mc = m

            if degen == cutlass.Int32(0):
                # ---- P5 cursor emit ----
                if complete != cutlass.Int32(0):
                    if cutlass.const_expr(self.split):
                        i = tidx
                        while i < listN:
                            idv = cutlass.Int32(0)
                            bq = cutlass.Int32(0)
                            xv = cutlass.Float32(0.0)
                            if cutlass.const_expr(self.vstg):
                                vx = cutlass.Int32(0)
                                vy = cutlass.Int32(0)
                                if cutlass.const_expr(self.split):
                                    if fromg != cutlass.Int32(0):
                                        vx, vy = C._ldcg_v2_i32(
                                            gbuf_row + cutlass.Int64(i) * cutlass.Int64(8)
                                        )
                                    else:
                                        pk64 = s_cbuf2[i]
                                        vx = cutlass.Int32(
                                            cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                        )
                                        vy = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                else:
                                    pk64 = s_cbuf2[i]
                                    vx = cutlass.Int32(
                                        cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                    )
                                    vy = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                xv = C.f32_of_i32(vx)
                                idv = vy
                                bq = C.f2s_rz((xv - TF) * SC)
                                if bq > cutlass.Int32(NBS - 1):
                                    bq = cutlass.Int32(NBS - 1)
                            else:
                                wpk = cutlass.Uint32(s_cbuf[i])
                                idv = cutlass.Int32(wpk & cutlass.Uint32(IDXM__main))
                                bq = cutlass.Int32(wpk >> cutlass.Uint32(IDXB__main))
                            if bq >= B:
                                p = C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                                if p < lim1:
                                    if cutlass.const_expr(self.prefill):
                                        out_row[p] = idv - s_lead[0]
                                    else:
                                        out_row[p] = idv
                                else:
                                    if whole == cutlass.Int32(0):
                                        q2 = p - above
                                        if q2 < cutlass.Int32(CMPB):
                                            if cutlass.const_expr(self.vstg):
                                                kk = C.fkey(xv)
                                            else:
                                                kk = C.fkey(C.ldg_f32(x_addr, idv))
                                            s_ck64[q2] = (
                                                cutlass.Uint64(kk) << cutlass.Uint64(32)
                                            ) | cutlass.Uint64(cutlass.Uint32(idv))
                            i = i + cutlass.Int32(BLK)
                    else:
                        i = cutlass.Int32(0)
                        j = lane
                        wseg0 = wsegb
                        wcnt_ = s_wcnt[wid]
                        idv = cutlass.Int32(0)
                        bq = cutlass.Int32(0)
                        xv = cutlass.Float32(0.0)
                        if p5_cursor != cutlass.Int32(
                            0
                        ):  # DET WSEG hook: cursor emit over this warp's segment
                            wseg0 = wsegb
                            wcnt_ = s_wcnt[wid]
                            j = lane
                            i = wseg0
                            while j < wcnt_:
                                i = wseg0 + j
                                idv = cutlass.Int32(0)
                                bq = cutlass.Int32(0)
                                xv = cutlass.Float32(0.0)
                                if cutlass.const_expr(self.vstg):
                                    vx = cutlass.Int32(0)
                                    vy = cutlass.Int32(0)
                                    if cutlass.const_expr(self.split):
                                        if fromg != cutlass.Int32(0):
                                            vx, vy = C._ldcg_v2_i32(
                                                gbuf_row + cutlass.Int64(i) * cutlass.Int64(8)
                                            )
                                        else:
                                            pk64 = s_cbuf2[i]
                                            vx = cutlass.Int32(
                                                cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                            )
                                            vy = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                    else:
                                        pk64 = s_cbuf2[i]
                                        vx = cutlass.Int32(
                                            cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                        )
                                        vy = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                    xv = C.f32_of_i32(vx)
                                    idv = vy
                                    bq = C.f2s_rz((xv - TF) * SC)
                                    if bq > cutlass.Int32(NBS - 1):
                                        bq = cutlass.Int32(NBS - 1)
                                else:
                                    wpk = cutlass.Uint32(s_cbuf[i])
                                    idv = cutlass.Int32(wpk & cutlass.Uint32(IDXM__main))
                                    bq = cutlass.Int32(wpk >> cutlass.Uint32(IDXB__main))
                                if bq >= B:
                                    p = C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                                    if p < lim1:
                                        if cutlass.const_expr(self.prefill):
                                            out_row[p] = idv - s_lead[0]
                                        else:
                                            out_row[p] = idv
                                    else:
                                        if whole == cutlass.Int32(0):
                                            q2 = p - above
                                            if q2 < cutlass.Int32(CMPB):
                                                if cutlass.const_expr(self.vstg):
                                                    kk = C.fkey(xv)
                                                else:
                                                    kk = C.fkey(C.ldg_f32(x_addr, idv))
                                                s_ck64[q2] = (
                                                    cutlass.Uint64(kk) << cutlass.Uint64(32)
                                                ) | cutlass.Uint64(cutlass.Uint32(idv))
                                j = j + cutlass.Int32(32)
                        else:
                            if cutlass.const_expr(self.vstg):  # DET LEAN
                                wcnt_ = s_wcnt[wid]
                                seg_a = _smem_addr_reg(
                                    s_cbuf2.iterator.toint()
                                ) + wsegb * cutlass.Int32(8)
                                wlast_ = cutlass.max(wcnt_ - cutlass.Int32(1), cutlass.Int32(0))
                                orow_a = _smem_addr_reg(out_row.iterator.toint())
                                ck_a = _smem_addr_reg(s_ck64.iterator.toint())
                                trash_a = _smem_addr_reg(s_trash.iterator.toint()) + (
                                    lane << cutlass.Int32(3)
                                )
                                lt_ = cutlass.Int32(cute.arch.lanemask_lt())
                                lead_ = cutlass.Int32(0)
                                if cutlass.const_expr(self.prefill):
                                    lead_ = s_lead[0]
                                dc1 = cutlass.Int32(0)
                                dc2 = cutlass.Int32(0)
                                j0_ = cutlass.Int32(0)
                                jj_ = cutlass.Int32(0)
                                lo_ = cutlass.Int32(0)
                                hi_ = cutlass.Int32(0)
                                bq_ = cutlass.Int32(0)
                                vv_ = cutlass.Int32(0)
                                ac_ = cutlass.Int32(0)
                                cr_ = cutlass.Int32(0)
                                ma_ = cutlass.Int32(0)
                                mc_ = cutlass.Int32(0)
                                sl_ = cutlass.Int32(0)
                                ad_ = cutlass.Int32(0)
                                p1b = cutlass.Int32(0)
                                p2b = cutlass.Int32(0)
                                xv_ = cutlass.Float32(0.0)
                                if cutlass.const_expr(
                                    self.blk >= 1024
                                ):  # DET LEAN+WHIST: counts from the per-warp histogram
                                    bb_ = lane << cutlass.Int32(3)
                                    wh_a = (
                                        _smem_addr_reg(s_whist.iterator.toint())
                                        + wid * cutlass.Int32(NBS * 4)
                                        + (lane << cutlass.Int32(5))
                                    )
                                    hc0_, hc1_ = _lds_v2_u32(wh_a + cutlass.Int32(0))
                                    hc2_, hc3_ = _lds_v2_u32(wh_a + cutlass.Int32(8))
                                    hc4_, hc5_ = _lds_v2_u32(wh_a + cutlass.Int32(16))
                                    hc6_, hc7_ = _lds_v2_u32(wh_a + cutlass.Int32(24))
                                    bq_ = bb_ + cutlass.Int32(0)
                                    dc1 = dc1 + hc0_ * (
                                        cutlass.Int32(bq_ > B) | (cutlass.Int32(bq_ == B) & whole)
                                    )
                                    dc2 = dc2 + hc0_ * (
                                        cutlass.Int32(bq_ == B) & (cutlass.Int32(1) - whole)
                                    )
                                    bq_ = bb_ + cutlass.Int32(1)
                                    dc1 = dc1 + hc1_ * (
                                        cutlass.Int32(bq_ > B) | (cutlass.Int32(bq_ == B) & whole)
                                    )
                                    dc2 = dc2 + hc1_ * (
                                        cutlass.Int32(bq_ == B) & (cutlass.Int32(1) - whole)
                                    )
                                    bq_ = bb_ + cutlass.Int32(2)
                                    dc1 = dc1 + hc2_ * (
                                        cutlass.Int32(bq_ > B) | (cutlass.Int32(bq_ == B) & whole)
                                    )
                                    dc2 = dc2 + hc2_ * (
                                        cutlass.Int32(bq_ == B) & (cutlass.Int32(1) - whole)
                                    )
                                    bq_ = bb_ + cutlass.Int32(3)
                                    dc1 = dc1 + hc3_ * (
                                        cutlass.Int32(bq_ > B) | (cutlass.Int32(bq_ == B) & whole)
                                    )
                                    dc2 = dc2 + hc3_ * (
                                        cutlass.Int32(bq_ == B) & (cutlass.Int32(1) - whole)
                                    )
                                    bq_ = bb_ + cutlass.Int32(4)
                                    dc1 = dc1 + hc4_ * (
                                        cutlass.Int32(bq_ > B) | (cutlass.Int32(bq_ == B) & whole)
                                    )
                                    dc2 = dc2 + hc4_ * (
                                        cutlass.Int32(bq_ == B) & (cutlass.Int32(1) - whole)
                                    )
                                    bq_ = bb_ + cutlass.Int32(5)
                                    dc1 = dc1 + hc5_ * (
                                        cutlass.Int32(bq_ > B) | (cutlass.Int32(bq_ == B) & whole)
                                    )
                                    dc2 = dc2 + hc5_ * (
                                        cutlass.Int32(bq_ == B) & (cutlass.Int32(1) - whole)
                                    )
                                    bq_ = bb_ + cutlass.Int32(6)
                                    dc1 = dc1 + hc6_ * (
                                        cutlass.Int32(bq_ > B) | (cutlass.Int32(bq_ == B) & whole)
                                    )
                                    dc2 = dc2 + hc6_ * (
                                        cutlass.Int32(bq_ == B) & (cutlass.Int32(1) - whole)
                                    )
                                    bq_ = bb_ + cutlass.Int32(7)
                                    dc1 = dc1 + hc7_ * (
                                        cutlass.Int32(bq_ > B) | (cutlass.Int32(bq_ == B) & whole)
                                    )
                                    dc2 = dc2 + hc7_ * (
                                        cutlass.Int32(bq_ == B) & (cutlass.Int32(1) - whole)
                                    )
                                else:
                                    while j0_ < wcnt_:
                                        jj_ = j0_ + lane
                                        lo_, hi_ = _lds_v2_u32(
                                            seg_a + (cutlass.min(jj_, wlast_) << cutlass.Int32(3))
                                        )
                                        xv_ = C.f32_of_i32(lo_)
                                        bq_ = cutlass.min(
                                            C.f2s_rz((xv_ - TF) * SC), cutlass.Int32(NBS - 1)
                                        )
                                        vv_ = cutlass.Int32(jj_ < wcnt_)
                                        ac_ = (
                                            cutlass.Int32(bq_ > B)
                                            | (cutlass.Int32(bq_ == B) & whole)
                                        ) & vv_
                                        cr_ = (
                                            cutlass.Int32(bq_ == B)
                                            & (cutlass.Int32(1) - whole)
                                            & vv_
                                        )
                                        dc1 = dc1 + ac_
                                        dc2 = dc2 + cr_
                                        j0_ = j0_ + cutlass.Int32(32)
                                w1_ = cutlass.Int32(C.warp_add_i32(dc1))
                                w2_ = cutlass.Int32(C.warp_add_i32(dc2))
                                if lane == cutlass.Int32(0):
                                    s_ws[wid] = cutlass.Uint32(w1_)
                                    s_wmn[wid] = cutlass.Uint32(w2_)
                                cute.arch.barrier()  # DET LEAN: warp totals published
                                v1_ = cutlass.Int32(0)
                                v2_ = cutlass.Int32(0)
                                if lane < cutlass.Int32(NW):
                                    v1_ = cutlass.Int32(s_ws[lane])
                                    v2_ = cutlass.Int32(s_wmn[lane])
                                i1_, i2_ = C.warp_incl_scan_add2(v1_, v2_, lane)
                                p1b = cute.arch.shuffle_sync(i1_, wid) - w1_
                                p2b = cute.arch.shuffle_sync(i2_, wid) - w2_
                                j0_ = cutlass.Int32(0)
                                bacc_ = B - whole
                                bcrs_ = B + whole * cutlass.Int32(-1 - B)  # -1 when whole
                                ck_a = ck_a + (p2b << cutlass.Int32(3))
                                orow_a = orow_a + (p1b << cutlass.Int32(2))
                                while (
                                    j0_ < wcnt_
                                ):  # pass 2 (LEAN2): one ballot per class, SEL addresses, no branches
                                    jj_ = j0_ + lane
                                    lo_, hi_ = _lds_v2_u32(
                                        seg_a + (cutlass.min(jj_, wlast_) << cutlass.Int32(3))
                                    )
                                    xv_ = C.f32_of_i32(lo_)
                                    bq_ = cutlass.min(
                                        C.f2s_rz((xv_ - TF) * SC), cutlass.Int32(NBS - 1)
                                    )
                                    if jj_ >= wcnt_:
                                        bq_ = cutlass.Int32(-1)
                                    ma_ = C.ballot(bq_ > bacc_)
                                    mc_ = C.ballot(bq_ == bcrs_)
                                    ad_ = trash_a
                                    if bq_ > bacc_:
                                        ad_ = orow_a + (
                                            cutlass.Int32(C.popc(ma_ & lt_)) << cutlass.Int32(2)
                                        )
                                    _st_s_u32(ad_, cutlass.Uint32(hi_ - lead_))
                                    ad_ = trash_a
                                    if bq_ == bcrs_:
                                        ad_ = ck_a + (
                                            cutlass.Int32(C.popc(mc_ & lt_)) << cutlass.Int32(3)
                                        )
                                    _st_s_v2_u32(ad_, cutlass.Uint32(hi_), C.fkey(xv_))
                                    orow_a = orow_a + (
                                        cutlass.Int32(C.popc(ma_)) << cutlass.Int32(2)
                                    )
                                    ck_a = ck_a + (cutlass.Int32(C.popc(mc_)) << cutlass.Int32(3))
                                    j0_ = j0_ + cutlass.Int32(32)
                            else:
                                wseg0 = wsegb
                                wcnt_ = s_wcnt[wid]
                                dc1 = cutlass.Int32(0)
                                dc2 = cutlass.Int32(0)
                                i = cutlass.Int32(0)
                                idv = cutlass.Int32(0)
                                bq = cutlass.Int32(0)
                                xv = cutlass.Float32(0.0)
                                acc_ = cutlass.Int32(0)
                                crs_ = cutlass.Int32(0)
                                pk64 = cutlass.Int64(0)
                                vx = cutlass.Int32(0)
                                wpk = cutlass.Uint32(0)
                                ma_ = cutlass.Int32(0)
                                mc_ = cutlass.Int32(0)
                                sl_ = cutlass.Int32(0)
                                q2 = cutlass.Int32(0)
                                kk = cutlass.Uint32(0)
                                pw_ = cutlass.Int32(0)
                                bb_ = cutlass.Int32(0)
                                cc_ = cutlass.Int32(0)
                                if cutlass.const_expr(
                                    self.vstg and self.blk >= 1024
                                ):  # DET WHIST: counts from the per-warp histogram
                                    nit_ = (wcnt_ + cutlass.Int32(31)) >> cutlass.Int32(5)
                                    it_ = cutlass.Int32(0)
                                    j = lane
                                    valid_ = cutlass.Int32(0)
                                    pw_ = s_whist[
                                        wid * cutlass.Int32(NBS // 2)
                                        + (lane << cutlass.Int32(2))
                                        + cutlass.Int32(0)
                                    ]
                                    bb_ = (lane << cutlass.Int32(3)) + cutlass.Int32(0)
                                    cc_ = pw_ & cutlass.Int32(0xFFFF)
                                    if bb_ > B:
                                        dc1 = dc1 + cc_
                                    if bb_ == B:
                                        if whole != cutlass.Int32(0):
                                            dc1 = dc1 + cc_
                                        else:
                                            dc2 = dc2 + cc_
                                    bb_ = (lane << cutlass.Int32(3)) + cutlass.Int32(1)
                                    cc_ = cutlass.Int32(cutlass.Uint32(pw_) >> cutlass.Uint32(16))
                                    if bb_ > B:
                                        dc1 = dc1 + cc_
                                    if bb_ == B:
                                        if whole != cutlass.Int32(0):
                                            dc1 = dc1 + cc_
                                        else:
                                            dc2 = dc2 + cc_
                                    pw_ = s_whist[
                                        wid * cutlass.Int32(NBS // 2)
                                        + (lane << cutlass.Int32(2))
                                        + cutlass.Int32(1)
                                    ]
                                    bb_ = (lane << cutlass.Int32(3)) + cutlass.Int32(2)
                                    cc_ = pw_ & cutlass.Int32(0xFFFF)
                                    if bb_ > B:
                                        dc1 = dc1 + cc_
                                    if bb_ == B:
                                        if whole != cutlass.Int32(0):
                                            dc1 = dc1 + cc_
                                        else:
                                            dc2 = dc2 + cc_
                                    bb_ = (lane << cutlass.Int32(3)) + cutlass.Int32(3)
                                    cc_ = cutlass.Int32(cutlass.Uint32(pw_) >> cutlass.Uint32(16))
                                    if bb_ > B:
                                        dc1 = dc1 + cc_
                                    if bb_ == B:
                                        if whole != cutlass.Int32(0):
                                            dc1 = dc1 + cc_
                                        else:
                                            dc2 = dc2 + cc_
                                    pw_ = s_whist[
                                        wid * cutlass.Int32(NBS // 2)
                                        + (lane << cutlass.Int32(2))
                                        + cutlass.Int32(2)
                                    ]
                                    bb_ = (lane << cutlass.Int32(3)) + cutlass.Int32(4)
                                    cc_ = pw_ & cutlass.Int32(0xFFFF)
                                    if bb_ > B:
                                        dc1 = dc1 + cc_
                                    if bb_ == B:
                                        if whole != cutlass.Int32(0):
                                            dc1 = dc1 + cc_
                                        else:
                                            dc2 = dc2 + cc_
                                    bb_ = (lane << cutlass.Int32(3)) + cutlass.Int32(5)
                                    cc_ = cutlass.Int32(cutlass.Uint32(pw_) >> cutlass.Uint32(16))
                                    if bb_ > B:
                                        dc1 = dc1 + cc_
                                    if bb_ == B:
                                        if whole != cutlass.Int32(0):
                                            dc1 = dc1 + cc_
                                        else:
                                            dc2 = dc2 + cc_
                                    pw_ = s_whist[
                                        wid * cutlass.Int32(NBS // 2)
                                        + (lane << cutlass.Int32(2))
                                        + cutlass.Int32(3)
                                    ]
                                    bb_ = (lane << cutlass.Int32(3)) + cutlass.Int32(6)
                                    cc_ = pw_ & cutlass.Int32(0xFFFF)
                                    if bb_ > B:
                                        dc1 = dc1 + cc_
                                    if bb_ == B:
                                        if whole != cutlass.Int32(0):
                                            dc1 = dc1 + cc_
                                        else:
                                            dc2 = dc2 + cc_
                                    bb_ = (lane << cutlass.Int32(3)) + cutlass.Int32(7)
                                    cc_ = cutlass.Int32(cutlass.Uint32(pw_) >> cutlass.Uint32(16))
                                    if bb_ > B:
                                        dc1 = dc1 + cc_
                                    if bb_ == B:
                                        if whole != cutlass.Int32(0):
                                            dc1 = dc1 + cc_
                                        else:
                                            dc2 = dc2 + cc_
                                else:
                                    nit_ = (wcnt_ + cutlass.Int32(31)) >> cutlass.Int32(
                                        5
                                    )  # warp-uniform trip count: ballots need every lane
                                    it_ = cutlass.Int32(0)
                                    j = lane
                                    valid_ = cutlass.Int32(0)
                                    while (
                                        it_ < nit_
                                    ):  # 4 independent iterations per trip: overlaps the shared loads
                                        for uu_ in cutlass.range_constexpr(1):
                                            j = (
                                                (it_ + cutlass.Int32(uu_)) << cutlass.Int32(5)
                                            ) + lane
                                            valid_ = cutlass.Int32(j < wcnt_)
                                            i = wseg0 + j
                                            if valid_ == cutlass.Int32(0):
                                                i = wseg0
                                            idv = cutlass.Int32(0)
                                            bq = cutlass.Int32(0)
                                            xv = cutlass.Float32(0.0)
                                            if cutlass.const_expr(self.vstg):
                                                pk64 = s_cbuf2[i]
                                                vx = cutlass.Int32(
                                                    cutlass.Uint32(
                                                        pk64 & cutlass.Uint64(0xFFFFFFFF)
                                                    )
                                                )
                                                idv = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                                xv = C.f32_of_i32(vx)
                                                bq = C.f2s_rz((xv - TF) * SC)
                                                if bq > cutlass.Int32(NBS - 1):
                                                    bq = cutlass.Int32(NBS - 1)
                                            else:
                                                wpk = cutlass.Uint32(s_cbuf[i])
                                                idv = cutlass.Int32(
                                                    wpk & cutlass.Uint32(IDXM__main)
                                                )
                                                bq = cutlass.Int32(
                                                    wpk >> cutlass.Uint32(IDXB__main)
                                                )
                                                xv = cutlass.Float32(0.0)
                                            acc_ = cutlass.Int32(0)
                                            crs_ = cutlass.Int32(0)
                                            if bq >= B:
                                                if bq > B:
                                                    acc_ = cutlass.Int32(1)
                                                else:
                                                    if whole != cutlass.Int32(0):
                                                        acc_ = cutlass.Int32(1)
                                                    else:
                                                        crs_ = cutlass.Int32(1)
                                            acc_ = acc_ & valid_
                                            crs_ = crs_ & valid_
                                            dc1 = dc1 + acc_
                                            dc2 = dc2 + crs_
                                        it_ = it_ + cutlass.Int32(1)
                                w1_ = C.warp_incl_scan_add(dc1, lane)
                                w2_ = C.warp_incl_scan_add(dc2, lane)
                                if lane == cutlass.Int32(31):
                                    s_ws[wid] = cutlass.Uint32(w1_)
                                    s_wmn[wid] = cutlass.Uint32(w2_)
                                cute.arch.barrier()  # DET WSEG: warp totals published
                                v1_ = cutlass.Int32(0)
                                v2_ = cutlass.Int32(0)
                                if lane < cutlass.Int32(NW):
                                    v1_ = cutlass.Int32(s_ws[lane])
                                    v2_ = cutlass.Int32(s_wmn[lane])
                                i1_, i2_ = C.warp_incl_scan_add2(v1_, v2_, lane)
                                p1b = cute.arch.shuffle_sync(i1_, wid) - cute.arch.shuffle_sync(
                                    v1_, wid
                                )
                                p2b = cute.arch.shuffle_sync(i2_, wid) - cute.arch.shuffle_sync(
                                    v2_, wid
                                )
                                it_ = cutlass.Int32(0)
                                while it_ < nit_:
                                    for uu_ in cutlass.range_constexpr(1):
                                        j = ((it_ + cutlass.Int32(uu_)) << cutlass.Int32(5)) + lane
                                        valid_ = cutlass.Int32(j < wcnt_)
                                        i = wseg0 + j
                                        if valid_ == cutlass.Int32(0):
                                            i = wseg0
                                        idv = cutlass.Int32(0)
                                        bq = cutlass.Int32(0)
                                        xv = cutlass.Float32(0.0)
                                        if cutlass.const_expr(self.vstg):
                                            pk64 = s_cbuf2[i]
                                            vx = cutlass.Int32(
                                                cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                            )
                                            idv = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                            xv = C.f32_of_i32(vx)
                                            bq = C.f2s_rz((xv - TF) * SC)
                                            if bq > cutlass.Int32(NBS - 1):
                                                bq = cutlass.Int32(NBS - 1)
                                        else:
                                            wpk = cutlass.Uint32(s_cbuf[i])
                                            idv = cutlass.Int32(wpk & cutlass.Uint32(IDXM__main))
                                            bq = cutlass.Int32(wpk >> cutlass.Uint32(IDXB__main))
                                            xv = cutlass.Float32(0.0)
                                        acc_ = cutlass.Int32(0)
                                        crs_ = cutlass.Int32(0)
                                        if bq >= B:
                                            if bq > B:
                                                acc_ = cutlass.Int32(1)
                                            else:
                                                if whole != cutlass.Int32(0):
                                                    acc_ = cutlass.Int32(1)
                                                else:
                                                    crs_ = cutlass.Int32(1)
                                        acc_ = acc_ & valid_
                                        crs_ = crs_ & valid_
                                        ma_ = C.ballot(acc_ == cutlass.Int32(1))
                                        mc_ = C.ballot(crs_ == cutlass.Int32(1))
                                        if acc_ != cutlass.Int32(0):
                                            sl_ = p1b + cutlass.Int32(
                                                C.popc(ma_ & cutlass.Int32(cute.arch.lanemask_lt()))
                                            )
                                            if sl_ < lim1:
                                                if cutlass.const_expr(
                                                    self.prefill
                                                ):  # local frame (column - ks)
                                                    out_row[sl_] = idv - s_lead[0]
                                                else:
                                                    out_row[sl_] = idv
                                        if mc_ != cutlass.Int32(
                                            0
                                        ):  # DET WSEG: crossing entries are rare (one bin)
                                            if crs_ != cutlass.Int32(0):
                                                q2 = p2b + cutlass.Int32(
                                                    C.popc(
                                                        mc_ & cutlass.Int32(cute.arch.lanemask_lt())
                                                    )
                                                )
                                                if q2 < cutlass.Int32(CMPB):
                                                    if cutlass.const_expr(self.vstg):
                                                        kk = C.fkey(xv)
                                                    else:
                                                        kk = C.fkey(C.ldg_f32(x_addr, idv))
                                                    s_ck64[q2] = (
                                                        cutlass.Uint64(kk) << cutlass.Uint64(32)
                                                    ) | cutlass.Uint64(cutlass.Uint32(idv))
                                        p1b = p1b + cutlass.Int32(C.popc(ma_))
                                        p2b = p2b + cutlass.Int32(C.popc(mc_))
                                    it_ = it_ + cutlass.Int32(1)
                else:
                    lo2 = c0 << cutlass.Int32(2)
                    hi2 = c1 << cutlass.Int32(2)
                    i0_ = lo2 + tidx
                    while i0_ < hi2 + tailn:
                        i_ = i0_
                        if i0_ >= hi2:
                            i_ = tail0 + (i0_ - hi2)
                        masked = cutlass.Int32(0)
                        if cutlass.const_expr(self.prefill):
                            # skip the <=lead lead lanes (col0-frame positions
                            # 0..lead-1 hold the previous request's finite logits)
                            if i_ < s_lead[0]:
                                masked = cutlass.Int32(1)
                        if masked == cutlass.Int32(0):
                            x = C.ldg_f32(x_addr, i_)
                            if x >= TF:
                                bq = C.f2s_rz((x - TF) * SC)
                                if bq > cutlass.Int32(NBS - 1):
                                    bq = cutlass.Int32(NBS - 1)
                                if bq >= B:
                                    p = C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                                    if p < lim1:
                                        if cutlass.const_expr(self.prefill):
                                            out_row[p] = i_ - s_lead[0]
                                        else:
                                            out_row[p] = i_
                                    else:
                                        if whole == cutlass.Int32(0):
                                            q2 = p - above
                                            if q2 < cutlass.Int32(CMPB):
                                                s_ck64[q2] = (
                                                    cutlass.Uint64(C.fkey(x)) << cutlass.Uint64(32)
                                                ) | cutlass.Uint64(cutlass.Uint32(i_))
                        i0_ = i0_ + cutlass.Int32(BLK)

                # ---- P6 refine ----
                if whole == cutlass.Int32(0):
                    cute.arch.barrier()  # ---- barrier (emit done) ----
                    if mc <= cutlass.Int32(QUADC_CLUS__main):  # O(mc^2) rank
                        warp_quad = cutlass.Int32(0)
                        if warp_quad != cutlass.Int32(0):
                            rank_lane = tidx & cutlass.Int32(31)
                            rank_i = tidx >> cutlass.Int32(5)
                            if rank_i < mc:
                                vote_hi = cutlass.Uint32(0)
                                vote_lo = cutlass.Uint32(0)
                                if rank_lane < mc:
                                    vote64 = cutlass.Uint64(s_ck64[rank_lane])
                                    vote_hi = cutlass.Uint32(vote64 >> cutlass.Uint64(32))
                                    vote_lo = cutlass.Uint32(vote64 & cutlass.Uint64(0xFFFFFFFF))
                                while rank_i < mc:
                                    target_hi = cute.arch.shuffle_sync(vote_hi, rank_i)
                                    target_lo = cute.arch.shuffle_sync(vote_lo, rank_i)
                                    rank_vote = cutlass.Int32(0)
                                    if rank_lane < mc:
                                        if vote_hi > target_hi:
                                            rank_vote = cutlass.Int32(1)
                                        if vote_hi == target_hi and vote_lo > target_lo:
                                            rank_vote = cutlass.Int32(1)
                                    rank_count = C.popc(C.ballot(rank_vote != cutlass.Int32(0)))
                                    if rank_lane == cutlass.Int32(0) and rank_count < need:
                                        result_index = cutlass.Int32(target_lo)
                                        if cutlass.const_expr(self.prefill):
                                            result_index = result_index - s_lead[0]
                                        out_row[above + rank_count] = result_index
                                    rank_i = rank_i + cutlass.Int32(BLK // 32)
                        else:
                            mc2 = mc & cutlass.Int32(~1)
                            i = tidx
                            while i < mc:
                                # Recast loop-carried values to Uint64 before comparison.
                                u64v = s_ck64[i]
                                u64f = (cutlass.Uint64(u64v) | cutlass.Uint64(0xFFFFFFFF)) - (
                                    cutlass.Uint64(u64v) & cutlass.Uint64(0xFFFFFFFF)
                                )
                                r_ = cutlass.Int32(0)
                                jq = cutlass.Int32(0)
                                while jq < mc2:  # ulonglong2 16B reads
                                    vlo, vhi = C._lds_v2_u64(ck_addr + jq * cutlass.Int32(8))
                                    vlf = (cutlass.Uint64(vlo) | cutlass.Uint64(0xFFFFFFFF)) - (
                                        cutlass.Uint64(vlo) & cutlass.Uint64(0xFFFFFFFF)
                                    )
                                    vhf = (cutlass.Uint64(vhi) | cutlass.Uint64(0xFFFFFFFF)) - (
                                        cutlass.Uint64(vhi) & cutlass.Uint64(0xFFFFFFFF)
                                    )
                                    r_ = (
                                        r_
                                        + cutlass.Int32(cutlass.Uint64(vlf) > cutlass.Uint64(u64f))
                                        + cutlass.Int32(cutlass.Uint64(vhf) > cutlass.Uint64(u64f))
                                    )
                                    jq = jq + cutlass.Int32(2)
                                if mc2 < mc:  # odd tail
                                    vtl = cutlass.Uint64(s_ck64[mc2])
                                    vtf = (cutlass.Uint64(vtl) | cutlass.Uint64(0xFFFFFFFF)) - (
                                        cutlass.Uint64(vtl) & cutlass.Uint64(0xFFFFFFFF)
                                    )
                                    r_ = r_ + cutlass.Int32(
                                        cutlass.Uint64(vtf) > cutlass.Uint64(u64f)
                                    )
                                if r_ < need:
                                    idv6 = cutlass.Int32(
                                        cutlass.Uint32(
                                            cutlass.Uint64(u64v) & cutlass.Uint64(0xFFFFFFFF)
                                        )
                                    )
                                    if cutlass.const_expr(self.prefill):
                                        idv6 = idv6 - s_lead[0]
                                    out_row[above + r_] = idv6
                                i = i + cutlass.Int32(BLK)
                    else:
                        if tidx == cutlass.Int32(0):
                            s_kmm[0] = cutlass.Uint32(0xFFFFFFFF)
                            s_kmm[1] = cutlass.Uint32(0)
                        if tidx < cutlass.Int32(NBS):  # cleared ONCE
                            s_hist[tidx] = cutlass.Int32(0)
                        cute.arch.barrier()  # ---- barrier (narrowing init) ----
                        i = tidx
                        while i < mc:
                            kk = cutlass.Uint32(s_ck64[i] >> cutlass.Uint64(32))
                            C.atomic_min_cta(s_kmm.iterator + 0, kk)
                            C.atomic_max_cta(s_kmm.iterator + 1, kk)
                            i = i + cutlass.Int32(BLK)
                        cute.arch.barrier()  # ---- barrier (key range) ----
                        rlo = s_kmm[0]
                        rhi = s_kmm[1]
                        ethr = cutlass.Int64(cutlass.Uint32(rlo))
                        aboveC = cutlass.Int32(0)
                        needC = need
                        mm = mc
                        brk = cutlass.Int32(0)
                        lev = cutlass.Int32(0)
                        while brk == cutlass.Int32(0):  # <=6 levels
                            if needC == mm:
                                ethr = cutlass.Int64(cutlass.Uint32(rlo)) - cutlass.Int64(1)
                                aboveC = aboveC + mm
                                needC = cutlass.Int32(0)
                                brk = cutlass.Int32(1)
                            elif cutlass.Uint32(rlo) >= cutlass.Uint32(rhi):
                                ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                brk = cutlass.Int32(1)
                            elif lev >= cutlass.Int32(6):
                                ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                brk = cutlass.Int32(1)
                            else:
                                d2 = cutlass.Uint32(rhi) - cutlass.Uint32(rlo)
                                b2_ = cutlass.Int32(32) - C.clz_i32(
                                    cutlass.Int32(d2 | cutlass.Uint32(1))
                                )
                                sh2 = b2_ - cutlass.Int32(self.lb)
                                if sh2 < cutlass.Int32(0):
                                    sh2 = cutlass.Int32(0)
                                sh2u = cutlass.Uint32(sh2)
                                i = tidx
                                while i < mc:  # re-bin
                                    uq = cutlass.Uint32(s_ck64[i] >> cutlass.Uint64(32))
                                    if uq >= cutlass.Uint32(rlo):
                                        if uq <= cutlass.Uint32(rhi):
                                            du = (uq - cutlass.Uint32(rlo)) >> sh2u
                                            if du > cutlass.Uint32(NBS - 1):
                                                du = cutlass.Uint32(NBS - 1)
                                            C.atomic_add_cta(
                                                s_hist.iterator + cutlass.Int32(du),
                                                cutlass.Int32(1),
                                            )
                                    i = i + cutlass.Int32(BLK)
                                cute.arch.barrier()  # ---- barrier (level hist) ----
                                C.scan_cross0(
                                    s_hist,
                                    needC,
                                    tidx,
                                    s_res,
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                    s_hist,
                                    nb=NBS,
                                    zero=True,
                                )
                                cute.arch.barrier()  # ---- barrier (level scan) ----
                                aboveC = aboveC + s_res[C.RES_ABOVE]
                                needC = needC - s_res[C.RES_ABOVE]
                                mm = s_res[C.RES_M]
                                sB = s_res[C.RES_B]
                                nlo = cutlass.Uint32(rlo) + (cutlass.Uint32(sB) << sh2u)
                                rhi = _radix_bin_hi(nlo, rhi, sh2u)
                                rlo = nlo
                                lev = lev + cutlass.Int32(1)
                        if tidx == cutlass.Int32(0):
                            s_scal[1] = cutlass.Int32(0)
                            s_scal[2] = cutlass.Int32(0)
                        cute.arch.barrier()  # ---- barrier (emit counters) ----
                        it2 = (mc + cutlass.Int32(BLK - 1)) // cutlass.Int32(BLK)
                        det_lo = cutlass.Uint32(0xFFFFFFFF) - (
                            cutlass.Uint32(n) - cutlass.Uint32(1)
                        )  # ~idx >= 2^32 - n
                        det_hi = cutlass.Uint32(0xFFFFFFFF)
                        det_need = needC
                        det_thr = cutlass.Int64(-1)
                        det_sh = cutlass.Uint32(0)
                        det_ph = cutlass.Int32(1)
                        if needC > cutlass.Int32(0):
                            if mm > needC:
                                det_ph = cutlass.Int32(0)
                        while det_ph <= cutlass.Int32(1):
                            if det_ph == cutlass.Int32(0):
                                det_d = cutlass.Uint32(det_hi) - cutlass.Uint32(det_lo)
                                det_bw = cutlass.Int32(32) - C.clz_i32(
                                    cutlass.Int32(det_d | cutlass.Uint32(1))
                                )
                                det_s = det_bw - cutlass.Int32(self.lb)
                                if det_s < cutlass.Int32(0):
                                    det_s = cutlass.Int32(0)
                                det_sh = cutlass.Uint32(det_s)
                            if cutlass.const_expr(self.split):
                                it = cutlass.Int32(0)
                                while it < it2:  # ballot emit
                                    i = it * cutlass.Int32(BLK) + tidx
                                    p1 = cutlass.Int32(0)
                                    p2 = cutlass.Int32(0)
                                    idv = cutlass.Int32(0)
                                    if i < mc:
                                        w64 = s_ck64[i]
                                        iu = cutlass.Int64(
                                            cutlass.Uint32(w64 >> cutlass.Uint64(32))
                                        )
                                        idv = cutlass.Int32(
                                            cutlass.Uint32(w64 & cutlass.Uint64(0xFFFFFFFF))
                                        )
                                        if iu > ethr:
                                            p1 = cutlass.Int32(1)
                                        if iu == ethr:
                                            det_u = cutlass.Uint32(0xFFFFFFFF) - cutlass.Uint32(idv)
                                            if det_ph == cutlass.Int32(0):
                                                if cutlass.Uint32(det_u) >= cutlass.Uint32(det_lo):
                                                    if cutlass.Uint32(det_u) <= cutlass.Uint32(
                                                        det_hi
                                                    ):
                                                        det_b = (
                                                            cutlass.Uint32(det_u)
                                                            - cutlass.Uint32(det_lo)
                                                        ) >> cutlass.Uint32(det_sh)
                                                        if det_b > cutlass.Uint32(NBS - 1):
                                                            det_b = cutlass.Uint32(NBS - 1)
                                                        C.atomic_add_cta(
                                                            s_hist.iterator + cutlass.Int32(det_b),
                                                            cutlass.Int32(1),
                                                        )
                                            else:
                                                if cutlass.Int64(cutlass.Uint32(det_u)) > det_thr:
                                                    p2 = cutlass.Int32(1)
                                    if det_ph == cutlass.Int32(1):
                                        if cutlass.const_expr(self.prefill):
                                            idv = idv - s_lead[0]
                                        self._ballot_pair_emit(
                                            p1,
                                            p2,
                                            idv,
                                            above,
                                            aboveC,
                                            above + aboveC,
                                            needC,
                                            out_row,
                                            s_scal,
                                            lane,
                                        )
                                    it = it + cutlass.Int32(1)
                            else:
                                dc1 = cutlass.Int32(0)  # DET WSEG: class counts, pass 1
                                dc2 = cutlass.Int32(0)
                                it = cutlass.Int32(0)
                                while it < it2:  # ballot emit
                                    i = it * cutlass.Int32(BLK) + tidx
                                    p1 = cutlass.Int32(0)
                                    p2 = cutlass.Int32(0)
                                    idv = cutlass.Int32(0)
                                    if i < mc:
                                        w64 = s_ck64[i]
                                        iu = cutlass.Int64(
                                            cutlass.Uint32(w64 >> cutlass.Uint64(32))
                                        )
                                        idv = cutlass.Int32(
                                            cutlass.Uint32(w64 & cutlass.Uint64(0xFFFFFFFF))
                                        )
                                        if iu > ethr:
                                            p1 = cutlass.Int32(1)
                                        if iu == ethr:
                                            det_u = cutlass.Uint32(0xFFFFFFFF) - cutlass.Uint32(idv)
                                            if det_ph == cutlass.Int32(0):
                                                if cutlass.Uint32(det_u) >= cutlass.Uint32(det_lo):
                                                    if cutlass.Uint32(det_u) <= cutlass.Uint32(
                                                        det_hi
                                                    ):
                                                        det_b = (
                                                            cutlass.Uint32(det_u)
                                                            - cutlass.Uint32(det_lo)
                                                        ) >> cutlass.Uint32(det_sh)
                                                        if det_b > cutlass.Uint32(NBS - 1):
                                                            det_b = cutlass.Uint32(NBS - 1)
                                                        C.atomic_add_cta(
                                                            s_hist.iterator + cutlass.Int32(det_b),
                                                            cutlass.Int32(1),
                                                        )
                                            else:
                                                if cutlass.Int64(cutlass.Uint32(det_u)) > det_thr:
                                                    p2 = cutlass.Int32(1)
                                    if det_ph == cutlass.Int32(1):
                                        dc1 = dc1 + p1
                                        dc2 = dc2 + p2
                                    it = it + cutlass.Int32(1)
                                if det_ph == cutlass.Int32(1):
                                    s1_, s2_ = C.warp_incl_scan_add2(dc1, dc2, lane)
                                    if lane == cutlass.Int32(31):
                                        s_ws[wid] = cutlass.Uint32(s1_)
                                        s_wmn[wid] = cutlass.Uint32(s2_)
                                    cute.arch.barrier()  # DET WSEG: warp totals published
                                    v1_ = cutlass.Int32(0)
                                    v2_ = cutlass.Int32(0)
                                    if lane < cutlass.Int32(NW):
                                        v1_ = cutlass.Int32(s_ws[lane])
                                        v2_ = cutlass.Int32(s_wmn[lane])
                                    i1_, i2_ = C.warp_incl_scan_add2(v1_, v2_, lane)
                                    p1e = (
                                        cute.arch.shuffle_sync(i1_, wid)
                                        - cute.arch.shuffle_sync(v1_, wid)
                                        + (s1_ - dc1)
                                    )
                                    p2e = (
                                        cute.arch.shuffle_sync(i2_, wid)
                                        - cute.arch.shuffle_sync(v2_, wid)
                                        + (s2_ - dc2)
                                    )
                                    it = cutlass.Int32(0)
                                    while it < it2:
                                        i = it * cutlass.Int32(BLK) + tidx
                                        p1 = cutlass.Int32(0)
                                        p2 = cutlass.Int32(0)
                                        idv = cutlass.Int32(0)
                                        if i < mc:
                                            w64 = s_ck64[i]
                                            iu = cutlass.Int64(
                                                cutlass.Uint32(w64 >> cutlass.Uint64(32))
                                            )
                                            idv = cutlass.Int32(
                                                cutlass.Uint32(w64 & cutlass.Uint64(0xFFFFFFFF))
                                            )
                                            if iu > ethr:
                                                p1 = cutlass.Int32(1)
                                            if iu == ethr:
                                                det_u = cutlass.Uint32(0xFFFFFFFF) - cutlass.Uint32(
                                                    idv
                                                )
                                                if det_ph == cutlass.Int32(0):
                                                    if cutlass.Uint32(det_u) >= cutlass.Uint32(
                                                        det_lo
                                                    ):
                                                        if cutlass.Uint32(det_u) <= cutlass.Uint32(
                                                            det_hi
                                                        ):
                                                            det_b = (
                                                                cutlass.Uint32(det_u)
                                                                - cutlass.Uint32(det_lo)
                                                            ) >> cutlass.Uint32(det_sh)
                                                            if det_b > cutlass.Uint32(NBS - 1):
                                                                det_b = cutlass.Uint32(NBS - 1)
                                                            C.atomic_add_cta(
                                                                s_hist.iterator
                                                                + cutlass.Int32(det_b),
                                                                cutlass.Int32(1),
                                                            )
                                                else:
                                                    if (
                                                        cutlass.Int64(cutlass.Uint32(det_u))
                                                        > det_thr
                                                    ):
                                                        p2 = cutlass.Int32(1)
                                        if cutlass.const_expr(self.prefill):
                                            idv = idv - s_lead[0]
                                        if p1 != cutlass.Int32(0):
                                            if p1e < aboveC:
                                                out_row[above + p1e] = idv
                                            p1e = p1e + cutlass.Int32(1)
                                        if p2 != cutlass.Int32(0):
                                            if p2e < needC:
                                                out_row[above + aboveC + p2e] = idv
                                            p2e = p2e + cutlass.Int32(1)
                                        it = it + cutlass.Int32(1)
                            if det_ph == cutlass.Int32(0):
                                cute.arch.barrier()  # ---- barrier (det level hist) ----
                                C.scan_cross0(
                                    s_hist,
                                    det_need,
                                    tidx,
                                    s_res,
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                    s_hist,
                                    nb=NBS,
                                    zero=True,
                                )
                                cute.arch.barrier()  # ---- barrier (det level scan) ----
                                det_need = det_need - s_res[C.RES_ABOVE]
                                det_m = s_res[C.RES_M]
                                det_bin = s_res[C.RES_B]
                                det_nlo = cutlass.Uint32(det_lo) + (
                                    cutlass.Uint32(det_bin) << cutlass.Uint32(det_sh)
                                )
                                if det_bin != cutlass.Int32(NBS - 1):
                                    det_top = det_nlo + (
                                        (cutlass.Uint32(1) << cutlass.Uint32(det_sh))
                                        - cutlass.Uint32(1)
                                    )
                                    # clamped top edge: the ~index range starts at 2^32 - n,
                                    # so the top bin can wrap past 2^32 - 1
                                    if cutlass.Uint32(det_top) >= cutlass.Uint32(det_nlo):
                                        if cutlass.Uint32(det_top) < cutlass.Uint32(det_hi):
                                            det_hi = det_top
                                det_lo = det_nlo
                                if det_need == det_m:
                                    det_thr = cutlass.Int64(cutlass.Uint32(det_lo)) - cutlass.Int64(
                                        1
                                    )
                                    det_ph = cutlass.Int32(1)
                                elif cutlass.Uint32(det_lo) >= cutlass.Uint32(det_hi):
                                    det_thr = cutlass.Int64(cutlass.Uint32(det_lo)) - cutlass.Int64(
                                        1
                                    )
                                    det_ph = cutlass.Int32(1)
                            else:
                                det_ph = cutlass.Int32(2)
            else:
                dga = cutlass.Int32(0)  # gate: valid && complete
                if valid != cutlass.Int32(0):
                    if complete != cutlass.Int32(0):
                        dga = cutlass.Int32(1)
                if cutlass.const_expr(self.probe_sample_max):
                    # Probe a large top bin before refining its staged ties.
                    if (
                        (valid != cutlass.Int32(0))
                        & (above == cutlass.Int32(0))
                        & (m > k + (k >> cutlass.Int32(1)))
                    ):
                        if cutlass.const_expr(self.staged_final_bin):
                            flag_index = (row64 + cutlass.Int64(1)) * cutlass.Int64(
                                npad
                            ) - cutlass.Int64(1)
                            if n <= k * cutlass.Int32(64) or C.ld_g_i32(
                                logits.iterator.toint(), flag_index
                            ) != cutlass.Int32(0):
                                dga = cutlass.Int32(0)
                        else:
                            dga = cutlass.Int32(0)
                plateau_key = cutlass.Uint32(0x80000000)  # fkey(+0)
                plat = cutlass.Int32(0)  # The verified plateau supplied the entire row.
                plist = cutlass.Int32(
                    0
                )  # PLAT/RESCUE: 1 -> degen A narrows over the staged candidate list
                pabove = cutlass.Int32(
                    0
                )  # PLAT: 1 -> degen B narrows above the plateau key (winners > list cap)
                pG = cutlass.Int32(0)
                if cutlass.const_expr(self.rescue and (SCPB - alias_res) >= self.fused_k):
                    plead = cutlass.Int32(0)
                    if cutlass.const_expr(self.prefill):
                        plead = s_lead[0]
                    pzgo = cutlass.Int32(0)
                    if dga == cutlass.Int32(0):
                        # zero-work short rows run with n = 0, and a window of <= k scores never lands here
                        if n - plead > k:
                            pzgo = cutlass.Int32(1)
                    if pzgo != cutlass.Int32(0):
                        # Count at eight thresholds, then stage the smallest qualifying list.
                        # When the pivot is the k-th score, emit every higher key and fill the
                        # remaining slots with the first matching positions in the valid window.
                        # The original narrowing handles rows whose winners still do not fit.
                        PCAP = SCPB - alias_res  # list entries below the out_row staging alias
                        pwid = tidx >> cutlass.Int32(5)
                        pk0 = cutlass.Uint32(0)
                        has_sample_range = cutlass.Int32(0)
                        if cutlass.const_expr(
                            self.psplit or (self.remap and self.probe_sample_max)
                        ):
                            Trung = C.f32_of_i32(s_lad[0])
                            w = C.f32_of_i32(s_lad[1])
                            SMAX = C.f32_of_i32(s_lad[2])
                        if Trung > cutlass.Float32(_NEG_INF):
                            if w > cutlass.Float32(0.0):
                                has_sample_range = cutlass.Int32(1)
                        if cutlass.const_expr(self.probe_sample_max):
                            # The populated highest bin can contain more equal keys than shared memory holds.
                            # Count against the sample maximum over the whole row before emitting any tie.
                            if (valid != cutlass.Int32(0)) & (above == cutlass.Int32(0)):
                                plateau_key = C.fkey(SMAX)
                                has_sample_range = cutlass.Int32(0)
                        if has_sample_range != cutlass.Int32(0):
                            plo = Trung - cutlass.Float32(16.0) * w
                            phi = Trung + cutlass.Float32(16.0) * w
                            psel = cutlass.Int32(0)  # 1 -> a threshold was found (pkts = its key)
                            pkts = cutlass.Uint32(0)
                            pzit = cutlass.Int32(0)
                            pzrun = cutlass.Int32(1)
                            while pzrun != cutlass.Int32(0):
                                pzst = (phi - plo) * cutlass.Float32(1.0 / 7.0)
                                pkk = [
                                    C.fkey(phi - cutlass.Float32(float(j)) * pzst) for j in range(7)
                                ] + [C.fkey(plo)]
                                if tidx < cutlass.Int32(8):
                                    s_hist[tidx] = cutlass.Int32(0)
                                cute.arch.barrier()  # ---- barrier (RESCUE bins init) ----
                                prr = self._plat_sweep(
                                    atom128,
                                    x_addr,
                                    n,
                                    plead,
                                    tidx,
                                    lane,
                                    s_scal,
                                    s_cbuf,
                                    s_cbuf2,
                                    s_hist,
                                    pkk[0],
                                    pkk[1],
                                    pkk[2],
                                    pkk[3],
                                    pkk[4],
                                    pkk[5],
                                    pkk[6],
                                    pkk[7],
                                    1,
                                    PCAP,
                                )
                                pew_ = C.warp_add_i32(prr[1])
                                if lane == cutlass.Int32(0):
                                    s_wmx[pwid] = cutlass.Uint32(pew_)
                                cute.arch.barrier()  # ---- barrier (RESCUE counts) ----
                                pev_ = cutlass.Int32(0)
                                if lane < cutlass.Int32(NW):
                                    pev_ = cutlass.Int32(s_wmx[lane])
                                pzE = cutlass.Int32(C.warp_add_i32(pev_))
                                pcc = []  # count(key >= t_j) = bins 0..j
                                pcs_ = cutlass.Int32(0)
                                for j in cutlass.range_constexpr(8):
                                    pcs_ = pcs_ + s_hist[j]
                                    pcc.append(pcs_)
                                cute.arch.barrier()  # ---- barrier (RESCUE counts read) ----
                                pjsel = cutlass.Int32(-1)
                                for pjj in cutlass.range_constexpr(
                                    8
                                ):  # smallest j (highest threshold) wins
                                    if pcc[7 - pjj] >= k:
                                        pjsel = cutlass.Int32(7 - pjj)
                                pzrun = cutlass.Int32(0)
                                if pzE * cutlass.Int32(2) > cutlass.Int32(
                                    PCAP
                                ):  # +0 plateau: the PLAT branch
                                    pjsel = cutlass.Int32(-1)
                                if pjsel >= cutlass.Int32(
                                    1
                                ):  # bracket holds the crossing (count(>= phi) < k)
                                    pcsel = cutlass.Int32(0)
                                    for j in cutlass.range_constexpr(1, 8):
                                        if pjsel == cutlass.Int32(j):
                                            pcsel = pcc[j]
                                            pkts = pkk[j]
                                    if pcsel <= cutlass.Int32(PCAP):
                                        psel = cutlass.Int32(1)
                                    elif pzit < cutlass.Int32(
                                        2
                                    ):  # refine inside (t[pjsel], t[pjsel - 1])
                                        for j in cutlass.range_constexpr(1, 8):
                                            if pjsel == cutlass.Int32(j):
                                                plo = (
                                                    (phi - cutlass.Float32(float(j)) * pzst)
                                                    if j < 7
                                                    else plo
                                                )
                                                phi = phi - cutlass.Float32(float(j - 1)) * pzst
                                        pzit = pzit + cutlass.Int32(1)
                                        pzrun = cutlass.Int32(1)
                            if psel != cutlass.Int32(0):
                                if tidx == cutlass.Int32(0):
                                    s_scal[1] = cutlass.Int32(0)  # RESCUE list cursor
                                cute.arch.barrier()  # ---- barrier (RESCUE list init) ----
                                prl = self._plat_sweep(
                                    atom128,
                                    x_addr,
                                    n,
                                    plead,
                                    tidx,
                                    lane,
                                    s_scal,
                                    s_cbuf,
                                    s_cbuf2,
                                    s_hist,
                                    pkts,
                                    pk0,
                                    pk0,
                                    pk0,
                                    pk0,
                                    pk0,
                                    pk0,
                                    pk0,
                                    2,
                                    PCAP,
                                )
                                plw_ = C.warp_add_i32(prl[0])
                                if lane == cutlass.Int32(0):
                                    s_wmn[pwid] = cutlass.Uint32(plw_)
                                cute.arch.barrier()  # ---- barrier (RESCUE list count) ----
                                pla_ = cutlass.Int32(0)
                                if lane < cutlass.Int32(NW):
                                    pla_ = cutlass.Int32(s_wmn[lane])
                                pL = cutlass.Int32(C.warp_add_i32(pla_))
                                if pL >= k:
                                    if pL <= cutlass.Int32(PCAP):
                                        plist = cutlass.Int32(1)
                                        listN = pL
                                        fromg = cutlass.Int32(0)
                                        valid = cutlass.Int32(1)
                                        complete = cutlass.Int32(1)
                                        dga = cutlass.Int32(1)
                        pconst = cutlass.Int32(0)
                        if plist == cutlass.Int32(
                            0
                        ):  # PLAT: no sample range, or the rescue found no list
                            if tidx == cutlass.Int32(0):
                                s_scal[1] = cutlass.Int32(0)  # PLAT list cursor
                                s_kmm[0] = cutlass.Uint32(0)  # 0 iff every valid score == x[plead]
                                s_hist[0] = C.i32_of_f32(C.ldg_f32(x_addr, plead))
                            cute.arch.barrier()  # ---- barrier (PLAT init) ----
                            prp = self._plat_sweep(
                                atom128,
                                x_addr,
                                n,
                                plead,
                                tidx,
                                lane,
                                s_scal,
                                s_cbuf,
                                s_cbuf2,
                                s_hist,
                                plateau_key,
                                pk0,
                                pk0,
                                pk0,
                                pk0,
                                pk0,
                                pk0,
                                pk0,
                                0,
                                PCAP,
                            )
                            pgw = C.warp_add_i32(prp[0])
                            pew = C.warp_add_i32(prp[1])
                            pdw = C.ballot(prp[2] != cutlass.Int32(0))
                            if lane == cutlass.Int32(0):
                                s_wmn[pwid] = cutlass.Uint32(pgw)
                                s_wmx[pwid] = cutlass.Uint32(pew)
                                if pdw != cutlass.Int32(0):
                                    C.atomic_or_cta(s_kmm.iterator + 0, cutlass.Uint32(1))
                            cute.arch.barrier()  # ---- barrier (PLAT counts) ----
                            pga = cutlass.Int32(0)
                            pea = cutlass.Int32(0)
                            if lane < cutlass.Int32(NW):
                                pga = cutlass.Int32(s_wmn[lane])
                                pea = cutlass.Int32(s_wmx[lane])
                            pG = cutlass.Int32(C.warp_add_i32(pga))
                            pE = cutlass.Int32(C.warp_add_i32(pea))
                            if s_kmm[0] == cutlass.Uint32(0):
                                pconst = cutlass.Int32(1)
                                plat = cutlass.Int32(1)
                            if pconst == cutlass.Int32(0):
                                if pG < k:
                                    if pG + pE >= k:
                                        plat = cutlass.Int32(1)
                                if pG >= k:
                                    if pG <= cutlass.Int32(PCAP):
                                        plist = cutlass.Int32(1)
                                        listN = pG
                                        fromg = cutlass.Int32(0)
                                        valid = cutlass.Int32(1)
                                        complete = cutlass.Int32(1)
                                        dga = cutlass.Int32(1)
                                    else:
                                        pabove = cutlass.Int32(1)
                        if plat != cutlass.Int32(0):
                            if pconst != cutlass.Int32(0):
                                pi_ = tidx
                                while pi_ < k:
                                    out_row[pi_] = pi_
                                    pi_ = pi_ + cutlass.Int32(BLK)
                            else:
                                # the G winners first (list order; out_row is canonicalized later)
                                pi_ = tidx
                                while pi_ < pG:
                                    if cutlass.const_expr(self.vstg):
                                        out_row[pi_] = (
                                            cutlass.Int32(s_cbuf2[pi_] >> cutlass.Uint64(32))
                                            - plead
                                        )
                                    else:
                                        out_row[pi_] = (
                                            cutlass.Int32(
                                                cutlass.Uint32(s_cbuf[pi_])
                                                & cutlass.Uint32(IDXM__main)
                                            )
                                            - plead
                                        )
                                    pi_ = pi_ + cutlass.Int32(BLK)
                                # ordered tie scan: thread t holds window positions [tb + t*PTE, tb + (t+1)*PTE)
                                PTE = 8
                                pneed = k - pG
                                pcum = cutlass.Int32(0)
                                ptb = plead  # CTA-uniform tile base
                                prun = cutlass.Int32(1)
                                while prun != cutlass.Int32(0):
                                    pt0 = ptb + tidx * cutlass.Int32(PTE)
                                    pmt = cutlass.Int32(0)
                                    for q in cutlass.range_constexpr(PTE):
                                        pj = pt0 + cutlass.Int32(q)
                                        pjc = pj
                                        if pjc > n - cutlass.Int32(1):
                                            pjc = n - cutlass.Int32(1)
                                        _, at_pivot = self._plateau_compare(
                                            C.ldg_f32(x_addr, pjc), plateau_key
                                        )
                                        pmt = pmt | (
                                            (cutlass.Int32(pj < n) & cutlass.Int32(at_pivot))
                                            << cutlass.Int32(q)
                                        )
                                    ptn = cutlass.Int32(C.popc(pmt))
                                    ptinc = C.warp_incl_scan_add(ptn, lane)
                                    if lane == cutlass.Int32(31):
                                        s_hist[pwid] = ptinc
                                    cute.arch.barrier()  # ---- barrier (PLAT tie scan) ----
                                    ptwv = cutlass.Int32(0)
                                    if lane < cutlass.Int32(NW):
                                        ptwv = s_hist[lane]
                                    ptwi = C.warp_incl_scan_add(ptwv, lane)
                                    ptbase = cute.arch.shuffle_sync(
                                        ptwi, pwid
                                    ) - cute.arch.shuffle_sync(ptwv, pwid)
                                    pttot = cute.arch.shuffle_sync(ptwi, cutlass.Int32(NW - 1))
                                    ptr_ = pcum + ptbase + ptinc - ptn
                                    for q in cutlass.range_constexpr(PTE):
                                        if (
                                            (pmt >> cutlass.Int32(q)) & cutlass.Int32(1)
                                        ) != cutlass.Int32(0):
                                            if ptr_ < pneed:
                                                out_row[pG + ptr_] = pt0 + cutlass.Int32(q) - plead
                                            ptr_ = ptr_ + cutlass.Int32(1)
                                    pcum = pcum + pttot
                                    ptb = ptb + cutlass.Int32(BLK * PTE)
                                    if pcum >= pneed:
                                        prun = cutlass.Int32(0)
                                    if ptb >= n:
                                        prun = cutlass.Int32(0)
                                    cute.arch.barrier()  # ---- barrier (PLAT tie scan reuse) ----
                if dga != cutlass.Int32(0):
                    # ---- degen A: narrowing over STAGED candidates ----
                    if cutlass.const_expr(
                        not self.split
                    ):  # DET WSEG: compact the warp segments into a dense list (rare path)
                        wc_ = cutlass.Int32(0)
                        if lane < cutlass.Int32(NW):
                            wc_ = s_wcnt[lane]
                        wi_ = C.warp_incl_scan_add(wc_, lane)
                        wdst_ = cute.arch.shuffle_sync(wi_, wid) - cute.arch.shuffle_sync(wc_, wid)
                        wcnt_ = s_wcnt[wid]
                        if cutlass.const_expr(self.rescue):
                            if plist != cutlass.Int32(0):  # PLAT: the probe's list is already dense
                                wcnt_ = cutlass.Int32(0)
                        wseg0 = wsegb
                        cw_ = cutlass.Int32(0)
                        j = lane
                        while cw_ < cutlass.Int32(NW):
                            if wid == cw_:
                                j = lane
                                while j < wcnt_:
                                    if cutlass.const_expr(self.vstg):
                                        s_cbuf2[wdst_ + j] = s_cbuf2[wseg0 + j]
                                    else:
                                        s_cbuf[wdst_ + j] = s_cbuf[wseg0 + j]
                                    j = j + cutlass.Int32(32)
                            cute.arch.barrier()  # ---- barrier (DET WSEG compaction step) ----
                            cw_ = cw_ + cutlass.Int32(1)
                    rlo = cutlass.Uint32(0)
                    rhi = cutlass.Uint32(0xFFFFFFFF)
                    above2 = cutlass.Int32(0)
                    need2 = k
                    m2 = listN
                    ethr = cutlass.Int64(0)
                    tie_m = cutlass.Int32(1)
                    if tidx < cutlass.Int32(NBS):
                        s_hist[tidx] = cutlass.Int32(0)
                    cute.arch.barrier()  # ---- barrier (degen A init) ----
                    brk = cutlass.Int32(0)
                    lev = cutlass.Int32(0)
                    while brk == cutlass.Int32(0):  # <=8 levels
                        if need2 == m2:
                            ethr = cutlass.Int64(cutlass.Uint32(rlo)) - cutlass.Int64(1)
                            above2 = above2 + m2
                            need2 = cutlass.Int32(0)
                            tie_m = cutlass.Int32(0)
                            brk = cutlass.Int32(1)
                        elif cutlass.Uint32(rlo) >= cutlass.Uint32(rhi):
                            ethr = cutlass.Int64(cutlass.Uint32(rlo))
                            brk = cutlass.Int32(1)
                        elif lev >= cutlass.Int32(8):
                            ethr = cutlass.Int64(cutlass.Uint32(rlo))
                            brk = cutlass.Int32(1)
                        else:
                            d2 = cutlass.Uint32(rhi) - cutlass.Uint32(rlo)
                            b2_ = cutlass.Int32(32) - C.clz_i32(
                                cutlass.Int32(d2 | cutlass.Uint32(1))
                            )
                            sh2 = b2_ - cutlass.Int32(self.lb)
                            if sh2 < cutlass.Int32(0):
                                sh2 = cutlass.Int32(0)
                            sh2u = cutlass.Uint32(sh2)
                            i = tidx
                            while i < listN:
                                uq = cutlass.Uint32(0)
                                if cutlass.const_expr(self.vstg):
                                    vx = cutlass.Int32(0)
                                    vy = cutlass.Int32(0)
                                    if cutlass.const_expr(self.split):
                                        if fromg != cutlass.Int32(0):
                                            vx, vy = C._ldcg_v2_i32(
                                                gbuf_row + cutlass.Int64(i) * cutlass.Int64(8)
                                            )
                                        else:
                                            pk64 = s_cbuf2[i]
                                            vx = cutlass.Int32(
                                                cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                            )
                                    else:
                                        pk64 = s_cbuf2[i]
                                        vx = cutlass.Int32(
                                            cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                        )
                                    uq = C.fkey_bits(cutlass.Uint32(vx))
                                else:
                                    id0 = cutlass.Int32(
                                        cutlass.Uint32(s_cbuf[i]) & cutlass.Uint32(IDXM__main)
                                    )
                                    uq = C.fkey(C.ldg_f32(x_addr, id0))
                                if uq >= cutlass.Uint32(rlo):
                                    if uq <= cutlass.Uint32(rhi):
                                        du = (uq - cutlass.Uint32(rlo)) >> sh2u
                                        if du > cutlass.Uint32(NBS - 1):
                                            du = cutlass.Uint32(NBS - 1)
                                        C.atomic_add_cta(
                                            s_hist.iterator + cutlass.Int32(du), cutlass.Int32(1)
                                        )
                                i = i + cutlass.Int32(BLK)
                            cute.arch.barrier()  # ---- barrier (level hist) ----
                            C.scan_cross0(
                                s_hist,
                                need2,
                                tidx,
                                s_res,
                                cutlass.Int32(0),
                                cutlass.Int32(0),
                                s_hist,
                                nb=NBS,
                                zero=True,
                            )
                            cute.arch.barrier()  # ---- barrier (level scan) ----
                            above2 = above2 + s_res[C.RES_ABOVE]
                            need2 = need2 - s_res[C.RES_ABOVE]
                            m2 = s_res[C.RES_M]
                            sB = s_res[C.RES_B]
                            nlo = cutlass.Uint32(rlo) + (cutlass.Uint32(sB) << sh2u)
                            if sB != cutlass.Int32(NBS - 1):
                                rhi = nlo + ((cutlass.Uint32(1) << sh2u) - cutlass.Uint32(1))
                            rlo = nlo
                            lev = lev + cutlass.Int32(1)
                    if tidx == cutlass.Int32(0):
                        s_scal[1] = cutlass.Int32(0)
                        s_scal[2] = cutlass.Int32(0)
                    cute.arch.barrier()  # ---- barrier (emit counters) ----
                    nA = k
                    nT = cutlass.Int32(0)
                    if tie_m != cutlass.Int32(0):
                        nA = above2
                        nT = need2
                    it2 = (listN + cutlass.Int32(BLK - 1)) // cutlass.Int32(BLK)
                    det_lo = cutlass.Uint32(0xFFFFFFFF) - (
                        cutlass.Uint32(n) - cutlass.Uint32(1)
                    )  # ~idx >= 2^32 - n
                    det_hi = cutlass.Uint32(0xFFFFFFFF)
                    det_need = need2
                    det_thr = cutlass.Int64(-1)
                    det_sh = cutlass.Uint32(0)
                    det_ph = cutlass.Int32(1)
                    if need2 > cutlass.Int32(0):
                        if m2 > need2:
                            det_ph = cutlass.Int32(0)
                    while det_ph <= cutlass.Int32(1):
                        if det_ph == cutlass.Int32(0):
                            det_d = cutlass.Uint32(det_hi) - cutlass.Uint32(det_lo)
                            det_bw = cutlass.Int32(32) - C.clz_i32(
                                cutlass.Int32(det_d | cutlass.Uint32(1))
                            )
                            det_s = det_bw - cutlass.Int32(self.lb)
                            if det_s < cutlass.Int32(0):
                                det_s = cutlass.Int32(0)
                            det_sh = cutlass.Uint32(det_s)
                        it = cutlass.Int32(0)
                        while it < it2:
                            i = it * cutlass.Int32(BLK) + tidx
                            p1 = cutlass.Int32(0)
                            p2 = cutlass.Int32(0)
                            idv = cutlass.Int32(0)
                            if i < listN:
                                uq = cutlass.Uint32(0)
                                if cutlass.const_expr(self.vstg):
                                    vx = cutlass.Int32(0)
                                    vy = cutlass.Int32(0)
                                    if cutlass.const_expr(self.split):
                                        if fromg != cutlass.Int32(0):
                                            vx, vy = C._ldcg_v2_i32(
                                                gbuf_row + cutlass.Int64(i) * cutlass.Int64(8)
                                            )
                                        else:
                                            pk64 = s_cbuf2[i]
                                            vx = cutlass.Int32(
                                                cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                            )
                                            vy = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                    else:
                                        pk64 = s_cbuf2[i]
                                        vx = cutlass.Int32(
                                            cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                        )
                                        vy = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                    uq = C.fkey_bits(cutlass.Uint32(vx))
                                    idv = vy
                                else:
                                    idv = cutlass.Int32(
                                        cutlass.Uint32(s_cbuf[i]) & cutlass.Uint32(IDXM__main)
                                    )
                                    uq = C.fkey(C.ldg_f32(x_addr, idv))
                                iu = cutlass.Int64(uq)
                                if iu > ethr:
                                    p1 = cutlass.Int32(1)
                                if tie_m != cutlass.Int32(0):
                                    if iu == ethr:
                                        det_u = cutlass.Uint32(0xFFFFFFFF) - cutlass.Uint32(idv)
                                        if det_ph == cutlass.Int32(0):
                                            if cutlass.Uint32(det_u) >= cutlass.Uint32(det_lo):
                                                if cutlass.Uint32(det_u) <= cutlass.Uint32(det_hi):
                                                    det_b = (
                                                        cutlass.Uint32(det_u)
                                                        - cutlass.Uint32(det_lo)
                                                    ) >> cutlass.Uint32(det_sh)
                                                    if det_b > cutlass.Uint32(NBS - 1):
                                                        det_b = cutlass.Uint32(NBS - 1)
                                                    C.atomic_add_cta(
                                                        s_hist.iterator + cutlass.Int32(det_b),
                                                        cutlass.Int32(1),
                                                    )
                                        else:
                                            if cutlass.Int64(cutlass.Uint32(det_u)) > det_thr:
                                                p2 = cutlass.Int32(1)
                            if det_ph == cutlass.Int32(1):
                                if cutlass.const_expr(self.prefill):
                                    idv = idv - s_lead[0]
                                self._ballot_pair_emit(
                                    p1,
                                    p2,
                                    idv,
                                    cutlass.Int32(0),
                                    nA,
                                    nA,
                                    nT,
                                    out_row,
                                    s_scal,
                                    lane,
                                )
                            it = it + cutlass.Int32(1)
                        if det_ph == cutlass.Int32(0):
                            cute.arch.barrier()  # ---- barrier (det level hist) ----
                            C.scan_cross0(
                                s_hist,
                                det_need,
                                tidx,
                                s_res,
                                cutlass.Int32(0),
                                cutlass.Int32(0),
                                s_hist,
                                nb=NBS,
                                zero=True,
                            )
                            cute.arch.barrier()  # ---- barrier (det level scan) ----
                            det_need = det_need - s_res[C.RES_ABOVE]
                            det_m = s_res[C.RES_M]
                            det_bin = s_res[C.RES_B]
                            det_nlo = cutlass.Uint32(det_lo) + (
                                cutlass.Uint32(det_bin) << cutlass.Uint32(det_sh)
                            )
                            if det_bin != cutlass.Int32(NBS - 1):
                                det_top = det_nlo + (
                                    (cutlass.Uint32(1) << cutlass.Uint32(det_sh))
                                    - cutlass.Uint32(1)
                                )
                                # clamped top edge: the ~index range starts at 2^32 - n,
                                # so the top bin can wrap past 2^32 - 1
                                if cutlass.Uint32(det_top) >= cutlass.Uint32(det_nlo):
                                    if cutlass.Uint32(det_top) < cutlass.Uint32(det_hi):
                                        det_hi = det_top
                            det_lo = det_nlo
                            if det_need == det_m:
                                det_thr = cutlass.Int64(cutlass.Uint32(det_lo)) - cutlass.Int64(1)
                                det_ph = cutlass.Int32(1)
                            elif cutlass.Uint32(det_lo) >= cutlass.Uint32(det_hi):
                                det_thr = cutlass.Int64(cutlass.Uint32(det_lo)) - cutlass.Int64(1)
                                det_ph = cutlass.Int32(1)
                        else:
                            det_ph = cutlass.Int32(2)
                else:
                    tie_done = Int32(0)
                    if cutlass.const_expr(self.tie_fix):
                        # rows of one dominant key; the others keep the radix narrowing below
                        if plat == cutlass.Int32(0):
                            tie_done = tie_degen_row(
                                x_addr,
                                n,
                                k,
                                out_row,
                                s_hist,
                                s_res,
                                s_wmn,
                                s_wmx,
                                sbase,
                                tidx,
                                lane,
                                BLK,
                                NBS,
                                self.tie_stg_bytes,
                                2 if self.wide_bitmap_rows else TIE_VU,
                                True,
                            )
                    if tie_done == Int32(0):
                        rlo = cutlass.Uint32(0)
                        rhi = cutlass.Uint32(0xFFFFFFFF)
                        above2 = cutlass.Int32(0)
                        need2 = k
                        # prefill: the genuine window is [lead, n); the <=lead lead
                        # lanes are excluded from the histogram, the emit and the
                        # candidate count so they never join a tie class.
                        lead_db = cutlass.Int32(0)
                        if cutlass.const_expr(self.prefill):
                            lead_db = s_lead[0]
                        m2 = n - lead_db
                        ethr = cutlass.Int64(0)
                        tie_m = cutlass.Int32(1)
                        if tidx < cutlass.Int32(NBS):
                            s_hist[tidx] = cutlass.Int32(0)
                        if tidx == cutlass.Int32(0):
                            s_kmm[0] = cutlass.Uint32(0xFFFFFFFF)
                            s_kmm[1] = cutlass.Uint32(0)
                        cute.arch.barrier()  # ---- barrier (degen B init) ----
                        if cutlass.const_expr(self.rescue):
                            if pabove != cutlass.Int32(
                                0
                            ):  # PLAT: every top-k key is above the plateau (G > list cap)
                                rlo = plateau_key + cutlass.Uint32(1)
                                m2 = pG
                        brk = plat
                        lev = cutlass.Int32(0)
                        while brk == cutlass.Int32(0):  # <=8 levels
                            if need2 == m2:
                                ethr = cutlass.Int64(cutlass.Uint32(rlo)) - cutlass.Int64(1)
                                above2 = above2 + m2
                                need2 = cutlass.Int32(0)
                                tie_m = cutlass.Int32(0)
                                brk = cutlass.Int32(1)
                            elif cutlass.Uint32(rlo) >= cutlass.Uint32(rhi):
                                ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                brk = cutlass.Int32(1)
                            elif lev >= cutlass.Int32(8):
                                ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                brk = cutlass.Int32(1)
                            else:
                                d2 = cutlass.Uint32(rhi) - cutlass.Uint32(rlo)
                                b2_ = cutlass.Int32(32) - C.clz_i32(
                                    cutlass.Int32(d2 | cutlass.Uint32(1))
                                )
                                sh2 = b2_ - cutlass.Int32(self.lb)
                                if sh2 < cutlass.Int32(0):
                                    sh2 = cutlass.Int32(0)
                                sh2u = cutlass.Uint32(sh2)
                                min_uq = cutlass.Uint32(0xFFFFFFFF)
                                max_uq = cutlass.Uint32(0)
                                pn4_db = n >> cutlass.Int32(2)
                                v4_base = cutlass.Int32(0)
                                fv_db = cute.make_rmem_tensor((4,), cutlass.Float32)
                                while v4_base < pn4_db:  # vectorized float4 scan over [0, pn4_db*4)
                                    v4_i = v4_base + tidx
                                    dk0 = cutlass.Int32(-1)
                                    dk1 = cutlass.Int32(-1)
                                    dk2 = cutlass.Int32(-1)
                                    dk3 = cutlass.Int32(-1)
                                    if v4_i < pn4_db:
                                        C.ld_g_f32x4(atom128, x_addr, v4_i, fv_db)
                                        i4_0 = v4_i << cutlass.Int32(2)
                                        for q in cutlass.range_constexpr(4):
                                            q_ok = cutlass.Int32(1)
                                            if cutlass.const_expr(self.prefill):
                                                q_ok = cutlass.Int32(
                                                    (i4_0 + cutlass.Int32(q)) >= lead_db
                                                )
                                            if q_ok != cutlass.Int32(0):
                                                uq = C.fkey(fv_db[q])
                                                if uq >= cutlass.Uint32(rlo):
                                                    if uq <= cutlass.Uint32(rhi):
                                                        if lev == cutlass.Int32(0):
                                                            if uq < min_uq:
                                                                min_uq = uq
                                                            if uq > max_uq:
                                                                max_uq = uq
                                                        du = (uq - cutlass.Uint32(rlo)) >> sh2u
                                                        if du > cutlass.Uint32(NBS - 1):
                                                            du = cutlass.Uint32(NBS - 1)
                                                        if cutlass.const_expr(q == 0):
                                                            dk0 = cutlass.Int32(du)
                                                        elif cutlass.const_expr(q == 1):
                                                            dk1 = cutlass.Int32(du)
                                                        elif cutlass.const_expr(q == 2):
                                                            dk2 = cutlass.Int32(du)
                                                        else:
                                                            dk3 = cutlass.Int32(du)
                                    if _hist_try_add128_cta(
                                        cutlass.Int32(s_hist.iterator.toint()), dk0, dk1, dk2, dk3
                                    ) == cutlass.Int32(0):
                                        _hist_add_warp_coalesced_cta(
                                            cutlass.Int32(s_hist.iterator.toint()), dk0
                                        )
                                        _hist_add_warp_coalesced_cta(
                                            cutlass.Int32(s_hist.iterator.toint()), dk1
                                        )
                                        _hist_add_warp_coalesced_cta(
                                            cutlass.Int32(s_hist.iterator.toint()), dk2
                                        )
                                        _hist_add_warp_coalesced_cta(
                                            cutlass.Int32(s_hist.iterator.toint()), dk3
                                        )
                                    v4_base = v4_base + cutlass.Int32(BLK)
                                # Scalar tail for < 4 scores past pn4_db * 4.
                                i_tl = (pn4_db << cutlass.Int32(2)) + tidx
                                if i_tl < n:
                                    if i_tl >= lead_db:
                                        uq = C.fkey(C.ldg_f32(x_addr, i_tl))
                                        if uq >= cutlass.Uint32(rlo):
                                            if uq <= cutlass.Uint32(rhi):
                                                if lev == cutlass.Int32(0):
                                                    if uq < min_uq:
                                                        min_uq = uq
                                                    if uq > max_uq:
                                                        max_uq = uq
                                                du = (uq - cutlass.Uint32(rlo)) >> sh2u
                                                if du > cutlass.Uint32(NBS - 1):
                                                    du = cutlass.Uint32(NBS - 1)
                                                C.atomic_add_cta(
                                                    s_hist.iterator + cutlass.Int32(du),
                                                    cutlass.Int32(1),
                                                )
                                if lev == cutlass.Int32(0):
                                    wmn_db = cutlass.Uint32(C.warp_min_u32(min_uq))
                                    wmx_db = cutlass.Uint32(C.warp_max_u32(max_uq))
                                    if lane == cutlass.Int32(0):
                                        C.atomic_min_cta(s_kmm.iterator + 0, wmn_db)
                                        C.atomic_max_cta(s_kmm.iterator + 1, wmx_db)
                                cute.arch.barrier()  # ---- barrier (level hist) ----
                                eq_db = cutlass.Int32(0)
                                if lev == cutlass.Int32(0):
                                    kmn_db = s_kmm[0]
                                    if kmn_db == s_kmm[1]:
                                        rlo = kmn_db
                                        rhi = kmn_db
                                        if tidx < cutlass.Int32(NBS):
                                            s_hist[tidx] = cutlass.Int32(0)
                                        eq_db = cutlass.Int32(1)
                                if eq_db == cutlass.Int32(0):
                                    C.scan_cross0(
                                        s_hist,
                                        need2,
                                        tidx,
                                        s_res,
                                        cutlass.Int32(0),
                                        cutlass.Int32(0),
                                        s_hist,
                                        nb=NBS,
                                        zero=True,
                                    )
                                    cute.arch.barrier()  # ---- barrier (level scan) ----
                                    above2 = above2 + s_res[C.RES_ABOVE]
                                    need2 = need2 - s_res[C.RES_ABOVE]
                                    m2 = s_res[C.RES_M]
                                    sB = s_res[C.RES_B]
                                    nlo = cutlass.Uint32(rlo) + (cutlass.Uint32(sB) << sh2u)
                                    if sB != cutlass.Int32(NBS - 1):
                                        ntop = nlo + (
                                            (cutlass.Uint32(1) << sh2u) - cutlass.Uint32(1)
                                        )
                                        # Clamp against uint32 wraparound when rlo starts above 0
                                        # (e.g. probe_sample_max sets rlo = plateau_key + 1).
                                        if cutlass.Uint32(ntop) >= cutlass.Uint32(nlo):
                                            if cutlass.Uint32(ntop) < cutlass.Uint32(rhi):
                                                rhi = ntop
                                    rlo = nlo
                                    lev = lev + cutlass.Int32(1)
                        if tidx == cutlass.Int32(0):
                            s_scal[1] = cutlass.Int32(0)
                            s_scal[2] = cutlass.Int32(0)
                        cute.arch.barrier()  # ---- barrier (emit counters) ----
                        nA = k
                        nT = cutlass.Int32(0)
                        if tie_m != cutlass.Int32(0):
                            nA = above2
                            nT = need2
                        it2 = (n + cutlass.Int32(BLK - 1)) // cutlass.Int32(BLK)
                        det_lo = cutlass.Uint32(0xFFFFFFFF) - (
                            cutlass.Uint32(n) - cutlass.Uint32(1)
                        )  # ~idx >= 2^32 - n
                        det_hi = cutlass.Uint32(0xFFFFFFFF)
                        det_need = need2
                        det_thr = cutlass.Int64(-1)
                        det_sh = cutlass.Uint32(0)
                        det_ph = cutlass.Int32(1)
                        if need2 > cutlass.Int32(0):
                            if m2 > need2:
                                det_ph = cutlass.Int32(0)
                        if cutlass.const_expr(self.rescue):
                            if plat != cutlass.Int32(0):  # PLAT: out_row already holds the row
                                det_ph = cutlass.Int32(2)
                        if det_ph == cutlass.Int32(0):
                            if (
                                m2 == n - lead_db
                            ):  # every valid position ties: emit first need2 positions directly
                                j_eq = tidx
                                while j_eq < need2:
                                    out_row[j_eq] = j_eq
                                    j_eq = j_eq + cutlass.Int32(BLK)
                                det_ph = cutlass.Int32(2)
                        while det_ph <= cutlass.Int32(1):
                            if det_ph == cutlass.Int32(0):
                                det_d = cutlass.Uint32(det_hi) - cutlass.Uint32(det_lo)
                                det_bw = cutlass.Int32(32) - C.clz_i32(
                                    cutlass.Int32(det_d | cutlass.Uint32(1))
                                )
                                det_s = det_bw - cutlass.Int32(self.lb)
                                if det_s < cutlass.Int32(0):
                                    det_s = cutlass.Int32(0)
                                det_sh = cutlass.Uint32(det_s)
                            it = cutlass.Int32(0)
                            while it < it2:
                                i = it * cutlass.Int32(BLK) + tidx
                                p1 = cutlass.Int32(0)
                                p2 = cutlass.Int32(0)
                                det_bk = cutlass.Int32(-1)
                                if i < n:
                                    if i >= lead_db:  # prefill: exclude lead lanes
                                        uq = C.fkey(C.ldg_f32(x_addr, i))
                                        iu = cutlass.Int64(uq)
                                        if iu > ethr:
                                            p1 = cutlass.Int32(1)
                                        if tie_m != cutlass.Int32(0):
                                            if iu == ethr:
                                                det_u = cutlass.Uint32(0xFFFFFFFF) - cutlass.Uint32(
                                                    i
                                                )
                                                if det_ph == cutlass.Int32(0):
                                                    if cutlass.Uint32(det_u) >= cutlass.Uint32(
                                                        det_lo
                                                    ):
                                                        if cutlass.Uint32(det_u) <= cutlass.Uint32(
                                                            det_hi
                                                        ):
                                                            det_b = (
                                                                cutlass.Uint32(det_u)
                                                                - cutlass.Uint32(det_lo)
                                                            ) >> cutlass.Uint32(det_sh)
                                                            if det_b > cutlass.Uint32(NBS - 1):
                                                                det_b = cutlass.Uint32(NBS - 1)
                                                            det_bk = cutlass.Int32(det_b)
                                                else:
                                                    if (
                                                        cutlass.Int64(cutlass.Uint32(det_u))
                                                        > det_thr
                                                    ):
                                                        p2 = cutlass.Int32(1)
                                if det_ph == cutlass.Int32(0):
                                    _hist_add_warp_coalesced_cta(
                                        cutlass.Int32(s_hist.iterator.toint()), det_bk
                                    )
                                else:
                                    self._ballot_pair_emit(
                                        p1,
                                        p2,
                                        i - lead_db,
                                        cutlass.Int32(0),
                                        nA,
                                        nA,
                                        nT,
                                        out_row,
                                        s_scal,
                                        lane,
                                    )
                                it = it + cutlass.Int32(1)
                            if det_ph == cutlass.Int32(0):
                                cute.arch.barrier()  # ---- barrier (det level hist) ----
                                C.scan_cross0(
                                    s_hist,
                                    det_need,
                                    tidx,
                                    s_res,
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                    s_hist,
                                    nb=NBS,
                                    zero=True,
                                )
                                cute.arch.barrier()  # ---- barrier (det level scan) ----
                                det_need = det_need - s_res[C.RES_ABOVE]
                                det_m = s_res[C.RES_M]
                                det_bin = s_res[C.RES_B]
                                det_nlo = cutlass.Uint32(det_lo) + (
                                    cutlass.Uint32(det_bin) << cutlass.Uint32(det_sh)
                                )
                                if det_bin != cutlass.Int32(NBS - 1):
                                    det_top = det_nlo + (
                                        (cutlass.Uint32(1) << cutlass.Uint32(det_sh))
                                        - cutlass.Uint32(1)
                                    )
                                    # clamped top edge: the ~index range starts at 2^32 - n,
                                    # so the top bin can wrap past 2^32 - 1
                                    if cutlass.Uint32(det_top) >= cutlass.Uint32(det_nlo):
                                        if cutlass.Uint32(det_top) < cutlass.Uint32(det_hi):
                                            det_hi = det_top
                                det_lo = det_nlo
                                if det_need == det_m:
                                    det_thr = cutlass.Int64(cutlass.Uint32(det_lo)) - cutlass.Int64(
                                        1
                                    )
                                    det_ph = cutlass.Int32(1)
                                elif cutlass.Uint32(det_lo) >= cutlass.Uint32(det_hi):
                                    det_thr = cutlass.Int64(cutlass.Uint32(det_lo)) - cutlass.Int64(
                                        1
                                    )
                                    det_ph = cutlass.Int32(1)
                            else:
                                det_ph = cutlass.Int32(2)

        # ---- varlen short-row epilogue (production heuristicTopKDecode
        # convention): every valid position is in the top-K — emit identity
        # indices and pad the tail with -1.  The body above ran as a
        # zero-work pass for these rows (n = 0, TGT = INT_MAX) so nothing
        # was written; only part 0 of a SPLIT row emits.
        if short != cutlass.Int32(0):
            if part == cutlass.Int32(0):
                i = tidx
                while i < n_row:
                    out_row[i] = i
                    i = i + cutlass.Int32(BLK)
                j = n_row + tidx
                while j < k:
                    out_row[j] = cutlass.Int32(-1)
                    j = j + cutlass.Int32(BLK)
        if cutlass.const_expr(self.remap):
            if cutlass.const_expr(self.psplit):
                rm_req = s_ps[2]
            else:
                rm_req = row // cutlass.Int32(self.next_n)
        rm_inreg = cutlass.Int32(0)  # REMAP: the emit below already wrote pool indices
        if short == cutlass.Int32(0):
            if alive != cutlass.Int32(0):
                if cutlass.const_expr(
                    self.split or self.asc_emit
                ):  # DET WSEG: SPLIT always sorts/canonicalizes (ASCENDING EMIT: so does a non-SPLIT REMAP launch)
                    fs_sort = cutlass.Int32(1)
                if (fs_sort + p5_cursor) != cutlass.Int32(
                    0
                ):  # DET WSEG/LBM: sort or bitmap; the copy only for segment-ordered rows
                    lbm_use = cutlass.Int32(0)
                    if cutlass.const_expr(self.fused_k >= 2048):  # DET LBM: the bitmap emit
                        LBM_ITEMS = (self.fused_k + self.blk - 1) // self.blk
                        LBM_LOG_BLK = self.blk.bit_length() - 1
                        LBM_WORDS = self.dyn_bytes // 4
                        lbm_vals = cute.make_rmem_tensor((LBM_ITEMS,), cutlass.Int32)
                        if cutlass.const_expr(self.bitmap_log_width):
                            lbm_logw = cutlass.Int32(self.bitmap_log_width)
                        else:
                            lbm_nw = (n + cutlass.Int32(31)) >> cutlass.Int32(5)
                            lbm_logw = cutlass.Int32(32) - C.clz_i32(
                                (lbm_nw - cutlass.Int32(1)) >> cutlass.Int32(LBM_LOG_BLK)
                            )
                            if lbm_logw < cutlass.Int32(2):
                                lbm_logw = cutlass.Int32(2)
                        lbm_W = cutlass.Int32(1) << lbm_logw
                        lbm_G = lbm_W >> cutlass.Int32(2)
                        lbm_use = cutlass.Int32(0)
                        if (lbm_W << cutlass.Int32(LBM_LOG_BLK + 1)) <= cutlass.Int32(
                            LBM_WORDS
                        ):  # bitmap + prefix table
                            if lbm_W <= cutlass.Int32(8):
                                lbm_use = cutlass.Int32(1)
                                # A replay can use more of the physical row than the capture envelope.
                                if cutlass.const_expr(self.bitmap_log_width):
                                    lbm_use = cutlass.Int32(
                                        n <= cutlass.Int32((32 * self.blk) << self.bitmap_log_width)
                                    )
                        if lbm_use != cutlass.Int32(0):
                            cute.arch.barrier()  # ---- barrier (DET LBM: every emit into out_row has landed) ----
                            for item in cutlass.range_constexpr(LBM_ITEMS):
                                lbm_vals[item] = cutlass.Int32(-1)
                                lbm_dst = tidx + cutlass.Int32(item * self.blk)
                                if lbm_dst < cutlass.Int32(self.fused_k):
                                    lbm_vals[item] = out_row[lbm_dst]
                            cute.arch.barrier()  # ---- barrier (DET LBM: staged ids in registers, blob dead) ----
                            lbm_wid = tidx >> cutlass.Int32(5)
                            lbm_zero = cutlass.Int32(0)
                            lbm_g = cutlass.Int32(0)
                            lbm_vec = sbase + (
                                tidx << cutlass.Int32(4)
                            )  # this thread's vector in group 0
                            while lbm_g < lbm_G:
                                _sts_v4_u32_same(
                                    lbm_vec + (lbm_g << cutlass.Int32(LBM_LOG_BLK + 4)),
                                    lbm_zero,
                                )
                                lbm_g = lbm_g + cutlass.Int32(1)
                            cute.arch.barrier()  # ---- barrier (DET LBM clear) ----
                            if cutlass.const_expr(not False):
                                for item in cutlass.range_constexpr(LBM_ITEMS):
                                    lbm_v = lbm_vals[item]
                                    if lbm_v >= cutlass.Int32(0):
                                        lbm_w = lbm_v >> cutlass.Int32(5)
                                        lbm_j = lbm_w & (lbm_W - cutlass.Int32(1))
                                        lbm_t = lbm_w >> lbm_logw
                                        lbm_a = (
                                            sbase
                                            + (
                                                (
                                                    (
                                                        (lbm_j >> cutlass.Int32(2))
                                                        << cutlass.Int32(LBM_LOG_BLK)
                                                    )
                                                    + lbm_t
                                                )
                                                << cutlass.Int32(4)
                                            )
                                            + ((lbm_j & cutlass.Int32(3)) << cutlass.Int32(2))
                                        )
                                        _red_shared_or(
                                            lbm_a,
                                            cutlass.Int32(1) << (lbm_v & cutlass.Int32(31)),
                                        )
                            cute.arch.barrier()  # ---- barrier (DET LBM set) ----
                            lbm_tot = cutlass.Int32(0)
                            lbm_g = cutlass.Int32(0)
                            lbm_w0 = cutlass.Int32(0)
                            lbm_w1 = cutlass.Int32(0)
                            lbm_w2 = cutlass.Int32(0)
                            lbm_w3 = cutlass.Int32(0)
                            while lbm_g < lbm_G:
                                lbm_w0, lbm_w1, lbm_w2, lbm_w3 = _lds_v4_u32(
                                    lbm_vec + (lbm_g << cutlass.Int32(LBM_LOG_BLK + 4))
                                )
                                lbm_tot = (
                                    lbm_tot
                                    + cutlass.Int32(C.popc(lbm_w0))
                                    + cutlass.Int32(C.popc(lbm_w1))
                                    + cutlass.Int32(C.popc(lbm_w2))
                                    + cutlass.Int32(C.popc(lbm_w3))
                                )
                                lbm_g = lbm_g + cutlass.Int32(1)
                            lbm_inc = C.warp_incl_scan_add(lbm_tot, lane)
                            if lane == cutlass.Int32(31):
                                s_ws[lbm_wid] = cutlass.Uint32(lbm_inc)
                            cute.arch.barrier()  # ---- barrier (DET LBM warp totals) ----
                            lbm_v1 = cutlass.Int32(0)
                            if lane < cutlass.Int32(NW):
                                lbm_v1 = cutlass.Int32(s_ws[lane])
                            lbm_i1 = C.warp_incl_scan_add(lbm_v1, lane)
                            lbm_pos = (
                                cute.arch.shuffle_sync(lbm_i1, lbm_wid)
                                - cute.arch.shuffle_sync(lbm_v1, lbm_wid)
                                + (lbm_inc - lbm_tot)
                            )
                            lbm_run = lbm_pos
                            lbm_g = cutlass.Int32(0)
                            lbm_p0 = cutlass.Int32(0)
                            lbm_p1 = cutlass.Int32(0)
                            lbm_p2 = cutlass.Int32(0)
                            lbm_p3 = cutlass.Int32(0)
                            lbm_pfx = lbm_W << cutlass.Int32(
                                LBM_LOG_BLK + 2
                            )  # byte offset of the prefix table (W*BLK words)
                            while lbm_g < lbm_G:
                                lbm_w0, lbm_w1, lbm_w2, lbm_w3 = _lds_v4_u32(
                                    lbm_vec + (lbm_g << cutlass.Int32(LBM_LOG_BLK + 4))
                                )
                                lbm_p0 = lbm_run
                                lbm_p1 = lbm_p0 + cutlass.Int32(C.popc(lbm_w0))
                                lbm_p2 = lbm_p1 + cutlass.Int32(C.popc(lbm_w1))
                                lbm_p3 = lbm_p2 + cutlass.Int32(C.popc(lbm_w2))
                                lbm_run = lbm_p3 + cutlass.Int32(C.popc(lbm_w3))
                                _sts_v4_u32(
                                    lbm_vec + lbm_pfx + (lbm_g << cutlass.Int32(LBM_LOG_BLK + 4)),
                                    lbm_p0,
                                    lbm_p1,
                                    lbm_p2,
                                    lbm_p3,
                                )
                                lbm_g = lbm_g + cutlass.Int32(1)
                            cute.arch.barrier()  # ---- barrier (DET LBM prefix table) ----
                            if cutlass.const_expr(not False):
                                for item in cutlass.range_constexpr(LBM_ITEMS):
                                    lbm_v = lbm_vals[item]
                                    if lbm_v >= cutlass.Int32(0):
                                        lbm_w = lbm_v >> cutlass.Int32(5)
                                        lbm_j = lbm_w & (lbm_W - cutlass.Int32(1))
                                        lbm_t = lbm_w >> lbm_logw
                                        lbm_pw = (
                                            (
                                                (
                                                    (lbm_j >> cutlass.Int32(2))
                                                    << cutlass.Int32(LBM_LOG_BLK)
                                                )
                                                + lbm_t
                                            )
                                            << cutlass.Int32(2)
                                        ) + (lbm_j & cutlass.Int32(3))
                                        lbm_word = s_lbm[lbm_pw]
                                        lbm_pos = s_lbm[
                                            (lbm_W << cutlass.Int32(LBM_LOG_BLK)) + lbm_pw
                                        ] + cutlass.Int32(
                                            C.popc(
                                                lbm_word
                                                & (
                                                    (
                                                        cutlass.Int32(1)
                                                        << (lbm_v & cutlass.Int32(31))
                                                    )
                                                    - cutlass.Int32(1)
                                                )
                                            )
                                        )
                                        if lbm_pos < cutlass.Int32(self.fused_k):
                                            if cutlass.const_expr(self.remap):
                                                out[row, lbm_pos] = paged_pool_index(
                                                    lbm_v,
                                                    pre_idx,
                                                    rm_req,
                                                    rm_bs,
                                                    rm_maxb,
                                                    rm_sf,
                                                    rm_loff,
                                                )
                                            else:
                                                out[row, lbm_pos] = lbm_v
                            if cutlass.const_expr(self.remap):
                                rm_inreg = cutlass.Int32(1)
                    if lbm_use == cutlass.Int32(0):
                        if cutlass.const_expr(
                            self.split
                        ):  # DET WIDE SORT: 1024-thread subgroup on the SPLIT merge CTA
                            fused_canonical_store_wide(
                                out_row, out[row, None], tidx, self.blk, self.fused_k
                            )
                        else:
                            fused_canonical_store(
                                out_row, out[row, None], tidx, self.blk, self.fused_k
                            )
                else:
                    cute.arch.barrier()
                    for item in cutlass.range_constexpr((self.fused_k + self.blk - 1) // self.blk):
                        dst = tidx + cutlass.Int32(item * self.blk)
                        if dst < cutlass.Int32(self.fused_k):
                            out[row, dst] = out_row[dst]
        else:
            if part == cutlass.Int32(0):
                cute.arch.barrier()
                for item in cutlass.range_constexpr((self.fused_k + self.blk - 1) // self.blk):
                    dst = tidx + cutlass.Int32(item * self.blk)
                    if dst < cutlass.Int32(self.fused_k):
                        out[row, dst] = out_row[dst]
        if cutlass.const_expr(self.remap):
            # REMAP: the bitmap emit stores pool indices from registers; after any other emit the CTA that wrote
            # the row (the SPLIT merge CTA, or part 0 of a short row) rewrites it in place (paged_pool_index).
            rm_writer = cutlass.Int32(0)
            if short == cutlass.Int32(0):
                if alive != cutlass.Int32(0):
                    rm_writer = cutlass.Int32(1)
            else:
                if part == cutlass.Int32(0):
                    rm_writer = cutlass.Int32(1)
            if rm_inreg != cutlass.Int32(0):
                rm_writer = cutlass.Int32(0)  # the bitmap emit stored pool indices from registers
            if rm_writer != cutlass.Int32(0):
                cute.arch.barrier()  # ---- barrier (REMAP: every emit into out[row] has landed) ----
                for item in cutlass.range_constexpr((self.fused_k + self.blk - 1) // self.blk):
                    dst = tidx + cutlass.Int32(item * self.blk)
                    if dst < cutlass.Int32(self.fused_k):
                        out[row, dst] = paged_pool_index(
                            out[row, dst], pre_idx, rm_req, rm_bs, rm_maxb, rm_sf, rm_loff
                        )

    kern = kernel

    # ------------------------------------------------------------------
    # host launcher (grid dim3(R, b); MINB wall via min_blocks_per_mp)
    # ------------------------------------------------------------------
    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        pre_idx: cute.Tensor,
        out: cute.Tensor,
        ws: cute.Tensor,
        n: cutlass.Int32,
        npad: cutlass.Int32,
        k: cutlass.Int32,
        scap_dead: cutlass.Int32,
        cmp_dead: cutlass.Int32,
        R: cutlass.Int32,
        SMP: cutlass.Int32,
        TGT: cutlass.Int32,
        Q: cutlass.Int32,
        SS2: cutlass.Int32,
        TGT2: cutlass.Int32,
        kv_lens: cute.Tensor,
        aim_base: cutlass.Int32,
        sfac: cutlass.Int32,
        amin: cutlass.Int32,
        sd_en: cutlass.Int32,
        tsh_en: cutlass.Int32,
        stream,
    ):
        b = logits.shape[0]
        if cutlass.const_expr(self.psplit):
            b = scap_dead  # ROW SPLIT: the launch's CTA count rides the dead scap slot
        self.kernel(
            logits,
            pre_idx,
            out,
            ws,
            n,
            npad,
            k,
            scap_dead,
            cmp_dead,
            R,
            SMP,
            TGT,
            Q,
            SS2,
            TGT2,
            kv_lens,
            aim_base,
            sfac,
            amin,
            sd_en,
            tsh_en,
        ).launch(
            grid=(R, b, 1),
            block=(self.blk, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.minb,
            use_pdl=True,
        )


# ---------------------------------------------------------------------------
# compile cache + torch-facing entry
# ---------------------------------------------------------------------------
GvrMainKernel.kernel.set_name_prefix(
    GvrMainKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

_COMPILE_CACHE = {}


def get_compiled(
    tpl: tuple,
    hint_free: bool = False,
    prefill: bool = False,
    fused_k: int = 0,
    remap: bool = False,
    bitmap_log_width: int = 0,
    wide_bitmap_rows: bool = False,
    psplit: bool = False,
    ps_guard: int = 1,
    probe_sample_max: bool = False,
    short_request_guard: bool = False,
    prefetch_next_tile: bool = False,
    main_kernel: type | None = None,
) -> Any:
    """Launcher of the gvr_main variant for the constexpr tuple
    tpl = (BLK, U, MINB, NBS, KPT, SPLIT, TSHG, NEXT_N, CR_SHIFT, R_CONST)
    (the TSHG slot is ignored: the TSH machinery is compiled in whenever SPLIT
    and gated per row at runtime).

    A log width of 0 selects the bitmap at runtime. Fixed log widths of 2 and 3
    check each live row before use. ``wide_bitmap_rows`` selects the prefetch
    and tie-scan settings for envelopes wider than the fixed bitmap. Under a
    1M envelope the bitmap saves 1.3-1.7 us up to 262k scores per row and
    costs 0.1 us above that range. Both emitters return the same ascending
    indices. A remap launch takes the EARLY RELEASE build when
    ``enable_early_release`` is on at the call."""

    bitmap_log_width = operator.index(bitmap_log_width)
    if bitmap_log_width not in (0, 2, 3):
        raise ValueError(f"bitmap_log_width must be 0, 2, or 3, got {bitmap_log_width}")

    import torch

    rescue = torch.cuda.get_device_capability() == (10, 3)

    def dispatch(*args, compile_only: bool = False):
        compiled = _get_compiled_main(
            tpl,
            hint_free,
            prefill,
            fused_k,
            remap,
            early_release=bool(remap) and _EARLY_RELEASE,
            bitmap_log_width=bitmap_log_width,
            wide_bitmap_rows=wide_bitmap_rows,
            rescue=rescue,
            psplit=psplit,
            ps_guard=ps_guard,
            probe_sample_max=probe_sample_max,
            short_request_guard=short_request_guard,
            prefetch_next_tile=prefetch_next_tile,
            main_kernel=main_kernel,
        )
        if compile_only:
            return compiled
        return compiled(*args)

    return dispatch


def _get_compiled_main(
    tpl: tuple,
    hint_free: bool = False,
    prefill: bool = False,
    fused_k: int = 0,
    remap: bool = False,
    psplit: bool = False,
    ps_guard: int = 1,
    early_release: bool = False,
    bitmap_log_width: int = 0,
    wide_bitmap_rows: bool = False,
    rescue: bool = False,
    prefetch_next_tile: bool = False,
    probe_sample_max: bool = False,
    short_request_guard: bool = False,
    main_kernel: type | None = None,
) -> Any:
    """Compile (or fetch) the gvr_main variant for the constexpr tuple of :func:`get_compiled`.

    ``prefill`` selects the per-row window mode. It shares the varlen tuple
    (next_n=1, cr_shift=0) but has a distinct prologue, so it MUST be part of
    the cache key — otherwise a DSv3.2 decode varlen engine and the prefill
    engine collide on the same tuple. The prefill compile also retypes the
    pre_idx ABI slot to a 1-D align-4 fake (it carries 4B-aligned row_ends)."""
    key = (
        (tuple(tpl), bool(hint_free), bool(prefill), int(fused_k))
        + (("remap",) if remap else ())
        + (("row_split", int(ps_guard)) if psplit else ())
        + (("early",) if early_release else ())
        + (("bitmap", bitmap_log_width) if bitmap_log_width else ())
        + (("wide_bitmap_rows",) if wide_bitmap_rows else ())
        + (("rescue",) if rescue else ())
        + (("prefetch_next_tile",) if prefetch_next_tile else ())
        + (("sample_max",) if probe_sample_max else ())
        + (("short_request_guard",) if short_request_guard else ())
        + ((main_kernel,) if main_kernel is not None else ())
    )
    hit = _COMPILE_CACHE.get(key)
    if hit is not None:
        return hit
    blk, u, minb, nbs, kpt, split, _tshg, next_n, cr_shift, r_const = tpl
    kernel_class = GvrMainKernel if main_kernel is None else main_kernel
    kern = kernel_class(
        blk,
        u,
        minb,
        nbs,
        kpt,
        bool(split),
        next_n=next_n,
        cr_shift=cr_shift,
        r_const=r_const,
        hint_free=bool(hint_free),
        prefill=bool(prefill),
        fused_k=fused_k,
        remap=bool(remap),
        early_release=bool(early_release),
        bitmap_log_width=bitmap_log_width,
        wide_bitmap_rows=wide_bitmap_rows,
        rescue=rescue,
        prefetch_next_tile=prefetch_next_tile,
        probe_sample_max=probe_sample_max,
        short_request_guard=short_request_guard,
        psplit=psplit,
        ps_guard=ps_guard,
    )
    r0, c0 = cute.sym_int(), cute.sym_int()
    r1, c1 = cute.sym_int(), cute.sym_int()
    r2, c2 = cute.sym_int(), cute.sym_int()
    w0 = cute.sym_int()
    v0 = cute.sym_int()
    logits_fake = _crt.make_fake_compact_tensor(
        cutlass.Float32, (r0, c0), stride_order=(1, 0), assumed_align=16
    )
    if prefill:
        pre_fake = _crt.make_fake_compact_tensor(
            cutlass.Int32, (r1,), stride_order=(0,), assumed_align=4
        )
    else:
        # REMAP: the slot carries the [requests, blocks] block table (row slices of the metadata table: 4B-aligned).
        pre_fake = _crt.make_fake_compact_tensor(
            cutlass.Int32, (r1, c1), stride_order=(1, 0), assumed_align=4 if remap else 16
        )
    out_fake = _crt.make_fake_compact_tensor(
        cutlass.Int32, (r2, c2), stride_order=(1, 0), assumed_align=16
    )
    ws_fake = _crt.make_fake_compact_tensor(
        cutlass.Int32, (w0,), stride_order=(0,), assumed_align=16
    )
    kv_fake = _crt.make_fake_compact_tensor(
        cutlass.Int32, (v0,), stride_order=(0,), assumed_align=4
    )
    fake_stream = _crt.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile(
        kern,
        logits_fake,
        pre_fake,
        out_fake,
        ws_fake,
        *([cutlass.Int32(0)] * 11),
        kv_fake,
        *([cutlass.Int32(0)] * 5),
        stream=fake_stream,
        options="--enable-tvm-ffi",
    )
    _COMPILE_CACHE[key] = compiled
    return compiled


def ps_workspace_bytes(tpl: tuple, fused_k: int, ctas: int) -> int:
    """ROW SPLIT workspace bytes of a varlen det launch with ``ctas`` CTAs (arrival counters + one slot per CTA)."""
    blk, u, minb, nbs, kpt, split, _, next_n, cr_shift, r_const = tpl
    kern = GvrMainKernel(
        blk,
        u,
        minb,
        nbs,
        kpt,
        bool(split),
        next_n=next_n,
        cr_shift=cr_shift,
        r_const=r_const,
        hint_free=True,
        fused_k=fused_k,
        psplit=True,
    )
    return PS_CNT_BYTES + int(ctas) * kern.ps_slot_bytes


# ===========================================================================
# ==== families reg, clus and regclus (own modules, re-exported) =============
# ===========================================================================
try:
    from .gvr_topk_decode_reg import (  # noqa: F401, E402 -- re-exported
        _POS_INF,
        STATIC_BYTES,
        STATIC_WORDS,
        GvrTopkRegKernel,
        NB__reg,
        _COMPILE_CACHE__reg,
        _f32_smem_atom,
        _fabsf,
        _fmaf__reg,
        _NEG_INF__reg,
        _no_carveout,
        _red_shared_add1__reg,
        _smem_addr_reg__reg,
        _smem_view,
        _sts128_f32,
        _submul_asm,
        _umin_u32,
        _val,
        get_compiled__reg,
    )
except ImportError:  # standalone dir
    from gvr_topk_decode_reg import (  # noqa: F401, E402
        _POS_INF,
        STATIC_BYTES,
        STATIC_WORDS,
        GvrTopkRegKernel,
        NB__reg,
        _COMPILE_CACHE__reg,
        _f32_smem_atom,
        _fabsf,
        _fmaf__reg,
        _NEG_INF__reg,
        _no_carveout,
        _red_shared_add1__reg,
        _smem_addr_reg__reg,
        _smem_view,
        _sts128_f32,
        _submul_asm,
        _umin_u32,
        _val,
        get_compiled__reg,
    )
try:
    from .gvr_topk_decode_clus import (  # noqa: F401, E402 -- re-exported
        GvrClusKernel,
        QUADC_CLUS__clus,
        _COMPILE_CACHE__clus,
        _fmaf__clus,
        _NEG_INF__clus,
        get_compiled__clus,
    )
except ImportError:  # standalone dir
    from gvr_topk_decode_clus import (  # noqa: F401, E402
        GvrClusKernel,
        QUADC_CLUS__clus,
        _COMPILE_CACHE__clus,
        _fmaf__clus,
        _NEG_INF__clus,
        get_compiled__clus,
    )
try:
    from .gvr_topk_decode_regclus import (  # noqa: F401, E402 -- re-exported
        BLKC,
        CMPC,
        DYN_SMEM_BYTES,
        LCMPC,
        LNB,
        SMEM_BYTES,
        W_CI,
        W_CK,
        W_HIST,
        W_HOFF,
        W_MRG,
        W_PUSH,
        GvrRegClusKernel,
        GvrRegClusPushKernel,
        NB__regclus,
        QUADC__regclus,
        STATIC_BYTES__regclus,
        STATIC_WORDS__regclus,
        _COMPILE_CACHE__regclus,
        _fabsf__regclus,
        _fmaf__regclus,
        _NEG_INF__regclus,
        _smem_view__regclus,
        _umin_u32__regclus,
        _val__regclus,
        can_use_regclus_push,
        get_compiled__regclus,
        get_compiled__regclus_push,
        run_regclus_push,
    )
except ImportError:  # standalone dir
    from gvr_topk_decode_regclus import (  # noqa: F401, E402
        BLKC,
        CMPC,
        DYN_SMEM_BYTES,
        LCMPC,
        LNB,
        SMEM_BYTES,
        W_CI,
        W_CK,
        W_HIST,
        W_HOFF,
        W_MRG,
        W_PUSH,
        GvrRegClusKernel,
        GvrRegClusPushKernel,
        NB__regclus,
        QUADC__regclus,
        STATIC_BYTES__regclus,
        STATIC_WORDS__regclus,
        _COMPILE_CACHE__regclus,
        _fabsf__regclus,
        _fmaf__regclus,
        _NEG_INF__regclus,
        _smem_view__regclus,
        _umin_u32__regclus,
        _val__regclus,
        can_use_regclus_push,
        get_compiled__regclus,
        get_compiled__regclus_push,
        run_regclus_push,
    )


__all__ = [
    "can_use_regclus_push",
    "get_compiled",
    "get_compiled__clus",
    "get_compiled__reg",
    "get_compiled__regclus",
    "get_compiled__regclus_push",
    "run_regclus_push",
]
