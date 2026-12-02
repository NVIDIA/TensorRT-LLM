# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-M (decode) FP8 linear: BF16 x [M, K] @ E4M3 W [N, K]^T (RAW 32x32 UE8M0 block scales) -> BF16.

Port of the engine's recipes/deepseek_v41/kernels/linear_fp8_smallm.py (main 04989526), constants at its shipped
values. One Triton split-K GEMM with the activation quantization fused into its prologue, then (split > 1) one
fixed-order reduce of the FP32 partials: folded into the GEMM launch (the last split CTA of a tile, found with one
int32 atomic per CTA on a self-resetting counter, sums the partials in index order; see _counters), or as a second
launch (_splitk_reduce_kernel) where the fold does not apply. No float atomics: the result does not depend on CTA
scheduling, so graph replays are bitwise reproducible beside any concurrent stream.

Numerics (the reference's math, summed in another order; output class 'reordered'):
  * each CTA quantizes its x[:, k-slice] exactly as quant.quant_act does (1x32 blocks, amax clamp 1e-4,
    s = 2**ceil(log2(amax * fp32(1/448))) from the exponent bits, clamp +-448, E4M3 RNE). x / s is computed as
    x * (1/s): s is a power of two so 1/s is exact and both IEEE operations round the same exact real, i.e. the
    codes and UE8M0 scales are bitwise quant_act's (DEBUG writes them out; the tests compare them).
  * MX mainloop (every TUNED row here): tl.dot_scaled over the [BM, BN] tile per k-step on E4M3 codes and UE8M0
    bytes (the 32x32 weight scale broadcast to its rows); every product is exact (code_x * code_w * 2^(ex + ew)),
    FP32 accumulation per CTA over its K slice, then the S partials summed in index order 0..S-1, one BF16 rounding.
  * BF16 mainloop (untuned shapes): the weight's 32x32 block scale is folded into the activation
    (A = code_x * 2^ex * 2^ew, exact in BF16; B = the raw E4M3 code, exact in BF16): the same exact products.
Scratch: the [S, M, N] FP32 partials are torch.empty per call (stream-ordered by the caching allocator; the graph
pool during capture), so concurrent streams never share a buffer.

PDL (pdl.py rules): the GEMM launches with the programmatic attribute; every CTA first issues
cp.async.bulk.prefetch.L2 for the first PF_FIRST k-steps of its weight tile (and a prefetch of its block-scale rows),
then griddepcontrol.wait, then (EARLY) launch_dependents. Only weights are touched before the wait; the activation,
the partials, the output and the fold counters all come after it. A prefetch moves no data the kernel writes:
outputs are bitwise those of a non-PDL launch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..common import counters as _common_counters
from . import pdl as _pdl
from .elementwise import _swiglu_math
from .mx_kstep import _mx_kstep, _mx_quant_tile, _mx_w_tile
from .quant import _INV_FP8_MAX, _pow2_ceil_exp

N_SM = None

# ---- PDL + pre-wait L2 weight prefetch ---------------------------------------------------------------------------
# PF (PDL_PF constexpr): 0 none, 1 the first PF_FIRST k-steps of the CTA's K slice, 2 the whole K slice.
PF = 1
PF_FIRST = 1
# per-(N, K, BM) overrides (PF, PF_FIRST); PF = -1: no PDL attribute for that shape. Engine
# experiments/czeo/pdl_prefetch_probe.py (TP4 rank, graph replay over 24 layer copies with the routed MoE; jobs
# 2646 / 2658 / 2663): at b = 32 these lost with PDL alone (wkv +8.5%, wo_b +3.8%).
PF_TABLE: dict[tuple, tuple] = {
    (512, 5120, 32): (-1, 0),  # wkv   b=32
    (5120, 2048, 32): (-1, 0),  # wo_b  b=32
}
# (N, K) whose decode call follows a cross-GPU kernel (engine: engram wkv after the rows' all-reduce): no attribute.
NO_PDL_NK = frozenset({(25600, 6144)})
_KW: dict = {}


def pdl_kwargs(name: str = "linear_fp8_smallm", shape: tuple | None = None) -> dict:
    """Triton kwargs of the PDL launch for kernel ``name`` at shape (N, K, BM) (cached)."""
    ck = (name, shape)
    kw = _KW.get(ck)
    if kw is None:
        mode, first = PF_TABLE.get(shape, (PF, PF_FIRST))
        kw = dict(_pdl.triton_kwargs(name)) if mode >= 0 else {}
        if kw.get("USE_PDL") and mode > 0 and _pdl.enabled(name + "_prefetch"):
            kw["PDL_PF"] = mode
            kw["PF_FIRST"] = first
        _KW[ck] = kw
    return kw


def trigger_kwargs() -> dict:
    """For a predecessor kernel of these GEMVs (reduce_norm, reduce_swiglu, the split-K reduce): its own early
    trigger constexpr PDL_TRIGGER_LIN, on when a GEMV here launches with PDL."""
    kw = _KW.get("__trigger")
    if kw is None:
        on = _pdl.TRIGGER and (_pdl.enabled("linear_fp8_smallm") or _pdl.enabled("wo_a_smallm"))
        kw = _KW["__trigger"] = {"PDL_TRIGGER_LIN": True} if on else {}
    return kw


@triton.jit
def _pf_weights(
    w_ptr, ws_ptr, n0, K, WSK, k_lo, k_hi, BN: tl.constexpr, BK: tl.constexpr, PDL_PF: tl.constexpr,
    PF_FIRST: tl.constexpr
):
    """L2 prefetch of w[n0:n0+BN, k_lo:k_end] (one bulk prefetch per row; k_lo, k_end multiples of BK >= 64 bytes,
    so 16-byte aligned sizes and addresses) and of the block-scale bytes. Reads nothing into registers."""
    if PDL_PF == 1:
        k_end = tl.minimum(k_hi, k_lo + PF_FIRST * BK)
    else:
        k_end = k_hi
    rn = n0 + tl.arange(0, BN)
    nb = tl.zeros([BN], dtype=tl.int32) + (k_end - k_lo)
    wp = w_ptr + rn.to(tl.int64) * K + k_lo
    tl.inline_asm_elementwise(
        "cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;",
        "=r,l,r",
        [wp, nb],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    sp = ws_ptr + (n0 // 32 + tl.arange(0, BN // 32)).to(tl.int64) * WSK + k_lo // 32
    tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [sp], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _wsub(xq, ws_ptr, w_ptr, nb, kb, rk, k0, K, WSK, BM: tl.constexpr, BK: tl.constexpr):
    """A (x code * 2^ex * 2^ew, BF16 [BM, BK]) and B^T (weight codes, BF16 [BK, 32]) for weight rows
    32*nb .. 32*nb+31."""
    sw = tl.load(ws_ptr + nb * WSK + kb).to(tl.int32)  # [KB] UE8M0
    f = (sw << 23).to(tl.float32, bitcast=True)
    a = tl.reshape((xq * f[None, :, None]).to(tl.bfloat16), (BM, BK))
    rn = nb * 32 + tl.arange(0, 32)
    w = tl.load(w_ptr + rn[:, None].to(tl.int64) * K + (k0 + rk)[None, :]).to(tl.bfloat16)
    return a, tl.trans(w)


@triton.jit
def _lin_fp8_splitk_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    p_ptr,
    o_ptr,
    qd_ptr,
    ed_ptr,
    c_ptr,
    M,
    N,
    K,
    WSK,
    k_per_split,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ONE: tl.constexpr,
    DEBUG: tl.constexpr,
    FOLD: tl.constexpr = False,
    SPLIT: tl.constexpr = 1,
    RR: tl.constexpr = 16,
    MX: tl.constexpr = False,
    PROMOTE: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
    PDL_TRIGGER: tl.constexpr = False,
    PDL_EARLY: tl.constexpr = False,
    PDL_PF: tl.constexpr = 0,
    PF_FIRST: tl.constexpr = 2,
    EPI: tl.constexpr = 0,
    DUAL: tl.constexpr = False,
    w3_ptr=None,
    ws3_ptr=None,
    limit=None,
    CLAMP: tl.constexpr = False,
):
    """MX: the k-loop runs the native block-scaled MMA (mx_kstep.py); its accumulator is split into acc0..acc3 after
    the loop, so the epilogue below is unchanged.
    EPI (FOLD only; linear_epi.fold_widen / fold_swiglu): the last CTA's index-order sum r is stored as 0 bf16(r),
    1 fp32(bf16(r)), 2 (DUAL) swiglu.
    DUAL: grid[0] = 2 * N/BN; CTAs pid_n >= N/BN run the second weight (w3_ptr, ws3_ptr, same N, K, WSK) on tile
    pid_n - N/BN and store their partials at split index SPLIT + pid_k of a [2S, M, N] scratch; one counter per
    (m, n) tile counts all 2*SPLIT CTAs; the last one sums g = p[0..S-1], u = p[S..2S-1] in index order, rounds
    each to BF16 and stores bf16(swiglu(g, u)) as linear_epi._reduce_swiglu_kernel does."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    pk = pid_k
    if DUAL:
        NT = N // BN
        if pid_n >= NT:
            w_ptr = w3_ptr
            ws_ptr = ws3_ptr
            pid_n = pid_n - NT
            pk = pid_k + SPLIT
    if USE_PDL:
        if PDL_PF > 0:  # weights only before the wait (R1)
            _pf_weights(
                w_ptr,
                ws_ptr,
                pid_n * BN,
                K,
                WSK,
                pid_k * k_per_split,
                tl.minimum(pid_k * k_per_split + k_per_split, K),
                BN,
                BK,
                PDL_PF,
                PF_FIRST,
            )
        tl.extra.cuda.gdc_wait()  # every CTA, before any activation read or any write (R2)
        if PDL_EARLY:
            tl.extra.cuda.gdc_launch_dependents()  # (H-early) trigger right after the wait
    rm = pid_m * BM + tl.arange(0, BM)
    mmask = rm < M
    KB: tl.constexpr = BK // 32
    rb = tl.arange(0, KB)
    rc = tl.arange(0, 32)
    rk = tl.arange(0, BK)
    nb0 = pid_n * (BN // 32)
    acc0 = tl.zeros((BM, 32), dtype=tl.float32)
    acc1 = tl.zeros((BM, 32), dtype=tl.float32)
    acc2 = tl.zeros((BM, 32), dtype=tl.float32)
    acc3 = tl.zeros((BM, 32), dtype=tl.float32)
    k_lo = pid_k * k_per_split
    k_hi = tl.minimum(k_lo + k_per_split, K)
    xrow = x_ptr + rm[:, None, None].to(tl.int64) * K
    if MX:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        xrow2 = x_ptr + rm[:, None].to(tl.int64) * K
        rnw = pid_n * BN + tl.arange(0, BN)
        for k0 in range(k_lo, k_hi, BK):
            x = tl.load(xrow2 + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
            q8, e = _mx_quant_tile(x)
            if DEBUG:
                kb = k0 // 32 + rb
                tl.store(
                    qd_ptr + rm[:, None].to(tl.int64) * K + (k0 + rk)[None, :], q8, mask=mmask[:, None] & (pid_n == 0)
                )
                tl.store(
                    ed_ptr + rm[:, None] * (K // 32) + kb[None, :], e.to(tl.uint8), mask=mmask[:, None] & (pid_n == 0)
                )
            wt, sw = _mx_w_tile(w_ptr, ws_ptr, rnw, k0, K, WSK, BK, 0)
            acc = _mx_kstep(acc, q8, e, wt, sw, PROMOTE)
        if BN == 32:
            acc0 = acc
        elif BN == 64:
            acc0, acc1 = tl.split(tl.permute(tl.reshape(acc, [BM, 2, 32]), [0, 2, 1]))
        else:
            a4 = tl.reshape(tl.permute(tl.reshape(acc, [BM, 4, 32]), [0, 2, 1]), [BM, 32, 2, 2])
            ev, od = tl.split(a4)  # j = 2a + b: b = 0 / 1
            acc0, acc2 = tl.split(ev)
            acc1, acc3 = tl.split(od)
    else:
        for k0 in range(k_lo, k_hi, BK):
            # ---- activation tile, quantized as quant._fp8_quant_kernel (bitwise codes and scales) ----
            kx = k0 + rb[None, :, None] * 32 + rc[None, None, :]  # [1, KB, 32]
            x = tl.load(xrow + kx, mask=mmask[:, None, None], other=0.0).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=2), 1e-4)  # [BM, KB]
            e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
            s = (e << 23).to(tl.float32, bitcast=True)
            inv = ((254 - e) << 23).to(tl.float32, bitcast=True)  # 1/s, exact
            q = x * inv[:, :, None]
            q = tl.minimum(tl.maximum(q, -448.0), 448.0)
            q8 = q.to(tl.float8e4nv)
            kb = k0 // 32 + rb
            if DEBUG:
                dm = mmask[:, None, None] & (pid_n == 0)
                tl.store(qd_ptr + rm[:, None, None].to(tl.int64) * K + kx, q8, mask=dm)
                tl.store(
                    ed_ptr + rm[:, None] * (K // 32) + kb[None, :], e.to(tl.uint8), mask=mmask[:, None] & (pid_n == 0)
                )
            xq = q8.to(tl.float32) * s[:, :, None]  # exact
            a, b = _wsub(xq, ws_ptr, w_ptr, nb0, kb, rk, k0, K, WSK, BM, BK)
            acc0 = tl.dot(a, b, acc0)
            if BN >= 64:
                a, b = _wsub(xq, ws_ptr, w_ptr, nb0 + 1, kb, rk, k0, K, WSK, BM, BK)
                acc1 = tl.dot(a, b, acc1)
            if BN >= 128:
                a, b = _wsub(xq, ws_ptr, w_ptr, nb0 + 2, kb, rk, k0, K, WSK, BM, BK)
                acc2 = tl.dot(a, b, acc2)
                a, b = _wsub(xq, ws_ptr, w_ptr, nb0 + 3, kb, rk, k0, K, WSK, BM, BK)
                acc3 = tl.dot(a, b, acc3)
    om = mmask[:, None]
    rn = pid_n * BN + tl.arange(0, 32)
    if ONE:
        optr = o_ptr + rm[:, None] * N + rn[None, :]
        tl.store(optr, acc0.to(tl.bfloat16), mask=om)
        if BN >= 64:
            tl.store(optr + 32, acc1.to(tl.bfloat16), mask=om)
        if BN >= 128:
            tl.store(optr + 64, acc2.to(tl.bfloat16), mask=om)
            tl.store(optr + 96, acc3.to(tl.bfloat16), mask=om)
    else:
        pptr = p_ptr + (pk * M + rm[:, None]).to(tl.int64) * N + rn[None, :]
        tl.store(pptr, acc0, mask=om)
        if BN >= 64:
            tl.store(pptr + 32, acc1, mask=om)
        if BN >= 128:
            tl.store(pptr + 64, acc2, mask=om)
            tl.store(pptr + 96, acc3, mask=om)
        if FOLD:
            # Split-K reduce folded into this launch: every split CTA of the (n, m) tile stores its partial, then
            # bumps the tile's int32 counter once (acq_rel, gpu scope: its stores are released before, the last
            # CTA's loads acquired after). The CTA that sees LAST sums the partials in index order
            # (acc = p[0]; acc += p[i]), exactly as _splitk_reduce_kernel does, rounds once, resets the counter.
            tl.debug_barrier()
            if DUAL:
                tile = pid_m * (N // BN) + pid_n
                LAST: tl.constexpr = 2 * SPLIT - 1
            else:
                tile = pid_m * tl.num_programs(0) + pid_n
                LAST: tl.constexpr = SPLIT - 1
            old = tl.atomic_add(c_ptr + tile, 1, sem="acq_rel", scope="gpu")
            if old == LAST:
                # runtime loop over RR-row chunks of the tile's valid rows: the SPLIT loads of one chunk are
                # unrolled (issued together), chunks are not, so the reduce's registers stay an RR-row tile's
                MN = M * N  # <= 32 * 25600: int32
                r_hi = tl.minimum(M - pid_m * BM, BM)
                for r0 in range(0, r_hi, RR):
                    rr = pid_m * BM + r0 + tl.arange(0, RR)
                    mk = (rr < M)[:, None]
                    pb = p_ptr + rr[:, None].to(tl.int64) * N + rn[None, :]
                    ob = o_ptr + rr[:, None] * N + rn[None, :]
                    for j in tl.static_range(BN // 32):
                        r = tl.load(pb + j * 32, mask=mk, other=0.0, cache_modifier=".cg")
                        for i in tl.static_range(1, SPLIT):
                            r += tl.load(pb + i * MN + j * 32, mask=mk, other=0.0, cache_modifier=".cg")
                        if EPI == 2:
                            u = tl.load(pb + SPLIT * MN + j * 32, mask=mk, other=0.0, cache_modifier=".cg")
                            for i in tl.static_range(1, SPLIT):
                                u += tl.load(
                                    pb + (SPLIT + i) * MN + j * 32, mask=mk, other=0.0, cache_modifier=".cg"
                                )
                            g = r.to(tl.bfloat16).to(tl.float32)
                            u = u.to(tl.bfloat16).to(tl.float32)
                            h = _swiglu_math(g, u, limit, CLAMP)
                            tl.store(ob + j * 32, h.to(tl.bfloat16), mask=mk)
                        elif EPI == 1:
                            tl.store(ob + j * 32, r.to(tl.bfloat16).to(tl.float32), mask=mk)
                        else:
                            tl.store(ob + j * 32, r.to(tl.bfloat16), mask=mk)
                tl.store(c_ptr + tile, 0)
    if PDL_TRIGGER and not PDL_EARLY:
        tl.extra.cuda.gdc_launch_dependents()  # (R3) after the work


@triton.jit
def _splitk_reduce_kernel(
    p_ptr, o_ptr, MN, SPLIT: tl.constexpr, BLOCK: tl.constexpr, PDL_TRIGGER_LIN: tl.constexpr = False
):
    """out = bf16(sum_{s=0..S-1} p[s]) in index order (fixed, scheduling-independent).
    PDL_TRIGGER_LIN: early trigger for a PDL-launched GEMV successor (trigger_kwargs)."""
    if PDL_TRIGGER_LIN:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < MN
    acc = tl.load(p_ptr + offs, mask=m, other=0.0)
    for i in tl.static_range(1, SPLIT):
        acc += tl.load(p_ptr + i * MN + offs, mask=m, other=0.0)
    tl.store(o_ptr + offs, acc.to(tl.bfloat16), mask=m)


_CFG: dict[tuple, tuple] = {}
# per-(N, K, BM) configs (BN, BK, SPLIT, warps, stages[, MX]) (MX: 0/absent BF16 mainloop, 1 native block-scaled
# mainloop, 2 the same with PROMOTE). One TP4 rank's FP8 linears, engine sweeps experiments/czeo/linear_smallm_sweep.py
# (job 600, graph replay, weights streamed from DRAM) and idea 331 (linear_mx_dev.py, jobs 2151 / 2152: the MX
# mainloop wins at every shape and both BMs; SPLIT kept, FP64-truth error 0.95-0.96x the BF16 mainloop's).
# Engine us/call (M=8 | M=32), BF16 mainloop -> MX. TRT-LLM names: wq_a / wkv = the two row views of wq_a||wkv,
# wq_b = this rank's heads, wo_b = o_b_proj (this rank's K columns).
TUNED: dict[tuple, tuple] = {
    # BM=16 (M <= 16), from M=8
    (1280, 5120, 16): (32, 64, 8, 4, 4, 1),  # wq_a            7.77 -> 7.19
    (512, 5120, 16): (32, 128, 16, 4, 3, 1),  # wkv             5.47 -> 4.90
    (8192, 1280, 16): (64, 128, 1, 4, 4, 1),  # wq_b            10.21 -> 9.53
    (5120, 2048, 16): (32, 64, 8, 4, 4, 1),  # wo_b            10.13 -> 9.85
    (2304, 5120, 16): (32, 64, 8, 4, 4, 1),  # engine shared w1 / w3 (full shard; TRT-LLM's is 1152 rows)
    (5120, 2304, 16): (32, 64, 8, 4, 4, 1),  # engine shared w2
    (25600, 6144, 16): (64, 256, 8, 4, 2, 1),  # engram wkv
    (1024, 1280, 16): (32, 128, 8, 4, 4, 1),  # engine indexer wq_b (rank rows)
    # BM=32 (16 < M <= 32), from M=32
    (1280, 5120, 32): (64, 64, 16, 4, 3, 1),  # 9.49 -> 8.66
    (512, 5120, 32): (32, 64, 16, 4, 4, 1),  # 6.67 -> 5.94
    (8192, 1280, 32): (64, 64, 2, 4, 3, 1),  # 12.53 -> 11.42
    (5120, 2048, 32): (128, 64, 8, 4, 4, 1),  # 12.29 -> 11.46
    (2304, 5120, 32): (64, 64, 8, 4, 3, 1),  # 13.73 -> 12.07
    (5120, 2304, 32): (64, 64, 4, 4, 3, 1),  # 13.45 -> 12.13
    (25600, 6144, 32): (128, 128, 2, 4, 2, 1),  # 127.1 -> 120.5
    (1024, 1280, 32): (64, 64, 16, 4, 4, 1),  # 4.21 -> 3.66
}
_RED_BLOCK = 512


def _bm(m: int) -> int:
    return 16 if m <= 16 else 32 if m <= 32 else 64


def _num_sms(dev) -> int:
    global N_SM
    if N_SM is None:
        N_SM = torch.cuda.get_device_properties(dev).multi_processor_count
    return N_SM


# ---- folded split-K reduce: self-resetting int32 tile counters -------------------------------------------------
# The pool is the target's single per-device pool (ops/common/counters.py), shared with the routed-MoE decode, the
# shared-expert split and the split-row hyper-connection boundary. Each (capturing?, stream, tag) gets its own row:
# calls on one stream are stream-ordered, so they share their row safely; calls on two streams never share one. A
# row taken during capture is keyed apart from every eager row (the graph bakes its pointer), so a replay never
# shares counters with an eager call on any stream. Every folded launch leaves its counters at 0 (the last CTA of a
# tile resets it), so a row is zero between calls and at every replay: no memset node. BM > FOLD_MAX_BM, no pool yet
# while capturing, no free row, or more tiles than _CNT_TILES: FOLD is off and the call takes the two-launch path.
# Requirement under CUDA graphs: two graphs captured on the same stream share that stream's row, so their replays
# must not run concurrently with each other (TRT-LLM replays one decode graph at a time on its stream).
FOLD = True
# BM = 16 tiles only (M <= 16): the fold beats GEMM + reduce node at every TP4 shape in graph replay (engine job
# 1281); at BM = 32 its last-CTA tail costs more than the reduce node it removes (+0.2..1.3 us/call), except at the
# FOLD_LIN32 shapes below.
FOLD_MAX_BM = 16
FOLD_RR = 16  # rows per chunk of the last CTA's reduce loop
# ---- engine idea 178 stage B (czie landing 439, 0a72a432): the linears-only BM = 32 fold ----------------------------
# FOLD_MAX_BM stays 16 (wo_a_smallm and the MoE paths read it). With STAGEB on, the linears here and in linear_epi
# (plain / widen / dual swiglu; never the reduce + rmsnorm, which needs the whole row) also fold at BM = 32 for the
# (N, K) in FOLD_LIN32: the last-arriving split CTA of a tile sums p[0..S-1] in index order (acc = p[0]; acc += p[i])
# as _splitk_reduce_kernel / reduce_widen / reduce_swiglu do, so the output is bitwise the two-launch path (engine
# experiments/czeo/lsm_stageb_dev.py, job 5196: bitwise at every site). FOLD_LIN32_RR: the last CTA's rows per chunk
# at BM = 32 (absent: FOLD_RR).
# Served set (job 5196; graph, synthetic weights; fold - (GEMM + reduce) us/call at M = 32 | M = 17, cold rotated
# copies / hot): the shared expert's w1 / w3 rank slice (576, 5120) (ops/moe/shared_tp.swiglu_slice) dual swiglu fold
# RR16 -1.32 / -1.37 | -2.07 / -1.91 (one launch instead of 2 GEMMs + reduce_swiglu). Not served: wq_b (8192, 1280)
# +0.15 / -0.40 | +0.10 / -0.32; indexer wq_b (1024, 1280) +0.56 / +0.40; wo_b widen (5120, 2048) +1.93 / +2.45;
# engram wkv (25600, 6144) +0.23 / +0.25 (RR32 no better).
STAGEB = True  # engine DSV41_LSM_STAGEB=1 (shipped); False = the M <= 16 fold only, byte for byte
FOLD_LIN32: frozenset = frozenset({(576, 5120)})
FOLD_LIN32_RR: dict[tuple, int] = {}


def fold_bm_ok(bm: int, n: int, k: int) -> bool:
    """The linears' fold rule: BM <= FOLD_MAX_BM, or stage B's BM = 32 shapes."""
    if bm <= FOLD_MAX_BM:
        return True
    return STAGEB and bm == 32 and (n, k) in FOLD_LIN32


def fold_rr(bm: int, n: int, k: int) -> int:
    """Rows per chunk of the folded reduce loop for a (BM, N, K) launch."""
    if bm <= FOLD_MAX_BM:
        return min(FOLD_RR, bm)
    return min(FOLD_LIN32_RR.get((n, k), FOLD_RR), bm)


_CNT_TILES = _common_counters._TILES  # one untagged row: largest folded tile count at M <= 32 (engram wkv N/32 = 800)
_counters = _common_counters.counters  # (device, n_tiles, tag): tagged users (linear_bf16_smallm) get their own rows
counters_all_zero = _common_counters.counters_all_zero


def ensure_counter_pool(dev) -> None:
    """Allocate the device's counter pool now (eager, outside any capture): call during warmup."""
    _common_counters.ensure_pool(dev)


def supported(w: torch.Tensor, s: torch.Tensor) -> bool:
    if w.dim() != 2 or s.dim() != 2 or w.dtype != torch.float8_e4m3fn:
        return False
    n, k = w.shape
    return (
        n % 32 == 0
        and k % 64 == 0
        and w.is_contiguous()
        and s.is_contiguous()
        and s.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and tuple(s.shape) == (n // 32, k // 32)
    )


def pick(m: int, n: int, k: int, dev, override=None) -> tuple:
    """(BM, BN, BK, SPLIT, k_per_split, warps, stages, grid, red_grid, mx); mx 0 = BF16 mainloop, 1 = MX mainloop,
    2 = MX with PROMOTE (TUNED / override field 6, absent = 0)."""
    bm = _bm(m)
    cfg = override or TUNED.get((n, k, bm))
    if cfg is None:  # untuned shape: the engine sweep's typical winner (BF16 mainloop)
        bn = 32
        bk = 128 if (bm <= 16 and k % 128 == 0) else 64
        warps, stages = 4, 3
        tiles = (n // bn) * triton.cdiv(m, bm)
        split = min(16, triton.cdiv(2 * _num_sms(dev), tiles))
    mx = 0
    if cfg is not None:
        bn, bk, split, warps, stages = cfg[:5]
        mx = cfg[5] if len(cfg) > 5 else 0
    assert n % bn == 0 and k % bk == 0, (n, k, bn, bk)
    nk = k // bk
    split = max(1, min(split, nk))
    kps = triton.cdiv(nk, split) * bk
    split = triton.cdiv(k, kps)  # no empty splits
    grid = (n // bn, split, triton.cdiv(m, bm))
    red = (triton.cdiv(m * n, _RED_BLOCK),)
    return bm, bn, bk, split, kps, warps, stages, grid, red, mx


def config(m: int, n: int, k: int, dev, override=None) -> tuple:
    key = (m, n, k, override)
    c = _CFG.get(key)
    if c is None:
        c = _CFG[key] = pick(m, n, k, dev, override)
    return c


def linear_fp8_smallm(
    x2: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    override=None,
    debug: tuple | None = None,
    partials: bool = False,
    out: torch.Tensor | None = None,
    part: torch.Tensor | None = None,
):
    """x2 [M, K] BF16 contiguous, w [N, K] E4M3 contiguous, s [N/32, K/32] raw UE8M0 bytes -> [M, N] BF16.

    partials=True and split > 1: the same GEMM launch, no reduce; returns (part [S, M, N] FP32, S) for a caller's
    fused reduce epilogue (linear_epi). With split == 1 it returns the BF16 output as usual.
    debug = (codes [M, K] E4M3, exps [M, K/32] uint8) to fill with the prologue's activation quantization.
    """
    m, k = x2.shape
    n = w.shape[0]
    bm, bn, bk, split, kps, warps, stages, grid, red, mx = config(m, n, k, x2.device, override)
    if out is None:
        out = torch.empty((m, n), device=x2.device, dtype=torch.bfloat16)
    if split == 1:
        part = out
    elif part is None:
        part = torch.empty((split, m, n), device=x2.device, dtype=torch.float32)
    qd, ed = debug if debug is not None else (out, out)
    cnt = None
    if split > 1 and not partials and FOLD and fold_bm_ok(bm, n, k) and grid[0] * grid[2] <= _CNT_TILES:
        cnt = _counters(x2.device)
    fold = cnt is not None
    _lin_fp8_splitk_kernel[grid](
        x2,
        w,
        s.view(torch.uint8),
        part,
        out,
        qd,
        ed,
        cnt if fold else out,
        m,
        n,
        k,
        s.shape[1],
        kps,
        BM=bm,
        BN=bn,
        BK=bk,
        ONE=split == 1,
        DEBUG=debug is not None,
        FOLD=fold,
        SPLIT=split if fold else 1,
        RR=fold_rr(bm, n, k) if fold else 16,
        **({"MX": True, "PROMOTE": mx == 2} if mx else {}),
        **(pdl_kwargs("linear_fp8_smallm", (n, k, bm)) if (n, k) not in NO_PDL_NK else {}),
        num_warps=warps,
        num_stages=stages,
    )
    if partials and split > 1:
        return part, split
    if split > 1 and not fold:
        _splitk_reduce_kernel[red](part, out, m * n, SPLIT=split, BLOCK=_RED_BLOCK, num_warps=4, **trigger_kwargs())
    return out
