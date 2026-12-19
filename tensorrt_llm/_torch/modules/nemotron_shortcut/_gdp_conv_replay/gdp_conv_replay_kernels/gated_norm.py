# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional gated RMSNorm in the GDP output epilogue (`gdp_conv_replay(..., gated_norm=(z, weight, eps))`).

Formula. Per (token, head), over the head's 64 output values x (the BF16-rounded GDP output) with the gate z (BF16; may
be a strided view into the in_proj output) and weight w (BF16 [64 H]):

    y = (sigmoid(z) z) x,   out = RN_bf16((y / sqrt(mean(y^2) + eps)) w)

which is vLLM / FLA RMSNormGated with group_size = 64 and norm_before_gate=False.

Numerics contract. Every placement (the epilogue forms and the standalone kernel) computes the same FP32 operations, so
they write the same bytes: the gate factor silu(z) = z rcp.approx(1 + exp(-z)) with the fast exp (`silu_gate`),
y = x silu(z), the pair sums fma(y_2i, y_2i, y_2i+1 y_2i+1), the butterfly 16, 8, 4, 2, 1 over the 32 pair sums (any
lane layout reproduces it: `normalize`, `normalize_lanes`, `normalize_row`), inv = rsqrt.approx(sum / 64 + eps) (fast
math, `inv_rms_of`), out = (y inv) w rounded once. This is not vLLM's Triton RMSNormGated operation order (sigmoid by
reciprocal, div.full mean and 1 / sqrt); the two differ by at most 1 BF16 ulp on few elements, with the same error
against FP64.

Placements. "epilogue_lanes" (GdpStages._solve_output, the last epilogue slab, which holds every query target): every
math warp has stored its 16 values x 16 targets of the slab (BF16-rounded for queries) into its 512-B epilogue scratch
slice. After named barrier NBAR_NORM among the 128 math threads, math warp m (m = warp % 4, m < ceil(T / 4))
normalizes tokens 4 m .. 4 m + 3: lane l takes token 4 m + l // 8 and values 8 j .. 8 j + 7, j = l % 8, read from warp
j // 2's scratch (segment j % 2), and stores them to out (the slab's U rows are stored by their own lanes, unchanged by
the norm). The gate and weight words (16 B each per lane) are loaded by `prefetch` before the R / H wait, after the
math warps' PDL wait (z is an in_proj output); the norm warps turn them into the gate factors (`gate`) after the
barrier (computing them before the R / H wait is slower). "epilogue_smem_rows" (below) is the second
epilogue form; "standalone" is GatedNormKernel, launched after the op's kernels.
"""

from __future__ import annotations

import cutlass
from cutlass import Float32, Int32, Int64, Uint32, cute
from cutlass.cutlass_dsl import T as IRT
from cutlass.cutlass_dsl import dsl_user_op

from ._ptx import (
    bf16x2_hi_f32,
    bf16x2_lo_f32,
    named_barrier_sync,
    nvvm_intrinsic,
    pack_bf16x2,
    rcp_approx,
)
from .ops import gload, gstore, sel, sload, wide_index

HEAD_DIM = 64
# Named barrier before the norm warps read the other warps' scratch (math warps only, 128 threads; free among
# GdpStages' NBAR_* ids).
NBAR_NORM = 3


@dsl_user_op
def _mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """mul.rn.f32 (not contractible, no ftz): the pair sum fma(y0, y0, rn(y1 y1)) rounds like the packed path's
    fma_packed_f32x2(even, even, mul(odd, odd))."""
    return Float32(
        nvvm_intrinsic(IRT.f32(), "llvm.nvvm.mul.rn.f", [Float32(a), Float32(b)], loc, ip)
    )


@dsl_user_op
def _fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    """fma.rn.f32 (the pair sum's single rounding, in every placement)."""
    return Float32(
        nvvm_intrinsic(
            IRT.f32(), "llvm.nvvm.fma.rn.f", [Float32(a), Float32(b), Float32(c)], loc, ip
        )
    )


@cute.jit
def silu_gate(z):
    """The gate factor silu(z) = z / (1 + exp(-z)) as z rcp.approx.ftz(1 + exp(-z)) with the fast exp (every
    placement). Over all 65,536 BF16 z the FP32 factor equals div.full's (the earlier form) except at z = -88.5, -88.0,
    -87.5, where 1 + exp(-z) >= 2^126 and the reciprocal flushes to 0: the factor is -0 instead of about -5e-37 (the
    normalized output is below 1e-33 in magnitude either way). Below about -88.7 both forms give -0 (the fast exp
    overflows)."""
    return z * rcp_approx(
        Float32(1.0) + cute.math.exp(-z, fastmath=True)  # pyrefly: ignore[missing-attribute]
    )


@cute.jit
def inv_rms_of(sum_sq, eps: cutlass.Constexpr):
    """1 / sqrt(mean + eps) of the 64 values' sum of squares: rsqrt.approx (fast math) of sum / 64 + eps (every
    placement)."""
    return cute.math.rsqrt(sum_sq * Float32(1.0 / HEAD_DIM) + Float32(eps), fastmath=True)


def _mul2(a, b):
    return cute.arch.mul_packed_f32x2(a, b)


def _add2(a, b):
    return cute.arch.add_packed_f32x2(a, b)


@cute.jit
def prefetch(
    z,
    weight,
    batch_idx,
    head_idx,
    warp_idx,
    lane,
    tokens: cutlass.Constexpr,
    z_wide: cutlass.Constexpr = None,
):
    """This lane's gate and weight words for `normalize` (16 B each): token 4 (warp % 4) + lane // 8 (clamped to
    T - 1: lanes past the last token load a valid row and store nothing), values 8 (lane % 8) .. + 7 of head
    head_idx. z_wide: ops.wide_index's choice for z (None: from its static layout). Returns (z words, w words), 4
    Uint32 each."""
    token = (warp_idx % 4) * 4 + lane // 8
    token = sel(token < tokens, token, tokens - 1, Int32)
    col = head_idx * HEAD_DIM + (lane % 8) * 8
    row = batch_idx * tokens + token
    z_address = (z.iterator + cute.crd2idx((wide_index(z, row, z_wide), col), z.layout)).toint()
    w_address = (weight.iterator + col).toint()
    return gload(z_address, 4), gload(w_address, 4)


@cute.jit
def gate_factors(zw):
    """The 8 gate factors silu(z) = z / (1 + exp(-z)), FP32 (silu_gate), of 4 BF16x2 z words."""
    g = []
    for k in cutlass.range_constexpr(4):
        g.append(silu_gate(bf16x2_lo_f32(zw[k])))
        g.append(silu_gate(bf16x2_hi_f32(zw[k])))
    return g


@cute.jit
def gate(prefetched):
    """(the lane's 8 gate factors (gate_factors); the weight words) from `prefetch`'s words."""
    zw, ww = prefetched
    return gate_factors(zw), ww


@cute.jit
def normalize(words, gated, eps: cutlass.Constexpr):
    """The norm for V = 64 from the gate factors (`gate`), 8 lanes per row: this lane's 8 values
    (words, 4 packed BF16x2) of its 8-lane group -> 4 packed BF16x2 words. Every lane of the warp runs it (shuffles at
    4, 2, 1 within the 8-lane groups). The summation tree is the full-warp butterfly 16 .. 1 over the 32 pair sums of
    values (2 i, 2 i + 1), so every placement gets the same sum."""
    g, ww = gated
    ys = []
    for k in cutlass.range_constexpr(4):
        ys.append(
            _mul2((g[2 * k], g[2 * k + 1]), (bf16x2_lo_f32(words[k]), bf16x2_hi_f32(words[k])))
        )
    # Pair sums fma(y0, y0, y1 y1) (pairs 4 j + k), two pairs per packed instruction.
    p = []
    for k in cutlass.range_constexpr(0, 4, 2):
        odd = (ys[k][1], ys[k + 1][1])
        even = (ys[k][0], ys[k + 1][0])
        p.extend(cute.arch.fma_packed_f32x2(even, even, _mul2(odd, odd)))
    for offset in cutlass.range_constexpr(3):
        other = [cute.arch.shuffle_sync_bfly(p[i], offset=4 >> offset) for i in range(4)]
        lo = _add2((p[0], p[1]), (other[0], other[1]))
        hi = _add2((p[2], p[3]), (other[2], other[3]))
        p = [lo[0], lo[1], hi[0], hi[1]]
    halves = _add2((p[0], p[1]), (p[2], p[3]))
    inv_rms = inv_rms_of(halves[0] + halves[1], eps)
    normed = cute.make_rmem_tensor((4,), Uint32)
    for k in cutlass.range_constexpr(4):
        o = _mul2(_mul2(ys[k], (inv_rms, inv_rms)), (bf16x2_lo_f32(ww[k]), bf16x2_hi_f32(ww[k])))
        normed[k] = pack_bf16x2(o[0], o[1])
    return normed


# ---------------------------------------------------------------------------------------- "epilogue_smem_rows" form
# The second epilogue implementation (EPILOGUE_IMPLS). The last slab's query lanes
# publish their BF16 words as [T, 64] rows into SC (the history Gram), named barrier NBAR_NORM (128 math threads), then
# math warp m = warp % 4 normalizes tokens 4 g + m, one full warp per row (lane l: values 2 l, 2 l + 1). The gate
# factors (and the weight word) are computed at the item's start, only by warps with a live row. Which epilogue
# form is faster depends on (arch, T, H, items); the dispatch's placement tables choose per cell.
#
# SC hazards: H's async reads of SC complete before h_done, which every math warp waits before its solve;
# the history-Gram shared stores and the fused kernel's conv-weight reads of SC precede staging_done
# (gdp_stages.NBAR_STAGING_DONE: W0 and W1 arrive, the math warps sync; small_batch: the staging_done mbarrier), which
# every math thread passes before any norm write to SC (this ordering depends on staging_done: keep it if that sync is
# reshaped);
# after the norm's reads each math thread fences the async proxy (the next item's W0 TMA / H operand) before the
# retire.


@cute.jit
def load_row_gates(
    z,
    weight,
    batch_idx,
    head_idx,
    warp_idx,
    lane,
    tokens: cutlass.Constexpr,
    valid_len,
    z_wide: cutlass.Constexpr = None,
):
    """epilogue_smem_rows: this warp's rows' gate factors (token 4 g + warp % 4, values 2 lane, 2 lane + 1), computed
    now, and the weight word; zero for warps / groups without a live row (z_wide: as `prefetch`). Returns
    ([(g0, g1)] per group, weight word)."""
    m = warp_idx % 4
    col = head_idx * HEAD_DIM + 2 * lane
    w_word = Uint32(0)
    if m < tokens and m < valid_len:
        w_word = gload((weight.iterator + col).toint(), 1)[0]
    gates = []
    for g in cutlass.range_constexpr((tokens + 3) // 4):
        token = 4 * g + m
        g0 = Float32(0.0)
        g1 = Float32(0.0)
        if token < tokens and token < valid_len:
            row = batch_idx * tokens + token
            zword = gload(
                (z.iterator + cute.crd2idx((wide_index(z, row, z_wide), col), z.layout)).toint(), 1
            )[0]
            g0 = silu_gate(bf16x2_lo_f32(zword))
            g1 = silu_gate(bf16x2_hi_f32(zword))
        gates.append((g0, g1))
    return gates, w_word


@cute.jit
def normalize_row(x0, x1, gates, w_word, eps: cutlass.Constexpr):
    """One full-warp row (lane: values 2 lane, 2 lane + 1; x0 / x1 FP32): y = x g, pair sum fma(y0, y0, y1 y1),
    butterfly 16, 8, 4, 2, 1, inv_rms_of, (y inv) w -> packed BF16x2 word (the same operations as `normalize`)."""
    y = _mul2(gates, (x0, x1))
    p = _fma_rn(y[0], y[0], _mul_rn(y[1], y[1]))
    for level in cutlass.range_constexpr(5):
        p = p + cute.arch.shuffle_sync_bfly(p, offset=16 >> level)
    inv_rms = inv_rms_of(p, eps)
    o = _mul2(_mul2(y, (inv_rms, inv_rms)), (bf16x2_lo_f32(w_word), bf16x2_hi_f32(w_word)))
    return pack_bf16x2(o[0], o[1])


@cute.jit
def norm_smem_rows(
    row_gates,
    sc_address,
    output_rows,
    valid_len,
    warp_idx,
    lane,
    tokens: cutlass.Constexpr,
    eps: cutlass.Constexpr,
    zero_inactive_out: cutlass.Constexpr,
):
    """epilogue_smem_rows: after every math warp has published its query values into SC (sc_address), named barrier
    NBAR_NORM, then warp m = warp % 4 normalizes tokens 4 g + m < T (< valid_len; tokens in [valid_len, T) get +0 with
    zero_inactive_out, else nothing) and stores 4 B per lane to out; finally the async-proxy fence for SC's next
    writer."""
    gates, w_word = row_gates
    named_barrier_sync(NBAR_NORM, 128)
    m = warp_idx % 4
    for g in cutlass.range_constexpr((tokens + 3) // 4):
        token = 4 * g + m
        if token < tokens:
            address = (
                output_rows.iterator + cute.crd2idx((token, 2 * lane), output_rows.layout)
            ).toint()
            if token < valid_len:
                word = sload(sc_address + token * 128 + lane * 4, 1)[0]
                gstore(
                    address,
                    [
                        normalize_row(
                            bf16x2_lo_f32(word), bf16x2_hi_f32(word), gates[g], w_word, eps
                        )
                    ],
                )
            else:
                if cutlass.const_expr(zero_inactive_out):
                    gstore(address, [Uint32(0)])
    cute.arch.fence_view_async_shared()


# ------------------------------------------------------------------------------------------------ standalone kernel
THREADS = 128
# Placements of the norm (dispatch.Plan.gated_norm): "standalone" = GatedNormKernel after the op's kernels; every other
# value names an epilogue implementation of GdpStages (gated_norm_impl). EPILOGUE_IMPLS lists those; a new
# implementation is added here and branched on in GdpStages._solve_output, and becomes selectable from the dispatch's
# placement table. Every placement writes the same bytes.
EPILOGUE_IMPLS = ("epilogue_lanes", "epilogue_smem_rows")
PLACEMENTS = EPILOGUE_IMPLS + ("standalone",)


@cute.jit
def normalize_lanes(words, gated, eps: cutlass.Constexpr, lanes: cutlass.Constexpr):
    """normalize for a row held by `lanes` lanes (1, 2, 4 or 8; consecutive lanes; each lane 64 / lanes values: words
    = 32 / lanes packed BF16x2, gated = (64 / lanes gate factors, 32 / lanes weight words)). The same operations and
    the same summation tree as `normalize` (pair sums i of values 2i, 2i + 1, i = 0..31, then the butterfly at
    16, 8, 4, 2, 1 over the 32 pair sums: distances of at least a lane's pair count are shuffles, the rest in-thread),
    so the bytes equal normalize's for any `lanes`."""
    g, ww = gated
    n = HEAD_DIM // lanes  # values per lane
    pairs = n // 2  # pair sums per lane
    ys = []
    for k in cutlass.range_constexpr(n // 2):
        ys.append(
            _mul2((g[2 * k], g[2 * k + 1]), (bf16x2_lo_f32(words[k]), bf16x2_hi_f32(words[k])))
        )
    s = []
    for k in cutlass.range_constexpr(0, n // 2, 2):
        odd = (ys[k][1], ys[k + 1][1])
        even = (ys[k][0], ys[k + 1][0])
        s.extend(cute.arch.fma_packed_f32x2(even, even, _mul2(odd, odd)))
    for level in cutlass.range_constexpr(5):
        d = 16 >> level
        if cutlass.const_expr(d >= pairs):
            other = [cute.arch.shuffle_sync_bfly(v, offset=d // pairs) for v in s]
        else:
            other = [s[i ^ d] for i in range(pairs)]
        if cutlass.const_expr(pairs == 1):
            s = [s[0] + other[0]]
        else:
            new_s = []
            for i in cutlass.range_constexpr(0, pairs, 2):
                new_s.extend(_add2((s[i], s[i + 1]), (other[i], other[i + 1])))
            s = new_s
    inv_rms = inv_rms_of(s[0], eps)
    normed = cute.make_rmem_tensor((n // 2,), Uint32)
    for k in cutlass.range_constexpr(n // 2):
        o = _mul2(_mul2(ys[k], (inv_rms, inv_rms)), (bf16x2_lo_f32(ww[k]), bf16x2_hi_f32(ww[k])))
        normed[k] = pack_bf16x2(o[0], o[1])
    return normed


class GatedNormKernel:
    """The gated norm of the op's out rows in place, after the GDP / fused kernel (the dispatch's "standalone"
    placement, for launches with many items per CTA, where the epilogue form sits on every item's critical path).

    LANES lanes per (token, head) row (each 64 / LANES consecutive values, 16-B loads of out and z, the weight from
    L2), THREADS threads per CTA; `normalize_lanes` keeps the epilogue's operations and summation tree, so the bytes
    equal the epilogue form's. Rows the op leaves unspecified or +0 (tokens >= valid_len, padding requests) are not
    written. With pdl, the kernel waits (griddepcontrol.wait) before reading out; it is launched as the GDP / fused
    kernel's programmatic dependent, so its launch overlaps that kernel's tail. It is issue-bound (not DRAM-bound):
    fewer lanes per row amortize the per-row work (the integer index divisions and the rsqrt) and drop shuffles."""

    LANES = 8
    # Row count (B T H) from which 4 lanes per row beat 8: the kernel is issue-bound, so fewer per-row instructions
    # win once enough rows are in flight. Tuned on B200, used on every arch.
    FOUR_LANES_FROM_ROWS = 98304

    def __init__(
        self,
        tokens: int,
        heads: int,
        eps: float,
        null_block_id: int,
        pdl: bool,
        launch_dependents: bool = False,
        lanes: int | None = None,
        wide_rows: tuple = (),
    ):
        self.tokens, self.heads, self.eps, self.pdl = tokens, heads, float(eps), pdl
        # B is a run-time extent (out.shape[0]); the B-derived choices are lanes (lanes_for_rows) and wide_rows (the
        # names, "out" / "z", of the tensors spanning >= 2^31 elements: 64-bit row offsets, host.wide_rows).
        self.wide_rows = tuple(wide_rows)
        self.launch_dependents = bool(launch_dependents and pdl)
        self.live_min = null_block_id + 1
        self.lanes = self.LANES if lanes is None else int(lanes)
        assert self.lanes in (1, 2, 4, 8)
        self.threads = THREADS

    @cute.jit
    def __call__(
        self,
        out: cute.Tensor,
        z: cute.Tensor,
        weight: cute.Tensor,
        valid_len: cute.Tensor,
        state_indices: cute.Tensor,
        stream,
    ):
        total_threads = out.shape[0] * self.tokens * self.heads * self.lanes
        self.kernel(out, z, weight, valid_len, state_indices).launch(
            grid=((total_threads + self.threads - 1) // self.threads, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        out: cute.Tensor,
        z: cute.Tensor,
        weight: cute.Tensor,
        valid_len: cute.Tensor,
        state_indices: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gid = bidx * self.threads + tidx
        groups = out.shape[0] * self.tokens * self.heads
        group = gid // self.lanes
        in_range = group < groups
        # Lanes past the last row normalize the last row again (every lane takes part in the shuffles) and store
        # nothing.
        group = sel(in_range, group, groups - 1, Int32)
        n = HEAD_DIM // self.lanes
        j = gid % self.lanes
        row = group // self.heads  # b T + t, the z row
        head = group % self.heads
        batch = row // self.tokens
        token = row % self.tokens
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        live = in_range & (token < valid_len[batch]) & (state_indices[batch] >= self.live_min)
        out_address = (
            # pyrefly: ignore[missing-attribute]
            out[wide_index(out, batch, "out" in self.wide_rows), token, head, None].iterator + j * n
        ).toint()
        words = cute.make_rmem_tensor((n // 2,), Uint32)
        words.fill(0)
        if in_range:  # (lanes past the last row read nothing that other lanes write in place)
            for c in cutlass.range_constexpr(n // 8):
                chunk = gload(out_address + c * 16, 4)
                for i in cutlass.range_constexpr(4):
                    words[4 * c + i] = chunk[i]
        col = head * HEAD_DIM + j * n
        z_address = (
            z.iterator + cute.crd2idx((wide_index(z, row, "z" in self.wide_rows), col), z.layout)
        ).toint()
        zw = []
        ww = []
        for c in cutlass.range_constexpr(n // 8):
            zw.extend(gload(z_address + c * 16, 4))
            ww.extend(gload((weight.iterator + col + c * 8).toint(), 4))
        if cutlass.const_expr(self.launch_dependents):
            # The caller's next kernel may start its pre-wait prologue now; its griddepcontrol.wait still waits for
            # this grid's completion and memory flush.
            cute.arch.griddepcontrol_launch_dependents()
        g = []
        for c in cutlass.range_constexpr(n // 8):
            g.extend(gate_factors(zw[4 * c : 4 * c + 4]))
        normed = normalize_lanes(words, (g, ww), self.eps, self.lanes)
        if live:
            for c in cutlass.range_constexpr(n // 8):
                gstore(out_address + c * 16, [normed[4 * c + i] for i in range(4)])


GatedNormKernel.kernel.set_name_prefix(
    GatedNormKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

_NORM_KERNELS = {}  # key -> GatedNormKernel; key = ('gated_norm_standalone', T, H, eps, null_block_id, pdl,
#                         launch_dependents and pdl, lanes, wide_rows)


def lanes_for_rows(rows):
    """Lanes per (row, head) of the standalone norm kernels for rows = B T H (GatedNormKernel.FOUR_LANES_FROM_ROWS)."""
    return 4 if rows >= GatedNormKernel.FOUR_LANES_FROM_ROWS else GatedNormKernel.LANES


def standalone_kernel(
    tokens, heads, eps, null_block_id, pdl, launch_dependents=False, rows=0, wide_rows=()
):
    """(compile-key part, GatedNormKernel) of the standalone placement (built once per key; compiled as part of the
    op's host function, fused.FusedThenNorm / pair.SeparatePair); its B-derived choices: rows = B T H picks the lanes
    per row, wide_rows (host.wide_rows of out and z) the 64-bit row offsets."""
    lanes = lanes_for_rows(rows)
    key = (
        "gated_norm_standalone",
        tokens,
        heads,
        float(eps),
        int(null_block_id),
        bool(pdl),
        bool(launch_dependents and pdl),
        lanes,
        tuple(wide_rows),
    )
    if key not in _NORM_KERNELS:
        _NORM_KERNELS[key] = GatedNormKernel(
            tokens, heads, eps, null_block_id, pdl, launch_dependents, lanes, wide_rows
        )
    return key, _NORM_KERNELS[key]


class GatedRmsNormKernel:
    """op.gdp_gated_rmsnorm: the standalone placement's norm over generic rows (no replay metadata): x, z and out BF16
    [rows, 64 heads] (each a 2-D view with unit column stride, 16-B aligned base and row stride; rows a run-time
    extent), weight BF16 [64 heads]. Per (row, head) the same loads, lane layout (`lanes` per 64-value head, 4 from
    GatedNormKernel.FOUR_LANES_FROM_ROWS rows x heads, else 8), gate and `normalize_lanes` as GatedNormKernel, so it
    writes the same bytes as the op's standalone placement on the same x, z and weight. out may be x (in place)."""

    def __init__(self, heads: int, eps: float, pdl: bool, lanes: int):
        self.heads, self.eps, self.pdl, self.lanes, self.threads = (
            heads,
            float(eps),
            pdl,
            lanes,
            THREADS,
        )

    @cute.jit
    def __call__(
        self, x: cute.Tensor, z: cute.Tensor, weight: cute.Tensor, out: cute.Tensor, stream
    ):
        total_threads = x.shape[0] * self.heads * self.lanes
        self.kernel(x, z, weight, out).launch(
            grid=((total_threads + self.threads - 1) // self.threads, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, x: cute.Tensor, z: cute.Tensor, weight: cute.Tensor, out: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gid = bidx * self.threads + tidx
        groups = x.shape[0] * self.heads
        group = gid // self.lanes
        in_range = group < groups
        # Lanes past the last row normalize the last row again (every lane takes part in the shuffles) and store
        # nothing.
        group = sel(in_range, group, groups - 1, Int32)
        n = HEAD_DIM // self.lanes
        j = gid % self.lanes
        row = Int64(group // self.heads)  # 64-bit row offsets: rows is a run-time extent
        col = (group % self.heads) * HEAD_DIM + j * n
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        x_address = (x.iterator + cute.crd2idx((row, col), x.layout)).toint()
        z_address = (z.iterator + cute.crd2idx((row, col), z.layout)).toint()
        out_address = (out.iterator + cute.crd2idx((row, col), out.layout)).toint()
        words = cute.make_rmem_tensor((n // 2,), Uint32)
        words.fill(0)
        if in_range:  # (lanes past the last row read nothing that other lanes write in place)
            for c in cutlass.range_constexpr(n // 8):
                chunk = gload(x_address + c * 16, 4)
                for i in cutlass.range_constexpr(4):
                    words[4 * c + i] = chunk[i]
        zw = []
        ww = []
        for c in cutlass.range_constexpr(n // 8):
            zw.extend(gload(z_address + c * 16, 4))
            ww.extend(gload((weight.iterator + col + c * 8).toint(), 4))
        g = []
        for c in cutlass.range_constexpr(n // 8):
            g.extend(gate_factors(zw[4 * c : 4 * c + 4]))
        normed = normalize_lanes(words, (g, ww), self.eps, self.lanes)
        if in_range:
            for c in cutlass.range_constexpr(n // 8):
                gstore(out_address + c * 16, [normed[4 * c + i] for i in range(4)])


GatedRmsNormKernel.kernel.set_name_prefix(
    GatedRmsNormKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
