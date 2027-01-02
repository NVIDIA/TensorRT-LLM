# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GDN verify step's conv without its window snapshots and its pool advance (`conv_lean`),
and the promotion that builds the accepted window from the step's raw rows (`promote_x`).

Stock pair (`causal_conv1d_triton_update` with snapshots, then the runtime's
`promote_conv_and_advance_replay_triton`): the conv of a verify step reads a request's window
(3 columns) and its T new rows, writes the T outputs, T window snapshots of 3 columns each and
the advanced pool window; after the step one launch copies the accepted snapshot of every layer
into the pool and advances the replay bookkeeping. At T = 4 the snapshots and the advance are
15 column stores a channel besides the 4 outputs.

Lean pair: `conv_lean` writes the T outputs and the T raw input rows (the q|k|v columns of the
input projection, `xsave [layers, max_batch, T, C]`) and leaves the pool as it was. After the
step `promote_x` writes each request's window from what the snapshots were made of -- with k
accepted tokens the new window is elements k .. k+2 of `[old0, old1, old2, x0, ..., x(T-1)]`,
the values snapshot k-1 holds -- and advances the bookkeeping of the request's replay slot with
the stock promotion's statements (layer 0's first tile).

Values: the conv output is the stock kernel's statements in the stock order (bf16 products,
fp32 accumulation from zero in tap order, `acc / (1 + exp(-acc))`, one rounding), so it is
bitwise the stock launch's; the promoted window holds the bf16 values the accepted snapshot
holds; the bookkeeping is the stock arithmetic. Width 4 (3 pool columns) only.

What differs from the stock pair, by construction:
- between the conv and the promotion the pool holds the pre-step window (stock: the window
  after all T rows). The next reader of the conv pool is the next step's conv, behind the
  promotion.
- the snapshot buffer is not written; only the stock promotion reads it.
- a row on the pad slot: both launches skip it (no output row, no saved row, no window, no
  bookkeeping).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

#: The conv's kernel width (3 pool columns + the new row).
WIDTH = 4
#: The conv's launch shape: channels a program and warps (GB300 micro, best of nine at 24
#: requests a rank).
BLOCK_N, NUM_WARPS = 512, 16
#: The promotion's channels a program.
PROMOTE_BLOCK_N = 2048
#: An attention-DP rank's GDN conv width (all 16 k / 48 v heads) and its input-projection row
#: stride (`[q | k | v | z | a | b]`).
DP_DIM, DP_X_STRIDE = 10240, 16480
#: GDN layers a rank's stacked conv pool and `xsave` hold.
GDN_LAYERS = 36


@triton.jit
def _conv_lean_kernel(
    x_ptr,  # [rows, >= C] bf16, row stride `stride_x_row`: the in-proj output, q|k|v first
    w_ptr,  # [C, 4]
    state_ptr,  # one layer's pool view [slots, C, 3]
    slot_ptr,  # [n] int: the pool slot of batch row b
    xrow_ptr,  # [n] int: the row of `xs` batch row b writes (`intermediate_state_indices`)
    o_ptr,  # [rows, C] contiguous
    xs_ptr,  # one layer's [max_batch, T, C] contiguous
    stride_x_row,
    stride_state_slot,
    pad_slot_id: tl.constexpr,
    C: tl.constexpr,
    T: tl.constexpr,
    BLOCK: tl.constexpr,
    WAIT: tl.constexpr,
    RELEASE: tl.constexpr,
):
    if RELEASE:
        tl.extra.cuda.gdc_launch_dependents()
    b = tl.program_id(0)
    slot = tl.load(slot_ptr + b).to(tl.int64)
    if slot == pad_slot_id:
        # Not a sequence: no output row, no saved row (the stock kernel's rule).
        return
    xrow = tl.load(xrow_ptr + b).to(tl.int64)
    feats = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    sbase = state_ptr + slot * stride_state_slot + feats * 3
    col0 = tl.load(sbase)
    col1 = tl.load(sbase + 1)
    col2 = tl.load(sbase + 2)
    wbase = w_ptr + feats * 4
    w0 = tl.load(wbase)
    w1 = tl.load(wbase + 1)
    w2 = tl.load(wbase + 2)
    w3 = tl.load(wbase + 3)
    if WAIT:
        # A PDL dependent of the producer of x: the slot, the window and the taps (data of
        # earlier steps and parameters, which the producer does not write) are read above.
        gdc_wait_with_memory_clobber()
    # All T rows in flight before the first store (the stores may alias for ptxas).
    xs = ()
    for t in tl.static_range(T):
        xs = xs + (tl.load(x_ptr + (b * T + t) * stride_x_row + feats),)
    for t in tl.static_range(T):
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        acc += col0 * w0
        acc += col1 * w1
        acc += col2 * w2
        acc += xs[t] * w3
        col0 = col1
        col1 = col2
        col2 = xs[t]
        acc = acc / (1 + tl.exp(-acc))
        tl.store(o_ptr + (b * T + t) * C + feats, acc)
        tl.store(xs_ptr + (xrow * T + t) * C + feats, xs[t])


#: Vectorized CuTe conv1d v4 path for seqlen=4 (default on; set =0 to fall back to Triton).
_CONV_V4 = os.environ.get("TRTLLM_QWEN4_EXP_CONV_V4", "1") != "0"
#: Opt-in vectorized Triton conv1d fallback for C%1024==0 (default off; set =1 to enable).
_GDN_VEC = os.environ.get("TRTLLM_QWEN4_EXP_GDN_VEC", "0") == "1"
#: Vectorized conv-state promotion kernel (default on; set =0 to disable).
_PROMOTE_VEC = os.environ.get("TRTLLM_QWEN4_EXP_PROMOTE_VEC", "1") != "0"


#: Default-off tuning override (`THxCPTH`, e.g. `128x1` or `64x4`) for `conv_lean_v4`.
CONV_V4_CFG_ENV = "TRTLLM_QWEN4_EXP_CONV_V4_CFG"
_CONV_V4_CFG = os.environ.get(CONV_V4_CFG_ENV, "").strip()


def _conv_v4_plan(
    c: int, n: int, x_stride: int, cs_stride: int, x_ptr: int, cs_ptr: int, w_ptr: int, xs_ptr: int
) -> tuple[int, int] | None:
    """Choose `(TH, CPTH)` for `_conv_lean_v4_kernel`, or None if alignment/divisibility forbids it."""
    override = _CONV_V4_CFG
    cands: list[tuple[int, int]] | None = None
    if override and "x" in override:
        a, _, b = override.partition("x")
        try:
            th_o, cpth_o = int(a), int(b)
        except ValueError:
            cands = []
        else:
            cands = (
                [(th_o, cpth_o)]
                if th_o in (32, 64, 128, 256, 512, 1024) and cpth_o in (1, 2, 4, 8)
                else []
            )
    if cands is None:
        if n <= 4 and c <= 2560:
            # 128 threads x 1 channel/thread: minimal per-thread critical path and <= 80 CTAs
            # (TEP8: 10..40 CTAs, TEP4: 20..80 CTAs), keeping conv + replay inside one SM103 PDL wave.
            cands = [(128, 1), (64, 1), (32, 2), (32, 4), (32, 8)]
        elif c % 512 == 0:
            cands = [(64, 8), (32, 8), (32, 4), (32, 2)]
        else:
            cands = [(32, 8), (32, 4), (32, 2)]
    for th, cpth in cands:
        if (
            th not in (32, 64, 128, 256, 512, 1024)
            or cpth not in (1, 2, 4, 8)
            or c % (th * cpth) != 0
        ):
            continue
        align_b = cpth * 2
        w_align_b = 8 if cpth == 1 else 16
        if (
            w_ptr % w_align_b == 0
            and x_stride % cpth == 0
            and cs_stride % cpth == 0
            and x_ptr % align_b == 0
            and cs_ptr % align_b == 0
            and xs_ptr % align_b == 0
        ):
            return th, cpth
    return None


def _conv_lean(x, weight, conv_state, slots, xrows, xsave, seqlen, pad_slot_id, block_n,
               num_warps, wait, release) -> torch.Tensor:  # fmt: skip
    rows = x.shape[0]
    n = rows // seqlen
    c = weight.shape[0]
    out = torch.empty((rows, c), dtype=x.dtype, device=x.device)
    if n == 0:
        return out
    if (
        _CONV_V4
        and x.dtype == torch.bfloat16
        and 1 <= int(seqlen) <= 8
        and x.stride(1) == 1
        and conv_state.stride(1) == 3
        and conv_state.stride(2) == 1
        and slots.dtype == torch.int32
        and xrows.dtype == torch.int32
        and slots.is_contiguous()
        and xrows.is_contiguous()
        and weight.is_contiguous()
        and xsave.is_contiguous()
    ):
        plan = _conv_v4_plan(
            c,
            n,
            x.stride(0),
            conv_state.stride(0),
            x.data_ptr(),
            conv_state.data_ptr(),
            weight.data_ptr(),
            xsave.data_ptr(),
        )
        if plan is not None:
            return _conv_lean_v4_dispatch(
                x,
                weight,
                conv_state,
                slots,
                xrows,
                xsave,
                seqlen,
                pad_slot_id,
                wait,
                release,
                plan=plan,
                out=out,
            )
    if (
        _GDN_VEC
        and x.dtype == torch.bfloat16
        and c % 1024 == 0
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and conv_state.stride(0) % 8 == 0
        and conv_state.stride(1) == 3
        and conv_state.stride(2) == 1
        and x.data_ptr() % 16 == 0
        and conv_state.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and xsave.data_ptr() % 16 == 0
        and slots.dtype == torch.int32
        and xrows.dtype == torch.int32
        and slots.is_contiguous()
        and xrows.is_contiguous()
    ):
        return _conv_lean_vec_dispatch(
            x, weight, conv_state, slots, xrows, xsave, seqlen, pad_slot_id, wait, release
        )
    bn = block_n if c % block_n == 0 else (256 if c % 256 == 0 else block_n)
    assert c % bn == 0, f"gdn_conv_lean: c={c} is not divisible by bn={bn}"
    _conv_lean_kernel[(n, c // bn)](
        x, weight, conv_state, slots, xrows, out, xsave, x.stride(0), conv_state.stride(0),
        pad_slot_id=pad_slot_id, C=c, T=seqlen, BLOCK=bn, WAIT=wait, RELEASE=release,
        num_warps=num_warps, **({"launch_pdl": True} if wait else {}),
    )  # fmt: skip
    return out


def _lean_cell(why: str, batch: int, **kw) -> Cell:
    """An attention-DP rank's verify call: 10240 channels of x at row stride 16480, 4 rows a
    request, the layer's view of a 36-layer conv page, `xsave` a layer's view."""
    spec = dict(dim=DP_DIM, x_row_stride=DP_X_STRIDE, batch=batch, seqlen=4, pool_slots=96)
    spec.update(kw)
    return Cell(why=why, spec=spec)


class GdnConvLean(OpWrapper):
    """The verify step's multi-token conv over a request's window and its T new rows, out of
    place, with no window snapshots and no pool advance; the raw rows are saved instead.

    Batch row `b`, slot `s = slots[b]`: `window = [conv_state[s, :, 0:3], x[b*T : b*T+T, :C]^T]`,
    `out[b*T + t, c] = silu(sum_j bf16(weight[c, j] * window[c, t + j]))` -- each product rounded
    to bf16, accumulated in fp32 from zero in tap order, SiLU as `acc / (1 + exp(-acc))`, rounded
    once -- and `xsave[xrows[b], t, :] = x[b*T + t, :C]`. The pool is read, never written.

    Fusion boundary: the window read, the conv, SiLU and the raw-row store. The projection, the
    q/k/v split and the promotion (`promote_x`) are the caller's.

    Returns a fresh `[rows, C]` token-major tensor. A row whose slot equals `pad_slot_id` is not
    written (its output rows are allocator garbage, its `xsave` row is untouched).

    `wait`: the launch is a programmatic dependent of the producer of `x` (it reads the slots,
    the window and the taps before `griddepcontrol.wait`, `x` after it). `release`: it signals
    its own dependents at its start (they read the output after their own wait).
    """

    ARCHS = SERVED_ARCHS

    # spec keys: dim, x_row_stride, batch, seqlen, pool_slots, pool_layers (default 36: the
    # layer is the last of a page this deep), wait / release (default True), pad (a batch row
    # on the pad slot).
    CELLS: tuple[Cell, ...] = (
        _lean_cell("dep rank verify, 5 requests x 4 rows (20 rows, the lean floor)", 5),
        _lean_cell("dep rank verify, 12 requests x 4 rows", 12),
        _lean_cell("dep rank verify, 64 requests x 4 rows (256 rows, the lean ceiling)", 64),
        _lean_cell("dep rank verify, 2 requests x 4 rows (DP_LOWROWS=2)", 2),
        _lean_cell("no PDL attributes (eager form)", 8, wait=False, release=False),
        _lean_cell("a batch row on the pad slot is skipped", 6, pad=3),
    )

    note = """
    Metadata consumed: none.

    Call site: an attention-DP rank's generation-only verify step (`_gdn_verify` under
    `DP_GDN_CONV_LEAN_ENV`): `x` the `[n * 4, 10240]` q|k|v column view of the `[n * 4, 16480]`
    input projection, the layer's conv view of the stacked pool, `slots` the step's state
    indices, `xrows` the manager's `intermediate_state_indices`, `xsave` the layer's view of the
    target's `[36, max_batch, 4, 10240]` buffer. Certified at 2..64 requests of 4 rows.

    Bitwise the stock conv's output (`causal_conv1d_triton_update`, the same statements in the
    same order); the GPU test also holds `conv_lean` + `promote_x` against the stock conv with
    snapshots + `promote_conv_and_advance_replay_triton`, window and bookkeeping bitwise.

    Not guarded (content): duplicate slots or `xsave` rows race; out-of-range slot values are an
    illegal access.

    Hard limits: the channel count must be a multiple of `block_n` (no channel mask); `x`'s
    column stride 1; the pool view `[slots, C, 3]` with strides `(s, 3, 1)`.
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        slots: torch.Tensor,
        xrows: torch.Tensor,
        xsave: torch.Tensor,
        seqlen: int,
        pad_slot_id: int,
        block_n: int = BLOCK_N,
        num_warps: int = NUM_WARPS,
        wait: bool = True,
        release: bool = True,
    ) -> torch.Tensor:
        return _conv_lean(
            x, weight, conv_state, slots, xrows, xsave, seqlen, pad_slot_id, block_n, num_warps,
            wait, release,
        )  # fmt: skip

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        slots: torch.Tensor,
        xrows: torch.Tensor,
        xsave: torch.Tensor,
        seqlen: int,
        pad_slot_id: int,
        block_n: int = BLOCK_N,
        num_warps: int = NUM_WARPS,
        wait: bool = True,
        release: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(out, xsave)` as the call leaves them; mutates nothing. Rows the op leaves unwritten
        are NaN in `out`. `block_n`, `num_warps`, `wait` and `release` are ignored. Products in
        the operand dtype, as the kernel forms them."""
        c = weight.shape[0]
        rows = x.shape[0]
        n = rows // seqlen
        out = torch.full((rows, c), float("nan"), dtype=x.dtype, device=x.device)
        saved = xsave.clone()
        for b, (slot, row) in enumerate(zip(slots[:n].tolist(), xrows[:n].tolist())):
            if slot == pad_slot_id:
                continue
            new = x[b * seqlen : (b + 1) * seqlen, :c]
            full = torch.cat([conv_state[slot], new.t()], dim=1)
            acc = torch.zeros(c, seqlen, dtype=torch.float32, device=x.device)
            for j in range(WIDTH):
                acc = acc + (weight[:, j].unsqueeze(1) * full[:, j : j + seqlen]).float()
            acc = acc / (1.0 + torch.exp(-acc))
            out[b * seqlen : (b + 1) * seqlen] = acc.t().to(x.dtype)
            saved[row] = new
        return out, saved

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        slots: torch.Tensor,
        xrows: torch.Tensor,
        xsave: torch.Tensor,
        seqlen: int,
        pad_slot_id: int,
        block_n: int = BLOCK_N,
        num_warps: int = NUM_WARPS,
        wait: bool = True,
        release: bool = True,
    ) -> None:
        c = weight.shape[0]
        rows = x.shape[0]
        assert rows % seqlen == 0 and min(slots.shape[0], xrows.shape[0]) >= rows // seqlen, (
            f"{rows} rows do not divide into requests of {seqlen}, or fewer slots / xsave rows "
            "than requests -- the kernel reads past the index tensors"
        )
        assert x.dtype == weight.dtype == conv_state.dtype == xsave.dtype == torch.bfloat16
        # The tap loads are unmasked and hard-coded to 4 taps.
        assert weight.shape[1] == WIDTH and weight.is_contiguous(), (
            f"weight must be a contiguous [C, {WIDTH}]; got {tuple(weight.shape)} -- another "
            "width is read as a width-4 conv"
        )
        assert tuple(conv_state.shape[1:]) == (c, WIDTH - 1) and conv_state.stride()[1:] == (
            WIDTH - 1,
            1,
        ), f"conv_state must be [slots, {c}, 3] with strides (s, 3, 1)"
        # No channel mask: a remainder would read and write past the row.
        assert (c % block_n == 0 or c % 256 == 0) and x.stride(1) == 1 and x.shape[1] >= c, (
            f"{c} channels must be a multiple of block_n {block_n} (or 256), x's columns "
            "unit-strided and at least C wide"
        )
        assert xsave.is_contiguous() and tuple(xsave.shape[1:]) == (seqlen, c), (
            f"xsave must be a contiguous [max_batch, {seqlen}, {c}] layer view; got "
            f"{tuple(xsave.shape)} -- another layout is written at the wrong offsets"
        )


gdn_conv_lean = GdnConvLean()


def conv_lean(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    xrows: torch.Tensor,
    xsave: torch.Tensor,
    seqlen: int,
    *,
    pad_slot_id: int = -1,
    block_n: int = BLOCK_N,
    num_warps: int = NUM_WARPS,
    wait: bool = True,
    release: bool = True,
) -> torch.Tensor:
    """`gdn_conv_lean` with keyword defaults (the target's call)."""
    return gdn_conv_lean(
        x, weight, conv_state, slots, xrows, xsave, seqlen, pad_slot_id, block_n, num_warps,
        wait, release,
    )  # fmt: skip


@triton.jit
def _promote_x_kernel(
    xs_ptr,  # [layers, max_batch, T, C] contiguous
    pool_ptr,  # [layers, slots, C, 3] view (layer and slot strided)
    acc_ptr,  # [n] int: accepted tokens, 1..T
    src_ptr,  # [n] int: the row of `xs` of batch row g (`source_state_indices`)
    slot_ptr,  # [n] int: the pool slot of batch row g
    ridx_ptr,  # [n] int: the replay slot of batch row g (the bookkeeping's row)
    dummy_ptr,  # [n] bool: batch row g is a dummy request
    pnat_ptr,  # [replay slots] int32, element stride `pnat_stride`
    cbi_ptr,  # [replay slots] int32, element stride `cbi_stride`
    num_gens,
    pnat_stride,
    cbi_stride,
    xs_s_layer,
    pool_s_layer,
    pool_s_slot,
    pad_slot_id: tl.constexpr,
    C: tl.constexpr,
    T: tl.constexpr,
    STEP: tl.constexpr,
    HIST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pair = tl.program_id(0)
    tile = tl.program_id(1)
    layer = (pair // num_gens).to(tl.int64)
    g = pair % num_gens
    slot = tl.load(slot_ptr + g).to(tl.int64)
    if slot == pad_slot_id:
        return
    k = tl.load(acc_ptr + g).to(tl.int32)
    row = tl.load(src_ptr + g).to(tl.int64)
    # The replay bookkeeping is batch-scoped: layer 0's first tile owns it (the statements of
    # `promote_conv_and_advance_replay_triton`).
    if (layer == 0) & (tile == 0):
        is_dummy = tl.load(dummy_ptr + g)
        rslot = tl.load(ridx_ptr + g).to(tl.int64)
        pnat = tl.load(pnat_ptr + rslot * pnat_stride)
        cbi = tl.load(cbi_ptr + rslot * cbi_stride)
        wrote = pnat + STEP > HIST
        tl.store(pnat_ptr + rslot * pnat_stride, tl.where(wrote, k, pnat + k), mask=~is_dummy)
        tl.store(cbi_ptr + rslot * cbi_stride, tl.where(wrote, 1 - cbi, cbi), mask=~is_dummy)
    feats = tile * BLOCK + tl.arange(0, BLOCK)
    live = feats < C
    pbase = pool_ptr + layer * pool_s_layer + slot * pool_s_slot + feats * 3
    xbase = xs_ptr + layer * xs_s_layer + (row * T) * C + feats
    # New window = elements k .. k+2 of [old0, old1, old2, x0 .. x(T-1)]: element e is pool
    # column e when e < 3, else raw row e - 3 (element k+2 is always a raw row). Masked loads:
    # the side not taken is not read. All loads precede the stores.
    e0 = k
    e1 = k + 1
    p0 = tl.load(pbase + tl.minimum(e0, 2), mask=live & (e0 < 3), other=0.0)
    x0 = tl.load(xbase + tl.maximum(e0 - 3, 0).to(tl.int64) * C, mask=live & (e0 >= 3), other=0.0)
    p1 = tl.load(pbase + tl.minimum(e1, 2), mask=live & (e1 < 3), other=0.0)
    x1 = tl.load(xbase + tl.maximum(e1 - 3, 0).to(tl.int64) * C, mask=live & (e1 >= 3), other=0.0)
    x2 = tl.load(xbase + (k - 1).to(tl.int64) * C, mask=live)
    tl.store(pbase, tl.where(e0 < 3, p0, x0), mask=live)
    tl.store(pbase + 1, tl.where(e1 < 3, p1, x1), mask=live)
    tl.store(pbase + 2, x2, mask=live)


def _promote_x(pool_stack, xsave, src_rows, slots, accepted, dummy, pnat, cbi, replay_slots,
               step_width, history, pad_slot_id, block_n) -> None:  # fmt: skip
    layers, _, c, _ = pool_stack.shape
    n = slots.shape[0]
    if n == 0:
        return
    ridx = slots if replay_slots is None else replay_slots
    if (
        _PROMOTE_VEC
        and pool_stack.dtype == torch.bfloat16
        and c % 256 == 0
        and pool_stack.stride(2) == 3
        and pool_stack.stride(3) == 1
        and pool_stack.stride(0) % 8 == 0
        and pool_stack.stride(1) % 8 == 0
        and xsave.stride(0) % 8 == 0
        and pool_stack.data_ptr() % 16 == 0
        and xsave.data_ptr() % 16 == 0
        and accepted.dtype == torch.int32
        and slots.dtype == torch.int32
        and src_rows.dtype == torch.int32
        and ridx.dtype == torch.int32
        and accepted.is_contiguous()
        and slots.is_contiguous()
        and src_rows.is_contiguous()
        and ridx.is_contiguous()
        and dummy.is_contiguous()
    ):
        _promote_x_vec_dispatch(
            pool_stack,
            xsave,
            src_rows,
            slots,
            accepted,
            dummy,
            pnat,
            cbi,
            replay_slots,
            step_width,
            history,
            pad_slot_id,
        )
        return
    _promote_x_kernel[(layers * n, triton.cdiv(c, block_n))](
        xsave, pool_stack, accepted, src_rows, slots, ridx, dummy, pnat, cbi, n,
        pnat.stride(0), cbi.stride(0), xsave.stride(0), pool_stack.stride(0),
        pool_stack.stride(1), pad_slot_id=pad_slot_id, C=c, T=xsave.shape[2], STEP=step_width,
        HIST=history, BLOCK=block_n, num_warps=4,
    )  # fmt: skip


class GdnPromoteX(OpWrapper):
    """The lean verify step's promotion, one launch over every layer: batch row `g` read its T
    raw rows into `xsave[:, src_rows[g]]`, owns pool slot `slots[g]` and replay slot
    `replay_slots[g]` (None: `slots[g]`) and accepted `k = accepted[g]` (1..T) tokens.

    `pool_stack[l, slots[g], :, j]` becomes element `k + j` of `[pool[l, slots[g], :, 0:3],
    xsave[l, src_rows[g], 0:T, :]^T]` for j = 0, 1, 2 -- the window the stock conv's snapshot
    `k - 1` holds. The bookkeeping of `replay_slots[g]` advances as the stock promotion's does:
    `wrote = pnat + step_width > history`; `pnat <- wrote ? k : pnat + k`, `cbi <- wrote ? 1 - cbi
    : cbi`; not for a row whose `dummy[g]` is set. A row on `pad_slot_id` is skipped.

    Fusion boundary: the window promotion of every layer and the bookkeeping. In place; returns
    None.
    """

    ARCHS = SERVED_ARCHS

    # spec keys: dim, layers, batch, seqlen, pool_slots, history (default 16), replay (separate
    # replay slots, default False), accepted (a tuple, else a spread over 1..T), dummy (a batch
    # row that is a dummy request), pad (a batch row on the pad slot).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep rank, 36 layers x 12 requests, every accepted count 1..4",
            spec=dict(dim=DP_DIM, layers=GDN_LAYERS, batch=12, seqlen=4, pool_slots=96),
        ),
        Cell(
            why="separate replay slots (the V2 manager's replay region)",
            spec=dict(dim=DP_DIM, layers=4, batch=8, seqlen=4, pool_slots=40, replay=True),
        ),
        Cell(
            why="a dummy request keeps its bookkeeping; its window is promoted",
            spec=dict(dim=DP_DIM, layers=2, batch=6, seqlen=4, pool_slots=24, dummy=2),
        ),
        Cell(
            why="checkpoint wrap: pnat + step width past the history",
            spec=dict(dim=DP_DIM, layers=2, batch=8, seqlen=4, pool_slots=24, history=4),
        ),
        Cell(
            why="a batch row on the pad slot is skipped",
            spec=dict(dim=DP_DIM, layers=2, batch=5, seqlen=4, pool_slots=24, pad=1),
        ),
    )

    note = """
    Metadata consumed: none (the replay bookkeeping is passed in).

    Call site: the wrapped `GDNReplayState._promote_conv_states_and_advance_replay` of a lean
    step (`DP_GDN_CONV_LEAN_ENV`): `pool_stack` the state's `_stacked_conv`, `xsave` the target's
    `[36, max_batch, T, C]` buffer, the batch's `source_state_indices`,
    `destination_state_indices`, `num_accepted_tokens`, `is_dummy_request`, the replay
    metadata's `prev_num_accepted_tokens` / `cache_buf_idx` (int32, any element stride) and the
    promotion's `replay_indices`.

    Not guarded (content): `accepted[g]` must be in 1..T (0 reads `xsave` row -1); duplicate
    slots race.
    """

    def __call__(
        self,
        pool_stack: torch.Tensor,
        xsave: torch.Tensor,
        src_rows: torch.Tensor,
        slots: torch.Tensor,
        accepted: torch.Tensor,
        dummy: torch.Tensor,
        pnat: torch.Tensor,
        cbi: torch.Tensor,
        replay_slots: torch.Tensor | None,
        step_width: int,
        history: int,
        pad_slot_id: int,
        block_n: int = PROMOTE_BLOCK_N,
    ) -> None:
        _promote_x(
            pool_stack, xsave, src_rows, slots, accepted, dummy, pnat, cbi, replay_slots,
            step_width, history, pad_slot_id, block_n,
        )  # fmt: skip

    def reference(
        self,
        pool_stack: torch.Tensor,
        xsave: torch.Tensor,
        src_rows: torch.Tensor,
        slots: torch.Tensor,
        accepted: torch.Tensor,
        dummy: torch.Tensor,
        pnat: torch.Tensor,
        cbi: torch.Tensor,
        replay_slots: torch.Tensor | None,
        step_width: int,
        history: int,
        pad_slot_id: int,
        block_n: int = PROMOTE_BLOCK_N,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`(pool_stack, pnat, cbi)` as the call leaves them, on copies; mutates nothing.
        `block_n` is ignored."""
        pool, pn, cb = pool_stack.clone(), pnat.clone(), cbi.clone()
        n = slots.shape[0]
        ridx = (slots if replay_slots is None else replay_slots)[:n].tolist()
        for g, (slot, row, k) in enumerate(
            zip(slots.tolist(), src_rows[:n].tolist(), accepted[:n].tolist())
        ):
            if slot == pad_slot_id:
                continue
            full = torch.cat([pool_stack[:, slot], xsave[:, row].transpose(1, 2)], dim=2)
            pool[:, slot] = full[:, :, k : k + WIDTH - 1]
            if not bool(dummy[g]):
                r = ridx[g]
                wrote = int(pnat[r]) + step_width > history
                pn[r] = k if wrote else int(pnat[r]) + k
                cb[r] = 1 - int(cbi[r]) if wrote else int(cbi[r])
        return pool, pn, cb

    def is_valid(
        self,
        pool_stack: torch.Tensor,
        xsave: torch.Tensor,
        src_rows: torch.Tensor,
        slots: torch.Tensor,
        accepted: torch.Tensor,
        dummy: torch.Tensor,
        pnat: torch.Tensor,
        cbi: torch.Tensor,
        replay_slots: torch.Tensor | None,
        step_width: int,
        history: int,
        pad_slot_id: int,
        block_n: int = PROMOTE_BLOCK_N,
    ) -> None:
        n = slots.shape[0]
        assert xsave.is_contiguous() and xsave.shape[0] == pool_stack.shape[0], (
            "xsave must be a contiguous [layers, max_batch, T, C] over the pool's layers"
        )
        assert xsave.shape[3] == pool_stack.shape[2] and pool_stack.shape[3] == WIDTH - 1, (
            f"the pool must be [layers, slots, {xsave.shape[3]}, 3]"
        )
        assert pool_stack.stride(2) == WIDTH - 1 and pool_stack.stride(3) == 1, (
            "the pool's channel and column strides must be (3, 1)"
        )
        assert pool_stack.dtype == xsave.dtype == torch.bfloat16
        assert pnat.dtype == cbi.dtype == torch.int32 and dummy.dtype == torch.bool
        assert step_width == xsave.shape[2] and history >= step_width, (
            f"the replay step width {step_width} must be the saved rows a request "
            f"{xsave.shape[2]}, at most the history {history}"
        )
        idx = (src_rows, accepted, dummy) + (() if replay_slots is None else (replay_slots,))
        assert all(t.shape[0] >= n for t in idx), "an index tensor shorter than the batch"


gdn_promote_x = GdnPromoteX()


def promote_x(
    pool_stack: torch.Tensor,
    xsave: torch.Tensor,
    src_rows: torch.Tensor,
    slots: torch.Tensor,
    accepted: torch.Tensor,
    dummy: torch.Tensor,
    pnat: torch.Tensor,
    cbi: torch.Tensor,
    step_width: int,
    history: int,
    *,
    replay_slots: torch.Tensor | None = None,
    pad_slot_id: int = -1,
) -> None:
    """`gdn_promote_x` with keyword defaults (the target's call)."""
    gdn_promote_x(
        pool_stack, xsave, src_rows, slots, accepted, dummy, pnat, cbi, replay_slots,
        step_width, history, pad_slot_id,
    )  # fmt: skip


def precompile(
    c: int,
    seqlen: int,
    history: int,
    x_row_stride: int,
    device,
    *,
    pad_slot_id: int = -1,
    index_dtypes: tuple = (torch.int32,),
    accepted_dtypes: tuple = (torch.int32, torch.int64),
) -> int:
    """Compile both kernels at a model's constants (both index dtypes the runtime hands over,
    separate replay slots and not, strided bookkeeping) by launching them once on small private
    buffers, so that no serving step or graph capture meets the compile. Returns the number of
    launches."""
    bf16 = torch.bfloat16
    max_n = 5
    x = torch.zeros((max_n * seqlen, x_row_stride), dtype=bf16, device=device)
    w = torch.zeros((c, WIDTH), dtype=bf16, device=device)
    pool = torch.zeros((max_n, 2, c, WIDTH - 1), dtype=bf16, device=device)  # [slots, layers, C, 3]
    stack = pool.permute(1, 0, 2, 3)
    xsave = torch.zeros((2, max_n, seqlen, c), dtype=bf16, device=device)
    meta = torch.zeros((max_n, 2), dtype=torch.int32, device=device)  # strided bookkeeping
    dummy = torch.zeros(max_n, dtype=torch.bool, device=device)
    launches = 0
    for it in index_dtypes:
        for n_pre in (2, max_n):
            idx = torch.arange(n_pre, dtype=it, device=device)
            conv_lean(
                x[: n_pre * seqlen, :c],
                w,
                pool[:, 1],
                idx,
                idx,
                xsave[1],
                seqlen,
                pad_slot_id=pad_slot_id,
            )
            launches += 1
        idx = torch.arange(2, dtype=it, device=device)
        idx_hi = torch.arange(max_n, dtype=it, device=device)
        for at in accepted_dtypes:
            for n_pre, cur_idx in ((2, idx), (max_n, idx_hi)):
                acc = torch.ones(n_pre, dtype=at, device=device)
                for replay in (None, cur_idx):
                    promote_x(
                        stack, xsave, cur_idx, cur_idx, acc, dummy[:n_pre], meta[:, 0], meta[:, 1],
                        seqlen, history, replay_slots=replay, pad_slot_id=pad_slot_id,
                    )  # fmt: skip
                    launches += 1
    torch.cuda.synchronize(device)
    return launches


# ---- Vectorized 128-bit Coalesced CuTe DSL fast path (`TRTLLM_QWEN4_EXP_GDN_VEC=1`, bit_mism=0) ----
_GDN_VEC_CACHE: dict = {}


def _build_gdn_vec_kernels():
    if "built" in _GDN_VEC_CACHE:
        return _GDN_VEC_CACHE["built"]
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    # Expose annotation types in module globals (required under `from __future__ import annotations`!)
    globals().update(cuda=cuda, cutlass=cutlass, cute=cute, Int32=Int32, Int64=Int64)

    @dsl_user_op
    def _ldg_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [addr.ir_value(loc=loc, ip=ip)],
                "ld.global.b32 $0, [$1];",
                "=r,l",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ldg_u8(addr: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [addr.ir_value(loc=loc, ip=ip)],
                "{ .reg .u8 t; ld.global.u8 t, [$1]; cvt.u32.u8 $0, t; }",
                "=r,l",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ldg_v4(addr: Int64, *, loc=None, ip=None):
        st = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];",
            "=r,=r,=r,=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), st, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def _stg_v4(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                addr.ir_value(loc=loc, ip=ip),
                w0.ir_value(loc=loc, ip=ip),
                w1.ir_value(loc=loc, ip=ip),
                w2.ir_value(loc=loc, ip=ip),
                w3.ir_value(loc=loc, ip=ip),
            ],
            "st.global.v4.b32 [$0], {$1,$2,$3,$4};",
            "l,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _stg_u32(addr: Int64, v: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
            "st.global.b32 [$0], $1;",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _conv4_silu_bf16(
        c0: Int32, c1: Int32, c2: Int32, c3: Int32, w01: Int32, w23: Int32, *, loc=None, ip=None
    ) -> Int32:
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [
                    c0.ir_value(loc=loc, ip=ip),
                    c1.ir_value(loc=loc, ip=ip),
                    c2.ir_value(loc=loc, ip=ip),
                    c3.ir_value(loc=loc, ip=ip),
                    w01.ir_value(loc=loc, ip=ip),
                    w23.ir_value(loc=loc, ip=ip),
                ],
                """{
                .reg .b32 p01, p23, m0, m1;
                .reg .f32 f0, f1, f2, f3, acc, neg, ex, den, y;
                .reg .b16 h0, h1, h2, h3, yh;
                prmt.b32 p01, $1, $2, 0x5410;
                prmt.b32 p23, $3, $4, 0x5410;
                mul.rn.bf16x2 m0, p01, $5;
                mul.rn.bf16x2 m1, p23, $6;
                mov.b32 {h0, h1}, m0;
                mov.b32 {h2, h3}, m1;
                cvt.f32.bf16 f0, h0;
                cvt.f32.bf16 f1, h1;
                cvt.f32.bf16 f2, h2;
                cvt.f32.bf16 f3, h3;
                add.rn.f32 acc, f0, f1;
                add.rn.f32 acc, acc, f2;
                add.rn.f32 acc, acc, f3;
                mul.rn.f32 neg, acc, 0fBFB8AA3B;
                ex2.approx.ftz.f32 ex, neg;
                add.rn.f32 den, ex, 0f3F800000;
                div.approx.f32 y, acc, den;
                cvt.rn.bf16.f32 yh, y;
                mov.b32 $0, {yh, 0};
            }""",
                "=r,r,r,r,r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @cute.kernel
    def _conv_vec_k(
        x_base: Int64,
        w_base: Int64,
        st_base: Int64,
        slot_base: Int64,
        xrow_base: Int64,
        o_base: Int64,
        xs_base: Int64,
        x_stride: Int64,
        st_stride: Int64,
        pad_slot: Int32,
        C: cutlass.Constexpr[int],
        T_STEP: cutlass.Constexpr[int],
        TH: cutlass.Constexpr[int],
        WAIT: cutlass.Constexpr[bool],
        REL: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(REL):
            cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        b, bidy, _ = cute.arch.block_idx()
        sl = _ldg_u32(slot_base + Int64(b) * 4)
        if sl != pad_slot:
            c0 = bidy * Int32(TH * 8) + tidx * Int32(8)
            xr = _ldg_u32(xrow_base + Int64(b) * 4)
            p_addr = st_base + (Int64(sl) * st_stride + Int64(c0) * 3) * 2
            pv0 = _ldg_v4(p_addr)
            pv1 = _ldg_v4(p_addr + 16)
            pv2 = _ldg_v4(p_addr + 32)
            w_addr = w_base + Int64(c0) * 8
            wv0 = _ldg_v4(w_addr)
            wv1 = _ldg_v4(w_addr + 16)
            wv2 = _ldg_v4(w_addr + 32)
            wv3 = _ldg_v4(w_addr + 48)
            if cutlass.const_expr(WAIT):
                cute.arch.griddepcontrol_wait()
            xs = []
            for t in cutlass.range_constexpr(T_STEP):
                v = _ldg_v4(x_base + (Int64(b * T_STEP + t) * x_stride + Int64(c0)) * 2)
                xs.append(v)
                _stg_v4(
                    xs_base + (Int64(xr * T_STEP + t) * Int64(C) + Int64(c0)) * 2,
                    v[0],
                    v[1],
                    v[2],
                    v[3],
                )
            pw = [
                pv0[0],
                pv0[1],
                pv0[2],
                pv0[3],
                pv1[0],
                pv1[1],
                pv1[2],
                pv1[3],
                pv2[0],
                pv2[1],
                pv2[2],
                pv2[3],
            ]
            tw = [
                wv0[0],
                wv0[1],
                wv0[2],
                wv0[3],
                wv1[0],
                wv1[1],
                wv1[2],
                wv1[3],
                wv2[0],
                wv2[1],
                wv2[2],
                wv2[3],
                wv3[0],
                wv3[1],
                wv3[2],
                wv3[3],
            ]
            mask16 = Int32(0xFFFF)
            out_r = [[] for _ in range(T_STEP)]
            for j in cutlass.range_constexpr(8):
                h0: cutlass.Constexpr = 3 * j
                h1: cutlass.Constexpr = 3 * j + 1
                h2: cutlass.Constexpr = 3 * j + 2
                cc0 = (pw[h0 // 2] >> Int32(16 * (h0 % 2))) & mask16
                cc1 = (pw[h1 // 2] >> Int32(16 * (h1 % 2))) & mask16
                cc2 = (pw[h2 // 2] >> Int32(16 * (h2 % 2))) & mask16
                w01 = tw[2 * j]
                w23 = tw[2 * j + 1]
                for t in cutlass.range_constexpr(T_STEP):
                    xv = (xs[t][j // 2] >> Int32(16 * (j % 2))) & mask16
                    y = _conv4_silu_bf16(cc0, cc1, cc2, xv, w01, w23)
                    out_r[t].append(y)
                    cc0 = cc1
                    cc1 = cc2
                    cc2 = xv
            for t in cutlass.range_constexpr(T_STEP):
                ow = [out_r[t][2 * i] | (out_r[t][2 * i + 1] << Int32(16)) for i in range(4)]
                _stg_v4(
                    o_base + (Int64(b * T_STEP + t) * Int64(C) + Int64(c0)) * 2,
                    ow[0],
                    ow[1],
                    ow[2],
                    ow[3],
                )
        else:
            if cutlass.const_expr(WAIT):
                cute.arch.griddepcontrol_wait()

    @cute.jit
    def _conv_vec_entry(
        x_base: Int64,
        w_base: Int64,
        st_base: Int64,
        slot_base: Int64,
        xrow_base: Int64,
        o_base: Int64,
        xs_base: Int64,
        n_req: Int32,
        x_stride: Int64,
        st_stride: Int64,
        pad_slot: Int32,
        stream: cuda.CUstream,
        C: cutlass.Constexpr[int],
        T_STEP: cutlass.Constexpr[int],
        TH: cutlass.Constexpr[int],
        WAIT: cutlass.Constexpr[bool],
        REL: cutlass.Constexpr[bool],
    ):
        _conv_vec_k(
            x_base,
            w_base,
            st_base,
            slot_base,
            xrow_base,
            o_base,
            xs_base,
            x_stride,
            st_stride,
            pad_slot,
            C,
            T_STEP,
            TH,
            WAIT,
            REL,
        ).launch(
            grid=(n_req, C // (8 * TH), 1), block=(TH, 1, 1), stream=stream, use_pdl=(WAIT or REL)
        )

    @cute.kernel
    def _prom_vec_k(
        xs_base: Int64,
        pool_base: Int64,
        acc_base: Int64,
        src_base: Int64,
        slot_base: Int64,
        ridx_base: Int64,
        dummy_base: Int64,
        pnat_base: Int64,
        cbi_base: Int64,
        n_gens: Int32,
        pnat_st: Int32,
        cbi_st: Int32,
        xs_l_st: Int64,
        pool_l_st: Int64,
        pool_s_st: Int64,
        pad_slot: Int32,
        C: cutlass.Constexpr[int],
        T_STEP: cutlass.Constexpr[int],
        HIST: cutlass.Constexpr[int],
        TH_PROM: cutlass.Constexpr[int],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        g = bidx % n_gens
        ly = bidx // n_gens
        sl = _ldg_u32(slot_base + Int64(g) * 4)
        if sl != pad_slot:
            k = _ldg_u32(acc_base + Int64(g) * 4)
            if ly == 0:
                if bidy == 0:
                    if tidx == 0:
                        ri = _ldg_u32(ridx_base + Int64(g) * 4)
                        is_d = _ldg_u8(dummy_base + Int64(g))
                        if is_d == 0:
                            old_pnat = _ldg_u32(pnat_base + Int64(ri) * Int64(pnat_st) * 4)
                            old_cbi = _ldg_u32(cbi_base + Int64(ri) * Int64(cbi_st) * 4)
                            wrote = old_pnat + Int32(T_STEP) > Int32(HIST)
                            _stg_u32(
                                pnat_base + Int64(ri) * Int64(pnat_st) * 4,
                                k if wrote else (old_pnat + k),
                            )
                            _stg_u32(
                                cbi_base + Int64(ri) * Int64(cbi_st) * 4,
                                (Int32(1) - old_cbi) if wrote else old_cbi,
                            )
            if k > 0:
                c0 = bidy * Int32(TH_PROM * 8) + tidx * Int32(8)
                sr = _ldg_u32(src_base + Int64(g) * 4)
                p_addr = (
                    pool_base + (Int64(ly) * pool_l_st + Int64(sl) * pool_s_st + Int64(c0) * 3) * 2
                )
                x_row0 = (
                    xs_base + (Int64(ly) * xs_l_st + Int64(sr) * Int64(T_STEP * C) + Int64(c0)) * 2
                )
                p_v0 = (Int32(0), Int32(0), Int32(0), Int32(0))
                p_v1 = (Int32(0), Int32(0), Int32(0), Int32(0))
                p_v2 = (Int32(0), Int32(0), Int32(0), Int32(0))
                if k < 3:
                    p_v0 = _ldg_v4(p_addr)
                    p_v1 = _ldg_v4(p_addr + 16)
                    p_v2 = _ldg_v4(p_addr + 32)
                x2 = _ldg_v4(x_row0 + Int64(k - 1) * Int64(C * 2))
                x1 = (
                    _ldg_v4(x_row0 + Int64(cutlass.max(k - 2, Int32(0))) * Int64(C * 2))
                    if k >= 2
                    else x2
                )
                x0 = (
                    _ldg_v4(x_row0 + Int64(cutlass.max(k - 3, Int32(0))) * Int64(C * 2))
                    if k >= 3
                    else x2
                )
                pw = [
                    p_v0[0],
                    p_v0[1],
                    p_v0[2],
                    p_v0[3],
                    p_v1[0],
                    p_v1[1],
                    p_v1[2],
                    p_v1[3],
                    p_v2[0],
                    p_v2[1],
                    p_v2[2],
                    p_v2[3],
                ]
                out_h = []
                mask16 = Int32(0xFFFF)
                for j in cutlass.range_constexpr(8):
                    h1: cutlass.Constexpr = 3 * j + 1
                    h2: cutlass.Constexpr = 3 * j + 2
                    op1 = (pw[h1 // 2] >> Int32(16 * (h1 % 2))) & mask16
                    op2 = (pw[h2 // 2] >> Int32(16 * (h2 % 2))) & mask16
                    xv0 = (x0[j // 2] >> Int32(16 * (j % 2))) & mask16
                    xv1 = (x1[j // 2] >> Int32(16 * (j % 2))) & mask16
                    xv2 = (x2[j // 2] >> Int32(16 * (j % 2))) & mask16
                    out_h.append(op1 if k == 1 else (op2 if k == 2 else xv0))
                    out_h.append(op2 if k == 1 else xv1)
                    out_h.append(xv2)
                ow = [out_h[2 * i] | (out_h[2 * i + 1] << Int32(16)) for i in range(12)]
                _stg_v4(p_addr, ow[0], ow[1], ow[2], ow[3])
                _stg_v4(p_addr + 16, ow[4], ow[5], ow[6], ow[7])
                _stg_v4(p_addr + 32, ow[8], ow[9], ow[10], ow[11])

    @cute.jit
    def _prom_vec_entry(
        xs_base: Int64,
        pool_base: Int64,
        acc_base: Int64,
        src_base: Int64,
        slot_base: Int64,
        ridx_base: Int64,
        dummy_base: Int64,
        pnat_base: Int64,
        cbi_base: Int64,
        n_layers: Int32,
        n_gens: Int32,
        pnat_st: Int32,
        cbi_st: Int32,
        xs_l_st: Int64,
        pool_l_st: Int64,
        pool_s_st: Int64,
        pad_slot: Int32,
        stream: cuda.CUstream,
        C: cutlass.Constexpr[int],
        T_STEP: cutlass.Constexpr[int],
        HIST: cutlass.Constexpr[int],
        TH_PROM: cutlass.Constexpr[int],
    ):
        _prom_vec_k(
            xs_base,
            pool_base,
            acc_base,
            src_base,
            slot_base,
            ridx_base,
            dummy_base,
            pnat_base,
            cbi_base,
            n_gens,
            pnat_st,
            cbi_st,
            xs_l_st,
            pool_l_st,
            pool_s_st,
            pad_slot,
            C,
            T_STEP,
            HIST,
            TH_PROM,
        ).launch(
            grid=(n_layers * n_gens, C // (8 * TH_PROM), 1), block=(TH_PROM, 1, 1), stream=stream
        )

    _GDN_VEC_CACHE["built"] = (_conv_vec_entry, _prom_vec_entry, cuda, cute, Int32, Int64)
    return _GDN_VEC_CACHE["built"]


def _conv_lean_vec_dispatch(
    x, weight, conv_state, slots, xrows, xsave, seqlen, pad_slot_id, wait, release
):
    rows = x.shape[0]
    n = rows // seqlen
    c = weight.shape[0]
    out = torch.empty((rows, c), dtype=x.dtype, device=x.device)
    if n == 0:
        return out
    _conv_vec_entry, _, cuda, cute, Int32, Int64 = _build_gdn_vec_kernels()
    th = 128
    key = ("conv", x.device.index, c, seqlen, th, bool(wait), bool(release))
    fn = _GDN_VEC_CACHE.get(key)
    st = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    if fn is None:
        fn = cute.compile(
            _conv_vec_entry,
            Int64(x.data_ptr()),
            Int64(weight.data_ptr()),
            Int64(conv_state.data_ptr()),
            Int64(slots.data_ptr()),
            Int64(xrows.data_ptr()),
            Int64(out.data_ptr()),
            Int64(xsave.data_ptr()),
            Int32(n),
            Int64(x.stride(0)),
            Int64(conv_state.stride(0)),
            Int32(pad_slot_id),
            st,
            c,
            seqlen,
            th,
            bool(wait),
            bool(release),
            options="--enable-tvm-ffi",
        )
        _GDN_VEC_CACHE[key] = fn
    fn(
        x.data_ptr(),
        weight.data_ptr(),
        conv_state.data_ptr(),
        slots.data_ptr(),
        xrows.data_ptr(),
        out.data_ptr(),
        xsave.data_ptr(),
        n,
        x.stride(0),
        conv_state.stride(0),
        pad_slot_id,
        st,
    )
    return out


def _promote_x_vec_dispatch(
    pool_stack,
    xsave,
    src_rows,
    slots,
    accepted,
    dummy,
    pnat,
    cbi,
    replay_slots,
    step_width,
    history,
    pad_slot_id,
):
    layers, _, c, _ = pool_stack.shape
    n = slots.shape[0]
    if n == 0:
        return
    ridx = slots if replay_slots is None else replay_slots
    _, _prom_vec_entry, cuda, cute, Int32, Int64 = _build_gdn_vec_kernels()
    th_prom = 32 if (c % 2048 != 0 or n <= 4) else 256
    key = ("prom", pool_stack.device.index, c, step_width, history, th_prom)
    fn = _GDN_VEC_CACHE.get(key)
    st = cuda.CUstream(torch.cuda.current_stream(pool_stack.device).cuda_stream)
    if fn is None:
        fn = cute.compile(
            _prom_vec_entry,
            Int64(xsave.data_ptr()),
            Int64(pool_stack.data_ptr()),
            Int64(accepted.data_ptr()),
            Int64(src_rows.data_ptr()),
            Int64(slots.data_ptr()),
            Int64(ridx.data_ptr()),
            Int64(dummy.data_ptr()),
            Int64(pnat.data_ptr()),
            Int64(cbi.data_ptr()),
            Int32(layers),
            Int32(n),
            Int32(pnat.stride(0)),
            Int32(cbi.stride(0)),
            Int64(xsave.stride(0)),
            Int64(pool_stack.stride(0)),
            Int64(pool_stack.stride(1)),
            Int32(pad_slot_id),
            st,
            c,
            step_width,
            history,
            th_prom,
            options="--enable-tvm-ffi",
        )
        _GDN_VEC_CACHE[key] = fn
    fn(
        xsave.data_ptr(),
        pool_stack.data_ptr(),
        accepted.data_ptr(),
        src_rows.data_ptr(),
        slots.data_ptr(),
        ridx.data_ptr(),
        dummy.data_ptr(),
        pnat.data_ptr(),
        cbi.data_ptr(),
        layers,
        n,
        pnat.stride(0),
        cbi.stride(0),
        xsave.stride(0),
        pool_stack.stride(0),
        pool_stack.stride(1),
        pad_slot_id,
        st,
    )


_CONV_V4_COMPILED = {}


def _conv_lean_v4_dispatch(
    x,
    weight,
    conv_state,
    slots,
    xrows,
    xsave,
    seqlen,
    pad_slot_id,
    wait,
    release,
    *,
    plan: tuple[int, int] | None = None,
    out: torch.Tensor | None = None,
):
    import cuda.bindings.driver as _cu_v4
    import cutlass as _cl_v4
    import cutlass.cute as _ct_v4

    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm import gdn_conv_lean_v4 as _cv4

    rows = int(x.shape[0])
    n = rows // int(seqlen)
    c = int(weight.shape[0])
    if out is None:
        out = torch.empty((rows, c), dtype=x.dtype, device=x.device)
    dev_idx = x.device.index
    w_flag = bool(wait)
    r_flag = bool(release)
    if plan is None:
        th, cpth = (64, 8) if c % 512 == 0 else (32, 8)
    else:
        th, cpth = plan
    key = (dev_idx, c, int(seqlen), th, cpth, w_flag, r_flag)
    fn = _CONV_V4_COMPILED.get(key)
    if fn is None:
        _cl_v4.cuda.initialize_cuda_context(dev_idx)
        st0 = _cu_v4.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        fn = _ct_v4.compile(
            _cv4._conv_v4_entry,
            *([_cl_v4.Int64(1 << 20)] * 9),
            _cl_v4.Int32(-1),
            _cl_v4.Int32(n),
            st0,
            c,
            int(seqlen),
            th,
            cpth,
            w_flag,
            r_flag,
            options="--enable-tvm-ffi",
        )
        _CONV_V4_COMPILED[key] = fn
    st = _cu_v4.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    fn(
        x.data_ptr(),
        weight.data_ptr(),
        conv_state.data_ptr(),
        slots.data_ptr(),
        xrows.data_ptr(),
        out.data_ptr(),
        xsave.data_ptr(),
        int(x.stride(0)),
        int(conv_state.stride(0)),
        int(pad_slot_id),
        n,
        st,
    )
    return out
