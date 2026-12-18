# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash verify: the drafter-arena store of a folded step in three launches (gen lever ``store_fold``).

After ``verify_fold`` the served ``prepare_1st_drafter_inputs`` (``kernels/step_fold``, the in-place windowed arena:
``drafter_arena_inplace``) still runs the store's tensor statements one by one (~35 launches on the main stream after
the context hoist's join, ~0.10 ms per step):

* ``mask = write_mask.view(-1, 1, 1, 1).to(k.dtype)``; ``k_new.mul_(mask)``; ``v_new.mul_(mask)``;
  ``k_buf[slot_flat, :, col_flat] = k_new``; ``v_buf[slot_flat, :, col_flat] = v_new``;
* ``ctx_len[slots] += accepted``; ``ctx_len.clamp_(max=max_ctx)``; the dummy slot emptied (the built-in's
  ``_advance_ctx_len`` -> ``_empty_dummy_slot``: ``len``, ``base`` and the in-place ``off`` of ``_dummy_slot`` to 0);
* ``_advance_ctx_window(slots)``: ``phys = len[slots] - base[slots]``, ``shift = (phys - keep).clamp_(min=0)``,
  ``base[slots] += shift``, ``off = off_buf[slots] + shift``, ``off_buf[slots] = off``, the relocation op, then
  ``off_buf[slots] = where(off > runway, 0, off)``;
* ``num_ctx = len[slots] - base[slots]``; ``seq_lens_cuda[:g] = K + 1``; the drafter's view rows
  ``slots * (L * region) + off_buf[slots]``.

Here: ``store_rows`` (one program per (stored row, layer x plane, element block): the row times its mask, written
to the slot's storage column -- the same BF16 product the built-in's ``mul_`` rounds, then the same store),
``store_lens`` (one program: the length update, the whole-buffer clamp, the dummy slot emptied, the window base /
offset advance; outputs the relocation's ``off`` / ``ncols``), the unchanged relocation op, and ``store_post`` (one
program: the offset reset, the drafter's lengths and view rows, the ``seq_lens`` fill). Integer arithmetic and an
exact BF16 multiply by 1 or 0: bitwise the built-in on every live slot. CUDA-graph padding repeats the dummy slot;
repeated slots race in the built-in's length add and here alike, and both then empty the dummy slot (``dummy_slot``),
so its state, lengths and view rows are (0, 0, 0) / 0 / ``dummy * L * region`` whatever the race left. Without
``dummy_slot`` (None) the kernel is the earlier one (no emptying).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper

#: Requests one ``store_lens`` / ``store_post`` program takes.
MAX_REQUESTS = 64
#: Elements of one stored row (per layer and plane) a ``store_rows`` program copies.
BLOCK_E = 1024
#: Slots of the length buffer the whole-buffer clamp covers per loop iteration.
CLAMP_BLOCK = 256


@triton.jit(
    do_not_specialize=["rows", "row_stride", "slot_stride", "layer_stride", "col_stride", "elems"]
)
def _d8_store_rows_kernel(
    k_new_ptr,
    v_new_ptr,
    k_buf_ptr,
    v_buf_ptr,
    mask_ptr,
    slot_ptr,
    col_ptr,
    rows,
    row_stride,
    slot_stride,
    layer_stride,
    col_stride,
    elems,
    HAS_V: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    r = tl.program_id(0)
    lp = tl.program_id(1)
    eb = tl.program_id(2)
    if HAS_V:
        layer = lp // 2
        plane = lp % 2
    else:
        layer = lp
        plane = 0
    keep = tl.load(mask_ptr + r).to(tl.float32)
    slot = tl.load(slot_ptr + r).to(tl.int64)
    col = tl.load(col_ptr + r).to(tl.int64)
    e = eb * BLOCK_E + tl.arange(0, BLOCK_E)
    m = e < elems
    src = r.to(tl.int64) * row_stride + layer * elems + e
    dst = slot * slot_stride + layer * layer_stride + col * col_stride + e
    if plane == 0:
        x = tl.load(k_new_ptr + src, mask=m)
        tl.store(k_buf_ptr + dst, (x.to(tl.float32) * keep).to(x.dtype), mask=m)
    else:
        x = tl.load(v_new_ptr + src, mask=m)
        tl.store(v_buf_ptr + dst, (x.to(tl.float32) * keep).to(x.dtype), mask=m)


@triton.jit(do_not_specialize=["num_gens", "num_slots", "max_ctx", "keep", "dummy_slot"])
def _d8_store_lens_kernel(
    slots_ptr,
    acc_ptr,
    len_ptr,
    base_ptr,
    off_buf_ptr,
    off_out_ptr,
    ncols_ptr,
    num_gens,
    num_slots,
    max_ctx,
    keep,
    dummy_slot,
    BLOCK_G: tl.constexpr,
    CLAMP_BLOCK: tl.constexpr,
    EMPTY_DUMMY: tl.constexpr,
):
    g = tl.arange(0, BLOCK_G)
    in_g = g < num_gens
    slot = tl.load(slots_ptr + g, mask=in_g, other=0)
    acc = tl.load(acc_ptr + g, mask=in_g, other=0)
    # ctx_len[slots] += accepted (gathered, added, scattered: the built-in index_put)
    old = tl.load(len_ptr + slot, mask=in_g, other=0)
    tl.store(len_ptr + slot, old + acc, mask=in_g)
    tl.debug_barrier()
    # ctx_len.clamp_(max=max_ctx) over the whole buffer
    for start in range(0, num_slots, CLAMP_BLOCK):
        i = start + tl.arange(0, CLAMP_BLOCK)
        k = i < num_slots
        v = tl.load(len_ptr + i, mask=k, other=0)
        tl.store(len_ptr + i, tl.minimum(v, max_ctx), mask=k)
    tl.debug_barrier()
    if EMPTY_DUMMY:
        # _empty_dummy_slot (the built-in _advance_ctx_len, after the clamp): the dummy slot at (0, 0, 0)
        zero = tl.zeros([], dtype=tl.int64)
        tl.store(len_ptr + dummy_slot, zero)
        tl.store(base_ptr + dummy_slot, zero)
        tl.store(off_buf_ptr + dummy_slot, zero)
        tl.debug_barrier()
    # _advance_ctx_window: phys, shift, base += shift, off = off_buf[slots] + shift, off_buf[slots] = off
    length = tl.load(len_ptr + slot, mask=in_g, other=0)
    base = tl.load(base_ptr + slot, mask=in_g, other=0)
    phys = length - base
    shift = tl.maximum(phys - keep, 0)
    tl.debug_barrier()
    tl.store(base_ptr + slot, base + shift, mask=in_g)
    off = tl.load(off_buf_ptr + slot, mask=in_g, other=0) + shift
    tl.debug_barrier()
    tl.store(off_buf_ptr + slot, off, mask=in_g)
    tl.store(off_out_ptr + g, off, mask=in_g)
    tl.store(ncols_ptr + g, phys - shift, mask=in_g)


@triton.jit(do_not_specialize=["num_gens", "row_mult", "fill"])
def _d8_store_post_kernel(
    slots_ptr,
    off_ptr,
    len_ptr,
    base_ptr,
    off_buf_ptr,
    num_ctx_ptr,
    vrows_ptr,
    seq_lens_ptr,
    num_gens,
    runway,
    row_mult,
    fill,
    BLOCK_G: tl.constexpr,
):
    g = tl.arange(0, BLOCK_G)
    in_g = g < num_gens
    slot = tl.load(slots_ptr + g, mask=in_g, other=0)
    off = tl.load(off_ptr + g, mask=in_g, other=0)
    # off_buf[slots] = where(off > runway, 0, off)
    tl.store(off_buf_ptr + slot, tl.where(off > runway, 0, off), mask=in_g)
    tl.debug_barrier()
    length = tl.load(len_ptr + slot, mask=in_g, other=0)
    base = tl.load(base_ptr + slot, mask=in_g, other=0)
    tl.store(num_ctx_ptr + g, length - base, mask=in_g)
    tl.store(
        vrows_ptr + g,
        slot.to(tl.int64) * row_mult + tl.load(off_buf_ptr + slot, mask=in_g, other=0),
        mask=in_g,
    )
    tl.store(seq_lens_ptr + g, tl.zeros([BLOCK_G], dtype=tl.int32) + fill, mask=in_g)


class StoreFoldOut(NamedTuple):
    num_ctx: torch.Tensor  #: [g] int64, ``ctx_len[slots] - ctx_base[slots]`` after the store
    vrows: (
        torch.Tensor
    )  #: [g] int64, the drafter's view rows ``slots * (L * region) + ctx_off[slots]``


class Dep8StoreFold(OpWrapper):
    """The in-place windowed drafter arena's store of a folded verify step (module docstring).

    ``k_new`` / ``v_new`` ``[g * (K + 1), L, nkv, hd]`` (v may be None), ``k_buf`` / ``v_buf``
    ``[slots, L, region, nkv, hd]`` contiguous, ``write_mask`` / ``slot_flat`` / ``col_flat`` from ``verify_fold``,
    ``slots`` = ``_batch_to_slot[:g]``, ``accepted`` int64 [g], ``ctx_len`` / ``ctx_base`` / ``ctx_off`` int64,
    ``relocate`` the arena's relocation op; ``seq_lens`` (int32, its first g set to ``fill``); ``dummy_slot`` the
    worker's ``_dummy_slot``, emptied after the clamp as the built-in does (None: not emptied). Returns
    ``StoreFoldOut``; writes the arena, ``ctx_len`` / ``ctx_base`` / ``ctx_off`` and ``seq_lens`` in place.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    def __call__(
        self,
        k_new,
        v_new,
        k_buf,
        v_buf,
        write_mask,
        slot_flat,
        col_flat,
        slots,
        accepted,
        ctx_len,
        ctx_base,
        ctx_off,
        max_ctx,
        keep,
        runway,
        relocate,
        seq_lens,
        fill,
        *,
        dummy_slot=None,
    ):
        g = int(slots.shape[0])
        rows = int(k_new.shape[0])
        layers, region = int(k_buf.shape[1]), int(k_buf.shape[2])
        # The kernels index these flat: a broadcast view (e.g. one request's expanded slot) is made dense first (a
        # no-op on verify_fold's own outputs).
        write_mask, slot_flat, col_flat = (
            write_mask.contiguous(),
            slot_flat.contiguous(),
            col_flat.contiguous(),
        )
        slots, accepted = slots.contiguous(), accepted.contiguous()
        elems = k_buf[0, 0, 0].numel()
        grid = (rows, layers * (2 if v_new is not None else 1), triton.cdiv(elems, BLOCK_E))
        _d8_store_rows_kernel[grid](
            k_new, v_new if v_new is not None else k_new, k_buf, v_buf if v_buf is not None else k_buf, write_mask,
            slot_flat, col_flat, rows, k_new.stride(0), k_buf.stride(0), k_buf.stride(1), k_buf.stride(2), elems,
            HAS_V=v_new is not None, BLOCK_E=BLOCK_E, num_warps=4,
        )  # fmt: skip
        off = torch.empty((g,), dtype=torch.int64, device=slots.device)
        ncols = torch.empty_like(off)
        _d8_store_lens_kernel[(1,)](
            slots, accepted, ctx_len, ctx_base, ctx_off, off, ncols, g, ctx_len.numel(), int(max_ctx), int(keep),
            0 if dummy_slot is None else int(dummy_slot), BLOCK_G=MAX_REQUESTS, CLAMP_BLOCK=CLAMP_BLOCK,
            EMPTY_DUMMY=dummy_slot is not None, num_warps=1,
        )  # fmt: skip
        relocate(k_buf, v_buf, slots, off, ncols, runway)
        out = StoreFoldOut(num_ctx=torch.empty_like(off), vrows=torch.empty_like(off))
        _d8_store_post_kernel[(1,)](
            slots, off, ctx_len, ctx_base, ctx_off, out.num_ctx, out.vrows, seq_lens, g, int(runway),
            layers * region, int(fill), BLOCK_G=MAX_REQUESTS, num_warps=1,
        )  # fmt: skip
        return out

    def reference(
        self,
        k_new,
        v_new,
        k_buf,
        v_buf,
        write_mask,
        slot_flat,
        col_flat,
        slots,
        accepted,
        ctx_len,
        ctx_base,
        ctx_off,
        max_ctx,
        keep,
        runway,
        relocate,
        seq_lens,
        fill,
        *,
        dummy_slot=None,
    ):
        """The built-in statements (``prepare_1st_drafter_inputs`` with ``verify_fold``'s indices, then
        ``_commit_context``: ``_advance_ctx_len`` with ``_empty_dummy_slot``, then ``_advance_ctx_window``), in their
        order."""
        g = int(slots.shape[0])
        mask_bc = write_mask.reshape(-1).view(-1, 1, 1, 1).to(k_new.dtype)
        k_new.mul_(mask_bc)
        if v_new is not None:
            v_new.mul_(mask_bc)
        k_buf[slot_flat, :, col_flat] = k_new
        if v_new is not None:
            v_buf[slot_flat, :, col_flat] = v_new
        ctx_len[slots] += accepted
        ctx_len.clamp_(max=max_ctx)
        if dummy_slot is not None:
            ctx_len[dummy_slot].zero_()
            ctx_base[dummy_slot].zero_()
            ctx_off[dummy_slot].zero_()
        phys = ctx_len[slots] - ctx_base[slots]
        shift = (phys - keep).clamp_(min=0)
        ctx_base[slots] += shift
        off = ctx_off[slots] + shift
        ctx_off[slots] = off
        relocate(k_buf, v_buf, slots, off, phys - shift, runway)
        ctx_off[slots] = torch.where(off > runway, torch.zeros_like(off), off)
        num_ctx = ctx_len[slots] - ctx_base[slots]
        seq_lens[0:g] = fill
        layers, region = int(k_buf.shape[1]), int(k_buf.shape[2])
        return StoreFoldOut(num_ctx=num_ctx, vrows=slots * (layers * region) + ctx_off[slots])

    def is_valid(
        self,
        k_new,
        v_new,
        k_buf,
        v_buf,
        write_mask,
        slot_flat,
        col_flat,
        slots,
        accepted,
        ctx_len,
        ctx_base,
        ctx_off,
        max_ctx,
        keep,
        runway,
        relocate,
        seq_lens,
        fill,
        *,
        dummy_slot=None,
    ) -> None:
        g = int(slots.shape[0])
        assert 1 <= g <= MAX_REQUESTS, f"1..{MAX_REQUESTS} requests, got {g}"
        assert (
            k_new.is_contiguous() and k_buf.is_contiguous() and (v_new is None) == (v_buf is None)
        )
        assert v_new is None or (
            v_new.is_contiguous() and v_buf.is_contiguous() and v_new.shape == k_new.shape
        )
        assert k_new.dtype == k_buf.dtype and k_new.shape[1:] == k_buf.shape[1:2] + k_buf.shape[3:]
        assert write_mask.dtype == torch.bool and write_mask.numel() == k_new.shape[0]
        for t in (slot_flat, col_flat, slots, accepted, ctx_len, ctx_base, ctx_off):
            assert t.dtype == torch.int64 and t.is_contiguous()
        assert seq_lens.is_contiguous() and seq_lens.numel() >= g
        assert dummy_slot is None or 0 <= int(dummy_slot) < ctx_len.numel(), (
            f"dummy slot {dummy_slot} out of range"
        )


dep8_store_fold = Dep8StoreFold()
