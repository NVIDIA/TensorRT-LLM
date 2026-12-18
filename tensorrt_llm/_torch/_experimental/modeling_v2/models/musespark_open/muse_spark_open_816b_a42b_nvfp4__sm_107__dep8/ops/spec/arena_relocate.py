# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Relocate DFlash drafter arena windows to column 0 (the in-place windowed arena's only data move).

The gen lever ``drafter_arena_inplace`` keeps each generation slot's drafter context window
where it was written and moves a per-slot column offset instead of shifting the whole window
left every verify step (``speculative/dflash.py``, ``WindowArenaInplace``). A slot's storage
holds ``runway`` spare columns past its logical capacity; once its offset passes the runway,
this op copies the slot's live columns ``[off, off + ncols)`` to ``[0, ncols)`` in every layer
of the K (and V) storage, and the caller resets the offset to 0.

One program per (batch entry, layer x plane, 256-element slice of a column). A program that
has nothing to do (offset within the runway, or a slot already owned by an earlier batch entry:
CUDA-graph padding repeats the dummy slot) runs zero loop iterations, so the launch shape is
fixed and the kernel is CUDA-graph safe. The copy runs over columns in increasing order with a
block barrier between each tile's loads and its stores: destination columns are always below
the source columns still to be read (offset > 0), so an in-place copy with overlapping source
and destination ranges is hazard-free. A plain copy: bitwise by construction.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Columns per tile and elements of a column per program.
BLOCK_C = 32
BLOCK_E = 256
#: Batch entries the duplicate check scans in one vector (graph batch sizes are far below it).
MAX_ENTRIES = 128


@triton.jit
def _arena_relocate_kernel(
    k_ptr,
    v_ptr,
    slots_ptr,
    off_ptr,
    ncols_ptr,
    num_entries,
    runway,
    num_layers,
    region,
    elems,
    HAS_V: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    b = tl.program_id(0)
    lp = tl.program_id(1)
    eb = tl.program_id(2)
    slot = tl.load(slots_ptr + b)
    off = tl.load(off_ptr + b)
    n = tl.load(ncols_ptr + b).to(tl.int32)
    prev = tl.arange(0, BLOCK_B)
    prev_slots = tl.load(slots_ptr + prev, mask=prev < b, other=-1)
    dup = tl.sum((prev_slots == slot).to(tl.int32), axis=0)
    n = tl.where((off > runway) & (dup == 0), n, 0)
    if HAS_V:
        layer = lp // 2
        plane = lp % 2
    else:
        layer = lp
        plane = 0
    row = (slot.to(tl.int64) * num_layers + layer) * region * elems
    e = eb * BLOCK_E + tl.arange(0, BLOCK_E)
    c = tl.arange(0, BLOCK_C)
    if plane == 0:
        base = k_ptr + row
    else:
        base = v_ptr + row
    for j0 in range(0, n, BLOCK_C):
        cols = (j0 + c).to(tl.int64)
        mask = (cols[:, None] < n) & (e[None, :] < elems)
        x = tl.load(base + (cols[:, None] + off) * elems + e[None, :], mask=mask)
        tl.debug_barrier()
        tl.store(base + cols[:, None] * elems + e[None, :], x, mask=mask)


class ArenaRelocate(OpWrapper):
    """In place: ``buf[slots[b], :, 0:ncols[b]] = buf[slots[b], :, off[b]:off[b] + ncols[b]]`` for
    every batch entry ``b`` with ``off[b] > runway`` that is the first entry naming its slot, on
    the K storage and (when given) the V storage, both ``[slots, layers, region, *elems]``
    contiguous. ``slots``, ``off`` and ``ncols`` are int64 ``[B]`` CUDA tensors; ``off[b] + ncols[b]
    <= region``. Returns None; entries with nothing to move leave their slot untouched.

    Fusion boundary: the offset bookkeeping (``off`` before, its reset to 0 after) is the
    caller's (``dflash.DFlashWorker._advance_ctx_window``).
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the served arena: 26 verify slots, 5 layers, window 2,048 + 16, runway 256",
            spec=dict(
                slots=33, batch=26, layers=5, cols=2064, runway=256, elems=1024, moving=(0, 7, 25)
            ),
        ),
        Cell(
            why="an offset just past the runway shorter than one tile (overlapping copy)",
            spec=dict(
                slots=4,
                batch=3,
                layers=2,
                cols=48,
                runway=8,
                elems=256,
                moving=(1,),
                small_off=True,
            ),
        ),
        Cell(
            why="graph padding: the dummy slot repeated, moved once",
            spec=dict(
                slots=6,
                batch=6,
                layers=2,
                cols=64,
                runway=16,
                elems=256,
                moving=(3, 4, 5),
                dup_tail=3,
            ),
        ),
        Cell(
            why="no V plane (latent drafter)",
            spec=dict(
                slots=4, batch=2, layers=3, cols=40, runway=8, elems=512, moving=(0, 1), no_v=True
            ),
        ),
        Cell(
            why="nothing to move (every offset within the runway)",
            spec=dict(slots=5, batch=4, layers=2, cols=40, runway=8, elems=256, moving=()),
        ),
    )

    note = """
    Bitwise: a copy. Its test compares the op against ``reference`` (the same moves done
    one slot at a time with a temporary) bit for bit on every byte of both buffers, under
    CUDA-graph capture and replay as the served path launches it.

    Called by the dep8 gen lever ``drafter_arena_inplace`` (``gen_levers``), installed into
    ``speculative/dflash.py`` as ``WindowArenaInplace.relocate``: once per verify step on
    the step's generation slots; a slot moves about once per runway / accepted-tokens steps.
    No PDL.
    """

    def __call__(self, k_buf, v_buf, slots, off, ncols, runway):
        entries = int(slots.shape[0])
        if entries == 0:
            return None
        layers, region = int(k_buf.shape[1]), int(k_buf.shape[2])
        elems = k_buf[0, 0, 0].numel()
        grid = (entries, layers * (2 if v_buf is not None else 1), triton.cdiv(elems, BLOCK_E))
        _arena_relocate_kernel[grid](
            k_buf,
            v_buf if v_buf is not None else k_buf,
            slots,
            off,
            ncols,
            entries,
            int(runway),
            layers,
            region,
            elems,
            HAS_V=v_buf is not None,
            BLOCK_B=max(MAX_ENTRIES, triton.next_power_of_2(entries)),
            BLOCK_C=BLOCK_C,
            BLOCK_E=BLOCK_E,
            num_warps=4,
        )
        return None

    def reference(self, k_buf, v_buf, slots, off, ncols, runway):
        """The same moves on the host's terms: per entry, first occurrence only, via a temporary."""
        seen = set()
        for b, (slot, o, n) in enumerate(zip(slots.tolist(), off.tolist(), ncols.tolist())):
            if slot in seen:
                continue
            seen.add(slot)
            if o <= runway or n <= 0:
                continue
            for buf in (k_buf, v_buf):
                if buf is not None:
                    buf[slot, :, :n] = buf[slot, :, o : o + n].clone()
        return None

    def is_valid(self, k_buf, v_buf, slots, off, ncols, runway):
        """Contiguous ``[slots, layers, region, ...]`` storage (V the same shape), int64 CUDA index
        vectors of one length, at most ``MAX_ENTRIES`` of them, and a positive runway."""
        if not k_buf.is_cuda or not k_buf.is_contiguous():
            raise ValueError("arena_relocate needs contiguous CUDA K storage")
        if v_buf is not None and (
            v_buf.shape != k_buf.shape or v_buf.dtype != k_buf.dtype or not v_buf.is_contiguous()
        ):
            raise ValueError("arena_relocate needs V storage shaped and typed like K, contiguous")
        for name, t in (("slots", slots), ("off", off), ("ncols", ncols)):
            if t.dtype != torch.int64 or not t.is_cuda or t.dim() != 1 or t.shape != slots.shape:
                raise ValueError(f"arena_relocate: {name} must be an int64 CUDA vector like slots")
        if slots.shape[0] > MAX_ENTRIES:
            raise ValueError(
                f"arena_relocate covers at most {MAX_ENTRIES} batch entries, got {slots.shape[0]}"
            )
        if int(runway) < 1:
            raise ValueError(f"arena_relocate: runway must be >= 1, got {runway}")


arena_relocate = ArenaRelocate()
