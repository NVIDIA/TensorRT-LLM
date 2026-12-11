# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-model DSpark worker's post-verify bookkeeping of a decode-only step, in one launch.

The TP4 worker (``dspark.M3DSparkTailWorker``) takes the launch only for the operand dtypes ``warm_up`` compiles (int32
kv_lens and position ids, int64 slots), so no variant compiles inside a capture.

Between the rejection sampler and the drafter's input kernel the in-tree worker runs about twenty one-element
kernels; this op is the same integer arithmetic in one CTA, for generation rows ``nc .. nc + n``:

* FORCE (``_apply_force_accepted_tokens`` with a fractional ``force_num_accepted_tokens``): bump the shared step
  counter once, then for gen row i draw ``pool[(counter * counter_stride + i * slot_stride) & pool_mask]`` and set
  ``num_accepted[nc + i] = min(base_total + (draw < frac), max_total)`` (``frac`` an fp32 compare, as the in-tree
  float32 tensor vs Python float compare); FORCE_INT (an integer forced count): ``num_accepted[nc + i] = base_total``;
* the draft-forward KV bookkeeping (``SpecKvRewind``): ``rewind[i] = 1 - num_accepted[nc + i]`` and
  ``kv_lens[nc + i] += 1``;
* CTX (``DFlashWorker.prepare_1st_drafter_inputs``' resumed context lengths): with ``s = slots[i]``,
  ``ctx_len[s] = min(int64(position_ids[first0 + tpr * i]), max_ctx)`` where ``ctx_stored[s]``, else unchanged.

Integer ops and one fp32 compare of the same values: the outputs are bitwise the in-tree ones. Every scalar argument
is unspecialized, so the variants compiled by ``warm_up`` outside capture serve every graph.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

MAX_ROWS = 16
FORCE_NONE = 0
FORCE_INT = 1
FORCE_FRAC = 2
_INTS = (
    "nc",
    "n",
    "base_total",
    "max_total",
    "counter_stride",
    "slot_stride",
    "pool_mask",
    "first0",
    "tpr",
    "max_ctx",
)


@triton.jit(do_not_specialize=list(_INTS) + ["frac"])
def _verify_bookkeep_kernel(
    num_accepted,
    kv_lens,
    rewind,
    nc,
    n,
    pool,
    counter,
    base_total,
    max_total,
    frac,
    counter_stride,
    slot_stride,
    pool_mask,
    position_ids,
    first0,
    tpr,
    slots,
    ctx_stored,
    ctx_len,
    max_ctx,
    FORCE: tl.constexpr,
    CTX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    live = i < n
    if FORCE == 2:
        c = tl.load(counter) + 1
        tl.store(counter, c)
        idx = (c * counter_stride + i.to(tl.int64) * slot_stride) & pool_mask
        r = tl.load(pool + idx, mask=live, other=1.0)
        na = tl.minimum(base_total + (r < frac).to(tl.int32), max_total)
        tl.store(num_accepted + nc + i, na, mask=live)
    elif FORCE == 1:
        na = tl.zeros([BLOCK], dtype=tl.int32) + base_total
        tl.store(num_accepted + nc + i, na, mask=live)
    else:
        na = tl.load(num_accepted + nc + i, mask=live, other=0)
    tl.store(rewind + i, (1 - na).to(rewind.dtype.element_ty), mask=live)
    kv = tl.load(kv_lens + nc + i, mask=live, other=0)
    tl.store(kv_lens + nc + i, kv + 1, mask=live)
    if CTX:
        s = tl.load(slots + i, mask=live, other=0).to(tl.int64)
        stored = tl.load(ctx_stored + s, mask=live, other=0) != 0
        pos = tl.load(position_ids + first0 + tpr * i.to(tl.int64), mask=live & stored, other=0)
        val = tl.minimum(pos.to(tl.int64), max_ctx)
        tl.store(ctx_len + s, val, mask=live & stored)


def supports(
    num_accepted: torch.Tensor,
    kv_lens: torch.Tensor,
    rewind: torch.Tensor,
    nc: int,
    n: int,
) -> bool:
    """Shapes and dtypes the launch takes (host state only); a caller that gets False runs the in-tree lines."""
    return (
        0 < n <= MAX_ROWS
        and nc >= 0
        and num_accepted.is_cuda
        and num_accepted.dtype == torch.int32
        and num_accepted.dim() == 1
        and num_accepted.is_contiguous()
        and num_accepted.numel() >= nc + n
        and kv_lens.dtype in (torch.int32, torch.int64)
        and kv_lens.dim() == 1
        and kv_lens.is_contiguous()
        and kv_lens.numel() >= nc + n
        and rewind.dtype == num_accepted.dtype
        and rewind.is_contiguous()
        and rewind.numel() >= n
    )


def supports_ctx(position_ids, slots, ctx_stored, ctx_len, n: int) -> bool:
    """The resumed-context-length part's operands (host state only)."""
    return (
        position_ids.dim() == 1
        and position_ids.is_contiguous()
        and position_ids.dtype in (torch.int32, torch.int64)
        and slots.dim() == 1
        and slots.is_contiguous()
        and slots.dtype in (torch.int32, torch.int64)
        and slots.numel() >= n
        and ctx_stored.dtype == torch.bool
        and ctx_stored.is_contiguous()
        and ctx_len.dtype == torch.int64
        and ctx_len.is_contiguous()
    )


def verify_bookkeep(
    num_accepted: torch.Tensor,
    kv_lens: torch.Tensor,
    rewind: torch.Tensor,
    nc: int,
    n: int,
    force: Optional[tuple] = None,
    ctx: Optional[tuple] = None,
) -> torch.Tensor:
    """One launch; returns ``rewind[:n]``.

    ``force``: None, ``(FORCE_INT, base_total)`` or ``(FORCE_FRAC, pool, counter, base_total, max_total, frac,
    counter_stride, slot_stride, pool_mask)``. ``ctx``: None or ``(position_ids, first0, tpr, slots, ctx_stored,
    ctx_len, max_ctx)`` (``slots`` the n gen rows' slots).
    """
    mode = FORCE_NONE if force is None else force[0]
    dummy_f = rewind  # an unread pointer for the parts a variant leaves out
    if mode == FORCE_FRAC:
        _, pool, counter, base_total, max_total, frac, cstride, sstride, pmask = force
    else:
        pool, counter, max_total, frac, cstride, sstride, pmask = dummy_f, dummy_f, 0, 0.0, 0, 0, 0
        base_total = force[1] if mode == FORCE_INT else 0
    if ctx is not None:
        position_ids, first0, tpr, slots, ctx_stored, ctx_len, max_ctx = ctx
    else:
        position_ids, first0, tpr, slots, ctx_stored, ctx_len, max_ctx = (
            dummy_f,
            0,
            0,
            dummy_f,
            dummy_f,
            dummy_f,
            0,
        )
    _verify_bookkeep_kernel[(1,)](
        num_accepted,
        kv_lens,
        rewind,
        int(nc),
        int(n),
        pool,
        counter,
        int(base_total),
        int(max_total),
        float(frac),
        int(cstride),
        int(sstride),
        int(pmask),
        position_ids,
        int(first0),
        int(tpr),
        slots,
        ctx_stored,
        ctx_len,
        int(max_ctx),
        FORCE=mode,
        CTX=ctx is not None,
        BLOCK=MAX_ROWS,
        num_warps=1,
    )
    return rewind[:n]


def warm_up(
    device, kv_dtypes=(torch.int32,), pos_dtypes=(torch.int32,), slot_dtypes=(torch.int64,)
) -> None:
    """Compile every (force mode x ctx) variant outside capture on scratch tensors (nothing persistent is written)."""
    na = torch.ones(2, dtype=torch.int32, device=device)
    rw = torch.empty(2, dtype=torch.int32, device=device)
    pool = torch.zeros(4, dtype=torch.float32, device=device)
    counter = torch.zeros(1, dtype=torch.int64, device=device)
    stored = torch.zeros(2, dtype=torch.bool, device=device)
    cache_len = torch.zeros(2, dtype=torch.int64, device=device)
    forces = (None, (FORCE_INT, 1), (FORCE_FRAC, pool, counter, 1, 2, 0.5, 3, 5, 3))
    for kv_dtype in kv_dtypes:
        kv = torch.zeros(2, dtype=kv_dtype, device=device)
        for force in forces:
            verify_bookkeep(na, kv, rw, 0, 1, force=force)
            for pdt in pos_dtypes:
                for sdt in slot_dtypes:
                    pos = torch.zeros(4, dtype=pdt, device=device)
                    slots = torch.zeros(1, dtype=sdt, device=device)
                    verify_bookkeep(
                        na, kv, rw, 0, 1, force=force, ctx=(pos, 0, 2, slots, stored, cache_len, 8)
                    )
    torch.cuda.synchronize(device)
