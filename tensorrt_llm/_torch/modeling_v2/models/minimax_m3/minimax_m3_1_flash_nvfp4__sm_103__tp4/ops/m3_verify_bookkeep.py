# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-model DSpark worker's post-verify bookkeeping of a decode-only step, in one launch.

Between the acceptance and the drafter's input kernel the stock worker runs about a dozen one-element kernels; this op
is the same integer arithmetic in one CTA, for generation rows `nc .. nc + n`:

* FORCE_FRAC (`_apply_force_accepted_tokens` with a fractional `force_num_accepted_tokens`): bump the shared step
  counter once, then for gen row i draw `pool[(counter * counter_stride + i * slot_stride) & pool_mask]` and set
  `num_accepted[nc + i] = min(base_total + (draw < frac), max_total)` (`frac` an fp32 compare, as the stock
  float32 tensor vs Python float compare); FORCE_INT (an integer forced count): `num_accepted[nc + i] = base_total`;
  with `real_rows` (the engine's rows with real drafts) only marked rows take the forced count and the others keep
  theirs; the counter bump and every row's draw are unchanged;
* the draft-forward KV bookkeeping (`DFlashWorker._prepare_kv_for_draft_forward`): `rewind[i] = 1 -
  num_accepted[nc + i]` and `kv_lens[nc + i] += 1`.

Integer ops and one fp32 compare of the same values: the outputs are bitwise the stock ones. Every scalar argument is
unspecialized, so the variants compiled by `warm_up` outside capture serve every graph.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

MAX_ROWS = 16  # capacity: fixed: the generation rows of one launch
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
    real_rows,
    FORCE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    live = i < n
    if FORCE == 0 or real_rows is not None:
        na = tl.load(num_accepted + nc + i, mask=live, other=0)
    if FORCE != 0:
        if FORCE == 2:
            c = tl.load(counter) + 1
            tl.store(counter, c)
            idx = (c * counter_stride + i.to(tl.int64) * slot_stride) & pool_mask
            r = tl.load(pool + idx, mask=live, other=1.0)
            forced = tl.minimum(base_total + (r < frac).to(tl.int32), max_total)
        else:
            forced = tl.zeros([BLOCK], dtype=tl.int32) + base_total
        if real_rows is not None:
            real = tl.load(real_rows + i, mask=live, other=False)
            forced = tl.where(real, forced, na)
        tl.store(num_accepted + nc + i, forced, mask=live)
        na = forced
    tl.store(rewind + i, (1 - na).to(rewind.dtype.element_ty), mask=live)
    kv = tl.load(kv_lens + nc + i, mask=live, other=0)
    tl.store(kv_lens + nc + i, kv + 1, mask=live)


def supports(
    num_accepted: torch.Tensor,
    kv_lens: torch.Tensor,
    rewind: torch.Tensor,
    nc: int,
    n: int,
    real_rows: Optional[torch.Tensor] = None,
) -> bool:
    """Shapes and dtypes the launch takes (host state only); a caller that gets False runs the stock lines."""
    return (
        0 < n <= MAX_ROWS
        and nc >= 0
        and num_accepted.is_cuda
        and num_accepted.dtype == torch.int32
        and num_accepted.dim() == 1
        and num_accepted.is_contiguous()
        and num_accepted.numel() >= nc + n
        and kv_lens.device == num_accepted.device
        and kv_lens.dtype in (torch.int32, torch.int64)
        and kv_lens.dim() == 1
        and kv_lens.is_contiguous()
        and kv_lens.numel() >= nc + n
        and rewind.device == num_accepted.device
        and rewind.dtype == num_accepted.dtype
        and rewind.dim() == 1
        and rewind.is_contiguous()
        and rewind.numel() >= n
        and (
            real_rows is None
            or (
                real_rows.device == num_accepted.device
                and real_rows.dtype == torch.bool
                and real_rows.dim() == 1
                and real_rows.is_contiguous()
                and real_rows.numel() >= n
            )
        )
    )


def verify_bookkeep(
    num_accepted: torch.Tensor,
    kv_lens: torch.Tensor,
    rewind: torch.Tensor,
    nc: int,
    n: int,
    force: Optional[tuple] = None,
    real_rows: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One launch; returns `rewind[:n]`.

    `force`: None, `(FORCE_INT, base_total)` or `(FORCE_FRAC, pool, counter, base_total, max_total, frac,
    counter_stride, slot_stride, pool_mask)`. `real_rows`: None (every generation row takes the forced count) or a
    bool mask of the rows that do."""
    mode = FORCE_NONE if force is None else force[0]
    if mode == FORCE_FRAC:
        _, pool, counter, base_total, max_total, frac, cstride, sstride, pmask = force
    else:
        # `rewind` stands in for the pointers the variant does not read.
        pool, counter, max_total, frac, cstride, sstride, pmask = rewind, rewind, 0, 0.0, 0, 0, 0
        base_total = force[1] if mode == FORCE_INT else 0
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
        real_rows if mode != FORCE_NONE else None,
        FORCE=mode,
        BLOCK=MAX_ROWS,
        num_warps=1,
    )
    return rewind[:n]


def warm_up(device, kv_dtypes=(torch.int32,)) -> None:
    """Compile every force mode outside capture on scratch tensors (nothing persistent is written)."""
    na = torch.ones(2, dtype=torch.int32, device=device)
    rw = torch.empty(2, dtype=torch.int32, device=device)
    pool = torch.zeros(4, dtype=torch.float32, device=device)
    counter = torch.zeros(1, dtype=torch.int64, device=device)
    real = torch.ones(2, dtype=torch.bool, device=device)
    forces = (None, (FORCE_INT, 1), (FORCE_FRAC, pool, counter, 1, 2, 0.5, 3, 5, 3))
    for kv_dtype in kv_dtypes:
        kv = torch.zeros(2, dtype=kv_dtype, device=device)
        for force in forces:
            for rows in (None, real) if force is not None else (None,):
                verify_bookkeep(na, kv, rw, 0, 1, force=force, real_rows=rows)
    torch.cuda.synchronize(device)
