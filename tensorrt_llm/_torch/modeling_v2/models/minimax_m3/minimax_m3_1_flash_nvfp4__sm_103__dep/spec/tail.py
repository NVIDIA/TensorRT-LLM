# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark generation step's tail as single launches, through `SpecWorkerBase.enable_spec_tail`,
`SpecWorkerBase.enable_force_accept_override` and `DFlashWorker.enable_fused_kv_rewind`.

* Verify (`sample_and_accept_draft_tokens`): a decode-only, uniform, all-greedy step without logits edits or
  watermarking samples its target tokens as the stock path does, then one launch writes the strict acceptance with the
  forced acceptance the worker is configured for (the same RNG pool draws and counter bump as
  `fused_accept.fused_strict_accept` / `_apply_force_accepted_tokens`; rows outside the engine's real-draft mask keep
  their natural counts, as there). Inside a CUDA-graph capture the same
  launch also adds 1 to `kv_lens_cuda[:n]` and writes the rewind amount `1 - num_accepted`, which
  `_prepare_kv_for_draft_forward` then takes through the fused KV rewind hook instead of its two launches.
* KV rewind after the draft (`apply_kv_rewind_after_draft`): inside a capture of a decode-only step, the deferred
  `kv_lens_cuda[:n] = max(kv_lens_cuda[:n] - amount, 0)` is handed to the next-input-tokens launch.
* Next input tokens (`prepare_next_new_tokens`): with a handed-over rewind, `_prepare_next_new_tokens`' tokens and
  the rewind in one launch.
* Forced acceptance (`force_accept`, for the steps verify does not take: sampled, rejection or block verified):
  `_apply_force_accepted_tokens`' counter bump, pool draws and accepted counts in one launch.
* Draft-forward KV bookkeeping (`kv_rewind`, for every step verify did not already do it in): `kv_lens[nc:bs] += 1`
  and the rewind amount `1 - num_accepted[nc:bs]` in one launch.

Each writes exactly what the stock lines write (integer copies, compares and adds). Every decision depends on host
state, shapes and dtypes only, so a capture and its replays take the same branch; anything else declines and the stock
lines run. Within one step the worker calls verify, then the KV rewind hook (from `_prepare_kv_for_draft_forward`),
then the post-draft rewind, then the next input tokens; the hand-overs are consumed by the next call in that order and
cleared at the start of every verify.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.speculative.interface import _real_draft_rows, _watermark_active

#: Requests per step and columns (draft length + 1) the one-CTA kernels take.
_BB = 256
_KB = 16

_MODE_NATURAL, _MODE_FIXED, _MODE_FRACTIONAL = 0, 1, 2


@triton.jit(
    do_not_specialize=[
        "d_stride",
        "n",
        "K",
        "mode",
        "base_total",
        "max_total",
        "frac",
        "counter_stride",
        "slot_stride",
        "pool_mask",
        "kv_flag",
    ]
)
def _verify_kernel(
    target,
    draft,
    d_stride,
    accepted,
    nacc,
    amount,
    kv_lens,
    pool,
    counter,
    real_rows,
    n,
    K,
    mode,
    base_total,
    max_total,
    frac,
    counter_stride,
    slot_stride,
    pool_mask,
    kv_flag,
    BB: tl.constexpr,
    KB: tl.constexpr,
):
    """accepted[b, :K+1] = int32(target[b*(K+1) : +K+1]); nacc[b] = 1 + the leading draft == target run (mode 0),
    base_total (mode 1), or min(base_total + (pool[(c * counter_stride + b * slot_stride) & pool_mask] < frac),
    max_total) with c = ++counter (mode 2); with `real_rows`, rows it does not mark take the mode 0 count instead.
    kv_flag: also amount[b] = 1 - nacc[b] and kv_lens[b] += 1."""
    rows = tl.arange(0, BB)
    rm = rows < n
    cols = tl.arange(0, KB)
    tm = rm[:, None] & (cols[None, :] < K + 1)
    t = tl.load(target + rows[:, None].to(tl.int64) * (K + 1) + cols[None, :], mask=tm, other=0)
    tl.store(
        accepted + rows[:, None].to(tl.int64) * (K + 1) + cols[None, :], t.to(tl.int32), mask=tm
    )
    if mode == 0:
        dm = rm[:, None] & (cols[None, :] < K)
        d = tl.load(
            draft + rows[:, None].to(tl.int64) * d_stride + cols[None, :], mask=dm, other=0
        ).to(tl.int64)
        miss = (d != t.to(tl.int64)) & (cols[None, :] < K)
        na = 1 + tl.min(tl.where(miss, cols[None, :], K), 1)
    elif mode == 1:
        na = tl.zeros((BB,), tl.int32) + base_total
    else:
        c = tl.load(counter) + 1
        # Every warp reads the counter before it is stored.
        tl.debug_barrier()
        tl.store(counter, c)
        idx = (c * counter_stride + rows.to(tl.int64) * slot_stride) & pool_mask
        r = tl.load(pool + idx, mask=rm, other=1.0)
        na = tl.minimum(base_total + (r < frac).to(tl.int32), max_total)
    na = na.to(tl.int32)
    if real_rows is not None:
        dm = rm[:, None] & (cols[None, :] < K)
        d = tl.load(
            draft + rows[:, None].to(tl.int64) * d_stride + cols[None, :], mask=dm, other=0
        ).to(tl.int64)
        miss = (d != t.to(tl.int64)) & (cols[None, :] < K)
        natural = (1 + tl.min(tl.where(miss, cols[None, :], K), 1)).to(tl.int32)
        real = tl.load(real_rows + rows, mask=rm, other=False)
        na = tl.where(real, na, natural)
    tl.store(nacc + rows, na, mask=rm)
    if kv_flag != 0:
        tl.store(amount + rows, 1 - na, mask=rm)
        tl.store(kv_lens + rows, tl.load(kv_lens + rows, mask=rm) + 1, mask=rm)


@triton.jit(
    do_not_specialize=[
        "n",
        "base_total",
        "max_total",
        "frac",
        "counter_stride",
        "slot_stride",
        "pool_mask",
    ]
)
def _force_kernel(
    nacc,
    pool,
    counter,
    n,
    base_total,
    max_total,
    frac,
    counter_stride,
    slot_stride,
    pool_mask,
    FRACTIONAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """nacc[b] = base_total (b < n), or with FRACTIONAL min(base_total + (pool[(c * counter_stride + b * slot_stride) &
    pool_mask] < frac), max_total) with c = ++counter. One CTA: every row reads the same bumped counter."""
    if FRACTIONAL:
        c = tl.load(counter) + 1
        # Every warp reads the counter before it is stored.
        tl.debug_barrier()
        tl.store(counter, c)
    for start in range(0, n, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        rm = rows < n
        if FRACTIONAL:
            idx = (c * counter_stride + rows.to(tl.int64) * slot_stride) & pool_mask
            r = tl.load(pool + idx, mask=rm, other=1.0)
            na = tl.minimum(base_total + (r < frac).to(tl.int32), max_total)
        else:
            na = tl.zeros((BLOCK,), tl.int32) + base_total
        tl.store(nacc + rows, na, mask=rm)


@triton.jit(do_not_specialize=["n"])
def _kv_bookkeep_kernel(nacc, kv_lens, amount, n, BLOCK: tl.constexpr):
    """amount[b] = 1 - nacc[b] and kv_lens[b] += 1 (b < n)."""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rm = rows < n
    tl.store(amount + rows, 1 - tl.load(nacc + rows, mask=rm, other=0), mask=rm)
    tl.store(kv_lens + rows, tl.load(kv_lens + rows, mask=rm, other=0) + 1, mask=rm)


@triton.jit(do_not_specialize=["a_stride", "acols", "nd_stride", "n", "K"])
def _post_kernel(
    accepted,
    a_stride,
    acols,
    nacc,
    bidx,
    nd,
    nd_stride,
    out,
    kv_lens,
    amount,
    n,
    K,
    BB: tl.constexpr,
    KB: tl.constexpr,
):
    """out[b] = [accepted[bidx[b], nacc[b] - 1], nd[b, :K]] (a negative column wraps by acols, as torch indexing
    does), and kv_lens[b] = max(kv_lens[b] - amount[b], 0)."""
    rows = tl.arange(0, BB)
    rm = rows < n
    na = tl.load(nacc + rows, mask=rm, other=1)
    bi = tl.load(bidx + rows, mask=rm, other=0)
    col = na - 1
    col = tl.where(col < 0, col + acols, col)
    t = tl.load(accepted + bi.to(tl.int64) * a_stride + col, mask=rm, other=0)
    tl.store(out + rows.to(tl.int64) * (K + 1), t, mask=rm)
    cols = tl.arange(0, KB)
    dm = rm[:, None] & (cols[None, :] < K)
    d = tl.load(nd + rows[:, None].to(tl.int64) * nd_stride + cols[None, :], mask=dm, other=0)
    tl.store(out + rows[:, None].to(tl.int64) * (K + 1) + 1 + cols[None, :], d, mask=dm)
    kv = tl.load(kv_lens + rows, mask=rm, other=0)
    tl.store(kv_lens + rows, tl.maximum(kv - tl.load(amount + rows, mask=rm, other=0), 0), mask=rm)


def _int_vector(t, min_numel: int) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.dtype in (torch.int32, torch.int64)
        and t.dim() == 1
        and t.is_contiguous()
        and t.numel() >= min_numel
    )


def _int32_vector(t, min_numel: int) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == torch.int32
        and t.dim() == 1
        and t.is_contiguous()
        and t.numel() >= min_numel
    )


def verify_accept(
    target,
    draft,
    n: int,
    force: Optional[tuple],
    kv_lens: Optional[torch.Tensor],
    real_rows: Optional[torch.Tensor] = None,
):
    """(accepted int32 [n, K + 1], num_accepted int32 [n], rewind amount int32 [n] or None): the strict acceptance of
    `target` [n * (K + 1)] against `draft` [n, K] with `force` (`SpecWorkerBase._fused_force_params`' tuple,
    or None) applied to the rows `real_rows` marks (bool [n]; None: every row); with `kv_lens` also
    `kv_lens[:n] += 1` and the amount `1 - num_accepted`."""
    device = target.device
    K = int(draft.shape[1])
    accepted = torch.empty((n, K + 1), dtype=torch.int32, device=device)
    nacc = torch.empty((n,), dtype=torch.int32, device=device)
    amount = torch.empty((n,), dtype=torch.int32, device=device) if kv_lens is not None else None
    if force is None:
        mode, base_total, max_total, frac = _MODE_NATURAL, 1, K + 1, 0.0
        pool = counter = None
        counter_stride = slot_stride = pool_mask = 1
    else:
        base_total, max_total, frac, pool, counter, counter_stride, slot_stride, pool_size = force
        mode = _MODE_FRACTIONAL if (frac > 0.0 and base_total < max_total) else _MODE_FIXED
        pool_mask = pool_size - 1
    _verify_kernel[(1,)](
        target,
        draft,
        draft.stride(0),
        accepted,
        nacc,
        amount if amount is not None else nacc,
        kv_lens if kv_lens is not None else nacc,
        pool if pool is not None else target,
        counter if counter is not None else target,
        real_rows if force is not None else None,
        n,
        K,
        mode,
        int(base_total),
        int(max_total),
        float(frac),
        int(counter_stride),
        int(slot_stride),
        int(pool_mask),
        int(kv_lens is not None),
        BB=_BB,
        KB=_KB,
        num_warps=4,
    )
    return accepted, nacc, amount


def post_tokens(
    accepted, num_accepted, batch_idx, next_draft, n: int, kv_lens, amount
) -> torch.Tensor:
    """`_prepare_next_new_tokens`' int32 [n, K + 1] and the deferred rewind
    `kv_lens[:n] = max(kv_lens[:n] - amount, 0)`, in one launch."""
    K = int(next_draft.shape[1])
    out = torch.empty((n, K + 1), dtype=torch.int32, device=accepted.device)
    _post_kernel[(1,)](
        accepted,
        accepted.stride(0),
        accepted.shape[1],
        num_accepted,
        batch_idx,
        next_draft,
        next_draft.stride(0),
        out,
        kv_lens,
        amount,
        n,
        K,
        BB=_BB,
        KB=_KB,
        num_warps=4,
    )
    return out


def force_counts(num_accepted, num_contexts: int, force: tuple) -> None:
    """`num_accepted[num_contexts:]` as `_apply_force_accepted_tokens` writes it for `force`
    (`_fused_force_params`' tuple), with its counter bump, in one launch."""
    base_total, max_total, frac, pool, counter, counter_stride, slot_stride, pool_size = force
    fractional = frac > 0.0 and base_total < max_total
    rows = num_accepted[num_contexts:]
    _force_kernel[(1,)](
        rows,
        pool if fractional else rows,
        counter if fractional else rows,
        rows.numel(),
        int(base_total),
        int(max_total),
        float(frac),
        int(counter_stride),
        int(slot_stride),
        int(pool_size) - 1,
        FRACTIONAL=fractional,
        BLOCK=_BB,
        num_warps=4,
    )


def kv_bookkeep(num_accepted, kv_lens, nc: int, bs: int) -> torch.Tensor:
    """`kv_lens[nc:bs] += 1` and the returned `1 - num_accepted[nc:bs]` (num_accepted's dtype), in one launch."""
    n = bs - nc
    amount = torch.empty((n,), dtype=num_accepted.dtype, device=num_accepted.device)
    _kv_bookkeep_kernel[(triton.cdiv(n, _BB),)](
        num_accepted[nc:bs], kv_lens[nc:bs], amount, n, BLOCK=_BB, num_warps=4
    )
    return amount


class DepSpecTail:
    """This ModelCore's `SpecTail` and fused KV rewind (module docstring). One per worker."""

    def __init__(self):
        # (num_accepted, kv_lens, amount, n) of a verify that also did the draft forward's KV bookkeeping.
        self._kv_handover = None
        # (kv_lens, amount, n) of a post-draft rewind left to the next-input-tokens launch.
        self._rewind_handover = None

    def sample_and_accept_draft_tokens(
        self, worker, logits, attn_metadata, spec_metadata
    ) -> Optional[tuple]:
        self._kv_handover = None
        if spec_metadata is None or not isinstance(logits, torch.Tensor):
            return None
        n = int(attn_metadata.num_seqs)
        if attn_metadata.num_contexts != 0 or not 0 < n <= _BB:
            return None
        if (
            spec_metadata.is_ragged_verify
            or getattr(spec_metadata, "enable_penalty", False)
            or not spec_metadata.is_all_greedy_sample
            or _watermark_active(spec_metadata)
        ):
            return None
        draft = worker._reshape_draft_tokens_for_accept(spec_metadata, n, logits.device)
        if (
            draft.dim() != 2
            or draft.shape[0] != n
            or not 1 <= draft.shape[1] < _KB
            or draft.stride(1) != 1
            or draft.dtype not in (torch.int32, torch.int64)
        ):
            return None
        K = int(draft.shape[1])
        real = _real_draft_rows(spec_metadata, n)
        if real is not None and not (
            real.is_cuda and real.dtype == torch.bool and real.is_contiguous() and real.numel() == n
        ):
            return None
        lg = worker._reshape_logits_for_accept(logits, 0, n, spec_metadata)
        if lg.dim() == 1:
            lg = lg.unsqueeze(0)
        target = worker._sample_tokens_for_batch(lg, spec_metadata, 0, n)
        target = target.reshape(-1)
        if target.numel() != n * (K + 1) or target.dtype not in (torch.int32, torch.int64):
            return None
        target = target.contiguous()
        force = worker._fused_force_params(K, spec_metadata, target.device)
        kv = getattr(attn_metadata, "kv_lens_cuda", None)
        fold_kv = torch.cuda.is_current_stream_capturing() and _int32_vector(kv, n)
        accepted, nacc, amount = verify_accept(
            target, draft, n, force, kv if fold_kv else None, real_rows=real
        )
        if fold_kv:
            self._kv_handover = (nacc, kv, amount, n)
        return accepted, nacc

    def kv_rewind(self, num_accepted, kv_lens, nc: int, bs: int) -> Optional[torch.Tensor]:
        """`DFlashWorker.enable_fused_kv_rewind`'s hook: `kv_lens[nc:bs] += 1` and the rewind amount
        `1 - num_accepted[nc:bs]`. After a verify that already did both, its amount; otherwise one launch
        (`kv_bookkeep`), or None (the stock lines) for operands it does not take."""
        handover, self._kv_handover = self._kv_handover, None
        if handover is not None:
            nacc, kv, amount, n = handover
            if kv_lens is kv and nc == 0 and bs == n:
                return amount if num_accepted is nacc else 1 - num_accepted[0:bs]
            # Other operands: the verify's increment is taken back first.
            kv[0:n] -= 1
        if not (0 <= nc < bs and _int_vector(num_accepted, bs) and _int32_vector(kv_lens, bs)):
            return None
        return kv_bookkeep(num_accepted, kv_lens, nc, bs)

    def force_accept(self, worker, num_accepted_tokens, num_contexts: int, runtime_draft_len: int):
        """`SpecWorkerBase.enable_force_accept_override`'s hook: `_apply_force_accepted_tokens`' result in one
        launch (`force_counts`), or None for operands it does not take."""
        if not (
            _int_vector(num_accepted_tokens, num_contexts + 1)
            and 0 <= num_contexts < num_accepted_tokens.numel()
        ):
            return None
        force = worker._fused_force_params(runtime_draft_len, None, num_accepted_tokens.device)
        if force is None:
            return None
        force_counts(num_accepted_tokens, num_contexts, force)
        return num_accepted_tokens

    def apply_kv_rewind_after_draft(self, worker, attn_metadata, spec_metadata) -> bool:
        self._rewind_handover = None
        if not torch.cuda.is_current_stream_capturing():
            return False
        amount = getattr(worker, "_kv_rewind_amount", None)
        kv = getattr(attn_metadata, "kv_lens_cuda", None)
        nc = getattr(worker, "_kv_rewind_nc", None)
        bs = getattr(worker, "_kv_rewind_bs", None)
        if nc != 0 or bs is None or not 0 < bs <= _BB:
            return False
        if not (_int32_vector(amount, bs) and amount.numel() == bs and _int32_vector(kv, bs)):
            return False
        self._rewind_handover = (kv, amount, bs)
        return True

    def prepare_next_new_tokens(
        self,
        worker,
        accepted_tokens,
        next_draft_tokens,
        batch_indices_cuda,
        batch_size,
        num_accepted_tokens,
    ) -> Optional[torch.Tensor]:
        handover, self._rewind_handover = self._rewind_handover, None
        if handover is None:
            return None
        kv, amount, bs = handover
        if (
            bs == batch_size
            and accepted_tokens.dim() == 2
            and accepted_tokens.dtype == torch.int32
            and accepted_tokens.stride(1) == 1
            and next_draft_tokens.dim() == 2
            and next_draft_tokens.dtype == torch.int32
            and next_draft_tokens.stride(1) == 1
            and next_draft_tokens.shape[0] == batch_size
            and next_draft_tokens.shape[1] + 1 <= _KB
            and _int32_vector(num_accepted_tokens, batch_size)
            and _int32_vector(batch_indices_cuda, batch_size)
        ):
            return post_tokens(
                accepted_tokens,
                num_accepted_tokens,
                batch_indices_cuda,
                next_draft_tokens,
                bs,
                kv,
                amount,
            )
        # The rewind the worker left to this launch, as its own lines apply it; the stock tokens follow.
        kv[0:bs] -= amount
        kv[0:bs].clamp_(min=0)
        return None


def install(worker) -> bool:
    """Install the step tail, its KV bookkeeping and its forced acceptance on the DSpark `worker`; once, at load."""
    tail = DepSpecTail()
    on = worker.enable_spec_tail(tail)
    on = worker.enable_fused_kv_rewind(tail.kv_rewind) and on
    return worker.enable_force_accept_override(tail.force_accept) and on
