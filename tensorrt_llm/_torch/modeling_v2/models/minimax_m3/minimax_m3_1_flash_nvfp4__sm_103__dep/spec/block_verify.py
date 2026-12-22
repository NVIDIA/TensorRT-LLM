# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Block verification of a decode step in three launches plus the stock residual sums and the stock emitted-token
draw, bit for bit `speculative/block_verification.block_verify`, through
`SpecWorkerBase.enable_block_verify_override`.

The stock path runs about 200 small kernels per decode step (draft-row gather, uniform hashing, capped ratios,
look-ahead residuals, distribution checks, emitted row and output assembly). Here:

1. `minimax_m31_dep_block_residual` (grid: vocab chunks x K x B): each CTA recomputes its row's capped ratios from
   the drafted tokens' probs (one warp, the stock float operations in the stock order) and writes the residual
   `max(p_j w_{j-1} - q_j, 0)` of positions j = 1..K-1 into [K - 1, B, V], reading the draft rows in place by slot.
   With `prob_lens` (the sampler's `draft_prob_lens`), positions j >= prob_lens[r] are fixed proposals: their row is
   the one-hot of the drafted token, read as such in the kernel (the stored row there is never read), which is what
   the stock path writes into its gathered copy (`interface._fixed_proposals`).
   Per (row, position, chunk) it also records whether the residual of candidate emitted row j has an entry above 0 or
   a NaN, and whether draft row j fails the distribution check (an entry outside [0, 1] or NaN).
2. `torch.sum(-1)` of each [B, V] position slice: the stock reduction on a tensor of the stock shape and layout, so
   the masses are the stock bits; in a CUDA graph the positions' sums run side by side on private streams (the
   family's `ops/m31_look_ahead_sums`).
3. `minimax_m31_dep_block_emit` (grid: vocab chunks x B): each CTA recomputes the row's ratios, uniforms (the stock
   lowbias32 hash), thresholds and accepted length L, and writes the emitted row's weights (the residual of row L, or
   the target row when L = K or the residual is not usable) into [B, V]: the tensor the stock path hands the sampler.
4. The caller's emitted-token sampler on those weights (the stock call), then `minimax_m31_dep_block_assemble`
   writes the accepted tokens [B, K + 1] (drafts, the emitted token, -1) and counts [B] (L + 1), int32.

Contract (shapes, dtypes and layouts only, so a CUDA-graph capture and its replays decide alike): contiguous 16-byte
aligned FP32 target probs [B, K + 1, V] with V % 4 == 0 and 1 <= K <= 16, FP32 draft rows with a unit last stride
(the per-slot store [slots, >= K, >= V] with int64 slot ids, or [B, K, V]), contiguous int32 drafted tokens [B, K],
contiguous int64 seeds and offsets [B], and no `prob_lens` or a contiguous int32 [B] one. Anything else declines and
the stock verification runs.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from ...ops.m31_look_ahead_sums import look_ahead_sums, prepare_look_ahead_sums

#: The largest draft length and the vocabulary entries per CTA of the kernels (csrc/specBlockVerify.h).
MAX_DRAFTS = 16
CHUNK = 8192
_TAG = "[M3.1 sm103 DEP]"
_LOGGED = set()


class _Ops:
    """The ModelCore's block verification ops, fixed at load."""

    residual = None
    emit = None
    assemble = None


def bind(ops) -> None:
    """Take the three ops from `ops` (a torch ops namespace)."""
    _Ops.residual = ops.minimax_m31_dep_block_residual
    _Ops.emit = ops.minimax_m31_dep_block_emit
    _Ops.assemble = ops.minimax_m31_dep_block_assemble


def _takes(
    draft: torch.Tensor,
    slot_ids: Optional[torch.Tensor],
    draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    prob_lens: Optional[torch.Tensor],
) -> bool:
    if (
        not isinstance(target_probs, torch.Tensor)
        or not target_probs.is_cuda
        or target_probs.dtype != torch.float32
        or target_probs.dim() != 3
        or not target_probs.is_contiguous()
        or target_probs.data_ptr() % 16 != 0
    ):
        return False
    batch, rows, vocab = (int(s) for s in target_probs.shape)
    num_drafts = rows - 1
    device = target_probs.device
    if not (batch >= 1 and 1 <= num_drafts <= MAX_DRAFTS and vocab >= 4 and vocab % 4 == 0):
        return False
    if (
        not isinstance(draft_tokens, torch.Tensor)
        or draft_tokens.dtype != torch.int32
        or tuple(draft_tokens.shape) != (batch, num_drafts)
        or not draft_tokens.is_contiguous()
        or draft_tokens.device != device
    ):
        return False
    for t in (seed, offset):
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.int64
            or tuple(t.shape) != (batch,)
            or not t.is_contiguous()
            or t.device != device
        ):
            return False
    if prob_lens is not None and (
        not isinstance(prob_lens, torch.Tensor)
        or prob_lens.dtype != torch.int32
        or tuple(prob_lens.shape) != (batch,)
        or not prob_lens.is_contiguous()
        or prob_lens.device != device
    ):
        return False
    if (
        not isinstance(draft, torch.Tensor)
        or draft.device != device
        or draft.dtype != torch.float32
        or draft.dim() != 3
        or draft.stride(2) != 1
        or int(draft.shape[1]) < num_drafts
        or int(draft.shape[2]) < vocab
        or draft.data_ptr() % 16 != 0
        or draft.stride(0) % 4 != 0
        or draft.stride(1) % 4 != 0
    ):
        return False
    if slot_ids is None:
        return int(draft.shape[0]) == batch and int(draft.shape[2]) == vocab
    return (
        isinstance(slot_ids, torch.Tensor)
        and slot_ids.dtype == torch.int64
        and slot_ids.dim() == 1
        and slot_ids.is_contiguous()
        and int(slot_ids.shape[0]) == batch
        and slot_ids.device == device
    )


def verify(
    draft: torch.Tensor,
    slot_ids: Optional[torch.Tensor],
    draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    sample_emitted: Callable[[torch.Tensor], torch.Tensor],
    prob_lens: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The block verify override: `block_verify`'s (accepted tokens int32 [B, K + 1], counts int32 [B]) for the
    step, with positions j >= prob_lens[r] fixed proposals when `prob_lens` is given, or None (nothing written)
    outside the contract."""
    if not _takes(draft, slot_ids, draft_tokens, target_probs, seed, offset, prob_lens):
        return None
    key = (slot_ids is not None, prob_lens is not None)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            f"{_TAG} block verification: draft rows {'read by slot' if key[0] else 'as given'}, "
            f"fixed proposals {'in place' if key[1] else 'none'}"
        )
    batch, rows, vocab = (int(s) for s in target_probs.shape)
    num_drafts = rows - 1
    device = target_probs.device
    chunks = (vocab + CHUNK - 1) // CHUNK
    residual = torch.empty((num_drafts - 1, batch, vocab), dtype=torch.float32, device=device)
    flags = torch.empty((batch, num_drafts, chunks), dtype=torch.uint8, device=device)
    _Ops.residual(target_probs, draft, slot_ids, draft_tokens, prob_lens, residual, flags)
    # The stock look-ahead sums: one reduction of a contiguous [B, V] tensor per position; in a CUDA graph the
    # positions run side by side, complete in this stream's order before the emit kernel reads them.
    mass = look_ahead_sums(residual)
    weights = torch.empty((batch, vocab), dtype=torch.float32, device=device)
    accepted_len = torch.empty((batch,), dtype=torch.int32, device=device)
    _Ops.emit(
        target_probs,
        draft,
        slot_ids,
        draft_tokens,
        prob_lens,
        mass,
        flags,
        seed,
        offset,
        weights,
        accepted_len,
    )
    emitted = sample_emitted(weights).reshape(batch).contiguous()
    out_tokens = torch.empty((batch, num_drafts + 1), dtype=torch.int32, device=device)
    out_counts = torch.empty((batch,), dtype=torch.int32, device=device)
    _Ops.assemble(draft_tokens, accepted_len, emitted, vocab, out_tokens, out_counts)
    return out_tokens, out_counts


def install(worker) -> bool:
    """Bind this ModelCore's ops, make the streams the look-ahead sums take in CUDA graphs and install `verify` on
    `worker`, reading fixed proposals in place; once, at load."""
    from .. import native_ops

    bind(native_ops)
    prepare_look_ahead_sums(torch.cuda.current_device(), int(worker.max_draft_len) - 1)
    return worker.enable_block_verify_override(verify)
