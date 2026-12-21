# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Block verification of a decode step in four launches, bit for bit the stock `block_verify`.

The stock path (`SpecWorkerBase._sample_and_accept_draft_tokens_rejection` with `rejection_sample_method='block'`: B
requests, K drafts, vocab V) gathers the draft rows out of the slot-indexed store ([B, K, V] copied), hashes the
acceptance uniforms (`counter_uniforms`: a chain of integer kernels on [B, K]), and runs `block_verify`: the running
capped ratio over K positions (a Python loop, three kernels a position), the look-ahead residual [B, K - 1, V] in four
passes (mul, sub, clamp, sum), the emitted row's residual in four more ([B, V] gathers, mul, sub, clamp, where, sum),
its log, the seeded sampler, and the output assembly. Inside a decode CUDA graph that is a long chain of kernels, most
of them on a few hundred bytes.

Here:

1. `BlockResidualKernel` (grid: vocab chunks x K x B): each CTA recomputes its row's capped ratios from the drafted
tokens' probs (one warp, the stock float ops in the stock order) and writes the look-ahead residual `max(w_{j-1} p_j -
q_j, 0)` of positions j = 1..K-1 into a [B, K - 1, V] tensor, reading the draft rows in place by slot. For every
candidate emitted row L = 0..K-1 (the same expression, `w_{-1} = 1`) it also records, per chunk, whether the residual
has an entry above 0 and whether it has a NaN. 2. `torch.sum(-1)` of that tensor: the stock reduction, on a tensor of
the stock shape, strides and values, so the masses are the stock bits (the reduction order is torch's and is never
re-derived here). 3. `BlockEmitKernel` (grid: vocab chunks x B): each CTA recomputes the row's ratios, uniforms (the
stock lowbias32 hash, integer arithmetic), thresholds and accepted length L, and writes the emitted row's weights (the
residual of row L, or the target row when L = K or when the residual's sum would not be above 0) into [B, V]: the
tensor the stock path hands its emitted-token sampler. 4. that sampler (`sample_emitted`, the stock call),
then `BlockAssembleKernel` writes the accepted tokens [B, K + 1] (drafts, the emitted token, -1) and counts [B] (L +
1), int32 as the stock returns them.

Exactness: every fp32 operation is the stock operation on the same operands with the same rounding: `__fmul_rn`,
`__fsub_rn`, `__fadd_rn`, `__fdiv_rn` (no contraction), `logf`/`expf` from the CUDA math library (torch's
`log`/`exp` kernels call the same functions; the build has no fast-math and no flush-to-zero), torch's NaN handling
in `clamp`/`clamp_min`/`nan_to_num`, and the float64 comparison `u <= h`. The stock check `residual.sum(-1) >
0` is read as "some entry is above 0 and none is NaN", which is the same predicate on entries that are NaN or at least
0 (every entry of a `clamp_min(0)` result is): a float sum of values >= 0 is >= each of them and is NaN only if one of
them is.

The kernels are this ModelCore's `minimax_m31_tp8_block_residual` / `_block_emit` / `_block_assemble`
(`csrc/blockVerifyFastSm103.cu`).

Installed with `SpecWorkerBase.enable_block_verify_override` (`install`): the worker asks it first with the
sampler's per-slot draft-prob store and the rows' slots, and, if it declines, with the gathered rows.

Contract: fp32 target probs [B, K + 1, V] contiguous, fp32 draft rows read as `draft[slot_ids[r], j, :V]` (or a [B,
K, V] tensor) with unit stride over the vocabulary, int32 drafted tokens [B, K], int64 seeds and offsets [B], 1 <= K <= 16,
V % 4 == 0, 16-byte aligned rows. Algorithm: "Block Verification Accelerates Speculative Decoding" (2024),
arXiv:2403.10444 (Algorithm 2), as `speculative/block_verification.py` implements it.
"""  # noqa: E501

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from ... import native_ops

MAX_DRAFTS = 16
# Vocabulary entries one CTA covers (256 threads x 8 float4).
CHUNK = 8192
MAX_ROWS = 4096
_LOGGED: set = set()


def chunks(vocab: int) -> int:
    return (int(vocab) + CHUNK - 1) // CHUNK


def _draft_ok(
    draft, slot_ids: Optional[torch.Tensor], batch: int, num_drafts: int, vocab: int, device
) -> bool:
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
        return int(draft.shape[0]) == batch
    return (
        isinstance(slot_ids, torch.Tensor)
        and slot_ids.dtype == torch.int64
        and slot_ids.dim() == 1
        and slot_ids.is_contiguous()
        and int(slot_ids.shape[0]) == batch
        and slot_ids.device == device
    )


def takes(
    draft: torch.Tensor,
    slot_ids: Optional[torch.Tensor],
    draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
) -> bool:
    """Whether `verify` takes these operands (host-side checks of shapes, dtypes and layouts only, so a CUDA-graph
    capture and its replays agree): `draft[slot_ids[r], :K, :V]` (or `draft[r]` with no `slot_ids`)."""
    if (
        not isinstance(target_probs, torch.Tensor)
        or target_probs.dtype != torch.float32
        or target_probs.dim() != 3
        or not target_probs.is_contiguous()
        or target_probs.data_ptr() % 16 != 0
        or not target_probs.is_cuda
    ):
        return False
    batch, rows, vocab = (int(s) for s in target_probs.shape)
    num_drafts = rows - 1
    if (
        not 1 <= batch <= MAX_ROWS
        or not 1 <= num_drafts <= MAX_DRAFTS
        or vocab < 4
        or vocab % 4 != 0
        or not isinstance(draft_tokens, torch.Tensor)
        or draft_tokens.dtype != torch.int32
        or tuple(draft_tokens.shape) != (batch, num_drafts)
        or not draft_tokens.is_contiguous()
        or draft_tokens.device != target_probs.device
    ):
        return False
    for t in (seed, offset):
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.int64
            or tuple(t.shape) != (batch,)
            or not t.is_contiguous()
            or t.device != target_probs.device
        ):
            return False
    return _draft_ok(draft, slot_ids, batch, num_drafts, vocab, target_probs.device)


def verify(
    draft: torch.Tensor,
    slot_ids: Optional[torch.Tensor],
    draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    sample_emitted: Callable[[torch.Tensor], torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`block_verify(draft_tokens, draft[slot_ids, :K, :V], target_probs, counter_uniforms(seed, offset, K),
    sample_emitted=sample_emitted)`, bit for bit; the caller checked `takes`.

    Returns int32 `[B, K + 1]` accepted tokens and `[B]` counts (fresh tensors). No host synchronisation.
    """
    batch, rows, vocab = (int(s) for s in target_probs.shape)
    num_drafts = rows - 1
    key = (batch, slot_ids is not None, torch.cuda.is_current_stream_capturing())
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            f"[M31 block verify] four-launch block verification: batch={batch} K={num_drafts} vocab={vocab} "
            f"draft rows {'read by slot' if slot_ids is not None else 'as given'} capturing={int(key[2])}"
        )
    dev = target_probs.device
    residual = torch.empty((batch, num_drafts - 1, vocab), dtype=torch.float32, device=dev)
    flags = torch.empty((batch, num_drafts, chunks(vocab)), dtype=torch.uint8, device=dev)
    native_ops.minimax_m31_tp8_block_residual(
        target_probs, draft, slot_ids, draft_tokens, residual, flags
    )
    # The stock reduction on the stock [B, K - 1, V] tensor: the same bits.
    mass = residual.sum(-1)
    weights = torch.empty((batch, vocab), dtype=torch.float32, device=dev)
    accepted_len = torch.empty((batch,), dtype=torch.int32, device=dev)
    native_ops.minimax_m31_tp8_block_emit(
        target_probs,
        draft,
        slot_ids,
        draft_tokens,
        mass,
        flags,
        seed,
        offset,
        weights,
        accepted_len,
    )
    emitted = sample_emitted(weights)
    if (
        not isinstance(emitted, torch.Tensor)
        or emitted.dtype not in (torch.int32, torch.int64)
        or emitted.numel() != batch
        or emitted.device != dev
    ):
        raise RuntimeError(
            f"fast block verification: the sampler returned {type(emitted).__name__} "
            f"{getattr(emitted, 'dtype', None)} {tuple(getattr(emitted, 'shape', ()))}"
        )
    emitted = emitted.reshape(batch).contiguous()
    out_tokens = torch.empty((batch, num_drafts + 1), dtype=torch.int32, device=dev)
    out_counts = torch.empty((batch,), dtype=torch.int32, device=dev)
    native_ops.minimax_m31_tp8_block_assemble(
        draft_tokens, accepted_len, emitted, out_tokens, out_counts, vocab
    )
    return out_tokens, out_counts


def block_verify_override(
    draft, slot_ids, draft_tokens, target_probs, seed, offset, sample_emitted
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The `SpecWorkerBase.enable_block_verify_override` callable: `verify` on the operands it takes, else None
    (nothing written; the stock verification runs)."""
    if not takes(draft, slot_ids, draft_tokens, target_probs, seed, offset):
        return None
    return verify(draft, slot_ids, draft_tokens, target_probs, seed, offset, sample_emitted)


def install(worker) -> bool:
    """Install the four-launch block verification on `worker` (at load, outside capture)."""
    return worker.enable_block_verify_override(block_verify_override)
