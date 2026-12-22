# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Block verification of a decode step in four launches, bit for bit the stock `block_verify`.

The stock path (`SpecWorkerBase._sample_and_accept_draft_tokens_rejection` with `rejection_sample_method='block'`: B
requests, K drafts, vocab V) gathers the draft rows out of the slot-indexed store ([B, K, V] copied), hashes the
acceptance uniforms (`counter_uniforms`: a chain of integer kernels on [B, K]), and runs `block_verify`: the running
capped ratio over K positions (a Python loop, three kernels a position), per look-ahead position j = 1..K-1 the
residual [B, V] (mul, sub, clamp, sum) and the distribution check of draft row j, the emitted row's residual ([B, V]
gathers, mul, sub, clamp, where, sum, distribution check), its log, the seeded sampler, and the output assembly.
Inside a decode CUDA graph that is a long chain of kernels, most of them on a few hundred bytes.

Here:

1. `BlockResidualKernel` (grid: vocab chunks x K x B): each CTA recomputes its row's capped ratios from the drafted
tokens' probs (one warp, the stock float ops in the stock order) and writes the look-ahead residual `max(w_{j-1} p_j -
q_j, 0)` of positions j = 1..K-1 into [K - 1, B, V] (position j - 1 a contiguous [B, V] slice), reading the draft
rows in place by slot. For every candidate emitted row L = 0..K-1 (the same expression, `w_{-1} = 1`) it also records,
per chunk, whether the residual has an entry above 0 or a NaN, and whether draft row L fails the stock distribution
check (an entry outside [0, 1], or NaN). 2. `torch.sum(-1)` of each [B, V] slice: the stock reduction on a tensor of
the stock shape, strides and values, so the masses are the stock bits (the reduction order is torch's and is never
re-derived here; in a CUDA graph the positions' sums run side by side, `m31_look_ahead_sums`). 3. `BlockEmitKernel`
(grid: vocab chunks x B): each CTA recomputes the row's ratios, uniforms (the stock lowbias32 hash, integer
arithmetic), thresholds (0 where the next draft row is not a distribution) and accepted length L, and writes the
emitted row's weights (the residual of row L, or the target row when L = K or when the residual is not usable: its
draft row is not a distribution or its sum would not be above 0) into [B, V]: the tensor the stock path hands its
emitted-token sampler. 4. that sampler (`sample_emitted`, the stock call), then `BlockAssembleKernel` writes the
accepted tokens [B, K + 1] (drafts, the emitted token, -1) and counts [B] (L + 1), int32 as the stock returns them.

Exactness: every fp32 operation is the stock operation on the same operands with the same rounding: `__fmul_rn`,
`__fsub_rn`, `__fadd_rn`, `__fdiv_rn` (no contraction), `logf`/`expf` from the CUDA math library (torch's
`log`/`exp` kernels call the same functions; the build has no fast-math and no flush-to-zero), torch's NaN handling
in `clamp`/`clamp_min`/`nan_to_num`, and the float64 comparison `u <= h`. The stock check `residual.sum(-1) > 0` is
read as "some entry is above 0 and none is NaN", which is the same predicate on entries that are NaN or at least 0
(every entry of a `clamp_min(0)` result is): a float sum of values >= 0 is >= each of them and is NaN only if one of
them is. The stock `_is_distribution` (`aminmax`, then `low >= 0 & high <= 1`) is "every entry in [0, 1] and none
NaN", the kernel's per-entry test OR-ed over the row.

The kernels are the family's `minimax_m31_block_residual` / `_block_emit` / `_block_assemble`
(`csrc/m31/blockVerifyFastSm103.cu`).

Fixed proposals: with `prob_lens` (int32 [B], the sampler's `draft_prob_lens`), draft positions j >= prob_lens[r]
are read as the one-hot of the drafted token (1 at `draft_tokens[r, j]`, 0 elsewhere), the rows the stock path builds
with `torch.where` over the gathered copy before it verifies; their stored rows are not read. So the rows stay in the
store and no [B, K, V] copy or one-hot is built.

Installed with `SpecWorkerBase.enable_block_verify_override` (`install`): the worker asks it first with the
sampler's per-slot draft-prob store, the rows' slots and the fixed-proposal lengths, and, if it declines, with the
gathered rows (fixed proposals already one-hot).

Contract: fp32 target probs [B, K + 1, V] contiguous, fp32 draft rows read as `draft[slot_ids[r], j, :V]` (or a [B,
K, V] tensor) with unit stride over the vocabulary, int32 drafted tokens [B, K], int64 seeds and offsets [B], 1 <= K
<= 16, V % 4 == 0, 16-byte aligned rows. Algorithm: "Block Verification Accelerates Speculative Decoding" (2024),
arXiv:2403.10444 (Algorithm 2), as `speculative/block_verification.py` implements it.
"""  # noqa: E501

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm.logger import logger

from ..native import family_ops
from .m31_look_ahead_sums import look_ahead_sums, prepare_look_ahead_sums

MAX_DRAFTS = 16
# Vocabulary entries one CTA covers (256 threads x 8 float4).
CHUNK = 8192
MAX_ROWS = 4096
_LOGGED: set = set()
_OP_NAMES = ("minimax_m31_block_residual", "minimax_m31_block_emit", "minimax_m31_block_assemble")
_OPS_BUILT: dict = {}


def chunks(vocab: int) -> int:
    return (int(vocab) + CHUNK - 1) // CHUNK


def _ops_built() -> bool:
    """Whether this build carries the family ops `verify` launches (decided once per process): False without the
    family library or on a build from before them, so a Python overlay on an older wheel keeps the stock
    verification."""
    if "ok" not in _OPS_BUILT:
        try:
            ops = family_ops()
        except NoTarget:
            ops = None
        _OPS_BUILT["ok"] = ops is not None and all(hasattr(ops, name) for name in _OP_NAMES)
    return _OPS_BUILT["ok"]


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


def _row_vector_ok(t, dtype: torch.dtype, batch: int, device) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == dtype
        and tuple(t.shape) == (batch,)
        and t.is_contiguous()
        and t.device == device
    )


def takes(
    draft: torch.Tensor,
    slot_ids: Optional[torch.Tensor],
    draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    prob_lens: Optional[torch.Tensor] = None,
) -> bool:
    """Whether `verify` takes these operands (host-side checks of shapes, dtypes and layouts only, so a CUDA-graph
    capture and its replays agree): `draft[slot_ids[r], :K, :V]` (or `draft[r]` with no `slot_ids`), and no
    `prob_lens` or a contiguous int32 [B] one."""
    if (
        not isinstance(target_probs, torch.Tensor)
        or target_probs.dtype != torch.float32
        or target_probs.dim() != 3
        or not target_probs.is_contiguous()
        or target_probs.data_ptr() % 16 != 0
        or not target_probs.is_cuda
        or not _ops_built()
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
    device = target_probs.device
    if not (
        _row_vector_ok(seed, torch.int64, batch, device)
        and _row_vector_ok(offset, torch.int64, batch, device)
        and (prob_lens is None or _row_vector_ok(prob_lens, torch.int32, batch, device))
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
    prob_lens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`block_verify(draft_tokens, rows, target_probs, counter_uniforms(seed, offset, K),
    sample_emitted=sample_emitted)`, bit for bit, with `rows = draft[slot_ids, :K, :V]` and, given `prob_lens`, its
    positions j >= prob_lens[r] replaced by the one-hot of `draft_tokens[r, j]`; the caller checked `takes`.

    Returns int32 `[B, K + 1]` accepted tokens and `[B]` counts (fresh tensors). No host synchronisation.
    """
    batch, rows, vocab = (int(s) for s in target_probs.shape)
    num_drafts = rows - 1
    key = (
        batch,
        slot_ids is not None,
        prob_lens is not None,
        torch.cuda.is_current_stream_capturing(),
    )
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            f"[M31 block verify] four-launch block verification: batch={batch} K={num_drafts} vocab={vocab} "
            f"draft rows {'read by slot' if slot_ids is not None else 'as given'} "
            f"fixed proposals {'in place' if prob_lens is not None else 'none'} capturing={int(key[3])}"
        )
    dev = target_probs.device
    ops = family_ops()
    residual = torch.empty((num_drafts - 1, batch, vocab), dtype=torch.float32, device=dev)
    flags = torch.empty((batch, num_drafts, chunks(vocab)), dtype=torch.uint8, device=dev)
    ops.minimax_m31_block_residual(
        target_probs, draft, slot_ids, draft_tokens, prob_lens, residual, flags
    )
    # The stock look-ahead sums: one reduction of a contiguous [B, V] tensor per position, the same bits; in a
    # CUDA graph the positions run side by side, complete in this stream's order before the emit kernel reads them.
    mass = look_ahead_sums(residual)
    weights = torch.empty((batch, vocab), dtype=torch.float32, device=dev)
    accepted_len = torch.empty((batch,), dtype=torch.int32, device=dev)
    ops.minimax_m31_block_emit(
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
    ops.minimax_m31_block_assemble(
        draft_tokens, accepted_len, emitted, out_tokens, out_counts, vocab
    )
    return out_tokens, out_counts


def block_verify_override(
    draft, slot_ids, draft_tokens, target_probs, seed, offset, sample_emitted, prob_lens=None
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The `SpecWorkerBase.enable_block_verify_override` callable: `verify` on the operands it takes, else None
    (nothing written; the stock verification runs)."""
    if not takes(draft, slot_ids, draft_tokens, target_probs, seed, offset, prob_lens):
        return None
    return verify(
        draft, slot_ids, draft_tokens, target_probs, seed, offset, sample_emitted, prob_lens
    )


def install(worker) -> bool:
    """Install the four-launch block verification on `worker` (at load, outside capture), reading fixed proposals
    in place, with the streams its look-ahead sums take in CUDA graphs."""
    prepare_look_ahead_sums(torch.cuda.current_device(), int(worker.max_draft_len) - 1)
    return worker.enable_block_verify_override(block_verify_override)
