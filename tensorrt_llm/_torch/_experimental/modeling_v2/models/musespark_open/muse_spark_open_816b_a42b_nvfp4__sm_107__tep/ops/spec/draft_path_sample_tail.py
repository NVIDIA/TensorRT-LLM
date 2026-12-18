# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash step's bookkeeping after the sampled path walk, in one launch.

After ``draft_path_sample`` (the sampled draft head, ``draft_head_sampled``) the
step ends with about eleven small launches on values that already exist:

* the compact draft-probability store's record write
  (``CompactDraftProbs.write_rows``, ``TRTLLM_RS_COMPACT_DRAFT_PROBS``): the
  candidate ids widened to int64, ids and probabilities padded from ``top_k``
  to ``LANES`` lanes by repeating lane 0, then two ``index_put`` at the
  requests' slots;
* the built-in DFlash worker's KV-length rewind
  (``_apply_kv_rewind_after_draft``: ``kv_lens[:B] -= rewind``, ``clamp_(min=0)``);
* the next step's input tokens (``_prepare_next_new_tokens``:
  ``accepted[batch_indices[:B], num_accepted - 1]`` concatenated with the draft
  tokens).

This entry does all three in one program per request. Every value is a copy
or integer arithmetic on values that exist before the launch: the record words
are the same int64 / FP32 words at the same addresses, the next tokens and the
rewound lengths the same integers. Bitwise the built-in results.

Generation-only steps (no context rows). One warp per request.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper


@triton.jit
def _draft_path_sample_tail_kernel(
    tokens_ptr,
    num_positions,
    accepted_ptr,
    accepted_row_stride,
    num_accepted_ptr,
    batch_indices_ptr,
    next_tokens_ptr,
    kv_lens_ptr,
    rewind_ptr,
    slots_ptr,
    cand_ptr,
    cand_s0,
    cand_s1,
    prop_ptr,
    prop_s0,
    prop_s1,
    prop_s2,
    store_ids_ptr,
    store_vals_ptr,
    store_s0,
    store_s1,
    TOP_K: tl.constexpr,
    LANES: tl.constexpr,
    KV_REWIND: tl.constexpr,
    RECORDS: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    next_row = next_tokens_ptr + b * (num_positions + 1)
    lane = tl.arange(0, LANES)
    # Lanes past the row's real entries repeat lane 0 (CompactDraftProbs.write_rows' pad).
    src = tl.where(lane < TOP_K, lane, 0)
    for t in range(num_positions):
        # --- the next step's input tokens, column 1 + t: this draft token ---
        token = tl.load(tokens_ptr + b * num_positions + t)
        tl.store(next_row + 1 + t, token)
        if RECORDS:
            slot = tl.load(slots_ptr + b).to(tl.int64)
            ids = tl.load(cand_ptr + b * cand_s0 + t * cand_s1 + src)
            vals = tl.load(prop_ptr + b * prop_s0 + t * prop_s1 + src * prop_s2)
            row = slot * store_s0 + t * store_s1
            tl.store(store_ids_ptr + row + lane, ids)
            tl.store(store_vals_ptr + row + lane, vals)
    # --- column 0: accepted_tokens[batch_indices[b], num_accepted[b] - 1] ---
    source_row = tl.load(batch_indices_ptr + b).to(tl.int64)
    column = tl.load(num_accepted_ptr + b) - 1
    column = tl.where(column < 0, column + num_positions + 1, column)
    tl.store(next_row, tl.load(accepted_ptr + source_row * accepted_row_stride + column))
    # --- the KV-length rewind of this request ---
    if KV_REWIND:
        rewound = tl.load(kv_lens_ptr + b) - tl.load(rewind_ptr + b)
        tl.store(kv_lens_ptr + b, tl.maximum(rewound, 0))


Records = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class DraftPathSampleTail(OpWrapper):
    """A sampled draft step's next input tokens, KV-length rewind and compact draft-probability records.

        tokens            [B, K] int32, the sampled draft tokens (``draft_path_sample``)
        accepted_tokens   [B, K + 1] int32, this step's accepted tokens (row stride free)
        num_accepted      [B] int32
        batch_indices     [>= B] int32, the rows of ``accepted_tokens``
        kv_lens, rewind   [>= B] / [B] int32 or both None: ``kv_lens[:B] = max(kv_lens[:B] - rewind, 0)`` in place
        records           None, or ``(store_ids, store_vals, slots, candidate_ids, proposal)``:
                          ``store_ids`` / ``store_vals`` the compact store's ``[rows, D, LANES]`` int64 / FP32
                          (``CompactDraftProbs.ids`` / ``.vals``), ``slots`` [B] int32 / int64,
                          ``candidate_ids`` [B, K, top_k] int64, ``proposal`` [B, K, top_k] FP32 (any row
                          strides): written as ``CompactDraftProbs.write_rows(slots, candidate_ids, proposal,
                          vocab)`` writes them

    Returns the ``[B, K + 1]`` int32 next input tokens.
    """

    ARCHS = frozenset({Arch.SM_107})

    note = """
    Metadata consumed: ``spec_metadata.batch_indices_cuda``, ``batch_slot_ids`` and
    the attention metadata's ``kv_lens_cuda`` (read-modify-write). One program per
    request, one warp. No programmatic-dependent-launch attributes.

    Call site: the DFlash worker's sampled draft step under ``path_walk_tail``
    (``verify_fold/fold.py``), right after ``draft_path_sample`` on generation-only steps outside the eager
    CUDA-graph warmup; the draft head then leaves its compact record write to
    this launch, and the worker's ``_apply_kv_rewind_after_draft`` and
    ``_prepare_next_new_tokens`` hand back what it wrote.

    Numerics: copies and integer arithmetic, bitwise the built-in ops.

    Not certified: torch.compile. CUDA-graph capture and replay are exercised by
    the test.
    """

    def __call__(
        self,
        tokens: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted: torch.Tensor,
        batch_indices: torch.Tensor,
        kv_lens: Optional[torch.Tensor],
        rewind: Optional[torch.Tensor],
        records: Optional[Records] = None,
    ) -> torch.Tensor:
        requests, positions = tokens.shape
        next_tokens = torch.empty(
            (requests, positions + 1), dtype=torch.int32, device=tokens.device
        )
        rewinds = kv_lens is not None and rewind is not None
        if records is not None:
            store_ids, store_vals, slots, cand, prop = records
            top_k, lanes = cand.shape[2], store_ids.shape[2]
            cand_s, prop_s, store_s = cand.stride(), prop.stride(), store_ids.stride()
        else:
            store_ids = store_vals = slots = cand = prop = tokens
            top_k, lanes = 1, 1
            cand_s, prop_s, store_s = (0, 0, 0), (0, 0, 0), (0, 0, 0)
        _draft_path_sample_tail_kernel[(requests,)](
            tokens,
            positions,
            accepted_tokens,
            accepted_tokens.stride(0),
            num_accepted,
            batch_indices,
            next_tokens,
            kv_lens if rewinds else tokens,
            rewind if rewinds else tokens,
            slots,
            cand,
            cand_s[0],
            cand_s[1],
            prop,
            prop_s[0],
            prop_s[1],
            prop_s[2],
            store_ids,
            store_vals,
            store_s[0],
            store_s[1],
            TOP_K=top_k,
            LANES=lanes,
            KV_REWIND=rewinds,
            RECORDS=records is not None,
            num_warps=1,
        )
        return next_tokens

    def reference(
        self,
        tokens: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted: torch.Tensor,
        batch_indices: torch.Tensor,
        kv_lens: Optional[torch.Tensor],
        rewind: Optional[torch.Tensor],
        records: Optional[Records] = None,
    ) -> torch.Tensor:
        """The built-in statements (``CompactDraftProbs.write_rows``, the rewind, ``_prepare_next_new_tokens``).

        Writes the records and rewinds ``kv_lens`` in place like the op.
        """
        batch_size = tokens.shape[0]
        if records is not None:
            store_ids, store_vals, slots, cand, prop = records
            requests, steps, k = cand.shape
            ids = cand.to(torch.int64)
            vals = prop.to(torch.float32)
            lanes = store_ids.shape[2]
            if k < lanes:
                pad = (requests, steps, lanes - k)
                ids = torch.cat([ids, ids[..., :1].expand(pad)], dim=-1)
                vals = torch.cat([vals, vals[..., :1].expand(pad)], dim=-1)
            store_ids[slots, :steps] = ids
            store_vals[slots, :steps] = vals
        if kv_lens is not None and rewind is not None:
            kv_lens[0:batch_size] -= rewind
            kv_lens[0:batch_size].clamp_(min=0)
        next_new_tokens = accepted_tokens[batch_indices[:batch_size], num_accepted - 1].unsqueeze(1)
        return torch.concat([next_new_tokens, tokens], dim=1)

    def refusal(
        self,
        tokens: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted: torch.Tensor,
        batch_indices: torch.Tensor,
        kv_lens: Optional[torch.Tensor],
        rewind: Optional[torch.Tensor],
        records: Optional[Records] = None,
    ) -> Optional[str]:
        """Why the op cannot take these arguments, or None (host-side checks only: capture safe)."""
        if tokens.dim() != 2 or tokens.dtype != torch.int32 or not tokens.is_contiguous():
            return "tokens must be contiguous int32 [B, K]"
        requests, positions = tokens.shape
        if accepted_tokens.dtype != torch.int32 or accepted_tokens.dim() != 2:
            return "accepted_tokens must be int32 [B, K + 1]"
        if accepted_tokens.stride(-1) != 1 or accepted_tokens.shape[1] != positions + 1:
            return "accepted_tokens must have K + 1 columns at unit stride"
        if num_accepted.dtype != torch.int32 or num_accepted.numel() != requests:
            return "num_accepted must be int32 [B]"
        if batch_indices.dtype != torch.int32 or batch_indices.numel() < requests:
            return "batch_indices must be int32 [>= B]"
        if (kv_lens is None) != (rewind is None):
            return "kv_lens and rewind come together"
        if kv_lens is not None and (
            kv_lens.dtype != torch.int32
            or rewind.dtype != torch.int32
            or not kv_lens.is_contiguous()
            or kv_lens.numel() < requests
            or rewind.numel() != requests
            or not rewind.is_contiguous()
        ):
            return "kv_lens / rewind must be contiguous int32 [>= B] / [B]"
        if records is not None:
            store_ids, store_vals, slots, cand, prop = records
            if store_ids.dtype != torch.int64 or store_vals.dtype != torch.float32:
                return "the compact store must be int64 ids / FP32 vals"
            if store_ids.shape != store_vals.shape or store_ids.stride() != store_vals.stride():
                return "the compact store's ids and vals must share shape and strides"
            if store_ids.dim() != 3 or store_ids.stride(2) != 1 or store_ids.shape[1] < positions:
                return "the compact store must be [rows, >= K, LANES] with unit lane stride"
            lanes = store_ids.shape[2]
            if lanes & (lanes - 1):
                return f"LANES {lanes} must be a power of two"
            if cand.dim() != 3 or tuple(cand.shape[:2]) != (requests, positions):
                return "candidate_ids must be [B, K, top_k]"
            if cand.dtype != torch.int64 or prop.dtype != torch.float32 or prop.shape != cand.shape:
                return "candidate_ids / proposal must be int64 / FP32 of the same [B, K, top_k]"
            if cand.stride(2) != 1 or not 1 <= cand.shape[2] <= lanes:
                return "candidate_ids must have unit lane stride and at most LANES lanes"
            if slots.dim() != 1 or slots.numel() != requests:
                return "slots must be [B]"
            if slots.dtype not in (torch.int32, torch.int64):
                return "slots must be int32 / int64"
        return None


draft_path_sample_tail = DraftPathSampleTail()
