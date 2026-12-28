# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The speculative step fold of this ModelCore (`RuntimeHooks.spec_step_fold`, the `SpecStepFold` protocol).

Between two decode-graph replays of a one-model speculative step, the spec sampler stores the step's outputs into its
per-slot store (`SpecSampler._scatter_to_stores`: four `index_copy_` launches) and the overlap scheduler gathers
them back into the engine's flat input buffers for the next step (two offset-buffer fills, then input ids, draft
tokens, position-id offsets and KV-length offsets, each an index cast, an index kernel and a copy). `DepStepFold`
issues each group as one launch of TensorRT-LLM's MiniMax-M3 spec-tail ops:

* `scatter`: `trtllm::minimax_m3_slot_scatter`, `store[slots[i]] = output[i]` for the four store tensors, each
  output row zero-padded or cut to the store width as the sampler pads or cuts it;
* `gather`: `trtllm::minimax_m3_step_gather`, the previous requests' input ids and draft tokens from the store and
  both offset buffers (the previous rows' values, zero elsewhere), exactly what the engine's own copies write.

Integer copies only: the same values land in the same buffers, in the same stream order. The forward stores nothing
itself, so `begin_step` and `sampler_rows_stored` report that nothing was staged. A call whose tensors the ops do
not cover (dtype, rank, layout, sizes) or that runs under a graph capture returns False, having written nothing, and
the engine's or the sampler's own copies run.
"""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 (registers torch.ops.trtllm.*)


def _int32_cuda(*tensors: torch.Tensor) -> bool:
    return all(t.dtype == torch.int32 and t.is_cuda for t in tensors)


def gather_covers(
    new_tokens: torch.Tensor,
    next_draft_tokens: torch.Tensor,
    new_tokens_lens: torch.Tensor,
    previous_slots: torch.Tensor,
    previous_pos_indices: torch.Tensor,
    previous_batch_len: int,
    tokens_per_gen_step: int,
    draft_token_buffer_width: int,
    input_ids: torch.Tensor,
    num_tokens: int,
    draft_tokens: torch.Tensor,
    num_draft_tokens: int,
    position_id_offsets: torch.Tensor,
    kv_lens_offsets: torch.Tensor,
    first_previous_row: int,
) -> Optional[str]:
    """None when `minimax_m3_step_gather` writes what the engine's gathers write for these arguments, else why not.

    The op reads `new_tokens[t, slot]` through its first two strides (the store's [T', slots(, 1)] layout),
    `next_draft_tokens[slot, d]` through both strides, and the other tensors as flat int32 arrays; it zero-fills both
    offset buffers over their whole length outside the previous rows, as the engine's `*= 0` does before its copies.
    """
    p, t, d, b0 = (
        previous_batch_len,
        tokens_per_gen_step,
        draft_token_buffer_width,
        first_previous_row,
    )
    if not _int32_cuda(
        new_tokens,
        next_draft_tokens,
        new_tokens_lens,
        previous_slots,
        previous_pos_indices,
        input_ids,
        draft_tokens,
        position_id_offsets,
        kv_lens_offsets,
    ):
        return "a tensor is not int32 on the GPU"
    if next_draft_tokens.dim() != 2 or not (
        new_tokens.dim() == 2 or (new_tokens.dim() == 3 and new_tokens.shape[2] == 1)
    ):
        return "store layout"
    if not all(
        x.is_contiguous()
        for x in (
            new_tokens_lens,
            previous_slots,
            previous_pos_indices,
            input_ids,
            draft_tokens,
            position_id_offsets,
            kv_lens_offsets,
        )
    ):
        return "a flat buffer is not contiguous"
    if p <= 0 or t <= 0 or d < 0 or b0 < 0 or num_tokens < 0 or num_draft_tokens < 0:
        return "counts"
    if new_tokens.shape[0] < t or next_draft_tokens.shape[1] < d:
        return "store narrower than the step"
    if previous_slots.numel() < p or previous_pos_indices.numel() < p * t:
        return "index buffers shorter than the previous rows"
    if input_ids.numel() < num_tokens + p * t or draft_tokens.numel() < num_draft_tokens + p * d:
        return "input buffers too short"
    if position_id_offsets.numel() < (b0 + p) * t or kv_lens_offsets.numel() < b0 + p:
        return "offset buffers too short"
    return None


def scatter_covers(
    seq_slots: torch.Tensor,
    sources: tuple,
    destinations: tuple,
    src_lens: torch.Tensor,
    dst_lens: torch.Tensor,
) -> Optional[str]:
    """None when `minimax_m3_slot_scatter` writes what the sampler's store copies write, else why not.

    `sources` / `destinations`: the (new tokens, next new tokens, next draft tokens) step outputs [rows, width] and
    store views [slots, width]; the op writes `dst[slots[i], c]` = `src[i, c]` for c below the source width and 0
    up to the destination width, through both strides, and `dst_lens[slots[i]] = src_lens[i]`.
    """
    if seq_slots.dtype != torch.long or not seq_slots.is_cuda or seq_slots.dim() != 1:
        return "slot ids are not int64 on the GPU"
    if not _int32_cuda(src_lens, dst_lens, *sources, *destinations):
        return "a tensor is not int32 on the GPU"
    if any(x.dim() != 2 for x in sources + destinations):
        return "store layout"
    if src_lens.dim() != 1 or dst_lens.dim() != 1:
        return "lengths layout"
    if not (src_lens.is_contiguous() and dst_lens.is_contiguous() and seq_slots.is_contiguous()):
        return "lengths or slots not contiguous"
    # index_copy_ takes exactly one source row per slot id.
    n = seq_slots.shape[0]
    if src_lens.shape[0] != n or any(x.shape[0] != n for x in sources):
        return "output rows differ from the slot count"
    return None


class DepStepFold:
    """`SpecStepFold` of this ModelCore: the sampler's slot stores and the engine's previous-batch gathers in one
    launch each (module docstring)."""

    def __init__(self) -> None:
        self.store: Optional[object] = None
        self.step_inputs: Optional[tuple] = None

    def bind_engine_buffers(
        self, input_ids, draft_tokens, position_id_offsets, kv_lens_offsets, max_batch_size
    ) -> None:
        self.step_inputs = (input_ids, draft_tokens, position_id_offsets, kv_lens_offsets)

    def bind_sampler_store(self, store: object) -> None:
        self.store = store

    def begin_step(self, seq_slots: Optional[list], num_rows: int) -> bool:
        return False

    def sampler_rows_stored(self, outputs: dict, num_skip: int, seq_slots: list) -> bool:
        return False

    def gather(
        self,
        new_tokens,
        next_draft_tokens,
        new_tokens_lens,
        previous_slots,
        previous_pos_indices,
        previous_batch_len: int,
        tokens_per_gen_step: int,
        draft_token_buffer_width: int,
        num_tokens: int,
        num_draft_tokens: int,
        first_previous_row: int,
    ) -> bool:
        if self.step_inputs is None or torch.cuda.is_current_stream_capturing():
            return False
        input_ids, draft_tokens, position_id_offsets, kv_lens_offsets = self.step_inputs
        args = (
            new_tokens,
            next_draft_tokens,
            new_tokens_lens,
            previous_slots,
            previous_pos_indices,
            int(previous_batch_len),
            int(tokens_per_gen_step),
            int(draft_token_buffer_width),
            input_ids,
            int(num_tokens),
            draft_tokens,
            int(num_draft_tokens),
            position_id_offsets,
            kv_lens_offsets,
            int(first_previous_row),
        )
        if gather_covers(*args) is not None:
            return False
        torch.ops.trtllm.minimax_m3_step_gather(*args)
        return True

    def scatter(
        self, seq_slots, new_tokens, next_new_tokens, new_tokens_lens, next_draft_tokens
    ) -> bool:
        store = self.store
        if store is None or torch.cuda.is_current_stream_capturing():
            return False
        destinations = (
            store.new_tokens.squeeze(-1).T,
            store.next_new_tokens.squeeze(-1).T,
            store.next_draft_tokens,
        )
        dst_lens = store.new_tokens_lens
        sources = (new_tokens, next_new_tokens, next_draft_tokens)
        if scatter_covers(seq_slots, sources, destinations, new_tokens_lens, dst_lens) is not None:
            return False
        torch.ops.trtllm.minimax_m3_slot_scatter(
            seq_slots,
            new_tokens,
            destinations[0],
            next_new_tokens,
            destinations[1],
            new_tokens_lens,
            dst_lens,
            next_draft_tokens,
            destinations[2],
        )
        return True
