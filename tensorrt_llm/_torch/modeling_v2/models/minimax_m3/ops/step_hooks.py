# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode step's input glue as single native launches (RuntimeHooks items), shared by the M3.1 targets.

Family-level copies of what the sm_107 TP targets install from their own modules (tp8 ops/spec/m3_step_prologue,
ops/spec/m3_spec_offsets, kernels/msa_kv_update, kernels/m3_spec_tail.step_gather and M3DSparkStepFold); every op is
compiled into TensorRT-LLM (no Triton) and writes exactly what the engine's own lines write:

* ``step_prologue``: ``RuntimeHooks.pack_prologue_op``, the in-graph step-input prologue (host copies, device copies,
  header zeroed, epoch bumped) in one launch instead of two scatter launches and a header fill;
* ``spec_offsets``: ``RuntimeHooks.spec_offsets_op``, the overlap scheduler's speculative step correction
  (positions += offsets, kv_lens += offsets) in one launch instead of two adds;
* ``msa_kv_update``: ``MsaRuntimePolicy.kv_update``, the MSA KV-length correction in one launch instead of the
  metadata's ~23 one-CTA torch kernels;
* ``M3DSparkStepFold``: ``RuntimeHooks.spec_step_fold`` for the in-tree DSpark worker, the engine's previous-batch
  input gathers in one ``step_gather`` launch and the spec sampler's four end-of-step slot stores
  (``index_copy_`` into the per-slot store, zero padding / truncation to the store widths) in one ``slot_scatter``
  launch (``trtllm::minimax_m3_slot_scatter``, the TP targets' op: integer copies, bit for bit the four stores).

Each callable returns False, having written nothing, for an operand outside what its kernel covers; the caller then
runs its own lines. A target installs them only when ``ops_available()``. ``M3DSparkStepFold`` keeps the TP8 class's
name, gather and slot stores but none of its forward-tail staging (the DSpark forward does not store), so it uploads
nothing.
"""

from __future__ import annotations

import functools
from typing import Callable, Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.pyexecutor.step_inputs import StepInputPack
from tensorrt_llm.logger import logger

_ENGAGED: set = set()


def _engaged(item: str, line: str) -> None:
    if item not in _ENGAGED:
        _ENGAGED.add(item)
        logger.info(f"[M3 host] {line}")


_OPS: dict = {}

#: The four ops, by hook.
OP_NAMES = {
    "prologue": "minimax_m3_sm107_tp8_step_prologue",
    "offsets": "minimax_m3_sm107_tp8_spec_offsets",
    "kv_update": "minimax_m3_msa_kv_update",
    "gather": "minimax_m3_step_gather",
}
#: The slot-store op's hook (optional: ``ops_available`` does not require it; a build without it keeps the stores).
SLOT_SCATTER_OP = "slot_scatter"


#: Where each hook's op lives: the family library carries its fixed copy of the MSA KV-length correction,
#: TensorRT-LLM the other three.
_LOOKUPS = {
    "prologue": lambda: getattr(torch.ops.trtllm, "minimax_m3_sm107_tp8_step_prologue", None),
    "offsets": lambda: getattr(torch.ops.trtllm, "minimax_m3_sm107_tp8_spec_offsets", None),
    "kv_update": lambda: getattr(family_ops(), "minimax_m3_msa_kv_update", None),
    "gather": lambda: getattr(torch.ops.trtllm, "minimax_m3_step_gather", None),
    SLOT_SCATTER_OP: lambda: getattr(torch.ops.trtllm, "minimax_m3_slot_scatter", None),
}


def _op(hook: str):
    """The op of ``hook`` (a key of OP_NAMES) when this build carries it, else None (looked up once)."""
    if hook not in _OPS:
        _OPS[hook] = _LOOKUPS[hook]()
    return _OPS[hook]


def cpp_step_pack(
    *,
    parallel_scatter: bool,
    in_graph: bool,
    early_copy: bool,
    step_epoch: bool,
    prologue_op: Optional[Callable[[torch.Tensor, Optional[torch.Tensor], int], None]],
) -> Callable[[torch.device], StepInputPack]:
    """``RuntimeHooks.step_input_pack_factory``: ``device -> StepInputPack`` with these options (the target's
    ``pack_*`` hooks) and ``cpp_scatter``, so every eager flush takes the native serial scatter and the in-graph
    prologue runs only as ``prologue_op``."""
    return functools.partial(
        StepInputPack,
        parallel_scatter=parallel_scatter,
        in_graph=in_graph,
        early_copy=early_copy,
        step_epoch=step_epoch,
        prologue_op=prologue_op,
        cpp_scatter=True,
    )


def ops_available() -> bool:
    """Whether this build carries all four ops (the sm_107 TensorRT-LLM builds)."""
    return all(_op(hook) is not None for hook in OP_NAMES)


def step_prologue(window: torch.Tensor, epoch: Optional[torch.Tensor], max_desc: int) -> None:
    """``window`` = the pack's device window (an int64 header [host copies, device copies], then one (dst, src, bytes)
    descriptor per copy, host copies first). Writes up to ``max_desc`` copies of each kind, host before device, then
    zeroes the header; with ``epoch`` increments ``epoch[0]`` once (trtllm::minimax_m3_sm107_tp8_step_prologue)."""
    _op("prologue")(window, epoch, max_desc)
    _engaged("prologue", "step-input prologue: one native launch (pack_prologue_op)")


def spec_offsets(
    pos: torch.Tensor, pos_off: torch.Tensor, kv: torch.Tensor, kv_off: torch.Tensor
) -> bool:
    """``pos += pos_off`` and ``kv += kv_off`` (int32 contiguous 1-D views, equal lengths per pair) in one launch
    (trtllm::minimax_m3_sm107_tp8_spec_offsets): the same wrapping int32 adds the two ATen ops do."""
    ts = (pos, pos_off, kv, kv_off)
    if (
        any(t.dtype != torch.int32 or t.dim() != 1 or t.stride(0) != 1 or not t.is_cuda for t in ts)
        or pos.numel() != pos_off.numel()
        or kv.numel() != kv_off.numel()
    ):
        return False
    _op("offsets")(pos, pos_off, kv, kv_off)
    _engaged("offsets", "spec step correction: one native launch (spec_offsets_op)")
    return True


def msa_kv_update(
    kv_lens: torch.Tensor,
    kv_lens_staged: torch.Tensor,
    seq_lens: torch.Tensor,
    q_batch_row: torch.Tensor,
    q_intra: torch.Tensor,
    block_table: torch.Tensor,
    tokens_per_block: int,
    batch: int,
    total_q: int,
    msa_seq_lens: torch.Tensor,
    cu_kv_lens: Optional[torch.Tensor],
    out_cache_loc: torch.Tensor,
    n_valid_blocks: Optional[torch.Tensor],
) -> bool:
    """``MsaKvUpdate`` (mv2_minimax_m3::minimax_m3_msa_kv_update; int32): msa_seq_lens[b] = min(kv_lens[b], staged[b]),
    cu_kv_lens its exclusive prefix sum, out_cache_loc / n_valid_blocks of each query token through block_table, as
    ``MiniMaxM3MsaSparseAttentionMetadata.on_update_kv_lens`` derives them, at any page size (the MSA pool's is 128).
    The request index of each token and its block-table column are not bounds-checked: the metadata's staging keeps
    them in range. False for other operands (the TP8 target's checks)."""
    ts = [
        kv_lens,
        kv_lens_staged,
        seq_lens,
        q_batch_row,
        q_intra,
        block_table,
        msa_seq_lens,
        out_cache_loc,
    ]
    ts += [t for t in (cu_kv_lens, n_valid_blocks) if t is not None]
    if (
        any(t.dtype != torch.int32 or not t.is_cuda for t in ts)
        or block_table.dim() != 2
        or block_table.stride(1) != 1
    ):
        return False
    if any(not t.is_contiguous() for t in ts if t is not block_table):
        return False
    if (
        kv_lens.numel() < batch
        or kv_lens_staged.numel() < batch
        or seq_lens.numel() < batch
        or msa_seq_lens.numel() < batch
        or q_batch_row.numel() < total_q
        or q_intra.numel() < total_q
        or out_cache_loc.numel() < total_q
        or (cu_kv_lens is not None and cu_kv_lens.numel() < batch + 1)
        or (n_valid_blocks is not None and n_valid_blocks.numel() < total_q)
    ):
        return False
    _op("kv_update")(
        kv_lens,
        kv_lens_staged,
        seq_lens,
        q_batch_row,
        q_intra,
        block_table,
        int(tokens_per_block),
        int(batch),
        int(total_q),
        msa_seq_lens,
        cu_kv_lens,
        out_cache_loc,
        n_valid_blocks,
    )
    _engaged("kv_update", "MSA KV-length correction: one native launch (msa kv_update)")
    return True


def step_gather(
    new_tok, next_draft, lens, slots, ppi, P, T, D, ids, ids0, draft, d0, pos_off, kv_off, b0
) -> bool:
    """The engine's previous-batch gathers in one launch (trtllm::minimax_m3_step_gather; int32):
    ids[ids0 + p*T + t] = new_tok[t, slot_p]; draft[d0 + p*D + d] = next_draft[slot_p, d]; pos_off[i] = lens[ppi[i -
    b0*T]] inside the previous rows' tokens, else 0; kv_off[i] = lens[slot_{i-b0}] - T inside the previous rows, else 0
    (every element of both offset buffers is written). False for other operands."""
    ts = (new_tok, next_draft, lens, slots, ppi, ids, draft, pos_off, kv_off)
    if (
        any(t.dtype != torch.int32 or not t.is_cuda for t in ts)
        or next_draft.dim() != 2
        or new_tok.dim() < 2
    ):
        return False
    if (new_tok.dim() == 3 and new_tok.shape[2] != 1) or not (
        lens.is_contiguous()
        and ids.is_contiguous()
        and draft.is_contiguous()
        and pos_off.is_contiguous()
        and kv_off.is_contiguous()
    ):
        return False
    _op("gather")(
        new_tok, next_draft, lens, slots, ppi, P, T, D, ids, ids0, draft, d0, pos_off, kv_off, b0
    )
    return True


class M3DSparkStepFold:
    """``RuntimeHooks.spec_step_fold`` for the in-tree DSpark worker (the ``SpecStepFold`` protocol): the engine's
    previous-batch gathers fold into one ``step_gather`` launch and the sampler's end-of-step slot stores into one
    ``slot_scatter`` launch. The DSpark forward never stages the next step's inputs, so
    ``begin_step`` reports nothing staged (no device arming, no upload) and ``sampler_rows_stored`` is False; the
    sampler then calls ``scatter`` with the step's outputs. ``taken`` / ``declined`` count the gathers,
    ``scatter_taken`` / ``scatter_declined`` the stores."""

    #: Read by a target shell that stores in its forward; the DSpark forward does not.
    in_forward = False

    def __init__(self) -> None:
        self.store = None
        self.step_inputs: Optional[tuple] = None
        self.taken = 0
        self.declined = 0
        self.scatter_taken = 0
        self.scatter_declined = 0

    def bind_engine_buffers(
        self, input_ids, draft_tokens, position_id_offsets, kv_lens_offsets, max_batch_size
    ) -> None:
        self.step_inputs = (input_ids, draft_tokens, position_id_offsets, kv_lens_offsets)

    def bind_sampler_store(self, store: object) -> None:
        self.store = store

    def begin_step(self, seq_slots, num_rows: int) -> bool:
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
        if self.step_inputs is None:
            return False
        input_ids, draft_tokens, position_id_offsets, kv_lens_offsets = self.step_inputs
        if not step_gather(
            new_tokens,
            next_draft_tokens,
            new_tokens_lens,
            previous_slots,
            previous_pos_indices,
            previous_batch_len,
            tokens_per_gen_step,
            draft_token_buffer_width,
            input_ids,
            num_tokens,
            draft_tokens,
            num_draft_tokens,
            position_id_offsets,
            kv_lens_offsets,
            first_previous_row,
        ):
            self.declined += 1
            return False
        self.taken += 1
        _engaged(
            "gather", "DSpark step-input gather: one native launch (spec_step_fold step_gather)"
        )
        return True

    def sampler_rows_stored(self, outputs: dict, num_skip: int, seq_slots: list) -> bool:
        return False

    def scatter(
        self, seq_slots, new_tokens, next_new_tokens, new_tokens_lens, next_draft_tokens
    ) -> bool:
        """The sampler's four ``index_copy_`` stores of one step into its per-slot store in one launch; False, having
        written nothing, when unbound or for operands ``slot_scatter`` does not take (the sampler then runs its own
        stores)."""
        store = self.store
        if store is None or _op(SLOT_SCATTER_OP) is None:
            return False
        if not slot_scatter(
            seq_slots,
            new_tokens,
            store.new_tokens.squeeze(-1).T,
            next_new_tokens,
            store.next_new_tokens.squeeze(-1).T,
            new_tokens_lens,
            store.new_tokens_lens,
            next_draft_tokens,
            store.next_draft_tokens,
        ):
            self.scatter_declined += 1
            return False
        self.scatter_taken += 1
        _engaged(
            "scatter",
            "slot stores taken: the spec sampler's slot stores in one native launch (slot_scatter)",
        )
        return True


def slot_scatter(
    slots, src_new, dst_new, src_next_new, dst_next_new, src_lens, dst_lens, src_draft, dst_draft
) -> bool:
    """The spec sampler's slot stores in one launch (trtllm::minimax_m3_slot_scatter; int32 operands, int64 slots):
    for i < len(slots), dst_new / dst_next_new / dst_draft row slots[i] = src row i zero-padded or truncated to the
    destination width, and dst_lens[slots[i]] = src_lens[i]: what ``_store_outputs``' pad / slice + four ``index_copy_``
    write. False, having written nothing, for other operands."""
    two = (src_new, dst_new, src_next_new, dst_next_new, src_draft, dst_draft)
    ts = two + (src_lens, dst_lens)
    if not isinstance(slots, torch.Tensor) or slots.dtype != torch.long or not slots.is_cuda:
        return False
    if any(not isinstance(t, torch.Tensor) or t.dtype != torch.int32 or not t.is_cuda for t in ts):
        return False
    if any(t.dim() != 2 for t in two) or src_lens.dim() != 1 or dst_lens.dim() != 1:
        return False
    n = slots.numel()
    if slots.dim() != 1 or any(
        t.shape[0] != n for t in (src_new, src_next_new, src_draft, src_lens)
    ):
        return False
    _op(SLOT_SCATTER_OP)(
        slots,
        src_new,
        dst_new,
        src_next_new,
        dst_next_new,
        src_lens,
        dst_lens,
        src_draft,
        dst_draft,
    )
    return True
