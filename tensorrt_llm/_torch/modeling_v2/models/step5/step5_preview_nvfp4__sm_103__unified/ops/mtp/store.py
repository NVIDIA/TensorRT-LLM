# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5 MTP3 sampler-store operation and the engine hook that schedules it."""

from collections.abc import Callable

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.step5_store_fold import _mtp3_store


class Mtp3Store(OpWrapper):
    """Scatter four token columns, their lengths and three new drafts into live sequence slots.

    The sampler supplies distinct live slots. Padding may repeat the scratch slot. Store
    tensors are contiguous int32, while the token and draft rows can have either stride.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            "All acceptance lengths with reordered slots", dict(slots=(2, 0, 3, 1), strided=False)
        ),
        Cell(
            "Transposed tokens and repeated scratch slots", dict(slots=(3, 1, 4, 4), strided=True)
        ),
    )

    def __call__(
        self,
        slots: torch.Tensor,
        new: torch.Tensor,
        nxt: torch.Tensor,
        lengths: torch.Tensor,
        drafts: torch.Tensor,
        store_new: torch.Tensor,
        store_next: torch.Tensor,
        store_lens: torch.Tensor,
        store_draft: torch.Tensor,
    ) -> None:
        launch: Callable[..., None] = _mtp3_store[(new.shape[0],)]
        launch(
            slots,
            new,
            nxt,
            lengths,
            drafts,
            store_new,
            store_next,
            store_lens,
            store_draft,
            *new.stride(),
            *nxt.stride(),
            *drafts.stride(),
            store_lens.numel(),
            num_warps=1,
        )

    def is_valid(
        self,
        slots: torch.Tensor,
        new: torch.Tensor,
        nxt: torch.Tensor,
        lengths: torch.Tensor,
        drafts: torch.Tensor,
        store_new: torch.Tensor,
        store_next: torch.Tensor,
        store_lens: torch.Tensor,
        store_draft: torch.Tensor,
    ) -> None:
        rows, cap = new.shape[0], store_lens.numel()
        if (
            slots.ndim != 1
            or slots.numel() < rows
            or slots.dtype != torch.int64
            or not slots.is_contiguous()
        ):
            raise ValueError("Expected one contiguous int64 slot ID per sampler row")
        for tensor, shape in (
            (new, (rows, 4)),
            (nxt, (rows, 4)),
            (lengths, (rows,)),
            (drafts, (rows, 3)),
            (store_new, (4, cap, 1)),
            (store_next, (4, cap, 1)),
            (store_lens, (cap,)),
            (store_draft, (cap, 3)),
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != torch.int32
                or tensor.device != slots.device
            ):
                raise ValueError(
                    f"Expected an int32 sampler tensor of shape {shape} on {slots.device}"
                )
        if not all(
            t.is_contiguous() for t in (lengths, store_new, store_next, store_lens, store_draft)
        ):
            raise ValueError("The sampler lengths and all destinations must be contiguous")
        batch = slots[:rows]
        live = batch[(batch >= 0) & (batch < cap)]
        if live.unique().numel() != live.numel():
            raise ValueError("Two sampler rows cannot write the same live slot")

    def reference(
        self,
        slots: torch.Tensor,
        new: torch.Tensor,
        nxt: torch.Tensor,
        lengths: torch.Tensor,
        drafts: torch.Tensor,
        store_new: torch.Tensor,
        store_next: torch.Tensor,
        store_lens: torch.Tensor,
        store_draft: torch.Tensor,
    ) -> None:
        indices = slots[: new.shape[0]]
        live = (indices >= 0) & (indices < store_lens.numel())
        indices = indices[live]
        accepted = torch.arange(4, device=new.device) < lengths[:, None]
        store_new[:, indices, 0] = new.masked_fill(~accepted, 0)[live].t()
        store_next[:, indices, 0] = nxt[live].t()
        store_lens[indices] = lengths[live]
        store_draft[indices] = drafts[live]


mtp3_store = Mtp3Store()


class Step5StoreFold:
    """Fold decode-only MTP3 replays with a slot table supplied by standard rejection sampling."""

    def __init__(self):
        self.store = None
        self.store_copies_done = None
        self._graphs = {}

    def bind_engine_buffers(
        self, input_ids, draft_tokens, position_id_offsets, kv_lens_offsets, max_batch_size
    ):
        self._graphs.clear()

    def bind_sampler_store(self, store):
        self.store = store
        self._graphs.clear()
        done = torch.cuda.Event(external=True)
        done.record()
        self.store_copies_done = done

    def begin_step(self, seq_slots, num_rows):
        # The input preparer gathers from the slot store and handles batch changes.
        return False

    def gather(self, *args, **kwargs):
        return False

    def scatter(self, *args, **kwargs):
        return False

    def sampler_rows_stored(self, outputs, num_skip, seq_slots):
        if num_skip or not seq_slots:
            return False
        item = self._graphs.get(outputs.get("_step5_stored"))
        if item is None:
            return False
        metadata, rows = item
        cached = metadata._sampling_scan_cache
        if not cached:
            return False
        slots = cached[2]
        if len(slots) != rows:
            return False
        count = len(seq_slots)
        if count == rows:
            return slots == seq_slots
        return (
            count < rows
            and slots[:count] == seq_slots
            and all(slot == metadata.dummy_slot_row for slot in slots[count:])
        )

    def graph_tail(self, outputs, attn, meta):
        store = self.store
        if (
            store is None
            or attn.num_contexts
            or not attn.is_cuda_graph
            or not torch.cuda.is_current_stream_capturing()
            or not meta.use_rejection_sampling
            or meta.runtime_draft_len != 3
            or meta.is_spec_dec_tree
            or meta.is_spec_dec_dynamic_tree
            or meta.is_ragged_verify
            or outputs.get("verify_lens") is not None
        ):
            return outputs
        idx = meta.batch_slot_ids
        cap = store.new_tokens_lens.numel()
        rows = attn.num_seqs
        if (
            not 0 < rows <= cap
            or attn.num_tokens != rows * 4
            or meta.dummy_slot_row != cap
            or idx is None
            or idx.numel() < rows
            or not idx.is_cuda
            or idx.dtype != torch.int64
            or not idx.is_contiguous()
        ):
            return outputs
        new = outputs["new_tokens"]
        nxt = outputs["next_new_tokens"]
        lengths = outputs["new_tokens_lens"]
        drafts = outputs["next_draft_tokens"]
        if (
            new.shape != (rows, 4)
            or nxt.shape != new.shape
            or drafts.shape != (rows, 3)
            or lengths.shape != (rows,)
            or store.next_draft_tokens.shape != (cap, 3)
            or store.new_tokens.shape != (4, cap, 1)
            or store.next_new_tokens.shape != (4, cap, 1)
        ):
            return outputs
        destinations = (
            store.new_tokens,
            store.next_new_tokens,
            store.new_tokens_lens,
            store.next_draft_tokens,
        )
        if any(
            t is None or t.device != idx.device or t.dtype != torch.int32 or not t.is_contiguous()
            for t in (*destinations, lengths)
        ):
            return outputs
        if any(t.device != idx.device or t.dtype != torch.int32 for t in (new, nxt, drafts)):
            return outputs
        torch.cuda.current_stream().wait_event(self.store_copies_done)
        mtp3_store(idx, new, nxt, lengths, drafts, *destinations)
        marker = id(meta)
        self._graphs[marker] = meta, rows
        return dict(outputs, _step5_stored=marker)
