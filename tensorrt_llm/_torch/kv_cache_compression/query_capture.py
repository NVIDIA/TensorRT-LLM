# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Query-window capture for KV-cache compression methods.

Observation-window methods (SnapKV-style scoring, DIGM-Q) score the prompt with the attention of its last ``W``
post-RoPE queries at a few layers. A compression manager only sees K and V, so a compression config can declare,
through ``KvCacheCompressionConfig.query_capture_spec()``, which layers' queries it needs. The manager then owns a
:class:`QueryCapture`, and reads each request's window in ``on_context_step_end`` with :meth:`QueryCapture.get_window`.

Data flow for one step:

* ``prepare_resources`` (first prefill chunk): :meth:`QueryCapture.start_request` opens a new *epoch* for the
  request, fixes its window ``[window_end - W', window_end)`` with ``W' = min(W, window_end)`` and takes ownership of
  the request's existing sequence slot in the preallocated buffer.
* Decoder input preparation: :meth:`QueryCapture.build_plan` maps every context request of the step from the
  *final packed layout* (row offset and first absolute position of its chunk) to the part of its window the chunk
  contains. The plan is published as ``AttentionMetadata.kv_query_capture``; it is reset at the start of every
  input preparation.
* ``Attention._attn_impl`` calls :meth:`QueryCapturePlan.record` for each layer. For every planned request this is
  one ``copy_`` of a contiguous run of rows into a contiguous run of the request's slot. Coverage on the host is
  updated only after that layer's copies were enqueued.
* ``on_context_step_end`` (final prefill chunk): :meth:`QueryCapture.get_window` returns the window, or a
  :class:`WindowIncomplete` reason. A partial or stale window is never returned.

Memory safety. Capture and consumption run on the forward's CUDA stream, so stream order alone keeps a read ahead
of the next overwrite of the same rows: a request's slot can only be rewritten after the sequence slot was freed
and given to another request, and that happens after the request's last read was enqueued (the read happens in
``update_resources`` of the step that ran the final chunk; the slot is still held by the request then). A consumer
that reads on another stream must make the forward stream wait on its read before returning.

Errors versus expected misses. A window can be incomplete for expected reasons (a chunk ran in a path that does
not capture, the request was never tracked); the reason is exposed and the algorithm decides, with skipping as the
default. Invalid indices, a plan from an earlier step, or a slot whose owner changed raise.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

__all__ = [
    "QueryCaptureSpec",
    "QueryCapture",
    "QueryCapturePlan",
    "QueryWindow",
    "WindowIncomplete",
    "IncompleteReason",
]


@dataclass(frozen=True)
class QueryCaptureSpec:
    """The last ``window`` query positions of each prefill, at ``layers`` (global layer indices)."""

    layers: Tuple[int, ...]
    window: int

    def __post_init__(self):
        if self.window <= 0:
            raise ValueError(f"window must be positive, got {self.window}")
        if not self.layers:
            raise ValueError("layers must not be empty")
        if len(set(self.layers)) != len(self.layers) or min(self.layers) < 0:
            raise ValueError(f"layers must be unique and non-negative, got {self.layers}")


class IncompleteReason(enum.Enum):
    """Why :meth:`QueryCapture.get_window` returned no window."""

    UNTRACKED = "untracked"
    """The request has no open capture epoch (it was not admitted with capture enabled)."""

    MISSING_ROWS = "missing_rows"
    """Some window rows were never captured in this epoch at some layer, for example because a chunk ran on a
    path that does not capture."""


@dataclass(frozen=True)
class WindowIncomplete:
    """An expected miss: the algorithm decides whether to skip compression (the default) or raise."""

    request_id: int
    reason: IncompleteReason
    missing_rows: Dict[int, int]
    """Layer -> number of window rows not captured (empty for ``UNTRACKED``)."""


@dataclass(frozen=True)
class QueryWindow:
    """A complete window. ``queries[layer]`` is ``[W', num_heads, head_dim]``, row ``r`` holding the query at
    absolute position ``window_start + r``. The tensors are views into the capture buffer: read them on the
    current stream before ``on_context_step_end`` returns, or copy them."""

    request_id: int
    window_start: int
    window_end: int
    queries: Dict[int, torch.Tensor]


@dataclass(frozen=True)
class _PlanEntry:
    request_id: int
    epoch: int
    slot: int
    src_start: int  # first row in the packed q of this step
    dst_start: int  # first row in the slot's window
    num_rows: int


class _Ledger:
    """Host-side state of one request's open epoch."""

    __slots__ = ("request_id", "epoch", "slot", "window_start", "window_end", "coverage")

    def __init__(
        self,
        request_id: int,
        epoch: int,
        slot: int,
        window_start: int,
        window_end: int,
        num_layers: int,
    ):
        self.request_id = request_id
        self.epoch = epoch
        self.slot = slot
        self.window_start = window_start
        self.window_end = window_end
        # One bit per window row, one mask per captured layer. A count would let a duplicate write stand in
        # for a missing row.
        self.coverage: List[int] = [0] * num_layers

    @property
    def num_rows(self) -> int:
        return self.window_end - self.window_start

    @property
    def full_mask(self) -> int:
        return (1 << self.num_rows) - 1


class QueryCapturePlan:
    """This step's capture work, built from the final packed layout. Immutable once built."""

    __slots__ = ("_owner", "step", "entries", "num_tokens")

    def __init__(
        self, owner: "QueryCapture", step: int, entries: Tuple[_PlanEntry, ...], num_tokens: int
    ):
        self._owner = owner
        self.step = step
        self.entries = entries
        self.num_tokens = num_tokens

    def captures(self, layer_idx: int) -> bool:
        return self._owner.captures(layer_idx)

    def record(self, layer_idx: int, q: torch.Tensor, *, num_heads: int, head_dim: int) -> None:
        """Copy this step's planned window rows of ``q`` at ``layer_idx``.

        ``q`` is the post-RoPE query the attention layer passes to the backend, ``[num_tokens, >= num_heads *
        head_dim]`` with the context tokens first in packed order. Fused QKV is fine: only the leading
        ``num_heads * head_dim`` columns are read.
        """
        self._owner._record(self, layer_idx, q, num_heads, head_dim)


class QueryCapture:
    """Preallocated capture buffer indexed by the executor's sequence slot, plus per-request completeness.

    Storage is ``[num_slots, len(spec.layers), spec.window, num_heads * head_dim]`` in ``dtype``, allocated once.
    """

    def __init__(
        self,
        spec: QueryCaptureSpec,
        *,
        num_slots: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: Union[torch.device, str],
    ):
        if num_slots <= 0 or num_heads <= 0 or head_dim <= 0:
            raise ValueError(
                f"num_slots, num_heads and head_dim must be positive, got {num_slots}, {num_heads}, {head_dim}"
            )
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(
                f"query capture stores float16, bfloat16 or float32 queries, got {dtype}"
            )
        self.spec = spec
        self.num_slots = int(num_slots)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self._layer_index = {layer: i for i, layer in enumerate(spec.layers)}
        self.buffer = torch.empty(
            (self.num_slots, len(spec.layers), spec.window, self.num_heads * self.head_dim),
            dtype=dtype,
            device=device,
        )
        self._ledgers: Dict[int, _Ledger] = {}
        self._slot_owner: Dict[int, Tuple[int, int]] = {}  # slot -> (request_id, epoch)
        self._next_epoch = 0
        self._step = 0
        self._live_step: Optional[int] = None

    # ---- request lifecycle (manager side) ----

    def captures(self, layer_idx: int) -> bool:
        return layer_idx in self._layer_index

    def start_request(self, request_id: int, slot: int, window_end: int) -> None:
        """Open a new epoch for ``request_id`` on its first prefill chunk (also on a recompute replay)."""
        slot, window_end = int(slot), int(window_end)
        if not 0 <= slot < self.num_slots:
            raise ValueError(
                f"sequence slot {slot} of request {request_id} is outside the capture buffer "
                f"({self.num_slots} slots)"
            )
        if window_end <= 0:
            raise ValueError(
                f"window end must be positive, got {window_end} for request {request_id}"
            )
        owner = self._slot_owner.get(slot)
        if owner is not None and owner[0] != request_id and owner[0] in self._ledgers:
            raise RuntimeError(
                f"sequence slot {slot} is still owned by request {owner[0]} (epoch {owner[1]}); "
                f"request {request_id} cannot take it"
            )
        previous = self._ledgers.get(request_id)
        if previous is not None:
            self._release(previous)
        epoch = self._next_epoch
        self._next_epoch += 1
        ledger = _Ledger(
            request_id,
            epoch,
            slot,
            max(window_end - self.spec.window, 0),
            window_end,
            len(self.spec.layers),
        )
        self._ledgers[request_id] = ledger
        self._slot_owner[slot] = (request_id, epoch)

    def finish_request(self, request_id: int) -> None:
        """Drop the request's epoch (completion or cancellation). Idempotent."""
        ledger = self._ledgers.pop(request_id, None)
        if ledger is not None:
            self._release(ledger)

    def _release(self, ledger: _Ledger) -> None:
        if self._slot_owner.get(ledger.slot) == (ledger.request_id, ledger.epoch):
            del self._slot_owner[ledger.slot]

    def is_tracked(self, request_id: int) -> bool:
        return request_id in self._ledgers

    # ---- per-step plan (engine side) ----

    def build_plan(self, chunks: Sequence[Tuple[int, int, int]]) -> Optional[QueryCapturePlan]:
        """Plan this step from the final packed layout.

        ``chunks`` has one ``(request_id, chunk_begin, num_rows)`` per context request, in packed order: the
        request's rows are ``q[offset : offset + num_rows]`` with ``offset`` the sum of the previous ``num_rows``,
        and row ``i`` is the token at absolute position ``chunk_begin + i``. Returns ``None`` when no chunk
        overlaps a tracked window. Any earlier plan becomes stale.
        """
        self._step += 1
        self._live_step = None
        entries: List[_PlanEntry] = []
        offset = 0
        for request_id, chunk_begin, num_rows in chunks:
            chunk_begin, num_rows = int(chunk_begin), int(num_rows)
            if chunk_begin < 0 or num_rows < 0:
                raise ValueError(
                    f"invalid chunk for request {request_id}: begin {chunk_begin}, rows {num_rows}"
                )
            ledger = self._ledgers.get(request_id)
            if ledger is not None:
                lo = max(ledger.window_start, chunk_begin)
                hi = min(ledger.window_end, chunk_begin + num_rows)
                if hi > lo:
                    entries.append(
                        _PlanEntry(
                            request_id,
                            ledger.epoch,
                            ledger.slot,
                            offset + lo - chunk_begin,
                            lo - ledger.window_start,
                            hi - lo,
                        )
                    )
            offset += num_rows
        if not entries:
            return None
        self._live_step = self._step
        return QueryCapturePlan(self, self._step, tuple(entries), offset)

    def _record(
        self, plan: QueryCapturePlan, layer_idx: int, q: torch.Tensor, num_heads: int, head_dim: int
    ) -> None:
        li = self._layer_index.get(layer_idx)
        if li is None:
            return
        if plan._owner is not self or plan.step != self._live_step:
            raise RuntimeError(
                f"stale query-capture plan (step {plan.step}, live step {self._live_step})"
            )
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("query capture cannot run inside a captured CUDA graph")
        width = self.num_heads * self.head_dim
        if num_heads != self.num_heads or head_dim != self.head_dim:
            raise ValueError(
                f"layer {layer_idx} has {num_heads} heads of {head_dim}, but the capture buffer was "
                f"sized for {self.num_heads} heads of {self.head_dim}"
            )
        if q.dim() != 2 or q.shape[0] < plan.num_tokens or q.shape[1] < width:
            raise ValueError(
                f"layer {layer_idx}: query of shape {tuple(q.shape)} does not hold the planned "
                f"{plan.num_tokens} context rows of width {width}"
            )
        if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(
                f"layer {layer_idx}: query capture needs unquantized queries, got {q.dtype}"
            )
        for e in plan.entries:
            # Ownership is validated per plan entry with a dict lookup; nothing is enqueued for a stale entry.
            if self._slot_owner.get(e.slot) != (e.request_id, e.epoch):
                raise RuntimeError(
                    f"capture slot {e.slot} no longer belongs to request {e.request_id} "
                    f"(epoch {e.epoch})"
                )
        for e in plan.entries:
            self.buffer[e.slot, li, e.dst_start : e.dst_start + e.num_rows].copy_(
                q[e.src_start : e.src_start + e.num_rows, :width]
            )
        # Coverage only after every copy of this layer was enqueued.
        for e in plan.entries:
            ledger = self._ledgers[e.request_id]
            ledger.coverage[li] |= ((1 << e.num_rows) - 1) << e.dst_start

    # ---- consumption (manager side) ----

    def get_window(self, request_id: int) -> Union[QueryWindow, WindowIncomplete]:
        """The request's complete window, or why it is incomplete. Never a partial or stale window."""
        ledger = self._ledgers.get(request_id)
        if ledger is None:
            return WindowIncomplete(request_id, IncompleteReason.UNTRACKED, {})
        full = ledger.full_mask
        missing = {
            layer: ledger.num_rows - bin(ledger.coverage[li] & full).count("1")
            for layer, li in self._layer_index.items()
            if ledger.coverage[li] != full
        }
        if missing:
            return WindowIncomplete(request_id, IncompleteReason.MISSING_ROWS, missing)
        if self._slot_owner.get(ledger.slot) != (ledger.request_id, ledger.epoch):
            raise RuntimeError(
                f"capture slot {ledger.slot} no longer belongs to request {request_id}"
            )
        n = ledger.num_rows
        queries = {
            layer: self.buffer[ledger.slot, li, :n].view(n, self.num_heads, self.head_dim)
            for layer, li in self._layer_index.items()
        }
        return QueryWindow(request_id, ledger.window_start, ledger.window_end, queries)
