# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(op): the four int32 index-remapping Triton kernels below are internal to the
# SparseDecodeStep sparse-KV cache-arena lifecycle helper (parallel to
# _torch/attention/backends/sparse/offload_kernels.py) rather than standalone model math ops, and
# are verified bit-identically against offload_kernels references in test_gen_sparse_decode.py
"""SM103 ML4 decode over the one-token pages of a sparse Batch arena."""

from __future__ import annotations

import inspect

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.backends.sparse import offload_kernels
from tensorrt_llm._torch.attention.backends.sparse.offload import SparseOffloadState
from tensorrt_llm.flash_mla import get_mla_metadata

from ..ops.cache.cache_manager import MistralLarge4CacheManager
from ..ops.cache.sparse_layout import (
    INDEX_TOPK,
    MAX_INPUT_TOKENS,
    SELECTION_WIDTH,
    VERIFY_TOKENS,
    scratch_elements,
)


def _merge_selection(
    topk: torch.Tensor,
    lengths: torch.Tensor,
    selected: torch.Tensor,
    units: torch.Tensor,
    remap: torch.Tensor,
) -> None:
    """Fill the fixed-width fetch table from the live [b, Q, K] selection."""
    live = topk.shape[1] * topk.shape[2]
    if live < selected.shape[1]:
        selected[:, live:].fill_(-1)
    offload_kernels.merge_verify_selections(
        topk, lengths, selected[:, :live], units, remap, unit_tokens=1
    )


@triton.jit
def _member_slots_kernel(
    slots,
    active_count,
    batch_rows,
    batch_rows_stride,
    history_lengths,
    history_lengths_stride,
    positions,
    pos_stride,
    lengths,
    topk,
    topk_batch_stride,
    topk_stride,
    topk_inner,
    origin,
    displacement,
    arena_rows,
    lease_rows,
    member_rows,
    capacity,
    count,
    coverage,
    Q: tl.constexpr,
    K: tl.constexpr,
    MAX_IN_FLIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
    CHECK: tl.constexpr,
):
    # Resolve returns absolute arena indices. Actual cross-lease ownership is enforced
    # upstream by native Batch's mRowLease[row]; this kernel validates the request row,
    # member slice bounds, and displacement, including when physical order is reversed.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = idx < count
    token = idx // K
    req = token // Q
    q = token % Q
    active = inside & (req < tl.load(active_count))
    row = tl.load(batch_rows + req * batch_rows_stride, mask=active, other=-1)
    row_valid = active & (row >= 0) & (row < capacity)
    pos = tl.load(positions + token * pos_stride, mask=row_valid, other=-1)
    valid = row_valid & (pos >= 0)
    if K > 1:
        ordinal = tl.load(
            topk + req * topk_batch_stride + q * topk_stride + (idx % K) * topk_inner,
            mask=valid,
            other=-1,
        )
        length = tl.load(lengths + req, mask=valid, other=0)
        valid = valid & (ordinal >= 0) & (ordinal <= pos) & (ordinal < length)
    else:
        watermark = tl.load(history_lengths + row * history_lengths_stride, mask=valid, other=0)
        delta = pos - watermark
        valid = valid & (delta >= 0) & (delta < MAX_IN_FLIGHT)
    slot = tl.load(slots + idx, mask=inside, other=-1)
    within = slot % lease_rows - origin
    found = (slot >= 0) & (slot < arena_rows) & (within >= 0) & (within < member_rows)
    tl.store(slots + idx, tl.where(valid & found, slot + displacement, -1), mask=inside)
    if CHECK:
        tl.atomic_and(coverage, tl.min(((~valid) | found).to(tl.int32), axis=0))


@triton.jit
def _fused_leader_remap_slots_kernel(
    fetched,
    writes,
    active_count,
    batch_rows,
    batch_rows_stride,
    history_lengths,
    history_lengths_stride,
    positions,
    pos_stride,
    lengths,
    topk,
    topk_batch_stride,
    topk_stride,
    topk_inner,
    remap,
    remap_batch_stride,
    remap_stride,
    remap_inner,
    out,
    fb,
    fk,
    wb,
    wk,
    ob,
    ok,
    origin,
    arena_rows,
    lease_rows,
    member_rows,
    capacity,
    coverage,
    Q: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    RESERVED: tl.constexpr,
    BLOCK: tl.constexpr,
    CHECK: tl.constexpr,
):
    """Fused leader remap + member-slot validation in a single pass.

    Bitwise-equivalent to ``remap_verify_slots(..., unit_tokens=1)`` followed by
    ``_member_slots_kernel(..., displacement=0)``.
    """
    token = tl.program_id(0)
    req = token // Q
    q = token % Q
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_k = k < K

    active = req < tl.load(active_count)
    row = tl.load(batch_rows + req * batch_rows_stride, mask=active, other=-1)
    row_valid = active & (row >= 0) & (row < capacity)
    pos = tl.load(positions + token * pos_stride, mask=row_valid, other=-1)
    token_valid = row_valid & (pos >= 0)

    length = tl.load(lengths + req, mask=token_valid, other=0)
    watermark = tl.load(history_lengths + row * history_lengths_stride, mask=token_valid, other=0)

    ordinal = tl.load(
        topk + req * topk_batch_stride + q * topk_stride + k * topk_inner,
        mask=in_k & token_valid,
        other=-1,
    )
    index = tl.load(
        remap + req * remap_batch_stride + q * remap_stride + k * remap_inner,
        mask=in_k & token_valid,
        other=-1,
    )
    # Match _member_slots_kernel validity and remap_verify_slots lookup exactly.
    valid = in_k & token_valid & (ordinal >= 0) & (ordinal <= pos) & (ordinal < length)
    lookup_ok = valid & (index >= 0) & (index < WIDTH)
    offset = ordinal - watermark
    old = tl.load(fetched + row * fb + index * fk, mask=lookup_ok & (offset < 0), other=-1)
    new = tl.load(
        writes + row * wb + offset * wk,
        mask=lookup_ok & (offset >= 0) & (offset < RESERVED),
        other=-1,
    )
    slot = tl.where(offset < 0, old, new)
    within = slot % lease_rows - origin
    found = (slot >= 0) & (slot < arena_rows) & (within >= 0) & (within < member_rows)
    tl.store(out + token * ob + k * ok, tl.where(valid & found, slot, -1), mask=in_k)
    if CHECK:
        tl.atomic_and(coverage, tl.min(((~valid) | found).to(tl.int32), axis=0))


@triton.jit
def _fused_write_slots_kernel(
    writes,
    active_count,
    batch_rows,
    batch_rows_stride,
    history_lengths,
    history_lengths_stride,
    positions,
    pos_stride,
    out,
    wb,
    wk,
    origin,
    arena_rows,
    lease_rows,
    member_rows,
    capacity,
    count,
    coverage,
    Q: tl.constexpr,
    RESERVED: tl.constexpr,
    MAX_IN_FLIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
    CHECK: tl.constexpr,
):
    """Fused gather_sparse_write_slots + _member_slots_kernel(K=1, displacement=0)."""
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = token < count
    req = token // Q
    active = inside & (req < tl.load(active_count))
    row = tl.load(batch_rows + req * batch_rows_stride, mask=active, other=-1)
    row_valid = active & (row >= 0) & (row < capacity)
    pos = tl.load(positions + token * pos_stride, mask=row_valid, other=-1)
    token_valid = row_valid & (pos >= 0)
    watermark = tl.load(history_lengths + row * history_lengths_stride, mask=token_valid, other=0)
    delta = pos - watermark
    valid = token_valid & (delta >= 0) & (delta < MAX_IN_FLIGHT)
    slot = tl.load(
        writes + row * wb + delta * wk,
        mask=valid & (delta < RESERVED),
        other=-1,
    )
    within = slot % lease_rows - origin
    found = (slot >= 0) & (slot < arena_rows) & (within >= 0) & (within < member_rows)
    tl.store(out + token, tl.where(valid & found, slot, -1), mask=inside)
    if CHECK:
        tl.atomic_and(coverage, tl.min(((~valid) | found).to(tl.int32), axis=0))


@triton.jit
def _shift_member_slots_kernel(
    slots,
    displacement,
    count,
    BLOCK: tl.constexpr,
):
    """Advance already-validated attention slots in place by a constant layer offset."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = idx < count
    slot = tl.load(slots + idx, mask=inside, other=-1)
    tl.store(slots + idx, tl.where(slot >= 0, slot + displacement, -1), mask=inside)


class SparseDecode:
    """One packed arena, with per-layer row offsets fixed before graph capture."""

    def __init__(self, manager: MistralLarge4CacheManager) -> None:
        layout = manager.sparse_layout
        if layout is None:
            raise ValueError("Missing ML4 sparse layout")
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("ML4 sparse workspace must be bound before graph capture")
        self.manager = manager
        self.arena, origins = manager.sparse_arena()
        self.origins = origins
        self.order = tuple(layer for group in layout.groups for layer in group)
        self.lease_rows = self.arena.shape[0] // manager.max_batch_size
        self.member_rows = self.lease_rows // len(origins)
        # A single serial Batch owns the arena. Every graph uses the same
        # model buffers, with one persistent allocation across all profiles.
        sizes = scratch_elements(manager.max_batch_size)
        self.storage = torch.empty(sum(sizes), dtype=torch.int32, device=self.arena.device)
        selected, remap, slots, writes, requests, units = self.storage.split(sizes)
        self.selected = selected.view(-1, SELECTION_WIDTH)
        self.remap = remap.view(-1, INDEX_TOPK)
        self.slots = slots.view(-1, INDEX_TOPK)
        self.write_slots = writes
        self.request_indices = torch.arange(
            manager.max_batch_size, device=self.arena.device, dtype=torch.int32, out=requests
        )
        self.units = units
        self.offsets = {
            layer: origins[layer] - origins[group[0]] for group in layout.groups for layer in group
        }
        self.leaders = {layer: group[0] for group in layout.groups for layer in group}
        self.followers = {group[0]: group[1:] for group in layout.groups if len(group) > 1}
        fetch_fn = getattr(manager, "fetch_sparse_indices", None)
        fetch_sig = inspect.signature(fetch_fn) if fetch_fn is not None else None
        self._fetch_accepts_preselected = (
            fetch_sig is not None and "preselected" in fetch_sig.parameters
        )
        self._fetch_accepts_write_out = (
            fetch_sig is not None and "write_out" in fetch_sig.parameters
        )
        self.fetch_stream: torch.cuda.Stream | None = None
        self.write_fork: torch.cuda.Event | None = None
        self.write_ready: torch.cuda.Event | None = None
        self.ready: dict[int, torch.cuda.Event] = {}
        if manager._prefetch_sparse_followers and self.followers:
            self.fetch_stream = torch.cuda.Stream(device=self.arena.device)
            self.fork = torch.cuda.Event()
            self.write_fork = torch.cuda.Event()
            self.write_ready = torch.cuda.Event()
            self.ready = {
                layer: torch.cuda.Event()
                for members in self.followers.values()
                for layer in members
            }


class SparseDecodeStep:
    """Views into one model workspace for an eager step or captured profile."""

    def __init__(
        self,
        cache: SparseDecode,
        state: SparseOffloadState,
        positions: torch.Tensor,
        lengths: torch.Tensor,
        topk: torch.Tensor,
    ) -> None:
        if not state.prepared or state.batch is None or state.history_lengths is None:
            raise RuntimeError("ML4 sparse decode needs published Batch metadata")
        batch = lengths.numel()
        rows, width = topk.shape
        capacity = cache.manager.max_batch_size
        buffers = (
            state.active_request_count,
            state.batch_rows,
            state.history_lengths,
            state.selected_history_units,
            state.write_indices[1],
            state.fetched_indices[1],
        )
        if (
            not 0 < batch <= capacity
            or rows % batch
            or not 1 <= rows // batch <= VERIFY_TOKENS
            or positions.shape != (rows,)
            or positions.dtype not in (torch.int32, torch.int64)
            or positions.stride(0) <= 0
            or positions.device != topk.device
            or lengths.device != topk.device
            or cache.arena.device != topk.device
            or lengths.shape != (batch,)
            or lengths.dtype != torch.int32
            or not lengths.is_contiguous()
            or topk.dtype != torch.int32
            or topk.stride(0) <= 0
            or topk.stride(1) <= 0
            or width != cache.manager._sparse_offload_topk
            or width != INDEX_TOPK
            or state.layers != cache.manager._sparse_offload_descriptors
            or state.active_request_count.shape != (1,)
            or state.batch_rows.shape != (capacity,)
            or state.history_lengths.shape != (capacity,)
            or state.selected_history_units.shape != (capacity, VERIFY_TOKENS * width)
            or state.write_indices[1].shape != (capacity, 1, MAX_INPUT_TOKENS)
            or state.fetched_indices[1].shape != (capacity, 1, VERIFY_TOKENS * width)
            or not topk.is_cuda
            or any(
                buf.dtype != torch.int32 or buf.device != topk.device or not buf.is_contiguous()
                for buf in buffers
            )
        ):
            raise ValueError("Incompatible ML4 sparse verify metadata or Batch geometry")
        self.cache = cache
        self.state = state
        self.positions = positions
        self.lengths = lengths
        self.topk = topk.view(batch, rows // batch, width)
        self.selected = cache.selected[:batch]
        self.remap = cache.remap[:rows].view(batch, rows // batch, width)
        self.request_indices = cache.request_indices[:batch]
        self.units = cache.units[:batch]
        self.write_slots = cache.write_slots[:rows]
        self.slots = cache.slots[:rows]
        self.sched = get_mla_metadata()[0]
        self._resolved: int | None = None
        self._writes: torch.Tensor | None = None
        self._prefetch = cache.fetch_stream if torch.cuda.is_current_stream_capturing() else None
        self._next = 0
        self._prepared: int | None = None
        self._waiting: int | None = None
        self._write_pending: bool = False
        self._write_ready_layer: int | None = None

    def _member_slots(self, slots: torch.Tensor, source: int, member: int) -> None:
        coverage = self.state.coverage
        if coverage is not None:
            coverage.fill_(1)
        block = 256
        _member_slots_kernel[(triton.cdiv(slots.numel(), block),)](
            slots, self.state.active_request_count,
            self.state.batch_rows, self.state.batch_rows.stride(0),
            self.state.history_lengths, self.state.history_lengths.stride(0),
            self.positions, self.positions.stride(0),
            self.lengths, self.topk,
            self.topk.stride(0), self.topk.stride(1), self.topk.stride(2),
            self.cache.origins[source], self.cache.origins[member] - self.cache.origins[source],
            self.cache.arena.shape[0], self.cache.lease_rows, self.cache.member_rows,
            self.cache.manager.max_batch_size,
            slots.numel(), coverage, Q=self.topk.shape[1], K=1 if slots.ndim == 1 else INDEX_TOPK,
            MAX_IN_FLIGHT=MAX_INPUT_TOKENS,
            BLOCK=block, CHECK=coverage is not None,
        )  # fmt: skip
        if coverage is not None:
            torch._assert_async(coverage, offload_kernels.SPARSE_ARENA_COVERAGE_MESSAGE)

    def _prepare_write_slots(self, layer: int) -> None:
        state = self.state
        writes = self.cache.manager.prepare_sparse_write_indices(state, layer)
        column = state.out_slots[layer][state.layers[layer].data_buffer_index]
        self._writes = writes[:, column, :]
        coverage = state.coverage
        if coverage is not None:
            coverage.fill_(1)
        block = 128
        _fused_write_slots_kernel[(triton.cdiv(self.write_slots.numel(), block),)](
            self._writes,
            state.active_request_count,
            state.batch_rows,
            state.batch_rows.stride(0),
            state.history_lengths,
            state.history_lengths.stride(0),
            self.positions,
            self.positions.stride(0),
            self.write_slots,
            *self._writes.stride(),
            self.cache.origins[layer],
            self.cache.arena.shape[0],
            self.cache.lease_rows,
            self.cache.member_rows,
            self.cache.manager.max_batch_size,
            self.write_slots.numel(),
            coverage,
            Q=self.topk.shape[1],
            RESERVED=self._writes.shape[1],
            MAX_IN_FLIGHT=MAX_INPUT_TOKENS,
            BLOCK=block,
            CHECK=coverage is not None,
        )
        if coverage is not None:
            torch._assert_async(coverage, offload_kernels.SPARSE_ARENA_COVERAGE_MESSAGE)

    def _leader_remap_and_validate(self, fetched_col: torch.Tensor, layer: int) -> None:
        state = self.state
        coverage = state.coverage
        if coverage is not None:
            coverage.fill_(1)
        batch, queries, k = self.topk.shape
        block = 256
        _fused_leader_remap_slots_kernel[(batch * queries, triton.cdiv(k, block))](
            fetched_col,
            self._writes,
            state.active_request_count,
            state.batch_rows,
            state.batch_rows.stride(0),
            state.history_lengths,
            state.history_lengths.stride(0),
            self.positions,
            self.positions.stride(0),
            self.lengths,
            self.topk,
            self.topk.stride(0),
            self.topk.stride(1),
            self.topk.stride(2),
            self.remap,
            self.remap.stride(0),
            self.remap.stride(1),
            self.remap.stride(2),
            self.slots,
            *fetched_col.stride(),
            *self._writes.stride(),
            *self.slots.stride(),
            self.cache.origins[layer],
            self.cache.arena.shape[0],
            self.cache.lease_rows,
            self.cache.member_rows,
            self.cache.manager.max_batch_size,
            coverage,
            Q=queries,
            K=k,
            WIDTH=queries * k,
            RESERVED=self._writes.shape[1],
            BLOCK=block,
            CHECK=coverage is not None,
        )
        if coverage is not None:
            torch._assert_async(coverage, offload_kernels.SPARSE_ARENA_COVERAGE_MESSAGE)

    def _shift_follower_slots(self, source: int, member: int) -> None:
        if self.state.coverage is not None:
            self._member_slots(self.slots, source, member)
            return
        displacement = self.cache.origins[member] - self.cache.origins[source]
        if displacement == 0:
            return
        block = 256
        _shift_member_slots_kernel[(triton.cdiv(self.slots.numel(), block),)](
            self.slots,
            displacement,
            self.slots.numel(),
            BLOCK=block,
        )

    def wait_for_write(self, layer: int | None = None, *, consume: bool = False) -> None:
        """Order the current stream after an async group-leader write reservation.

        When ``layer`` is supplied, waits if ``layer`` is the group leader whose async
        write reservation was recorded on ``fetch_stream`` (allowing ``side`` to wait
        even when ``select()`` already ran and consumed ``_write_pending`` on ``main``
        during ``_run_parallel_in_capture``). Pass ``consume=True`` only when joining on
        the main stream inside ``select()``.
        """
        if not self._write_pending and (layer is None or self._write_ready_layer != layer):
            return
        if self.cache.write_ready is None:
            raise RuntimeError("Missing sparse write_ready event")
        self.cache.write_ready.wait()
        if consume:
            self._write_pending = False

    def prepare(self, layer: int, *, async_on_fetch: bool = False) -> None:
        """Reserve write slots for a group leader (synchronously, or asynchronously on fetch_stream)."""
        leader = self.cache.leaders[layer]
        if layer != leader and self._resolved != leader:
            raise RuntimeError("Sparse follower reached before its selection owner")
        if (
            self._waiting is not None
            or self._prepared is not None
            or self._write_pending
            or self._next >= len(self.cache.order)
            or self.cache.order[self._next] != layer
        ):
            raise RuntimeError("Sparse Batch reuse before completing the previous member")
        self._prepared = layer
        self._write_ready_layer = None
        if layer != leader:
            return
        self._resolved = None
        if async_on_fetch and self._prefetch is not None:
            write_fork = self.cache.write_fork
            write_ready = self.cache.write_ready
            if write_fork is None or write_ready is None:
                raise RuntimeError("Missing sparse async write events")
            write_fork.record()
            fork_waited = False
            recorded_ready = False
            try:
                with torch.cuda.stream(self._prefetch):
                    write_fork.wait()
                    fork_waited = True
                    self._prepare_write_slots(layer)
                    write_ready.record()
                    recorded_ready = True
            except BaseException:
                # Join fetch_stream back onto the main stream before re-raising so a
                # failure during capture never leaves an unjoined stream fork.
                if fork_waited:
                    if not recorded_ready:
                        with torch.cuda.stream(self._prefetch):
                            write_ready.record()
                    write_ready.wait()
                self._prepared = None
                self._write_pending = False
                self._write_ready_layer = None
                raise
            self._write_pending = True
            self._write_ready_layer = layer
            return
        self._prepare_write_slots(layer)

    def _fetch(
        self, layer: int, *, preselected: bool = False, write_out: bool = True
    ) -> torch.Tensor:
        kwargs = {}
        if preselected and self.cache._fetch_accepts_preselected:
            kwargs["preselected"] = True
        if not write_out and self.cache._fetch_accepts_write_out:
            kwargs["write_out"] = False
        return self.cache.manager.fetch_sparse_indices(
            self.state, layer, self.selected, self.request_indices, self.units, **kwargs
        )

    def _prefetch_followers(self, leader: int) -> None:
        if self._prefetch is None or leader not in self.cache.followers:
            return
        # The owner has resolved on the main stream. Fork fetch_stream immediately
        # after the leader fetch (before leader remap completes!) so each follower
        # copies its own history cells with write_out=False (skipping dead
        # sparseOutIndexKernel) while main finishes leader remap, attention, and FFN.
        # Because followers pass write_out=False, fetch_stream never mutates
        # state.fetched_indices, eliminating any WAR race with main's leader remap!
        # Rebind state.resolve_stream to fetch_stream across the forked follower
        # fetches because SparseOffloadCacheMixin enforces stream_id == resolve_stream
        # for single-stream callers, whereas here fork/ready events establish the
        # strict causal chain:
        #   main(resolve + leader_copy) -> fork -> fetch_stream(followers, write_out=False)
        #   -> ready[f] -> main(attn_f).
        # If any follower fetch raises mid-group, restore resolve_stream cleanly.
        self.cache.fork.record()
        has_resolve_stream = hasattr(self.state, "resolve_stream")
        prev_resolve_stream = self.state.resolve_stream if has_resolve_stream else None
        fetch_stream_id = self._prefetch.cuda_stream
        recorded_ready: torch.cuda.Event | None = None
        fork_waited = False
        try:
            with torch.cuda.stream(self._prefetch):
                self.cache.fork.wait()
                fork_waited = True
                if has_resolve_stream and prev_resolve_stream is not None:
                    self.state.resolve_stream = fetch_stream_id
                for follower in self.cache.followers[leader]:
                    self._fetch(follower, write_out=False)
                    ready = self.cache.ready[follower]
                    ready.record()
                    recorded_ready = ready
        except BaseException:
            if has_resolve_stream and self.state.resolve_stream == fetch_stream_id:
                self.state.resolve_stream = prev_resolve_stream
            # Join fetch_stream back onto the main stream before re-raising so a
            # mid-group failure during capture never leaves an unjoined fork.
            if fork_waited:
                if recorded_ready is None:
                    with torch.cuda.stream(self._prefetch):
                        self.cache.fork.record()
                    recorded_ready = self.cache.fork
                recorded_ready.wait()
            raise

    def wait_for_fetch(self, layer: int) -> None:
        """Join the member's history copy after its independent in-flight append."""
        if self._prefetch is not None and layer in self.cache.ready:
            if self._waiting != layer:
                raise RuntimeError("Missing sparse follower fetch")
            self.cache.ready[layer].wait()
            self._waiting = None

    def select(self, layer: int) -> torch.Tensor:
        """Fetch each member's own latent data but resolve the group's selection only once."""
        if layer != self._prepared:
            raise RuntimeError("Sparse selection must follow its own write preparation")
        self._prepared = None
        state = self.state
        leader = self.cache.leaders[layer]
        if layer != leader:
            if self._prefetch is None:
                self._fetch(layer, write_out=False)
            else:
                self._waiting = layer
            # The previous attention has consumed these indices. Advance them
            # in place without changing the leader-relative write slots.
            self._shift_follower_slots(self.cache.order[self._next - 1], layer)
            self._next += 1
            return self.slots
        if self._writes is None:
            raise RuntimeError("Missing sparse write reservation")
        fused_select = False
        if (
            self.cache._fetch_accepts_preselected
            and getattr(state, "selected_unit_masks", None) is None
        ):
            fused_select = offload_kernels.merge_and_select_verify_history(
                self.topk,
                self.lengths,
                state.batch_rows,
                state.active_request_count,
                state.history_lengths,
                state.selected_history_units,
                self.units,
                self.remap,
                unit_tokens=1,
            )
        if not fused_select:
            _merge_selection(self.topk, self.lengths, self.selected, self.units, self.remap)
        self.wait_for_write(consume=True)
        fetched = self._fetch(layer, preselected=fused_select, write_out=True)
        column = state.out_slots[layer][state.layers[layer].data_buffer_index]
        # Fork follower C2C copies onto `fetch_stream` right after leader fetch ONLY when
        # the underlying native Batch supports `write_out_indices=False` (guaranteeing
        # follower fetches do not mutate `state.fetched_indices` while main runs leader remap).
        # For older/mock batches without `write_out_indices`, fork after leader remap completes.
        batch_supports_skip_out = False
        if self._prefetch is not None and self.cache._fetch_accepts_write_out:
            cached = (
                getattr(state, "_batch_supports_write_out_indices", None)
                if getattr(state, "_batch_write_out_checked_obj", None) is state.batch
                else None
            )
            if cached is None and state.batch is not None:
                fetch_fn = getattr(state.batch, "fetch_resolved_pages", None)
                if fetch_fn is not None:
                    try:
                        sig = inspect.signature(fetch_fn)
                        cached = "write_out_indices" in sig.parameters or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        )
                    except (TypeError, ValueError):
                        # Nanobind C++ methods lack inspect.signature(); verify docstring mentions
                        # `write_out_indices` so a stale native .so falls back safely to post-remap fork.
                        doc = getattr(fetch_fn, "__doc__", None) or ""
                        cached = "write_out_indices" in doc
            batch_supports_skip_out = bool(cached)
        if batch_supports_skip_out:
            self._prefetch_followers(layer)
        self._leader_remap_and_validate(fetched[:, column, :], layer)
        self._next += 1
        self._resolved = layer
        if not batch_supports_skip_out:
            self._prefetch_followers(layer)
        return self.slots
