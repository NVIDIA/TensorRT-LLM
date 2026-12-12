# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context-step KDA checkpoints for the SM103 DEP target."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import accumulate
from math import gcd

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    PAGE_PRIORITY_DEFAULT,
    PAGE_PRIORITY_MIN,
)
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY,
    AttnLifeCycle,
    _KVCache,
)

KDA_MIDCHUNK_SNAPSHOT_ALIGNMENT = 64


class _CopySite(device_copy.CopySiteEnum):
    METADATA = ("kimi_k31.kda_checkpoint_metadata", device_copy.Direction.H2D)
    CONV = ("kimi_k31.kda_checkpoint_conv", device_copy.Direction.D2D)
    STATE = ("kimi_k31.kda_checkpoint_state", device_copy.Direction.D2D)


def _device_vector(values, dtype, device):
    host = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=prefer_pinned())
    result = torch.empty_like(host, device=device)
    device_copy.copy(_CopySite.METADATA, result, host)
    return result


@dataclass
class _Checkpoint:
    point: int
    offset: int
    slot: int
    # V2 owns one pending page per native handle. Extra points in a step
    # borrow a page from the same pool until the request can commit it.
    owner: _KVCache


class KdaMidchunkCacheMixin:
    """Reserve indexed SSM pages for the forward, then publish them in prefix order."""

    _midchunk_enabled = False
    _priority_stride = 0

    def _context_priority_callback(self, req):
        if not self._midchunk_enabled or req.is_dummy:
            return super()._context_priority_callback(req)
        end_block = (
            max(req.expect_snapshot_points, default=req.prompt_len) - 1
        ) // self.tokens_per_block

        # A priority below the cold-tier threshold drops the page on eviction,
        # even with free host slots. End states retain their normal priority.
        floor = self.kv_cache_config.cold_tier_offload_min_priority
        if floor is None:
            floor = DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY
        intermediate = min(PAGE_PRIORITY_DEFAULT - 1, max(PAGE_PRIORITY_MIN, floor))

        state_cfg = self.kv_cache_config.mamba_state_config
        interval = state_cfg.periodic_snapshot_interval
        if self._priority_stride:
            # Keep every snapshot available for reuse. Under eviction pressure,
            # retain a coarser periodic grid alongside the conversation endpoints.
            interval = (interval or 0) * self._priority_stride
            intermediate = PAGE_PRIORITY_DEFAULT - 1
        from_start = frozenset(state_cfg.additional_snapshot_offsets_from_start or ())

        def priority(ordinal, life_cycle):
            if ordinal != end_block and not isinstance(life_cycle, AttnLifeCycle):
                tok_pos = (ordinal + 1) * self.tokens_per_block
                if (interval and tok_pos % interval == 0) or (tok_pos in from_start):
                    return PAGE_PRIORITY_DEFAULT
                return intermediate
            return PAGE_PRIORITY_DEFAULT

        return priority

    @staticmethod
    def _restore_snapshot_points(req):
        hidden = getattr(req, "py_kda_internal_points", None)
        if hidden:
            req.expect_snapshot_points = sorted(set(req.expect_snapshot_points).union(hidden))
            req.py_kda_internal_points = None

    def prepare_context_cache(self, req, reuse_limit=None):
        if self._midchunk_enabled:
            self._restore_snapshot_points(req)
        reused = super().prepare_context_cache(req, reuse_limit)
        if not self._midchunk_enabled or reused is None or req.is_dummy_request:
            return reused

        # The scheduler can pass one aligned point. The model consumes any
        # other interior points itself, including partial-block endpoints.
        start = reused if req.is_first_context_chunk else req.context_current_position
        points = req.expect_snapshot_points
        interior = [p for p in points if start < p < req.prompt_len]
        first = next(
            (p for p in interior if (p - start) % KDA_MIDCHUNK_SNAPSHOT_ALIGNMENT == 0), None
        )
        req.py_midchunk_snapshot_alignment = KDA_MIDCHUNK_SNAPSHOT_ALIGNMENT
        req.py_midchunk_pass_point = first
        if interior and (len(interior) > 1 or first is None):
            req.py_kda_internal_points = interior
            req.expect_snapshot_points = [
                p for p in points if p <= start or p >= req.prompt_len or p == first
            ]
        return reused

    def prepare_expect_snapshot_points(self, requests):
        if self._midchunk_enabled:
            for req in requests:
                req.py_kda_internal_points = None
        super().prepare_expect_snapshot_points(requests)

    def prepare_resources(self, scheduled_batch):
        super().prepare_resources(scheduled_batch)
        if not self._midchunk_enabled:
            return
        for req in scheduled_batch.context_requests:
            self._restore_snapshot_points(req)
            self._release_checkpoints(req.py_request_id)
            if req.is_dummy_request:
                continue
            cache = self.kv_cache_map[req.py_request_id]
            start = req.context_current_position
            checkpoints = []
            for point in req.expect_snapshot_points:
                if not start < point < start + req.context_chunk_size:
                    continue
                owner = cache
                if checkpoints:
                    owner = self.impl.create_kv_cache(locality_domain_id=cache.locality_domain_id)
                    if not owner.resume(self._stream.cuda_stream):
                        owner.close()
                        break
                slot = owner.acquire_ssm_snapshot_slot()
                if slot is None:
                    if owner is not cache:
                        owner.close()
                    break
                checkpoints.append(_Checkpoint(point, point - start, slot, owner))
                self._kda_checkpoints[req.py_request_id] = checkpoints

    def get_kda_midchunk_snapshots(self, request_ids):
        """Return (batch row, destination page, token offset) for the KDA layers."""
        snapshots = []
        if self._midchunk_enabled and self._kda_checkpoints:
            for i, rid in enumerate(request_ids):
                for checkpoint in self._kda_checkpoints.get(rid, ()):
                    snapshots.append((i, checkpoint.slot, checkpoint.offset))
                    self._kda_fetched.add(rid)
        return snapshots

    def _release_checkpoints(self, rid):
        self._kda_fetched.discard(rid)
        points = self._kda_checkpoints.pop(rid, ())
        for i, checkpoint in enumerate(points):
            if i:
                checkpoint.owner.close()
            elif checkpoint.owner.pending_ssm_snapshot_slot == checkpoint.slot:
                checkpoint.owner.release_ssm_snapshot_slot()

    def _commit_checkpoints(self, req):
        rid = req.py_request_id
        cache = self.kv_cache_map.get(rid)
        pending_copy = None
        try:
            if (
                rid not in self._kda_fetched
                or cache is not self._kda_checkpoints[rid][0].owner
                or not cache.is_active
            ):
                return
            for checkpoint in self._kda_checkpoints[rid]:
                if checkpoint.owner.pending_ssm_snapshot_slot != checkpoint.slot:
                    break
                if checkpoint.point > req.context_current_position:
                    break
                if checkpoint.point <= cache.num_committed_tokens:
                    if checkpoint.owner is cache:
                        cache.release_ssm_snapshot_slot()
                    continue
                if checkpoint.owner is not cache:
                    slot = cache.acquire_ssm_snapshot_slot()
                    if slot is None:
                        break
                    pending_copy = slot
                    for pool in (*self.all_ssm_states, *self.all_conv_states):
                        device_copy.copy(_CopySite.STATE, pool[slot], pool[checkpoint.slot])
                self._advance_history(req, cache, checkpoint.point)
                tokens = self._augment_tokens_for_block_reuse(
                    self._reuse_token_source(req),
                    req,
                    start=cache.num_committed_tokens,
                    end=checkpoint.point,
                )
                cache.commit(tokens, ssm_from_pending=True)
                pending_copy = None
                self._count_snapshot_commit(req, checkpoint.point)
        finally:
            if pending_copy is not None and cache.pending_ssm_snapshot_slot == pending_copy:
                cache.release_ssm_snapshot_slot()
            self._release_checkpoints(rid)

    def update_context_resources(self, scheduled_batch):
        if self._midchunk_enabled and self._kda_checkpoints:
            for req in scheduled_batch.context_requests:
                if req.py_request_id in self._kda_checkpoints:
                    self._commit_checkpoints(req)
        super().update_context_resources(scheduled_batch)

    def free_resources(self, request, pin_on_release=False):
        if self._midchunk_enabled:
            self._restore_snapshot_points(request)
            self._release_checkpoints(request.py_request_id)
        super().free_resources(request, pin_on_release)

    def _shutdown_caches(self):
        if self._midchunk_enabled:
            for rid in list(self._kda_checkpoints):
                self._release_checkpoints(rid)
        super()._shutdown_caches()


@dataclass
class KdaCheckpointPlan:
    """One host plan shared by all KDA layers. The BT16 kernel writes indexed pool slots."""

    intervals: list[tuple[int, int, int, int]]
    stride: int
    cu_checkpoints: torch.Tensor | None
    rows: torch.Tensor | None
    tile_slots: list[int]
    initial_rows: list[tuple[int, int]]
    shared_rows: list[tuple[int, int]]
    tails: list[tuple[int, int, torch.Tensor, torch.Tensor]]

    _physical_rows: dict[int, torch.Tensor] = field(default_factory=dict)

    @classmethod
    def build(cls, snapshots, lengths, device):
        if not snapshots:
            return None
        starts = list(accumulate(lengths, initial=0))
        # BT16 exports the state at a tile end. For an off-grid snapshot its
        # pool row starts there and advances only through the last 1..15 tokens.
        # Several requested points in one tile share its starting state.
        tile_rows = {}
        initial_rows, shared_rows, intervals, tails = [], [], [], []
        stride = 0
        for seq, slot, offset in snapshots:
            assert 0 < offset < lengths[seq]
            tile = offset // 16 * 16
            start = starts[seq]
            intervals.append((seq, slot, start, start + offset))
            if tile == 0:
                initial_rows.append((seq, slot))
            elif (seq, tile) in tile_rows:
                shared_rows.append((tile_rows[seq, tile], slot))
            else:
                tile_rows[seq, tile] = slot
                stride = gcd(stride, tile)
            if offset != tile:
                tails.append((start + tile, start + offset, slot))

        cu_device = rows_device = None
        if stride:
            cu = list(accumulate((length // stride for length in lengths), initial=0))
            rows = [-1] * cu[-1]
            for (seq, tile), slot in tile_rows.items():
                rows[cu[seq] + tile // stride - 1] = slot
            cu_device = _device_vector(cu, torch.int64, device)
            rows_device = _device_vector(rows, torch.int32, device)
        tail_plan = []
        if tails:
            slots = _device_vector([slot for _, _, slot in tails], torch.int32, device)
            cu_tail = _device_vector(
                [n for lo, hi, _ in tails for n in (0, hi - lo)], torch.int64, device
            ).view(-1, 2)
            tail_plan = [
                (lo, hi, slots[i : i + 1], cu_tail[i]) for i, (lo, hi, _) in enumerate(tails)
            ]
        return cls(
            intervals,
            stride,
            cu_device,
            rows_device,
            list(tile_rows.values()),
            initial_rows,
            shared_rows,
            tail_plan,
        )

    def store_conv(self, packed, pool, live_slots, has_initial):
        width, channels = pool.shape[-1], pool.shape[1]
        for seq, slot, start, end in self.intervals:
            window = packed[max(start, end - width) : end, :channels].T
            if end - start < width:
                previous = pool.index_select(0, live_slots[seq : seq + 1])[0, :, end - start :]
                previous = torch.where(has_initial[seq], previous, 0)
                window = torch.cat((previous, window), dim=-1)
            device_copy.copy(_CopySite.CONV, pool[slot], window)

    def prefill(
        self,
        q,
        k,
        v,
        g,
        beta,
        pool,
        slots,
        cu,
        a_log,
        bias,
        scale,
        bound,
        mode,
        max_len,
        order,
        chunks,
    ):
        from .kda_prefill import kda_prefill

        for seq, slot in self.initial_rows:
            device_copy.copy(
                _CopySite.STATE, pool[slot], pool.index_select(0, slots[seq : seq + 1])[0]
            )

        if self.stride:
            out = self._prefill_tiles(
                q, k, v, g, beta, pool, slots, cu, a_log, bias, scale, bound, order, chunks
            )
        else:
            out = kda_prefill(
                q,
                k,
                v,
                g,
                beta,
                pool,
                slots,
                cu,
                a_log,
                bias,
                scale,
                bound,
                mode,
                max_len,
                order,
                chunks,
            )
        for src, dst in self.shared_rows:
            device_copy.copy(_CopySite.STATE, pool[dst], pool[src])
        if self.tails:
            # A partial tile uses the same accumulation order as the packed batch.
            sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
            tail_mode = "engine" if 2 * slots.numel() * q.shape[2] > sm_count else mode
            for lo, hi, target, starts in self.tails:
                kda_prefill(
                    q[:, lo:hi],
                    k[:, lo:hi],
                    v[:, lo:hi],
                    g[:, lo:hi],
                    beta[:, lo:hi],
                    pool,
                    target,
                    starts,
                    a_log,
                    bias,
                    scale,
                    bound,
                    tail_mode,
                    hi - lo,
                )
        return out

    def _prefill_tiles(
        self, q, k, v, g, beta, pool, slots, cu, a_log, bias, scale, bound, order, chunks
    ):
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.rubin_kda_prefill_ops import (
            kda_prefill as checkpoint_prefill,
        )

        # BT16 accepts strided live rows but its checkpoint tensor is compact.
        # V2 can interleave several layers at the same page index.
        row_size = pool[0].numel()
        pitch, padding = divmod(pool.stride(0), row_size)
        if padding:
            checkpoint_pool = pool.new_empty((len(self.tile_slots), *pool.shape[1:]))
            pitch = 0
        else:
            checkpoint_pool = pool.as_strided(
                ((len(pool) - 1) * pitch + 1, *pool.shape[1:]),
                (row_size, *pool.stride()[1:]),
            )
        indices = self.rows
        if pitch != 1:
            if pitch not in self._physical_rows:
                if pitch:
                    self._physical_rows[pitch] = indices * pitch
                else:
                    self._physical_rows[pitch] = torch.where(
                        indices < 0, -1, (indices >= 0).cumsum(0, dtype=torch.int32) - 1
                    )
            indices = self._physical_rows[pitch]
        out = checkpoint_prefill(
            q,
            k,
            v,
            g,
            beta,
            pool,
            slots,
            cu,
            a_log,
            bias,
            scale,
            bound,
            order,
            chunks,
            checkpoint_cu_starts=self.cu_checkpoints,
            checkpoint_state_indices=indices,
            checkpoint_pool=checkpoint_pool,
            checkpoint_interval=self.stride,
        )
        if padding:
            for i, slot in enumerate(self.tile_slots):
                device_copy.copy(_CopySite.STATE, pool[slot], checkpoint_pool[i])
        return out
