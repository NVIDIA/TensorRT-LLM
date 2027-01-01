# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context-step KDA checkpoints for the SM103 DEP target."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import accumulate
from math import gcd

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.conversation_activity import request_conversation_key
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

from .unified_draft_cache import _is_fixed_bt16_checkpoint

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
    _kda_prefill_reuse_alignment = 1
    _kda_short_prefill_rows = 0

    def _context_priority_callback(self, req):
        if not self._midchunk_enabled or req.is_dummy:
            return super()._context_priority_callback(req)

        def _all_snapshot_points():
            hidden = getattr(req, "py_kda_internal_points", None)
            if hidden:
                return (*req.expect_snapshot_points, *hidden)
            return req.expect_snapshot_points

        points = _all_snapshot_points()
        end_block = (max(points, default=req.prompt_len) - 1) // self.tokens_per_block

        # A priority below the cold-tier threshold drops the page on eviction,
        # even with free host slots. End states retain their normal priority.
        floor = self.kv_cache_config.cold_tier_offload_min_priority
        if floor is None:
            floor = DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY
        intermediate = min(PAGE_PRIORITY_DEFAULT - 1, max(PAGE_PRIORITY_MIN, floor))

        state_cfg = self.kv_cache_config.mamba_state_config
        base_interval = state_cfg.periodic_snapshot_interval or 0
        interval = base_interval
        endpoint_priority = PAGE_PRIORITY_DEFAULT
        branch_priority = intermediate
        from_start = frozenset(state_cfg.additional_snapshot_offsets_from_start or ())
        from_end_offsets = tuple(state_cfg.additional_snapshot_offsets_from_end or ())

        # When BT16 reuse alignment adds a preceding full-block fallback snapshot
        # at `(prompt_len // block_align) * block_align`, its block ordinal is
        # `end_block - 1`. Give `fallback_block` endpoint priority so L0->L1/L2
        # offloading preserves the reusable BT16 checkpoint, and drop the unreusable
        # unaligned `end_block` SSM page (`PAGE_PRIORITY_MIN`, below
        # `cold_tier_offload_min_priority`) when no usable interior checkpoint shares
        # `end_block` so it does not double L1/L2 SSM churn.
        fallback_block = (
            end_block - 1
            if self._kda_prefill_reuse_alignment > 1
            and req.prompt_len % self._kda_prefill_reuse_alignment != 0
            and end_block > 0
            else end_block
        )
        terminal = req.prompt_len
        drop_terminal = (
            self.tokens_per_block == 64
            and self._kda_prefill_reuse_alignment == 16
            and fallback_block != end_block
            and getattr(req, "is_context_only_request", False)
            and terminal in points
            and terminal - terminal % self.tokens_per_block in points
            and floor > PAGE_PRIORITY_MIN
            and all(p == terminal or (p - 1) // self.tokens_per_block != end_block for p in points)
        )

        block_size = self.tokens_per_block
        align = max(1, self._kda_prefill_reuse_alignment)
        from_end_blocks = frozenset(
            ((terminal - off) - (terminal - off) % align - 1) // block_size
            for off in from_end_offsets
            if off > 0 and terminal - off > 0
        )
        priority_stride = self._priority_stride
        if priority_stride:
            # Separate SSM priorities so stale periodic checkpoints never evict live
            # conversation endpoints or explicit branch snapshots, keep the first
            # periodic anchor for subagent prefixes, and keep non-endpoint from_end /
            # higher odd periodic snapshots hot in L0 without churning L1/L2 slots.
            interval = base_interval * priority_stride
            endpoint_priority = min(100, PAGE_PRIORITY_DEFAULT + 20)
            branch_priority = min(100, PAGE_PRIORITY_DEFAULT + 10)
            intermediate = (
                max(PAGE_PRIORITY_MIN, floor - 1)
                if floor > PAGE_PRIORITY_MIN
                else PAGE_PRIORITY_MIN
            )

        def _ssm_priority(ordinal: int, snap_points=None) -> int:
            if drop_terminal and ordinal == end_block:
                return PAGE_PRIORITY_MIN
            if ordinal in (end_block, fallback_block):
                return endpoint_priority
            tok_pos = (ordinal + 1) * block_size
            if (interval and tok_pos % interval == 0) or (tok_pos in from_start):
                return PAGE_PRIORITY_DEFAULT
            if priority_stride:
                if base_interval and tok_pos == base_interval and terminal < interval:
                    return PAGE_PRIORITY_DEFAULT
                all_pts = _all_snapshot_points() if snap_points is None else snap_points
                if (
                    ordinal not in from_end_blocks
                    and not (base_interval and tok_pos % base_interval == 0)
                    and any((p - 1) // block_size == ordinal for p in all_pts)
                ):
                    return branch_priority
            return intermediate

        def priority(ordinal, life_cycle):
            if not isinstance(life_cycle, AttnLifeCycle):
                return _ssm_priority(ordinal)
            window_size = getattr(life_cycle, "window_size", None)
            if priority_stride and window_size is not None:
                # Align sliding-window draft block priorities with the SSM checkpoints
                # whose window covers `ordinal`, reading both `expect_snapshot_points`
                # and `py_kda_internal_points` because `prepare_context_cache` moves
                # interior points before `resize_context` freezes draft page priorities.
                win_blocks = (window_size + block_size - 1) // block_size
                all_pts = _all_snapshot_points()
                best = intermediate
                for p in all_pts:
                    cp_block = (p - 1) // block_size
                    if cp_block - win_blocks <= ordinal <= cp_block:
                        p_prio = _ssm_priority(cp_block, all_pts)
                        if p_prio > best:
                            best = p_prio
                return best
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

    def _snapshot_alignment_block(self):
        if self._midchunk_enabled and self._kda_prefill_reuse_alignment > 1:
            return self._kda_prefill_reuse_alignment
        return super()._snapshot_alignment_block()

    def _align_snapshot_points(self, request):
        super()._align_snapshot_points(request)
        alignment = self._kda_prefill_reuse_alignment
        if self._midchunk_enabled and alignment > 1:
            # Keep the exact terminal point for an extended turn, AND when the terminal
            # prompt_len is not aligned to `alignment`, also add the preceding full-block
            # boundary (`(prompt_len // block_align) * block_align`, where `block_align`
            # is `lcm(tokens_per_block, alignment)` = 64). Using the full-block boundary
            # ensures the mid-chunk checkpoint lives in the PREVIOUS radix-tree block from
            # the terminal partial block, so the terminal commit never overwrites it —
            # allowing every returning turn to resume within 0..63 tokens instead of
            # falling back to from_end=1024 or periodic=16384!
            block_align = max(alignment, getattr(self, "tokens_per_block", alignment))
            points = set()
            for point in request.expect_snapshot_points:
                if point == request.prompt_len:
                    points.add(point)
                    if point % alignment:
                        floor_pt = (point // block_align) * block_align
                        if floor_pt > 0:
                            points.add(floor_pt)
                else:
                    points.add(point - point % alignment)
            request.expect_snapshot_points = sorted(points - {0})

    def _is_new_terminal_block(self, req, kv_cache, depth: int) -> bool:
        """Whether the latest retained turn exposed its preceding complete block at this match."""
        manager = self.conversation_manager
        if manager is None:
            return False
        key = request_conversation_key(req)
        if key is None:
            return False
        state = manager._conversation_states.get(key)
        if (
            state is None
            or state.current_request_id != req.py_request_id
            or not state.retained_turns
            or state.prefix_length != depth
            or state.prefix_hash is None
        ):
            return False
        turn = state.retained_turns[-1]
        terminal = turn.num_committed_tokens
        block = self.tokens_per_block
        align = self._kda_prefill_reuse_alignment
        if (
            terminal % align == 0
            or terminal - terminal % block != depth
            or terminal - terminal % align == depth
        ):
            return False
        scope = kv_cache.reuse_scope
        if turn.reuse_scope != scope:
            return False
        config = self.kv_cache_config.mamba_state_config
        interval = config.periodic_snapshot_interval
        if interval and (-depth) % interval < align:
            return False
        if any(
            point // align * align == depth
            for point in config.additional_snapshot_offsets_from_start or ()
        ):
            return False
        end_offsets = config.additional_snapshot_offsets_from_end or ()
        matched_key = kv_cache._get_committed_prefix_key(depth)
        if matched_key != state.prefix_hash:
            return False
        for saved in state.retained_turns:
            if saved.reuse_scope != scope:
                continue
            end = saved.num_committed_tokens
            if end // align * align == depth or any(
                end - offset > 0 and (end - offset) // align * align == depth
                for offset in end_offsets
            ):
                # Only exempt an older turn whose prefix key matches at `depth`
                # (stored on `_CompositeDropHandle.bt16_prefix_keys`, lifetime-bound to the
                # turn with zero id() reuse risk; fallback to conservative exemption for
                # test doubles / managers without `bt16_prefix_keys`).
                saved_keys = getattr(getattr(saved, "drop_handle", None), "bt16_prefix_keys", None)
                if saved_keys is None or saved_keys.get(depth) == matched_key:
                    return False
        return True

    def _mixed_precision_reuse_limit(self, req, kv_cache, back_off=0):
        limit = super()._mixed_precision_reuse_limit(req, kv_cache, back_off)
        alignment = self._kda_prefill_reuse_alignment
        if self._midchunk_enabled and alignment > 1 and not req.is_disagg_generation_init_state:
            depth = kv_cache.num_committed_tokens
            if (
                self._kda_short_prefill_rows
                and req.prompt_len > self.max_num_tokens
                and 0 < req.prompt_len - depth <= self._kda_short_prefill_rows
                and depth > 0
                and self._is_new_terminal_block(req, kv_cache, depth)
            ):
                # Let this short continuation reuse the previous native checkpoint. The newly
                # exposed terminal block stays available to longer continuations.
                limit = depth - 1 if limit is None else min(limit, depth - 1)
            if depth % alignment:
                aligned = depth - depth % alignment
                return aligned if limit is None else min(limit, aligned)
        return limit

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
            if start % self._kda_prefill_reuse_alignment:
                # A partial first tile changes the recurrence grouping throughout this chunk.
                # No absolute tile boundary in it can be used as a phase-preserving restart.
                end = start + req.context_chunk_size
                req.expect_snapshot_points = [
                    point for point in req.expect_snapshot_points if not start < point <= end
                ]
                continue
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

    def try_commit_blocks(self, request, kv_cache=None):
        if (
            self._midchunk_enabled
            and not getattr(self, "is_draft", False)
            and getattr(self, "enable_block_reuse", False)
            and not request.is_dummy_request
            and getattr(getattr(self, "mapping", None), "pp_size", 1) > 1
            and self.tokens_per_block == 64
            and self._kda_prefill_reuse_alignment == 16
            and not self._kda_short_prefill_rows
            and getattr(request, "is_context_only_request", False)
            and getattr(self, "conversation_manager", None) is not None
            and request.context_remaining_length == 0
            and request.prompt_len > self.tokens_per_block
            and request.prompt_len % self._kda_prefill_reuse_alignment != 0
        ):
            cache = (
                kv_cache if kv_cache is not None else self.kv_cache_map.get(request.py_request_id)
            )
            terminal = request.prompt_len
            fallback = terminal - terminal % self.tokens_per_block
            end_block = (terminal - 1) // self.tokens_per_block
            hidden = getattr(request, "py_kda_internal_points", None)
            points = (
                (*request.expect_snapshot_points, *hidden)
                if hidden
                else request.expect_snapshot_points
            )
            state_cfg = getattr(self.kv_cache_config, "mamba_state_config", None)
            periodic = int(state_cfg.periodic_snapshot_interval or 0) if state_cfg else 0
            from_start = (
                frozenset(state_cfg.additional_snapshot_offsets_from_start or ())
                if state_cfg
                else frozenset()
            )
            if (
                cache is not None
                and cache.num_committed_tokens == fallback
                and not _is_fixed_bt16_checkpoint(fallback, periodic, from_start)
                and all(
                    p == terminal or (p - 1) // self.tokens_per_block != end_block for p in points
                )
            ):
                # The non-fixed fallback full-block checkpoint is already committed; stop
                # committing here so the unreusable unaligned terminal partial block is never
                # inserted into the radix tree and `plan_committed_block_drop()` targets
                # `fallback` directly (fixed periodic/from_start anchors still commit the
                # terminal so `save_drop_plan` never drops a shared fixed checkpoint).
                self._mark_context_position_as_history(request, cache)
                cache.stop_committing()
                return
        return super().try_commit_blocks(request, kv_cache)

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

    @staticmethod
    def prewarm(device: torch.device, lower_bound: float) -> None:
        """Prepare indexed BT16 and the two tail modes before the first interior checkpoint."""
        from tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_custom_ops import (
            _compile_prefill as compile_tail,
        )

        from ...kernels.ssm.rubin_kda_prefill_ops import _compile_prefill

        _compile_prefill(device, torch.float32, lower_bound, indexed_checkpoints=True)
        for mode in ("auto", "engine"):
            compile_tail(device, torch.float32, lower_bound, mode)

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
