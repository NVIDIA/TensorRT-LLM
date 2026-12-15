# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split long context chunks over the attention-DP ranks of a context worker (``RuntimeHooks.ctx_split_prefill``).

Under attention DP the ranks of a context worker step in lockstep, so a rank holding one long prompt's chunk sets every
step's time while the others idle. With a model's ``CtxSplitPrefillPolicy``, the ranks that are light this step
compute slices of such chunks (``ctx_split_plan``): every rank holds a copy of the request (the owner its own request,
the others a copy made from the same queue item), each computes its slice's rows as an ordinary context chunk of its
copy, and after each layer writes its caches the model gathers the slices' pages so every copy holds the whole chunk
before attention reads it (``CtxSplitExchange``). The owner computes the tail slice, so it samples the next token as
before; its scheduler, KV allocation, transfer and reuse see the request unchanged.

Per step, inside ``PyExecutor._forward_step`` (every rank runs it in lockstep):
  1. one int64 all-gather of each rank's load, helper flag, KV room, registered requests and candidate
     (``ctx_split_plan.pack_row``);
  2. every rank runs ``ctx_split_plan.decide_many`` on the same rows;
  3. the ranks without a split request create or grow their copy's cache to the chunk's end, a copy with a slice
     takes a sequence slot for this forward, and every rank has the model prepare the step's page moves; a second
     all-gather agrees that every rank is ready, else the step runs unsplit;
  4. the copies' slices are put first in the batch's context requests and each owner's chunk is narrowed to its tail
     slice; the owners' earlier pages the others lack are copied to them; the forward runs with the exchange armed;
  5. afterwards the batch, the owners' cursors, the sequence slots and the logits are as without the split.

A rank takes slices of other ranks' requests only when its row carries the helper flag: its batch plus
``max_requests`` copies fits the engine's batch size, it has more free sequence slots than that, and no context request
in its batch returns context logits (a batch that does neither helps nor splits).

Up to ``max_requests`` requests are registered at once. A request's copies are freed when its prompt ends, when its
owner stops announcing it, when an unsplit chunk leaves them more than ``max_sync_tokens`` behind, or when its next
split would take some rank's copies past ``max_copy_gib``. Copy pages come from the rank's own KV pool, outside the
scheduler's page budget. With ``kv_pressure`` each rank also reports its room: the pages copies may still take before
one of its GPU pool groups passes the policy's utilization ceiling. Copies then never grow past a rank's room, and a
rank whose own requests take it past that ceiling frees every copy it holds at its next step. Copies are freed only
inside the forward step, so without it a rank whose last pages hold copies may be unable to schedule.

Candidates: a context chunk of at least ``2 * min_slice`` tokens of a request with at least ``min_tokens`` prompt
tokens left to compute and at most ``max_sync_tokens`` earlier positions (the owner sends them to the copies once,
before the first split forward), no LoRA, multimodal data, context logits, child requests or beam search.

Numerics: a split chunk computes each row with the same kernels and the same cache contents; the GEMM and MoE launches
see different row counts per rank, as any change of batch composition does.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import OutOfPagesError

from . import ctx_split_plan as plan
from .runtime_hooks import CtxSplitExchange, CtxSplitPageMove, CtxSplitPrefillPolicy

_LOG = "[ctx split prefill]"
# Requests a rank could not copy are remembered (never candidates again) up to this many.
_REFUSED_CAP = 64
# Stats are logged at these split steps and every _STATS_EVERY after.
_STATS_AT = (10, 100)
_STATS_EVERY = 1000


@dataclass
class _Split:
    """One request's split in this step, as this rank sees it."""

    decision: plan.Decision
    owner_request: Any = None  # owner only
    saved: Optional[tuple] = None  # owner's (position, chunk) before narrowing
    shadow: Any = None  # this rank's copy, put in the batch (a helper with a slice)
    seated: Optional[int] = (
        None  # the request id this rank's copy holds a sequence slot under for this forward
    )


@dataclass
class CtxSplitStep:
    """An armed split step, from ``begin_step`` to ``end_step``."""

    splits: List[_Split]
    prepared: object = None
    inserted: int = 0  # copies put at the front of the batch's context requests


@dataclass
class CtxSplitStats:
    steps_split: int = 0
    steps_multi: int = 0  # split steps with more than one request split
    tokens_split: int = 0  # chunk tokens computed by ranks other than their owner
    slices_run: int = 0  # slices this rank computed for another rank's request
    copy_pages_peak: int = 0
    room_min: int = plan.NO_ROOM_LIMIT  # the least room this rank reported
    steps_past_ceiling: int = 0  # steps this rank reported negative room
    copies_freed_past_ceiling: int = 0


class CtxSplitPrefill:
    """Executor-side half of the split: announcements, decisions, copies and the batch edits around the forward.

    ``dist`` provides ``tp_allgather_int64``. ``kv_cache_manager`` provides ``create_split_copy_cache``,
    ``free_split_copy_cache``, ``split_cache_holds`` and (with a ceiling) ``split_copy_headroom``. ``slot_manager``
    is the sequence-slot ``SlotManager`` (None: copies take no slot). ``make_copy(item)`` builds this rank's request
    copy from a queue item routed to another rank.
    """

    def __init__(
        self,
        *,
        rank: int,
        world: int,
        dist: Any,
        kv_cache_manager: Any,
        exchange: CtxSplitExchange,
        policy: CtxSplitPrefillPolicy,
        budget: int,
        page: int,
        batch_cap: int,
        slot_manager: Any,
        make_copy: Callable[[Any], Any],
        page_bytes: int,
        kv_ceiling: Optional[float],
    ):
        self.rank = int(rank)
        self.world = int(world)
        self._dist = dist
        self._mgr = kv_cache_manager
        self._exchange = exchange
        self.budget = int(budget)
        self.page = int(page)
        self.batch_cap = int(batch_cap)
        self._slots = slot_manager
        self._make_copy = make_copy
        self.min_tokens = int(policy.min_tokens)
        self.max_sync = int(policy.max_sync_tokens)
        self.min_slice = int(policy.min_slice)
        self.max_requests = max(1, int(policy.max_requests))
        self.stash_cap = int(policy.stash)
        self.page_bytes = int(page_bytes)
        self.max_copy_pages: Optional[int] = None
        if policy.max_copy_gib > 0 and self.page_bytes > 0:
            self.max_copy_pages = int(policy.max_copy_gib * (1 << 30)) // self.page_bytes
        self.kv_ceiling = kv_ceiling
        self._stash: "OrderedDict[int, Any]" = OrderedDict()
        self._refused: "OrderedDict[int, None]" = OrderedDict()
        self._regs: Dict[int, plan.Registration] = {}  # every rank: the registered requests
        self._own: Dict[int, Any] = {}  # owner: its registered requests
        self._copies: Dict[int, Any] = {}  # others: this rank's copies of them
        self._copy_pages: Dict[int, int] = {}  # this rank's copies: KV pages each holds
        self._warned_room = False
        self.stats = CtxSplitStats()

    # ------------------------------------------------------------------ setup

    @staticmethod
    def create(executor: Any, policy: CtxSplitPrefillPolicy) -> Optional["CtxSplitPrefill"]:
        """The split for ``executor`` after its warmup, or None (with a warning) where it cannot run. The checks are
        configuration only, identical on every rank."""
        from .llm_request import executor_request_to_llm_request
        from .resource_manager import ResourceManagerType

        dist = executor.dist
        mgr = executor.kv_cache_manager
        reason = None
        if not executor.enable_attention_dp or int(dist.tp_size) < 2:
            reason = "needs attention DP over two or more ranks"
        elif int(dist.pp_size) != 1 or int(getattr(dist, "cp_size", 1)) != 1:
            reason = "needs pipeline and context parallel size 1"
        elif not executor.disable_overlap_scheduler:
            reason = "needs the non-overlap executor loop (disable_overlap_scheduler)"
        elif executor.drafter is not None or executor.draft_model_engine is not None:
            reason = "speculative decoding is not supported"
        elif executor.enable_kv_pool_rebalance:
            # a rebalance suspends the active requests only and moves pages under the copies
            reason = "KV pool rebalance is not supported"
        elif executor._enable_remote_tail_adp:
            # a phase-idle batch of remote-tail attention DP cannot carry an inserted copy
            reason = "remote-tail attention DP is not supported"
        elif getattr(executor.model_engine, "enable_in_graph_sampling", False):
            # the forward samples its logits rows before the copies' rows are dropped
            reason = "in-graph sampling is not supported"
        elif executor.request_broadcaster.prompts_to_owners:
            # no rank holds another rank's prompt to copy
            reason = "the request broadcast sends each prompt to its owning rank only"
        elif mgr is None or not hasattr(mgr, "create_split_copy_cache"):
            reason = "needs the KV cache manager V2"
        elif int(getattr(mgr, "num_locality_domains", 1)) > 1:
            reason = "KV cache locality domains are not supported"
        kv_ceiling = None
        if reason is None and policy.kv_pressure:
            kv_config = executor.llm_args.kv_cache_config
            ceiling = policy.kv_pressure_util
            if ceiling is None:
                ceiling = float(kv_config.max_util_for_resume) - 0.03
            if not 0.0 < ceiling < 1.0:
                reason = f"the copies' KV ceiling {ceiling} is outside (0, 1)"
            else:
                kv_ceiling = float(ceiling)
        page_bytes = 0
        if reason is None:
            try:
                page_bytes = int(policy.exchange.setup(mgr, dist.mapping))
            except ValueError as e:
                reason = str(e)
        if reason is not None:
            logger.warning(f"{_LOG} off on rank {dist.rank}: {reason}")
            return None
        if kv_ceiling is not None:
            # read once here so a cache that cannot report its pools fails at startup, not mid-run
            mgr.split_copy_headroom(kv_ceiling)
        seq_slots = executor.resource_manager.resource_managers.get(
            ResourceManagerType.SEQ_SLOT_MANAGER
        )
        exclude_last = executor._should_exclude_last_generation_logits()

        def make_copy(item):
            return executor_request_to_llm_request(item.id, item.request, None, exclude_last)

        ctl = CtxSplitPrefill(
            rank=int(dist.tp_rank),
            world=int(dist.tp_size),
            dist=dist,
            kv_cache_manager=mgr,
            exchange=policy.exchange,
            policy=policy,
            budget=int(executor.max_num_tokens),
            page=int(mgr.tokens_per_block),
            # requests the attention metadata holds per forward; a copy with a slice adds one to its rank's batch
            batch_cap=int(
                getattr(executor.model_engine, "batch_size", 0) or executor.max_num_active_requests
            ),
            slot_manager=None if seq_slots is None else seq_slots.slot_manager,
            make_copy=make_copy,
            page_bytes=page_bytes,
            kv_ceiling=kv_ceiling,
        )
        bound = (
            "no bound"
            if ctl.max_copy_pages is None
            else f"{policy.max_copy_gib:g} GiB = {ctl.max_copy_pages} pages of {ctl.page_bytes} bytes"
        )
        ceiling = "none" if kv_ceiling is None else f"util {kv_ceiling:g}"
        logger.info(
            f"{_LOG} on (rank {ctl.rank} of {ctl.world}): min tokens left {ctl.min_tokens}, min slice "
            f"{ctl.min_slice}, max synced prefix {ctl.max_sync}, up to {ctl.max_requests} requests at once, per-rank "
            f"budget {ctl.budget}, copies per rank: {bound}, batch cap {ctl.batch_cap}, copies' KV ceiling: {ceiling}"
        )
        return ctl

    # ------------------------------------------------------------------ queue items

    def stash_routed(self, all_ranks_new_requests: Dict[int, list]) -> None:
        """Keep the queue items routed to other ranks: one of them may become this rank's copy."""
        for r, items in all_ranks_new_requests.items():
            if int(r) == self.rank:
                continue
            for item in items:
                if getattr(item, "request", None) is None or getattr(item, "child_req_ids", None):
                    continue
                self._stash[int(item.id)] = item
                self._stash.move_to_end(int(item.id))
        while len(self._stash) > self.stash_cap:
            self._stash.popitem(last=False)

    # ------------------------------------------------------------------ per step

    def _eligible(self, req) -> bool:
        if req.is_dummy or not req.is_context_init_state or int(req.py_request_id) in self._refused:
            return False
        if req.py_return_context_logits or req.py_multimodal_data or req.lora_task_id is not None:
            return False
        if getattr(req, "py_num_compressed_tokens", 0):
            return False
        if req.child_requests or int(getattr(req, "py_beam_width", 1)) != 1:
            return False
        pos = int(req.context_current_position)
        return (
            int(req.prompt_len) - pos >= self.min_tokens
            and pos <= self.max_sync
            and int(req.context_chunk_size) >= 2 * self.min_slice
        )

    def _can_help(self, batch, gathers_context_logits: bool) -> bool:
        """Whether this rank can take helper slices this step: every copy with a slice adds a request to the batch and
        holds a sequence slot for the forward, at most ``max_requests`` of each, and adds one logits row (none when
        the batch gathers context logits: then each context request has a row per token)."""
        if gathers_context_logits:
            return False
        if self.batch_cap > 0 and int(batch.batch_size) + self.max_requests > self.batch_cap:
            return False
        if self._slots is not None and len(self._slots.free_slots) <= self.max_requests:
            return False
        return True

    def _announce(self, batch):
        """This rank's load, flags and entries: each registered request it owns (chunk 0 when not scheduled this step;
        one whose prompt is done is left out, which ends its registration on every rank), then its largest
        candidate."""
        ctx = batch.context_requests
        load = sum(int(r.context_chunk_size) for r in ctx) + len(batch.generation_requests)
        # a batch that gathers context logits neither helps nor splits: its logits rows follow every chunk's length
        gathers_context_logits = any(r.py_return_context_logits for r in ctx)
        flags = plan.FLAG_HELPER if self._can_help(batch, gathers_context_logits) else 0
        entries = []
        for rid, own in self._own.items():
            if own.is_context_init_state and not own.is_finished:
                scheduled = any(r is own for r in ctx) and not gathers_context_logits
                entries.append(
                    plan.Announcement(
                        load,
                        plan.KIND_REGISTERED,
                        rid,
                        int(own.context_current_position),
                        int(own.context_chunk_size) if scheduled else 0,
                        int(own.prompt_len),
                    )
                )
        best = None
        for r in [] if gathers_context_logits else ctx:
            if int(r.py_request_id) in self._own or not self._eligible(r):
                continue
            if best is None or int(r.context_chunk_size) > int(best.context_chunk_size):
                best = r
        if best is not None:
            entries.append(
                plan.Announcement(
                    load,
                    plan.KIND_CANDIDATE,
                    int(best.py_request_id),
                    int(best.context_current_position),
                    int(best.context_chunk_size),
                    int(best.prompt_len),
                )
            )
        return load, flags, entries

    def _room(self) -> int:
        """This step's room for copies on this rank (``plan.NO_ROOM_LIMIT`` without a ceiling)."""
        if self.kv_ceiling is None:
            return plan.NO_ROOM_LIMIT
        try:
            room = int(self._mgr.split_copy_headroom(self.kv_ceiling))
        except (RuntimeError, ValueError, KeyError) as e:
            # the others wait in the all-gather: report no room instead
            if not self._warned_room:
                self._warned_room = True
                logger.warning(
                    f"{_LOG} rank {self.rank} could not read its KV pool use: {e!r}; its copies do not grow"
                )
            room = 0
        self.stats.room_min = min(self.stats.room_min, room)
        if room < 0:
            self.stats.steps_past_ceiling += 1
            if self.stats.steps_past_ceiling == 1:
                logger.info(
                    f"{_LOG} rank {self.rank} is past the copies' KV ceiling (util {self.kv_ceiling:g}, room {room} "
                    "pages): the registrations it holds copies of end"
                )
        return room

    def begin_step(self, batch) -> Optional[CtxSplitStep]:
        """Collective: every rank calls this once per forward. Returns the armed step, or None (no split)."""
        load, flags, entries = self._announce(batch)
        room = self._room()
        rows = self._dist.tp_allgather_int64(
            plan.pack_row(load, entries, self.max_requests + 1, flags, room)
        )
        ended, decisions = plan.decide_many(
            np.asarray(rows).tolist(),
            list(self._regs.values()),
            self.budget,
            self.max_sync,
            self.min_slice,
            self.max_requests,
            self.page,
            self.max_copy_pages,
        )
        for rid in ended:
            if room < 0 and rid in self._copies:
                self.stats.copies_freed_past_ceiling += 1
            self._deregister(rid)
        if not decisions:
            return None
        step = CtxSplitStep([_Split(d) for d in decisions])
        ready = [1 if self._prepare(sp, batch) else 0 for sp in step.splits]
        if all(ready):
            # prepared before the ready all-gather, so a rank that cannot prepare its moves says so there
            try:
                step.prepared = self._exchange.prepare(*self._moves(step))
            except ValueError as e:
                logger.warning(f"{_LOG} rank {self.rank} could not prepare the page moves: {e}")
                ready = [0] * len(ready)
        ready += [1] * (self.max_requests - len(ready))
        oks = np.asarray(self._dist.tp_allgather_int64(ready))
        failed = [sp.decision for i, sp in enumerate(step.splits) if not bool(np.all(oks[:, i]))]
        if failed:
            self._release_slots(step)
            # a rank could not hold a copy (cache full, queue item gone): that request runs unsplit from here on; a
            # registered request split beside it keeps its registration, with its copies as grown for this step
            for d in failed:
                self._refused[d.request_id] = None
                self._stash.pop(d.request_id, None)
            while len(self._refused) > _REFUSED_CAP:
                self._refused.popitem(last=False)
            self._settle(step, {d.request_id for d in failed})
            return None
        try:
            self._arm(step, batch)
        except BaseException:
            self._restore(step, batch)
            raise
        return step

    def _prepare(self, sp: _Split, batch) -> bool:
        """Whether this rank holds what its part of ``sp`` needs: the owner its scheduled chunk, the others a copy
        whose cache reaches the chunk's end (made or grown here) and, with a slice, a sequence slot. A failure is
        reported, not raised: the other ranks wait for this one in the ready all-gather."""
        try:
            return self._prepare_split(sp, batch)
        except (RuntimeError, ValueError, KeyError, OutOfPagesError) as e:
            logger.warning(
                f"{_LOG} rank {self.rank} not ready for request {sp.decision.request_id}: {e!r}"
            )
            return False

    def _prepare_split(self, sp: _Split, batch) -> bool:
        d = sp.decision
        if self.rank == d.owner:
            req = next(
                (r for r in batch.context_requests if int(r.py_request_id) == d.request_id), None
            )
            if req is None or int(req.context_current_position) != d.chunk_start:
                return False
            sp.owner_request = req
        else:
            copy = self._copies.get(d.request_id)
            if copy is None:
                if not d.registers:
                    return False
                # kept until the prompt ends: a copy dropped mid-prompt (a co-registered request was refused, or the
                # copy bound ended the registration) can be made again from it
                item = self._stash.get(d.request_id)
                if item is None:
                    return False
                self._stash.move_to_end(d.request_id)
                copy = self._make_copy(item)
                if int(copy.prompt_len) != d.prompt_len:
                    return False
                self._copies[d.request_id] = copy
            if not self._mgr.create_split_copy_cache(copy, d.chunk_end):
                return False
            pages = (d.chunk_end + self.page - 1) // self.page
            self._copy_pages[d.request_id] = max(self._copy_pages.get(d.request_id, 0), pages)
            self.stats.copy_pages_peak = max(
                self.stats.copy_pages_peak, sum(self._copy_pages.values())
            )
            mine = next((s for s in d.slices if s.rank == self.rank), None)
            if mine is not None and mine.length > 0 and self._slots is not None:
                if not self._slots.free_slots:
                    return False
                # held for this step's forward only (given back in end_step): a copy never holds a slot while the
                # scheduler or the request fetch runs
                slot = self._slots.add_slot(copy.request_id)
                sp.seated = copy.request_id
                copy.seq_slot = slot
                copy.py_seq_slot = slot
        return bool(self._mgr.split_cache_holds(d.request_id, d.chunk_end))

    def _moves(self, step: CtxSplitStep):
        """The step's page moves: ``layer``, every rank's slices of every split (rank by rank, split by split), and
        ``sync``, each first split's earlier pages from its owner."""
        per_rank: List[List[tuple]] = [[] for _ in range(self.world)]
        for sp in step.splits:
            d = sp.decision
            for r, (first, end) in enumerate(plan.move_pages(d.slices, self.world, self.page)):
                if end > first:
                    per_rank[r].append((d.request_id, first, end))
        layer = None
        if any(per_rank):
            layer = CtxSplitPageMove(tuple(tuple(x) for x in per_rank))
        sync_runs: List[List[tuple]] = [[] for _ in range(self.world)]
        for sp in step.splits:
            d = sp.decision
            first = d.sync_from // self.page
            last = (d.chunk_start + self.page - 1) // self.page
            if last > first:
                sync_runs[d.owner].append((d.request_id, first, last))
        sync = None
        if any(sync_runs):
            sync = CtxSplitPageMove(tuple(tuple(x) for x in sync_runs), ragged=True)
        return layer, sync

    def _arm(self, step: CtxSplitStep, batch) -> None:
        for sp in step.splits:
            d = sp.decision
            mine = next((s for s in d.slices if s.rank == self.rank), None)
            if self.rank == d.owner:
                req = sp.owner_request
                sp.saved = (int(req.context_current_position), int(req.context_chunk_size))
                req.context_current_position = mine.start
                req.context_chunk_size = mine.length
            elif mine is not None and mine.length > 0:
                copy = self._copies[d.request_id]
                copy.context_current_position = mine.start
                copy.context_chunk_size = mine.length
                batch.context_requests_chunking.insert(0, copy)
                step.inserted += 1
                sp.shadow = copy
                self.stats.slices_run += 1
        self._exchange.begin(step.prepared)
        if self.stats.steps_split == 0:
            for sp in step.splits:
                d = sp.decision
                logger.info(
                    f"{_LOG} first split on rank {self.rank}: request {d.request_id} [{d.chunk_start}, "
                    f"{d.chunk_end}) owner {d.owner}, slices {[(s.rank, s.start, s.length) for s in d.slices]}, "
                    f"synced from {d.sync_from}"
                )

    def end_step(self, step: CtxSplitStep, batch) -> None:
        """After the forward was issued (or failed): the batch and the owners' cursors as the scheduler left them."""
        self._restore(step, batch)
        st = self.stats
        st.steps_split += 1
        st.steps_multi += 1 if len(step.splits) > 1 else 0
        for sp in step.splits:
            d = sp.decision
            st.tokens_split += sum(s.length for s in d.slices if s.rank != d.owner)
            if self.rank == d.owner and d.registers:
                self._own[d.request_id] = sp.owner_request
        for rid in self._settle(step, ()):
            self._stash.pop(rid, None)  # its prompt is done
        if st.steps_split in _STATS_AT or st.steps_split % _STATS_EVERY == 0:
            self.log_stats()

    def _restore(self, step: CtxSplitStep, batch) -> None:
        """Disarm the exchange, take the copies out of the batch, restore the owners' cursors (and the cached-token
        count the forward latched from the narrowed position), give back the slots."""
        self._exchange.end()
        shadows = [sp.shadow for sp in step.splits if sp.shadow is not None]
        if shadows:
            chunking = batch.context_requests_chunking
            chunking[:] = [r for r in chunking if not any(r is c for c in shadows)]
        for sp in step.splits:
            if sp.saved is not None:
                req = sp.owner_request
                req.context_current_position, req.context_chunk_size = sp.saved
                req.cached_tokens = sp.saved[0]
                sp.saved = None
        self._release_slots(step)

    @staticmethod
    def trim_outputs(step: CtxSplitStep, outputs):
        """Drop the copies' logits rows (first: their requests were put first)."""
        if not step.inserted or not isinstance(outputs, dict) or outputs.get("logits") is None:
            return outputs
        outputs = dict(outputs)
        outputs["logits"] = outputs["logits"][step.inserted :]
        return outputs

    # ------------------------------------------------------------------ registration end

    def _release_slots(self, step: CtxSplitStep) -> None:
        """Give back the sequence slots this step's copies took for the forward."""
        for sp in step.splits:
            if sp.seated is None:
                continue
            seated, sp.seated = sp.seated, None
            self._slots.remove_slot(seated)
            copy = self._copies.get(sp.decision.request_id)
            if copy is not None:
                copy.seq_slot = None
                copy.py_seq_slot = None

    def _drop_copy(self, request_id: int) -> None:
        """Free this rank's copy. The bookkeeping goes first: every rank reaches this from the same all-gathered
        decisions."""
        self._copy_pages.pop(int(request_id), None)
        if self._copies.pop(int(request_id), None) is not None:
            self._mgr.free_split_copy_cache(int(request_id))

    def _settle(self, step: CtxSplitStep, failed: Sequence[int]) -> list:
        """Registrations after the step (``plan.settle_step``), then free the copies it ends; returns their ids."""
        self._regs, freed = plan.settle_step(
            self._regs, [sp.decision for sp in step.splits], failed
        )
        for rid in freed:
            self._own.pop(rid, None)
            self._drop_copy(rid)
        return freed

    def _deregister(self, request_id: int) -> None:
        self._regs.pop(int(request_id), None)
        self._own.pop(int(request_id), None)
        self._drop_copy(request_id)

    def log_stats(self) -> None:
        st = self.stats
        held = sum(self._copy_pages.values())
        ceiling = (
            ""
            if self.kv_ceiling is None
            else f", past the copies' KV ceiling: {st.steps_past_ceiling} steps, {st.copies_freed_past_ceiling} "
            f"copies freed, least room {st.room_min} pages"
        )
        logger.info(
            f"{_LOG} stats rank {self.rank}: split steps {st.steps_split} ({st.steps_multi} with several requests), "
            f"tokens moved off their owner {st.tokens_split}, slices run here {st.slices_run}, copy pages held {held} "
            f"(peak {st.copy_pages_peak}, {st.copy_pages_peak * self.page_bytes / (1 << 30):.2f} GiB){ceiling}"
        )
