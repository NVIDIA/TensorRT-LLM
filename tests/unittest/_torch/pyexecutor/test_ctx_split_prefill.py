# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The executor side of a context chunk split over the attention-DP ranks (``ctx_split_prefill``), run on host
stand-ins: one thread per rank, a thread all-gather for the collectives, a KV cache of token ids per request, and a
generic ``CtxSplitExchange`` that gathers host pages.

Each simulated step schedules every rank's own requests, lets the split edit the batch, "forwards" by writing each
context request's rows into its cache and running the exchange's per-layer gather, checks what attention would read,
then restores the batch. The checks: every rank agrees on the plan, the copies' slices come first and the owners' chunks
are narrowed during the forward only, the logits rows of the copies are dropped, attention always reads a complete
prefix, the owner's cache ends with the whole prompt, and the copies, sequence slots and registrations are released.
"""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor import ctx_split_plan as plan
from tensorrt_llm._torch.pyexecutor.ctx_split_prefill import CtxSplitPrefill
from tensorrt_llm._torch.pyexecutor.runtime_hooks import CtxSplitPageMove, CtxSplitPrefillPolicy

pytestmark = pytest.mark.cpu_only

WORLD = 4
PAGE = 4
BUDGET = 64
POLICY = dict(min_tokens=32, max_sync_tokens=1024, min_slice=8, max_requests=2, stash=16)
UNWRITTEN = -1


class Group:
    """A thread all-gather over the simulated ranks."""

    def __init__(self, world):
        self.world = world
        self.barrier = threading.Barrier(world, timeout=30)
        self.slots = [None] * world

    def allgather(self, rank, obj):
        self.slots[rank] = obj
        self.barrier.wait()
        out = list(self.slots)
        self.barrier.wait()
        return out


class Dist:
    def __init__(self, group, rank):
        self.group, self.rank = group, rank

    def tp_allgather_int64(self, values):
        return np.asarray(self.group.allgather(self.rank, [int(v) for v in values]), dtype=np.int64)


class Req:
    """The LlmRequest fields the split reads and edits."""

    def __init__(self, rid, prompt_len):
        self.py_request_id = self.request_id = rid
        self.prompt_len = prompt_len
        self.context_current_position = 0
        self.context_chunk_size = 0
        self.is_dummy = False
        self.py_return_context_logits = False
        self.py_multimodal_data = None
        self.lora_task_id = None
        self.py_num_compressed_tokens = 0
        self.child_requests = []
        self.py_beam_width = 1
        self.is_finished = False
        self.seq_slot = None
        self.py_seq_slot = None
        self.cached_tokens = 0

    @property
    def is_context_init_state(self):
        return self.context_current_position < self.prompt_len


class Batch:
    def __init__(self):
        self.context_requests_chunking = []
        self.context_requests_last_chunk = []
        self.generation_requests = []

    @property
    def context_requests(self):
        return self.context_requests_chunking + self.context_requests_last_chunk

    @property
    def batch_size(self):
        return len(self.context_requests) + len(self.generation_requests)


class Slots:
    def __init__(self, n):
        self.free_slots = set(range(n))
        self.slot_mapping = {}

    def add_slot(self, rid):
        slot = self.free_slots.pop()
        self.slot_mapping[rid] = slot
        return slot

    def remove_slot(self, rid):
        if rid in self.slot_mapping:
            self.free_slots.add(self.slot_mapping.pop(rid))


class Cache:
    """A KV cache of token ids per request, allocated in pages."""

    def __init__(self):
        self.kv = {}
        self.refuse_copies = False
        self.room = plan.NO_ROOM_LIMIT
        self.copies_made = 0

    def allocate(self, rid, num_tokens):
        pages = (num_tokens + PAGE - 1) // PAGE
        have = self.kv.get(rid, np.zeros(0, dtype=np.int64))
        if have.size < pages * PAGE:
            grown = np.full(pages * PAGE, UNWRITTEN, dtype=np.int64)
            grown[: have.size] = have
            self.kv[rid] = grown

    def create_split_copy_cache(self, req, num_tokens):
        if self.refuse_copies:
            return False
        if req.py_request_id not in self.kv:
            self.copies_made += 1
        self.allocate(req.py_request_id, num_tokens)
        return True

    def free_split_copy_cache(self, rid):
        self.kv.pop(rid, None)

    def split_cache_holds(self, rid, num_tokens):
        return rid in self.kv and self.kv[rid].size >= num_tokens

    def split_copy_headroom(self, max_util):
        return self.room

    def write(self, rid, start, n):
        self.kv[rid][start : start + n] = rid * 1_000_000 + np.arange(start, start + n)

    def complete(self, rid, end):
        return bool(np.array_equal(self.kv[rid][:end], rid * 1_000_000 + np.arange(end)))


class HostPageExchange:
    """A generic ``CtxSplitExchange`` over host pages: one gather per layer of the pages the step's slices wrote, and
    the prefix sync before the forward."""

    def __init__(self, group, rank, cache):
        self.group, self.rank, self.cache = group, rank, cache
        self.layer = None
        self.moves = []

    def setup(self, kv_cache_manager, mapping):
        return 8

    def prepare(self, layer, sync):
        for move in (layer, sync):
            if move is None:
                continue
            for runs in move.runs:
                for rid, _, end in runs:
                    if rid not in self.cache.kv or self.cache.kv[rid].size < end * PAGE:
                        raise ValueError(f"request {rid} has no page {end - 1} here")
        return layer, sync

    def begin(self, prepared):
        layer, sync = prepared
        self.layer = layer
        if sync is not None:
            self._move(sync)
        self.moves.append(prepared)

    def end(self):
        self.layer = None

    def on_layer(self):
        """What the model calls between a layer's cache write and its attention."""
        if self.layer is not None:
            self._move(self.layer)

    def _move(self, move: CtxSplitPageMove):
        mine = [
            self.cache.kv[rid][f * PAGE : e * PAGE].copy() for rid, f, e in move.runs[self.rank]
        ]
        got = self.group.allgather(self.rank, mine)
        for r in range(len(move.runs)):
            if r == self.rank:
                continue
            for (rid, f, e), data in zip(move.runs[r], got[r]):
                self.cache.kv[rid][f * PAGE : e * PAGE] = data


class Rank:
    def __init__(self, group, rank):
        self.rank = rank
        self.cache = Cache()
        self.exchange = HostPageExchange(group, rank, self.cache)
        self.slots = Slots(8)
        self.own = []
        self.ctl = CtxSplitPrefill(
            rank=rank,
            world=WORLD,
            dist=Dist(group, rank),
            kv_cache_manager=self.cache,
            exchange=self.exchange,
            policy=CtxSplitPrefillPolicy(exchange=self.exchange, **POLICY),
            budget=BUDGET,
            page=PAGE,
            batch_cap=8,
            slot_manager=self.slots,
            make_copy=lambda item: Req(item.id, item.request.prompt_len),
            page_bytes=self.exchange.setup(None, None),
            kv_ceiling=0.9,
        )
        self.split_steps = 0

    def step(self):
        batch = Batch()
        for req in self.own:
            if not req.is_context_init_state:
                continue
            req.context_chunk_size = min(BUDGET, req.prompt_len - req.context_current_position)
            self.cache.allocate(
                req.py_request_id, req.context_current_position + req.context_chunk_size
            )
            if req.context_current_position + req.context_chunk_size >= req.prompt_len:
                batch.context_requests_last_chunk.append(req)
            else:
                batch.context_requests_chunking.append(req)
        if not batch.context_requests:
            batch.generation_requests.append(
                SimpleNamespace(py_request_id=-1)
            )  # the attention-DP dummy
        scheduled = [
            (r, r.context_current_position, r.context_chunk_size) for r in batch.context_requests
        ]

        step = self.ctl.begin_step(batch)
        # the forward: each context request writes its rows, the model gathers the slices' pages, attention reads
        for r in batch.context_requests:
            r.cached_tokens = (
                r.context_current_position
            )  # the input preparation latches it per chunk
            self.cache.write(r.py_request_id, r.context_current_position, r.context_chunk_size)
        self.exchange.on_layer()
        for r in batch.context_requests:
            end = r.context_current_position + r.context_chunk_size
            assert self.cache.complete(r.py_request_id, end), (self.rank, r.py_request_id, end)
        if step is not None:
            self.split_steps += 1
            copies = batch.context_requests[: step.inserted]
            assert all(c not in self.own for c in copies)
            assert all(c.py_seq_slot is not None for c in copies)
            for r, pos, chunk in scheduled:
                if r.context_current_position != pos:
                    # the owner computes the tail slice of its chunk
                    assert r.context_current_position + r.context_chunk_size == pos + chunk
        outputs = {"logits": [r.py_request_id for r in batch.context_requests]}
        if step is not None:
            self.ctl.end_step(step, batch)
            outputs = self.ctl.trim_outputs(step, outputs)
        # the batch and the owners' cursors are as the scheduler left them
        assert [
            (r, r.context_current_position, r.context_chunk_size) for r in batch.context_requests
        ] == scheduled
        assert outputs["logits"] == [r.py_request_id for r, _, _ in scheduled]
        for r, pos, chunk in scheduled:
            assert r.cached_tokens == pos
            r.context_current_position = pos + chunk


def run(ranks, steps, before_step=None):
    group = ranks[0].exchange.group
    errors = []

    def body(rank):
        try:
            for i in range(steps):
                if before_step is not None:
                    before_step(rank, i)
                rank.step()
        except BaseException as e:  # noqa: BLE001  (re-raised in the main thread)
            errors.append(e)
            group.barrier.abort()

    threads = [threading.Thread(target=body, args=(r,)) for r in ranks]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    if errors:
        raise errors[0]


def make_ranks(prompts):
    """``prompts``: (owner rank, request id, prompt length). Every rank stashes every other rank's queue items."""
    group = Group(WORLD)
    ranks = [Rank(group, r) for r in range(WORLD)]
    routed = {r: [] for r in range(WORLD)}
    for owner, rid, plen in prompts:
        ranks[owner].own.append(Req(rid, plen))
        routed[owner].append(SimpleNamespace(id=rid, request=SimpleNamespace(prompt_len=plen)))
    for rank in ranks:
        rank.ctl.stash_routed(routed)
    return ranks


def steps_for(plen):
    return (plen + BUDGET - 1) // BUDGET


def test_one_long_prompt_is_split_over_the_idle_ranks():
    ranks = make_ranks([(0, 100, 301)])
    run(ranks, steps_for(301))
    owner = ranks[0]
    assert owner.cache.complete(100, 301)
    assert not owner.own[0].is_context_init_state
    # every step was split, on every rank alike (a registered request stays split below min_tokens left)
    assert {r.split_steps for r in ranks} == {steps_for(301)}
    assert owner.ctl.stats.tokens_split > 0
    # the first split synced nothing (no earlier positions); helpers computed slices
    assert sum(r.ctl.stats.slices_run for r in ranks[1:]) > 0
    for r in ranks:
        assert len(r.slots.free_slots) == 8
        assert r.ctl._regs == {} and r.ctl._copies == {}
    for r in ranks[1:]:
        assert 100 not in r.cache.kv  # copies freed when the prompt ended
        assert r.cache.copies_made == 1


def test_a_prompt_with_cached_prefix_is_synced_to_the_copies_first():
    ranks = make_ranks([(1, 200, 330)])
    req = ranks[1].own[0]
    # a reused prefix of 18 tokens (not page aligned) on the owner only
    ranks[1].cache.allocate(200, 18)
    ranks[1].cache.write(200, 0, 18)
    req.context_current_position = 18
    run(ranks, steps_for(330 - 18))
    assert ranks[1].cache.complete(200, 330)
    (layer, sync) = ranks[2].exchange.moves[0]
    assert sync is not None and sync.ragged
    assert sync.runs[1] == ((200, 0, 5),)  # pages [0, ceil(18 / 4)) from the owner
    assert all(not runs for r, runs in enumerate(sync.runs) if r != 1)


def test_two_long_prompts_on_two_ranks_are_split_in_one_step():
    ranks = make_ranks([(0, 300, 257), (1, 301, 257)])
    # the last chunks (one token) run unsplit; the next step, with the prompts done, ends the registrations
    run(ranks, steps_for(257) + 1)
    assert ranks[0].cache.complete(300, 257) and ranks[1].cache.complete(301, 257)
    assert ranks[0].ctl.stats.steps_multi > 0
    for r in ranks:
        assert r.ctl._copies == {} and len(r.slots.free_slots) == 8


def test_a_rank_that_cannot_copy_leaves_the_request_unsplit_on_every_rank():
    ranks = make_ranks([(0, 400, 301)])
    ranks[2].cache.refuse_copies = True
    run(ranks, steps_for(301))
    assert ranks[0].cache.complete(400, 301)
    assert {r.split_steps for r in ranks} == {0}
    for r in ranks:
        assert 400 in r.ctl._refused
        assert r.ctl._copies == {} and len(r.slots.free_slots) == 8
    for r in ranks[1:]:
        assert 400 not in r.cache.kv


def test_a_rank_past_its_kv_ceiling_ends_the_registrations_it_holds_copies_of():
    ranks = make_ranks([(0, 500, 400)])

    def before_step(rank, i):
        if rank.rank == 3 and i == 2:
            rank.cache.room = -1

    run(ranks, steps_for(400), before_step)
    assert ranks[0].cache.complete(500, 400)
    # split on the first two steps, then the copies were freed and the request ran unsplit
    assert {r.split_steps for r in ranks} == {2}
    assert ranks[3].ctl.stats.copies_freed_past_ceiling == 1
    for r in ranks[1:]:
        assert 500 not in r.cache.kv


def test_a_batch_that_gathers_context_logits_neither_helps_nor_splits():
    ranks = make_ranks([(0, 600, 301)])
    ranks[0].own[0].py_return_context_logits = True
    run(ranks, steps_for(301))
    assert {r.split_steps for r in ranks} == {0}


def _executor(**overrides):
    """A stand-in executor with every condition of the split met."""
    exchange = overrides.pop("exchange", SimpleNamespace(setup=lambda mgr, mapping: 4096))
    dist = SimpleNamespace(
        rank=0, tp_rank=0, tp_size=4, pp_size=1, cp_size=1, mapping=None, tp_allgather_int64=None
    )
    cache = Cache()
    cache.tokens_per_block = 128
    cache.num_locality_domains = 1
    executor = SimpleNamespace(
        dist=dist,
        kv_cache_manager=cache,
        enable_attention_dp=True,
        disable_overlap_scheduler=True,
        drafter=None,
        draft_model_engine=None,
        enable_kv_pool_rebalance=False,
        _enable_remote_tail_adp=False,
        model_engine=SimpleNamespace(enable_in_graph_sampling=False, batch_size=96),
        request_broadcaster=SimpleNamespace(prompts_to_owners=False),
        llm_args=SimpleNamespace(kv_cache_config=SimpleNamespace(max_util_for_resume=0.98)),
        resource_manager=SimpleNamespace(resource_managers={}),
        max_num_tokens=16384,
        max_num_active_requests=96,
        _should_exclude_last_generation_logits=lambda: False,
    )
    for key, value in overrides.items():
        setattr(executor, key, value)
    return executor, exchange


def test_create_reads_the_policy_and_the_executor():
    executor, exchange = _executor()
    ctl = CtxSplitPrefill.create(
        executor, CtxSplitPrefillPolicy(exchange=exchange, kv_pressure=True)
    )
    assert ctl is not None
    assert ctl.kv_ceiling == pytest.approx(0.95)
    assert ctl.page == 128 and ctl.budget == 16384 and ctl.batch_cap == 96
    assert ctl.max_copy_pages == (12 << 30) // 4096
    ctl = CtxSplitPrefill.create(executor, CtxSplitPrefillPolicy(exchange=exchange, max_copy_gib=0))
    assert ctl.kv_ceiling is None and ctl.max_copy_pages is None


@pytest.mark.parametrize(
    "overrides",
    [
        dict(enable_attention_dp=False),
        dict(disable_overlap_scheduler=False),
        dict(drafter=object()),
        dict(enable_kv_pool_rebalance=True),
        dict(_enable_remote_tail_adp=True),
        dict(request_broadcaster=SimpleNamespace(prompts_to_owners=True)),
        dict(kv_cache_manager=None),
    ],
    ids=lambda o: next(iter(o)),
)
def test_create_declines_where_the_split_cannot_run(overrides):
    executor, exchange = _executor(**overrides)
    assert CtxSplitPrefill.create(executor, CtxSplitPrefillPolicy(exchange=exchange)) is None


def test_create_declines_when_the_model_cannot_exchange():
    def refuse(mgr, mapping):
        raise ValueError("a dense attention layer")

    executor, exchange = _executor(exchange=SimpleNamespace(setup=refuse))
    assert CtxSplitPrefill.create(executor, CtxSplitPrefillPolicy(exchange=exchange)) is None
