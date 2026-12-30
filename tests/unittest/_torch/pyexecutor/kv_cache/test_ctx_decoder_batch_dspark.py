# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decoder-tail batching over two simulated attention-DP ranks with real V2 schedulers, on a
context server with embedded DSpark."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from test_kv_cache_v2_scheduler import make_ctx_request, make_kv_cache_manager, make_scheduler

from tensorrt_llm._torch.attention.backends.sparse.csa2.decoder_replay import plan_decoder_replay
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._torch.pyexecutor.runtime_hooks import CtxDecoderHoldPolicy, RuntimeHooks
from tensorrt_llm._torch.pyexecutor.scheduler.ctx_decoder_batch import install_ctx_decoder_batch
from tensorrt_llm._torch.speculative.dspark_v41 import DSv41DSparkWorker
from tensorrt_llm.llmapi.llm_args import ContextChunkingPolicy
from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy

pytestmark = pytest.mark.cpu_only

UNIT = 64
# The model's replay window; DSpark keeps the last DRAFT_WINDOW of the rows it captures.
WINDOW = 140
DRAFT_WINDOW = 128
BUDGET = 1024
# Per rank (request id, prompt length): more than a budget of context work queued on each.
BACKLOG = [[(0, 300), (1, 760), (2, 40_000)], [(10, 150), (11, 500), (12, 40_000)]]
# A captured hidden row holds its request id * CODE + its prompt position.
CODE = 1_000_000


class _Dist:
    """The all-gather of two ranks planned before either schedules."""

    tp_size = 2
    pp_size = 1
    gathered = None

    def tp_allgather_int64(self, values):
        assert list(values) in self.gathered
        return np.asarray(self.gathered, dtype=np.int64)


def _request(request_id: int, prompt_len: int):
    req = make_ctx_request(request_id, context_remaining_length=prompt_len)
    req.py_uncached_prefill_tokens = None
    req.py_return_context_logits = False
    req.py_additional_outputs = None
    req.py_multimodal_data = None
    req.py_ced_replay = None
    req.is_attention_dp_dummy = False
    req.is_dummy = False
    req.is_context_only_request = True
    req.py_ctx_decoder_holds = 0
    return req


# The bounds a model declares to hold under forced chunking.
FORCED_HOLD = CtxDecoderHoldPolicy(forced_chunking=True)


def _ranks(policy=None, hold=None):
    """Two context ranks on real V2 schedulers, each with the batcher its executor installs for a
    model that declares the decoder-tail batching bounds ``hold`` (None: the engine's)."""
    dist = _Dist()
    model = SimpleNamespace(decoder_replay_window=WINDOW, decoder_replay_split=20)
    # A DSpark draft over PRIVATE pages, which the final window rebuilds.
    draft = SimpleNamespace(supports_final_window_context_replay=lambda _: True)
    outer = SimpleNamespace(model=model, draft_model=draft)
    if hold is not None:
        outer.runtime_hooks = RuntimeHooks(ctx_decoder_hold=hold)
    engine = Mock(spec=ModelEngine, spec_config=object(), model=outer)
    engine.replays_final_windows_only.return_value = True
    ranks = []
    for _ in range(2):
        scheduler = make_scheduler(
            make_kv_cache_manager(tokens_per_block=UNIT),
            max_num_tokens=BUDGET,
            ctx_chunk_config=(policy, UNIT),
        )
        executor = SimpleNamespace(
            dist=dist,
            model_engine=engine,
            scheduler=scheduler,
            enable_attention_dp=True,
            kv_cache_transceiver=object(),
        )
        ranks.append((scheduler, install_ctx_decoder_batch(executor)))
    return dist, ranks


def _run_pass(dist, ranks, queues):
    """Schedule one pass on both ranks; returns ``[(request, start, chunk)]`` per rank and
    advances the scheduled requests like a forward would."""
    dist.gathered = [
        [1, plan.rows, plan.holdable_rows, plan.backlog, 1]
        for plan in (
            scheduler.plan_context_pass(queue, set(), WINDOW)
            for (scheduler, _), queue in zip(ranks, queues)
        )
    ]
    scheduled = []
    for (scheduler, batcher), queue in zip(ranks, queues):
        if batcher is not None:
            batcher.before_schedule(queue, set())
        output = scheduler.schedule_request(queue, set())
        if batcher is not None:
            batcher.after_schedule()
        chunks = [
            (req, req.context_current_position, req.context_chunk_size)
            for req in output.context_requests
        ]
        for req, start, chunk in chunks:
            req.context_current_position = start + chunk
            req.context_remaining_length -= chunk
            req.is_first_context_chunk = False
        queue[:] = [req for req in queue if req.context_remaining_length > 0]
        scheduled.append(chunks)
    return scheduled


def _capture_lens(chunks):
    """Each chunk's decoder rows, which DSpark captures, as the model plans the forward."""
    requests = [req for req, _, _ in chunks]
    lengths = torch.tensor([chunk for _, _, chunk in chunks])
    metadata = SimpleNamespace(
        is_cuda_graph=False,
        mapping=None,
        num_tokens=int(lengths.sum()),
        num_seqs=len(chunks),
        num_contexts=len(chunks),
        seq_lens=lengths,
        seq_lens_cuda=lengths,
        prompt_lens=lengths.tolist(),
        kv_cache_params=SimpleNamespace(
            num_cached_tokens_per_seq=[start for _, start, _ in chunks]
        ),
        decoder_context_ends=tuple(req.prompt_len for req in requests),
    )
    plan = plan_decoder_replay(metadata, WINDOW, requests, private_decoder=True)
    return plan.replay_seq_lens.tolist()


def _dspark_worker(request_ids):
    """V4.1 DSpark context-seed state over PRIVATE draft pages; its draft records each page row it
    writes by request and position."""
    pages = {}

    def write_context_pages(hidden, frames, _valid, _buffers, tables, _capacities):
        for row in range(frames.shape[0]):
            rows = pages.setdefault(int(tables[row, 0]), {})
            rows.update(zip((frames[row] - 1).tolist(), hidden[row].flatten().tolist()))

    return SimpleNamespace(
        _draft_reuse_policy=ReusePolicy.PRIVATE,
        _draft_kv_manager=SimpleNamespace(enable_block_reuse=False),
        _win=DRAFT_WINDOW,
        _req_to_slot={rid: slot for slot, rid in enumerate(request_ids)},
        _scratch_slot=len(request_ids),
        # No request is mid-chunking in the worker's own bookkeeping (it tracks that from spec metadata).
        _chunking_ids=set(),
        _private_context_history={},
        _managed_residency={},
        _ctx_len=torch.zeros(len(request_ids) + 1, dtype=torch.long),
        _valid_len=torch.zeros(len(request_ids) + 1, dtype=torch.long),
        _draft_kv_buffers=(),
        draft=SimpleNamespace(write_context_pages=write_context_pages),
        pages=pages,
    )


def _seed(worker, chunks, lens):
    """Seed one forward's context chunks through the worker; only each chunk's decoder rows hold
    captured states."""
    ids = [req.py_request_id for req, _, _ in chunks]
    positions = torch.cat([torch.arange(start, start + chunk) for _, start, chunk in chunks])
    captured = torch.full((positions.numel(), 1), -1.0, dtype=torch.float64)
    end = 0
    for rid, (_, _, chunk), length in zip(ids, chunks, lens):
        end += chunk
        captured[end - length : end, 0] = rid * CODE + positions[end - length : end]
    worker._batch_to_slot = torch.tensor([worker._req_to_slot[rid] for rid in ids])
    worker._draft_block_tables = torch.tensor([[rid] for rid in ids])
    worker._draft_capacities = torch.zeros(len(ids), dtype=torch.long)
    DSv41DSparkWorker._seed_context_windows(
        worker,
        worker.draft,
        SimpleNamespace(
            context_capture_lens=tuple(lens),
            request_ids=ids,
            get_hidden_states=lambda _: captured,
        ),
        SimpleNamespace(num_contexts=len(ids), _seq_lens=[chunk for _, _, chunk in chunks]),
        positions,
        positions.numel(),
    )


def _draft_window(worker, rid):
    """The ``(position, value)`` page rows of the request's seeded draft window."""
    slot = worker._req_to_slot[rid]
    end = int(worker._ctx_len[slot])
    rows = worker.pages.get(rid, {})
    return [(pos, rows.get(pos)) for pos in range(end - int(worker._valid_len[slot]), end)]


def _serve(dist, ranks, num_passes=2):
    """``num_passes`` passes over the backlog: per pass and rank ``[(request, start, chunk, decoder rows)]``, and per
    finished request the positions of its decoder rows and its seeded draft window."""
    queues = [[_request(rid, length) for rid, length in rank] for rank in BACKLOG]
    worker = _dspark_worker([rid for rank in BACKLOG for rid, _ in rank])
    passes, captured = [], {}
    for _ in range(num_passes):
        passes.append([])
        for chunks in _run_pass(dist, ranks, queues):
            lens = _capture_lens(chunks)
            _seed(worker, chunks, lens)
            passes[-1].append([(*entry, rows) for entry, rows in zip(chunks, lens)])
            for (req, start, chunk), rows in zip(chunks, lens):
                captured.setdefault(req.py_request_id, []).extend(
                    range(start + chunk - rows, start + chunk)
                )
    finished = {
        req.py_request_id
        for scheduled in passes
        for chunks in scheduled
        for req, start, chunk, _ in chunks
        if start + chunk == req.prompt_len
    }
    windows = {rid: _draft_window(worker, rid) for rid in finished}
    return passes, {rid: captured[rid] for rid in finished}, windows


def test_hold_pass_defers_final_windows_by_one_pass():
    """Under a backlog both ranks hold every final window and fill their budgets, the next pass runs
    them, and each prompt's decoder rows and DSpark seed match a run without holds."""
    dist, plain = _ranks()
    assert all(batcher is not None for _, batcher in plain)
    unheld = _serve(dist, [(scheduler, None) for scheduler, _ in plain])
    dist, ranks = _ranks()
    (first, second), captured, windows = _serve(dist, ranks)

    assert [sum(rows for *_, rows in chunks) for chunks in first] == [0, 0]
    assert [sum(chunk for _, _, chunk, _ in chunks) for chunks in first] == [BUDGET, BUDGET]
    assert all(sum(rows for *_, rows in chunks) > 0 for chunks in second)
    finished = {
        req.py_request_id
        for chunks in second
        for req, start, chunk, _ in chunks
        if start + chunk == req.prompt_len
    }
    assert finished == {0, 1, 10, 11}
    assert (captured, windows) == unheld[1:]
    assert all(len(positions) == WINDOW for positions in captured.values())
    assert all(
        len(window) == DRAFT_WINDOW and all(value == rid * CODE + pos for pos, value in window)
        for rid, window in windows.items()
    )

    # A rank without a budget of queued context work keeps every final window in its pass.
    dist, ranks = _ranks()
    queues = [[_request(0, 300), _request(1, 600)], [_request(10, 500), _request(11, 40_000)]]
    chunks = _run_pass(dist, ranks, queues)[0]
    assert [req.py_request_id for req, _, _ in chunks] == [0, 1]
    assert sum(_capture_lens(chunks)) == 2 * WINDOW


# Forced chunking (branch snapshots): per rank (request id, prompt length, expected snapshot points).
# The points sit where a branch snapshot plans them, at the reuse forks before the final windows.
FORCED = [
    [(0, 300, [64]), (1, 760, [128, 512]), (2, 40_000, [])],
    [(10, 150, []), (11, 500, [256]), (12, 40_000, [])],
]


def _serve_forced(dist, ranks, backlog, passes_max=6):
    """Up to ``passes_max`` passes under forced chunking: per pass and rank the scheduled chunks, each request's chunk
    ends, and its decoder rows and seeded draft window."""
    queues = [[_request(rid, length) for rid, length, _ in rank] for rank in backlog]
    for rank, queue in zip(backlog, queues):
        for (_, _, points), req in zip(rank, queue):
            req.expect_snapshot_points = list(points)
    small = {rid for rank in backlog for rid, length, _ in rank if length < BUDGET}
    worker = _dspark_worker([rid for rank in backlog for rid, _, _ in rank])
    passes, captured, ends = [], {}, {}
    for _ in range(passes_max):
        passes.append([])
        for chunks in _run_pass(dist, ranks, queues):
            lens = _capture_lens(chunks)
            _seed(worker, chunks, lens)
            passes[-1].append([(*entry, rows) for entry, rows in zip(chunks, lens)])
            for (req, start, chunk), rows in zip(chunks, lens):
                captured.setdefault(req.py_request_id, []).extend(
                    range(start + chunk - rows, start + chunk)
                )
                ends.setdefault(req.py_request_id, []).append((start, chunk))
        if not any(req.py_request_id in small for queue in queues for req in queue):
            break
    finished = {
        req.py_request_id
        for scheduled in passes
        for chunks in scheduled
        for req, start, chunk, _ in chunks
        if start + chunk == req.prompt_len
    }
    windows = {rid: _draft_window(worker, rid) for rid in finished}
    return passes, ends, {rid: captured[rid] for rid in finished}, windows


def _check_forced_chunks(backlog, ends):
    """Every expected snapshot point ends a chunk, and every other chunk end is the prompt end or a
    whole number of units from the chunk start."""
    for rank in backlog:
        for rid, length, points in rank:
            chunk_ends = {start + chunk for start, chunk in ends.get(rid, [])}
            done = max(chunk_ends, default=0)
            assert {p for p in points if p <= done} <= chunk_ends, (rid, points, ends[rid])
            for start, chunk in ends.get(rid, []):
                end = start + chunk
                assert end == length or end in points or chunk % UNIT == 0, (rid, start, chunk)


def test_forced_chunking_holds_keep_snapshot_points_and_replay_the_same_rows():
    """Under forced chunking held windows keep every snapshot point a chunk end, and each prompt's decoder rows and
    DSpark seed match a run without holds."""
    policy = ContextChunkingPolicy.FORCE_CHUNK
    dist, plain = _ranks(policy, FORCED_HOLD)
    assert all(batcher is not None for _, batcher in plain)
    unheld = _serve_forced(dist, [(scheduler, None) for scheduler, _ in plain], FORCED)
    dist, ranks = _ranks(policy, FORCED_HOLD)
    passes, ends, captured, windows = _serve_forced(dist, ranks, FORCED)

    held = [p for p in passes if all(sum(r for *_, r in chunks) == 0 for chunks in p)]
    assert held, "no pass held its final windows"
    assert sum(s._num_ctx_decoder_held_requests for s, _ in ranks) > 0
    _check_forced_chunks(FORCED, ends)
    _check_forced_chunks(FORCED, unheld[1])
    assert set(captured) == set(unheld[2]) == {0, 1, 10, 11}
    assert (captured, windows) == unheld[2:]
    assert all(len(positions) == WINDOW for positions in captured.values())
    assert all(
        len(window) == DRAFT_WINDOW and all(value == rid * CODE + pos for pos, value in window)
        for rid, window in windows.items()
    )
