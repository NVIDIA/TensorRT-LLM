# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host run-ahead of the PP stages (``TLLM_PP_ASYNC_DEPTH``, ``pp_async_depth.py``).

Checked:

- the knob resolution: unset, ``1``, a non-PP executor and the asynchronous relay keep
  the stock one-behind synchronization; invalid values and depths above the relay lag
  minus two are refused; the last stage gets no tracker (it relays further back);
- the tracker returns the micro-batches beyond the depth, oldest first; the last
  stage's relay offset is the depth;
- on the real ``PyExecutor._executor_loop_pp`` and the threaded harness of
  ``test_pp_ring_depth.py``: with the knob on, every stage runs the same chunks in the
  same order and every sample state is relayed and handled once in launch order, for
  both transports and both MPI protocols; the first and the last stage keep more than
  two micro-batches outstanding on their devices (the stock loop keeps at most two);
  and with host work spikes on every stage the pipeline period drops because the hosts
  queue forwards ahead of the spikes.
"""

import threading
import time
from typing import Dict, List

import pytest
import test_pp_ring_depth as ring

from tensorrt_llm._torch.pyexecutor.pp_async_depth import (
    PP_ASYNC_DEPTH_ENV,
    PPHostLookahead,
    create_pp_host_lookahead,
    requested_pp_async_depth,
    resolve_pp_async_depth,
)
from tensorrt_llm._torch.pyexecutor.pp_ring import PP_RING_DEPTH_ENV, executed_microbatch_offset

pytestmark = pytest.mark.cpu_only

PP_SIZE = 4
RING_DEPTH = 8

# --------------------------------------------------------------------------- resolution


@pytest.mark.parametrize("env", [{}, {PP_ASYNC_DEPTH_ENV: ""}, {PP_ASYNC_DEPTH_ENV: "1"}])
def test_unset_or_one_keeps_the_stock_synchronization(env):
    assert resolve_pp_async_depth(4, False, 8, env) == 1
    assert create_pp_host_lookahead(4, False, False, 8, env) is None


def test_depth_gives_a_tracker_to_non_last_stages_and_an_offset_to_the_last():
    env = {PP_ASYNC_DEPTH_ENV: "3"}
    assert resolve_pp_async_depth(4, False, 8, env) == 3
    tracker = create_pp_host_lookahead(4, False, False, 8, env)
    assert isinstance(tracker, PPHostLookahead) and tracker.depth == 3
    assert create_pp_host_lookahead(4, True, False, 8, env) is None
    # The last stage relays the micro-batch launched depth iterations back; the
    # other stages keep their lag - 1 offset.
    assert executed_microbatch_offset(True, 8, last_rank_depth=3) == -3
    assert executed_microbatch_offset(True, 8) == -1
    assert executed_microbatch_offset(False, 8, last_rank_depth=3) == -7
    # A non-PP executor ignores the knob.
    assert resolve_pp_async_depth(1, False, 1, env) == 1


def test_asynchronous_relay_ignores_the_knob_with_a_warning():
    warnings: List[str] = []
    env = {PP_ASYNC_DEPTH_ENV: "3"}
    assert resolve_pp_async_depth(4, True, 4, env, warnings.append) == 1
    assert len(warnings) == 1 and PP_ASYNC_DEPTH_ENV in warnings[0]
    assert create_pp_host_lookahead(4, False, True, 4, env) is None


@pytest.mark.parametrize("raw", ["0", "-1", "two", "1.5"])
def test_invalid_depth_is_refused(raw):
    with pytest.raises(ValueError):
        requested_pp_async_depth({PP_ASYNC_DEPTH_ENV: raw})


def test_depth_beyond_the_relay_lag_is_refused():
    assert resolve_pp_async_depth(4, False, 8, {PP_ASYNC_DEPTH_ENV: "6"}) == 6
    with pytest.raises(ValueError, match="TLLM_PP_RING_DEPTH"):
        resolve_pp_async_depth(4, False, 8, {PP_ASYNC_DEPTH_ENV: "7"})
    assert resolve_pp_async_depth(4, False, 4, {PP_ASYNC_DEPTH_ENV: "2"}) == 2
    with pytest.raises(ValueError):
        resolve_pp_async_depth(4, False, 4, {PP_ASYNC_DEPTH_ENV: "3"})


def test_tracker_releases_the_oldest_beyond_the_depth():
    tracker = PPHostLookahead(3)
    assert tracker.launched("a") == []
    assert tracker.launched("b") == []
    assert tracker.launched("c") == []
    assert tracker.launched("d") == ["a"]
    assert tracker.launched("e") == ["b"]
    assert len(tracker) == 3
    assert tracker.max_pending == 4
    with pytest.raises(ValueError):
        PPHostLookahead(1)


# --------------------------------------------------------------------------- real loop


class _CountingExecutor(ring._Executor):
    """Records, at every launch, how many of this rank's launched micro-batches are
    still running on its device."""

    def _launch(self, scheduled_batch):
        done = super()._launch(scheduled_batch)
        self._done_events.append(done)
        outstanding = sum(not event.is_set() for event in self._done_events)
        self._max_outstanding[self.dist.rank] = max(
            self._max_outstanding[self.dist.rank], outstanding
        )
        return done


class _StampedEvent(threading.Event):
    def __init__(self, stamps: Dict[tuple, float], key: tuple):
        super().__init__()
        self._stamps = stamps
        self._key = key

    def set(self):
        self._stamps[self._key] = time.perf_counter()
        super().set()


def _gpu_class(done_at: Dict[tuple, float]):
    class _TimedGpu(ring._Gpu):
        def launch(self, microbatch):
            done = _StampedEvent(done_at, (self.stage, microbatch))
            self._jobs.put((microbatch, done))
            return done

    return _TimedGpu


_MAKE_EXECUTOR = ring._make_executor


def _run(
    monkeypatch,
    async_depth,
    *,
    buffered=True,
    eager_mpi=True,
    cost_s=0.004,
    host_cost_s=None,
    prompts=None,
    token_budget=64,
):
    """One run of the real loop at pp 4, ring depth 8; returns the harness log, the
    per-rank maximum of outstanding device micro-batches and the finish stamps."""
    env = {PP_RING_DEPTH_ENV: str(RING_DEPTH)}
    if async_depth is not None:
        env[PP_ASYNC_DEPTH_ENV] = str(async_depth)
    max_outstanding = {rank: 0 for rank in range(PP_SIZE)}
    done_at: Dict[tuple, float] = {}
    monkeypatch.setattr(ring, "_Gpu", _gpu_class(done_at))

    def make_counting(world, rank, num_micro_batches, *args, **kwargs):
        exe = _MAKE_EXECUTOR(world, rank, num_micro_batches, *args, **kwargs)
        exe.__class__ = _CountingExecutor
        exe._done_events = []
        exe._max_outstanding = max_outstanding
        if rank == PP_SIZE - 1:
            exe._pp_last_rank_async_depth = resolve_pp_async_depth(
                PP_SIZE, False, num_micro_batches, env
            )
        else:
            exe._pp_host_lookahead = create_pp_host_lookahead(
                PP_SIZE, False, False, num_micro_batches, env
            )
        if host_cost_s is not None:
            launches = [0]

            def prepare_resources(scheduled_batch):
                time.sleep(host_cost_s(rank, launches[0]))
                launches[0] += 1

            exe.resource_manager = ring._Noop(prepare_resources=prepare_resources)
        return exe

    monkeypatch.setattr(ring, "_make_executor", make_counting)
    prompts = prompts if prompts is not None else [64] * 40
    executors, log, wall, n = ring._run_pipeline(
        PP_SIZE,
        env,
        prompts,
        token_budget,
        buffered,
        2,
        lambda microbatch: cost_s,
        monkeypatch,
        eager_mpi=eager_mpi,
    )
    expected = ring._expected_chunks(prompts, token_budget)
    for rank in range(PP_SIZE):
        assert log.launched[rank] == [sorted(c[0] for c in batch) for batch in expected], rank
        assert log.handled[rank] == list(range(len(expected))), rank
        assert sorted(log.relayed[rank]) == log.relayed[rank] == list(range(len(expected)))
        assert executors[rank].active_requests == []
        assert executors[rank].unhandled_batch_counter == 0
        assert all(mb is None for mb in executors[rank].micro_batches)
    assert n == RING_DEPTH
    assert log.max_lead <= n
    return log, max_outstanding, done_at, len(expected)


@pytest.mark.parametrize("async_depth", [2, 3, 6])
@pytest.mark.parametrize("buffered", [False, True])
@pytest.mark.parametrize("eager_mpi", [False, True])
def test_real_loop_runs_every_chunk_in_order_with_host_run_ahead(
    async_depth, buffered, eager_mpi, monkeypatch
):
    prompts = [3 * 64 + 10, 64, 5 * 64, 2 * 64 + 1, 7 * 64]
    log, _, _, num = _run(
        monkeypatch,
        async_depth,
        buffered=buffered,
        eager_mpi=eager_mpi,
        cost_s=0.002,
        prompts=prompts,
    )
    expected = ring._expected_chunks(prompts, 64)
    assert num == len(expected)
    for rank in range(PP_SIZE):
        ran = iter(log.chunks[rank])
        assert [sorted(next(ran) for _ in batch) for batch in expected] == [
            sorted(batch) for batch in expected
        ], rank
        assert next(ran, None) is None


def test_stages_keep_more_forwards_queued_than_the_stock_loop(monkeypatch):
    _, stock, _, _ = _run(monkeypatch, None)
    _, deep, _, _ = _run(monkeypatch, 3)
    # Stock: the launched micro-batch plus the one-behind one it synchronizes next.
    assert all(stock[rank] <= 2 for rank in range(PP_SIZE)), stock
    assert deep[0] > 2, deep
    assert deep[PP_SIZE - 1] > 2, deep
    assert all(deep[rank] <= 4 for rank in range(PP_SIZE)), deep


def test_host_spikes_are_hidden_by_the_run_ahead(monkeypatch):
    """Device cost c per micro-batch on every stage; every stage spends 3c of host
    work before every third launch and almost nothing otherwise (host total over
    three iterations below 3c). One-behind, the devices idle during each spike; with
    depth 3 the hosts have queued enough forwards to cover it."""
    cost = 0.004

    def host_cost(rank, launch):
        return 3 * cost if launch % 3 == 2 else 0.0

    def period(done_at, num):
        warm = 2 * RING_DEPTH
        last = [done_at[(PP_SIZE - 1, k)] for k in range(num)][warm:]
        return (last[-1] - last[0]) / (len(last) - 1)

    _, _, done_at, num = _run(
        monkeypatch, None, cost_s=cost, host_cost_s=host_cost, prompts=[64] * 60
    )
    stock_period = period(done_at, num)
    _, _, done_at, num = _run(monkeypatch, 3, cost_s=cost, host_cost_s=host_cost, prompts=[64] * 60)
    deep_period = period(done_at, num)
    # One-behind: every third period is stretched to about 3c (spike 3c with only the
    # previous forward queued), so the mean is about (c + c + 3c) / 3.
    assert stock_period > 1.3 * cost, (stock_period, deep_period)
    assert deep_period < 0.85 * stock_period, (stock_period, deep_period)
