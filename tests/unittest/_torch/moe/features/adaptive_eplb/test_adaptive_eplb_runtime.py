# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the adaptive EPLB runtime: statistics windows, the decision process and installs."""

import contextlib
import dataclasses
import functools
import gc
import os
import resource
import signal
import statistics
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import policy
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import runtime as rt
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import AdaptiveMoeLoadBalancer
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import (
    ExpertGeometry,
    ExpertStatistics,
    TimeModel,
    statistics_buffers,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, generation_progress
from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import RankMoeLoadBalancerStats
from tensorrt_llm.bindings import SamplingConfig
from tensorrt_llm.llmapi.llm_args import MoeAdaptiveLoadBalancerConfig

pytestmark = pytest.mark.cpu_only

E, R, LOCAL, L = 8, 2, 6, 2
GEOMETRY = ExpertGeometry(E, R * LOCAL, R)
MODEL = TimeModel(1.0, 1.0, 1.0, 0.5, 1.0, 128)
HOME = GEOMETRY.home_layout()
TABLE = 2 * (E + R * LOCAL)
# Rows a window collects per expert. Small, so that the fixtures' windows (a few hundred rows of a layer)
# hold the rows of a decision: a window short of rows_per_expert x E rows is no sample and decides nothing
# but a return to the home layout, and these tests are about the windows that decide.
ROWS = 64
# The decision process test below needs its first window short (it only sizes) and its second a sample:
# 1,612 rows, then 201.5 more, against K x E rows, which holds for K from 202 to 226.
PROCESS_ROWS = 214
FORWARDS = 8  # forwards of the windows after the first: the scripted decisions' and the spy's
EXPERT_BYTES = 4096  # one expert's weights in a slot, as the transport reports them


def fake_event(enable_timing: bool = False, blocking: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        record=lambda stream=None: None,
        query=lambda: True,
        synchronize=lambda: None,
        elapsed_time=lambda end: 0.0,
    )


STREAM = SimpleNamespace(wait_event=lambda event: None)


@pytest.fixture
def host_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", fake_event)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: STREAM)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


class FakeLayer:
    expert_count, num_slots = E, R * LOCAL

    def __init__(self, clock: list[int], buffers: dict, index: int) -> None:
        on = torch.ones(1, dtype=torch.int32)
        self.clock, self.statistics = clock, ExpertStatistics.of(buffers, index, on)

    def home_layout(self) -> list[int]:
        return HOME.tolist()


class FakeTransport:
    """A 0.25 ms copy batch waiting until its issuing call plus ``delay``, or until the test's
    teardown releases it (``released``)."""

    def __init__(self, clock: list[int], delay: int = 1) -> None:
        self.clock, self.delay, self.batches, self.due = clock, delay, [], []
        self.released = threading.Event()  # set by closes_runtimes: no later call comes
        self.waiting = lambda: sum(due > self.clock[0] for due in self.due)
        self.runtime = None  # the runtime it serves (make_ranks)

    def expert_bytes(self, layer: int) -> int:
        return EXPERT_BYTES

    def copy(self, experts, stream, start, end) -> None:
        due = self.runtime.call + self.delay
        self.batches.append(list(experts))

        def synchronize() -> None:  # the test's settle guards the wait with its own deadline
            self.due.append(due)
            while self.clock[0] < due and not self.released.is_set():
                time.sleep(0.0005)
            self.due.remove(due)

        end.synchronize, start.elapsed_time = synchronize, lambda end: 0.25


class FakeGroup:
    """Blocking all-gathers of in-process worker threads; ``waiting[rank]`` until all posted."""

    def __init__(self) -> None:
        self.posts, self.waiting = {}, {}
        self.stopped = False
        self.ready = threading.Condition()

    def cancel(self) -> None:
        with self.ready:
            self.stopped = True
            self.ready.notify_all()

    def gather(self, rank: int):
        counts = [0]

        def start(send, rows, leave=None) -> None:
            key = counts[0]
            counts[0] += 1
            with self.ready:
                posts = self.posts.setdefault(key, {})
                posts[rank] = send.clone()
                self.ready.notify_all()
                self.waiting[rank] = (posts, len(rows))
                self.ready.wait_for(
                    lambda: (
                        len(posts) == len(rows)
                        or self.stopped
                        or (leave is not None and leave.is_set())
                    ),
                    timeout=30,
                )
                del self.waiting[rank]
                if len(posts) < len(rows) and (
                    self.stopped or (leave is not None and leave.is_set())
                ):
                    raise rt.GatherStopped("statistics gather stopped")
                assert len(posts) == len(rows), f"gather {key}: {sorted(posts)} posted"
                for r, row in enumerate(rows):
                    row.copy_(posts[r])

        start.cancel = self.cancel
        return start


class FakeDecision:
    """The decision process in this process, or the updates ``script(window)`` prepares."""

    def __init__(
        self,
        rank: int,
        script=None,
        copy_ms=None,
        model=MODEL,
        open_after=4,
        forwards=FORWARDS,
        checkpoint=None,
        rows=ROWS,
    ) -> None:
        self.stats = torch.zeros(R, rt.window_stats_size(L, E))
        homes = np.tile(HOME, (L, 1))
        config = rt.DecisionConfig(GEOMETRY, model, homes, rank, 1, rows, copy_ms=copy_ms)
        self.decider = rt._Decider(config, self.stats.numpy())
        self.script = script
        self.open_after = open_after  # calls from a scripted apply call to the next window's open
        # The scripted windows' forwards, and (every, target rows) of their checkpoints or None.
        self.forwards, self.checkpoint = forwards, checkpoint
        self.sent = []

    def ask(self, message):
        self.sent.append(message)
        if self.script is None:
            return self.decider.handle(message)
        if message[0] == "window":
            return ("update", self.script(message[1]))
        apply_call = int(message[2][:, rt.ROW.index("copied_call")].max()) + 1
        open_call = apply_call + self.open_after
        check = () if self.checkpoint is None else (self.checkpoint,)
        return ("schedule", message[1] + 1, open_call, apply_call, None, self.forwards, *check)

    def close(self) -> None:
        pass


class Events:
    """Collect one rank's decisions and their later completion events."""

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.records, self.stats = [], []
        self.by_window, self.open_calls = {}, {}

    def __call__(self, event: str, **data) -> None:
        if event == "window":
            self.stats.append(data["stats"].copy())
            self.open_calls[data["window"]] = data["open_call"]
        elif event == "decision":
            record = dict(
                window=data["window"],
                open_call=self.open_calls[data["window"]],
                solved_call=data["call"],
                tables=sorted(data["tables"]),
                moved=data["moved"],
                effect={},
            )
            self.records.append(record)
            self.by_window[data["window"]] = record
        elif event == "copied":
            row = data["rows"][self.rank]
            self.by_window[data["window"]]["copied_call"] = int(row[rt.ROW.index("copied_call")])
        elif event == "scheduled":
            keys = ("apply_call", "plan", "next_open", "forwards")
            self.records[-1].update({key: data[key] for key in keys})
        elif event == "applied":
            self.by_window[data["window"]]["effect"].update(
                dict.fromkeys(data["layers"], data["call"])
            )


def executor_progress(requests: list) -> tuple:
    """The arguments of ``add_request_progress`` for ``requests``, as the executor passes them."""
    return len(requests), lambda start, stop: generation_progress(requests, start, stop)


class _RankRuntime(rt.AdaptiveRuntime):
    waiting: Callable[[], int]


def make_ranks(decisions, clock, copy_delays=(1, 1)):
    group = FakeGroup()
    ranks = []
    for rank, (decision, delay) in enumerate(zip(decisions, copy_delays)):
        buffers = statistics_buffers(L, E, "cpu")
        layers = [FakeLayer(clock, buffers, index) for index in range(L)]
        transport = FakeTransport(clock, delay)
        gather = group.gather(rank)
        tables = torch.zeros(L, TABLE, dtype=torch.int32)
        runtime = _RankRuntime(
            layers, transport, STREAM, decision, gather, "cpu", tables, buffers, None, rank == 0
        )
        runtime._event = Events(rank)
        transport.runtime = runtime

        def waiting(t=transport, r=rank) -> int:
            waiting = group.waiting.get(r)
            return t.waiting() + (1 if waiting and len(waiting[0]) < waiting[1] else 0)

        runtime.waiting = waiting
        ranks.append(runtime)
    _OPEN_RANKS.append(ranks)
    return ranks


# The ranks make_ranks returned that the running test has not closed yet.
_OPEN_RANKS: list[list] = []


CLOSE_DEADLINE_S = 180


def close_ranks(ranks) -> None:
    """Close every rank's runtime concurrently, as the balancer's shutdown does."""
    raised, incomplete = [], []
    deadline = time.monotonic() + CLOSE_DEADLINE_S

    def close(runtime) -> None:
        try:
            while True:
                if runtime.close() is not False:
                    return
                if time.monotonic() >= deadline:
                    incomplete.append(runtime)
                    return
                time.sleep(0.01)
        except BaseException as error:  # noqa: BLE001 - raised in the test's thread below
            raised.append(error)

    closers = [threading.Thread(target=close, args=(runtime,), daemon=True) for runtime in ranks]
    for closer in closers:
        closer.start()
    for closer in closers:
        closer.join(max(deadline - time.monotonic(), 0.0) + 1.0)
    assert not any(closer.is_alive() for closer in closers), "a close did not return"
    assert not any(runtime.worker.is_alive() for runtime in ranks), "a worker outlived its close"
    if raised:  # a close that ended its worker and then failed: not a hang, but no clean close
        raise raised[0]
    assert not incomplete, "a runtime close stayed incomplete"


def test_close_ranks_raises_what_a_close_raised(monkeypatch):
    """A close that raises or stays incomplete fails the test that closes the ranks."""
    worker = SimpleNamespace(is_alive=lambda: False)

    class Runtime:
        def __init__(self, mode: str) -> None:
            self.mode, self.worker = mode, worker

        def close(self) -> bool:
            if self.mode == "raises":
                raise RuntimeError("the decision process did not close")
            return self.mode == "ok"

    close_ranks([Runtime("ok"), Runtime("ok")])
    with pytest.raises(RuntimeError, match="did not close"):
        close_ranks([Runtime("ok"), Runtime("raises")])
    monkeypatch.setattr(sys.modules[__name__], "CLOSE_DEADLINE_S", 0.05)
    with pytest.raises(AssertionError, match="stayed incomplete"):
        close_ranks([Runtime("ok"), Runtime("incomplete")])


def closes_runtimes(test):
    """End the worker threads of the runtimes ``test`` makes before it returns: pytest-threadleak
    judges the test call itself, before any fixture teardown."""

    @functools.wraps(test)
    def closing(*args, **kwargs):
        opened = len(_OPEN_RANKS)
        try:
            return test(*args, **kwargs)
        finally:
            while len(_OPEN_RANKS) > opened:
                ranks = _OPEN_RANKS.pop()
                # A test that stopped early (failed) leaves copies waiting for calls that never come.
                for runtime in ranks:
                    runtime.transport.released.set()
                close_ranks(ranks)

    return closing


def settle(ranks) -> None:
    """Let every worker thread run until its jobs are done or waiting (for the clock or a peer)."""
    deadline = time.monotonic() + 30
    while any(r.worker.jobs.unfinished_tasks > r.waiting() for r in ranks):
        assert time.monotonic() < deadline, [
            (r.worker.jobs.unfinished_tasks, r.waiting()) for r in ranks
        ]
        time.sleep(0.0002)
    for runtime in ranks:
        assert runtime.worker.failure is None, runtime.worker.failure


def run_unsettled(ranks, clock, calls: int) -> None:
    """:func:`run` without requests for ranks whose worker threads may fail: every call waits until
    each worker is done, waiting (for the clock or a peer) or ended."""
    for _ in range(calls):
        for runtime in ranks:
            if runtime.wants_request_progress:
                runtime.add_request_progress(*executor_progress([]))
            runtime.boundary()
        clock[0] = ranks[0].call
        deadline = time.monotonic() + 30
        while any(
            r.worker.is_alive() and r.worker.jobs.unfinished_tasks > r.waiting() for r in ranks
        ):
            assert time.monotonic() < deadline
            time.sleep(0.0002)


def run(ranks, clock, calls: int, requests=((), ())) -> None:
    """Execute per-rank batches and advance the clock after every boundary."""
    for _ in range(calls):
        for runtime, batch in zip(ranks, requests):
            if runtime.wants_request_progress:
                runtime.add_request_progress(*executor_progress([request(*i) for i in batch]))
            runtime.boundary()
        clock[0] = ranks[0].call
        settle(ranks)


def set_statistics(runtime, rows: np.ndarray, forwards: int) -> None:
    for layer, counts in zip(runtime.layers, rows):
        layer.statistics.rows.copy_(torch.from_numpy(counts))
        layer.statistics.forwards.fill_(forwards)


def even_split(rows, layout, geometry, model=None) -> np.ndarray:
    """Shares that split every expert's rows evenly over its copies."""
    copies = np.bincount(layout[layout >= 0], minlength=geometry.num_experts)
    return np.where(layout >= 0, 1.0 / copies[np.maximum(layout, 0)], 0.0)


# The runtime's own functions: a test that spies twice must not spy on its first spy.
REAL_PLAN, REAL_CHOOSE = rt.plan_layout, rt.choose_layers_to_install


def spy(monkeypatch, seen: dict) -> None:
    """Capture decision inputs and use ``FORWARDS`` after the first window."""

    def plan(load, *args):
        seen.setdefault("load", []).append(np.array(load))
        return REAL_PLAN(load, *args)

    def solve(rows, layout, geometry, model=None):
        seen.setdefault("rows", []).append(rows)
        return even_split(rows, layout, geometry)

    def choose(gains, steps_left, copy_cost):
        seen.setdefault("gains", []).append(dict(gains))
        seen.setdefault("steps_left", []).append(steps_left)
        return REAL_CHOOSE(gains, steps_left, copy_cost)

    def window_forwards(rows_per_forward, experts, rows_per_expert):
        seen.setdefault("per_forward", []).append((rows_per_forward, experts))
        return FORWARDS

    monkeypatch.setattr(rt, "plan_layout", plan)
    monkeypatch.setattr(rt, "solve_shares", solve)
    monkeypatch.setattr(rt, "choose_layers_to_install", choose)
    monkeypatch.setattr(rt, "window_forwards", window_forwards)


def spied_ranks(monkeypatch, timed: bool = False, first=None):
    """Observe two in-process deciders after their first statistics window."""
    seen = {}
    clock = [0]
    spy(monkeypatch, seen)
    decisions = [FakeDecision(rank, copy_ms=0.5 if timed else None) for rank in range(R)]
    ranks = make_ranks(decisions, clock)
    run(ranks, clock, 1)
    rows, forwards = first or (np.ones((R, L, E), dtype=np.float32), (1,) * R)
    for runtime, counts, count in zip(ranks, rows, forwards):
        set_statistics(runtime, counts, count)
    while not all(runtime.window == 1 and runtime.close_at is not None for runtime in ranks):
        assert clock[0] < 32, "the second window did not open"
        run(ranks, clock, 1)
    return seen, clock, decisions, ranks


def manager(server_role: str | None = None) -> AdaptiveMoeLoadBalancer:
    config = MoeAdaptiveLoadBalancerConfig(num_slots=R * LOCAL)
    config.setup(ep_rank=0, ep_size=R)
    return AdaptiveMoeLoadBalancer(
        ep_rank=0, ep_size=R, config=config, mapping=None, server_role=server_role
    )


def request(max_new_tokens, decoding_iter, accepted_draft_tokens, dummy=False, beams=1):
    req = LlmRequest(
        request_id=1,
        max_new_tokens=max_new_tokens,
        input_tokens=[7] * 5,
        sampling_config=SamplingConfig(beam_width=beams),
        is_streaming=False,
    )
    for _ in range(decoding_iter * (1 + accepted_draft_tokens)):
        req.add_new_tokens([9] * beams)
    req.py_decoding_iter, req.py_num_accepted_draft_tokens = decoding_iter, accepted_draft_tokens
    req.is_attention_dp_dummy = dummy
    return req


@pytest.mark.parametrize("history", [(1, 4), (4, 1), (1,), (2, 2)])
def test_progress_uses_confirmed_tokens_across_beams_and_recompute(history):
    req = request(20, 0, 0)
    for count in history:
        for _ in range(count):
            req.add_new_token(9, 0)
        req.py_decoding_iter += 1
        req.py_num_accepted_draft_tokens = count - 1
    left = 20 - sum(history)
    assert generation_progress([req], 0, 1) == (left, 1, history[-1])
    req, left = request(20, 3, 0, beams=2), 17
    req.add_new_token(11, 1)
    assert generation_progress([req], 0, 1) == (left - 1, 1, 1)
    for _ in range(left - 1):
        req.add_new_token(11, 1)
    assert generation_progress([req], 0, 1) == (0, 1, 1)
    req.add_new_token(11, 1)
    assert generation_progress([req], 0, 1) == (0, 1, 1)
    req.reset_for_recompute(64)
    assert (req.py_orig_prompt_len, req.py_max_new_tokens) == (5, 20)
    assert generation_progress([req], 0, 1) == (20, 1, 1)
    req.is_cuda_graph_dummy = True
    assert generation_progress([req], 0, 1) == (0, 0, 0)
    req.is_cuda_graph_dummy = False
    req.is_attention_dp_dummy = True
    assert generation_progress([req], 0, 1) == (0, 0, 0)
    req.is_attention_dp_dummy = False
    assert generation_progress([req], 1, 1) == (0, 0, 0)
    req = request(20, 0, 0)
    for _ in range(5):
        req.add_new_token(9, 0)
    req.reset_for_recompute(64)
    assert (req.py_orig_prompt_len, req.py_max_new_tokens) == (10, 15)
    req.add_new_token(9, 0)  # The first token imported by a PD handoff is already confirmed.
    req.py_decoding_iter = 1
    assert generation_progress([req], 0, 1) == (14, 1, 1)


def window_inputs(monkeypatch, forwards=(FORWARDS,) * R):
    seen, clock, decisions, ranks = spied_ranks(monkeypatch)
    rows = np.random.default_rng(7).integers(0, 64, (R, L, E)).astype(np.float32)
    progress = ([(120, 10, 1), (70, 10, 1), (1, 1, 0, True)], [(75, 15, 2)])
    for runtime, counts, count in zip(ranks, rows, forwards):
        set_statistics(runtime, counts, count)
    run(ranks, clock, FORWARDS - 1)
    assert all(runtime.wants_request_progress for runtime in ranks)
    run(ranks, clock, 2, progress)
    return seen, rows, decisions, ranks


@closes_runtimes
def test_a_window_counts_every_ranks_rows_over_its_own_forwards(host_cuda, monkeypatch):
    """Normalize each rank by its own forwards without changing the request budget."""
    base, _, _, base_ranks = window_inputs(monkeypatch)
    seen, rows, _, ranks = window_inputs(monkeypatch, (FORWARDS, FORWARDS + 1))
    expected = rows[0].astype(np.float64) / FORWARDS + rows[1].astype(np.float64) / (FORWARDS + 1)
    # Both ranks plan and solve each layer; their worker calls can interleave.
    for name, per_layer in (("load", R), ("rows", 2 * R)):
        assert sorted(map(list, seen[name])) == sorted(map(list, [*expected] * per_layer))
    last = [runtime._event.records[-1] for runtime in (*ranks, base_ranks[0])]
    for key in ("window", "open_call", "solved_call"):
        assert last[0][key] == last[1][key] == last[2][key]
    # 100 + 50 + 30 tokens remain over 3 requests (the dummy does not count) at 7 / 3 per step.
    assert seen["steps_left"] == base["steps_left"] == [180 / (7 / 3) / 3] * R


@closes_runtimes
def test_the_first_window_lasts_one_call_and_sizes_the_next(host_cuda, monkeypatch):
    """Size future windows from rows per forward; decide only after enough rows."""
    for per_rank, planned in ((ROWS // R - 1, 0), (ROWS // R, R * L)):
        rows = np.full((R, L, E), per_rank, dtype=np.float32)
        seen, _, _, ranks = spied_ranks(monkeypatch, first=(rows, (1,) * R))
        assert len(seen.get("load", [])) == planned
        assert seen["per_forward"] == [(R * per_rank * E, E)] * R
        for runtime in ranks:
            (first,) = runtime._event.records
            # It closed and was gathered at call 1 and decided at call 2.
            assert (first["open_call"], first["solved_call"], first["tables"]) == (0, 2, [])
            assert first["forwards"] == FORWARDS
            assert runtime.close_at - runtime.window_opened_call == FORWARDS


@closes_runtimes
def test_a_rank_without_a_forward_skips_the_window(host_cuda, monkeypatch):
    seen, clock, _, ranks = spied_ranks(monkeypatch)
    for runtime, forwards in zip(ranks, (FORWARDS, 0)):
        set_statistics(runtime, np.ones((L, E), dtype=np.float32), forwards)
    run(ranks, clock, FORWARDS + 4)
    assert "load" not in seen
    last = [runtime._event.records[-1] for runtime in ranks]
    assert all(record["window"] == 1 and record["tables"] == [] for record in last)
    # Nothing was learnt: the next window opens the call after the skipped one's apply call.
    assert [record["next_open"] - record["apply_call"] for record in last] == [1, 1]


def test_layers_not_live_on_every_rank_are_not_planned(monkeypatch):
    seen = {}
    spy(monkeypatch, seen)
    decider = measured_decider()
    window_stats(decider.stats, (), live=[[0, -1], [-1, -1]])  # rank 1 runs no install of layer 0
    decider.committed[:] = [0, -1]
    decider.decide(0)
    assert len(seen["load"]) == 1 and np.array_equal(seen["load"][0], np.full(E, 2 / 8))


def test_copy_items_take_free_slots_from_the_node_first():
    geometry = ExpertGeometry(8, 12, 4)
    old = geometry.home_layout()
    old[11] = 0
    new = old.copy()
    new[[5, 8]] = 0
    assert rt.copy_items(old, new, geometry, 1, 2) == [(2, 0, 0)]
    assert rt.copy_items(old, new, geometry, 2, 2) == [(2, 3, 2)]
    assert rt.copy_items(old, new, geometry, 0, 2) == []
    new[0] = 3
    with pytest.raises(ValueError, match="not free"):
        rt.copy_items(old, new, geometry, 0, 2)


def script(rank, table_of_layer_1=2):
    def update(window):
        tables = {0: np.full(TABLE, 1, np.int32), 1: np.full(TABLE, table_of_layer_1, np.int32)}
        copies = {0: [(4, 0, 0)] if rank else []}
        result = rt.LayoutUpdate(window, copy_items=copies, tables=tables, moved=[0])
        result.digest = result.fingerprint()
        return result

    return update


@pytest.mark.parametrize("delays,open_after", [((1, 5), 4), ((1, 1), 1)])
@closes_runtimes
def test_tables_apply_after_every_rank_copied_and_the_window_opens_as_scheduled(
    host_cuda, delays, open_after
):
    """Apply after the last copy; read schedules before opening their windows."""
    clock = [0]
    decisions = [FakeDecision(rank, script(rank), open_after=open_after) for rank in range(R)]
    ranks = make_ranks(decisions, clock, copy_delays=delays)
    while not all(runtime.window == 1 and runtime.close_at for runtime in ranks):
        assert clock[0] < 32, "the second window did not open"
        run(ranks, clock, 1)
    first = [runtime._event.records[0] for runtime in ranks]
    solved = first[0]["solved_call"]
    copied = [r["copied_call"] for r in first]
    assert first[1]["solved_call"] == solved and copied == [solved + d for d in delays]
    apply = copied[1] + 1
    assert [r["apply_call"] for r in first] == [apply, apply]
    assert [r["effect"] for r in first] == [{0: apply, 1: apply}] * 2
    for runtime, decision, record in zip(ranks, decisions, first):
        assert runtime.tables.tolist() == [[1] * TABLE, [2] * TABLE]
        (stats,) = runtime._event.stats
        assert np.array_equal(stats, decision.stats.numpy())
        assert runtime.window_opened_call == record["next_open"] == apply + open_after
        assert runtime.applied_window.tolist() == [0, 0]
    assert ranks[0].transport.batches == [[]] and ranks[1].transport.batches == [[(0, 4, 0, 0)]]


@closes_runtimes
def test_ranks_that_decided_differently_stop_before_applying(host_cuda):
    """Ranks whose decisions differ (their digests disagree) stop adaptive updates before applying
    any table."""
    update = script(1)(0)
    same_decision_other_rank = script(0)(0)
    other_table = script(1, 3)(0)
    other_moves = script(1)(0)
    other_moves.moved = []
    assert update.fingerprint() == same_decision_other_rank.fingerprint()
    assert update.fingerprint() not in (other_table.fingerprint(), other_moves.fingerprint())
    assert float(update.fingerprint()) == update.fingerprint()  # exact in the float64 row
    clock = [0]
    decisions = [FakeDecision(0, script=script(0)), FakeDecision(1, script=script(1, 3))]
    ranks = make_ranks(decisions, clock)
    run(ranks, clock, 22)
    for runtime in ranks:
        assert "decided window 0 differently" in str(runtime.failure)
        assert not runtime.tables.any() and not runtime.pending_updates
    calls = [runtime.call for runtime in ranks]
    run(ranks, clock, 5)
    assert [runtime.call for runtime in ranks] == calls
    assert all(not runtime.tables.any() for runtime in ranks)


@closes_runtimes
def test_a_failed_worker_stops_adaptive_eplb_and_keeps_the_tables(host_cuda):
    """A worker failure stops adaptive updates at the next boundary and keeps the tables in use."""
    clock = [0]
    ranks = make_ranks([FakeDecision(rank) for rank in range(R)], clock)
    runtime = ranks[0]
    runtime.tables[0] = 7
    before = runtime.tables.clone()
    runtime.worker.failure = RuntimeError("adaptive EPLB decision process exited (1)")
    runtime.boundary()
    assert isinstance(runtime.failure, RuntimeError) and runtime.counters()["enabled"] == 0
    assert torch.equal(runtime.tables, before) and not runtime.wants_request_progress
    runtime.worker.inbox.append(("copied", script(0)(0), np.zeros((R, 4))))
    runtime.boundary()
    assert not runtime.worker.inbox and torch.equal(runtime.tables, before)


@closes_runtimes
def test_two_ranks_move_an_expert_and_apply(host_cuda, monkeypatch):
    """Two real deciders agree on tables and digests, with rank-specific copy items. EP rank 0 logs
    every decision with all its fields, and the counters the iteration statistics report read the
    installs, the bytes copied, the imbalance and that the balancer runs."""
    from tensorrt_llm.logger import logger

    logged = []
    monkeypatch.setattr(logger, "info", lambda msg, *args: logged.append(msg))
    _, clock, decisions, ranks = spied_ranks(monkeypatch, timed=True)
    hot = np.tile([400.0, 400.0] + [1.0] * (E - 2), (L, 1)).astype(np.float32)
    for runtime in ranks:
        set_statistics(runtime, hot, FORWARDS)
    run(ranks, clock, FORWARDS + 12, [[(1000, 10, 0)] * 4] * R)
    decided = [runtime._event.by_window[1] for runtime in ranks]
    assert all(record["moved"] == [0, 1] for record in decided)
    assert decided[0]["apply_call"] == decided[1]["apply_call"]
    # Each GPU takes its share of one replica: GPU 1 a copy of expert 0, and GPU 0, where expert 1
    # is at home and the only GPU left with room, a second copy of it.
    (batch,) = ranks[0].transport.batches
    assert sorted(batch) == [(layer, 4, 0, 1) for layer in range(L)]
    (batch,) = ranks[1].transport.batches
    assert sorted(batch) == [(layer, 4, 0, 0) for layer in range(L)]
    for record, runtime in zip(decided, ranks):
        assert sorted(record["effect"]) == [0, 1] and runtime.tables.any()
        assert runtime.applied_window.tolist() == [1, 1]
        counters = runtime.counters()  # what the executor reports in its iteration statistics
        assert counters["installs"] == 1 and counters["installedLayers"] == 2
        assert counters["windows"] >= 1 and counters["enabled"] == 1
        assert counters["copiedBytes"] == 4 * EXPERT_BYTES and counters["imbalance"] > 1.0
    fields = ("install", "window", "predicted_gain_ms_per_step", "always_on_overhead_ms_per_step")
    fields += ("layers", "moved_layers", "copy_bytes", "imbalance", "state", "reason")
    fields += ("timing_values",)
    lines = [line for line in logged if line.startswith("adaptive EPLB decision: ")]
    decided = [dict(kv.split("=") for kv in line.split(": ", 1)[1].split(", ")) for line in lines]
    assert decided and all(tuple(d) == fields for d in decided)
    assert [d["window"] for d in decided] == [str(w) for w in range(len(decided))]
    assert all(d["reason"] in rt.REASONS for d in decided)
    install = decided[1]
    assert (install["install"], install["layers"], install["moved_layers"]) == ("yes", "2", "2")
    assert install["copy_bytes"] == str(4 * EXPERT_BYTES) and install["reason"] == "install"
    assert decided[0]["state"] == "home" and install["state"] == "enabled"
    assert install["always_on_overhead_ms_per_step"] == "unknown"
    assert float(install["predicted_gain_ms_per_step"]) > 0.0
    assert float(install["imbalance"]) > 1.0 and int(install["timing_values"]) > 0
    for _ in range(2):  # two more windows, gathered after the install
        for runtime in ranks:
            set_statistics(runtime, hot, FORWARDS)
        run(ranks, clock, 22)
    sent = [m[1] for m in decisions[0].sent if m[0] == "window"]
    assert sent == list(range(len(sent))) and len(sent) >= 3
    pending = [m[1].window for m in ranks[0].worker.inbox if m[0] == "update"]  # read next call
    assert [r["window"] for r in ranks[0]._event.records] + pending == sent


def test_no_boundary_runs_while_a_graph_is_captured(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    balancer = manager()
    calls = []
    balancer.runtime = SimpleNamespace(boundary=lambda: calls.append(1))
    balancer.enable_update_weights = True
    balancer.start_iter()
    balancer.end_iter()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    balancer.start_iter()
    assert calls == [1]


def window_stats(stats: np.ndarray, hot=(0, 1), live=-1, remaining=1e5, requests=4) -> np.ndarray:
    """Count 400 hot/1 cold rows per rank over 8 forwards, with 8 accepted tokens per step."""
    stats[:, : L * E] = np.tile(np.where(np.isin(np.arange(E), hot), 400.0, 1.0), L)
    stats[:, L * E : L * (E + 1)] = 8
    stats[:, L * (E + 1) : L * (E + 2)] = live
    totals = L * (E + 2) + rt.FIELDS.index("remaining")
    stats[:, totals : totals + 3] = [remaining, requests, 8]  # remaining, requests, accepted
    return stats


def measured_decider(copy_ms=None, model=MODEL) -> rt._Decider:
    """Rank 0's decider once an earlier window measured the rows per forward."""
    decider = FakeDecision(0, copy_ms=copy_ms, model=model).decider
    decider.next_forwards = FORWARDS
    return decider


def after_window_0(ms=1.0, **window) -> rt._Decider:
    """Replicate hot experts 0/1 at a 0.5 ms prior, then record both copies done at call 10."""
    decider = measured_decider(0.5)
    window_stats(decider.stats, **window)
    assert decider.decide(0).moved == [0, 1]
    decider.schedule(0, np.array([[10, 2, ms, 0]] * R))
    return decider


def test_updates_copy_once_and_a_cost_jump_does_not_hold_back_the_correction(monkeypatch):
    monkeypatch.setattr(rt, "solve_shares", even_split)
    decider = measured_decider(5.0)  # copies of 5 ms per layer, all timed so
    # Window 0 moves both layers in one copy; window 1 plans no layer whose install is not live.
    # A cost jump before the install is live must not be mistaken for steady gain decay.
    for w, (h, live, moved) in enumerate(((0, -1, [0, 1]), (4, -1, []), (4, 0, [0, 1]))):
        window_stats(decider.stats, (h, h + 1), live)
        update = decider.decide(w)
        assert update.moved == moved and sorted(update.copy_items) == moved
        decider.schedule(w, np.array([[10 + 20 * w, len(moved), 5.0 * len(moved), 0]] * R))


def test_a_candidate_must_gain_on_the_previous_window_too(monkeypatch):
    seen = {}
    spy(monkeypatch, seen)
    candidate = np.where(np.arange(R * LOCAL) == LOCAL + 4, 2, HOME)  # expert 2 copied to GPU 1
    monkeypatch.setattr(rt, "plan_layout", lambda *args: SimpleNamespace(layout=candidate))
    decider = measured_decider(0.5)

    def window(number, *hot):
        window_stats(decider.stats, hot)
        return decider.decide(number)

    assert window(0, 6).tables == {}  # GPU 1 is the busiest: the copy would load it further
    assert window(1, 2).tables == {} and max(seen["gains"][-1].values()) < 0  # loses on window 0
    assert sorted(window(2, 2).tables) == [0, 1]  # gains on both windows: installed
    # Expert 6 favors a copy now, but home beats it on the previous window: choose home.
    candidate[:] = np.where(np.arange(R * LOCAL) == 4, 6, HOME)
    assert window(3, *range(E)).tables == {}
    window_stats(decider.stats, range(E), live=2)[:, 6 : L * E : E] = 1600
    update = decider.decide(4)
    assert sorted(update.tables) == [0, 1] and update.moved == []
    assert (decider.layout == HOME).all()


def test_layers_go_home_without_a_copy_once_their_rows_even_out(monkeypatch):
    monkeypatch.setattr(rt, "solve_shares", even_split)
    decider = after_window_0()
    # Even rows make installed replicas cost extra: retire them without a copy.
    for w in (1, 2):
        window_stats(decider.stats, range(E), live=w - 1)
        update = decider.decide(w)
        assert sorted(update.tables) == ([0, 1] if w == 1 else []) and update.moved == []
        assert not update.copy_items and (decider.layout == HOME).all()
        decider.schedule(w, np.array([[10 + 20 * w, 0, 0.0, 0]] * R))


@pytest.mark.parametrize("before,after,ahead", [(40, 2, 0.2), (48, 121.5, 243.0)])
def test_a_draining_batch_prices_the_rows_one_window_ahead(monkeypatch, before, after, ahead):
    monkeypatch.setattr(rt, "solve_shares", even_split)
    decider = after_window_0(requests=before)
    # A rise from 96 to 243 requests is priced at the 243 requests at the close, not carried past them.
    window_stats(decider.stats, live=0, requests=after)
    update = decider.decide(1)
    assert decider.kept[-1][2] == pytest.approx(ahead)
    if after > before:
        return
    # A fall from 80 to 4 requests forecasts too few rows to repay replica weight streams.
    assert sorted(update.tables) == [0, 1] and update.moved == [] and (decider.layout == HOME).all()


def test_shares_solved_again_on_the_installed_layouts_are_published_without_a_copy(monkeypatch):
    decider = after_window_0()  # the share op itself, by rows
    old, installed = decider.shares.copy(), decider.layout.copy()
    # One step left cannot repay copying warm expert 4; refresh the installed shares.
    candidate = np.where(np.arange(R * LOCAL) == 4, 4, HOME)
    monkeypatch.setattr(rt, "plan_layout", lambda *args: SimpleNamespace(layout=candidate))
    window_stats(decider.stats, live=0, remaining=8)[:, 4 : L * E : E] = 200
    update = decider.decide(1)
    assert sorted(update.tables) == [0, 1] and update.moved == [] and not update.copy_items
    assert (decider.layout == installed).all() and not np.array_equal(decider.shares, old)


def test_one_slow_copy_does_not_price_the_next_installs_out(monkeypatch):
    """Copies timed in service price the installs after them, and one slow copy does not price
    every later install out."""
    monkeypatch.setattr(rt, "solve_shares", even_split)
    # Priced at start-up only (no copy timed yet), the correction is judged out of sample.
    decider = measured_decider(0.5)
    window_stats(decider.stats)  # GPU 0's experts 0 and 1 are hot
    assert decider.decide(0).moved == [0, 1]
    window_stats(decider.stats, (4, 5), live=0)  # GPU 1's experts hot
    assert decider.decide(1).moved == [0, 1]
    costs = []
    monkeypatch.setattr(
        rt, "choose_layers_to_install", lambda *args: costs.append(args[2]) or REAL_CHOOSE(*args)
    )
    # 100 steps left; a replica took 0.5 ms at start-up, then window 0's copies took 100 ms (one
    # outlier) or 4 ms. GPU 1's experts hot: the correction still repays.
    for ms in (100.0, 4.0):
        costs.clear()
        decider = after_window_0(ms, remaining=800)
        window_stats(decider.stats, (4, 5), live=0, remaining=800)
        assert decider.decide(1).moved == [0, 1], ms
    decider.schedule(1, np.array([[30, 2, 2.0, 0]] * R))  # 1 ms per replica again
    window_stats(decider.stats, live=1, remaining=8)  # one step left: both copies are past it
    decider.decide(2)
    assert costs[-1] == {layer: 2 * cost for layer, cost in costs[0].items()}


def test_a_long_run_keeps_its_timings_bounded():
    """Every window brings a statistics copy, an install and a copy timing, float32 readings of a GPU
    timer: the decision process keeps their distinct values, not an entry per window, and the
    medians and the install intercept stay those of every reading."""
    stats = np.zeros((R, rt.window_stats_size(L, E)), dtype=np.float32)
    config = rt.DecisionConfig(GEOMETRY, MODEL, np.tile(HOME, (L, 1)), 0, 1, ROWS, copy_ms=0.05)
    decider, tail = rt._Decider(config, stats), L * (E + 2)
    at = {name: tail + i for i, name in enumerate(rt.FIELDS)}
    tick = np.float32(5e-4) * np.arange(1, 9, dtype=np.float32)  # a 0.5 us timer resolution
    rows = np.zeros((R, len(rt.ROW)))
    rows[:, rt.ROW.index("moved")] = 1
    copies, installs, per_replica = [], [], [0.05]
    for w in range(2000):  # every distinct reading by window 64, then 30 times as many windows
        stats[:, at["stats_copy_ms"]], stats[:, at["applied"]] = tick[w % 8], w
        stats[:, at["applied_layers"]], stats[:, at["applied_ms"]] = 1 + w % L, tick[w // 8 % 8]
        rows[:, rt.ROW.index("copy_ms")], rows[:, rt.ROW.index("copied_call")] = tick[w % 5], w
        decider.handle(("window", w))  # no forward counted: the window gives no rows
        # as if the window's decision had copied one replica, with a growth the plan reads
        decider.awaiting_copy[w] = (w, policy.CostGrowth(1.0, L, 1), None, 1)
        decider.handle(("copied", w, rows))
        copies.append(float(tick[w % 8]))
        installs.append((w, 1 + w % L, float(tick[w // 8 % 8])))
        per_replica.append(float(tick[w % 5]))
        if w + 1 in (100, 2000):
            assert decider.timing_values() == len(set(copies)) + len(set(per_replica)) + L
    assert decider.stats_copies.median() == statistics.median(copies)
    assert decider.copy_samples.lower_median() == sorted(per_replica)[(len(per_replica) - 1) // 2]
    want = policy.fixed_install_ms(installs)
    assert policy.fixed_install_ms(decider.install_timings) == pytest.approx(want, rel=1e-12)


def test_decision_process_answers_and_reports_its_failure():
    """The first window holds fewer rows than a decision takes, so it only sizes; the second is a sample
    (PROCESS_ROWS: see its definition)."""
    process = rt.DecisionProcess(
        rt.DecisionConfig(GEOMETRY, MODEL, np.tile(HOME, (L, 1)), 1, 1, PROCESS_ROWS)
    )
    try:
        window_stats(process.stats.numpy())
        # The first window holds fewer rows than a window collects: it only sizes the next ones,
        # to collect them at its 2 x (2 x 400 + 6) / 8 rows per forward.
        kind, update = process.ask(("window", 0))
        assert (kind, update.window, update.empty, update.reason) == ("update", 0, True, "sizing")
        rows = np.array([[10, 0, 0.0, 0], [12, 0, 0.0, 0]])  # ROW of both ranks
        kind, window, open_call, apply_call, plan, forwards = process.ask(("copied", 0, rows))
        assert (kind, window, apply_call, open_call) == ("schedule", 1, 13, 13 + plan.open_after)
        assert forwards == np.ceil(PROCESS_ROWS * E / (2 * (2 * 400 + 6) / 8))
        kind, update = process.ask(("window", 1))
        assert kind == "update" and update.window == 1
        # No copy was timed yet: the best layer alone is installed, to time one.
        assert update.moved == [0] and set(update.tables) == {0}
        assert all(t.dtype == np.int32 and t.size == TABLE for t in update.tables.values())
        with pytest.raises(RuntimeError, match="KeyError"):
            process.ask(("copied", 5, rows))
    finally:
        closed = []
        orig_close = process._conn.close
        process._conn.close = lambda: (closed.append(1), orig_close())
        process.close()
        process.close()
    assert closed == [1]
    with pytest.raises(RuntimeError, match="decision process exited"):
        process.ask(("window", 0))


def test_decision_process_framed_deadline_covers_partial_header_and_body(monkeypatch) -> None:
    import socket
    import struct

    def make_pair(timeout_s: float = 0.15):
        proc = object.__new__(rt.DecisionProcess)
        proc._close_lock = threading.Lock()
        proc.ask_timeout_s = timeout_s
        parent, child = socket.socketpair()
        proc._conn = rt._DecisionSocket(parent)
        proc.process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        return proc, child

    # Partial header and complete header + partial body: readability is not a complete frame.
    for partial in (b"\x00\x00", struct.pack("!i", 20000) + b"x" * 1024):
        proc, peer = make_pair()
        try:
            peer.sendall(partial)
            t0 = time.monotonic()
            with pytest.raises(RuntimeError, match="timed out after 0.15s"):
                proc.ask(("window", 0))
            assert time.monotonic() - t0 < 2.0 and proc.process.poll() == -signal.SIGKILL
        finally:
            peer.close()
            proc.close(kill=True)

    # 3. Partial body followed by peer EOF -> clean exit RuntimeError.
    proc3, peer3 = make_pair(timeout_s=5.0)
    try:
        peer3.sendall(struct.pack("!i", 20000) + b"x" * 512)
        peer3.close()
        with pytest.raises(RuntimeError, match="decision process exited"):
            proc3.ask(("window", 0))
    finally:
        proc3.close(kill=True)

    # 4. Intentional local close while reading partial body converts to GatherStopped via runtime.
    proc4, peer4 = make_pair(timeout_s=5.0)
    stub_rt = object.__new__(rt.AdaptiveRuntime)
    stub_rt.decision = proc4
    stub_rt.leave = threading.Event()
    reading = threading.Event()
    recv_into = proc4._conn.recv_into

    def read(buffer: memoryview) -> int:
        if len(buffer) == 20000 - 256:
            reading.set()  # Header and body fragment consumed; now waiting for the rest.
        return recv_into(buffer)

    def cancel() -> None:
        if reading.wait(2.0):
            stub_rt.leave.set()
            proc4.close(timeout=1.0)

    monkeypatch.setattr(proc4._conn, "recv_into", read)
    closer = threading.Thread(target=cancel)
    closer.start()
    try:
        peer4.sendall(struct.pack("!i", 20000) + b"x" * 256)
        with pytest.raises(rt.GatherStopped) as stopped:
            stub_rt._ask_decision(("window", 0))
        assert reading.is_set() and "process exited" in str(stopped.value.__cause__)
    finally:
        peer4.close()
        closer.join(2.0)
        proc4.close(kill=True)
    assert not closer.is_alive()


def test_shutdown_agrees_over_the_ep_group_then_stops_the_process_and_the_copies():
    calls = []
    for peer_safe, done in ((False, False), (True, True)):
        balancer = manager()
        balancer.runtime = SimpleNamespace(close=lambda: calls.append("close") or True)
        balancer.copy_stream = SimpleNamespace(synchronize=lambda: calls.append("stream"))
        balancer.transport = SimpleNamespace(allgather=lambda vote, p=peer_safe: [vote, p])
        assert balancer.shutdown() is done and balancer.is_shutdown is done
    assert calls == ["close", "stream"]


def wait_for(condition, what: str) -> None:
    deadline = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < deadline, what
        time.sleep(0.001)


@closes_runtimes
def test_a_rank_whose_window_statistics_fail_stops_every_rank(host_cuda):
    """Rank 0's requests' progress raises at window 0's close: it sends a failed statistics row
    instead of leaving rank 1 in the all-gather, and both ranks stop there, asking no decision."""
    clock = [0]
    decisions = [FakeDecision(rank) for rank in range(R)]
    ranks = make_ranks(decisions, clock)
    run(ranks, clock, 1)  # window 0 opens; it closes at the next call

    def progress(start, stop):
        raise RuntimeError("injected progress failure")

    ranks[0].add_request_progress(1, progress)
    ranks[1].add_request_progress(*executor_progress([]))
    for runtime in ranks:
        runtime.boundary()
    wait_for(lambda: not any(r.worker.is_alive() for r in ranks), "a worker waits on")
    run_unsettled(ranks, clock, 1)
    for runtime in ranks:
        assert "statistics of window 0 failed on EP ranks [0]" in str(runtime.failure.__cause__)
    assert "injected progress failure" in repr(ranks[0].failure.__cause__.__cause__)
    assert not any(decision.sent for decision in decisions)


@closes_runtimes
def test_a_rank_whose_copies_fail_stops_every_rank_before_any_table_applies(host_cuda):
    """Rank 1's copies of window 0 raise. It still sends its completion row, with copied_call -1:
    rank 0 does not wait in the all-gather for the group's timeout, and both ranks stop before the
    rows reach the decision process or any table applies."""
    clock = [0]
    decisions = [FakeDecision(rank, script(rank)) for rank in range(R)]
    ranks = make_ranks(decisions, clock)

    def copy(*args):
        raise RuntimeError("injected copy failure")

    ranks[1].transport.copy = copy
    deadline = time.monotonic() + 20
    while not all(runtime.failure for runtime in ranks):
        assert time.monotonic() < deadline, [(r.failure, r.worker.failure) for r in ranks]
        run_unsettled(ranks, clock, 1)
    for runtime in ranks:
        assert "copies of window 0 failed on EP ranks [1]" in str(runtime.failure.__cause__)
        assert not runtime.tables.any() and not runtime.pending_updates
    assert "injected copy failure" in repr(ranks[1].failure.__cause__.__cause__)
    assert not [m for d in decisions for m in d.sent if m[0] == "copied"]


@closes_runtimes
def test_a_stop_logs_what_failed_once(host_cuda, monkeypatch):
    """The stop's one log line carries the failure the worker raised (here the decision process's
    exit status), and the boundaries after it log nothing."""
    from tensorrt_llm.logger import logger

    errors = []
    monkeypatch.setattr(logger, "error", lambda msg, *args: errors.append(msg))
    clock = [0]
    runtime = make_ranks([FakeDecision(rank) for rank in range(R)], clock)[0]
    runtime.worker.failure = RuntimeError("adaptive EPLB decision process exited (1)")
    for _ in range(2):
        runtime.boundary()
    assert len(errors) == 1 and "decision process exited (1)" in errors[0], errors


@closes_runtimes
def test_close_ends_a_worker_that_waits_for_the_decision_process(host_cuda, monkeypatch):
    """A worker that still waits for the decision process's answer after the first wait ends
    within the close: the close ends the process before it waits again."""
    monkeypatch.setattr(rt, "CLOSE_WAIT_S", 0.5)

    class Hung(FakeDecision):
        def __init__(self, rank: int) -> None:
            super().__init__(rank)
            self.asked, self.closed = threading.Event(), threading.Event()

        def ask(self, message):
            self.asked.set()
            self.closed.wait(30)
            raise RuntimeError("adaptive EPLB decision process exited (-15)")

        def close(self) -> None:
            self.closed.set()

    clock = [0]
    ranks = make_ranks([Hung(rank) for rank in range(R)], clock)
    runtime = ranks[0]
    runtime.worker.post(lambda: runtime.decision.ask(("copied", 0, None)))
    wait_for(runtime.decision.asked.is_set, "the worker did not ask")
    runtime.close()
    assert not runtime.worker.is_alive()


def test_a_failed_test_releases_the_copies_its_ranks_wait_on(host_cuda, monkeypatch):
    """The teardown of a test that fails while a copy waits for a call that never comes releases
    the copy, so its ranks' workers end at the close instead of outliving it."""
    monkeypatch.setattr(rt, "CLOSE_WAIT_S", 0.5)
    made = []

    @closes_runtimes
    def failing():
        # The copy is due two calls after the runtime's first (-1), at call 1: the clock stays at 0.
        ranks = make_ranks([FakeDecision(rank) for rank in range(R)], [0], copy_delays=(2, 2))
        made.extend(ranks)
        transport, end = ranks[0].transport, fake_event()
        transport.copy([(0, LOCAL - 1, 1, 0)], STREAM, fake_event(), end)
        ranks[0].worker.post(end.synchronize)
        wait_for(lambda: transport.waiting(), "the copy does not wait")
        raise AssertionError("the test failed while a copy waits")

    with pytest.raises(AssertionError, match="while a copy waits"):
        failing()
    assert made and not any(runtime.worker.is_alive() for runtime in made)


@pytest.mark.parametrize("fails", ["launch", "first_message"])
def test_a_decision_process_that_fails_to_start_releases_what_it_took(monkeypatch, fails):
    """A construction that fails to launch the process, or to send it its first message, closes
    the statistics memory and the sockets, and reaps the process it started."""
    started, popen = [], subprocess.Popen
    sockets, socketpair = [], rt.socket.socketpair
    stats_files = []

    def make_socketpair():
        pair = socketpair()
        sockets.extend(pair)
        return pair

    def launch(argv, **kwargs):
        stats_fd = kwargs["pass_fds"][1]
        stats_files.append(os.fstat(stats_fd))
        if fails == "launch":
            raise OSError("injected launch failure")
        # A stand-in that holds the descriptors passed to it until it is ended.
        started.append(popen([sys.executable, "-c", "import time; time.sleep(120)"], **kwargs))
        return started[-1]

    def fail_send(*args):
        raise BrokenPipeError("injected send failure")

    monkeypatch.setattr(
        rt, "socket", SimpleNamespace(socketpair=make_socketpair, SHUT_RDWR=rt.socket.SHUT_RDWR)
    )
    monkeypatch.setattr(rt.subprocess, "Popen", launch)
    monkeypatch.setattr(rt.DecisionProcess, "_send_frame", staticmethod(fail_send))
    config = rt.DecisionConfig(GEOMETRY, MODEL, np.tile(HOME, (L, 1)), 0, 1, ROWS)
    try:
        with pytest.raises(OSError, match="injected"):
            rt.DecisionProcess(config)
        assert len(sockets) == 2
        assert all(sock.fileno() == -1 for sock in sockets)
        (stats_file,) = stats_files
        # The mapping owns a duplicate of the statistics fd. Check the file identity.
        for fd in os.listdir("/proc/self/fd"):
            with contextlib.suppress(OSError):
                assert not os.path.samestat(os.fstat(int(fd)), stats_file)
        assert all(process.returncode is not None for process in started), "not reaped"
        assert len(started) == (fails == "first_message")
    finally:
        for sock in sockets:
            sock.close()
        for process in started:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_window_numbers_cross_the_float32_integers_exactly():
    """The window statistics are float32, which holds every integer only up to 2**24; window numbers
    pass it within weeks of short windows. Their codes give them back exactly at any window, and a
    code older than WINDOW_CODES windows reads as a later window, never an earlier one."""
    for window in (0, 7, 2**24 - 1, 2**24, 2**24 + 1, 2**25 + 3, 2**40 + 7):
        for back in (0, 1, 2, 3, 1000):
            if back <= window:
                code = np.float32(rt.window_code(window - back))
                assert rt.window_of(np.array([code]), window).tolist() == [window - back]
    codes = np.float32(rt.window_code(np.array([-1.0, 2.0**24 + 1])))
    assert rt.window_of(codes, 2**24 + 2).tolist() == [-1, 2**24 + 1]
    old = np.float32([rt.window_code(3)])
    assert rt.window_of(old, 3 + rt.WINDOW_CODES + 5).tolist() == [3 + rt.WINDOW_CODES]


@closes_runtimes
def test_layers_applied_past_2_to_the_24th_windows_still_replan(host_cuda, monkeypatch):
    """Two ranks applied every layer's tables of window 2**24 + 1, which a float32 does not hold:
    window 2**24 + 2 still plans every layer. With rank 1 still on window 2**24, it plans none."""
    seen = {}
    spy(monkeypatch, seen)
    clock = [0]
    decisions = [FakeDecision(rank) for rank in range(R)]
    ranks = make_ranks(decisions, clock)
    late, hot = 2**24 + 1, np.tile([400.0, 400.0] + [1.0] * (E - 2), (L, 1)).astype(np.float32)
    planned = {}
    for applied in ((late, late), (late, late - 1)):
        seen.clear()
        for runtime, decision, window in zip(ranks, decisions, applied):
            decision.decider.committed[:] = late
            decision.decider.next_forwards = FORWARDS
            runtime.applied_window[:] = window
            set_statistics(runtime, hot, FORWARDS)
            runtime._own_raw.copy_(runtime._storage)  # as a close copies them
        gathers = [
            threading.Thread(target=r._gather_window, args=(None, late + 1), daemon=True)
            for r in ranks
        ]
        for gather in gathers:
            gather.start()
        for gather in gathers:
            gather.join(60)  # FakeGroup's all-gather gives up after 30 s
        assert not any(gather.is_alive() for gather in gathers), "an all-gather did not return"
        planned[applied] = len(seen.get("load", ())) // R
    assert planned == {(late, late): L, (late, late - 1): 0}


_GATHER_TIMEOUT_SCRIPT = """
import os, sys, time
from datetime import timedelta
from types import SimpleNamespace
import numpy as np
import torch
import torch.distributed as dist
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import runtime as rt
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import ep_gather
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import ExpertGeometry, ExpertStatistics, statistics_buffers

rank, store, timeout_s = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
torch.cuda.Event = lambda **kwargs: SimpleNamespace(
    record=lambda stream=None: None, query=lambda: True, synchronize=lambda: None, elapsed_time=lambda end: 0.0)
file_store = dist.FileStore(store, 2)
dist.init_process_group("gloo", store=file_store, rank=rank, world_size=2)
group = dist.new_group([0, 1], backend="gloo", timeout=timedelta(seconds=timeout_s))
if rank == 0:
    stats_store = dist.TCPStore("127.0.0.1", 0, 2, is_master=True, wait_for_workers=False)
    file_store.set("stats_port", str(stats_store.port))
else:
    stats_store = dist.TCPStore("127.0.0.1", int(file_store.get("stats_port")), 2, is_master=False)
experts, layers, table = 8, 2, 2 * (8 + 12)
home = ExpertGeometry(experts, 12, 2).home_layout().tolist()
buffers = statistics_buffers(layers, experts, "cpu")
on = torch.ones(1, dtype=torch.int32)
handles = [SimpleNamespace(expert_count=experts, num_slots=12, home_layout=lambda: home,
                           statistics=ExpertStatistics.of(buffers, i, on)) for i in range(layers)]


class Decision:  # rank 0's decision of window 0 fails; rank 1's publishes a table and moves nothing
    stats, closed = torch.zeros(2, rt.window_stats_size(layers, experts)), False

    def ask(self, message):
        if rank == 0:
            raise KeyError("no decision")
        update = rt.LayoutUpdate(message[1], tables={0: np.full(table, 1, np.int32)})
        update.digest = update.fingerprint()
        return ("update", update)

    def close(self):
        self.closed = True


decision = Decision()
runtime = rt.AdaptiveRuntime(handles, None, None, decision, ep_gather(group, stats_store, 2), "cpu",
                             torch.zeros(layers, table, dtype=torch.int32), buffers)
runtime.boundary()  # window 0 opens
runtime.boundary()  # it closes: both ranks all-gather its statistics
deadline = time.monotonic() + 30
while not runtime.worker.inbox:  # rank 0's failed decision comes as an update too
    assert time.monotonic() < deadline
    time.sleep(0.01)
runtime.boundary()  # both post the install's all-gather; rank 0's ROW carries its failure
while runtime.worker.failure is None:
    assert time.monotonic() < deadline
    time.sleep(0.01)
runtime.boundary()  # the main thread stops on it
error = None
try:
    assert runtime.close() is True
except Exception as exc:
    error = type(exc).__name__
print("failure", runtime.worker.failure, flush=True)
print("closed", error, decision.closed, runtime.worker.is_alive(), runtime.failure is not None, flush=True)
os._exit(0)
"""


def test_a_failed_decision_stops_every_rank_in_the_installs_all_gather(tmp_path):
    """Rank 0's decision process fails to decide window 0. Rank 0 sends the failure in the install's
    ROW all-gather that rank 1 waits in (before, rank 0 stopped without it and rank 1 waited there
    until the gloo group's timeout), so both stop at once. At shutdown every rank closes without an
    error, stops its decision process and ends its worker thread."""
    script = tmp_path / "gather_timeout.py"
    script.write_text(_GATHER_TIMEOUT_SCRIPT)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMIX", "PMI_", "OMPI_"))}
    env["TLLM_DISABLE_MPI"] = "1"
    cmd = [sys.executable, str(script)]
    ranks = []
    try:
        for rank in range(2):
            ranks.append(
                subprocess.Popen(
                    [*cmd, str(rank), str(tmp_path / "store"), "3"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
            )
        outputs = [rank.communicate(timeout=120) for rank in ranks]
    finally:  # kill and reap the process group of each rank
        for process in ranks:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            if process.poll() is None:
                process.communicate()
    for rank, (out, err) in enumerate(outputs):
        # Both stopped on rank 0's failed decision; no error, the decision process closed, and the
        # worker thread ended before the exit.
        assert "the decision of window 0 failed on EP ranks [0]" in out, (
            f"rank {rank}: {out[-2000:]} {err[-4000:]}"
        )
        assert "closed None True False True" in out, f"rank {rank}: {out[-2000:]} {err[-4000:]}"


_EXIT_SCRIPT = """
import atexit, contextlib, os, sys, threading, time
from types import SimpleNamespace
import numpy as np
import torch
import torch.distributed as dist
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import runtime as rt
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import ep_gather
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import (
    ExpertGeometry, TimeModel, statistics_buffers)

rank, store, exiting, peer_joins = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] == "1"
file_store = dist.FileStore(store, 2)
dist.init_process_group("gloo", store=file_store, rank=rank, world_size=2)
if rank == 0:
    stats_store = dist.TCPStore("127.0.0.1", 0, 2, is_master=True, wait_for_workers=False)
    file_store.set("stats_port", str(stats_store.port))
else:
    stats_store = dist.TCPStore("127.0.0.1", int(file_store.get("stats_port")), 2, is_master=False)
send, rows = torch.full((4,), float(rank)), [torch.empty(4) for _ in range(2)]
if rank == 1:  # a peer that reaches the same all-gather while rank 0 exits, or never does
    gather = ep_gather(dist.group.WORLD, stats_store, 2)
    while not os.path.exists(exiting + ".atexit"):  # rank 0 is in its exit handlers
        time.sleep(0.01)
    if peer_joins:
        open(exiting + ".joined", "w").close()
        try:
            gather(send, rows, threading.Event())
        except (rt.GatherStopped, dist.DistError, RuntimeError) as exc:
            expected_stop = isinstance(exc, (rt.GatherStopped, dist.DistError))
            if not expected_stop and "stopped" not in str(exc):
                raise
    while not os.path.exists(exiting + ".done"):  # rank 0 exited
        time.sleep(0.01)
    sys.exit(0)
rt.CLOSE_WAIT_S = 3.0  # longer than a slice of the all-gather's wait
torch.cuda.Event = lambda **kwargs: SimpleNamespace()
geometry = ExpertGeometry(8, 12, 2)
homes = np.tile(geometry.home_layout(), (2, 1))
config = rt.DecisionConfig(geometry, TimeModel(1, 1, 1, 0.5, 1, 128), homes, 0, 1, 512)
decision = rt.DecisionProcess(config)
gather = ep_gather(dist.group.WORLD, stats_store, 2)
runtime = rt.AdaptiveRuntime(
    [None, None], None, None, decision, gather,
    torch.device("cpu"), torch.zeros(2, 40, dtype=torch.int32), statistics_buffers(2, 8, "cpu"))
runtime.worker.post(lambda: runtime.gather(send, rows, runtime.leave))  # it waits in the all-gather
print("decision", decision.process.pid, flush=True)
atexit.register(lambda: open(exiting + ".atexit", "w").close())  # after the runtime's: runs first


class Teardown:
    def __del__(self):  # a load, not an order: the seconds a server spends finalizing its model
        time.sleep(3)


teardown = Teardown()
open(exiting, "w").close()
"""


@pytest.mark.parametrize("peer_joins", ["1", "0"], ids=["peer_joins", "peer_never_joins"])
def test_a_runtime_left_open_ends_its_worker_before_the_interpreter_finalizes(tmp_path, peer_joins):
    """A runtime left open ends its worker thread and decision process before the interpreter
    finalizes, also with an all-gather its peer never joins."""
    script = tmp_path / "exit.py"
    script.write_text(_EXIT_SCRIPT)
    args = [str(tmp_path / "store"), str(tmp_path / "exiting"), peer_joins]
    # Two plain processes: no MPI or PMIx of a launcher, and no core file if one aborts.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMIX", "PMI_", "OMPI_"))}
    env["TLLM_DISABLE_MPI"] = "1"
    run = dict(env=env, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))
    cmd = [sys.executable, str(script)]
    peer = subprocess.Popen([*cmd, "1", *args], **run)
    try:
        done = subprocess.run(
            [*cmd, "0", *args], capture_output=True, text=True, timeout=120, **run
        )
    finally:
        (tmp_path / "exiting.done").touch()  # the peer's last poll: it exits on it
        try:
            peer_status = peer.wait(timeout=60)
        except subprocess.TimeoutExpired:
            peer.kill()
            peer_status = peer.wait()
    assert done.returncode == 0, done.stderr[-4000:]
    assert peer_status == 0, f"the peer exited with {peer_status}"
    assert (tmp_path / "exiting.joined").is_file() == (peer_joins == "1")
    assert "did not end" not in done.stdout + done.stderr
    pid = int(done.stdout.split("decision", 1)[1].split()[0])
    deadline = time.monotonic() + 10
    while os.path.exists(f"/proc/{pid}") and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not os.path.exists(f"/proc/{pid}"), "the decision process outlived its rank"


def _uneven_window_stats(stats: np.ndarray) -> np.ndarray:
    """:func:`window_stats` with rank 0 at 2 x 200 + 6 rows per layer over 8 forwards (50.75 rows per
    forward, the 100-row bucket) and the other ranks at 2 x 400 + 6 (100.75, the 200-row bucket)."""
    window_stats(stats)
    stats[0, : L * E] = np.tile(np.where(np.isin(np.arange(E), (0, 1)), 200.0, 1.0), L)
    return stats


def test_a_window_prices_at_the_scale_of_the_bucket_its_busiest_rank_pads_to(monkeypatch):
    gains = []
    read = MODEL.per_active_slot_us  # the buckets differ in their scales alone
    for scales in ((), ((100.0, 2.0, read, 0.0, False), (200.0, 3.0, read, 0.0, False))):
        seen = {}
        spy(monkeypatch, seen)
        decider = measured_decider(model=dataclasses.replace(MODEL, scales=scales))
        _uneven_window_stats(decider.stats)
        decider.decide(0)
        gains.append(seen["gains"][0])
    # Rank 1's 100.75 rows per forward pad to the 200-row bucket: its scale 3, not rank 0's 2, nor the
    # 2 of the ranks' average 75.75.
    assert gains[0]
    assert gains[1] == pytest.approx({layer: 3.0 * gain for layer, gain in gains[0].items()})
    # That bucket failed its calibration's hold-out check: no trusted model, no decision there,
    # though rank 0's bucket is trusted.
    scales = ((100.0, 2.0, read, 0.0, False), (200.0, 3.0, read, 0.0, False, 8, False))
    decider = measured_decider(model=dataclasses.replace(MODEL, scales=scales))
    _uneven_window_stats(decider.stats)
    layout, shares = decider.layout.copy(), decider.shares.copy()
    update = decider.decide(0)
    # Nothing publishes, not even shares solved again on the layouts in use.
    assert update.reason == "untrusted_calibration" and update.empty and not update.copy_items
    assert np.array_equal(decider.layout, layout) and np.array_equal(decider.shares, shares)


def _launched_window(decider, launches) -> rt._Decider:
    """:func:`window_stats` (100.75 rows per forward on every rank, the 120-row bucket below) with
    each rank's ``(fewest, most)`` launch rows of its counted forwards."""
    window_stats(decider.stats)
    at = L * (E + 2) + rt.FIELDS.index("launch_rows_min")
    decider.stats[:, at : at + 2] = launches
    return decider


_SMALL = (120.0, 2.0, MODEL.per_active_slot_us, 0.0, False)
_LARGE = (200.0, 3.0, MODEL.per_active_slot_us, 0.0, False)


def test_a_window_prices_at_the_bucket_its_forwards_launched_in(monkeypatch):
    """Regression: the busiest rank alternates (each forward one rank runs 60 requests, the other 4),
    so every rank averages 100.75 rows per forward, the 120-row bucket, while every forward
    launched 200 rows, the busiest rank's. The window is priced on the 200-row bucket its forwards
    ran in (a rank that recorded no launch does not count), and decides nothing where that bucket is
    untrusted; without recorded launches it is priced on the average as before."""
    gains = []
    for launches in ((0.0, 0.0), [(0.0, 0.0)] + [(200.0, 200.0)] * (R - 1)):
        seen = {}
        spy(monkeypatch, seen)
        model = dataclasses.replace(MODEL, scales=(_SMALL, _LARGE))
        _launched_window(measured_decider(model=model), launches).decide(0)
        gains.append(seen["gains"][0])
    assert gains[0]
    assert gains[1] == pytest.approx({layer: 1.5 * gain for layer, gain in gains[0].items()})
    untrusted = dataclasses.replace(MODEL, scales=(_SMALL, (*_LARGE, 8, False)))
    averaged = _launched_window(measured_decider(model=untrusted), (0.0, 0.0)).decide(0)
    assert averaged.reason != "untrusted_calibration"  # the average's 120-row bucket is trusted
    decider = _launched_window(measured_decider(model=untrusted), (200.0, 200.0))
    layout, shares = decider.layout.copy(), decider.shares.copy()
    update = decider.decide(0)
    assert update.reason == "untrusted_calibration" and update.empty and not update.copy_items
    assert np.array_equal(decider.layout, layout) and np.array_equal(decider.shares, shares)

    # Disaggregated generation: rank 0 records all 40 global forwards (20 at 120, 20 at 200;
    # certified 1/2:1/2), while rank 1 ran context-only on half and recorded 20 at 120 alone.
    model = dataclasses.replace(MODEL, scales=(_SMALL, _LARGE))
    cert = measured_decider(model=model)
    window_stats(cert.stats)
    cert.stats[0, : L * E] *= 40.0 / 8.0
    cert.stats[1, : L * E] *= 20.0 / 8.0
    cert.stats[0, L * E : L * (E + 1)] = 40.0
    cert.stats[1, L * E : L * (E + 1)] = 20.0
    span_at = L * (E + 2) + rt.FIELDS.index("launch_open")
    at = L * (E + 2) + rt.FIELDS.index("launch_rows_min")
    cert.stats[:, span_at : span_at + 3] = [0.0, 40.0, 40.0]
    p0 = rt.AdaptiveRuntime._launch_range({120.0: 20, 200.0: 20})
    p1 = rt.AdaptiveRuntime._launch_range({120.0: 20})
    cert.stats[0, at : at + len(p0)] = p0
    cert.stats[1, at : at + len(p1)] = p1
    seen_buckets = []
    orig_eval = rt.evaluate_window_gains
    monkeypatch.setattr(
        rt,
        "evaluate_window_gains",
        lambda *a, **kw: (seen_buckets.append(a[5]), orig_eval(*a, **kw))[1],
    )
    assert cert.decide(0).reason == "install"
    assert [w for _, _, w, *_ in seen_buckets[0]] == pytest.approx([0.5, 0.5])

    # Ambiguous 60-call window where each rank recorded 40 forwards -> declined as mixed_buckets.
    amb = measured_decider(model=model)
    window_stats(amb.stats)
    amb.stats[:, : L * E] *= 40.0 / 8.0
    amb.stats[:, L * E : L * (E + 1)] = 40.0
    amb.stats[:, span_at : span_at + 3] = [0.0, 60.0, 60.0]
    amb.stats[:, at : at + len(p0)] = p0
    amb_upd = amb.decide(0)
    assert amb_upd.reason == "mixed_buckets" and amb_upd.empty


@pytest.mark.parametrize(
    ("launches", "reason"),
    [((120.0, 200.0), "mixed_buckets"), ((200.0, 240.0), "beyond_calibration")],
)
def test_a_window_whose_forwards_launched_across_or_past_the_buckets_decides_nothing(
    launches, reason
):
    """Forwards that launched in different calibrated buckets have no one time model, and a forward
    past the largest calibrated bucket (more launches than one) none: the window decides nothing and
    the layouts in use stay."""
    model = dataclasses.replace(MODEL, scales=(_SMALL, _LARGE))
    decider = _launched_window(measured_decider(model=model), launches)
    layout, shares = decider.layout.copy(), decider.shares.copy()
    update = decider.decide(0)
    assert update.reason == reason and update.empty and not update.copy_items
    assert np.array_equal(decider.layout, layout) and np.array_equal(decider.shares, shares)
    assert rt.REASONS[7:] == (
        "beyond_calibration",
        "mixed_buckets",
        "no_kernel_calibration",
    )  # appended: indexes stay


@pytest.mark.parametrize("case", ["untrusted_bucket", "no_bucket_on_the_kernel", "two_kernels"])
def test_a_window_is_priced_on_the_bucket_calibrated_on_the_kernel_its_forwards_launched(
    monkeypatch, case
):
    """Regression (review example): SM103's MegaMoE launch ladder, buckets of 32 and 512 tokens, top-k
    6. Forwards of 192 tokens launch the 256-token kernel, the 32-token bucket's; the 512-token
    bucket ran the 1024-token kernel. With the 32-token fit untrusted and the 512-token one trusted,
    the smallest bucket of at least the launch rows (``TimeModel.at(192 * 6)``) is the trusted
    512-token fit, which a window priced by rows alone takes. By the kernel it launched the window
    decides nothing (``untrusted_calibration``); with the 32-token fit trusted it is priced on it
    (scale 2, not the 512-token bucket's 3: its gains are 1 / 1.5 of the rows-alone window's).
    ``no_bucket_on_the_kernel`` and ``two_kernels`` take a model of two hand-made kernels, the 120-row
    bucket's of up to 160 rows and the 200-row bucket's of 160 to 400: forwards that launched a
    kernel no bucket was calibrated on decide nothing, and forwards that launched both are mixed."""
    if case != "untrusted_bucket":
        launch_rows, launches, reason = {
            "no_bucket_on_the_kernel": (
                ((0.0, 120.0), (160.0, 400.0)),
                (150.0, 150.0),
                "no_kernel_calibration",
            ),
            "two_kernels": (((0.0, 160.0), (160.0, 400.0)), (150.0, 170.0), "mixed_buckets"),
        }[case]
        model = dataclasses.replace(MODEL, scales=(_SMALL, _LARGE), launch_rows=launch_rows)
        decider = _launched_window(measured_decider(model=model), launches)
        layout, shares = decider.layout.copy(), decider.shares.copy()
        update = decider.decide(0)
        assert update.reason == reason and update.empty and not update.copy_items
        assert np.array_equal(decider.layout, layout) and np.array_equal(decider.shares, shares)
        return
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import launch_kernel_rows
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm

    monkeypatch.setattr(mm, "get_sm_version", lambda: 103)
    ladder = mm.TrtllmCutedslMegaMoeNvfp4Impl._resolve_maxt_buckets(4096)
    backend = SimpleNamespace(_maxt_buckets=ladder, tactic_autotune=False)
    select = functools.partial(mm.TrtllmCutedslMegaMoeNvfp4Impl._select_launch_max_tokens, backend)
    assert ladder == [256, 1024, 4096] and [select(t) for t in (32, 192, 512)] == [256, 256, 1024]
    top_k, rows = 6, 192.0 * 6
    identity = dict(top_k=top_k, launch_ladder=ladder, launch_buckets={"32": 256, "512": 1024})
    kernels = launch_kernel_rows(identity, [32, 512])
    assert kernels == ((0.0, 256.0 * top_k), (256.0 * top_k, 1024.0 * top_k))
    read, tile = MODEL.per_active_slot_us, MODEL.tile_rows

    def model(small_trusted: bool, launch_rows=kernels) -> TimeModel:
        small = (32.0 * top_k, 2.0, read, 0.0, False, tile, small_trusted)
        large = (512.0 * top_k, 3.0, read, 0.0, False, tile, True)
        return dataclasses.replace(MODEL, scales=(small, large), launch_rows=launch_rows)

    assert model(False).at(rows).trusted and model(False).at(rows).scale == 3.0
    assert model(False).launch_bucket(rows) == 0
    priced, gains = {}, {}
    for name, time_model in (
        ("untrusted", model(False)),
        ("trusted", model(True)),
        ("rows_alone", model(False, launch_rows=())),  # the lookup before launch_rows
    ):
        seen = {}
        spy(monkeypatch, seen)
        decider = _launched_window(measured_decider(model=time_model), (rows, rows))
        layout, shares = decider.layout.copy(), decider.shares.copy()
        update = decider.decide(0)
        priced[name] = (update.reason, decider.evaluations.model.scale)
        if name == "untrusted":
            assert update.empty and not update.copy_items
            assert np.array_equal(decider.layout, layout) and np.array_equal(decider.shares, shares)
        else:
            gains[name] = seen["gains"][0]
    assert priced["untrusted"][0] == "untrusted_calibration"
    assert priced["trusted"][0] != "untrusted_calibration" and priced["trusted"][1] == 2.0
    assert priced["rows_alone"][0] != "untrusted_calibration" and priced["rows_alone"][1] == 3.0
    assert gains["trusted"]
    assert gains["rows_alone"] == pytest.approx(
        {layer: 1.5 * gain for layer, gain in gains["trusted"].items()}
    )


def test_a_window_whose_ranks_admit_a_request_at_every_call_still_decides(monkeypatch):
    """A rank of a disaggregated generation server that admits a request at every call of a window
    runs only batches with context requests; their generation rows count, so the window has
    forwards on every rank and decides. On an aggregated server those steps count nothing."""
    from _torch.moe.features.adaptive_eplb import adaptive_eplb_reference as reference

    monkeypatch.setattr(torch.ops.trtllm, "adaptive_eplb_route_into", reference.route_into, False)
    monkeypatch.setattr(torch.ops.trtllm, "adaptive_eplb_record", reference.record, False)
    monkeypatch.setattr(rt, "solve_shares", even_split)
    forwards = {}
    for rows in (None, (1, 5)):  # without generation rows: the rule before the fix
        balancer = manager("generation")
        layers = [balancer.add_layer(E, 2, LOCAL) for _ in range(L)]
        for layer in layers:
            layer.prepare_device_state(torch.int64, "cpu")
        # 1 context token, then 4 generation tokens.
        ids = torch.tensor([[7, 6]] + [[0, 1]] * 4, dtype=torch.int32)
        for _ in range(FORWARDS):  # every call of the window admits one request on this rank
            balancer.observe_scheduled_batch(4, False, False, lambda start, stop: (0, 0, 0), rows)
            for layer in layers:
                layer.update_statistic_with_local_ids(ids, True, True)
                layer.route(ids)
        forwards[rows] = [int(layer.statistics.forwards.item()) for layer in layers]
    assert forwards == {None: [0] * L, (1, 5): [FORWARDS] * L}
    aggregated = manager()
    aggregated.add_layer(E, 2, LOCAL).prepare_device_state(torch.int64, "cpu")
    aggregated.observe_scheduled_batch(4, False, False, lambda start, stop: (0, 0, 0), (1, 5))
    assert not aggregated.recording and aggregated.counted_rows is None
    moved = {}
    for rows, counts in forwards.items():
        decider = measured_decider(0.5)
        window_stats(decider.stats)
        decider.stats[0, L * E : L * (E + 1)] = counts  # rank 0 is the admitting rank
        moved[rows] = decider.decide(0).moved
    assert moved == {None: [], (1, 5): [0, 1]}


@closes_runtimes
def test_statistics_count_only_inside_the_windows_the_runtime_schedules(host_cuda, monkeypatch):
    """The recording flag is set from a window's open to its close and clear between windows, on the
    runtime's own schedule; the counts a window closes with equal the counts of always-on recording
    since its open, and the calls between windows count nothing."""
    balancer = manager()
    flag = balancer.recording_flag("cpu")
    balancer.observe_scheduled_batch(4, True, False, lambda start, stop: (0, 0, 0))
    assert balancer.recording and flag.item() == 1, (
        "without a runtime every recorded forward counts"
    )
    seen, clock, _, ranks = spied_ranks(monkeypatch)
    runtime = ranks[0]
    runtime.on_window = balancer._set_window_open
    per_call = torch.arange(E, dtype=torch.float32)
    gated = torch.zeros(E)
    always = torch.zeros(E)
    opened_calls, closed = [], []
    for _ in range(4 * FORWARDS + 8):
        was_open = runtime.close_at is not None
        run(ranks, clock, 1)
        if runtime.close_at is not None and not was_open:
            opened_calls.append(runtime.call)
            gated.zero_()
            always.zero_()
        if was_open and runtime.close_at is None and opened_calls:
            # The window closed at this call: its forwards were the calls since its open.
            closed.append((gated.clone(), always.clone()))
        # The forward of this call: the statistics ops add the routes while the flag is set.
        always += per_call
        if flag.item():
            gated += per_call
        if runtime.close_at is None:
            assert flag.item() == 0, f"call {runtime.call} counts outside a window"
        elif opened_calls:
            assert flag.item() == 1, f"call {runtime.call} of an open window does not count"
    assert opened_calls and closed
    for counted, reference in closed:
        assert torch.equal(counted, reference)
    balancer.observe_scheduled_batch(0, True, False, lambda start, stop: (0, 0, 0))
    assert flag.item() == 0


# ------ A late checkpoint reply: the group's all-gathers and the requests' progress -------------


class LateCarry(deque):
    """A rank's inbox that keeps its first checkpoint's carry until the call ``after`` calls past the
    window's open, where that rank's main thread drains it: a host that consumes its reply late."""

    def __init__(self, runtime, after: int) -> None:
        super().__init__()
        self.runtime, self.after, self.held, self.seen = runtime, after, None, False

    def append(self, message) -> None:  # from the worker thread
        if message[0] == "carry" and not self.seen:
            self.seen, self.held = True, (self.runtime.window_opened_call + self.after, message)
        else:
            super().append(message)

    def release(self, call: int) -> None:
        if self.held is not None and call >= self.held[0]:
            super().append(self.held[1])
            self.held = None


def checkpointed_ranks(every: int, target: float, late_after=None, gather_fails=False):
    """Two ranks whose scripted windows after the first last 12 forwards with a checkpoint every
    ``every`` forwards at ``target`` rows; rank 1 drains its first carry ``late_after`` calls past
    its window's open (None: when it comes). Each rank records the main thread's posts (kind and
    call) and every all-gather it sends; ``gather_fails`` makes every statistics all-gather raise."""
    clock = [0]
    decisions = [
        FakeDecision(rank, rt.LayoutUpdate, forwards=12, checkpoint=(every, target))
        for rank in range(R)
    ]
    ranks = make_ranks(decisions, clock)
    posts, sent, counting = [[] for _ in ranks], [[] for _ in ranks], [False] * R
    for rank, runtime in enumerate(ranks):
        for name, kind in (("_check_window", "CHECK"), ("_close_window", "STATS")):

            def post(*args, method=getattr(runtime, name), kind=kind, r=runtime, out=posts[rank]):
                out.append((kind, r.call))
                method(*args)

            setattr(runtime, name, post)

        def gather(send, rows, leave=None, real=runtime.gather, out=sent[rank]):
            out.append(send.clone())
            if gather_fails and send.dtype == torch.float32:
                raise RuntimeError("injected all-gather failure")
            real(send, rows, leave)

        runtime.gather = gather
        runtime.on_window = lambda open_, r=rank: counting.__setitem__(r, open_)
    if late_after is not None:
        ranks[1].worker.inbox = LateCarry(ranks[1], late_after)
    return clock, decisions, ranks, posts, sent, counting


def serve_calls(ranks, clock, counting, calls: int, progress=None, wait=True) -> None:
    """Run ``calls`` calls. Each forward of an open window counts one row of every expert of every
    layer. The progress a rank asks for is ``progress(call)`` (default: the call, as the tokens
    left), so a statistics row tells the call whose requests it priced."""
    progress = progress or (lambda call: lambda start, stop: (call, 1, 1))
    for _ in range(calls):
        for runtime in ranks:
            if isinstance(runtime.worker.inbox, LateCarry):
                runtime.worker.inbox.release(runtime.call + 1)
            if runtime.wants_request_progress:
                runtime.add_request_progress(1, progress(runtime.call + 1))
            runtime.boundary()
        for rank, runtime in enumerate(ranks):
            if counting[rank]:
                for layer in runtime.layers:
                    layer.statistics.rows.add_(1.0)
                    layer.statistics.forwards.add_(1)
        clock[0] = ranks[0].call
        if wait:
            settle(ranks)


def window_posts(posts: list, opened: int) -> list:
    """A rank's posts from the call ``opened`` on, their calls counted from it."""
    return [(kind, call - opened) for kind, call in posts if call >= opened]


REMAINING = L * (E + 2) + rt.FIELDS.index("remaining")


@closes_runtimes
@pytest.mark.parametrize("late_after", [None, 12], ids=["on_time", "carry_at_close"])
def test_a_late_carry_leaves_every_rank_the_same_all_gathers(host_cuda, late_after):
    """A window of 12 forwards with a checkpoint every 4 (bo-nv's case): rank 1 drains checkpoint
    4's carry at call 12, where its window is due to close. It runs the overdue checkpoint first,
    so both ranks send CHECK, CHECK, then the statistics: at every ordinal the same kind, width and
    dtype. A carry on time keeps the calls of the checkpoints and the close."""
    clock, _, ranks, posts, sent, counting = checkpointed_ranks(4, 1e12, late_after)
    serve_calls(ranks, clock, counting, 50)
    for runtime in ranks:
        assert runtime.failure is None and runtime.worker.failure is None
    opened = next(call for kind, call in posts[0] if kind == "CHECK") - 4
    late = [("CHECK", 4), ("CHECK", 12), ("STATS", 13)]
    on_time = [("CHECK", 4), ("CHECK", 8), ("STATS", 12)]
    window = [window_posts(rank_posts, opened)[:3] for rank_posts in posts]
    if late_after is None:
        assert window == [on_time, on_time]
    else:  # rank 0's carry of checkpoint 8 waits for rank 1's CHECK at 12
        assert window == [[("CHECK", 4), ("CHECK", 8), ("STATS", 13)], late]
    k = min(len(p) for p in posts)
    assert k >= 6 and [x for x, _ in posts[0][:k]] == [x for x, _ in posts[1][:k]]
    n = min(len(s) for s in sent)
    assert n >= 8, "two windows' all-gathers ran"
    kinds = [[(tuple(t.shape), t.dtype) for t in s[:n]] for s in sent]
    assert kinds[0] == kinds[1]


@closes_runtimes
def test_a_checkpoint_after_a_late_carry_decides_on_the_scheduled_forwards(host_cuda):
    """When the overdue checkpoint decides, every rank asks for the decision of the window at the
    forwards the checkpoint was scheduled at (8), not at the call a rank ran it (12), and prices
    the requests of the call it ran at."""
    # One row of each of the 8 experts per forward: 32 rows a rank at checkpoint 4. Rank 0 checks
    # at 8 (32 recent rows), rank 1 at 12 (64): 96 recent rows reach the target, 64 do not.
    clock, decisions, ranks, posts, sent, counting = checkpointed_ranks(4, 80.0, late_after=12)
    serve_calls(ranks, clock, counting, 30)
    assert all(runtime.failure is None for runtime in ranks)
    asked = [[m for m in d.sent if m[0] == "window" and m[1] == 1] for d in decisions]
    assert asked == [[("window", 1, 8)], [("window", 1, 8)]]
    opened = next(call for kind, call in posts[0] if kind == "CHECK") - 4
    assert [window_posts(p, opened)[:2] for p in posts] == [
        [("CHECK", 4), ("CHECK", 8)],
        [("CHECK", 4), ("CHECK", 12)],
    ]
    priced = [[float(t[REMAINING]) for t in s if t.dtype == torch.float32][1] for s in sent]
    assert priced == [opened + 8, opened + 12]


@closes_runtimes
def test_a_checkpoint_made_due_by_a_late_carry_prices_its_own_calls_requests(host_cuda):
    """A checkpoint every 2 forwards; rank 1 drains checkpoint 2's carry at call 4, when checkpoint
    4 is due, and that checkpoint decides. Its requests are those of call 4 on both ranks, not the
    ones kept for checkpoint 2 (trtllm's case): while a verdict is on its way, every call asks."""
    clock, decisions, ranks, posts, sent, counting = checkpointed_ranks(2, 48.0, late_after=4)
    serve_calls(ranks, clock, counting, 30)
    assert all(runtime.failure is None for runtime in ranks)
    opened = next(call for kind, call in posts[0] if kind == "CHECK") - 2
    assert [window_posts(p, opened)[:2] for p in posts] == [[("CHECK", 2), ("CHECK", 4)]] * 2
    asked = [[m for m in d.sent if m[0] == "window" and m[1] == 1] for d in decisions]
    assert asked == [[("window", 1, 4)]] * 2
    priced = [[float(t[REMAINING]) for t in s if t.dtype == torch.float32][1] for s in sent]
    assert priced == [opened + 4] * 2


class _Request:
    """Stands in for a generation request a step's progress reads."""


def _holding(request):
    return lambda call: lambda start, stop, request=request: (call, 1, 1)


@closes_runtimes
def test_the_runtime_keeps_no_requests_past_the_call_they_were_given_for(host_cuda):
    """The requests a close priced are free once its job ran, on an idle runtime (no later call
    gives others), and so are those given for a call that posts nothing."""
    clock, _, ranks, _, _, counting = checkpointed_ranks(4, 1e12)
    request = _Request()
    finished = weakref.ref(request)
    serve_calls(ranks, clock, counting, 2, progress=_holding(request))  # window 0 closes at 1
    assert ranks[0].closed_windows == 1
    del request
    gc.collect()
    assert finished() is None, "a closed window's requests outlived its job"
    request = _Request()
    finished = weakref.ref(request)
    for runtime in ranks:  # given for a call that neither closes nor checks
        runtime.add_request_progress(1, _holding(request)(runtime.call + 1))
    serve_calls(ranks, clock, counting, 1)
    del request
    gc.collect()
    assert finished() is None, "requests given for a call outlived it"


@closes_runtimes
def test_a_runtime_that_stops_inside_a_call_keeps_none_of_its_callers_requests(host_cuda):
    """The call that stops the runtime runs inside the decoder's forward, whose locals hold the
    step's requests. They are free once that forward returns: the kept failure's traceback reached
    them through its first frame's ``f_back`` (trtllm's case), and the runtime keeps no traceback."""
    clock, _, ranks, _, _, counting = checkpointed_ranks(4, 1e12, gather_fails=True)
    serve_calls(ranks, clock, counting, 2, wait=False)
    for runtime in ranks:
        runtime.worker.join(timeout=30)
        assert not runtime.worker.is_alive() and runtime.worker.failure is not None

    def forward(runtime, requests):  # the step's requests are this frame's locals, as in run_model
        runtime.boundary()

    request = _Request()
    finished = weakref.ref(request)
    for runtime in ranks:
        forward(runtime, [request])
    assert all(runtime.failure is not None for runtime in ranks)
    del request
    gc.collect()
    assert finished() is None, "a stopped runtime's failure reaches its callers' requests"


@closes_runtimes
def test_a_stopped_runtime_keeps_no_requests(host_cuda):
    """A worker that fails in the statistics all-gather of a close stops the runtime on the next
    call. Neither the runtime nor the failure it keeps (its frames) holds the close's requests."""
    clock, _, ranks, _, _, counting = checkpointed_ranks(4, 1e12, gather_fails=True)
    request = _Request()
    finished = weakref.ref(request)
    serve_calls(ranks, clock, counting, 2, progress=_holding(request), wait=False)
    for runtime in ranks:
        runtime.worker.join(timeout=30)
        assert not runtime.worker.is_alive() and runtime.worker.failure is not None
    serve_calls(ranks, clock, counting, 1, wait=False)
    assert all(runtime.failure is not None for runtime in ranks)
    del request
    gc.collect()
    assert finished() is None, "a stopped runtime's failure holds the requests"


@closes_runtimes
def test_a_close_prices_the_progress_as_its_call_left_the_requests(host_cuda):
    """The requests' progress is read at the call that closes the window, on the thread that runs
    the call: a request the sampler moves on after that call, before the worker's all-gather,
    leaves the priced progress as it was."""
    clock, _, ranks, _, sent, counting = checkpointed_ranks(4, 1e12)
    left, on_main = [100], []

    def progress(call):
        def read(start, stop):
            on_main.append(threading.current_thread() is threading.main_thread())
            return (left[0], 1, 1)

        return read

    serve_calls(ranks, clock, counting, 2, progress=progress, wait=False)  # window 0 closes at 1
    left[0] = 7  # the sampler moves the requests on
    settle(ranks)
    assert on_main and all(on_main), "the progress was read off the call's thread"
    priced = [[float(t[REMAINING]) for t in s if t.dtype == torch.float32][0] for s in sent]
    assert priced == [100.0] * 2


@closes_runtimes
def test_a_window_carries_the_launch_rows_of_the_forwards_it_counted(host_cuda):
    """The balancer gives each counted forward's launch rows (``observe_launch``); a rank's window
    statistics carry the fewest and most of the forwards its window counted, through checkpoints
    that count on, and none of a forward outside the window or of an earlier window."""
    clock, _, ranks, posts, sent, counting = checkpointed_ranks(4, 1e12)
    given = [[] for _ in ranks]  # per rank: (call, launch rows, whether the window counted it)
    for _ in range(40):
        for rank, runtime in enumerate(ranks):
            if runtime.wants_request_progress:
                runtime.add_request_progress(1, lambda start, stop: (1, 1, 1))
            rows = 8.0 * (runtime.call + 1)  # grows every call: each window's range is its own
            runtime.observe_launch(rows)
            runtime.boundary()
            given[rank].append((runtime.call, rows, counting[rank]))
        for rank, runtime in enumerate(ranks):
            if counting[rank]:
                for layer in runtime.layers:
                    layer.statistics.rows.add_(1.0)
                    layer.statistics.forwards.add_(1)
        clock[0] = ranks[0].call
        settle(ranks)
    at = L * (E + 2) + rt.FIELDS.index("launch_rows_min")
    checked = 0
    for rank in range(R):
        closes = [call for kind, call in posts[rank] if kind == "STATS"]
        stats = [t for t in sent[rank] if t.dtype == torch.float32]
        for close, sent_stats in zip(closes, stats):
            counted = []  # the forwards counted up to the close, back to the window's open
            for call, rows, counts in reversed([g for g in given[rank] if g[0] < close]):
                if not counts:
                    break
                counted.append(rows)
            expected = (min(counted), max(counted)) if counted else (0.0, 0.0)
            assert tuple(sent_stats[at : at + 2].tolist()) == expected, (rank, close)
            hist: dict[float, int] = {}
            for rows in counted:
                hist[rows] = hist.get(rows, 0) + 1
            want_packed = rt.AdaptiveRuntime._launch_range(hist)
            assert tuple(sent_stats[at : at + len(want_packed)].tolist()) == want_packed
            checked += bool(counted)
    assert checked >= 2 * R, "windows with counted forwards were checked"

    # Checkpoint 1 carries ({64: 3, 128: 1}); Checkpoint 2 closes on "recent" ({64: 1, 128: 3})
    # using the same two launch sizes with different counts so pre-checkpoint counts cannot leak.
    clock2, _, ranks2, _, sent2, counting2 = checkpointed_ranks(4, 100.0)
    win1_seq = iter([(64.0, 1.0)] * 3 + [(128.0, 1.0)] + [(64.0, 4.0)] + [(128.0, 4.0)] * 3)
    for _ in range(25):
        if len([t for t in sent2[0] if t.dtype == torch.float32]) >= 2:
            break
        in_win1 = ranks2[0].window == 1 and (
            ranks2[0].close_at is not None or ranks2[0].open_at == ranks2[0].call
        )
        rows_val, add_val = next(win1_seq, (64.0, 1.0)) if in_win1 else (64.0, 1.0)
        for runtime in ranks2:
            if runtime.wants_request_progress:
                runtime.add_request_progress(1, lambda start, stop: (1, 1, 1))
            runtime.observe_launch(rows_val)
            runtime.boundary()
        for rank, runtime in enumerate(ranks2):
            if counting2[rank]:
                for layer in runtime.layers:
                    layer.statistics.rows.add_(add_val)
                    layer.statistics.forwards.add_(1)
        clock2[0] = ranks2[0].call
        settle(ranks2)
    for rank in range(R):
        win1_stats = [t for t in sent2[rank] if t.dtype == torch.float32][1]
        want_recent = rt.AdaptiveRuntime._launch_range({64.0: 1, 128.0: 3})
        got_recent = tuple(win1_stats[at : at + len(want_recent) + 2].tolist())
        assert got_recent == (*want_recent, 0.0, 0.0)


def _failing_read(request):
    """A progress read that fails with an error holding ``request``, as an ``AttributeError`` from
    ``generation_progress`` holds the object in ``obj``."""

    def progress(call):
        def read(start, stop, request=request):
            raise AttributeError("generation_progress", name="generation_progress", obj=request)

        return read

    return progress


@closes_runtimes
def test_a_failed_progress_read_stops_every_rank_and_keeps_no_request(host_cuda):
    """A close whose progress read fails sends a failed statistics row, and every rank stops on it.
    Neither the failure a rank keeps nor its causes hold the request the read's error referred to."""
    clock, _, ranks, _, _, counting = checkpointed_ranks(4, 1e12)
    request = _Request()
    finished = weakref.ref(request)
    serve_calls(ranks, clock, counting, 2, progress=_failing_read(request), wait=False)
    for runtime in ranks:
        runtime.worker.join(timeout=30)
        assert not runtime.worker.is_alive() and runtime.worker.failure is not None
    serve_calls(ranks, clock, counting, 1, wait=False)
    assert all(runtime.failure is not None for runtime in ranks)
    del request
    gc.collect()
    assert finished() is None, "a failed progress read's error holds the request"
    assert "the progress read failed: AttributeError" in str(ranks[0].worker.failure.__cause__)


@pytest.mark.parametrize("pending", ["gpu_event", "all_gather"])
@closes_runtimes
def test_a_close_whose_worker_outlives_it_stays_incomplete_until_the_worker_ends(
    host_cuda, monkeypatch, pending
):
    """A worker still running past ``CLOSE_WAIT_S`` or an interrupted gloo work still pending in the
    group leaves ``close()`` incomplete (False, exit hook kept) until it completes."""
    monkeypatch.setattr(rt, "CLOSE_WAIT_S", 0.2)
    ranks = make_ranks([FakeDecision(rank) for rank in range(R)], [0])
    runtime, unhooked = ranks[0], []
    monkeypatch.setattr(rt.atexit, "unregister", unhooked.append)
    completed = threading.Event()
    if pending == "gpu_event":
        runtime.worker.post(lambda: completed.wait(30))
    else:

        def gather(send, rows, leave):
            leave.wait(10)
            raise rt.GatherStopped("statistics gather stopped")

        gather.pending_work = lambda: not completed.is_set()
        runtime.gather = gather
        runtime.worker.post(
            lambda: runtime._gather(torch.zeros(4), [torch.empty(4) for _ in range(R)])
        )
    assert runtime.close() is False and not runtime._closed and unhooked == []
    if pending == "all_gather":
        assert not runtime.worker.is_alive() and runtime.worker.failure is None
        assert runtime.close() is False  # gloo work still pending
    completed.set()
    if pending == "gpu_event":
        runtime.worker.join(timeout=30)
    assert runtime.close() is True and unhooked == [runtime.close]


_FAULT_SCRIPT = """
import contextlib, gc, os, signal, sys, threading, time
from datetime import timedelta
import numpy as np

rank, store_path, files, unittest, scenario = sys.argv[1:6]
rank = int(rank)
sys.path.insert(0, unittest)
import torch
import torch.distributed as dist
from _torch.moe.features.adaptive_eplb import test_adaptive_eplb_runtime as t
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import balancer, runtime as rt

torch.cuda.Event = t.fake_event
torch.cuda.Stream = lambda *args, **kwargs: t.STREAM
torch.cuda.stream = lambda stream: contextlib.nullcontext()
torch.cuda.is_current_stream_capturing = lambda: False
balancer.STATS_GROUP_TIMEOUT = timedelta(seconds=10)
rt.CLOSE_WAIT_S = 0.5 if scenario == "ask_timeout_row_neg2" else 2.0
rt.GATHER_SLICE_S = 0.05


def touch(name, text=""):
    target = os.path.join(files, name)
    tmp = f"{target}.{rank}.{os.getpid()}.tmp"
    with open(tmp, "w") as handle:
        handle.write(text)
    os.replace(tmp, target)


def wait_file(name, seconds=20.0):
    path = os.path.join(files, name)
    deadline = time.monotonic() + seconds
    while not os.path.exists(path):
        assert time.monotonic() < deadline, f"rank {rank}: timed out waiting for {name}"
        time.sleep(0.01)
    with open(path) as handle:
        return handle.read()


class Hung(t.FakeDecision):
    def __init__(self, r):
        super().__init__(r)
        self.asked, self.closed = threading.Event(), threading.Event()

    def ask(self, message):
        self.asked.set()
        self.closed.wait(30)
        raise RuntimeError("adaptive EPLB decision process exited (-15)")

    def close(self):
        self.closed.set()


file_store = dist.FileStore(store_path, 2)
dist.init_process_group("gloo", store=file_store, rank=rank, world_size=2,
                        timeout=timedelta(seconds=30))
group = balancer.statistics_group([0, 1])
if scenario == "peer_sigstop_master":
    balancer.STATS_STORE_TIMEOUT = timedelta(milliseconds=400)
store_timeout = min(balancer.STATS_STORE_TIMEOUT, balancer.STATS_GROUP_TIMEOUT)
if rank == 0:
    stats_store = dist.TCPStore("127.0.0.1", 0, 2, is_master=True,
                                timeout=store_timeout, wait_for_workers=False)
    file_store.set("stats_port", str(stats_store.port))
else:
    stats_store = dist.TCPStore("127.0.0.1", int(file_store.get("stats_port")), 2,
                                is_master=False, timeout=store_timeout)
warn_s = 0.05 if scenario == "stall_warning" else balancer.STATS_WARN_AFTER_S
warnings = []
orig_warn = balancer.logger.warning


def record_warn(msg, *a, **k):
    text = str(msg)
    warnings.append(text)
    orig_warn(msg, *a, **k)
    if scenario == "stall_warning" and rank == 0 and "statistics all-gather 0 has waited " in text:
        touch("warned0")


balancer.logger.warning = record_warn
gather = balancer.ep_gather(group, stats_store, 2, warn_after_s=warn_s)
clock = [0]
if scenario == "ask_timeout_row_neg2":
    homes = np.tile(t.HOME, (t.L, 1))
    config = rt.DecisionConfig(t.GEOMETRY, t.MODEL, homes, rank, 1, t.PROCESS_ROWS)
    decision = rt.DecisionProcess(config, ask_timeout_s=0.3 if rank == 0 else 30.0)
elif scenario == "peer_alive_close" and rank == 0:
    decision = Hung(rank)
else:
    decision = t.FakeDecision(rank)
buffers = t.statistics_buffers(t.L, t.E, "cpu")
layers = [t.FakeLayer(clock, buffers, index) for index in range(t.L)]
transport = t.FakeTransport(clock)
tables = torch.zeros(t.L, t.TABLE, dtype=torch.int32)
runtime = rt.AdaptiveRuntime(layers, transport, t.STREAM, decision, gather, "cpu", tables, buffers,
                             None, rank == 0)
runtime._event = t.Events(rank)
transport.runtime = runtime
dist.barrier()


def call():
    if runtime.wants_request_progress:
        runtime.add_request_progress(*t.executor_progress([]))
    runtime.boundary()
    clock[0] = runtime.call


if scenario == "peer_alive_close":
    call()  # call 0 opens window 0
    call()  # call 1 closes window 0
    if rank == 0:
        assert decision.asked.wait(15), "rank 0 did not ask"
        wait_file("closed1")
        assert runtime.close() is True and not runtime.worker.is_alive()
        wait_file("done")
        os._exit(0)
    t.wait_for(lambda: runtime.worker.inbox or runtime.worker.failure, "rank 1 did not decide")
    transport.released.set()
    call()  # call 2 posts install ROW gather s=1 that rank 0 never joins
    t.wait_for(lambda: stats_store.check(["a/1"]), "rank 1 did not arrive at s=1")
    t0 = time.monotonic()
    assert runtime.close() is True
    assert time.monotonic() - t0 < 2.0 and runtime.worker.failure is None
    touch("closed1")
    t0 = time.monotonic()
    dist.destroy_process_group(group)
    transport.runtime = None
    del runtime, group, gather, stats_store
    gc.collect()
    assert time.monotonic() - t0 < 5.0
    print("OK peer_alive_close", flush=True)
    touch("done")
elif scenario in ("peer_sigkill_worker", "peer_sigkill_master", "peer_sigstop_master"):
    victim = 1 if scenario == "peer_sigkill_worker" else 0
    stop_signal = signal.SIGSTOP if scenario == "peer_sigstop_master" else signal.SIGKILL
    call()  # call 0 opens window 0
    if rank != victim:
        call()  # survivor posts window 0 stats gather s=0 and blocks on TCPStore
    if rank == victim:
        t.wait_for(lambda: stats_store.check(["a/0"]), "survivor did not arrive at s=0")
        touch("victim_pid", str(os.getpid()))
        os.kill(os.getpid(), stop_signal)
    pid = int(wait_file("victim_pid"))
    deadline = time.monotonic() + 10.0
    try:
        if scenario == "peer_sigstop_master":
            while True:
                with contextlib.suppress(OSError):
                    if "State:\\tT" in open(f"/proc/{pid}/status").read():
                        break
                assert time.monotonic() < deadline, "master did not enter stopped state"
                time.sleep(0.01)
        else:
            while os.path.exists(f"/proc/{pid}"):
                with contextlib.suppress(OSError):
                    if "State:\\tZ" in open(f"/proc/{pid}/status").read():
                        break
                assert time.monotonic() < deadline, "victim still alive"
                time.sleep(0.01)
        t0 = time.monotonic()
        assert runtime.close() is True
        assert time.monotonic() - t0 < (4.0 if scenario == "peer_sigstop_master" else 2.0)
        assert not runtime.worker.is_alive()
        if scenario == "peer_sigkill_worker":
            assert runtime.worker.failure is None
        else:
            ok_err = runtime.worker.failure is None or isinstance(
                runtime.worker.failure, dist.DistError
            )
            assert ok_err, runtime.worker.failure
    finally:
        if scenario == "peer_sigstop_master":
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
    print(f"OK {scenario}", flush=True)
elif scenario == "ask_timeout_row_neg2":
    call()  # call 0 opens window 0
    if rank == 0:
        os.kill(decision.process.pid, signal.SIGSTOP)
    call()  # call 1 closes window 0; rank 0's ask times out after 0.3s -> LayoutUpdate(failure=...)
    t.wait_for(lambda: runtime.worker.inbox or runtime.worker.failure, "window 0 did not finish")
    call()  # call 2 posts install ROW gather; rank 0 sends copied_call = -2
    t.wait_for(lambda: runtime.worker.failure is not None, "worker did not stop on ROW -2")
    call()  # call 3 transitions runtime into _stop
    assert "the decision of window 0 failed on EP ranks [0]" in str(runtime.worker.failure)
    if rank == 0:
        assert "timed out after 0.3s" in str(runtime.worker.failure.__cause__)
        assert decision.process.poll() is not None
    assert runtime.failure is not None and runtime.counters()["enabled"] == 0
    assert runtime.close() is True and not runtime.worker.is_alive()
    dist.destroy_process_group(group)
    print(f"OK ask_timeout_row_neg2 rank={rank}", flush=True)
elif scenario == "slow_checkpoint_close":
    call()  # call 0 opens window 0
    runtime.checkpoint_every, runtime.checkpoint_target = 1, 1e9
    runtime.next_checkpoint, runtime.close_at = 1, 4
    if rank == 1:
        entered = threading.Event()

        def slow_sync():
            entered.set()
            assert runtime.leave.wait(10.0), "rank 1 sync released before cancellation"
            wait_file("r0_closing")

        runtime._stats_copy_end.synchronize = slow_sync
    call()  # call 1 triggers _check_window -> _checkpoint
    if rank == 0:
        t.wait_for(lambda: stats_store.check(["a/0"]), "rank 0 did not enter checkpoint gather")
        touch("r0_in_gather")
        wait_file("r1_in_sync")
    else:
        assert entered.wait(10), "rank 1 did not enter slow checkpoint sync"
        touch("r1_in_sync")
        wait_file("r0_in_gather")
    t0 = time.monotonic()
    if rank == 0:
        assert runtime.close() is True
        touch("r0_closing")
    else:
        assert runtime.close() is True
    assert time.monotonic() - t0 < 2.0
    assert not runtime.worker.is_alive() and runtime.worker.failure is None
    dist.destroy_process_group(group)
    print(f"OK slow_checkpoint_close rank={rank}", flush=True)
elif scenario == "stall_warning":
    if rank == 0:
        call()
        call()  # rank 0 enters s=0 while rank 1 stalls
    else:
        t.wait_for(lambda: stats_store.check(["a/0"]), "rank 0 did not arrive at s=0")
        wait_file("warned0", seconds=10.0)
        call()
        call()
    t.wait_for(lambda: runtime.worker.inbox or runtime.worker.failure, "window 0 did not decide")
    assert runtime.worker.failure is None and len(runtime.worker.inbox) == 1
    if rank == 0:
        matched = [w for w in warnings if "statistics all-gather 0 has waited " in w]
        assert len(matched) == 1, warnings
    assert runtime.close() is True
    dist.destroy_process_group(group)
    print(f"OK stall_warning rank={rank}", flush=True)
elif scenario == "staggered_multi_window":
    transport.released.set()
    deadline = time.monotonic() + 15.0

    def advance_until(done):
        while not done():
            assert runtime.worker.failure is None, runtime.worker.failure
            assert time.monotonic() < deadline, (
                f"rank {rank} stuck: call={runtime.call} window={runtime.window} "
                f"closed={runtime.closed_windows} tasks={runtime.worker.jobs.unfinished_tasks}"
            )
            if runtime.worker.jobs.unfinished_tasks and not runtime.worker.inbox:
                time.sleep(0.002)
            else:
                call()

    for w in range(1, 7):
        if rank == 1:
            time.sleep(0.015)
        advance_until(lambda w=w: runtime.closed_windows >= w)
    advance_until(
        lambda: runtime.window >= 6
        and not runtime.worker.jobs.unfinished_tasks
        and not runtime.worker.inbox
    )
    assert runtime.closed_windows >= 6 and runtime.decided >= 6
    assert runtime.close() is True and runtime.worker.failure is None
    dist.destroy_process_group(group)
    print(f"OK staggered_multi_window rank={rank}", flush=True)
os._exit(0)
"""


@pytest.mark.parametrize(
    "scenario",
    [
        "peer_alive_close",
        "peer_sigkill_worker",
        "peer_sigkill_master",
        "peer_sigstop_master",
        "ask_timeout_row_neg2",
        "slow_checkpoint_close",
        "stall_warning",
        "staggered_multi_window",
    ],
)
def test_statistics_gather_and_shutdown_fault_scenarios(tmp_path, scenario):
    """Real two-process gloo + TCPStore fault injection covering cooperative shutdown with a live
    peer, SIGKILL of worker or master peer, bounded DecisionProcess.ask timeout propagating ROW -2,
    slow _checkpoint cancellation before gloo all_gather, and single-rank stall warning."""
    script = tmp_path / "fault.py"
    script.write_text(_FAULT_SCRIPT)
    files = tmp_path / "files"
    files.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMIX", "PMI_", "OMPI_"))}
    env["TLLM_DISABLE_MPI"] = "1"
    unittest = str(Path(__file__).resolve().parents[4])
    args = [str(tmp_path / "store"), str(files), unittest, scenario]
    ranks = []
    try:
        for rank in range(2):
            ranks.append(
                subprocess.Popen(
                    [sys.executable, str(script), str(rank), *args],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
            )
        outputs = [rank.communicate(timeout=45) for rank in ranks]
    finally:  # kill and reap the entire process group (including any child DecisionProcess)
        for process in ranks:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            if process.poll() is None:
                process.communicate()
    (out0, err0), (out1, err1) = outputs
    diag = (
        f"r0=({ranks[0].returncode}) {out0[-1500:]} {err0[-2500:]}\n"
        f"r1=({ranks[1].returncode}) {out1[-1500:]} {err1[-2500:]}"
    )
    if scenario == "peer_alive_close":
        assert ranks[0].returncode == 0 and ranks[1].returncode == 0, diag
        assert "OK peer_alive_close" in out1, diag
    elif scenario == "peer_sigkill_worker":
        assert ranks[1].returncode == -signal.SIGKILL and ranks[0].returncode == 0, diag
        assert "OK peer_sigkill_worker" in out0, diag
    elif scenario in ("peer_sigkill_master", "peer_sigstop_master"):
        assert ranks[0].returncode == -signal.SIGKILL and ranks[1].returncode == 0, diag
        assert f"OK {scenario}" in out1, diag
    else:
        assert ranks[0].returncode == 0 and ranks[1].returncode == 0, diag
        assert f"OK {scenario} rank=0" in out0 and f"OK {scenario} rank=1" in out1, diag


# ------ Window checkpoints on two ranks -----------------------------------------------------------
# test_adaptive_eplb_decider.py tests the decider's schedules of these windows.

# rows_per_expert's default: these windows last as many forwards as a served model's.
CHECKPOINT_ROWS = 512
# A rank's rows per expert per forward (expert 0 four times as many): the full batch, a steady
# batch below it, the tail of a draining batch.
FULL, PART, TAIL = 64, 16, 1
# One calibrated bucket of a GPU's rows per forward, 4 x the full batch's: never filled.
BUCKETED = dataclasses.replace(MODEL, scales=((4 * FULL * (E + 3), 1.0, 1.0, 0.0, False),))
# One calibrated bucket the full batch fills.
FILLED = dataclasses.replace(MODEL, scales=((FULL * (E + 3), 1.0, 1.0, 0.0, False),))


def per_forward(per_expert: float) -> float:
    return R * per_expert * (E + 3)


def needed(per_expert: float) -> int:
    return rt.window_forwards(per_forward(per_expert), E, CHECKPOINT_ROWS)


@pytest.fixture
def even_shares(monkeypatch):
    monkeypatch.setattr(rt, "solve_shares", even_split)


def no_checkpoints(monkeypatch):
    """The windows without checkpoints: each lasts the forwards it was sized for."""
    decide = rt._Decider.decide

    def without(self, *args):
        update = decide(self, *args)
        self.checkpoint = None
        return update

    monkeypatch.setattr(rt._Decider, "decide", without)


def serve(load: list, model: TimeModel = MODEL) -> tuple:
    """Run the calls of ``load`` on two ranks of decision processes in this process, whose copies
    finish at once. Each forward of an open window counts ``load[call]`` rows of every expert of
    every layer (expert 0: four times as many). Return rank 0's decisions (window, call, moved,
    tables), the windows it asked to decide, its checkpoints and the deciders."""
    clock = [0]
    decisions = [
        FakeDecision(rank, copy_ms=0.01, model=model, rows=CHECKPOINT_ROWS) for rank in range(R)
    ]
    ranks = make_ranks(decisions, clock, copy_delays=(0, 0))
    counting = [False] * R
    for rank, runtime in enumerate(ranks):
        runtime.on_window = lambda open_, r=rank: counting.__setitem__(r, open_)
    try:
        for per_expert in load:
            for runtime in ranks:
                if runtime.wants_request_progress:
                    runtime.add_request_progress(240, lambda start, stop: (24000, 240, 720))
                runtime.boundary()
            rows = torch.full((E,), float(per_expert))
            rows[0] *= 4.0
            for rank, runtime in enumerate(ranks):
                if counting[rank] and per_expert:
                    for layer in runtime.layers:
                        layer.statistics.rows.add_(rows)
                        layer.statistics.forwards.add_(1)
            clock[0] = ranks[0].call
            settle(ranks)
            for runtime in ranks:
                assert runtime.failure is None, runtime.failure
    finally:
        _OPEN_RANKS.remove(ranks)
        for runtime in ranks:
            runtime.transport.released.set()
        close_ranks(ranks)
    closes = [
        (record["window"], record["solved_call"], record["moved"], record["tables"])
        for record in ranks[0]._event.records
    ]
    asked = [message[1:] for message in decisions[0].sent if message[0] == "window"]
    return closes, asked, getattr(ranks[0], "checkpoints", 0), [d.decider for d in decisions]


def test_steady_batch_decides_as_without_checkpoints(host_cuda, even_shares, monkeypatch):
    """At a steady batch, the full one or one below the most a window counted, every window closes
    and decides at the same call, on the same rows, as the windows without checkpoints: a
    checkpoint below a window's rows only counts on."""
    for load in ([FULL] * 120, [FULL] * 12 + [PART] * 150):
        closes, asked, checkpoints, _ = serve(load)
        with monkeypatch.context() as m:
            no_checkpoints(m)
            stock_closes, stock_asked, _, _ = serve(load)
        assert closes == stock_closes and len(closes) > 8
        assert [w for w, *_ in asked] == [w for w, *_ in stock_asked]
        assert all(len(a) == 1 for a in asked), "every decision at its window's close"
        assert (checkpoints > 0) == (load[-1] == PART)


def test_drain_tail_window_closes_at_first_checkpoint(host_cuda, even_shares, monkeypatch):
    """A window sized on a draining batch's tail would outlast the next batch; its checkpoints,
    the full batch's forwards apart, close it within two of them of the batch, on the batch's rows
    alone."""
    tail_from, burst_from = 24, 60
    load = [FULL] * tail_from + [TAIL] * (burst_from - tail_from) + [FULL] * 60
    closes, asked, checkpoints, deciders = serve(load)
    with monkeypatch.context() as m:
        no_checkpoints(m)
        stock_closes, _, _, _ = serve(load)
    every = needed(FULL)
    in_burst = [call for _, call, *_ in closes if call >= burst_from]
    stock_in_burst = [call for _, call, *_ in stock_closes if call >= burst_from]
    assert in_burst and in_burst[0] <= burst_from + 2 * every + 2
    assert not stock_in_burst or stock_in_burst[0] > burst_from + 50, "the stock window outlasts it"
    assert checkpoints > 0
    # The window that a checkpoint closed decided at it, on the batch's rows only: its rows per
    # forward are the full batch's, so the next window has no checkpoints and the full length.
    early = [a for a in asked if len(a) == 2]
    assert early and deciders[0].most_rows == pytest.approx(per_forward(FULL))
    assert deciders[0].checkpoint is None and deciders[0].next_forwards == every


def test_cold_start_closes_at_a_checkpoint_into_the_batch(host_cuda, even_shares, monkeypatch):
    """A server whose first forwards run a few requests, then its full batch: the window the first
    forward sized would outlast the run; its checkpoints, a full bucket's forwards apart, close it
    within two of them of the batch, and the next window has the full batch's length."""
    batch_from = 3
    load = [TAIL] * batch_from + [FULL] * 100
    closes, asked, checkpoints, deciders = serve(load, FILLED)
    with monkeypatch.context() as m:
        no_checkpoints(m)
        stock_closes, _, _, _ = serve(load, FILLED)
    every = needed(FULL)
    in_batch = [call for _, call, *_ in closes if call >= batch_from]
    stock_in_batch = [call for _, call, *_ in stock_closes if call >= batch_from]
    assert in_batch and in_batch[0] <= batch_from + 2 * every + 2
    assert not stock_in_batch, "the stock window outlasts the run"
    assert checkpoints > 0 and any(len(a) == 2 for a in asked)
    assert deciders[0].checkpoint is None and deciders[0].next_forwards == every


def test_below_largest_bucket_keeps_default_windows(host_cuda, even_shares, monkeypatch):
    """A service that runs a steady batch and never fills its largest calibrated bucket (or ever
    ran a larger batch) keeps every window as without checkpoints: only the window its first
    forward sized checks, at every forward a full bucket needs (one), and counts on to its close."""
    load = [PART] * 200
    closes, asked, checkpoints, _ = serve(load, BUCKETED)
    with monkeypatch.context() as m:
        no_checkpoints(m)
        stock_closes, _, _, _ = serve(load, BUCKETED)
    assert needed(4 * FULL) == 1
    assert closes == stock_closes and checkpoints == needed(PART) - 1
    assert all(len(a) == 1 for a in asked), "every decision at its window's close"
    # Windows of the stock length (and the calls from a close to the next open): no more closes.
    assert 10 < len(closes) <= len(load) // needed(PART) + 1


# ------ Decision records (was test_adaptive_eplb_decision_records.py) -----------------------------


def _bare_runtime(log_decisions: bool = False) -> rt.AdaptiveRuntime:
    """The state ``_decided`` and ``counters`` read, without threads, GPU or decision process."""
    r = object.__new__(rt.AdaptiveRuntime)
    r.log_decisions, r.imbalance, r.failure, r._closed = log_decisions, 0.0, None, False
    r.closed_windows = r.installs = r.installed_layers = r.copied_bytes = 0
    r.decisions, r.decided = deque(maxlen=rt.DECISION_RECORDS), 0
    return r


def _layout_update(window: int, reason: str, gain: float = 0.0, moved=(), replicas=None, tables=()):
    u = rt.LayoutUpdate(window, reason=reason, gain_ms=gain, moved=list(moved))
    u.replicas = dict(replicas or {})
    u.tables = {layer: np.zeros(4, np.int32) for layer in tables}
    u.imbalance, u.state = 1.5, "enabled" if moved else "home"
    return u


def test_every_decision_is_recorded_and_counted_at_any_log_level():
    r = _bare_runtime()
    assert r.counters()["decisions"] == 0 and r.counters()["decisionReason"] == -1
    # The attention-DP rank-state snapshot carries every counter (iteration stats of ADP ranks).
    assert RankMoeLoadBalancerStats.of(r.counters()).as_dict() == r.counters()
    r._decided(_layout_update(0, "sizing"))
    r._decided(
        _layout_update(1, "install", 0.25, moved=[0, 3], replicas={0: 2, 3: 1}, tables=[0, 3])
    )
    first, second = r.decision_records()
    assert (first["seq"], first["window"], first["reason"]) == (0, 0, "sizing")
    assert second["gain_ms"] == 0.25 and second["moved"] == [0, 3] and second["layers"] == [0, 3]
    assert second["replicas"] == {0: 2, 3: 1} and second["imbalance"] == 1.5
    assert second["state"] == "enabled" and "tables" not in second and "copy_items" not in second
    counters = r.counters()  # what the executor reports in its iteration statistics
    assert counters["decisions"] == 2 and counters["decisionWindow"] == 1
    assert counters["decisionReason"] == rt.REASONS.index("install")
    assert counters["predictedGainMs"] == 0.25 and counters["movedLayers"] == 2
    assert counters["replicas"] == 3 and counters["imbalance"] == 1.5
    assert RankMoeLoadBalancerStats.of(counters).as_dict() == counters
    assert [x["seq"] for x in r.decision_records(since=1)] == [1]


def test_the_records_kept_are_bounded_and_the_count_goes_on():
    r = _bare_runtime()
    for w in range(rt.DECISION_RECORDS + 5):
        r._decided(_layout_update(w, "no_payback"))
    records = r.decision_records()
    assert len(records) == rt.DECISION_RECORDS and records[0]["seq"] == 5
    assert r.counters()["decisions"] == rt.DECISION_RECORDS + 5
