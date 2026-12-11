# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collective guards of the rank-local store lookup (pae-v38; each knob off by default).

Four worker "ranks" run in one process against one fake store (the rank-local lookup harness), with allreduce and
broadcast stand-ins that time out instead of hanging. Covered:

1. the hang class (H2): a lookup input that differs on one rank (the session-lease skip, or the tokens matched on
   device) makes that rank return before the lookup's allreduce while the others wait in it. Reproduced with local
   lookup answers (A2-a) AND without them (the served base: rank-local lookups + lease skip + the leader broadcast),
   so it is not specific to A2-a;
2. the lookup entry check (F2, TRTLLM_MOONCAKE_STORE_LOOKUP_ENTRY_CHECK=1): the same divergences end in "no offer" on
   every rank, one LOOKUP_ENTRY_DIVERGENCE per rank, no rank left waiting; with consistent inputs the offers are
   unchanged and each lookup costs exactly one more allreduce on every rank;
3. the collective watchdog (F1, TRTLLM_MOONCAKE_STORE_COLLECTIVE_TIMEOUT_S): a collective past the deadline logs
   LOOKUP_COLLECTIVE_STUCK with its site, context and the recent lookups, dumps the stacks and exits; a collective
   within the deadline does not; both the lookup allreduce and the leader broadcast are watched;
4. H4: the one-round probe applies the lease-age guard to the lookup reuse cache, as the staged lookup does.
"""

import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from test_mooncake_store_connector import TOKENS_PER_BLOCK as TPB
from test_mooncake_store_connector import (  # noqa: F401
    fake_store,
    make_layout,
    make_window_layout,
    store_config,
)
from test_mooncake_store_lookup_local_answer import _leader_scheduler, _manager, _set_knobs
from test_mooncake_store_rank_local_lookup import (
    WORLD,
    ThreadMin,
    _requests,
    _store_prompts,
    make_ranks,
)

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kvc
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module

pytestmark = pytest.mark.cpu_only

#: The barrier timeout of the stand-in collectives: a rank still waiting after it is a hang.
HANG_S = 2.0


class ThreadBroadcast:
    """`mpi_broadcast` across the rank threads: rank 0's object to every rank; a desync times out (BrokenBarrier)."""

    def __init__(self, n, timeout=HANG_S):
        self.barrier = threading.Barrier(n, timeout=timeout)
        self.value = None
        self.rank_of = {}

    def __call__(self, obj, root=0):
        rank = self.rank_of[threading.get_ident()]
        if rank == root:
            self.value = obj
        self.barrier.wait()
        value = self.value
        self.barrier.wait()
        return value


def _short_reducers(workers):
    reducer = ThreadMin(WORLD, timeout=HANG_S)
    for rank, worker in enumerate(workers):
        worker._lookup_reducer = reducer.for_rank(rank)
        worker._test_reducer = reducer
    return reducer


def _managers(workers, rewind_tokens=TPB):
    leader = _leader_scheduler(workers[0], rewind_tokens)
    return leader, [
        _manager(leader if rank == 0 else None, worker) for rank, worker in enumerate(workers)
    ]


def _lookup_on_all_ranks(workers, managers, leader, per_rank, kind="reserve", bcast=None):
    """One lookup per rank, concurrently: ``per_rank[rank] = (request, num_computed_tokens)``. Returns (answer or
    exception) per rank."""

    def run(rank):
        if bcast is not None:
            bcast.rank_of[threading.get_ident()] = rank
        request, local = per_rank[rank]
        if kind == "reserve":
            f = lambda: leader.reserve_prefix(request, local, 1)  # noqa: E731
            loads_async = workers[rank].lookup_loads_async
        else:
            f = lambda: leader.get_num_new_matched_tokens(request, local)  # noqa: E731
            loads_async = False
        try:
            return tuple(managers[rank]._run_lookup_on_leader(f, request, local, loads_async, kind))
        except threading.BrokenBarrierError as error:
            return error

    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        futures = [pool.submit(run, rank) for rank in range(len(workers))]
        return [future.result(timeout=30) for future in futures]


def _divergent(kind):
    """The request every rank looks up, with one rank's input changed: the lease skip (rank 2) or the tokens matched
    on device (rank 3, one block more)."""
    request, local = next(
        (request, local) for request, local in _requests() if request.request_id == 2
    )
    per_rank = [(copy.copy(request), local) for _ in range(WORLD)]
    if kind == "lease":
        per_rank[2][0].py_lease_adopted_tokens = local
    else:
        per_rank[3] = (per_rank[3][0], local + TPB)
    return per_rank


def _setup(monkeypatch, *, local_answer, entry_check):
    monkeypatch.setenv(scheduler_module.LEASE_SKIP_LOOKUP_ENV, "1")
    if local_answer:
        monkeypatch.setenv(worker_module.LOOKUP_LOCAL_ANSWER_ENV, "1")
    else:
        monkeypatch.delenv(worker_module.LOOKUP_LOCAL_ANSWER_ENV, raising=False)
    if entry_check:
        monkeypatch.setenv(worker_module.LOOKUP_ENTRY_CHECK_ENV, "1")
    else:
        monkeypatch.delenv(worker_module.LOOKUP_ENTRY_CHECK_ENV, raising=False)


def _capture_errors(monkeypatch):
    lines = []
    monkeypatch.setattr(worker_module.logger, "error", lambda msg, *a, **k: lines.append(msg))
    monkeypatch.setattr(worker_module.logger, "info", lambda msg, *a, **k: None)
    return lines


# ---- 1. the hang class (H2), reproduced: the mock FAIL of the entry check ----


@pytest.mark.parametrize("local_answer", [True, False], ids=["A2-a", "served_base"])
def test_repro_a_lease_skip_on_one_rank_leaves_the_others_waiting_in_the_allreduce(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    local_answer,  # noqa: F811
):
    """Rank 2 alone took the lease over: it skips the probe and its allreduce (and, without local answers, waits in
    the leader broadcast instead); ranks 0, 1 and 3 wait in the allreduce for it. Without A2-a too."""
    _setup(monkeypatch, local_answer=local_answer, entry_check=False)
    with make_ranks(
        fake_store, monkeypatch, make_layout(num_groups=2), rewind_tokens=TPB
    ) as workers:
        _store_prompts(fake_store, workers, _requests(), lambda rid: 7)
        _short_reducers(workers)
        bcast = ThreadBroadcast(WORLD)
        monkeypatch.setattr(kvc, "mpi_broadcast", bcast)
        leader, managers = _managers(workers)
        assert all(worker.rank_local_lookup for worker in workers)
        assert all(worker.local_lookup_answer is local_answer for worker in workers)
        results = _lookup_on_all_ranks(workers, managers, leader, _divergent("lease"), bcast=bcast)
        hung = {
            rank
            for rank, result in enumerate(results)
            if isinstance(result, threading.BrokenBarrierError)
        }
        assert {0, 1, 3} <= hung, results
        if local_answer:
            assert results[2] == (0, False)  # rank 2 answered and moved on
        else:
            assert 2 in hung  # rank 2 waited in the leader broadcast the others never reached


@pytest.mark.parametrize("local_answer", [True, False], ids=["A2-a", "served_base"])
def test_repro_a_different_device_match_on_one_rank_diverges_in_silence(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    local_answer,  # noqa: F811
):
    """Rank 3 matched one block more on device: every rank still joins the one allreduce and holds the same count,
    but rank 3's reservation starts a block later, so the ranks reserve different token ranges and nothing fails."""
    _setup(monkeypatch, local_answer=local_answer, entry_check=False)
    with make_ranks(
        fake_store, monkeypatch, make_layout(num_groups=2), rewind_tokens=TPB
    ) as workers:
        _store_prompts(fake_store, workers, _requests(), lambda rid: 7)
        _short_reducers(workers)
        bcast = ThreadBroadcast(WORLD)
        monkeypatch.setattr(kvc, "mpi_broadcast", bcast)
        leader, managers = _managers(workers)
        per_rank = _divergent("computed")
        results = _lookup_on_all_ranks(workers, managers, leader, per_rank, bcast=bcast)
        assert not any(isinstance(result, Exception) for result in results), results
        counts = {count for count, _ in results}
        assert len(counts) == 1 and counts.pop() > 0
        ranges = {(local, local + results[rank][0]) for rank, (_, local) in enumerate(per_rank)}
        assert len(ranges) == 2  # ranks 0-2 reserve one range, rank 3 another


# ---- 2. the lookup entry check (F2) ----


@pytest.mark.parametrize("divergence,field", [("lease", "lease_skip"), ("computed", "computed")])
@pytest.mark.parametrize("local_answer", [True, False], ids=["A2-a", "served_base"])
def test_entry_check_turns_the_divergence_into_no_offer_on_every_rank(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    divergence,
    field,
    local_answer,  # noqa: F811
):
    _setup(monkeypatch, local_answer=local_answer, entry_check=True)
    errors = _capture_errors(monkeypatch)
    with make_ranks(
        fake_store, monkeypatch, make_layout(num_groups=2), rewind_tokens=TPB
    ) as workers:
        _store_prompts(fake_store, workers, _requests(), lambda rid: 7)
        reducer = _short_reducers(workers)
        bcast = ThreadBroadcast(WORLD)
        monkeypatch.setattr(kvc, "mpi_broadcast", bcast)
        leader, managers = _managers(workers)
        assert all(worker._entry_check for worker in workers)
        results = _lookup_on_all_ranks(
            workers, managers, leader, _divergent(divergence), bcast=bcast
        )
        assert results == [(0, False)] * WORLD, results
        assert (
            reducer.calls == [1] * WORLD
        )  # the entry check only: nobody entered the lookup's allreduce
        divergences = [line for line in errors if line.startswith("LOOKUP_ENTRY_DIVERGENCE")]
        assert len(divergences) == WORLD and all(
            f"differ=['{field}']" in line for line in divergences
        ), errors
        assert all(worker._entry_check_counts == [1, 1] for worker in workers)
        assert bcast.value is None  # and nobody entered the leader broadcast either


@pytest.mark.parametrize("kind", ["reserve", "query"])
@pytest.mark.parametrize("local_answer", [True, False], ids=["A2-a", "served_base"])
def test_entry_check_with_consistent_inputs_changes_no_offer_and_costs_one_allreduce(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    kind,
    local_answer,  # noqa: F811
):
    """Positive control: every request of the lookup harness (hits, misses, every early return), check off then on."""
    answers, calls = {}, {}
    for entry_check in (False, True):
        _setup(monkeypatch, local_answer=local_answer, entry_check=entry_check)
        errors = _capture_errors(monkeypatch)
        with make_ranks(
            fake_store, monkeypatch, make_layout(num_groups=2), rewind_tokens=TPB
        ) as workers:
            requests = _requests()
            _store_prompts(fake_store, workers, requests, lambda rid: {1: 7, 2: 9}.get(rid, 5))
            reducer = _short_reducers(workers)
            bcast = ThreadBroadcast(WORLD)
            monkeypatch.setattr(kvc, "mpi_broadcast", bcast)
            leader, managers = _managers(workers)
            out = []
            for request, local in requests:
                out.append(
                    _lookup_on_all_ranks(
                        workers,
                        managers,
                        leader,
                        [(request, local)] * WORLD,
                        kind=kind,
                        bcast=bcast,
                    )
                )
            assert all(len(set(per_rank)) == 1 for per_rank in out), (
                out
            )  # every rank holds the leader's offer
            answers[entry_check] = [per_rank[0] for per_rank in out]
            assert len(set(reducer.calls)) == 1
            calls[entry_check] = reducer.calls[0]
            assert not [line for line in errors if "LOOKUP_ENTRY_DIVERGENCE" in line]
    assert answers[True] == answers[False]
    assert any(count for count, _ in answers[True]) and not all(count for count, _ in answers[True])
    assert calls[True] - calls[False] == len(
        _requests()
    )  # one entry check per lookup, on every rank


def test_entry_check_is_off_by_default_and_needs_rank_local_lookups(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,  # noqa: F811
):
    _setup(monkeypatch, local_answer=True, entry_check=False)
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        assert not any(worker._entry_check for worker in workers)
        request, local = _requests()[0]
        assert workers[1].agree_lookup_entry(request, local, "reserve") is True
        assert workers[1]._test_reducer.calls == [0] * WORLD
    monkeypatch.setenv(worker_module.LOOKUP_ENTRY_CHECK_ENV, "1")
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2), enabled=False) as workers:
        assert not any(worker._entry_check for worker in workers)


# ---- 3. the collective watchdog (F1) ----


def _watch(monkeypatch, timeout_s):
    fired = {"exit": [], "dump": 0}
    errors = []
    watch = kvc._CollectiveWatch(
        timeout_s,
        exit_fn=lambda code: fired["exit"].append(code),
        dump_fn=lambda: fired.__setitem__("dump", fired["dump"] + 1),
        poll_s=0.02,
    )
    monkeypatch.setattr(kvc, "_COLLECTIVE_WATCH", watch)
    monkeypatch.setattr(kvc, "mpi_rank", lambda: 3)
    monkeypatch.setattr(kvc.logger, "error", lambda msg, *a, **k: errors.append(msg))
    return watch, fired, errors


def _wait_for(predicate, seconds=3.0):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.01)
    return predicate()


def test_watchdog_reports_a_stuck_collective_with_its_context_and_recent_lookups(monkeypatch):
    watch, fired, errors = _watch(monkeypatch, 0.2)
    kvc.collective_note(site="lookup", kind="reserve", request=11, computed=64)
    with kvc.collective_watch("lookup_allreduce", length=6):
        assert _wait_for(lambda: fired["exit"])
    assert fired["exit"] == [kvc.COLLECTIVE_STUCK_EXIT] and fired["dump"] == 1
    stuck = [line for line in errors if line.startswith("LOOKUP_COLLECTIVE_STUCK")]
    assert (
        len(stuck) == 1 and "rank=3 site=lookup_allreduce" in stuck[0] and "'length': 6" in stuck[0]
    )
    ring = [line for line in errors if line.startswith("LOOKUP_COLLECTIVE_RING")]
    assert len(ring) == 1 and "'request': 11" in ring[0] and "'computed': 64" in ring[0]


def test_mock_fail_a_collective_within_the_deadline_does_not_fire(monkeypatch):
    watch, fired, errors = _watch(monkeypatch, 5.0)
    for _ in range(3):
        with kvc.collective_watch("lookup_allreduce", length=2):
            time.sleep(0.05)
    time.sleep(0.1)
    assert fired == {"exit": [], "dump": 0} and errors == [] and watch.current is None


def test_watchdog_is_off_by_default(monkeypatch):
    monkeypatch.setattr(kvc, "_COLLECTIVE_WATCH", None)
    with kvc.collective_watch("leader_bcast"):
        pass
    kvc.collective_note(site="lookup")  # no watch: nothing kept


def test_lookup_allreduce_and_leader_broadcast_are_both_watched(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,  # noqa: F811
):  # noqa: F811
    _setup(monkeypatch, local_answer=False, entry_check=False)
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        watch, fired, errors = _watch(monkeypatch, 0.2)
        stuck = threading.Event()
        workers[1]._lookup_reducer = lambda values: (stuck.wait(3.0), list(values))[1]
        thread = threading.Thread(target=workers[1]._agree_min, args=([1, 2],), daemon=True)
        thread.start()
        assert _wait_for(lambda: fired["exit"])
        stuck.set()
        thread.join(3.0)
        assert any("site=lookup_allreduce" in line for line in errors)

    watch, fired, errors = _watch(monkeypatch, 0.2)
    release = threading.Event()
    monkeypatch.setattr(kvc, "mpi_broadcast", lambda obj, root=0: (release.wait(3.0), obj)[1])
    manager = SimpleNamespace(scheduler=None, enable_attention_dp=False)
    thread = threading.Thread(
        target=kvc.KvCacheConnectorManager._run_on_leader, args=(manager, lambda: 1), daemon=True
    )
    thread.start()
    assert _wait_for(lambda: fired["exit"])
    release.set()
    thread.join(3.0)
    assert any("site=leader_bcast" in line for line in errors)


# ---- 4. H4: the one-round probe honours the lease-age guard ----


@pytest.mark.parametrize(
    "max_age,expect_probed", [(0.0, True), (None, False)], ids=["guard_expired", "no_guard"]
)
def test_one_round_probe_reuses_only_what_the_lease_age_guard_allows(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    max_age,
    expect_probed,  # noqa: F811
):
    """A confirmation the guard rejects (max age 0) is probed again; without the guard (None, TTL only) the reuse
    cache answers it and no full-attention key is asked: the two differ, so the guard is what the first case shows."""
    _set_knobs(monkeypatch, "render_one_round")
    with make_ranks(
        fake_store, monkeypatch, make_window_layout(num_slots=64), rewind_tokens=TPB
    ) as workers:
        worker = workers[0]
        worker._lookup_reducer = lambda values: list(values)  # one rank alone
        full_groups = tuple(g for g in worker._peer_namespaces if g not in worker._life_cycles)
        assert worker._one_round and full_groups and worker._run_reuse is not None
        hashes = [bytes([9, index]) * 8 for index in range(6)]
        worker._run_reuse.record(full_groups, hashes, len(hashes), worker._run_reuse._clock())
        monkeypatch.setattr(worker, "_reuse_max_age", lambda: max_age)
        fake_store.exist_calls.clear()
        worker._one_round_probe(hashes, 0, TPB, full_groups)
        fa_keys = {worker._namespaces[g].key(h) for g in full_groups for h in hashes}
        asked = {key for call in fake_store.exist_calls for key in call}
        assert bool(asked & fa_keys) is expect_probed
