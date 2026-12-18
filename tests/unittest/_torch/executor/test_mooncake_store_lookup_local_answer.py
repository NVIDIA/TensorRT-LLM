# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local lookup answers (TRTLLM_MOONCAKE_STORE_LOOKUP_LOCAL_ANSWER=1, CTX-HOSTPATH item A2-a).

With rank-local lookups every rank joins the collective lookup, so every rank already holds its agreed answer. The
followers derive the leader's offer from their own share (``follow_prefix_lookup``) and nobody enters the per-lookup
broadcast. These tests run four worker "ranks" in one process against one fake store, as the rank-local lookup tests
do, and check that:

- every follower's own answer equals the leader's offer, for both entry points, both load modes, with and without
  sliding windows (and that a perturbed answer would be caught);
- followers that run ahead of the leader (no broadcast to hold them) still agree, request by request, under random
  delays (the race test);
- the connector manager skips the broadcast only with the switch, on every rank alike, and under
  TRTLLM_HOSTPATH_SHADOW=1 still broadcasts, answers from the broadcast, and logs HOSTPATH_SHADOW_MISMATCH where a
  follower's own answer differs.
"""

import random
import time
from types import SimpleNamespace

import pytest
from test_mooncake_store_connector import TOKENS_PER_BLOCK as TPB
from test_mooncake_store_connector import (  # noqa: F401
    fake_store,
    make_layout,
    make_llm_args,
    make_request,
    make_window_layout,
    store_config,
)
from test_mooncake_store_rank_local_lookup import (
    WORLD,
    _requests,
    _store_prompts,
    make_ranks,
    on_all_ranks,
)

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kvc
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)

pytestmark = pytest.mark.cpu_only


def _leader_scheduler(worker, rewind_tokens=TPB):
    llm_args = make_llm_args()
    llm_args.kv_cache_config.block_reuse_config = SimpleNamespace(
        swa_endpoint_rewind_tokens=rewind_tokens
    )
    scheduler = MooncakeStoreConnectorScheduler(llm_args)
    scheduler._worker = worker
    return scheduler


def _ask(scheduler, entry, request, local, index):
    if entry == "reserve_prefix":
        return tuple(scheduler.reserve_prefix(request, local, index))
    return tuple(scheduler.get_num_new_matched_tokens(request, local))


def _follower_answer(worker, entry, request, local):
    """What the connector manager answers on a follower with local lookup answers on."""
    tokens = worker.follow_prefix_lookup(request, local)
    loads_async = worker.lookup_loads_async if entry == "reserve_prefix" else False
    return (tokens, bool(loads_async and tokens > 0))


#: Lookup key switches: none, the rendered set, and that set plus the one-round probe (local answers + one-round).
KNOB_SETS = {
    "default": {},
    "render": {
        "LOOKUP_STAGED_ENV": "1",
        "LOOKUP_REUSE_MS_ENV": "40000",
        "LOOKUP_LEASE_MS_ENV": "60000",
        "PROBE_CHUNK_ENV": "1024",
    },
    "render_one_round": {
        "LOOKUP_STAGED_ENV": "1",
        "LOOKUP_REUSE_MS_ENV": "40000",
        "LOOKUP_LEASE_MS_ENV": "60000",
        "PROBE_CHUNK_ENV": "1024",
        "LOOKUP_ONE_ROUND_ENV": "1",
    },
}


def _set_knobs(monkeypatch, knobs):
    for name in (
        "LOOKUP_STAGED_ENV",
        "LOOKUP_REUSE_MS_ENV",
        "LOOKUP_LEASE_MS_ENV",
        "PROBE_CHUNK_ENV",
        "LOOKUP_ONE_ROUND_ENV",
    ):
        monkeypatch.delenv(getattr(worker_module, name), raising=False)
    for name, value in KNOB_SETS[knobs].items():
        monkeypatch.setenv(getattr(worker_module, name), value)


def _check_knobs(workers, knobs, windowed):
    """The switches took effect on every rank (one-round engages only with sliding windows)."""
    for worker in workers:
        assert worker._lookup_staged is (knobs != "default")
        assert (worker._run_reuse is not None) is (knobs != "default")
        assert bool(worker._one_round) is (knobs == "render_one_round")


# ---- the switch ----


@pytest.mark.parametrize(
    "rank_local,local_answer,expected",
    [(True, True, True), (True, False, False), (False, True, False), (False, False, False)],
)
def test_local_answer_needs_rank_local_lookup(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    rank_local,
    local_answer,
    expected,  # noqa: F811
):
    if local_answer:
        monkeypatch.setenv(worker_module.LOOKUP_LOCAL_ANSWER_ENV, "1")
    else:
        monkeypatch.delenv(worker_module.LOOKUP_LOCAL_ANSWER_ENV, raising=False)
    with make_ranks(fake_store, monkeypatch, make_layout(), enabled=rank_local) as workers:
        assert [worker.local_lookup_answer for worker in workers] == [expected] * WORLD
        assert [worker.rank_local_lookup for worker in workers] == [rank_local] * WORLD


@pytest.mark.parametrize("sync_load", [False, True])
def test_lookup_loads_async_follows_the_schedulers_variable(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    sync_load,  # noqa: F811
):
    if sync_load:
        monkeypatch.setenv(worker_module.SYNC_LOAD_ENV, "1")
    else:
        monkeypatch.delenv(worker_module.SYNC_LOAD_ENV, raising=False)
    with make_ranks(fake_store, monkeypatch, make_layout()) as workers:
        scheduler = _leader_scheduler(workers[0])
        assert [worker.lookup_loads_async for worker in workers] == [scheduler._async_loads] * WORLD
        assert scheduler._async_loads is (not sync_load)


def test_follower_without_rank_local_lookup_answers_nothing(store_config, fake_store, monkeypatch):  # noqa: F811
    with make_ranks(fake_store, monkeypatch, make_layout(), enabled=False) as workers:
        assert workers[1].follow_prefix_lookup(make_request(1, list(range(5 * TPB))), 0) == 0


# ---- the followers' own answers are the leader's offers ----


@pytest.mark.parametrize("knobs", sorted(KNOB_SETS))
@pytest.mark.parametrize("sync_load", [False, True])
@pytest.mark.parametrize("windowed", [False, True])
@pytest.mark.parametrize("entry", ["reserve_prefix", "get_num_new_matched_tokens"])
def test_followers_derive_the_leaders_offer(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    windowed,
    entry,
    sync_load,
    knobs,  # noqa: F811
):
    monkeypatch.setenv(worker_module.LOOKUP_LOCAL_ANSWER_ENV, "1")
    _set_knobs(monkeypatch, knobs)
    if sync_load:
        monkeypatch.setenv(worker_module.SYNC_LOAD_ENV, "1")
    else:
        monkeypatch.delenv(worker_module.SYNC_LOAD_ENV, raising=False)
    layout = make_window_layout(num_slots=64) if windowed else make_layout(num_groups=2)
    requests = _requests()
    with make_ranks(fake_store, monkeypatch, layout, rewind_tokens=TPB) as workers:
        assert all(worker.local_lookup_answer for worker in workers)
        _check_knobs(workers, knobs, windowed)
        _store_prompts(
            fake_store, workers, requests, lambda rid: {1: 7, 2: 9, 8: 30000}.get(rid, 5)
        )
        leader = _leader_scheduler(workers[0])

        def run(rank, worker):
            if rank == 0:
                return [
                    _ask(leader, entry, request, local, i)
                    for i, (request, local) in enumerate(requests)
                ]
            return [_follower_answer(worker, entry, request, local) for request, local in requests]

        answers = on_all_ranks(workers, run)
        offers = answers[0]
        # Hits and misses both occur, and nonempty reservations load as the scheduler says.
        assert any(count for count, _ in offers) and not all(count for count, _ in offers)
        if entry == "reserve_prefix":
            assert {is_async for count, is_async in offers if count} == {not sync_load}
        assert answers[1:] == [offers] * (WORLD - 1), (offers, answers[1:])
        # Every rank joined the same number of agreements.
        calls = workers[0]._test_reducer.calls
        assert len(set(calls)) == 1 and calls[0] > 0
        # Mock FAIL: a follower answer one block off (or with the wrong load mode) is not the leader's offer.
        hit = next(i for i, (count, _) in enumerate(offers) if count)
        for bad in ((offers[hit][0] + TPB, offers[hit][1]), (offers[hit][0], not offers[hit][1])):
            perturbed = list(answers[1])
            perturbed[hit] = bad
            assert perturbed != offers


def _random_requests(rng, n):
    """Prompts of random length with random device-side matches at block boundaries."""
    out = []
    for rid in range(100, 100 + n):
        blocks = rng.randrange(1, 24)
        tokens = [rid * 1000 + t for t in range(blocks * TPB + rng.randrange(1, TPB + 1))]
        local = TPB * rng.randrange(0, max(1, blocks - 1)) if rng.random() < 0.3 else 0
        out.append((make_request(rid, tokens), local))
    return out


@pytest.mark.parametrize("knobs", sorted(KNOB_SETS))
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("windowed", [False, True])
def test_followers_running_ahead_still_agree_under_random_delays(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    windowed,
    seed,
    knobs,  # noqa: F811
):
    """The race test: no broadcast holds a follower back, so ranks interleave freely between lookups."""
    monkeypatch.setenv(worker_module.LOOKUP_LOCAL_ANSWER_ENV, "1")
    _set_knobs(monkeypatch, knobs)
    rng = random.Random(f"local-answer-{windowed}-{seed}")
    layout = make_window_layout(num_slots=64) if windowed else make_layout(num_groups=2)
    requests = _random_requests(rng, 40)
    upto = {request.request_id: rng.randrange(0, 26) for request, _ in requests}
    with make_ranks(fake_store, monkeypatch, layout, rewind_tokens=TPB) as workers:
        _check_knobs(workers, knobs, windowed)
        _store_prompts(fake_store, workers, requests, lambda rid: upto[rid])
        leader = _leader_scheduler(workers[0])
        delays = [
            [random.Random(f"{seed}-{rank}-{i}").uniform(0, 0.003) for i in range(len(requests))]
            for rank in range(WORLD)
        ]

        def run(rank, worker):
            out = []
            for i, (request, local) in enumerate(requests):
                time.sleep(delays[rank][i])
                if rank == 0:
                    out.append(_ask(leader, "reserve_prefix", request, local, i))
                else:
                    out.append(_follower_answer(worker, "reserve_prefix", request, local))
            return out

        answers = on_all_ranks(workers, run)
        assert any(count for count, _ in answers[0]) and not all(count for count, _ in answers[0])
        assert answers[1:] == [answers[0]] * (WORLD - 1)
        calls = workers[0]._test_reducer.calls
        assert len(set(calls)) == 1 and calls[0] > 0


# ---- the connector manager ----


def _manager(scheduler, worker, *, adp=False, shadow=False):
    manager = SimpleNamespace(
        scheduler=scheduler,
        worker=worker,
        enable_attention_dp=adp,
        _hostpath_shadow=shadow,
        _lookup_shadow_counts=[0, 0],
        _no_offer_request_ids=set(),
    )
    manager._run_on_leader = (
        lambda f, follower=None, keep_root=False: kvc.KvCacheConnectorManager._run_on_leader(
            manager, f, follower, keep_root
        )
    )
    manager._lookup_follower = lambda request, n: kvc.KvCacheConnectorManager._lookup_follower(
        manager, request, n
    )
    manager._lookup_answer_is_local = lambda: kvc.KvCacheConnectorManager._lookup_answer_is_local(
        manager
    )
    manager._run_lookup_on_leader = lambda f, request, n, loads_async, kind: (
        kvc.KvCacheConnectorManager._run_lookup_on_leader(manager, f, request, n, loads_async, kind)
    )
    return manager


def _worker(tokens=128, *, rank_local=True, local_answer=True, loads_async=True):
    follows = []

    def follow(request, n):
        follows.append((request.request_id, n))
        return tokens

    worker = SimpleNamespace(
        rank_local_lookup=rank_local,
        local_lookup_answer=local_answer,
        lookup_loads_async=loads_async,
        follow_prefix_lookup=follow,
    )
    return worker, follows


class _Broadcast:
    """`mpi_broadcast` stand-in: records what each call sends; answers the leader's value (or `answer`)."""

    def __init__(self, answer=None):
        self.sent = []
        self.answer = answer

    def __call__(self, obj, root=0):
        self.sent.append(obj)
        return obj if obj is not None else self.answer


def _no_broadcast(obj, root=0):
    raise AssertionError("a local lookup answer entered the broadcast")


REQUEST = SimpleNamespace(request_id=7)


def test_switch_rules(monkeypatch):
    on, _ = _worker()
    assert _manager(None, on)._lookup_answer_is_local() is True
    assert (
        _manager(object(), on)._lookup_answer_is_local() is True
    )  # the leader skips the broadcast too
    assert _manager(None, on, adp=True)._lookup_answer_is_local() is False
    assert _manager(None, _worker(rank_local=False)[0])._lookup_answer_is_local() is False
    assert _manager(None, _worker(local_answer=False)[0])._lookup_answer_is_local() is False
    assert _manager(None, SimpleNamespace())._lookup_answer_is_local() is False
    # Truthy is not enough: only a worker that declares the switch engages it.
    assert _manager(None, _worker(local_answer=1)[0])._lookup_answer_is_local() is False


def test_leader_answers_without_a_broadcast(monkeypatch):
    monkeypatch.setattr(kvc, "mpi_broadcast", _no_broadcast)
    worker, follows = _worker()
    leader = _manager(object(), worker)
    assert leader._run_lookup_on_leader(lambda: (64, True), REQUEST, 8, True, "reserve") == (
        64,
        True,
    )
    assert follows == []  # the leader's own lookup is f(); no follower share


@pytest.mark.parametrize(
    "tokens,loads_async,kind,expected",
    [
        (128, True, "reserve", (128, True)),
        (128, False, "reserve", (128, False)),
        (0, True, "reserve", (0, False)),
        (128, False, "query", (128, False)),
        (None, True, "reserve", (0, False)),
    ],
)
def test_follower_answers_from_its_own_share_without_a_broadcast(
    monkeypatch, tokens, loads_async, kind, expected
):
    monkeypatch.setattr(kvc, "mpi_broadcast", _no_broadcast)
    worker, follows = _worker(tokens)
    follower = _manager(None, worker)
    got = follower._run_lookup_on_leader(lambda: 1 / 0, REQUEST, 8, loads_async, kind)
    assert got == expected and follows == [(7, 8)]


def test_switch_off_is_todays_path(monkeypatch):
    bcast = _Broadcast(answer=(96, True))
    monkeypatch.setattr(kvc, "mpi_broadcast", bcast)
    worker, follows = _worker(tokens=12345, local_answer=False)
    follower = _manager(None, worker)
    assert follower._run_lookup_on_leader(lambda: 1 / 0, REQUEST, 8, True, "reserve") == (96, True)
    assert bcast.sent == [None] and follows == [(7, 8)]
    leader = _manager(object(), worker)
    assert leader._run_lookup_on_leader(lambda: (96, True), REQUEST, 8, True, "reserve") == (
        96,
        True,
    )
    assert bcast.sent == [None, (96, True)]


def test_shadow_match_broadcasts_and_counts(monkeypatch):
    errors = []
    monkeypatch.setattr(kvc.logger, "error", lambda msg, *a, **k: errors.append(msg))
    bcast = _Broadcast(answer=(128, True))
    monkeypatch.setattr(kvc, "mpi_broadcast", bcast)
    worker, follows = _worker(tokens=128)
    leader = _manager(object(), worker, shadow=True)
    assert leader._run_lookup_on_leader(lambda: (128, True), REQUEST, 8, True, "reserve") == (
        128,
        True,
    )
    follower = _manager(None, worker, shadow=True)
    assert follower._run_lookup_on_leader(lambda: 1 / 0, REQUEST, 8, True, "reserve") == (128, True)
    assert bcast.sent == [(128, True), None] and follows == [(7, 8)]
    assert follower._lookup_shadow_counts == [1, 0] and errors == []


@pytest.mark.parametrize("leader_answer", [(256, True), (128, False), (0, False)])
def test_shadow_mismatch_is_logged_and_the_leaders_answer_wins(monkeypatch, leader_answer):
    """Mock FAIL: the follower's own answer differs from the broadcast one."""
    errors = []
    monkeypatch.setattr(kvc.logger, "error", lambda msg, *a, **k: errors.append(msg))
    monkeypatch.setattr(kvc, "mpi_rank", lambda: 2)
    monkeypatch.setattr(kvc, "mpi_broadcast", _Broadcast(answer=leader_answer))
    follower = _manager(None, _worker(tokens=128)[0], shadow=True)
    assert (
        follower._run_lookup_on_leader(lambda: 1 / 0, REQUEST, 8, True, "reserve") == leader_answer
    )
    assert follower._lookup_shadow_counts == [1, 1]
    assert len(errors) == 1 and errors[0].startswith(
        "HOSTPATH_SHADOW_MISMATCH rank=2 kind=reserve request=7"
    )
    assert f"leader={leader_answer} local=(128, True)" in errors[0]


def test_shadow_reports_its_count(monkeypatch):
    warnings = []
    monkeypatch.setattr(kvc.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    monkeypatch.setattr(kvc, "HOSTPATH_SHADOW_REPORT_EVERY", 3)
    monkeypatch.setattr(kvc, "mpi_rank", lambda: 3)
    monkeypatch.setattr(kvc, "mpi_broadcast", _Broadcast(answer=(128, True)))
    follower = _manager(None, _worker(tokens=128)[0], shadow=True)
    for _ in range(6):
        follower._run_lookup_on_leader(lambda: 1 / 0, REQUEST, 8, True, "reserve")
    assert [w for w in warnings if w.startswith("HOSTPATH_SHADOW ")] == [
        "HOSTPATH_SHADOW rank=3 lookups_compared=3 mismatches=0",
        "HOSTPATH_SHADOW rank=3 lookups_compared=6 mismatches=0",
    ]


def test_reserve_prefix_on_a_follower_uses_the_local_answer(monkeypatch):
    monkeypatch.setattr(kvc, "mpi_broadcast", _no_broadcast)
    worker, follows = _worker(tokens=3 * TPB, loads_async=True)
    manager = _manager(None, worker)
    manager.prefix_reservations_enabled = True
    manager.get_prefix_reservation = lambda request: None
    manager.has_pending_load = lambda request: False
    manager._next_prefix_reservation_id = 5
    manager._prefix_reservations = {}
    manager._prefix_requests = {}
    request = SimpleNamespace(request_id=7, is_dummy_request=False)
    reservation = kvc.KvCacheConnectorManager.reserve_prefix(manager, request, 2 * TPB)
    assert (
        reservation.reservation_id,
        reservation.start,
        reservation.end,
        reservation.is_async,
    ) == (5, 2 * TPB, 5 * TPB, True)
    assert follows == [(7, 2 * TPB)] and manager._prefix_reservations == {7: reservation}


def test_query_on_a_follower_is_synchronous(monkeypatch):
    monkeypatch.setattr(kvc, "mpi_broadcast", _no_broadcast)
    worker, follows = _worker(tokens=3 * TPB, loads_async=True)
    manager = _manager(None, worker)
    manager.capacity_only = False
    request = SimpleNamespace(request_id=7, is_dummy_request=False)
    assert kvc.KvCacheConnectorManager.query_num_new_matched_tokens(manager, request, 0) == (
        3 * TPB,
        False,
    )
    assert follows == [(7, 0)]


def test_manager_prints_the_package_line(monkeypatch):
    warnings = []
    monkeypatch.setattr(kvc.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    monkeypatch.setattr(kvc, "mpi_rank", lambda: 1)
    monkeypatch.delenv(kvc.FINISHED_PIPELINED_ENV, raising=False)
    monkeypatch.setenv(kvc.HOSTPATH_SHADOW_ENV, "1")
    worker = SimpleNamespace(capacity_only=False, rank_local_lookup=True, local_lookup_answer=True)
    kvc.KvCacheConnectorManager(worker, None)
    lines = [w for w in warnings if w.startswith("HOSTPATH_PKG=")]
    assert len(lines) == 1
    line = lines[0]
    assert line.startswith(
        f"HOSTPATH_PKG={kvc.HOSTPATH_PKG} rank=1 conn_md5={kvc._file_md5(kvc.__file__)} "
    )
    assert " local_lookup_answer=1 shadow=1 probe_at_enqueue=0 k_valid=0" in line
    assert kvc._file_md5(kvc.__file__) not in ("?", "") and kvc._file_md5(None) == "?"
