# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe at enqueue (TRTLLM_MOONCAKE_STORE_PROBE_AT_ENQUEUE=1, CTX-HOSTPATH §8, order-only).

Every rank probes its own keys of each newly broadcast prompt in the background; before the scheduling pass the ranks
agree on all of them in one allreduce; a lookup within K_VALID iterations is answered from the agreement with no
probe and no collective, else it runs as before. Four worker "ranks" run in one process against one fake store, with
the allreduce done across threads (the rank-local lookup harness). Checked here:

1. equivalence: on a frozen store every lookup's answer, and the leader's reservation, equals the lookup without
   probe at enqueue, for local starts at and past block 0, with and without sliding windows, under three knob sets;
2. race: random 0-200 ms probe delays and out-of-order completion, several passes, decision check on: no divergence,
   every answer still equal to the reference, the cache used exactly where the agreement allows it;
3. expiry: past K_VALID the lookup falls back and sees a later save; mock FAIL: with the K_VALID check disabled the
   same lookup serves the stale shorter answer and the equivalence check catches it;
4. stale key at load: fail-stop (no page from a missing key) with PROBE_ENQ_STALE_FAIL logged; a present key loads;
5. knob off: no probe, no collective, the lookup path unchanged; startup refuses a K_VALID the lease does not cover.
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
from test_mooncake_store_rank_local_lookup import WORLD, make_ranks, on_all_ranks, put

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
    _reuse_scope,
)

pytestmark = pytest.mark.cpu_only

KNOB_SETS = {
    "lease": {},
    "render": {"LOOKUP_STAGED_ENV": "1", "PROBE_CHUNK_ENV": "1024"},
    "render_one_round": {
        "LOOKUP_STAGED_ENV": "1",
        "PROBE_CHUNK_ENV": "1024",
        "LOOKUP_ONE_ROUND_ENV": "1",
    },
}


V32_KNOBS = (
    "PROBE_ENQ_START_ENV",
    "PROBE_ENQ_KEY_BUDGET_ENV",
    "PROBE_ENQ_SWITCH_US_ENV",
    "PROBE_ENQ_MAX_CHAINS_ENV",
    "PROBE_ENQ_ONE_ROUND_ENV",
    "PROBE_ENQ_REWIND_ENV",
)


def _arm(
    monkeypatch,
    knobs="lease",
    *,
    pae=True,
    k_valid=None,
    p99=None,
    check=True,
    lease="60000",
    reuse="40000",
    **v32,
):
    """``v32``: the v3.2 / v3.3 knobs by constant name without ``_ENV`` (e.g. ``PROBE_ENQ_START="1"``); unset = off."""
    for name in (
        "LOOKUP_STAGED_ENV",
        "PROBE_CHUNK_ENV",
        "LOOKUP_ONE_ROUND_ENV",
        "LOOKUP_PREFETCH_ENV",
        *V32_KNOBS,
    ):
        monkeypatch.delenv(getattr(worker_module, name), raising=False)
    for name, value in v32.items():
        assert name + "_ENV" in V32_KNOBS, name
        monkeypatch.setenv(getattr(worker_module, name + "_ENV"), str(value))
    for name, value in KNOB_SETS[knobs].items():
        monkeypatch.setenv(getattr(worker_module, name), value)
    monkeypatch.setenv(worker_module.LOOKUP_LOCAL_ANSWER_ENV, "1")
    for name, value in (
        (worker_module.LOOKUP_LEASE_MS_ENV, lease),
        (worker_module.LOOKUP_REUSE_MS_ENV, reuse),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    if pae:
        monkeypatch.setenv(worker_module.PROBE_AT_ENQUEUE_ENV, "1")
    else:
        monkeypatch.delenv(worker_module.PROBE_AT_ENQUEUE_ENV, raising=False)
    for name, value in (
        (worker_module.PROBE_ENQ_K_VALID_ENV, k_valid),
        (worker_module.PROBE_ENQ_P99_STEP_MS_ENV, p99),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, str(value))
    if check:
        monkeypatch.setenv(worker_module.PROBE_ENQ_CHECK_ENV, "1")
    else:
        monkeypatch.delenv(worker_module.PROBE_ENQ_CHECK_ENV, raising=False)


def _req(rid, tokens, cache_salt=None):
    request = make_request(rid, tokens, cache_salt=cache_salt)
    request.get_num_tokens = lambda _beam=0, _n=len(tokens): _n
    return request


def _item(rid, tokens, cache_salt=None, as_array=False):
    """A request entering the active set, as `_fetch_and_activate_new_requests` hands it to the probes (v3.1).

    ``as_array``: the executor kept the int32 prompt array (`py_prompt_tokens_i32`, TRTLLM_CTX_TOKEN_ARRAY with
    HASH_FROM_ARRAY), which the probe hashes instead of `get_tokens(0)`.
    """
    request = _req(rid, tokens, cache_salt=cache_salt)
    if as_array:
        import numpy as np

        request.py_prompt_tokens_i32 = np.asarray(tokens, dtype=np.int32)

        def no_list(*_args):
            raise AssertionError(
                "the probe converted the prompt to a list although the int32 array was there"
            )

        request.get_tokens = no_list
    return request


def _leader(worker, rewind_tokens=TPB):
    llm_args = make_llm_args()
    llm_args.kv_cache_config.block_reuse_config = SimpleNamespace(
        swa_endpoint_rewind_tokens=rewind_tokens
    )
    scheduler = MooncakeStoreConnectorScheduler(llm_args)
    scheduler._worker = worker
    return scheduler


def _store(fake_store, workers, tokens, upto, *, rank_offset=0, window_holes=()):  # noqa: F811
    """Store the first ``upto`` blocks (``upto - rank * rank_offset`` on rank r) of a prompt, windows at that end."""
    scope = _reuse_scope(_req(0, tokens))
    chain = BlockHashChain(TPB, scope=scope)
    chain.extend(list(tokens))
    for rank, worker in enumerate(workers):
        n = max(0, upto - rank * rank_offset)
        for block_hash in chain.hashes[:n]:
            for group in worker._namespaces:
                if group not in worker._life_cycles:
                    put(fake_store, worker, group, block_hash)
        for group in worker._life_cycles:
            end = min(len(chain.hashes), n)
            _, stale_end = worker.stale_blocks(group, end * TPB)
            for block in [*range(0, min(worker.sink_blocks(group), end)), *range(stale_end, end)]:
                if block not in window_holes:
                    put(fake_store, worker, group, chain.hashes[block])


def _ask(leader, rank, worker, request, local, index, entry="reserve_prefix"):
    """One rank's part in one lookup, as the connector manager answers it with local answers on."""
    if rank == 0:
        if entry == "reserve_prefix":
            return tuple(leader.reserve_prefix(request, local, index))
        return tuple(leader.get_num_new_matched_tokens(request, local))
    tokens = worker.follow_prefix_lookup(request, local)
    loads_async = worker.lookup_loads_async if entry == "reserve_prefix" else False
    return (tokens, bool(loads_async and tokens > 0))


def _pass(workers, leader, iteration, items, lookups, entry="reserve_prefix", agree=True):
    """One scheduling pass on every rank: enqueue this pass's items, agree, then the lookups in order."""

    def run(rank, worker):
        worker.enqueue_store_probes(items, iteration)
        if agree:
            worker.agree_store_probes(iteration)
        return [
            _ask(leader, rank, worker, req, local, i, entry)
            for i, (req, local) in enumerate(lookups)
        ]

    answers = on_all_ranks(workers, run)
    assert answers[1:] == [answers[0]] * (WORLD - 1), answers
    return answers[0]


def _reference(workers, lookups, entry="reserve_prefix"):
    """The same lookups without probe at enqueue (a fresh leader; every rank's probe-at-enqueue switch off)."""
    saved = [w._pae for w in workers]
    for w in workers:
        w._pae = False
    try:
        leader = _leader(workers[0])

        def run(rank, worker):
            return [
                _ask(leader, rank, worker, req, local, i, entry)
                for i, (req, local) in enumerate(lookups)
            ]

        answers = on_all_ranks(workers, run)
        assert answers[1:] == [answers[0]] * (WORLD - 1)
        return answers[0], leader
    finally:
        for w, s in zip(workers, saved):
            w._pae = s


def _reservations(leader):
    return sorted(
        (rid, r.start, r.end, sorted(r.window_present_from.items()))
        for rid, state in leader._requests.items()
        for r in state.reservations.values()
    )


def _prompts(rng, n, base=1000):
    out = []
    for k in range(n):
        blocks = rng.randrange(2, 20)
        out.append(
            (
                base + k,
                [(base + k) * 10_000 + t for t in range(blocks * TPB + rng.randrange(1, TPB + 1))],
            )
        )
    return out


# ---- 1. equivalence on a frozen store ----


@pytest.mark.parametrize("knobs", sorted(KNOB_SETS))
@pytest.mark.parametrize("windowed", [False, True])
@pytest.mark.parametrize("entry", ["reserve_prefix", "get_num_new_matched_tokens"])
def test_enqueue_answers_equal_the_schedule_time_lookup(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    knobs,
    windowed,
    entry,  # noqa: F811
):  # noqa: F811
    _arm(monkeypatch, knobs)
    rng = random.Random(f"pae-eq-{knobs}-{windowed}-{entry}")
    layout = make_window_layout(num_slots=64) if windowed else make_layout(num_groups=2)
    prompts = _prompts(rng, 14)
    with make_ranks(fake_store, monkeypatch, layout, rewind_tokens=TPB) as workers:
        assert all(w.probe_at_enqueue for w in workers)
        for k, (rid, tokens) in enumerate(prompts):
            n_blocks = (len(tokens) - 1) // TPB
            upto = [0, n_blocks, max(1, n_blocks // 2), n_blocks + 3][k % 4]
            holes = (max(0, upto - 2),) if (windowed and k % 5 == 4) else ()
            _store(fake_store, workers, tokens, upto, window_holes=holes)
        leader = _leader(workers[0])
        # Half the prompts arrive with the binding's int32 array (hashed with `extend_array`), half as a list only.
        items = [
            _item(rid, tokens, as_array=bool(k % 2)) for k, (rid, tokens) in enumerate(prompts)
        ]
        lookups = []
        for rid, tokens in prompts:
            for local in (0, TPB, 3 * TPB):
                if local < len(tokens):
                    lookups.append((_req(rid, tokens), local))
        got = _pass(workers, leader, 7, items, lookups, entry)
        expected, ref_leader = _reference(workers, lookups, entry)
        assert got == expected
        if entry == "reserve_prefix":
            assert _reservations(leader) == _reservations(ref_leader)
        stats = workers[0]._pae_stats
        assert stats["agreed"] == len(prompts) and stats["not_agreed"] == 0
        assert stats["used"] + stats["used_miss"] > len(lookups) // 3
        assert stats["fb_expired"] == 0 and stats["fb_mismatch"] == 0 and stats["fb_none"] == 0
        assert all(w._pae_stats["used"] == stats["used"] for w in workers)
        # Every enqueue chain was taken (the leader's into its request state, followers' on fallback) or dropped.
        assert all(len(w._pae_chains) == 0 for w in workers)
        # Mock FAIL: a cached answer one block short is not the lookup's answer.
        bad = list(got)
        hit = next(i for i, (count, _) in enumerate(got) if count)
        bad[hit] = (got[hit][0] - TPB, got[hit][1])
        assert bad != expected


def test_ranks_holding_different_runs_fall_back(store_config, fake_store, monkeypatch):  # noqa: F811
    _arm(monkeypatch)
    tokens = list(range(12 * TPB + 1))
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        _store(fake_store, workers, tokens, 9, rank_offset=1)  # rank r holds 9 - r blocks
        leader = _leader(workers[0])
        lookups = [(_req(5, tokens), 0)]
        got = _pass(workers, leader, 3, [_item(5, tokens)], lookups)
        expected, _ = _reference(workers, lookups)
        assert got == expected and got[0][0] == 6 * TPB
        for w in workers:
            assert (
                w._pae_stats["not_agreed"] == 1
                and w._pae_stats["fb_none"] == 1
                and w._pae_stats["used"] == 0
            )


def test_fallbacks_reuse_the_enqueue_chain_on_every_rank(store_config, fake_store, monkeypatch):  # noqa: F811
    """A fallback lookup hashes nothing again: the leader and every follower adopt the chain the probe built."""
    _arm(monkeypatch)
    tokens = list(range(12 * TPB + 1))
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        _store(
            fake_store, workers, tokens, 9, rank_offset=1
        )  # ranks hold different runs: every rank falls back
        leader = _leader(workers[0])
        guarded = _req(5, tokens)

        def no_second_hash(*_args):
            raise AssertionError("the prompt was read again for a second hash")

        guarded.get_tokens = no_second_hash
        got = _pass(workers, leader, 3, [_item(5, tokens, as_array=True)], [(guarded, 0)])
        expected, _ = _reference(workers, [(_req(5, tokens), 0)])
        assert got == expected
        assert all(w._pae_stats["fb_none"] == 1 and len(w._pae_chains) == 0 for w in workers)


def test_a_lookup_starting_where_the_agreed_run_stops_is_answered_exactly(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,  # noqa: F811
):
    """The device holds the previous turn and the store the same prefix: the lookup starts at the store's first miss.

    v3 fell back here (past_run, 43 % of the G4 fallbacks); the answer is a miss, exactly what the probe finds.
    """
    _arm(monkeypatch)
    tokens = list(range(12 * TPB + 1))
    for windowed in (False, True):
        layout = make_window_layout(num_slots=64) if windowed else make_layout(num_groups=2)
        with make_ranks(fake_store, monkeypatch, layout, rewind_tokens=TPB) as workers:
            fake_store.objects.clear()
            _store(fake_store, workers, tokens, 4)
            leader = _leader(workers[0])
            lookups = [(_req(8, tokens), 4 * TPB), (_req(8, tokens), 6 * TPB)]
            got = _pass(workers, leader, 3, [_item(8, tokens)], lookups)
            expected, _ = _reference(workers, lookups)
            assert got == expected and got[0][0] == 0
            for w in workers:
                assert w._pae_stats["used_miss"] == 1 and w._pae_stats["fb_past_run"] == 1


def test_requests_are_probed_as_they_enter_the_active_set(monkeypatch):
    """v3.1 hook: the probes start in `_fetch_and_activate_new_requests` (same pass, before the agreement), with the
    validated requests in order and the iteration counter; the broadcast no longer starts any (a request waiting in
    the queue for longer than K_VALID made v3's probes expire before the request was scheduled)."""
    import inspect

    from tensorrt_llm._torch.pyexecutor import py_executor as pe

    assert "enqueue_store_probes" not in inspect.getsource(
        pe.PyExecutor._fetch_and_enqueue_requests
    )
    source = inspect.getsource(pe.PyExecutor._prepare_and_schedule_batch)
    assert (
        source.index("_fetch_and_activate_new_requests")
        < source.index("agree_store_probes")
        < source.index("self._schedule(")
    )
    calls = []
    good, bad, also_good = (
        SimpleNamespace(name="a"),
        SimpleNamespace(name="bad"),
        SimpleNamespace(name="b"),
    )

    def validate(request):
        if request is bad:
            raise ValueError("invalid")

    executor = SimpleNamespace(
        waiting_queue=object(),
        active_requests=[],
        _fetch_new_requests=lambda waiting_queue, active: [good, bad, also_good],
        _validate_request=validate,
        _mm_encoder_item_scheduling_enabled=False,
        _handle_errors=lambda *a, **k: None,
        enable_attention_dp=False,
        iter_counter=17,
        kv_connector_manager=SimpleNamespace(
            enqueue_store_probes=lambda reqs, it: calls.append((list(reqs), it))
        ),
    )
    out = pe.PyExecutor._fetch_and_activate_new_requests(executor)
    assert out == [good, also_good] and executor.active_requests == [good, also_good]
    assert calls == [([good, also_good], 17)]
    # Attention DP or no connector: no probes.
    executor.enable_attention_dp = True
    pe.PyExecutor._fetch_and_activate_new_requests(executor)
    executor.enable_attention_dp, executor.kv_connector_manager = False, None
    pe.PyExecutor._fetch_and_activate_new_requests(executor)
    assert len(calls) == 1


def test_local_start_past_the_agreed_run_falls_back(store_config, fake_store, monkeypatch):  # noqa: F811
    _arm(monkeypatch)
    tokens = list(range(12 * TPB + 1))
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        _store(fake_store, workers, tokens, 4)
        leader = _leader(workers[0])
        lookups = [(_req(6, tokens), 5 * TPB), (_req(6, tokens), 2 * TPB)]
        got = _pass(workers, leader, 3, [_item(6, tokens)], lookups)
        expected, _ = _reference(workers, lookups)
        assert got == expected
        for w in workers:
            assert w._pae_stats["fb_past_run"] == 1 and w._pae_stats["used"] == 1


# ---- 2. race ----


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("windowed", [False, True])
def test_random_probe_delays_never_diverge(store_config, fake_store, monkeypatch, windowed, seed):  # noqa: F811
    _arm(monkeypatch, "render")
    rng = random.Random(f"pae-race-{windowed}-{seed}")
    layout = make_window_layout(num_slots=64) if windowed else make_layout(num_groups=2)
    prompts = _prompts(rng, 12, base=2000)
    with make_ranks(fake_store, monkeypatch, layout, rewind_tokens=TPB) as workers:
        ragged = 0
        for k, (rid, tokens) in enumerate(prompts):
            n_blocks = (len(tokens) - 1) // TPB
            upto = rng.choice([0, n_blocks // 2, n_blocks])
            _store(fake_store, workers, tokens, upto, rank_offset=int(k % 6 == 5))
            # Ranks holding different runs (rank r holds upto - r blocks) cannot agree; a common miss can.
            ragged += int(k % 6 == 5 and upto > 0)
        for rank, worker in enumerate(workers):
            probe, delay_rng = worker._probe, random.Random(f"{seed}-{rank}")

            def slow_probe(keys, _probe=probe, _rng=delay_rng):
                time.sleep(_rng.uniform(0, 0.2))
                return _probe(keys)

            worker._probe = slow_probe
        leader = _leader(workers[0])
        lookups_all, got_all = [], []
        for iteration, start in enumerate(range(0, len(prompts), 4)):
            batch = prompts[start : start + 4]
            items = [_item(rid, tokens, as_array=bool(rid % 2)) for rid, tokens in batch]
            # This pass looks up its own new requests and every earlier one again.
            lookups = [(_req(rid, tokens), 0) for rid, tokens in prompts[: start + len(batch)]]
            got_all += _pass(workers, leader, iteration, items, lookups)
            lookups_all += lookups
        on_all_ranks(
            workers, lambda r, w: w.agree_store_probes(99)
        )  # checks the last pass's decisions
        for w in workers:
            assert w._probe.__name__ == "slow_probe"
            w._probe = w._probe.__defaults__[0]
        expected, _ = _reference(workers, lookups_all)
        assert got_all == expected
        stats = [w._pae_stats for w in workers]
        assert all(s["divergence"] == 0 for s in stats)
        assert (
            len({(s["used"], s["used_miss"], s["fallback"], s["not_agreed"]) for s in stats}) == 1
        )
        assert stats[0]["not_agreed"] == ragged
        assert stats[0]["used"] + stats[0]["used_miss"] > 0


def test_decision_check_catches_divergence(store_config, fake_store, monkeypatch):  # noqa: F811
    """Mock FAIL for the rank-consistency check: one rank reports a different previous-pass decision list."""
    _arm(monkeypatch)
    errors = []
    monkeypatch.setattr(worker_module.logger, "error", lambda msg, *a, **k: errors.append(msg))
    with make_ranks(fake_store, monkeypatch, make_layout()) as workers:
        workers[2]._pae_decisions = [(1, "cached", 4)]
        on_all_ranks(workers, lambda r, w: w.agree_store_probes(1))
        assert all(w._pae_stats["divergence"] == 1 for w in workers)
        assert sum(1 for e in errors if e.startswith("PROBE_ENQ_DIVERGENCE")) == WORLD
        on_all_ranks(
            workers, lambda r, w: w.agree_store_probes(2)
        )  # same (empty) lists again: no new divergence
        assert all(w._pae_stats["divergence"] == 1 for w in workers)


# ---- 3. expiry ----


def _expiry_case(fake_store, monkeypatch, disable_k_valid):  # noqa: F811
    tokens = list(range(14 * TPB + 1))
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        _store(fake_store, workers, tokens, 3)
        leader = _leader(workers[0])
        if disable_k_valid:
            for w in workers:
                w._pae_k_valid = 10**9
        _pass(workers, leader, 0, [_item(9, tokens)], [])
        _store(fake_store, workers, tokens, 10)  # a later save: a fresh lookup now finds 10 blocks
        lookups = [(_req(9, tokens), 0)]
        got = _pass(
            workers, _leader(workers[0]), worker_module.PROBE_ENQ_K_VALID_DEFAULT + 1, [], lookups
        )
        expected, _ = _reference(workers, lookups)
        return got, expected, [w._pae_stats for w in workers]


def test_past_k_valid_the_lookup_falls_back_and_sees_a_later_save(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,  # noqa: F811
):  # noqa: F811
    _arm(monkeypatch)
    got, expected, stats = _expiry_case(fake_store, monkeypatch, disable_k_valid=False)
    assert got == expected and got[0][0] == 10 * TPB
    assert all(s["expired"] == 1 and s["fb_none"] == 1 and s["used"] == 0 for s in stats)


def test_mock_fail_without_the_k_valid_check_serves_a_stale_answer(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,  # noqa: F811
):  # noqa: F811
    """The same scenario with the K_VALID check disabled must FAIL the equivalence check."""
    _arm(monkeypatch)
    got, expected, stats = _expiry_case(fake_store, monkeypatch, disable_k_valid=True)
    assert got != expected  # the check the previous test relies on catches the stale shorter answer
    assert got[0][0] == 3 * TPB and expected[0][0] == 10 * TPB
    assert all(s["used"] == 1 for s in stats)


# ---- 4. a key gone at load ----


def test_a_key_gone_at_load_is_fail_stop_and_logged(store_config, fake_store, monkeypatch):  # noqa: F811
    _arm(monkeypatch)
    errors = []
    monkeypatch.setattr(worker_module.logger, "error", lambda msg, *a, **k: errors.append(msg))
    with make_ranks(fake_store, monkeypatch, make_layout()) as workers:
        worker = workers[1]
        worker._pae_served[42] = None
        transfers = [SimpleNamespace(request_id=42, pages=[])]
        monkeypatch.setattr(
            worker, "_resolve", lambda t: (["k-a", "k-b"], [[0], [0]], [[8], [8]], 2)
        )
        gets = []
        monkeypatch.setattr(
            worker,
            "_get_batch",
            lambda keys, a, s: gets.append(list(keys)) or ([8] * len(keys), []),
        )
        fake_store.objects.update({"k-a"})  # k-b was evicted after the probe at enqueue
        with pytest.raises(RuntimeError, match="left the pool"):
            worker._load_pages(transfers, None, 0, reprobe=True)
        assert gets == []  # nothing was read from the pool
        assert any(e.startswith("PROBE_ENQ_STALE_FAIL rank=1 requests=[42]") for e in errors)
        monkeypatch.setattr(worker, "_get_batch", lambda keys, a, s: ([], list(keys)))
        with pytest.raises(RuntimeError, match="failed to load"):
            worker._load_pages(transfers, None, 0)
        assert sum(1 for e in errors if e.startswith("PROBE_ENQ_STALE_FAIL")) == 2
        # Lease honoured: both keys still there, the load goes through and nothing is logged.
        fake_store.objects.update({"k-b"})
        monkeypatch.setattr(worker, "_get_batch", lambda keys, a, s: ([8] * len(keys), []))
        worker._load_pages(transfers, None, 0, reprobe=True)
        assert sum(1 for e in errors if e.startswith("PROBE_ENQ_STALE_FAIL")) == 2
        # A request not served at enqueue fails as before, without the probe-at-enqueue line.
        monkeypatch.setattr(worker, "_get_batch", lambda keys, a, s: ([], list(keys)))
        with pytest.raises(RuntimeError):
            worker._load_pages([SimpleNamespace(request_id=7, pages=[])], None, 0)
        assert sum(1 for e in errors if e.startswith("PROBE_ENQ_STALE_FAIL")) == 2


# ---- 5. knob off, startup rules ----


def test_knob_off_probes_nothing_and_enters_no_collective(store_config, fake_store, monkeypatch):  # noqa: F811
    _arm(monkeypatch, pae=False)
    with make_ranks(fake_store, monkeypatch, make_layout()) as workers:
        assert not any(w.probe_at_enqueue for w in workers)
        tokens = list(range(6 * TPB + 1))
        fake_store.exist_calls.clear()
        for w in workers:
            w.enqueue_store_probes([_item(1, tokens)], 0)
            w.agree_store_probes(0)
            assert w.cached_prefix_hit(1, 0, len(tokens), _reuse_scope(_req(1, tokens))) is None
            assert w.take_enqueue_chain(1, None, len(tokens)) is None
        assert fake_store.exist_calls == [] and workers[0]._test_reducer.calls == [0] * WORLD


@pytest.mark.parametrize(
    "k_valid,p99,lease,reuse,error",
    [
        (40, 400, "60000", "40000", None),
        (50, 400, "60000", "40000", "below a third"),  # 20 s = a third of the lease
        (
            40,
            1100,
            "300000",
            "40000",
            "at most",
        ),  # 44 s: under a third of a 300 s lease, above reuse 40 s
        (40, 400, None, "40000", "needs"),
        (40, 400, "60000", None, "needs"),
    ],
)
def test_startup_refuses_a_k_valid_the_lease_does_not_cover(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    k_valid,
    p99,
    lease,
    reuse,
    error,  # noqa: F811
):
    _arm(monkeypatch, k_valid=k_valid, p99=p99, lease=lease, reuse=reuse)
    if error is None:
        with make_ranks(fake_store, monkeypatch, make_layout()) as workers:
            assert all(
                w.probe_at_enqueue and w.probe_at_enqueue_k_valid == k_valid for w in workers
            )
    else:
        with pytest.raises(ValueError, match=error):
            with make_ranks(fake_store, monkeypatch, make_layout()):
                pass


def test_needs_local_answers_or_stays_off(store_config, fake_store, monkeypatch):  # noqa: F811
    _arm(monkeypatch)
    monkeypatch.delenv(worker_module.LOOKUP_LOCAL_ANSWER_ENV)
    with make_ranks(fake_store, monkeypatch, make_layout()) as workers:
        assert not any(w.probe_at_enqueue for w in workers)


@pytest.mark.parametrize("as_array", [False, True])
def test_the_leader_adopts_the_enqueue_chain(store_config, fake_store, monkeypatch, as_array):  # noqa: F811
    _arm(monkeypatch)
    tokens = list(range(9 * TPB + 2))
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        _store(fake_store, workers, tokens, 5)
        leader = _leader(workers[0])
        _pass(workers, leader, 1, [_item(3, tokens, as_array=as_array)], [(_req(3, tokens), 0)])
        state = leader._requests[3]
        fresh = BlockHashChain(TPB, scope=_reuse_scope(_req(3, tokens)))
        fresh.extend(tokens)
        assert list(state.chain.hashes) == list(fresh.hashes)
        assert workers[0]._pae_chains == {} and all(w._pae_chains == {} for w in workers[1:])


# ---- the connector manager ----


def test_manager_forwards_on_tp_only_and_prints_the_package_line(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kvc

    calls = []
    worker = SimpleNamespace(
        capacity_only=False,
        rank_local_lookup=True,
        local_lookup_answer=True,
        probe_at_enqueue=True,
        probe_at_enqueue_k_valid=40,
        enqueue_store_probes=lambda items, it: calls.append(("enqueue", len(items), it)),
        agree_store_probes=lambda it: calls.append(("agree", it)),
    )
    tp = SimpleNamespace(worker=worker, enable_attention_dp=False)
    adp = SimpleNamespace(worker=worker, enable_attention_dp=True)
    for manager in (tp, adp):
        manager._probe_at_enqueue = lambda m=manager: kvc.KvCacheConnectorManager._probe_at_enqueue(
            m
        )
        kvc.KvCacheConnectorManager.enqueue_store_probes(manager, [1, 2], 5)
        kvc.KvCacheConnectorManager.enqueue_store_probes(manager, [], 5)
        kvc.KvCacheConnectorManager.agree_store_probes(manager, 6)
    assert calls == [("enqueue", 2, 5), ("agree", 6)]
    warnings = []
    monkeypatch.setattr(kvc.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    monkeypatch.setattr(kvc, "mpi_rank", lambda: 1)
    monkeypatch.delenv(kvc.FINISHED_PIPELINED_ENV, raising=False)
    monkeypatch.delenv(kvc.HOSTPATH_SHADOW_ENV, raising=False)
    kvc.KvCacheConnectorManager(worker, None)
    lines = [w for w in warnings if w.startswith("HOSTPATH_PKG=")]
    assert len(lines) == 1 and lines[0].startswith("HOSTPATH_PKG=pae-v38 rank=1 ")
    # A worker without the v3.2 settings (or not armed) prints zeros for them, last on the line.
    assert lines[0].endswith(
        " local_lookup_answer=1 shadow=0 probe_at_enqueue=1 k_valid=40"
        " probe_start=0 key_budget=0 switch_us=0 max_chains=0 one_round=0 rewind=0 fast_parse=0 gc_nvtx=0 range_cpu=0"
        " load_vec=0 native_prio=0 token_delta=0 page_delta=0 coll_timeout_s=0 entry_check=0 meta_wire=0 save_flag=0"
    )
    warnings.clear()
    worker.probe_at_enqueue_settings = (
        "probe_start=1 key_budget=4096 switch_us=1000 max_chains=16 one_round=2 rewind=64"
    )
    worker.probe_fast_parse, worker.gc_nvtx, worker.range_cpu, worker.load_vec = (
        True,
        True,
        True,
        True,
    )
    kvc.KvCacheConnectorManager(worker, None)
    lines = [w for w in warnings if w.startswith("HOSTPATH_PKG=")]
    assert len(lines) == 1 and lines[0].endswith(
        " probe_at_enqueue=1 k_valid=40 probe_start=1 key_budget=4096 switch_us=1000 max_chains=16"
        " one_round=2 rewind=64 fast_parse=1 gc_nvtx=1 range_cpu=1 load_vec=1 native_prio=0"
        " token_delta=0 page_delta=0 coll_timeout_s=0 entry_check=0 meta_wire=0 save_flag=0"
    )
    # Nothing engaged (a stock run with the overlay mounted): no package line, so stock runs log nothing new.
    warnings.clear()
    kvc.KvCacheConnectorManager(SimpleNamespace(capacity_only=False), None)
    assert [w for w in warnings if w.startswith("HOSTPATH_PKG=")] == []
    # pae-v37: a KV knob alone (native priority, token delta, its shadow, page delta) prints the line too.
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm

    for knob, tail in (
        (
            "native",
            " native_prio=1 token_delta=0 page_delta=0 coll_timeout_s=0 entry_check=0 meta_wire=0 save_flag=0",
        ),
        (
            "token_delta",
            " native_prio=0 token_delta=1 page_delta=0 coll_timeout_s=0 entry_check=0 meta_wire=0 save_flag=0",
        ),
        (
            "page_delta",
            " native_prio=0 token_delta=0 page_delta=2 coll_timeout_s=0 entry_check=0 meta_wire=0 save_flag=0",
        ),
        (
            "coll_timeout",
            " native_prio=0 token_delta=0 page_delta=0 coll_timeout_s=90 entry_check=0 meta_wire=0 save_flag=0",
        ),
        (
            "entry_check",
            " native_prio=0 token_delta=0 page_delta=0 coll_timeout_s=0 entry_check=1 meta_wire=0 save_flag=0",
        ),
        (
            "meta_wire",
            " native_prio=0 token_delta=0 page_delta=0 coll_timeout_s=0 entry_check=0 meta_wire=1 save_flag=0",
        ),
        (
            "save_flag",
            " native_prio=0 token_delta=0 page_delta=0 coll_timeout_s=0 entry_check=0 meta_wire=0 save_flag=1",
        ),
    ):
        with monkeypatch.context() as m:
            m.delenv("TRTLLM_KV_NATIVE_SWA_PRIORITY", raising=False)
            if knob == "native":
                m.setenv("TRTLLM_KV_NATIVE_SWA_PRIORITY", "1")
            m.setattr(kvc, "_TOKEN_DELTA", knob == "token_delta")
            m.setattr(kvm, "_PAGE_DELTA_MODE", 2 if knob == "page_delta" else 0)
            m.setattr(kvc, "_COLLECTIVE_TIMEOUT_S", 90.0 if knob == "coll_timeout" else 0.0)
            m.setattr(kvc, "_META_WIRE", knob == "meta_wire")
            m.setattr(kvc, "_LOCAL_SAVE_FLAG", 1 if knob == "save_flag" else 0)
            m.delenv("TRTLLM_MOONCAKE_STORE_LOOKUP_ENTRY_CHECK", raising=False)
            if knob == "entry_check":
                m.setenv("TRTLLM_MOONCAKE_STORE_LOOKUP_ENTRY_CHECK", "1")
            warnings.clear()
            kvc.KvCacheConnectorManager(SimpleNamespace(capacity_only=False), None)
            lines = [w for w in warnings if w.startswith("HOSTPATH_PKG=")]
            assert len(lines) == 1 and lines[0].startswith("HOSTPATH_PKG=pae-v38 rank=1 "), knob
            assert lines[0].endswith(tail), (knob, lines[0])


# ---- v3.2 (each knob off by default; off = v3.1) ----


def _full_keys_per_block(worker):
    return sum(1 for g in worker._peer_namespaces if g not in worker._life_cycles)


def _record_vectors(workers):
    """Wrap every rank's `_agree_min`: the lengths of the vectors it reduces, per rank."""
    lengths = [[] for _ in workers]
    for rank, worker in enumerate(workers):
        inner = worker._agree_min

        def wrapped(values, _inner=inner, _out=lengths[rank]):
            _out.append(len(values))
            return _inner(values)

        worker._agree_min = wrapped
    return lengths


def _turns(prev_blocks=8, extra_blocks=4):
    """A session's two turns: the second prompt extends the first (same block hashes over the first's blocks)."""
    prev = list(range(prev_blocks * TPB + 1))
    return prev, prev + list(range(10**6, 10**6 + extra_blocks * TPB))


def test_v32_knobs_off_reduce_the_v31_vector_and_report_after_probe_ms(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,  # noqa: F811
):  # noqa: F811
    """Knobs off: the v3.1 allreduce payload (5 slots per request) and settings; the summary line keeps every v3.1
    field and puts the new run totals after probe_ms_per_pass; PROBE_ENQ_START adds exactly one slot per request."""
    import re

    prev, nxt = _turns()
    for start, head in ((None, 5), ("1", 6)):
        kwargs = {} if start is None else {"PROBE_ENQ_START": start}
        _arm(monkeypatch, check=False, **kwargs)
        fake_store.objects.clear()
        with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
            _store(fake_store, workers, nxt, 10)
            lengths = _record_vectors(workers)
            leader = _leader(workers[0])
            _pass(workers, leader, 1, [_item(1, prev), _item(2, nxt)], [])
            assert all(lens == [2 * head] for lens in lengths), lengths
            expected = (
                "probe_start=0 key_budget=0 switch_us=0 max_chains=128 one_round=0 rewind=0"
                if start is None
                else ("probe_start=1 key_budget=0 switch_us=0 max_chains=128 one_round=0 rewind=0")
            )
            assert all(w.probe_at_enqueue_settings == expected for w in workers)
            infos = []
            monkeypatch.setattr(
                worker_module.logger, "info", lambda msg, *a, **k: infos.append(msg)
            )
            workers[0]._pae_report()
            line = infos[-1]
            v31 = re.match(
                r"PROBE_ENQ rank=0 passes=1 enqueued=2 agreed=2 not_agreed=0 expired=0 used=0 used_miss=0 "
                r"fallback=0 \(none 0, expired 0, mismatch 0, past_run 0, window 0\) probe_errors=0 divergence=0 "
                r"PROBE_ENQ_WAIT mean_ms=[0-9.]+ max_ms=[0-9.]+ probe_ms_per_pass=([0-9.]+) ",
                line,
            )
            assert v31, line
            tail = line[v31.end() :]
            assert re.fullmatch(
                r"pae_keys=\d+ pae_calls=\d+ pae_rounds=\d+ fb_below_start=0 budget_skips=0 "
                r"band_probes=0 rewind_served=0 rewind_inexact=0",
                tail,
            ), tail


@pytest.mark.parametrize("windowed", [False, True])
def test_probe_start_answers_equal_the_lookup_and_probes_fewer_keys(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    windowed,  # noqa: F811
):
    """Multi-turn: the second turn's probe starts where the first turn's prompt ended. Lookups at or past that start
    are answered from the agreement and equal the lookup; a lookup below it falls back (below_start), also equal."""
    prev, nxt = _turns()
    layout = make_window_layout(num_slots=64) if windowed else make_layout(num_groups=2)
    keys_by_knob = {}
    for start in ("0", "1"):
        _arm(monkeypatch, PROBE_ENQ_START=start)
        fake_store.objects.clear()
        with make_ranks(fake_store, monkeypatch, layout, rewind_tokens=TPB) as workers:
            _store(fake_store, workers, nxt, 10)
            leader = _leader(workers[0])
            _pass(workers, leader, 1, [_item(1, prev)], [])
            before = [w._pae_stats["pae_keys"] for w in workers]
            lookups = [(_req(2, nxt), local) for local in (8 * TPB, 9 * TPB, 2 * TPB, 11 * TPB)]
            got = _pass(workers, leader, 2, [_item(2, nxt)], lookups)
            expected, _ = _reference(workers, lookups)
            assert got == expected
            keys_by_knob[start] = sum(w._pae_stats["pae_keys"] - b for w, b in zip(workers, before))
            stats = workers[0]._pae_stats
            assert all(w._pae_agreed[2].start == (8 if start == "1" else 0) for w in workers)
            if start == "1":
                answered = (
                    stats["used"] + stats["used_miss"] + (stats["fb_window"] if windowed else 0)
                )
                assert stats["fb_below_start"] >= 1 and answered >= 1
                assert all(
                    w._pae_stats["fb_below_start"] == stats["fb_below_start"] for w in workers
                )
            else:
                assert stats["fb_below_start"] == 0
    # The second turn's probe skipped the first turn's 8 blocks on every rank.
    assert keys_by_knob["1"] < keys_by_knob["0"], keys_by_knob


def _hole_case(fake_store, monkeypatch, drop_the_check):  # noqa: F811
    """Block 3 missing on every rank; the second turn's probe starts at 8 and finds blocks 8-9 present."""
    prev, nxt = _turns()
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        _store(fake_store, workers, nxt, 10)
        chain = BlockHashChain(TPB, scope=_reuse_scope(_req(0, nxt)))
        chain.extend(list(nxt))
        for worker in workers:
            for group in worker._namespaces:
                fake_store.objects.discard(worker._namespaces[group].key(chain.hashes[3]))
        leader = _leader(workers[0])
        _pass(workers, leader, 1, [_item(1, prev)], [])
        on_all_ranks(
            workers,
            lambda r, w: (w.enqueue_store_probes([_item(2, nxt)], 2), w.agree_store_probes(2)),
        )
        assert all(w._pae_agreed[2].run == 10 and w._pae_agreed[2].start == 8 for w in workers)
        if drop_the_check:
            for worker in workers:
                worker._pae_agreed[2].start = 0
        lookups = [(_req(2, nxt), 2 * TPB)]
        entry = (
            "get_num_new_matched_tokens"  # no page reservation: the claimed run is returned as is
        )
        got = _pass(workers, leader, 2, [], lookups, entry=entry, agree=False)
        expected, _ = _reference(workers, lookups, entry)
        return got, expected, [w._pae_stats for w in workers]


def test_probe_start_below_the_start_falls_back_exactly(store_config, fake_store, monkeypatch):  # noqa: F811
    _arm(monkeypatch, PROBE_ENQ_START="1")
    got, expected, stats = _hole_case(fake_store, monkeypatch, drop_the_check=False)
    assert got == expected and got[0][0] == 1 * TPB  # block 2 only: block 3 is missing
    assert all(s["fb_below_start"] == 1 for s in stats)


def test_mock_fail_without_the_below_start_check_claims_unprobed_blocks(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,  # noqa: F811
):  # noqa: F811
    """The same lookup with the start check disabled must FAIL the equivalence check (it claims blocks 2-9)."""
    _arm(monkeypatch, PROBE_ENQ_START="1")
    got, expected, stats = _hole_case(fake_store, monkeypatch, drop_the_check=True)
    assert got != expected and got[0][0] == 8 * TPB and expected[0][0] == 1 * TPB
    assert all(s["fb_below_start"] == 0 for s in stats)


def test_probe_start_ranks_with_different_starts_agree_on_the_largest(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,  # noqa: F811
):  # noqa: F811
    """Rank 2 lost its record of the first turn (starts at 0), the others start at 8: the agreement takes 8."""
    _arm(monkeypatch, PROBE_ENQ_START="1")
    prev, nxt = _turns()
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        _store(fake_store, workers, nxt, 10)
        leader = _leader(workers[0])
        _pass(workers, leader, 1, [_item(1, prev)], [])
        workers[2]._pae_ends.clear()
        lookups = [(_req(2, nxt), local) for local in (8 * TPB, 4 * TPB)]
        got = _pass(workers, leader, 2, [_item(2, nxt)], lookups)
        expected, _ = _reference(workers, lookups)
        assert got == expected
        assert all(w._pae_agreed[2].start == 8 and w._pae_agreed[2].run == 10 for w in workers)
        assert all(
            w._pae_stats["fb_below_start"] == 1 and w._pae_stats["used"] == 1 for w in workers
        )


def test_key_budget_skips_the_same_requests_on_every_rank(store_config, fake_store, monkeypatch):  # noqa: F811
    prompts = [
        (11, list(range(4 * TPB + 1))),
        (12, list(range(100, 100 + 10 * TPB + 1))),
        (13, list(range(500, 500 + 3 * TPB + 1))),
    ]
    _arm(monkeypatch)
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as probe_workers:
        per_block = _full_keys_per_block(probe_workers[0])
    assert per_block == 2
    budget = (4 + 3) * per_block  # the first and the third fit; the second (10 blocks) does not
    _arm(monkeypatch, PROBE_ENQ_KEY_BUDGET=str(budget))
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        for _, tokens in prompts:
            _store(fake_store, workers, tokens, 2)
        leader = _leader(workers[0])
        lookups = [(_req(rid, tokens), 0) for rid, tokens in prompts]
        got = _pass(workers, leader, 1, [_item(rid, tokens) for rid, tokens in prompts], lookups)
        expected, _ = _reference(workers, lookups)
        assert got == expected
        for w in workers:
            assert w._pae_stats["budget_skips"] == 1 and w._pae_stats["enqueued"] == 2
            assert sorted(w._pae_agreed) == [11, 13] and w._pae_stats["fb_none"] == 1
        # Mock FAIL for the budget arithmetic: one key less and the third prompt no longer fits either.
    _arm(monkeypatch, PROBE_ENQ_KEY_BUDGET=str(budget - 1))
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        on_all_ranks(
            workers, lambda r, w: w.enqueue_store_probes([_item(rid, t) for rid, t in prompts], 1)
        )
        assert all(w._pae_stats["budget_skips"] == 2 for w in workers)
        on_all_ranks(workers, lambda r, w: w.agree_store_probes(1))


def test_pae_counters_count_only_the_enqueue_probes(store_config, fake_store, monkeypatch):  # noqa: F811
    """pae_keys / pae_calls are exactly the keys and batch_is_exist calls of the enqueue probes (chunked too); a
    fallback lookup on the executor's thread adds to the shared counters only."""
    _arm(monkeypatch, "render")  # staged probes, 1024-key chunks
    big = list(range(700 * TPB + 1))  # 700 blocks x 2 groups: chunked
    with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
        _store(fake_store, workers, big, 650)
        fake_store.exist_calls.clear()
        on_all_ranks(
            workers,
            lambda r, w: (w.enqueue_store_probes([_item(1, big)], 1), w.agree_store_probes(1)),
        )
        keys = sum(len(call) for call in fake_store.exist_calls)
        calls = len(fake_store.exist_calls)
        assert keys == sum(w._pae_stats["pae_keys"] for w in workers) and keys > 4 * 1024
        assert calls == sum(w._pae_stats["pae_calls"] for w in workers)
        assert all(
            0 < w._pae_stats["pae_rounds"] < w._pae_stats["pae_calls"] for w in workers
        )  # chunked rounds
        snapshot = [(w._pae_stats["pae_keys"], w._pae_stats["pae_calls"]) for w in workers]
        small = list(range(9000, 9000 + 6 * TPB + 1))
        _store(fake_store, workers, small, 3)
        shared = [w._probe_keys for w in workers]
        _pass(
            workers,
            _leader(workers[0]),
            2,
            [],
            [(_req(5, small), 0)],
            entry="get_num_new_matched_tokens",
        )
        assert [w._probe_keys for w in workers] != shared  # the fallback lookup probed
        assert [(w._pae_stats["pae_keys"], w._pae_stats["pae_calls"]) for w in workers] == snapshot


def test_switch_interval_max_chains_and_knob_validation(store_config, fake_store, monkeypatch):  # noqa: F811
    import sys

    original = sys.getswitchinterval()
    try:
        _arm(monkeypatch, PROBE_ENQ_SWITCH_US="1000", PROBE_ENQ_MAX_CHAINS="2")
        with make_ranks(fake_store, monkeypatch, make_layout(num_groups=2)) as workers:
            assert abs(sys.getswitchinterval() - 0.001) < 1e-9
            items = [_item(20 + k, list(range(k * 1000, k * 1000 + 5 * TPB + 1))) for k in range(5)]
            on_all_ranks(
                workers, lambda r, w: (w.enqueue_store_probes(items, 1), w.agree_store_probes(1))
            )
            assert all(len(w._pae_chains) == 2 for w in workers)
            assert all(
                w.probe_at_enqueue_settings.endswith(
                    "switch_us=1000 max_chains=2 one_round=0 rewind=0"
                )
                for w in workers
            )
    finally:
        sys.setswitchinterval(original)
    # Off: the interval is left alone.
    sys.setswitchinterval(0.004)
    try:
        _arm(monkeypatch)
        with make_ranks(fake_store, monkeypatch, make_layout()):
            assert abs(sys.getswitchinterval() - 0.004) < 1e-9
    finally:
        sys.setswitchinterval(original)
    for knob, value in (
        ("PROBE_ENQ_START", "2"),
        ("PROBE_ENQ_KEY_BUDGET", "-1"),
        ("PROBE_ENQ_MAX_CHAINS", "0"),
    ):
        _arm(monkeypatch, **{knob: value})
        with pytest.raises(ValueError, match="must be 0 or 1"):
            with make_ranks(fake_store, monkeypatch, make_layout()):
                pass


# ---- v3.3: one-round probe, rewind band, NVTX (each knob off by default; off = v3.2) ----


def _agreed_state(workers):
    """Every rank's agreed (run, start, band_low, present) per request; asserts the ranks agree."""
    states = [
        {rid: (a.run, a.start, a.band_low, a.present) for rid, a in w._pae_agreed.items()}
        for w in workers
    ]
    assert states[1:] == [states[0]] * (WORLD - 1)
    return states[0]


@pytest.mark.parametrize("windowed", [False, True])
def test_one_round_agrees_like_the_staged_probe_with_fewer_calls(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,
    windowed,  # noqa: F811
):  # noqa: F811
    """Modes 1 and 2 reach the staged probe's agreement (run and window flags) on every prompt, full and short runs,
    long (staged) and short prompts; the lookups equal the reference; a full hit takes 2 calls (mode 1) or 1 (mode 2)
    instead of 3 (windowed), a short run no more than mode 0's."""
    layout = (
        make_window_layout(num_slots=256) if windowed else make_layout(num_groups=2, num_slots=256)
    )
    prompts = [
        (31, list(range(100 * TPB + 1))),
        (32, list(range(10**5, 10**5 + 100 * TPB + 1))),
        (33, list(range(2 * 10**5, 2 * 10**5 + 20 * TPB + 1))),
        (34, list(range(3 * 10**5, 3 * 10**5 + 9 * TPB + 1))),
    ]
    uptos = {31: 100, 32: 60, 33: 20, 34: 0}
    agreed, calls, answers = {}, {}, {}
    for mode in ("0", "1", "2"):
        _arm(monkeypatch, PROBE_ENQ_ONE_ROUND=mode)
        fake_store.objects.clear()
        with make_ranks(fake_store, monkeypatch, layout, rewind_tokens=TPB) as workers:
            for rid, tokens in prompts:
                _store(fake_store, workers, tokens, uptos[rid])
            leader = _leader(workers[0])
            per_prompt = {}
            for rid, tokens in prompts:
                before = workers[0]._pae_stats["pae_calls"]
                _pass(workers, leader, rid, [_item(rid, tokens)], [])
                per_prompt[rid] = workers[0]._pae_stats["pae_calls"] - before
            calls[mode] = per_prompt
            agreed[mode] = _agreed_state(workers)
            lookups = [(_req(rid, tokens), 0) for rid, tokens in prompts]
            answers[mode] = _pass(workers, leader, 200, [], lookups, agree=False)
            expected, _ = _reference(workers, lookups)
            assert answers[mode] == expected
            assert all(
                w.probe_at_enqueue_settings.endswith(f"one_round={mode} rewind=0") for w in workers
            )
    assert agreed["1"] == agreed["0"] and agreed["2"] == agreed["0"]
    assert set(agreed["0"]) == {31, 32, 33, 34}
    if windowed:
        assert (
            calls["0"][31] == 3 and calls["1"][31] == 2 and calls["2"][31] == 1
        )  # full hit, staged prompt
    assert calls["2"][31] < calls["0"][31]
    for rid in uptos:  # never more calls than the staged probe
        assert calls["1"][rid] <= calls["0"][rid] and calls["2"][rid] <= calls["0"][rid] + 1


def _rewind_case(
    fake_store,  # noqa: F811
    monkeypatch,
    band,
    *,
    exact=None,
    rank0_complete=False,
    locals_=(0, 4 * TPB),  # noqa: F811
):  # noqa: F811
    """A windowed prompt whose run ends at block 14 with block 13's window page missing; the window of the earlier
    end 8 is stored: a lookup's window search falls back and recovers end 8."""
    _arm(monkeypatch, PROBE_ENQ_REWIND=str(band))
    tokens = list(range(20 * TPB + 1))
    with make_ranks(
        fake_store, monkeypatch, make_window_layout(num_slots=64), rewind_tokens=TPB
    ) as workers:
        assert workers[0]._window_fallback
        _store(fake_store, workers, tokens, 8)
        _store(fake_store, workers, tokens, 14, window_holes=(13,))
        if rank0_complete:
            chain = BlockHashChain(TPB, scope=_reuse_scope(_req(0, tokens)))
            chain.extend(list(tokens))
            put(fake_store, workers[0], 1, chain.hashes[13])
        if exact is not None:
            for w in workers:
                w._pae_rewind_exact = exact
        leader = _leader(workers[0])
        lookups = [(_req(40, tokens), local) for local in locals_]
        got = _pass(workers, leader, 1, [_item(40, tokens)], lookups)
        expected, ref_leader = _reference(workers, lookups)
        return got, expected, [w._pae_stats for w in workers], workers, (leader, ref_leader)


def test_rewind_band_serves_the_window_fallback_exactly(store_config, fake_store, monkeypatch):  # noqa: F811
    got, expected, stats, workers, (leader, ref_leader) = _rewind_case(
        fake_store, monkeypatch, band=8
    )
    assert got == expected and got[0][0] == 8 * TPB and got[1][0] == 4 * TPB
    assert _reservations(leader) == _reservations(ref_leader)
    assert all(
        s["band_probes"] == 1 and s["rewind_served"] == 2 and s["fb_window"] == 0 for s in stats
    )
    assert all(w._pae_agreed[40].band_low == {1: 3} for w in workers)


def test_rewind_off_falls_back_on_window_as_v32(store_config, fake_store, monkeypatch):  # noqa: F811
    got, expected, stats, workers, _ = _rewind_case(fake_store, monkeypatch, band=0)
    assert got == expected and got[0][0] == 8 * TPB
    assert all(
        s["fb_window"] == 2 and s["rewind_served"] == 0 and s["band_probes"] == 0 for s in stats
    )
    assert all(w._pae_agreed[40].band_low is None for w in workers)


def test_rewind_band_too_short_falls_back(store_config, fake_store, monkeypatch):  # noqa: F811
    """A 3-block band cannot show the window of end 8: the search's answer depends on unprobed blocks -> lookup."""
    got, expected, stats, _, _ = _rewind_case(fake_store, monkeypatch, band=3)
    assert got == expected and got[0][0] == 8 * TPB
    assert all(
        s["rewind_inexact"] == 2 and s["rewind_served"] == 0 and s["fb_window"] == 2 for s in stats
    )


def test_mock_fail_without_the_rewind_exactness_check(store_config, fake_store, monkeypatch):  # noqa: F811
    """The same short band with the exactness check disabled must FAIL the equivalence check."""
    got, expected, stats, _, _ = _rewind_case(
        fake_store, monkeypatch, band=3, exact=lambda *a, **k: True
    )
    assert got != expected and expected[0][0] == 8 * TPB and got[0][0] != 8 * TPB
    assert all(s["rewind_served"] == 2 for s in stats)


def test_rewind_band_needs_every_rank(store_config, fake_store, monkeypatch):  # noqa: F811
    """Rank 0 holds block 13's window (its main search is complete, no band); the others probe the band. The ranks
    agree there is no band, stay in lockstep, and the lookups fall back exactly."""
    got, expected, stats, workers, _ = _rewind_case(
        fake_store, monkeypatch, band=8, rank0_complete=True
    )
    assert got == expected
    assert [s["band_probes"] for s in stats] == [0] + [1] * (
        WORLD - 1
    )  # each rank counts its own band probe
    assert all(w._pae_agreed[40].band_low is None for w in workers)
    assert all(
        s["divergence"] == 0 and s["rewind_served"] == 0 and s["fb_window"] == 2 for s in stats
    )
    on_all_ranks(workers, lambda r, w: w.agree_store_probes(9))  # decision check of the lookup pass
    assert all(w._pae_stats["divergence"] == 0 for w in workers)


def test_rewind_adds_one_slot_and_one_round_none(store_config, fake_store, monkeypatch):  # noqa: F811
    tokens = list(range(20 * TPB + 1))
    lengths = {}
    for knobs in (
        {},
        {"PROBE_ENQ_REWIND": "8"},
        {"PROBE_ENQ_ONE_ROUND": "2"},
        {"PROBE_ENQ_REWIND": "8", "PROBE_ENQ_START": "1"},
    ):
        _arm(monkeypatch, check=False, **knobs)
        fake_store.objects.clear()
        with make_ranks(
            fake_store, monkeypatch, make_window_layout(num_slots=64), rewind_tokens=TPB
        ) as workers:
            _store(fake_store, workers, tokens, 14)
            lens = _record_vectors(workers)
            _pass(workers, _leader(workers[0]), 1, [_item(41, tokens)], [])
            width = sum(workers[0]._pae_window_layout().values())
            lengths[tuple(sorted(knobs))] = (lens[0][0], width)
    base_len, base_width = lengths[()]
    assert base_len == 5 + base_width
    assert lengths[("PROBE_ENQ_REWIND",)] == (6 + base_width + 8, base_width + 8)
    assert lengths[("PROBE_ENQ_ONE_ROUND",)] == (base_len, base_width)
    assert lengths[("PROBE_ENQ_REWIND", "PROBE_ENQ_START")][0] == 7 + base_width + 8


def test_v33_knob_validation(store_config, fake_store, monkeypatch):  # noqa: F811
    for knob, value in (("PROBE_ENQ_ONE_ROUND", "3"), ("PROBE_ENQ_REWIND", "-1")):
        _arm(monkeypatch, **{knob: value})
        with pytest.raises(ValueError, match="must be 0, 1 or 2"):
            with make_ranks(fake_store, monkeypatch, make_layout()):
                pass


def test_nvtx_install_wraps_each_method_once(monkeypatch):
    """`_pae_nvtx_install` on stand-in classes: each target gets one push/pop pair, results and exceptions pass
    through, a second install wraps nothing, a missing method is skipped."""
    import torch

    events = []
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda name: events.append(("push", name)))
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: events.append(("pop",)))

    class W:
        def _pae_probe(self, entry):
            return ("probed", entry)

        def enqueue_store_probes(self, requests, iteration):
            return None

        def agree_store_probes(self, iteration):
            raise RuntimeError("boom")

        def cached_prefix_hit(self, *args):
            return 7

        def take_enqueue_chain(self, *args):
            return None

    class Chain:
        def extend(self, tokens):
            return len(tokens)

    class Ex:
        def _fetch_and_activate_new_requests(self):
            return []

    assert worker_module._pae_nvtx_install(W, Chain, Ex) == 7  # Chain.extend_array missing: skipped
    assert worker_module._pae_nvtx_install(W, Chain, Ex) == 0
    w = W()
    assert (
        w._pae_probe(3) == ("probed", 3)
        and w.cached_prefix_hit() == 7
        and Chain().extend([1, 2]) == 2
    )
    with pytest.raises(RuntimeError, match="boom"):
        w.agree_store_probes(1)
    Ex()._fetch_and_activate_new_requests()
    assert events == [
        ("push", "mc.pae_probe"),
        ("pop",),
        ("push", "mc.pae_answer"),
        ("pop",),
        ("push", "mc.chain_hash"),
        ("pop",),
        ("push", "mc.pae_agree"),
        ("pop",),
        ("push", "mc.ex_fetch_activate"),
        ("pop",),
    ]


# ---- v3.3.1: fast probe parse, GC watch (each knob off by default) ----


class _Weird:
    """A status whose comparison returns a non-bool truthy / falsy value, or raises, to pin evaluation order."""

    def __init__(self, result=None, raises=False):
        self.result, self.raises = result, raises

    def __eq__(self, other):
        if self.raises:
            raise RuntimeError("compared")
        return self.result

    __hash__ = object.__hash__


def _parse_both(present, k):
    out = []
    for fast in (False, True):
        try:
            out.append(("ok", worker_module._blocks_complete(present, k, fast)))
        except RuntimeError as exc:
            out.append(("raised", str(exc)))
    return out


def test_fast_parse_gives_the_same_booleans_for_every_input():
    import itertools

    values = (0, 1, -1, 2)
    checked = 0
    # Exhaustive: every list of length 0-6 over {0, 1, -1, 2}, k = 1, 2, 3 (lengths not a multiple of k included).
    for n in range(7):
        for present in itertools.product(values, repeat=n):
            for k in (1, 2, 3):
                slow, fast = _parse_both(list(present), k)
                assert slow == fast, (present, k)
                assert all(type(b) is bool for b in fast[1])
                checked += 1
    # Random long inputs with odd statuses (None, bools, floats), including the last block's edge.
    rng = random.Random("fast-parse")
    pool = (0, 1, -1, 2, None, True, False, 1.0, 0.0)
    for _ in range(2000):
        present = [rng.choice(pool) for _ in range(rng.randrange(0, 41))]
        for k in (1, 2, 3, 4):
            slow, fast = _parse_both(present, k)
            assert slow == fast, (present, k)
            checked += 1
    # Non-bool comparison results: same truth value, still plain bools.
    for present, k in (
        ([_Weird(5), 1], 2),
        ([_Weird(0), _Weird(raises=True)], 2),
        ([_Weird([])], 1),
        ([1, _Weird("x")], 2),
    ):
        slow, fast = _parse_both(present, k)
        assert slow == fast and slow[0] == "ok", (slow, fast)
    # A raising comparison raises in both, or in neither (the pair's second only when the first is true).
    for present, k in (
        ([1, _Weird(raises=True)], 2),
        ([_Weird(raises=True)], 1),
        ([0, _Weird(raises=True)], 2),
    ):
        slow, fast = _parse_both(present, k)
        assert slow == fast, (slow, fast)
    assert _parse_both([0, _Weird(raises=True)], 2)[1] == ("ok", [False])
    assert _parse_both([1, _Weird(raises=True)], 2)[1][0] == "raised"
    assert checked > 20000
    # Mock FAIL: a naive fast path (evaluating both of a pair) differs on the raising case above.
    naive = lambda p: [(a == 1) & (b == 1) for a, b in zip(p[0::2], p[1::2])]  # noqa: E731
    with pytest.raises(RuntimeError):
        naive([0, _Weird(raises=True)])


@pytest.mark.parametrize("windowed", [False, True])
def test_fast_parse_probes_and_lookups_equal(store_config, fake_store, monkeypatch, windowed):  # noqa: F811
    """The same prompts, store and lookups with the fast parse on and off: the same agreement and answers."""
    layout = (
        make_window_layout(num_slots=256) if windowed else make_layout(num_groups=2, num_slots=256)
    )
    rng = random.Random(f"fast-parse-{windowed}")
    prompts = _prompts(rng, 10, base=5000)
    out = {}
    for fast in ("0", "1"):
        _arm(monkeypatch, "render")
        monkeypatch.setenv(worker_module.PROBE_FAST_PARSE_ENV, fast)
        fake_store.objects.clear()
        with make_ranks(fake_store, monkeypatch, layout, rewind_tokens=TPB) as workers:
            assert all(w.probe_fast_parse is (fast == "1") for w in workers)
            for k, (rid, tokens) in enumerate(prompts):
                n_blocks = (len(tokens) - 1) // TPB
                _store(
                    fake_store,
                    workers,
                    tokens,
                    [0, n_blocks, max(1, n_blocks // 2)][k % 3],
                    rank_offset=int(k % 4 == 3),
                )
            leader = _leader(workers[0])
            items = [_item(rid, tokens) for rid, tokens in prompts]
            lookups = [(_req(rid, tokens), local) for rid, tokens in prompts for local in (0, TPB)]
            got = _pass(workers, leader, 1, items, lookups)
            expected, _ = _reference(workers, lookups)
            assert got == expected
            out[fast] = (got, _agreed_state(workers))
    assert out["0"] == out["1"]


def test_gc_watch_ranges_counts_and_summary(monkeypatch):
    import gc

    events = []
    monkeypatch.setattr(torch_nvtx(), "range_push", lambda name: events.append(("push", name)))
    monkeypatch.setattr(torch_nvtx(), "range_pop", lambda: events.append(("pop",)))
    worker_module._gc_watch_uninstall()
    try:
        watch = worker_module._gc_watch_install("rank=0 pid=1", start_thread=False)
        assert watch is not None and watch in gc.callbacks
        assert (
            worker_module._gc_watch_install("rank=0 pid=1", start_thread=False) is None
        )  # once per process
        gc.collect()
        gc.collect(0)
        assert ("push", "mc.gc2") in events and ("push", "mc.gc0") in events
        assert events.count(("pop",)) == sum(1 for e in events if e[0] == "push")
        assert watch.count[2] >= 1 and watch.count[0] >= 1 and watch.max_pause_s > 0
        line = watch.summary()
        assert (
            line.startswith("MC_GC rank=0 pid=1 window_s=")
            and " n2=" in line
            and " max_ms=" in line
        )
        assert watch.count == [0, 0, 0]  # a new window
        watch(
            "stop", {"generation": 1}
        )  # a stop without a start (installed mid-collection): ignored
        watch("start", {"generation": "bad"})  # malformed info: swallowed
    finally:
        worker_module._gc_watch_uninstall()
    assert all(not isinstance(cb, worker_module._GcWatch) for cb in gc.callbacks)


def test_gc_watch_knob_installs_once_in_each_worker_process(store_config, fake_store, monkeypatch):  # noqa: F811
    """Every rank's worker reads the knob (all four built in this one process install one hook); off installs none."""
    import gc

    monkeypatch.setattr(worker_module, "_gc_watch_install", lambda tag, **kw: installs.append(tag))
    installs = []
    _arm(monkeypatch, pae=False)
    monkeypatch.setenv(worker_module.GC_NVTX_ENV, "1")
    with make_ranks(fake_store, monkeypatch, make_layout()) as workers:
        assert all(w.gc_nvtx for w in workers)
    assert sorted(t.split()[0] for t in installs) == [f"rank={r}" for r in range(WORLD)]
    installs.clear()
    monkeypatch.delenv(worker_module.GC_NVTX_ENV)
    with make_ranks(fake_store, monkeypatch, make_layout()) as workers:
        assert not any(w.gc_nvtx for w in workers)
    assert installs == []
    assert all(not isinstance(cb, worker_module._GcWatch) for cb in gc.callbacks)


def torch_nvtx():
    import torch

    return torch.cuda.nvtx


# ---- v3.4d: host range wall vs thread CPU (TRTLLM_MC_RANGE_CPU, default off) ----


class _RcDummy:
    """Stand-in methods for the range clock (wrapped at class level by the tests, then restored)."""

    def busy(self, seconds):
        end = time.thread_time() + seconds
        x = 0
        while time.thread_time() < end:
            x += 1
        return x

    def sleepy(self, seconds):
        time.sleep(seconds)
        return "slept"

    def boom(self):
        raise RuntimeError("boom")

    def noop(self):
        return None


def _rc_rows(line):
    rows = {}
    for part in line.split(" | ")[1:]:
        name, *fields = part.split()
        rows[name] = {k: float(v) for k, v in (f.split("=") for f in fields)}
    return rows


def test_range_cpu_splits_waiting_from_running():
    targets = tuple((__name__, "_RcDummy", m, m) for m in ("busy", "sleepy", "boom", "missing"))
    worker_module._range_cpu_uninstall()
    original = _RcDummy.__dict__["busy"]
    try:
        clock = worker_module._range_cpu_install(
            "rank=0 pid=1", start_thread=False, targets=targets
        )
        assert clock is not None and len(clock._installed) == 3  # "missing" skipped
        assert (
            worker_module._range_cpu_install("rank=0 pid=1", start_thread=False, targets=targets)
            is None
        )
        d = _RcDummy()
        assert d.busy(0.03) > 0 and d.sleepy(0.06) == "slept"
        with pytest.raises(RuntimeError, match="boom"):
            d.boom()
        line = clock.summary()
        assert line.startswith("MC_RANGE rank=0 pid=1 window_s=")
        rows = _rc_rows(line)
        assert (
            rows["busy"]["n"] == 1 and rows["busy"]["cpu_ms"] >= 0.6 * rows["busy"]["wall_ms"] >= 15
        )
        assert (
            rows["sleepy"]["n"] == 1
            and rows["sleepy"]["wall_ms"] >= 50
            and rows["sleepy"]["cpu_ms"] < 10
        )
        assert rows["boom"]["n"] == 1  # counted although it raised
        assert _rc_rows(clock.summary())["busy"]["n"] == 0  # a new window
        # Mock FAIL: a wall-only clock would call the sleep "busy" (the split is what the diagnostic is for).
        assert not (rows["sleepy"]["cpu_ms"] >= 0.6 * rows["sleepy"]["wall_ms"])
    finally:
        worker_module._range_cpu_uninstall()
    assert _RcDummy.__dict__["busy"] is original and not getattr(
        _RcDummy.busy, "__mc_range_cpu__", False
    )


def test_range_cpu_wrapper_costs_under_2us_per_call():
    clock = worker_module._RangeClock("t", ["noop"])
    wrapped = clock.wrap(_RcDummy.noop, "noop")
    d = _RcDummy()
    n = 200000

    def per_call(fn):
        best = float("inf")
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(n):
                fn(d)
            best = min(best, (time.perf_counter() - t0) / n)
        return best

    overhead_us = (per_call(wrapped) - per_call(_RcDummy.noop)) * 1e6
    assert clock.rows["noop"][0] == 5 * n
    assert overhead_us < 2.0, f"range clock wrapper costs {overhead_us:.2f} us per call"


def test_range_cpu_real_targets_install_and_restore():
    """Every listed executor range that exists in this build is wrapped once and restored."""
    import importlib

    present = []
    for module_name, class_name, method, label in worker_module.RANGE_CPU_TARGETS:
        cls = getattr(importlib.import_module(module_name), class_name, None)
        if cls is not None and method in cls.__dict__:
            present.append((cls, method, cls.__dict__[method]))
    assert len(present) >= 7, [f"{c.__name__}.{m}" for c, m, _ in present]
    worker_module._range_cpu_uninstall()
    try:
        clock = worker_module._range_cpu_install("rank=0 pid=1", start_thread=False)
        assert len(clock._installed) == len(present)
        assert all(getattr(cls.__dict__[m], "__mc_range_cpu__", False) for cls, m, _ in present)
    finally:
        worker_module._range_cpu_uninstall()
    assert all(cls.__dict__[m] is fn for cls, m, fn in present)


def test_range_cpu_and_gc_knobs_install_in_every_worker_process(
    store_config,  # noqa: F811
    fake_store,  # noqa: F811
    monkeypatch,  # noqa: F811
):  # noqa: F811
    calls = []
    monkeypatch.setattr(
        worker_module,
        "_range_cpu_install",
        lambda tag, **kw: calls.append(("range", tag.split()[0])),
    )
    monkeypatch.setattr(
        worker_module, "_gc_watch_install", lambda tag, **kw: calls.append(("gc", tag.split()[0]))
    )
    _arm(monkeypatch, pae=False)
    monkeypatch.setenv(worker_module.RANGE_CPU_ENV, "1")
    monkeypatch.setenv(worker_module.GC_NVTX_ENV, "1")
    with make_ranks(fake_store, monkeypatch, make_layout()) as workers:
        assert all(w.range_cpu and w.gc_nvtx for w in workers)
    assert sorted(calls) == sorted(
        [("range", f"rank={r}") for r in range(WORLD)] + [("gc", f"rank={r}") for r in range(WORLD)]
    )
    calls.clear()
    monkeypatch.delenv(worker_module.RANGE_CPU_ENV)
    monkeypatch.delenv(worker_module.GC_NVTX_ENV)
    with make_ranks(fake_store, monkeypatch, make_layout()) as workers:
        assert not any(w.range_cpu or w.gc_nvtx for w in workers)
    assert calls == []
