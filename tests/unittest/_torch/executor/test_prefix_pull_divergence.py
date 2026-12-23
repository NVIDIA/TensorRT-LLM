# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix-pull agreement across PP stages, on the CPU prefix-pull harness.

The park-or-not decision, the pull id and the no-gain abort must not read each rank's OWN cache
(reader_probe). PP stages own different layer groups and pool sizes, so their reusable prefixes
diverge under eviction. A follower that skipped on its own local hit while the first stage parked
would:
  * leave first-stage imports with no follower twin: the fast commit waits for the follower's
    RECV_DONE forever, the import times out, and its ABORTING free needs every rank's quiet report,
    which the follower never sends -> first-stage destination pages leak until no context request
    fits and the server stalls;
  * shift the follower's pull-id counter, aliasing later pulls to DIFFERENT requests -- a
    silent-corruption hazard when the block counts happen to match (the owner pushes request A's KV
    into request B's destination).
"""

import dataclasses

import pytest
from test_prefix_pull import (  # noqa: F401  (harness only; no tests re-collected)
    GROUPS,
    TPB,
    World,
    _assert_nothing_held,
    _content,
    _key,
    _seed_owner,
    _tokens,
    px,
)

pytestmark = pytest.mark.cpu_only

FAST = [(2, True), (2, False), (0, False)]  # (lag, fast): fast PP lagged, PP lagged, stock tick


def _world(lag, fast, **kw):
    return World(lag=lag, fast=fast, **kw)


def _assert_no_alias(world):
    """Every live import's pull id names the same request on every reader rank."""
    svcs = world.services["reader"]
    by_pid = [{pid: imp.request_id for pid, imp in s.imports.items()} for s in svcs]
    for pid in set().union(*by_pid):
        rids = {m[pid] for m in by_pid if pid in m}
        assert len(rids) == 1, f"pull {pid} aliased to requests {rids}"


def _assert_reader_content_exact(world):
    """Every committed reader block holds exactly the owner's page for the SAME key."""
    for r in range(2):
        for key, groups in world.kv("reader", r).committed.items():
            for g in GROUPS:
                own = _content("owner", key, g)
                mine = _content("reader", key, g)
                assert groups[g] in (own, mine), f"rank {r} key {key[:8]} group {g}: foreign page"


def _run(world, steps=2500):
    for _ in range(steps):
        world.step()
        _assert_no_alias(world)
        if not any(s.imports for s in world.services["reader"]) and not world.fabric.in_flight:
            if all(
                x.state == px.LeaseState.RELEASED
                for s in world.services["owner"]
                for x in s.leases.values()
            ):
                return
    live = [
        {pid: imp.state.value for pid, imp in s.imports.items()} for s in world.services["reader"]
    ]
    raise AssertionError(f"did not settle; reader imports per rank: {live}")


@pytest.mark.parametrize("lag,fast", FAST)
def test_follower_only_local_hit_parks_identically_and_never_leaks(lag, fast):
    """The soak's leak: the follower already holds the prefix, the first stage does not."""
    world = _world(lag, fast, timeout_s=0.5, pin_ttl_s=0.3)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.kv("reader", 1).seed(toks, "s", 64)  # follower-only local hit
    world.submit(1, toks, num_tokens=64)
    assert [q.num_parked() for q in world.queues["reader"]] == [1, 1], "park decision diverged"
    _run(world)
    popped = world.popped()
    assert popped[0] == popped[1], popped
    assert world.kv("reader", 0).probe(toks, "s") == 64  # the first stage imported it
    _assert_nothing_held(world)
    _assert_reader_content_exact(world)


@pytest.mark.parametrize("lag,fast", FAST)
def test_first_stage_only_local_hit_skips_on_every_rank_without_owner_work(lag, fast):
    world = _world(lag, fast, timeout_s=0.5, pin_ttl_s=0.3)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.kv("reader", 0).seed(toks, "s", 64)  # first-stage-only local hit
    world.submit(1, toks, num_tokens=64)
    assert [q.num_parked() for q in world.queues["reader"]] == [1, 1], "park decision diverged"
    _run(world)
    assert world.popped() == [[(1, "skipped:local_hit")]] * 2
    for r in range(2):
        assert world.services["owner"][r].counters.get("owner_pulls_received") == 0
    _assert_nothing_held(world)


@pytest.mark.parametrize("lag,fast", FAST)
def test_divergent_local_hit_never_aliases_a_later_pull_to_another_request(lag, fast):
    """A follower-only hit on request A must not shift the follower's pull ids: request B's pull
    would otherwise carry A's id on the follower, and the owner would push A's pages into B's
    destination (equal block counts here, so nothing but the content check notices)."""
    world = _world(lag, fast, timeout_s=0.5, pin_ttl_s=0.3)
    ta, tb = _tokens(80, seed=11), _tokens(80, seed=12)
    _seed_owner(world, ta, 64)
    _seed_owner(world, tb, 64)
    world.kv("reader", 1).seed(ta, "s", 64)
    world.submit(1, ta, num_tokens=64)
    world.submit(2, tb, num_tokens=64)
    _run(world)
    popped = world.popped()
    assert popped[0] == popped[1], popped
    _assert_nothing_held(world)
    _assert_reader_content_exact(world)
    for r in range(2):
        assert world.kv("reader", r).probe(tb, "s") == 64


@pytest.mark.parametrize("lag,fast", FAST)
def test_no_gain_on_one_rank_is_agreed_not_rank_local(lag, fast):
    """The hint promises 100, the owner holds 40, the follower already has 40: the follower's
    no-gain may not abort only on the follower (the first stage then waited for it forever)."""
    world = _world(lag, fast, timeout_s=0.5, pin_ttl_s=0.3)
    toks = _tokens(120)
    _seed_owner(world, toks, 40)
    world.kv("reader", 1).seed(toks, "s", 40)
    world.submit(1, toks, num_tokens=100)
    _run(world)
    popped = world.popped()
    assert popped[0] == popped[1], popped
    _assert_nothing_held(world)
    _assert_reader_content_exact(world)


@pytest.mark.parametrize("lag,fast", FAST)
def test_aborting_import_a_rank_lost_is_freed_after_the_grace(lag, fast):
    """Defence in depth: whatever makes one rank drop an import, the other ranks' ABORTING
    destinations are freed once the abort grace passes (stale union), never held forever."""
    world = _world(lag, fast, timeout_s=0.5, pin_ttl_s=0.3)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.submit(1, toks, num_tokens=64)
    lost = world.services["reader"][1]
    for pid in list(lost.imports):
        del lost.imports[pid]  # rank 1 never had the import (the soak's missing-twin shape)
    _run(world)
    _assert_nothing_held(world)


@pytest.mark.parametrize("lag,fast", FAST)
def test_stale_free_waits_for_this_ranks_own_quiet(lag, fast):
    """A stale free never frees pages a write may still reach: the rank whose receive is in
    flight defers its free until the write lands (the fabric flags any torn write)."""
    world = _world(lag, fast, timeout_s=0.5, pin_ttl_s=0.3, max_write_steps=1)
    for s in world.services["reader"]:
        s.config = dataclasses.replace(s.config, abort_grace_s=1.0)
    toks = _tokens(80)
    _seed_owner(world, toks, 64)
    world.submit(1, toks, num_tokens=64)
    held = False
    for _ in range(400):
        world.step()
        key = next((k for k in world.fabric.in_flight if k[1] == 1), None)
        if key is not None and not held:
            steps, exp, imp = world.fabric.in_flight[key]
            world.fabric.in_flight[key] = (600, exp, imp)  # rank 1's write lands ~6 s later
            held = True
        if held:
            break
    assert held
    # Rank 0's write lands; rank 1's is in flight -> timeout -> abort on both. Rank 1 is not quiet,
    # so the stock all-quiet free waits; the stale rule (grace 1 s) frees first: rank 0 at once,
    # rank 1 deferred until its write lands (a free before that is a torn write in the fabric).
    _run(world)
    _assert_nothing_held(world)
    assert world.services["reader"][1].counters.get("imports_free_deferred") == 1
    assert world.services["reader"][1].counters.get("imports_free_deferred_done") == 1
    assert world.services["reader"][0].counters.get("imports_free_deferred") == 0
