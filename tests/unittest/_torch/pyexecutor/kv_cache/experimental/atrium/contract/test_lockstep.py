"""Lockstep invariants of an attention-TP instance (TEP / TP gen), on the fake instance of ``fake_kvcm_tp``.

An adapter that puts a TP instance in the pool relies on three things, checked here against a model of KVCM v2:
- the members' free counts agree after every operation (the engine schedules on every rank from the same inputs);
- the members' operation logs agree (every state change at the same point of every member's iteration);
- the members' slot ids agree only with the deterministic slot rule; with KVCM v2's default rule they drift apart
  (a released slot that is ready on one member and not yet on another) and never come back, while the counts and the
  logs still agree: the drift is invisible to the engine and must be caught by comparing slot digests.
And the bytes: the members' pages of a block, gathered in member order, are the block's logical page.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fake_kvcm import FA, POOLS, TPB, WIN, World  # noqa: E402
from fake_kvcm_tp import TOTAL_WORDS, Instance, fragment, logical_pattern  # noqa: E402

SLOTS = {FA: 400, WIN: 200}


def gen_workload(inst, seed, steps, check):
    """Requests arrive with their prompt's KV (all FA blocks, the live window), decode 1-3 tokens per step (a page
    every TPB tokens, window pages going stale and released), end; the members' GPUs move on 0-1 ticks per step.
    ``check(step)`` runs after every step."""
    rng = np.random.default_rng(seed)
    live = {}
    for step in range(steps):
        if len(live) < 6 and rng.random() < 0.35:
            nb = int(rng.integers(3, 25))
            out = int(rng.integers(4, 60))
            toks = rng.integers(1, 50, nb * TPB + out + TPB)
            cid = inst.new_cache(toks, None)
            inst.grow(cid, nb, history=nb * TPB)
            inst.commit(cid, nb * TPB)
            inst.write(cid, 0, nb)
            live[cid] = [nb * TPB, out]
        for cid in list(live):
            pos, left = live[cid]
            n = min(left, int(rng.integers(1, 4)))
            new = pos + n
            inst.grow(cid, -(-new // TPB), history=new)
            if new // TPB > pos // TPB:
                inst.commit(cid, (new // TPB) * TPB, history_to=new)
                inst.write(cid, pos // TPB, new // TPB)
            live[cid] = [new, left - n]
            if left - n <= 0:
                inst.close(cid)
                del live[cid]
        inst.tick(int(rng.integers(0, 2)))
        check(step)
    return live


@pytest.mark.parametrize("seed", range(4))
def test_deterministic_rule_keeps_every_member_on_the_same_slots(seed):
    inst = Instance(World(), "gen0", SLOTS, members=8, deterministic=True, seed=seed)

    def check(step):
        assert inst.counts_equal(), step
        assert inst.ops_equal(), step
        assert inst.slots_equal(), f"slot ids differ at step {step}"
        assert not inst.violations

    gen_workload(inst, seed, 600, check)
    assert inst.members[0].ops > 1000


@pytest.mark.parametrize("seed", range(4))
def test_default_rule_drifts_apart_while_counts_and_logs_agree(seed):
    inst = Instance(World(), "gen0", SLOTS, members=8, deterministic=False, seed=seed)
    drift = []

    def check(step):
        assert inst.counts_equal(), step
        assert inst.ops_equal(), step
        if not inst.slots_equal():
            drift.append(step)

    gen_workload(inst, seed, 600, check)
    assert drift, "the default rule should hand out different slot ids on different members"


def test_slots_agree_when_every_member_gpu_keeps_the_same_pace():
    """No timing difference between the members (max_lag 0): even the default rule hands out the same ids."""
    inst = Instance(World(), "gen0", SLOTS, members=8, deterministic=False, seed=7, max_lag=0)

    def check(step):
        assert inst.slots_equal(), step

    gen_workload(inst, 7, 400, check)


def test_a_member_that_runs_one_more_operation_is_caught():
    inst = Instance(World(), "gen0", SLOTS, members=4, deterministic=True, seed=1)
    gen_workload(inst, 1, 50, lambda step: None)
    assert inst.ops_equal()
    k = inst.members[2]
    toks = np.arange(1, 4 * TPB + 2)
    with inst.step():
        c = k.new_cache(toks, None)  # one member alone: what an adapter must never do
        k.grow(c, 4, history=4 * TPB)
    assert not inst.ops_equal()
    assert not inst.counts_equal()


def test_a_change_outside_a_lockstep_point_is_a_violation():
    """A member's pages released outside a lockstep point (a pool thread acting on its own) are caught, even when
    every member does the same: the invariant is about when, not only what."""
    inst = Instance(World(), "gen0", SLOTS, members=4, deterministic=True, seed=2)
    gen_workload(inst, 2, 30, lambda step: None)
    assert not inst.violations
    cid = next(iter(inst.caches))
    for k, c in zip(inst.members, inst.caches[cid]):
        k.grow(c, len(c.fa) + 1)  # a page taken outside any step, by every member alike
    assert {m for m, _ in inst.violations} == set(range(len(inst.members)))  # (FA and window pages: 2 each)
    assert inst.ops_equal()  # (the logs agree: only the step check sees it)


@pytest.mark.parametrize("members", [1, 2, 4, 8])
def test_members_pages_gather_into_the_logical_page(members):
    inst = Instance(World(), "gen0", SLOTS, members=members, deterministic=True, seed=3)
    toks = np.random.default_rng(3).integers(1, 50, 9 * TPB + 1)
    cid = inst.new_cache(toks, None)
    inst.grow(cid, 9, history=9 * TPB)
    inst.commit(cid, 9 * TPB)
    inst.write(cid, 0, 9)
    c0 = inst.caches[cid][0]
    for j in range(9):
        for lg in (FA, WIN):
            if (c0.fa if lg == FA else c0.win)[j] < 0:
                continue
            for p in range(POOLS[lg]):
                whole = logical_pattern(toks, j, lg, p, members)
                assert np.array_equal(inst.gathered(cid, j, lg, p), whole)
                w = TOTAL_WORDS // members
                assert np.array_equal(fragment(toks, j, lg, p, members - 1, members), whole[-w:])
