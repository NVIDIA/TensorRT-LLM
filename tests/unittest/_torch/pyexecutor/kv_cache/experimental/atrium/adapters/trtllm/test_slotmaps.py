"""The array-backed per-slot maps (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.slotmaps) against the dicts they replaced, under random
operations (shared pages, slots beyond the initial size, absent entries)."""
import collections

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.slotmaps import LentPages, PendingSlots, SlotCount, SlotHolds, SlotMap


@pytest.mark.parametrize("seed", range(8))
def test_slot_holds_match_a_dict_of_lists(seed):
    rng = np.random.default_rng(seed)
    sh, ref = SlotHolds(16), collections.defaultdict(list)
    holds = {}  # hid -> (slots, ordinals still kept)
    for step in range(400):
        op = rng.integers(4)
        if op == 0 or not holds:  # a new hold over some slots (some shared with other holds)
            hid = step + 1
            n = int(rng.integers(1, 30))
            slots = rng.choice(3000, n, replace=False).astype(np.int64)
            sh.add(hid, slots, np.arange(n))
            for i, s in enumerate(slots.tolist()):
                ref[s].append((hid, i))
            holds[hid] = (slots, set(range(n)))
        elif op == 1:  # some ordinals of a hold go
            hid = int(rng.choice(list(holds)))
            slots, kept = holds[hid]
            if kept:
                ords = np.asarray(sorted(rng.choice(sorted(kept), int(rng.integers(1, len(kept) + 1)), replace=False)))
                sh.remove(hid, slots[ords], ords)
                for i in ords.tolist():
                    ref[int(slots[i])].remove((hid, i))
                    if not ref[int(slots[i])]:
                        del ref[int(slots[i])]
                    kept.discard(i)
        elif op == 2:  # a whole hold goes
            hid = int(rng.choice(list(holds)))
            slots, kept = holds.pop(hid)
            sh.remove_hold(hid, slots)
            for s in slots.tolist():
                if s in ref:
                    ref[s] = [e for e in ref[s] if e[0] != hid]
                    if not ref[s]:
                        del ref[s]
        else:  # an absent entry: nothing changes
            sh.remove(10**6, [5, 6], [0, 1])
        probe = rng.integers(0, 3100, 64)
        assert sh.held(probe).tolist() == [bool(ref.get(int(s))) for s in probe.tolist()]
        for s in probe.tolist():
            assert sorted(sh.entries(s)) == sorted(ref.get(s, []))
        assert set(sh) == set(ref) and len(sh) == len(ref)
        hid_f, ord_f = sh.first(probe)
        for s, h, o in zip(probe.tolist(), hid_f.tolist(), ord_f.tolist()):
            assert (h, o) == ((-1, -1) if s not in ref else sh.entries(s)[0])
        assert set(sh.shared(probe).tolist()) == {s for s in probe.tolist() if len(ref.get(s, [])) > 1}


@pytest.mark.parametrize("seed", range(4))
def test_slot_map_and_count_match_dicts(seed):
    rng = np.random.default_rng(seed)
    m, mref = SlotMap(8), {}
    c, cref = SlotCount(8), collections.Counter()
    for _ in range(300):
        s = rng.choice(5000, int(rng.integers(1, 40)), replace=False)
        v = int(rng.integers(0, 50))
        op = rng.integers(4)
        if op == 0:
            m.set(s, v)
            mref.update({int(x): v for x in s})
        elif op == 1:
            m.unset(s)
            for x in s.tolist():
                mref.pop(int(x), None)
        elif op == 2:
            m.unset_where(lambda b: b > 25)
            mref = {k: b for k, b in mref.items() if b > 25}
        else:
            x = int(s[0])
            assert m.pop(x, None) == mref.pop(x, None)
        assert dict(m.items()) == mref and len(m) == len(mref) and bool(m) == bool(mref)
        assert m.has(s).tolist() == [int(x) in mref for x in s]
        k = 1 if rng.random() < 0.6 else -1
        c.add(s, k)
        for x in s.tolist():
            cref[x] = max(0, cref[x] + k)
            if not cref[x]:
                del cref[x]
        assert set(c) == set(cref) and len(c) == len(cref)
        assert c.any(s).tolist() == [int(x) in cref for x in s]


def test_pending_slots_compare_with_the_dict_they_replaced():
    class Req:
        pass

    a, b = Req(), Req()
    p = PendingSlots()
    p.add(a, [701, 702])
    p.add(b, [702, 800])
    assert p == {701: [(a, 0)], 702: [(a, 1), (b, 0)], 800: [(b, 1)]}
    assert p.has([701, 800, 900]).tolist() == [True, True, False]
    p.forget(a, [701, 702])
    assert p == {702: [(b, 0)], 800: [(b, 1)]} and 702 in p and 701 not in p
    p.forget(b, [702, 800])
    assert p == {} and not p


def test_pending_slots_by_request_groups_every_entry():
    class Req:
        pass

    a, b = Req(), Req()
    p = PendingSlots()
    p.add(a, [10, 11, 12])
    p.add(b, [12, 13])
    got = {id(st): (st, sorted(o.tolist())) for st, o in p.by_request([10, 12, 13, 99]).values()}
    assert got == {id(a): (a, [0, 2]), id(b): (b, [0, 1])}
    assert p.by_request([99]) == {}


@pytest.mark.parametrize("seed", range(3))
def test_lent_pages_match_a_dict(seed):
    """LentPages (the ctx pool's lent pages) against the dict it replaced: lends, give-backs, growth past its arrays."""
    rng = np.random.default_rng(seed)
    lp, ref = LentPages(16), {}
    for step in range(200):
        free = np.setdiff1d(np.arange(3000), np.fromiter(ref, np.int64, len(ref)))
        if rng.random() < 0.6 and free.size:
            s = rng.choice(free, size=min(free.size, int(rng.integers(1, 40))), replace=False)
            tags = [f"t{step}-{x}" for x in s.tolist()]
            lp.lend(s, tags)
            ref.update(zip(s.tolist(), tags))
        elif ref:
            keys = np.fromiter(ref, np.int64, len(ref))
            s = rng.choice(keys, size=min(keys.size, int(rng.integers(1, 40))), replace=False)
            assert lp.take(s) == [ref.pop(x) for x in s.tolist()]
        probe = rng.integers(0, 3500, 64)
        assert lp.held(probe).tolist() == [int(x) in ref for x in probe.tolist()]
        assert len(lp) == len(ref) and bool(lp) == bool(ref) and sorted(lp) == sorted(ref)
        assert sorted(lp.values()) == sorted(ref.values())
    lp.clear()
    assert not lp and lp.values() == [] and not lp.held([0, 1, 2]).any()

