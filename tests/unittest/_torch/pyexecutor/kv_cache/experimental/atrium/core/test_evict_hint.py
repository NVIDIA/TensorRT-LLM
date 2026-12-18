"""LRU in two classes (PolicyConfig.evict_hint, a core switch made for another engine): one-request chains first once
their request ended X s ago, chains of sessions that showed a capped gap last while the cap is near; and with it the
bytes dropped for capacity by their idle time (never with the workload's idle cap alone: no probe without a switch)."""
from collections import OrderedDict

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CoreConfig, LifeCycle
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB, small_locs
from test_directory import serve
import priors  # (tests/priors.py)


#: the idle cap these tests' timelines are drawn at (the evict_hint priors, test values): 150 s, margin 15 s, a capped
#: gap at 0.5 of it
IDLE_CAP = {"max_idle_s": 150.0, "idle_margin_s": 15.0, "cap_seen_frac": 0.5}


def hint_world(hint=(15.0, 100.0), idle_cap=True, kind="lru"):
    """FA-only, everything stays on a large gen GPU; `hint`: PolicyConfig.evict_hint; `idle_cap`: the idle cap
    ``IDLE_CAP``."""
    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB),), rewind_tokens=0)
    cfg.policy.kind, cfg.policy.gen_finish, cfg.policy.evict_hint = kind, "stay", hint
    if idle_cap:
        assert set(IDLE_CAP) == set(priors.PRIORS["evict_hint"])
        for k, v in IDLE_CAP.items():
            setattr(cfg.policy, k, v)
    locs = small_locs(gen_mib=4000, host_mib=4000)
    return Directory(cfg, locs), locs[0], locs[2]


def turns(d, ctx, gen, base, ts, n=20, step=10):
    """A session's requests at times ts: the first with n blocks, each later one with `step` more."""
    for i, t in enumerate(ts):
        serve(d, list(range(base, base + n + i * step)), ctx, gen, (base, i), float(t), snap=False)
    return d.index[base]


def test_evict_hint_classes():
    d, ctx, gen = hint_world()
    dead = turns(d, ctx, gen, 1000, [45, 50])         # idle 199 s: beyond the idle cap and its margin
    plain = turns(d, ctx, gen, 2000, [100, 130])      # idle 119 s, no long gap
    capped = turns(d, ctx, gen, 3000, [0, 140])       # came back after 139 s; idle 109 s now: the cap is near
    plain2 = turns(d, ctx, gen, 4000, [190, 200])
    single = turns(d, ctx, gen, 5000, [225])          # one request, ended 24 s ago
    young = turns(d, ctx, gen, 6000, [240])           # one request, ended 9 s ago
    assert capped.long_idle == 1 and not plain.long_idle
    assert list(d.single_runs) == [single, young]
    # (the held-back chain is no candidate while there are others)
    assert [u.run for u in d._global_cands(250.0)] == [dead, single, plain, plain2, young]
    # the same pool without the switch: by last use
    d0, ctx0, gen0 = hint_world(())
    for base, ts in ((1000, [45, 50]), (2000, [100, 130]), (3000, [0, 140]), (4000, [190, 200]), (5000, [225]),
                     (6000, [240])):
        turns(d0, ctx0, gen0, base, ts)
    assert [u.run.keys[0] for u in d0._global_cands(250.0)] == [1000, 2000, 3000, 4000, 5000, 6000]
    assert not d0.single_runs and not d0.ghosts
    # a second request on the single-use chain: an ordinary chain again
    turns(d, ctx, gen, 5000, [225, 250])
    assert single not in d.single_runs and not single.single
    d.check()


def test_evict_hint_scan_gets_past_the_chains_it_holds_back():
    d, ctx, gen = hint_world()
    held = [turns(d, ctx, gen, 1000 * (i + 1), [i / 2, 140 + i / 2]) for i in range(12)]  # more than one scan looks at
    plain = turns(d, ctx, gen, 50000, [150, 155])
    c = d._global_cands(250.0)
    assert [u.run for u in c] == [plain]
    d._drop_unit(c[0], "capacity")
    assert d._global_cands(250.0)[0].run is held[0]  # nothing else left: the held ones go, oldest first
    assert d._global_cands(310.0)[0].run is held[0]  # and past the cap they are the oldest, as under LRU
    d.check()


def test_evict_hint_knows_a_session_that_comes_back_to_a_dropped_chain():
    d, ctx, gen = hint_world()
    turns(d, ctx, gen, 1000, [0])
    other = turns(d, ctx, gen, 2000, [0, 10])
    u = d._global_cands(20.0)[0]
    assert u.run.keys[0] == 1000  # the single-use chain, although the other one is as old
    d._drop_unit(u, "capacity")
    assert 1000 in d.ghosts and 1000 not in d.index
    back = turns(d, ctx, gen, 1000, [150])  # the session's next turn finds nothing of its chain
    assert not back.single and back not in d.single_runs and back.long_idle == 1 and not d.ghosts
    assert d.counters["hint_single_drops"] == 1 and d.counters["hint_back_single"] == 1
    assert d.counters["drop_capacity_bytes_idle_lt75s"] == 20 * MiB  # dropped 19 s after its last use
    assert [n.rsplit("_", 1)[1] for n in d._age_names] == ["lt75s", "lt100s", "lt125s", "lt135s", "lt150s", "lt165s",
                                                           "ge165s"]  # (the idle cap is 150 s, its margin 15 s)
    assert [u.run for u in d._global_cands(260.0)] == [other]  # idle 109 s, capped before: held back
    assert [u.run for u in d._global_cands(320.0)] == [other, back]
    d.check()


def test_evict_hint_needs_lru_and_the_idle_cap():
    with pytest.raises(ValueError, match="max_idle_s"):
        hint_world(idle_cap=False)
    with pytest.raises(ValueError, match="kind 'lru'"):
        hint_world(kind="value")


def test_capacity_drops_by_idle_time_only_with_the_switch():
    # (the switch off, with or without the idle cap: no idle-time counts, no error; on: counted)
    for hint, idle_cap in (((), True), ((), False), ((15.0, 100.0), True)):
        d, ctx, gen = hint_world(hint, idle_cap=idle_cap)
        turns(d, ctx, gen, 1000, [0])
        d._drop_unit(d._global_cands(200.0)[0], "capacity")
        got = {k: v for k, v in d.counters.items() if k.startswith("drop_capacity_bytes_idle")}
        assert got == ({"drop_capacity_bytes_idle_ge165s": 20 * MiB} if hint else {})
        assert bool(d.single_runs or d.ghosts) == bool(hint)
        d.check()


def held_world(n, plain=True):
    """n one-block chains on gen0 that the hint holds back (long gap seen, idle 105-150 s at t=200), oldest first, and
    (`plain`) one ordinary chain after them."""
    d, ctx, gen = hint_world()
    for i in range(n):
        d.publish_fa([10 ** 6 + i], 0, 1, gen, now=50.0 + 45.0 * i / n)
        d.index[10 ** 6 + i].long_idle = 1
    if plain:
        d.publish_fa([7], 0, 1, gen, now=97.5)
    return d, gen


def counting(d, name):
    """Count the calls of the directory's method `name` (an instance attribute shadows it)."""
    calls = [0]
    f = getattr(d, name)

    def wrapped(*a):
        calls[0] += 1
        return f(*a)

    setattr(d, name, wrapped)
    return calls


def test_a_scan_passes_over_a_bounded_number_of_held_back_chains():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.evicthint import HELD_PASS

    # fewer than the bound: the ordinary chain behind them is found
    d, gen = held_world(HELD_PASS // 2)
    assert [u.run.keys for u in d._global_cands(200.0)] == [[7]] and not d.counters["hint_pass_cap"]
    # more: the scan's cost is the bound's, whatever their number; it finds nothing, so the held-back chains are
    # candidates as under plain LRU (oldest first)
    cost = []
    for n in (2 * HELD_PASS, 8 * HELD_PASS):
        d, gen = held_world(n)
        kept = counting(d, "_kept")
        c = d._global_cands(200.0)
        cost.append(kept[0])
        assert c[0].run.keys == [10 ** 6] and d.counters["hint_pass_cap"] == 1
        d._drop_unit(c[0], "capacity")
        d.check()
    assert cost[0] == cost[1] <= HELD_PASS + 64


class Walked(OrderedDict):
    """An OrderedDict that counts the entries its iterators yield."""
    walked = 0

    def __iter__(self):
        for k in super().__iter__():
            self.walked += 1
            yield k


def test_the_one_request_chains_a_scan_looks_at_are_bounded_too():
    # one-request chains on gen1 only: a search for room on gen0 does not walk them all
    cost = []
    for n in (500, 2000):
        d, ctx, gen = hint_world()
        gen1 = d.states[3].loc
        for i in range(n):
            k = [2 * 10 ** 6 + i]
            d.acquire(d.lookup(k, float(i) / n), ctx, i, float(i) / n)
            d.publish_fa(k, 0, 1, ctx, req=i, now=float(i) / n)
            d.transfer_main(i, gen1, float(i) / n)
            d.finish(i, float(i) / n)
        d.publish_fa([7], 0, 1, gen, now=1.5)
        assert len(d.single_runs) == n
        d.single_runs = Walked(d.single_runs)
        assert [u.run.keys for u in d._global_cands(100.0, {d.ls[gen]})] == [[7]]
        cost.append(d.single_runs.walked)
    assert cost[0] == cost[1] < 500
