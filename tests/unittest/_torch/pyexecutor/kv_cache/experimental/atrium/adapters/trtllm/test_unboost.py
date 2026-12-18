"""Clearing the watermark boost a host arena leaves on its NUMA node (TRTLLM_ATRIUM_HOST_UNBOOST, unboost.py), with a
fake node: what the clear does and never does (no touch below its floor, steps of at most 256 MiB, memory given back on
every exit, a node without page cache skipped), and how the arena sizing uses it (off: unchanged; on: the last process
of each NUMA node clears, grows its arena by the boost the kernel no longer holds, and goes back to its first size when
the second clear fails). The host daemon's resumable arena population on real memory."""
import os
import threading

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import backend as B
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import hostmem as H
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import unboost as U

GiB = 1 << 30
ZONEINFO = """Node 0, zone   Normal
  per-node stats
      nr_inactive_anon 1
  pages free     500000
        boost    297600
        min      430000
        low      463000
        high     496000
        spanned  7000000
  node_unreclaimable:  1
  start_pfn:           0
Node 1, zone   Normal
  pages free     700000
        boost    0
        min      132000
        low      165000
        high     198000
  node_unreclaimable:  0
"""


def test_zone_state_and_max_boost(tmp_path):
    z = tmp_path / "zoneinfo"
    z.write_text(ZONEINFO)
    f = tmp_path / "factor"
    f.write_text("15000\n")
    pg = os.sysconf("SC_PAGE_SIZE")
    s0 = U.zone_state(0, str(z))
    assert s0 == {"free": 500000 * pg, "min": 430000 * pg, "low": 463000 * pg, "high": 496000 * pg,
                  "boost": 297600 * pg, "unreclaimable": 1}
    assert U.zone_state(1, str(z))["unreclaimable"] == 0
    # 1.5 x the unboosted high watermark (high includes the boost)
    assert U.max_boost(0, s0, str(f)) == (496000 - 297600) * pg * 15000 // 10000
    assert U.max_boost(0, s0, str(tmp_path / "absent")) == 0
    assert not U.enabled({}) and U.enabled({"TRTLLM_ATRIUM_HOST_UNBOOST": "1"})


class FakeNode:
    """A NUMA node the clear works on: free memory, its (boosted) watermarks; the node becomes reclaimable once a
    bound allocation takes free memory below the boosted min (direct reclaim takes the page cache), if
    ``reclaims`` -- and kswapd then drops the boost a few state reads later."""

    def __init__(self, free=48.0, boost=18.6, base_min=8.3, unreclaimable=1, reclaims=True, settle_reads=3,
                 drift=0.0, needs_wake=False, reclaimed=8.0):
        self.free, self.boost, self.base_min = free * GiB, boost * GiB, base_min * GiB
        self.unreclaimable, self.reclaims, self.settle_reads = unreclaimable, reclaims, settle_reads
        # drift: GiB other processes free at every state read; needs_wake: kswapd drops the boost only once an
        # allocation below the low watermark wakes it after the node is reclaimable (else a few reads later);
        # reclaimed: GiB the direct reclaim frees
        self.drift, self.needs_wake, self.reclaimed = drift * GiB, needs_wake, reclaimed * GiB
        self.lowest = self.free
        self.reads_since = None
        self.touches = []

    def state(self, numa):
        self.free += self.drift
        if self.reads_since is not None:
            self.reads_since += 1
            if self.reads_since >= self.settle_reads:
                self.boost = 0
        m = self.base_min + self.boost
        return {"free": int(self.free), "min": int(m), "low": int(m + 2 * GiB), "high": int(m + 4 * GiB),
                "boost": int(self.boost), "unreclaimable": self.unreclaimable}

    def take(self, n):
        low = self.base_min + self.boost + 2 * GiB
        if self.needs_wake and not self.unreclaimable and self.reads_since is None and self.free < low:
            self.reads_since = 0  # (kswapd woken, now answering)
        self.free -= n
        self.lowest = min(self.lowest, self.free)
        if self.reclaims and self.free < self.base_min + self.boost and self.unreclaimable:
            self.unreclaimable = 0
            self.free += self.reclaimed  # (the page cache it reclaimed)
            self.reads_since = None if self.needs_wake else 0

    def touch(self, numa, size):
        node = self

        class T:
            def __init__(self):
                self.done, self.closed, self.steps, self.size = 0, False, [], size
                node.touches.append(self)

            def step(self, n):
                assert n <= 256 << 20
                n = min(n, self.size - self.done)  # (as _Touch: no more than its address space)
                if n <= 0:
                    return False
                self.steps.append(n)
                self.done += n
                node.take(n)
                return True

            def close(self):
                self.closed = True
                node.free += self.done

        return T()


def _clear(node, cache_gib=8.0, **kw):
    clock = {"t": 0.0}

    def now():
        clock["t"] += 0.01
        return clock["t"]

    return U.clear(0, ["/model"], state=node.state, cache=lambda n, p, b: int(cache_gib * GiB), touch=node.touch,
                   now=now, sleep=lambda s: None, **kw)


def test_a_boosted_unreclaimable_node_is_cleared_and_everything_given_back():
    node = FakeNode()
    r = _clear(node)
    assert r["result"] == "cleared" and r["before"]["unreclaimable"] == 1 and r["after"]["boost"] == 0
    assert r["after"]["unreclaimable"] == 0 and r["cache_gib"] == 8.0
    (t,) = node.touches
    assert t.closed and all(n <= 256 << 20 for n in t.steps)
    # it stopped at the first sign of success: just below the boosted min (26.9 GiB), never near the floor (and
    # took one more step, the wakeup kswapd now answers)
    assert node.lowest >= (8.3 + 18.6 - 0.25) * GiB - 1
    assert r["touched_gib"] == pytest.approx((48 - (8.3 + 18.6)) + 0.5, abs=0.26)


def test_an_unreclaimable_node_without_a_boost_is_made_reclaimable():
    """kswapd's last pass took the boost, its failures stayed: the clear goes on until the node is reclaimable."""
    node = FakeNode(free=20.0, boost=0.0)
    r = _clear(node)
    assert r["result"] == "cleared" and r["before"]["unreclaimable"] == 1 and r["after"]["unreclaimable"] == 0
    (t,) = node.touches
    assert t.closed and node.lowest >= 8.3 * GiB - (256 << 20) - 1
    assert r["touched_gib"] == pytest.approx(20 - 8.3 + 0.5, abs=0.26)


def test_memory_freed_elsewhere_during_the_touch_does_not_end_it_early():
    """A 213 GiB touch while other processes freed ~10 GiB: free memory never reached the min watermark before a
    touch sized to the room down to the floor ran out, and the node stayed unreclaimable. The floor bounds it."""
    node = FakeNode(free=240.0, boost=18.5, drift=0.012)
    r = _clear(node)
    assert r["result"] == "cleared" and r["touched_gib"] > 240 - (8.3 + 18.5 - 2)
    assert node.lowest >= (8.3 + 18.5 - 2) * GiB and node.touches[0].closed


def test_one_more_step_after_the_node_is_reclaimable_wakes_kswapd():
    """The direct reclaim came with the touch's last allocation; nothing woke kswapd after it, and the boost stayed.
    The step after it below the low watermark is that wakeup."""
    node = FakeNode(needs_wake=True, reclaimed=0.01)  # (a direct reclaim frees a few MiB: 82 pages seen)
    r = _clear(node)
    assert r["result"] == "cleared" and r["after"]["boost"] == 0
    n = len(node.touches[0].steps)
    assert n == int((48 - (8.3 + 18.6)) // 0.25) + 2  # (down to below the min, then one more)


def test_nothing_to_do_and_skips():
    node = FakeNode(boost=0, unreclaimable=0)
    assert _clear(node)["result"] == "nothing to do" and not node.touches
    node = FakeNode()
    r = U.clear(0, [], state=node.state, cache=lambda *a: 8 * GiB, touch=node.touch)
    assert r["result"].startswith("skipped") and not node.touches
    r = _clear(FakeNode(), cache_gib=0.2)
    assert r["result"] == "skipped: no page cache could be made on the node"


def test_a_node_that_does_not_become_reclaimable_stops_at_its_floor():
    """2 GiB below the boosted min (24.9 GiB here), far above the unboosted min (8.3): the clear gives up there, gives
    everything back and reports it."""
    node = FakeNode(reclaims=False)
    r = _clear(node)
    assert r["result"].startswith("not cleared: floor") and node.touches[0].closed
    assert node.lowest >= (8.3 + 18.6 - 2) * GiB - 1
    assert node.free == 48 * GiB


def test_a_time_limit_and_an_exception_give_everything_back():
    node = FakeNode(reclaims=False, free=400)
    r = _clear(node, cap_s=0.05)
    assert r["result"] == "not cleared: time limit" and node.touches[0].closed and node.free == 400 * GiB
    node = FakeNode()

    def boom(numa, size):
        t = FakeNode.touch(node, numa, size)

        def step(n):
            raise RuntimeError("interrupted")

        t.step = step
        return t

    with pytest.raises(RuntimeError):
        U.clear(0, ["/model"], state=node.state, cache=lambda *a: 8 * GiB, touch=boom, sleep=lambda s: None)
    assert node.touches[0].closed


@pytest.mark.skipif(not os.path.exists("/sys/devices/system/node/node0"), reason="no NUMA node 0")
def test_real_page_cache_and_bound_touch_on_node_0(tmp_path):
    f = tmp_path / "data"
    f.write_bytes(os.urandom(8 << 20))
    assert U.make_cache(0, [str(tmp_path)], 4 << 20) >= 4 << 20
    t = U._Touch(0, 8 << 20)
    try:
        assert t.step(4 << 20) and t.done == 4 << 20
    finally:
        t.close()
    assert t.addr == 0


# --------------------------------------------------------------------------------------- the arena sizing with it
def _sizing_world(monkeypatch):
    import test_trtllm_sizing as S

    node = S.Node({0: 342 * GiB, 1: 431 * GiB})
    numa_of = {0: 0, 1: 0, 2: 1, 3: 1}
    S._world(monkeypatch, node, numa_of)
    Fake = B.KvcmBackend

    class Grows(Fake):
        def __init__(self, kvcm, device, rewind, arena_bytes, numa=None, **kw):
            self.numa_ = numa
            super().__init__(kvcm, device, rewind, arena_bytes, numa=numa, **kw)

        def rebuild_arena(self, arena_bytes, reserve):
            with node.lock:
                node.free[self.numa_] += self.arena.size
            Fake.__init__(self, None, 0, 0, arena_bytes, numa=self.numa_, reserve=reserve)

    monkeypatch.setattr(B, "KvcmBackend", Grows)
    monkeypatch.setattr(H, "drop_page_cache", lambda paths: 0)
    node.unreclaimable = set()
    node.states = []
    monkeypatch.setattr(U, "zone_state", lambda numa: node.states.append(numa) or
                        {"free": 0, "min": 0, "low": 0, "high": 0, "boost": 0,
                         "unreclaimable": int(numa in node.unreclaimable)})
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB", "48")
    monkeypatch.setenv("TRTLLM_ATRIUM_DROP_CACHE_PATHS", "/model")
    calls = []
    return S, node, numa_of, calls


def test_off_changes_nothing(monkeypatch):
    S, node, numa_of, calls = _sizing_world(monkeypatch)
    monkeypatch.setattr(U, "clear", lambda *a, **k: calls.append(a))
    res = S._run(4, numa_of, node)
    sizes = [be.arena.size / GiB for be, _ in res]
    assert not calls and all("unboost" not in out for _, out in res)
    assert not node.states and all("revived" not in out["reclaim"] for _, out in res if "reclaim" in out)
    assert sizes[0] + sizes[1] == pytest.approx(342 - 48, abs=0.01)


@pytest.mark.parametrize("second", ["cleared", "not cleared: floor"])
def test_on_the_last_process_of_each_numa_node_clears_and_grows_its_arena(monkeypatch, second):
    S, node, numa_of, calls = _sizing_world(monkeypatch)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST", "1")
    lock = threading.Lock()

    def clear(numa, paths):
        with lock:
            calls.append((numa, threading.current_thread().name, tuple(paths)))
            n = sum(1 for c in calls if c[0] == numa)
        return {"result": "cleared" if n == 1 else second}

    monkeypatch.setattr(U, "clear", clear)
    monkeypatch.setattr(U, "max_boost", lambda numa, state=None: int(18.6 * GiB))
    res = S._run(4, numa_of, node)
    sizes = [be.arena.size / GiB for be, _ in res]
    # the last process of each NUMA node (ranks 1 and 3), twice each; the others not at all (each node reclaimable
    # when its page cache was pushed out: nothing before)
    assert sorted(c[0] for c in calls) == [0, 0, 1, 1] and sorted(node.states) == [0, 1]
    assert {r for r, (be, out) in enumerate(res) if "unboost" in out} == {1, 3}
    assert all(c[2][0] == "/model" for c in calls)
    if second == "cleared":
        # the reserve less the boost the kernel no longer holds (48 - 18.6 = 29.4 >= the floors 14 / 22 GiB)
        assert sizes[0] + sizes[1] == pytest.approx(342 - 29.4, abs=0.02)
        assert sizes[2] + sizes[3] == pytest.approx(431 - 29.4, abs=0.02)
        assert [res[r][1]["unboost"]["grown_gib"] for r in (1, 3)] == [pytest.approx(18.6, abs=0.1)] * 2
        assert res[1][1]["unboost"]["reserve_gib"] == 29.4
    else:
        # the second clear failed: back to the arena the boosted min leaves room for
        assert sizes[0] + sizes[1] == pytest.approx(342 - 48, abs=0.02)
        assert res[1][1]["unboost"]["reverted"] and res[1][1]["unboost"]["grown_gib"] == 0.0


def test_without_growth_the_boost_is_cleared_and_the_arena_keeps_the_full_reserve(monkeypatch):
    """TRTLLM_ATRIUM_HOST_UNBOOST_GROW=0: the last process of each NUMA node clears the boost once (the node is made
    reclaimable) and rebuilds nothing; the arenas leave the full reserve (the growth is what brought the boost back,
    unboost.grows)."""
    S, node, numa_of, calls = _sizing_world(monkeypatch)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST", "1")
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_GROW", "0")
    monkeypatch.setattr(U, "clear", lambda numa, paths: calls.append(numa) or {"result": "cleared"})
    monkeypatch.setattr(U, "max_boost", lambda numa, state=None: int(18.6 * GiB))
    res = S._run(4, numa_of, node)
    sizes = [be.arena.size / GiB for be, _ in res]
    assert sorted(calls) == [0, 1], "one clear per NUMA node, none after a rebuild"
    assert sizes[0] + sizes[1] == pytest.approx(342 - 48, abs=0.02)
    assert sizes[2] + sizes[3] == pytest.approx(431 - 48, abs=0.02)
    for r in (1, 3):
        ub = res[r][1]["unboost"]
        assert ub["grow"] is False and ub["grown_gib"] == 0.0 and "second" not in ub
        assert res[r][1]["reserve_summary"]["requested_gib"] == res[r][1]["reserve_summary"]["effective_gib"] == 48.0


def test_grows_reads_its_switch():
    assert U.grows({}) and U.grows({"TRTLLM_ATRIUM_HOST_UNBOOST_GROW": "1"})
    assert not U.grows({"TRTLLM_ATRIUM_HOST_UNBOOST_GROW": "0"})


def test_on_a_node_that_cannot_be_cleared_keeps_its_arena(monkeypatch):
    S, node, numa_of, calls = _sizing_world(monkeypatch)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST", "1")
    monkeypatch.setattr(U, "clear", lambda numa, paths: calls.append(numa) or
                        {"result": "skipped: no page cache could be made on the node"})
    res = S._run(4, numa_of, node)
    sizes = [be.arena.size / GiB for be, _ in res]
    assert sorted(calls) == [0, 1] and sizes[0] + sizes[1] == pytest.approx(342 - 48, abs=0.01)
    assert "second" not in res[1][1]["unboost"]


def test_on_a_node_kswapd_gave_up_on_is_made_reclaimable_before_its_page_cache_is_pushed_out(monkeypatch):
    """A previous job left NUMA node 1 unreclaimable: its first process clears it, then reclaims (kswapd answers
    again); NUMA node 0 is reclaimable and only reclaims. The arenas' own clears follow as before."""
    S, node, numa_of, calls = _sizing_world(monkeypatch)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST", "1")
    node.unreclaimable = {1}
    lock = threading.Lock()

    def clear(numa, paths, **kw):
        with lock:
            calls.append((numa, list(node.reclaims), kw.get("cap_s")))
            node.unreclaimable.discard(numa)
        return {"result": "cleared"}

    monkeypatch.setattr(U, "clear", clear)
    monkeypatch.setattr(U, "max_boost", lambda numa, state=None: int(18.6 * GiB))
    res = S._run(4, numa_of, node)
    first = [c for c in calls if c[0] == 1][0]
    assert 1 not in first[1] and first[2] == 180.0  # (cleared before NUMA node 1's reclaim, with its time limit)
    assert sorted(c[0] for c in calls) == [0, 0, 1, 1, 1]
    assert res[2][1]["reclaim"]["revived"] == {"result": "cleared"} and "revived" not in res[0][1]["reclaim"]
    sizes = [be.arena.size / GiB for be, _ in res]
    assert sizes[2] + sizes[3] == pytest.approx(431 - 29.4, abs=0.02)


def test_the_daemons_sizing_makes_a_node_reclaimable_before_its_reclaim(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import arena as A

    monkeypatch.delenv("TRTLLM_ATRIUM_HOST_GIB", raising=False)
    events = []
    monkeypatch.setattr(H, "reclaim_numa", lambda n, want: events.append(("reclaim", n)) or {"touched_gib": 1.0})
    monkeypatch.setattr(H, "reclaim_want", lambda n: 7 * GiB)
    monkeypatch.setattr(H, "revive", lambda n, paths: events.append(("revive", n, tuple(paths))) or {"result": "x"})
    monkeypatch.setattr(H, "wait_boost", lambda n: 0)
    monkeypatch.setattr(H, "numa_free_bytes", lambda n: 400 * GiB)
    monkeypatch.setattr(H, "numa_watermarks", lambda n: {"min": 6 * GiB, "low": 8 * GiB, "high": 12 * GiB, "boost": 0})
    _, _, out = A.size_arena(1, True)
    assert events == [("reclaim", 1)] and "revived" not in out["reclaim"]
    events.clear()
    _, _, out = A.size_arena(1, True, less=18 * GiB, unboost_paths=["/model"])
    assert events == [("revive", 1, ("/model",)), ("reclaim", 1)] and out["reclaim"]["revived"] == {"result": "x"}


# --------------------------------------------------------------------------------------- the host daemon's arena
@pytest.mark.skipif(not os.path.exists("/sys/devices/system/node/node0"), reason="no NUMA node 0")
def test_the_daemons_arena_populates_on_after_the_clear(monkeypatch):
    """Populated down to the full reserve, cleared, populated on down to the lower one, the unpopulated rest unmapped
    (real memory, three 2 MiB chunks above each floor); a node that cannot be cleared keeps the first part."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import arena as A
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import daemon as D

    free, holder = {"base": 0}, []

    class Arena(A.HostArena):
        def __init__(self, nbytes, numa, floor=0, keep_tail=False):
            holder[:] = [self]
            super().__init__(nbytes, numa, floor=floor, chunk=2 << 20,
                             free_fn=lambda n: free["base"] - holder[0].populated, keep_tail=keep_tail)

        def populate(self, floor):
            free["base"] = floor + (6 << 20) + self.populated
            return super().populate(floor)

    monkeypatch.setattr(A, "HostArena", Arena)
    monkeypatch.setattr(H, "drop_page_cache", lambda paths: 0)
    for result, size in (("cleared", 12 << 20), ("skipped: no files", 6 << 20)):
        monkeypatch.setattr(U, "clear", lambda numa, paths, r=result: {"result": r})
        a = D._unboosted_arena(64 << 20, 0, reserve=50 * GiB, low=40 * GiB)
        try:
            assert a.size == size and a.populated == size
            assert a.unboost["result"] == result and a.unboost["reserve_gib"] == 40.0
        finally:
            a.close()


# ------------------------------------------------------------- the clear once every arena exists (UNBOOST_AT_END)
def test_at_end_and_settle_read_their_switches():
    assert not U.at_end({}) and not U.at_end({"TRTLLM_ATRIUM_HOST_UNBOOST_AT_END": "0"})
    assert U.at_end({"TRTLLM_ATRIUM_HOST_UNBOOST_AT_END": "1"})
    assert U.settle_s({}) == 5.0 and U.settle_s({"TRTLLM_ATRIUM_HOST_UNBOOST_SETTLE_S": "0.5"}) == 0.5
    assert U.rechecks({}) == 2 and U.rechecks({"TRTLLM_ATRIUM_HOST_UNBOOST_RECHECKS": "0"}) == 0


def _kernel_world(monkeypatch, spill_from_clear_of=None, fails=()):
    """The sizing world (two processes per NUMA node) with a fake kernel boost per NUMA node and the ordering
    measured on hardware: every arena raises its own node's boost to its maximum, and the last arena of NUMA node 1,
    made in the same turn as NUMA node 0's last one, brings NUMA node 0's boost back too (it waits briefly for NUMA
    node 0's clear, to come after it when that clear runs in the turn). ``spill_from_clear_of``: the clear of that NUMA
    node brings NUMA node 0's boost back once more (its press moving allocations onto the neighbour). ``fails``: NUMA
    nodes whose clear fails (no page cache could be taken); their boost stays."""
    S, node, numa_of, calls = _sizing_world(monkeypatch)
    kern = {0: 0.0, 1: 0.0}
    log = []
    lock = threading.Lock()
    cleared0 = threading.Event()
    spilled = []
    Base = B.KvcmBackend

    class Boosts(Base):
        def __init__(self, kvcm, device, rewind, arena_bytes, numa=None, **kw):
            super().__init__(kvcm, device, rewind, arena_bytes, numa=numa, **kw)
            with lock:
                kern[numa] = 18.6
                log.append(("arena", numa))
                last_of_1 = numa == 1 and sum(1 for e in log if e == ("arena", 1)) == 2
            if last_of_1:
                cleared0.wait(0.3)
                with lock:
                    kern[0] = 18.6
                    log.append(("reboost", 0))

    def clear(numa, paths, **kw):
        with lock:
            before = kern[numa]
            log.append(("clear", numa))
            if numa in fails:
                return {"result": "not cleared: floor", "before": {"boost": before}}
            kern[numa] = 0.0
            if numa == spill_from_clear_of and not spilled:
                spilled.append(1)
                kern[0] = 18.6
                log.append(("reboost", 0))
        if numa == 0:
            cleared0.set()
        return {"result": "cleared" if before else "nothing to do", "before": {"boost": before}}

    monkeypatch.setattr(B, "KvcmBackend", Boosts)
    monkeypatch.setattr(U, "clear", clear)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST", "1")
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_GROW", "0")
    return S, node, numa_of, kern, log


def test_without_at_end_the_neighbours_last_arena_leaves_the_boost_back(monkeypatch):
    """The ordering seen on hardware, reproduced: NUMA node 0's last process clears right after its arena, NUMA node
    1's last arena then brings NUMA node 0's boost back, and nothing clears it again."""
    S, node, numa_of, kern, log = _kernel_world(monkeypatch)
    S._run(4, numa_of, node)
    assert log.index(("clear", 0)) < log.index(("reboost", 0))
    assert kern == {0: 18.6, 1: 0.0}


def test_at_end_clears_after_every_arena_one_numa_node_after_another(monkeypatch):
    S, node, numa_of, kern, log = _kernel_world(monkeypatch)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_AT_END", "1")
    res = S._run(4, numa_of, node)
    assert kern == {0: 0.0, 1: 0.0}
    clears = [i for i, e in enumerate(log) if e[0] == "clear"]
    assert min(clears) > max(i for i, e in enumerate(log) if e[0] in ("arena", "reboost"))
    # NUMA node 0, then NUMA node 1; then the re-check of both (both pressed), which finds nothing to do and ends
    assert [log[i] for i in clears] == [("clear", 0), ("clear", 1), ("clear", 0), ("clear", 1)]
    assert {r for r, (be, out) in enumerate(res) if "unboost" in out} == {1, 3}
    for r in (1, 3):
        ub = res[r][1]["unboost"]
        assert ub["first"]["result"] == "cleared" and [x["result"] for x in ub["again"]] == ["nothing to do"]
        assert ub["grow"] is False and ub["grown_gib"] == 0.0 and ub["when"] == "after every arena"
        assert res[r][1]["reserve_summary"]["boost_cleared_gib"] == 18.6
        assert res[r][1]["reserve_summary"]["effective_gib"] == 48.0
    sizes = [be.arena.size / GiB for be, _ in res]
    assert sizes[0] + sizes[1] == pytest.approx(342 - 48, abs=0.02), "no growth: the arenas keep the full reserve"


def test_at_end_clears_once_more_a_boost_that_came_back_during_the_settle(monkeypatch):
    S, node, numa_of, kern, log = _kernel_world(monkeypatch, spill_from_clear_of=1)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_AT_END", "1")
    res = S._run(4, numa_of, node)
    assert kern == {0: 0.0, 1: 0.0}
    assert res[1][1]["unboost"]["first"]["result"] == "cleared"
    # NUMA node 0's boost came back with NUMA node 1's clear: cleared again, and that press asks for one more round
    assert [x["result"] for x in res[1][1]["unboost"]["again"]] == ["cleared", "nothing to do"]
    assert [x["result"] for x in res[3][1]["unboost"]["again"]] == ["nothing to do", "nothing to do"]


def test_at_end_does_not_press_again_a_node_its_clear_failed_on(monkeypatch):
    S, node, numa_of, kern, log = _kernel_world(monkeypatch, fails=(1,))
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_AT_END", "1")
    res = S._run(4, numa_of, node)
    assert kern == {0: 0.0, 1: 18.6}
    assert [e for e in log if e[0] == "clear"] == [("clear", 0), ("clear", 1), ("clear", 0)]
    assert res[3][1]["unboost"]["again"] == [] and res[3][1]["unboost"]["first"]["result"] == "not cleared: floor"


def test_at_end_without_rechecks_runs_one_round(monkeypatch):
    S, node, numa_of, kern, log = _kernel_world(monkeypatch, spill_from_clear_of=1)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_AT_END", "1")
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_RECHECKS", "0")
    res = S._run(4, numa_of, node)
    assert [e for e in log if e[0] == "clear"] == [("clear", 0), ("clear", 1)]
    assert kern == {0: 18.6, 1: 0.0}, "the press of NUMA node 1 boosted NUMA node 0 again, and no round followed"


def test_at_end_with_growth_keeps_the_growths_clears_and_adds_its_own(monkeypatch):
    S, node, numa_of, kern, log = _kernel_world(monkeypatch)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_AT_END", "1")
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_GROW", "1")
    monkeypatch.setattr(U, "max_boost", lambda numa, state=None: int(18.6 * GiB))
    res = S._run(4, numa_of, node)
    assert kern == {0: 0.0, 1: 0.0}
    for r in (1, 3):
        ub = res[r][1]["unboost"]
        assert "second" in ub and ub["grown_gib"] > 0, "the growth's two clears ran in the turn"
        assert set(ub["end"]) == {"first", "again", "settle_s"}
    # NUMA node 1's last arena brought NUMA node 0's boost back after the growth's clears; the clear at the end takes it
    assert res[1][1]["unboost"]["end"]["first"]["result"] == "cleared"
    assert res[3][1]["unboost"]["end"]["first"]["result"] == "nothing to do"


def test_at_end_without_unboost_does_nothing(monkeypatch):
    S, node, numa_of, kern, log = _kernel_world(monkeypatch)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST", "0")
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_AT_END", "1")
    res = S._run(4, numa_of, node)
    assert not [e for e in log if e[0] == "clear"] and all("unboost" not in out for _, out in res)


# -------------------------------------------------------------- the clear after the start-up (UNBOOST_LATE)
def test_late_switches():
    assert not U.late({}) and U.late({"TRTLLM_ATRIUM_HOST_UNBOOST_LATE": "1"})
    assert U.late_times({}) == (120.0, 300.0)
    assert U.late_times({"TRTLLM_ATRIUM_HOST_UNBOOST_LATE_S": "90,0"}) == (90.0, 0.0)
    assert U.late_times({"TRTLLM_ATRIUM_HOST_UNBOOST_LATE_S": "60"}) == (60.0, 0.0)
    assert U.late_room({}) == 16 * GiB and U.late_room({"TRTLLM_ATRIUM_HOST_UNBOOST_LATE_ROOM_GIB": "8"}) == 8 * GiB
    assert U.host_lock_path({"SLURM_JOB_ID": "7"}) == "@atrium-unboost-7"
    assert U.host_lock_path({"TRTLLM_ATRIUM_HOST_UNBOOST_LOCK": "/tmp/x.lock"}) == "/tmp/x.lock"


class _LateWorld:
    """Zone states per NUMA node (GiB), a clear that drops the boost, and a lock that records its holds."""

    def __init__(self, nodes):
        self.nodes = {n: dict(s) for n, s in nodes.items()}
        self.calls, self.sleeps, self.events, self.logged = [], [], [], []

    def state(self, n):
        s = self.nodes[n]
        return {"free": int(s["free"] * GiB), "min": int(s["min"] * GiB), "low": 0, "high": 0,
                "boost": int(s.get("boost", 0) * GiB), "unreclaimable": int(s.get("unrecl", 0))}

    def clear(self, n, paths):
        self.calls.append((n, tuple(paths)))
        self.events.append(("clear", n))
        before = dict(self.nodes[n])
        self.nodes[n].update(boost=0, unrecl=0, min=8.3)
        return {"numa": n, "result": "cleared", "before": before}

    def lock(self):
        world = self

        class L:
            def __enter__(self):
                world.events.append(("lock",))

            def __exit__(self, *a):
                world.events.append(("unlock",))
        return L()

    def run(self, numa=0, others=(1,), times=(120.0, 300.0), room=16 * GiB, after=None):
        return U.late_clear(numa, ["/model"], list(others), times=times, room=room, state=self.state,
                            do_clear=self.clear, lock=self.lock, after=after, log=self.logged.append,
                            sleep=self.sleeps.append)


def test_late_clear_leaves_a_clear_node_alone():
    w = _LateWorld({0: {"free": 40, "min": 8.3}, 1: {"free": 45, "min": 8.3}})
    recs = w.run()
    assert [r["result"] for r in recs] == ["nothing to do", "nothing to do"] and not w.calls and not w.events
    assert w.sleeps == [120.0, 300.0] and [r["when"] for r in recs] == ["late", "late re-check"]
    assert w.logged == recs


def test_late_clear_clears_a_boosted_node_under_the_host_lock_then_rechecks():
    w = _LateWorld({0: {"free": 40, "min": 26.9, "boost": 18.6, "unrecl": 1}, 1: {"free": 45, "min": 8.3}})
    after = []
    recs = w.run(after=lambda: after.append(1))
    assert [r["result"] for r in recs] == ["cleared", "nothing to do"]
    assert w.events == [("lock",), ("clear", 0), ("unlock",)] and after == [1]
    assert w.calls == [(0, ("/model",))], "the start-up's cache files"


def test_late_clear_clears_an_unreclaimable_node_without_a_boost():
    w = _LateWorld({0: {"free": 40, "min": 8.3, "unrecl": 1}, 1: {"free": 45, "min": 8.3}})
    assert w.run(times=(120.0, 0.0))[0]["result"] == "cleared" and len(w.sleeps) == 1


def test_late_clear_never_presses_while_the_other_numa_node_is_short_of_room():
    # NUMA node 1 boosted itself: 15 GiB free, 26.9 GiB min: a press of node 0 would push allocations onto it
    w = _LateWorld({0: {"free": 40, "min": 26.9, "boost": 18.6, "unrecl": 1},
                    1: {"free": 15, "min": 26.9, "boost": 18.6, "unrecl": 1}})
    recs = w.run(times=(120.0, 0.0))
    assert recs[0]["result"].startswith("skipped: NUMA node 1 has -11.9 GiB above its floor") and not w.calls


def test_late_clear_a_boost_back_by_the_recheck_is_cleared_once_more():
    w = _LateWorld({0: {"free": 40, "min": 26.9, "boost": 18.6, "unrecl": 1}, 1: {"free": 45, "min": 8.3}})
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) == 2:  # the boost came back between the checks
            w.nodes[0].update(boost=18.6, unrecl=1, min=26.9)

    recs = U.late_clear(0, [], [1], state=w.state, do_clear=w.clear, sleep=sleep)
    assert [r["result"] for r in recs] == ["cleared", "cleared"] and len(w.calls) == 2


@pytest.mark.parametrize("kind", ["socket", "file"])
def test_host_lock_serializes_its_holders(tmp_path, kind):
    path = f"@atrium-unboost-test-{os.getpid()}" if kind == "socket" else str(tmp_path / "x.lock")
    inside, overlap = [0], []

    def hold():
        for _ in range(20):
            with U.host_lock(path):
                inside[0] += 1
                overlap.append(inside[0])
                inside[0] -= 1

    ts = [threading.Thread(target=hold) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert overlap and max(overlap) == 1


def test_host_lock_without_its_file_does_not_block(tmp_path):
    with U.host_lock(str(tmp_path / "missing-dir" / "x.lock")) as lk:
        assert lk.fd is None


def test_host_lock_socket_is_released_with_the_block():
    name = f"@atrium-unboost-test-r{os.getpid()}"
    with U.host_lock(name) as a:
        assert a.sock is not None
    with U.host_lock(name) as b:  # (free again: no wait)
        assert b.sock is not None


def test_memory_nodes_reads_the_nodes_with_memory(tmp_path):
    for n, kb in ((0, 501561536), (1, 495258112), (2, 0)):
        d = tmp_path / f"node{n}"
        d.mkdir()
        (d / "meminfo").write_text(f"Node {n} MemTotal:       {kb} kB\nNode {n} MemFree: 1 kB\n")
    (tmp_path / "possible").write_text("0-2\n")
    assert U.memory_nodes(str(tmp_path)) == [0, 1]


def test_the_late_clear_runs_on_the_last_process_of_each_numa_node(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector as C

    be = type("Be", (), {"arena": object(), "numa": 1})()
    monkeypatch.delenv("TRTLLM_ATRIUM_HOST_GIB", raising=False)
    assert not C._late_unboost_due({"turn": 1, "on_numa": 2}, be)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST", "1")
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_LATE", "1")
    assert C._late_unboost_due({"turn": 1, "on_numa": 2}, be)
    assert not C._late_unboost_due({"turn": 0, "on_numa": 2}, be), "the first process of the node"
    assert not C._late_unboost_due({}, be)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_GIB", "100")
    assert not C._late_unboost_due({"turn": 1, "on_numa": 2}, be), "an explicit arena: no automatic sizing"


def test_the_late_clear_thread_passes_the_switches_and_survives_a_failure(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector as C

    got, logged = [], []

    class Log:
        def info(self, m):
            logged.append(("info", m))

        def warning(self, m):
            logged.append(("warning", m))

    monkeypatch.setattr(C, "_log", lambda: Log())
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_CACHE_PATHS", "/a:/b")
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNBOOST_LATE_S", "5,7")
    monkeypatch.setattr(U, "memory_nodes", lambda: [0, 1])
    monkeypatch.setattr(U, "late_clear", lambda numa, paths, others, **kw: got.append((numa, paths, others, kw)))
    C._start_late_unboost("w", 1).join(5)
    numa, paths, others, kw = got[0]
    assert (numa, paths, others, kw["times"], kw["room"]) == (1, ["/a", "/b"], [0], (5.0, 7.0), 16 * GiB)

    def boom(*a, **k):
        raise RuntimeError("no zoneinfo")

    monkeypatch.setattr(U, "late_clear", boom)
    C._start_late_unboost("w", 1).join(5)
    assert logged[-1][0] == "warning" and "no zoneinfo" in logged[-1][1], "logged, not raised"
