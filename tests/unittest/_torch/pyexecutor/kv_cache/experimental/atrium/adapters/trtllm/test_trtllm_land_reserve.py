"""The landing reserve (TRTLLM_ATRIUM_LAND_RESERVE, landslots.LandReserve) against a stand-in for one KVCM v2 pool."""
import collections
from types import SimpleNamespace as NS

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps as C
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import landslots as L

WIN, FA = 0, 1


class Pool:
    """One pool's slot allocator: free slots in the order they came back, each ready (its last users done) or not. With
    ``ready_first`` an allocation takes the ready ones first (SlotAllocator::partitionReady), else from the front. A
    lent slot is ready once the test says its borrow's event is done (``done``)."""

    def __init__(self, free, total, ready_first):
        self.free = list(free)  # [(slot, ready)]
        self.total = total
        self.ready_first = ready_first
        self.lent = {}
        self.ids = 0

    def get_storage_statistics(self, level):
        return {0: NS(free=len(self.free), evictable=0, total=self.total)}

    def _take(self):
        if self.ready_first:
            for i, (_, r) in enumerate(self.free):
                if r:
                    return self.free.pop(i)
        return self.free.pop(0)

    def allocate(self, n):
        return [self._take() for _ in range(n)]

    def borrow_external_pages(self, lg, n, priority, floor, stream):
        if len(self.free) < n:
            return []
        out = []
        for _ in range(n):
            self.ids += 1
            self.lent[self.ids] = self._take()
            out.append(self.ids)
        return out

    def done(self, tags):
        for t in tags:
            s, _ = self.lent[t]
            self.lent[t] = (s, True)

    def release_external_pages(self, tags, stream):
        self.free.extend(self.lent.pop(t) for t in tags)


class Ev:
    def __init__(self):
        self.done = False


def _reserve(monkeypatch, pool, ready_first, chunk=2, **kw):
    monkeypatch.setattr(L, "record_event", lambda stream: Ev())
    monkeypatch.setattr(L, "event_done", lambda ev: ev.done)
    monkeypatch.setattr(L, "destroy_event", lambda ev: None)
    layout = NS(tokens_per_block=4, groups=[NS(layer_group_id=WIN, pool_group=0, window=64)])
    seam = NS(mgr=pool, layout=layout, bind_thread=lambda: None, free_slots=lambda: {WIN: len(pool.free)})
    return L.LandReserve(seam, lambda: NS(cuda_stream=7), lambda: chunk, 1.0, [WIN], burst={WIN: 4},
                         ready_first=ready_first, **kw)


def _fill(pool, r, t):
    """Pump, the borrow's previous users finish, pump again: the borrowed pages are ready."""
    r.pump(t)
    for tags, ev, _ in r.pending[WIN]:
        ev.done = True
        pool.done(tags)
    r.pump(t + 1.0)


def test_a_landing_is_given_ready_window_pages_and_takes_them_first(monkeypatch):
    """The window pool's free slots were all let go by work still queued; a landing allocating them waits for it. The
    reserve borrows pages ahead and holds them until their previous users are done; a landing is given them just
    before its allocation, and under the engine's ready-first order it takes them first, with no sweep."""
    pool = Pool([(f"q{i}", False) for i in range(12)], total=100, ready_first=True)
    r = _reserve(monkeypatch, pool, ready_first=True)
    assert r.give(WIN, 4) == 0 and r.c["give_none"] == 1  # (nothing ready yet; one landing's need learnt)
    _fill(pool, r, 1.0)
    # target: 4 landings of 4 pages, at most 15 % of the pool; one borrow of what two chunks' room leaves (12 - 4)
    assert len(r.ready[WIN]) == 8 and r.target[WIN] == 15
    assert r.give(WIN, 6) == 6 and r.c["give_full"] == 1 and r.c["swept"] == 0
    got = pool.allocate(6)
    assert all(ready for _, ready in got)  # the landing's slots are all ready
    assert len(r.ready[WIN]) == 2


def test_without_the_ready_first_order_the_free_slots_are_swept_behind_the_ready_pages(monkeypatch):
    """A manager that hands out its free slots in the order they came back: ``give`` borrows the free slots out and
    returns them after the ready pages, so the ready pages lead the order."""
    pool = Pool([(f"q{i}", False) for i in range(12)], total=100, ready_first=False)
    r = _reserve(monkeypatch, pool, ready_first=False)
    r.give(WIN, 4)
    _fill(pool, r, 1.0)
    assert r.give(WIN, 4) == 4 and r.c["swept"] == 4  # the 4 free slots left, behind the 4 ready pages
    assert [ready for _, ready in pool.allocate(4)] == [True] * 4


def test_the_reserve_gives_its_pages_back_below_one_chunk_of_room(monkeypatch):
    """The executor's chunks come first: with less room than one chunk the ready pages go back; it borrows only while
    the pool keeps two chunks of room, and never above max_frac of the pool."""
    pool = Pool([(f"q{i}", False) for i in range(12)], total=40, ready_first=True)
    r = _reserve(monkeypatch, pool, ready_first=True, chunk=2)
    r.give(WIN, 4)
    _fill(pool, r, 1.0)
    assert r.target[WIN] == 6 and len(r.ready[WIN]) == 6  # (15 % of 40)
    pool.allocate(5)  # the executor takes the free slots: 1 left, less than a chunk
    r.pump(3.0)
    assert r.ready[WIN] == [] and r.c["drained"] == 6 and len(pool.free) == 7


def test_the_pump_runs_every_20_ms_at_most(monkeypatch):
    pool = Pool([(f"q{i}", False) for i in range(12)], total=100, ready_first=True)
    r = _reserve(monkeypatch, pool, ready_first=True)
    r.give(WIN, 4)
    r.pump(1.0)
    n = r.c["borrowed"]
    r.pump(1.01)  # (too soon: nothing)
    assert r.c["borrowed"] == n
    r.close()
    assert len(pool.free) == 12 and not pool.lent


def test_attach_follows_the_switch_and_the_capability_record():
    """Off by default; on, it engages where requests land (caps.SWITCHES), on the window groups unless asked for FA
    too, with four landings' worth for the window by default; the engine's ready-first variable turns the sweep off."""
    layout = NS(tokens_per_block=32, groups=[NS(layer_group_id=WIN, pool_group=0, window=1024),
                                             NS(layer_group_id=FA, pool_group=1, window=None)])

    def be():
        return NS(seam=NS(layout=layout, tpb=32, reserve=None), device=0, resume_util=0.95)

    def rec(role):
        return C.Capabilities(role=role, binding="arrival", head="whole", server_gpus=1)

    def stream():
        return NS(cuda_stream=7)

    on = {"TRTLLM_ATRIUM_LAND_RESERVE": "1"}
    assert L.attach(be(), rec("ctx"), "ctx", lambda: 16384, stream, environ={}) is None
    assert L.attach(be(), rec("gen"), "gen", lambda: 16384, stream, environ=on) is None
    assert L.attach(NS(), None, "ctx", lambda: 16384, stream, environ=on) is None  # (no seam)
    b = be()
    r = L.attach(b, rec("ctx"), "ctx", lambda: 16384, stream, environ=on)
    assert b.seam.reserve is r and list(r.ready) == [WIN] and r.burst == {WIN: 4.0, FA: 1.0}
    assert r.chunk_pages() == 512 and r.resume_util == 0.95 and not r.ready_first
    r = L.attach(be(), None, "ctx", lambda: 16384, stream, environ=dict(
        on, TRTLLM_ATRIUM_LAND_RESERVE_GROUPS="fa,win", TLLM_KV_CACHE_MANAGER_V2_READY_FIRST="1"))
    assert sorted(r.ready) == [WIN, FA] and r.ready_first
    assert "TRTLLM_ATRIUM_LAND_RESERVE" in C.engaged(rec("ctx"), on)[0]
    assert C.engaged(rec("gen"), on)[0] == []


def test_slot_waits_are_split_by_the_reserve_only_with_one():
    """A landing's slot wait is counted by its prefree class as before, and by its reserve class only with a reserve."""
    class Lat(list):
        add = list.append

    lat, counters = collections.defaultdict(Lat), collections.Counter()
    rs = NS(prefreed={}, reserved={WIN: 8})
    L.count_slot_wait(lat, counters, rs, FA, 5.0)
    assert lat["slot_wait_prefree_none"] == [5.0] and "slot_wait_reserve_win" not in lat
    L.count_slot_wait(lat, counters, rs, FA, 7.0, reserve=object())
    assert lat["slot_wait_reserve_win"] == [7.0] and counters["landing_reserve_win"] == 1
    assert L.line(None, str) == ""
