"""ReceiveSlots against a stand-in KV manager (the real one runs on the GPU nodes only)."""
import types

import numpy as np

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import seam as K

TPB = 4


class FakeCache:
    def __init__(self, tree_tokens, tokens):
        n = 0
        if tokens is not None:
            for a, b in zip(tree_tokens, tokens):
                if a != b:
                    break
                n += 1
        self.num_committed_tokens = n  # (a match may end inside a block, as KVCM v2's does)
        self.history = n
        self.capacity = n
        self.enable_swa_scratch_reuse = True
        self.closed = False

    def resume(self, stream):
        return True

    def resize(self, capacity, history):
        self.capacity = int(capacity)
        return True

    def get_base_page_indices(self, lg):
        return list(range(100, 100 + -(-self.capacity // TPB)))

    def commit(self, tokens):
        self.history += len(tokens)
        if self.history > self.capacity:
            raise ValueError("History length cannot exceed capacity")

    def suspend(self):
        pass

    def close(self):
        self.closed = True


class FakeMgr:
    def __init__(self, tree_tokens):
        self.tree = list(tree_tokens)
        self.made = []

    def mark_stats_excluded(self, kid):
        pass

    def clear_stats_excluded(self, kid):
        pass

    def create_kv_cache(self, scope, tokens, id=None):
        c = FakeCache(self.tree, None if tokens is None else list(tokens))
        self.made.append(c)
        return c


def test_a_match_ending_inside_a_block_is_cut_to_whole_blocks(monkeypatch):
    """The rank's tree held an earlier prompt that ended 2 tokens into a block; a landing's receive cache
    matched those 2 tokens, so its publish appended whole blocks after them and overflowed its capacity ("History
    length cannot exceed capacity"); the error then stopped the rank's landings. The match is cut to whole blocks."""
    monkeypatch.setattr(K, "record_event", lambda stream: None)
    tokens = list(range(1000, 1040))  # 10 blocks
    mgr = FakeMgr(tokens[:18])  # an earlier prompt: 4 blocks + 2 tokens
    layout = types.SimpleNamespace(tokens_per_block=TPB, groups=[types.SimpleNamespace(layer_group_id=0, window=None)])
    seam = K.Seam(mgr, layout, 0)
    monkeypatch.setattr(seam, "bind_thread", lambda: None)
    rs = K.ReceiveSlots.alloc(seam, None, np.asarray(tokens), 40)
    assert rs is not None and rs.local == 16 and int(rs.cache.num_committed_tokens) == 16
    assert mgr.made[0].closed and len(mgr.made) == 2
    rs.publish(None)  # commits blocks [4, 10): no overflow
    assert rs.cache.history == 40


def test_free_bytes_leave_out_the_resume_floor():
    """KVCM v2 resumes (creates, re-admits) no cache while a pool group is above max_util_for_resume (default 0.95), so
    the backend reports free + evictable pages less that floor: a gen rank with 7,408 of 182,272 FA pages free (95.9 %
    used) is full for the directory, not 7.2 GiB free."""
    from types import SimpleNamespace as NS

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.backend import KvcmBackend

    st = [NS(free=7000, evictable=408, total=182272), NS(free=2670, evictable=0, total=2671)]
    me = NS(mgr=NS(get_storage_statistics=lambda level: st), resume_util=0.95,
            layout=NS(groups=[NS(pool_group=0, layer_group_id=1, page_bytes=1 << 20),
                              NS(pool_group=1, layer_group_id=0, page_bytes=3670016)]))
    out = KvcmBackend.free_bytes(me)
    assert out[1] == 0  # 7,408 pages free, the floor is 9,114
    assert out[0] == (2670 - 134) * 3670016
    st[0] = NS(free=10984, evictable=0, total=182272)  # a recovery point seen in a run: 1,870 pages above the floor
    assert KvcmBackend.free_bytes(me)[1] == (10984 - 9114) << 20
    me.resume_util = 1.0  # a manager without the gate: everything free is usable
    assert KvcmBackend.free_bytes(me)[1] == 10984 << 20


class FifoMgr:
    """A stand-in for KVCM v2's slot allocator: free slots in the order they came back, the ones whose last users are
    done counted only as a prefix (SlotAllocator::scrubEvents), taken from the front; a borrow short of free slots
    evicts tree pages (their slots appended at the back) first."""

    def __init__(self, free, evictable):
        self.free = list(free)  # (slot, ready)
        self.evictable = list(evictable)
        self.tags = {}

    def get_storage_statistics(self, level):
        return [types.SimpleNamespace(free=len(self.free))]

    def _take(self):
        return self.free.pop(0)

    def borrow_external_pages(self, lg, n, priority, floor, stream):
        while len(self.free) < n and self.evictable:
            self.free.append(self.evictable.pop(0))
        if len(self.free) < n:
            return []
        out = []
        for _ in range(n):
            tag = len(self.tags) + 1
            self.tags[tag] = self._take()
            out.append(tag)
        return out

    def release_external_pages(self, tags, stream):
        self.free.extend(self.tags.pop(t) for t in tags)

    def allocate(self, n):
        return [self._take() for _ in range(n)]


def _fifo_seam(monkeypatch):
    # one free slot still read by a queued forward at the front, two done; three pages at rest (done long ago)
    mgr = FifoMgr([("p0", False), ("r1", True), ("r2", True)], [("e1", True), ("e2", True), ("e3", True)])
    layout = types.SimpleNamespace(tokens_per_block=TPB, groups=[types.SimpleNamespace(layer_group_id=0, pool_group=0)])
    seam = K.Seam(mgr, layout, 0)
    monkeypatch.setattr(seam, "bind_thread", lambda: None)
    return mgr, seam


def test_prefree_gives_slots_back_in_the_order_it_borrowed_them(monkeypatch):
    """The borrowed slots go back in the order they were borrowed."""
    mgr, seam = _fifo_seam(monkeypatch)
    assert seam.prefree(0, 3, slice_pages=2, stream=0) == 3
    assert [s for s, _ in mgr.allocate(3)] == ["p0", "r1", "r2"]


def test_prefree_counts_only_ready_free_slots_when_asked(monkeypatch):
    """TRTLLM_ATRIUM_PREFREE_READY=1 with a manager that counts its ready free slots: a landing short of ready slots
    evicts ahead what they do not cover (its free slots still in use by queued work are not counted), so the evicted
    pages stand in for them; without the switch, or without the count, the free slots are counted as before."""
    asked = []

    class Mgr(FakeMgr):
        def get_storage_statistics(self, level):
            return [types.SimpleNamespace(free=10)]

        def get_ready_free_slots(self, level):
            return [4]

    tokens = list(range(1000, 1040))  # 10 blocks
    layout = types.SimpleNamespace(tokens_per_block=TPB,
                                   groups=[types.SimpleNamespace(layer_group_id=0, window=None, pool_group=0)])
    monkeypatch.setattr(K, "record_event", lambda stream: None)
    for on, want in ((True, 11 - 4), (False, 11 - 10)):
        if on:
            monkeypatch.setenv("TRTLLM_ATRIUM_PREFREE_READY", "1")
        else:
            monkeypatch.delenv("TRTLLM_ATRIUM_PREFREE_READY", raising=False)
        seam = K.Seam(Mgr([]), layout, 0)
        monkeypatch.setattr(seam, "bind_thread", lambda: None)
        monkeypatch.setattr(seam, "prefree", lambda lg, n, sl, st: asked.append(n) or n)
        K.ReceiveSlots.alloc(seam, None, np.asarray(tokens), 40, prefree_slice=8)
        assert asked[-1] == want, (on, asked)
    # a manager without the count: the switch alone changes nothing
    monkeypatch.setenv("TRTLLM_ATRIUM_PREFREE_READY", "1")
    assert not K.Seam(FakeMgr([]), layout, 0).prefree_ready


def test_the_prefree_switches_follow_the_capability_record(monkeypatch):
    """With a capability record (caps.SWITCHES): the prefree switches engage where requests land, PREFREE_READY only
    where the manager counts its ready free slots (the record's ready_count, not the seam's own look at the manager);
    without a record (None) the environment and the manager decide, as before."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps as C

    layout = types.SimpleNamespace(tokens_per_block=TPB,
                                   groups=[types.SimpleNamespace(layer_group_id=0, window=None, pool_group=0)])

    class Counting(FakeMgr):
        def get_ready_free_slots(self, level):
            return [0]

    def rec(role, ready):
        return C.Capabilities(role=role, binding="arrival", head="whole", server_gpus=1, ready_count=ready)

    def flags(mgr, caps):
        seam = K.Seam(mgr, layout, 0, caps=caps)
        return seam.prefree_ready

    monkeypatch.setenv("TRTLLM_ATRIUM_PREFREE_READY", "1")
    assert flags(Counting([]), None) is True
    assert flags(FakeMgr([]), None) is False
    assert flags(Counting([]), rec("ctx", True)) is True
    assert flags(Counting([]), rec("ctx", False)) is False  # (the record says the manager does not count)
    assert flags(Counting([]), rec("gen", True)) is False


def test_a_snapshot_borrow_evicts_ahead_what_the_ready_slots_do_not_cover(monkeypatch):
    """A snapshot set's borrow took free window slots that work still queued had let go, so the copies into the set
    waited for the executor's forward (NIC done -> landed p50 ~1.1 s with the set's borrow pending, the same with
    TLLM_KV_CACHE_MANAGER_V2_READY_FIRST=1: the window pool had too few ready slots to reorder). With
    TRTLLM_ATRIUM_PREFREE_READY=1 the borrow first evicts what the ready free window slots do not cover, as a landing
    does; without the switch, or with enough ready slots, nothing is evicted ahead."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.backend import KvcmBackend

    class Mgr(FakeMgr):
        def get_storage_statistics(self, level):
            return [types.SimpleNamespace(free=10)]

        def get_ready_free_slots(self, level):
            return [4]

    layout = types.SimpleNamespace(tokens_per_block=TPB,
                                   groups=[types.SimpleNamespace(layer_group_id=0, window=64, pool_group=0)])
    for on, n, want in ((True, 10, [6]), (True, 4, []), (False, 10, [])):
        if on:
            monkeypatch.setenv("TRTLLM_ATRIUM_PREFREE_READY", "1")
        else:
            monkeypatch.delenv("TRTLLM_ATRIUM_PREFREE_READY", raising=False)
        asked = []
        be = object.__new__(KvcmBackend)
        be.seam = K.Seam(Mgr([]), layout, 0)
        be.win_lg, be.prefree_slice = 0, 8
        monkeypatch.setattr(be.seam, "bind_thread", lambda: None)
        monkeypatch.setattr(be.seam, "prefree", lambda lg, k, sl, st, asked=asked: asked.append(k) or k)
        assert be.evict_ahead_window(n) == sum(want)
        assert asked == want, (on, n, asked)


def test_landing_streams_take_the_highest_priority_only_when_asked(monkeypatch):
    """TRTLLM_ATRIUM_LAND_STREAM_PRIORITY=1: the landing streams are made at the highest stream priority (the end of
    torch's priority range), out of the default-priority pool the executor's and the weight pulls' streams come from;
    off (the default) they are made as every other stream."""
    import sys

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import streams as B

    stream_cls = types.SimpleNamespace(priority_range=lambda: (0, -5))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(Stream=stream_cls)))
    monkeypatch.delenv("TRTLLM_ATRIUM_LAND_STREAM_PRIORITY", raising=False)
    assert B.land_stream_priority() is None
    monkeypatch.setenv("TRTLLM_ATRIUM_LAND_STREAM_PRIORITY", "1")
    assert B.land_stream_priority() == -5
    monkeypatch.setenv("TRTLLM_ATRIUM_LAND_STREAM_PRIORITY", "0")
    assert B.land_stream_priority() is None
    # with a capability record: only where requests land (caps.SWITCHES); a generation server keeps the default
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps as C

    monkeypatch.setenv("TRTLLM_ATRIUM_LAND_STREAM_PRIORITY", "1")
    ctx, gen = (C.Capabilities(role=role, binding="fetch", head="whole", server_gpus=4) for role in ("ctx", "gen"))
    assert B.land_stream_priority(ctx) == -5 and B.land_stream_priority(gen) is None


def test_a_landing_is_given_the_reserves_ready_pages_before_it_evicts_ahead(monkeypatch):
    """TRTLLM_ATRIUM_LAND_RESERVE=1: just before the allocation, the seam's reserve is asked for each group's need (FA
    blocks past the match; a window group's live window at the landing's end), before prefree counts the free slots,
    so pages it gives back stand in for slots to evict; what it gave is kept per group (``reserved``)."""
    calls = []

    class Reserve:
        def give(self, lg, need):
            calls.append(("give", lg, need))
            return need if lg == 1 else 0

    class Mgr(FakeMgr):
        def get_storage_statistics(self, level):
            calls.append(("free",))
            return [types.SimpleNamespace(free=0), types.SimpleNamespace(free=0)]

    tokens = list(range(1000, 1040))  # 10 blocks
    layout = types.SimpleNamespace(tokens_per_block=TPB, groups=[
        types.SimpleNamespace(layer_group_id=0, window=None, pool_group=0),
        types.SimpleNamespace(layer_group_id=1, window=8, pool_group=1)])
    monkeypatch.setattr(K, "record_event", lambda stream: None)
    seam = K.Seam(Mgr(tokens[:16]), layout, 0)  # (the tree has 4 blocks)
    monkeypatch.setattr(seam, "bind_thread", lambda: None)
    monkeypatch.setattr(seam, "prefree", lambda lg, n, sl, st: calls.append(("prefree", lg, n)) or n)
    seam.reserve = Reserve()
    rs = K.ReceiveSlots.alloc(seam, None, np.asarray(tokens), 40, prefree_slice=8)
    # FA: blocks [4, 10] (+1, as the allocation counts); window: its live window at 40 tokens, blocks [8, 10]
    assert calls[:3] == [("give", 0, 7), ("give", 1, 3), ("free",)]
    assert rs.reserved == {1: 3} and rs.first_block == {0: 4, 1: 8}
    assert ("prefree", 0, 7) in calls and ("prefree", 1, 3) in calls
