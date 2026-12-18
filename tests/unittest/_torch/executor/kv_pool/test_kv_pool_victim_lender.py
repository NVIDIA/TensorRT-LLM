# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The victim lender (kv_pool/victim_lender.py): a context rank lending its free KV pages to the directory's victims.

Against a stand-in of the KV cache manager v2's external pages (FakeKVCM: kvCacheManager.cpp's contract -- a borrow
takes free slots only, all or nothing, HELD; an unheld slot is the first thing the rank's next allocation takes after
the free ones, reported once by take_revoked_external_pages; a slot's generation word, in real host memory, moves +1
when a lent slot is revoked or given back) and a copier that runs a submission's copies a few polls later and never
waits:
- nothing is lent before the readers' source is registered; then lend_source, and offers with the cap's total and
  in-flight p99;
- a move: its slots borrowed HELD (the rank's allocations cannot take them during the copy), one batched submission,
  then queued and answered victim_landed with every page's (slot, generation, tag); a short borrow keeps nothing;
- revocations are reported lost, victim_free gives slots back, both move the generation words;
- the pace: one submission a step, at most step_bytes of whole moves, at most max_inflight submissions; a move that
  waited past half its timeout is answered unread; a failure turns lending off and gives every slot back;
- the randomized directory world of test_kv_pool_directory_victims with the real lender on this stand-in: 8 seeds,
  and I27 / I28 / I29 each ablated caught on every seed.
"""

import ctypes
from types import SimpleNamespace

import pytest
import test_kv_pool_directory_victims as dv
from directory_fakes import FA, FP, WIN

from tensorrt_llm._torch.pyexecutor.kv_pool import victim as kv
from tensorrt_llm._torch.pyexecutor.kv_pool import victim_lender as vl
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, split_pages

pytestmark = pytest.mark.cpu_only

PG = {WIN: 0, FA: 1}  # layer group -> pool group (the storage statistics' order)
HOST = (
    1 << 44
)  # this machine's arena, as host_spans maps its grains (labels only: no byte is touched)
GPS = 64
DEV = {FA: (1 << 40, 1 << 41), WIN: (1 << 42,)}  # per group its regions' bases in the KV pool


class FakeKVCM:
    """KVCM v2's external pages and storage statistics (module doc). `labels`: the KV pool's memory as page labels at
    the first byte of a slot's first region. `refuse`: every borrow finds no room; `fail`: the next call raises."""

    def __init__(self, slots, page_bytes):
        self.slots = dict(slots)
        self.page_bytes = dict(page_bytes)
        self.state = {g: ["free"] * n for g, n in slots.items()}
        self.words = {g: (ctypes.c_uint64 * n)() for g, n in slots.items()}
        self.tags = {}  # tag -> (group, slot)
        self.queue = []  # unheld lent tags, oldest first: what an allocation takes after the free slots
        self.revoked = []
        self.seq = 0
        self.refuse = False
        self.fail = None
        self.labels = {}
        self.calls = []

    def regions(self, g, slot):
        """(address, bytes) of a slot's regions: FA two halves in two pools, WIN one."""
        n = self.page_bytes[g] // len(DEV[g])
        return [(base + slot * n, n) for base in DEV[g]]

    def _guard(self, name):
        self.calls.append(name)
        if self.fail is not None:
            exc, self.fail = self.fail, None
            raise exc

    # ---- the binding's external-page calls ----

    def external_page_generations(self, g):
        return ctypes.addressof(self.words[g]), self.slots[g]

    def borrow_external_pages(self, g, n, priority, floor, stream):
        self._guard("borrow")
        assert priority == floor == vl.P_VICTIM == 80 and stream == 7
        free = [i for i, st in enumerate(self.state[g]) if st == "free"]
        tree = [
            i for i, st in enumerate(self.state[g]) if st == "tree"
        ]  # evictable below the floor (35 < 80)
        if self.refuse or len(free) + len(tree) < n:
            return []
        out = []
        for i in (free + tree)[:n]:  # free slots first, then the tree pages it evicts
            self.seq += 1
            self.state[g][i] = "held"
            self.tags[self.seq] = (g, i)
            out.append(self.seq)
        return out

    def external_page_slot_ids(self, tags):
        self.calls.append("slot_ids")
        return [self.tags[t][1] if t in self.tags else -1 for t in tags]

    def unhold_external_pages(self, tags, priority, stream):
        self._guard("unhold")
        n = 0
        for t in tags:
            if t in self.tags and self.state[self.tags[t][0]][self.tags[t][1]] == "held":
                g, i = self.tags[t]
                self.state[g][i] = "queued"
                self.queue.append(t)
                n += 1
        return n

    def release_external_pages(self, tags, stream):
        self._guard("release")
        n = 0
        for t in tags:
            if t not in self.tags:
                continue
            g, i = self.tags.pop(t)
            if t in self.queue:
                self.queue.remove(t)
            self.state[g][i] = "free"
            self.words[g][i] += 1
            self.labels.pop(self.regions(g, i)[0][0], None)
            n += 1
        return n

    def take_revoked_external_pages(self):
        self._guard("take_revoked")
        out, self.revoked = self.revoked, []
        return out

    # ---- the rank's own work ----

    def _revoke(self, t):
        g, i = self.tags.pop(t)
        self.queue.remove(t)
        self.state[g][i] = "rank"
        self.words[g][i] += 1
        self.labels[self.regions(g, i)[0][0]] = ("reused", 0)
        self.revoked.append(t)

    def allocate(self, g, n):
        """The rank's allocation of `n` slots: free ones first, then its reuse tree's pages (35), then the oldest
        unheld lent ones (80: revoked)."""
        got = 0
        for want in ("free", "tree"):
            for i, st in enumerate(self.state[g]):
                if got < n and st == want:
                    self.state[g][i] = "rank"
                    got += 1
        while got < n:
            t = next((t for t in self.queue if self.tags[t][0] == g), None)
            if t is None:
                break
            self._revoke(t)
            got += 1
        return got

    def revoke(self, n, only=None):
        """The lender's allocation takes `n` unheld lent slots back (the oldest), or the one at `only` (group, slot)."""
        tags = (
            [t for t in self.queue if self.tags[t] == only]
            if only is not None
            else list(self.queue[:n])
        )
        for t in tags:
            self._revoke(t)
        return tags

    def lent(self):
        return {t: gs for t, gs in self.tags.items()}

    def stats(self):
        out = [None] * len(PG)
        for g, pg in PG.items():
            st = self.state[g]
            out[pg] = SimpleNamespace(
                free=st.count("free"),
                evictable=st.count("queued") + st.count("tree"),
                unavailable=st.count("rank") + st.count("held"),
                slot_sizes=[self.page_bytes[g]],
            )
        return out


class FakeManager:
    """The executor's KVCacheManagerV2 as the lender sees it."""

    def __init__(self, kvcm):
        self.impl = kvcm

    def _get_storage_statistics(self, level):
        assert level == 0
        return self.impl.stats()

    def _stats_life_cycle_metadata(self):
        return {FA: (PG[FA], None, "attention"), WIN: (PG[WIN], 128, "attention")}


class FakeCopier:
    """remote.BatchCopier's face: a submission's copies run `latency` done() polls later (labels: the host label at
    a copy's source start lands at its destination); done() never waits. `submits`: (copies, bytes) per submit."""

    def __init__(self, host, device, latency=1):
        self.host, self.device, self.latency = host, device, latency
        self.submits = []
        self.open = []
        self.fail = None

    def submit(self, dsts, srcs, sizes, *, page_ends=None, source=None, then=None):
        assert page_ends is not None and page_ends[-1] == len(sizes)
        self.submits.append((len(sizes), sum(sizes)))
        t = SimpleNamespace(
            left=self.latency, copies=list(zip(dsts, srcs, sizes)), error=self.fail, done=False
        )
        self.fail = None
        self.open.append(t)
        return t

    def done(self, t):
        if t.done:
            return True
        if t.left > 0:
            t.left -= 1
            return False
        if not t.error:
            for d, s, _n in t.copies:
                if s in self.host:
                    self.device[d] = self.host[s]
        t.done = True
        self.open.remove(t)
        return True


class FakeSource:
    """gen_side.NixlGenSource's face: registered after `polls` ready() calls."""

    made = []

    def __init__(self, kv_cache_manager, *, regions, dram, polls=0, error=None):
        self.regions, self.dram, self.polls, self.error = regions, dram, polls, error
        FakeSource.made.append(self)

    def ready(self):
        self.polls -= 1
        return self.polls < 0

    def describe(self, timeout_s):
        assert timeout_s == 0.0
        return (
            None
            if self.error
            else {
                "kind": "nixl",
                "name": "kvpool-lend-m0-0",
                "desc": "00",
                "spans": [[1, 2, 0]],
                "regions": {},
                "page_bytes": 0,
                "register_s": 0.5,
            }
        )


def host_spans(runs):
    return [
        (HOST + (int(seg) * GPS + int(off)) * GRAIN_BYTES, int(count) * GRAIN_BYTES)
        for _n, seg, off, count in runs
    ]


GPP = {FA: 2, WIN: 7}  # the directory's defaults: 1 MiB FA pages, 3.5 MiB window pages
PAGE_BYTES = {g: n * GRAIN_BYTES for g, n in GPP.items()}


class Rig:
    """One lender on a FakeKVCM (FA 64 / WIN 32 slots), its sends recorded, a clock the test moves."""

    def __init__(self, *, polls=0, latency=0, rank_share=0.0, slots=None, **options):
        self.kvcm = FakeKVCM(slots or {FA: 64, WIN: 32}, PAGE_BYTES)
        for g, n in self.kvcm.slots.items():
            self.kvcm.allocate(g, int(rank_share * n))
        self.manager = FakeManager(self.kvcm)
        self.host = {}
        self.copier = FakeCopier(self.host, self.kvcm.labels, latency=latency)
        self.sent = []
        self.t = 0.0
        self.log = []
        self.span_calls = 0

        def spans(runs):
            self.span_calls += 1
            return host_spans(runs)

        self.lender = vl.VictimLender(
            send=lambda op, **f: self.sent.append((op, f)),
            rank=0,
            groups=(FA, WIN),
            grains_per_page=GPP,
            page_bytes=PAGE_BYTES,
            copier=self.copier,
            stream=7,
            host_spans=spans,
            slot_regions=self.kvcm.regions,
            source=lambda m, **kw: FakeSource(m, polls=polls, **kw),
            clock=lambda: self.t,
            log=self.log.append,
            **options,
        )

    def tick(self, n=1):
        for _ in range(n):
            self.lender.tick(self.manager, 0)

    def ops(self, op):
        return [f for o, f in self.sent if o == op]

    def move(self, task, objects, timeout_s=5.0):
        """A victim_move of objects (key, group, pages, first grain): their pages' runs in the arena, labelled."""
        objs = []
        for key, g, pages, first in objects:
            runs = [[0, 0, first, pages * GPP[g]]]
            for k, page in enumerate(split_pages(runs, pages, GPP[g])):
                self.host[host_spans(page)[0][0]] = (key, k)
            objs.append(
                {
                    "kind": "seg" if g == FA else "win",
                    "key": key,
                    "version": 1,
                    "group": g,
                    "pages": pages,
                    "runs": runs,
                }
            )
        assert self.lender.pushed(
            {
                "op": "victim_move",
                "task": task,
                "version": 1,
                "objects": objs,
                "timeout_s": timeout_s,
            }
        )

    def label(self, g, slot):
        return self.kvcm.labels.get(self.kvcm.regions(g, slot)[0][0])


def lending(**kw) -> Rig:
    r = Rig(**kw)
    r.lender.start(r.manager)
    assert r.lender.state == "lending", r.lender.stats()
    return r


def test_the_source_is_registered_at_start_then_lend_source_and_offers_with_the_cap():
    """`start` (the pool's start, before serving) makes and registers the readers' source, waiting for it, then sends
    lend_source; the first iteration's tick offers."""
    r = Rig(polls=2, rank_share=0.25, p99_min=1)
    r.lender.start(r.manager)
    src = FakeSource.made[-1]
    assert (
        src.polls < 0
        and r.lender.state == "lending"
        and [op for op, _ in r.sent] == ["lend_source"]
    )
    assert set(src.regions) == {str(FA), str(WIN)}
    assert src.regions[str(FA)] == [
        [DEV[FA][0], PAGE_BYTES[FA] // 2, PAGE_BYTES[FA] // 2],
        [DEV[FA][1], PAGE_BYTES[FA] // 2, PAGE_BYTES[FA] // 2],
    ]
    assert src.dram == [
        (ctypes.addressof(r.kvcm.words[FA]), 8 * 64),
        (ctypes.addressof(r.kvcm.words[WIN]), 8 * 32),
    ]
    r.tick()
    (op, first), (op2, offer) = r.sent[:2]
    assert op == "lend_source" and op2 == "lend_offer"
    vs = first["victim_source"]
    assert vs["gens"] == {
        str(FA): [ctypes.addressof(r.kvcm.words[FA]), 64],
        str(WIN): [ctypes.addressof(r.kvcm.words[WIN]), 32],
    }
    assert (
        vs["page_bytes"] == {str(FA): PAGE_BYTES[FA], str(WIN): PAGE_BYTES[WIN]}
        and vs["register_s"] == 0.5
    )
    # free above the 2 % reserve; total; the rank's own in-flight p99 (a quarter of each group): the cap 48 / 24
    # (and the rank's pace: no step time before 8 steps, the step budget)
    assert offer == {
        "pages": {str(FA): 48 - 1, str(WIN): 24},
        "total": {str(FA): 64, str(WIN): 32},
        "inflight_p99": {str(FA): 16, str(WIN): 8},
        "step_s": None,
        "step_bytes": vl.DEFAULTS["step_bytes"],
    }


def test_between_offers_a_tick_only_samples_its_in_flight_pages(monkeypatch):
    """The tick took 0.24-0.43 ms at p50 on the executor thread, most of it the in-flight p99's sort and the
    count of the rank's queued victims, done every iteration though an offer goes out at most every offer_min_s. A
    tick between offers only adds each group's sample; the p99 is taken for an offer that goes out."""
    r = lending(offer_min_s=0.1, offer_max_s=1.0)
    taken = []
    real = vl.InflightP99.p99
    monkeypatch.setattr(
        vl.InflightP99, "p99", lambda self, total: taken.append(total) or real(self, total)
    )
    r.tick()  # the first iteration offers
    assert len(r.ops("lend_offer")) == 1 and len(taken) == 2  # once per group, for that offer
    for _ in range(50):  # within offer_min_s of it: samples only
        r.t += 0.001
        r.tick()
    assert len(r.ops("lend_offer")) == 1 and len(taken) == 2
    assert all(len(p.samples) == 51 for p in r.lender.p99.values())  # every iteration sampled
    r.t += 1.0  # past offer_max_s: the next iteration offers, its p99 over every sample
    r.tick()
    assert len(r.ops("lend_offer")) == 2 and len(taken) == 4
    assert r.ops("lend_offer")[-1]["inflight_p99"] == {
        str(g): real(p, 64 if g == FA else 32) for g, p in r.lender.p99.items()
    }


def test_what_the_ranks_growth_took_free_slots_then_tree_pages_then_victims():
    """Reported on the stats line (grew_free / grew_tree / grew_victims: what each excess took): between two ticks the
    rank's in-flight pages grew by what it took from free slots, from
    its reuse tree (35) and from victims taken back (80) -- in that order."""
    r = lending()
    r.kvcm.state[FA] = ["rank"] * 40 + ["tree"] * 4 + ["free"] * 20
    r.move(1, [("aa", FA, 10, 0)])
    r.tick(2)  # copied, landed: 10 victims queued, 10 slots still free
    assert r.kvcm.state[FA].count("queued") == 10 and r.kvcm.state[FA].count("free") == 10
    r.tick()  # the baseline sample
    assert (
        r.kvcm.allocate(FA, 10 + 4 + 3) == 17
    )  # every free slot, the tree's pages, then 3 victims
    r.tick()
    st = r.lender.stats()
    assert (st["grew_free"], st["grew_tree"], st["grew_victims"]) == (10, 4, 3) and st[
        "revoked"
    ] == 3
    assert r.lender._queued[FA] == 7 == sum(1 for g in r.lender.lent.values() if g == FA)


def test_before_enough_samples_the_p99_is_the_larger_of_their_max_and_the_default_share():
    p = vl.InflightP99(window=10, min_samples=3, default_frac=0.5)
    assert p.p99(64) == 32
    p.add(40)
    assert p.p99(64) == 40
    for x in range(10):
        p.add(x)
    assert p.p99(64) == 9  # the window keeps the last 10: 0..9


def test_a_move_is_borrowed_held_copied_in_one_submission_then_queued_and_landed_with_its_generations():
    r = lending()
    r.kvcm.words[FA][0] = 5  # a slot lent and given back before: its word moved on
    r.move(3, [("aa", FA, 4, 0), ("bb", WIN, 1, 16)])
    r.tick()
    assert (
        len(r.copier.submits) == 1
        and r.copier.submits[0][1] == 4 * PAGE_BYTES[FA] + PAGE_BYTES[WIN]
    )
    assert not r.ops("victim_landed") and len(r.lender.held) == 5
    assert (
        r.kvcm.allocate(FA, 64) == 60 and not r.kvcm.take_revoked_external_pages()
    )  # HELD: never taken
    r.tick()
    (landed,) = r.ops("victim_landed")
    assert landed["task"] == 3 and landed["ok"]
    rows = {o["key"]: o["slots"] for o in landed["objects"]}
    assert [s[0] for s in rows["aa"]] == [0, 1, 2, 3] and [s[1] for s in rows["aa"]] == [5, 0, 0, 0]
    assert all(r.label(FA, s[0]) == ("aa", k) for k, s in enumerate(rows["aa"]))
    assert r.label(WIN, rows["bb"][0][0]) == ("bb", 0)
    assert (
        sorted(r.lender.lent) == sorted(s[2] for o in rows.values() for s in o)
        and not r.lender.held
    )
    assert len(r.kvcm.queue) == 5  # queued at the lowest priority: revocable now
    assert any("1 victim moves, 5 pages, 9 copies, 7.5 MiB" in m for m in r.log), (
        r.log
    )  # the step's one line


def test_a_borrow_short_of_free_pages_keeps_nothing_and_answers_ok_false():
    r = lending()
    r.kvcm.allocate(WIN, 31)
    r.move(4, [("aa", FA, 4, 0), ("bb", WIN, 2, 16)])
    r.tick()
    (refused,) = r.ops("victim_landed")
    assert not refused["ok"] and refused["objects"] == [] and "0 of 2 pages" in refused["error"]
    assert not r.kvcm.tags and not r.lender.held and not r.copier.submits
    assert r.lender.stats()["victim_offer_miss"] == 1


def test_the_offer_counts_tree_pages_below_the_floor_and_a_borrow_evicts_them_never_another_victim():
    """P_VICTIM 80 (the coordinator): a borrow at floor 80 takes free slots, then reuse-tree pages (35); the offer is
    free + evictable less this rank's own queued victims; a victim is never evicted for another."""
    r = lending(p99_min=1)
    r.kvcm.state[FA] = (
        ["rank"] * 40 + ["tree"] * 16 + ["free"] * 8
    )  # 8 free, 16 duplicate tree pages
    r.tick()
    assert r.ops("lend_offer")[-1]["pages"][str(FA)] == 8 + 16 - 1  # less the 2 % reserve
    r.move(1, [("aa", FA, 20, 0)])
    r.tick(2)
    assert (
        r.ops("victim_landed")[-1]["ok"] and r.kvcm.state[FA].count("tree") == 4
    )  # 12 tree pages evicted
    r.lender._offer_at = float("-inf")
    r.tick()
    assert (
        r.ops("lend_offer")[-1]["pages"][str(FA)] == 4 - 1
    )  # 20 victims queued are evictable, not offered
    r.move(2, [("bb", FA, 8, 40)])
    r.tick()
    refused = r.ops("victim_landed")[-1]
    assert (
        not refused["ok"] and r.lender.stats()["victim_offer_miss"] == 1 and len(r.kvcm.queue) == 20
    )


def test_with_the_managers_count_the_offer_is_exact_even_beside_other_pages_at_the_floor():
    """The KV cache manager exports num_evictable_pages_below: the offer is free + exactly that, so another owner's
    page queued at >= 80 (here 6 of them) is never offered."""
    r = lending(p99_min=1)
    r.kvcm.state[FA] = ["rank"] * 40 + ["tree"] * 10 + ["other80"] * 6 + ["free"] * 8
    r.kvcm.num_evictable_pages_below = (
        lambda g, bound: r.kvcm.state[g].count("tree") if bound == 80 else None
    )
    stats = r.kvcm.stats
    r.kvcm.stats = lambda: [
        SimpleNamespace(
            free=x.free,
            evictable=x.evictable + (6 if pg == PG[FA] else 0),
            unavailable=x.unavailable,
            slot_sizes=x.slot_sizes,
        )
        for pg, x in enumerate(stats())
    ]
    r.lender._offer_at = float("-inf")
    r.tick()
    assert r.ops("lend_offer")[-1]["pages"][str(FA)] == 8 + 10 - 1  # not + 6


def test_revocations_are_reported_lost_frees_give_slots_back_and_both_move_the_generation_words():
    r = lending()
    r.move(1, [("aa", FA, 4, 0)])
    r.tick(2)
    tags = [s[2] for s in r.ops("victim_landed")[0]["objects"][0]["slots"]]
    slot_of = dict(zip(tags, r.kvcm.external_page_slot_ids(tags)))
    r.kvcm.state[FA] = ["rank" if s == "free" else s for s in r.kvcm.state[FA]]  # the pool is full
    assert r.kvcm.allocate(FA, 1) == 1  # takes the oldest victim page
    r.tick()
    (lost,) = r.ops("victim_lost")
    assert lost["tags"] == tags[:1] and r.kvcm.words[FA][slot_of[tags[0]]] == 1
    assert r.label(FA, slot_of[tags[0]]) == ("reused", 0)
    r.lender.pushed(
        {"op": "victim_free", "tags": [tags[1], tags[0], 999]}
    )  # one revoked already, one unknown
    r.tick()
    assert r.kvcm.words[FA][slot_of[tags[1]]] == 1 and tags[1] not in r.kvcm.tags
    assert sorted(r.lender.lent) == sorted(tags[2:]) and r.lender.stats()["freed"] == 1


@pytest.mark.parametrize("whole", [False, True])
def test_one_submission_a_step_of_at_most_step_bytes_and_at_most_max_inflight(whole):
    """Default: the step's budget in pages, a move's pages split over steps (here move 3's first page goes with moves
    1 and 2); whole_moves: whole moves only, the third would pass the budget."""
    r = lending(latency=3, step_bytes=5 * PAGE_BYTES[FA], max_inflight=2, whole_moves=whole)
    for task in range(1, 8):
        r.move(task, [(f"k{task}", FA, 2, 2 * GPP[FA] * task)])
    r.tick()
    assert r.copier.submits == ([(8, 4 * PAGE_BYTES[FA])] if whole else [(10, 5 * PAGE_BYTES[FA])])
    most = 0
    for _ in range(40):
        before = len(r.copier.submits)
        r.tick()
        assert len(r.copier.submits) - before <= 1  # one submission a step
        assert len(r.lender.pending) <= 2  # at most max_inflight in flight
        most = max(most, len(r.lender.pending))
    assert all(nbytes <= 5 * PAGE_BYTES[FA] for _c, nbytes in r.copier.submits) and most == 2
    assert sorted(f["task"] for f in r.ops("victim_landed")) == list(range(1, 8))
    assert all(f["ok"] for f in r.ops("victim_landed")) and len(r.copier.submits) == (
        4 if whole else 3
    )


def test_a_step_calls_the_manager_per_object_and_per_submission_never_per_page_and_stops_at_step_ms():
    r = lending()
    r.kvcm.calls.clear()
    r.move(1, [("aa", FA, 20, 0), ("bb", WIN, 3, 40)])  # 23 pages
    r.tick()
    assert (
        r.kvcm.calls.count("borrow") == 2
        and r.kvcm.calls.count("slot_ids") == 2
        and r.span_calls == 2
    )
    assert (
        len(r.copier.submits) == 1 and r.copier.submits[0][0] == 20 * 2 + 3
    )  # FA pages: two regions each
    r.tick()
    assert r.kvcm.calls.count("unhold") == 1 and r.ops("victim_landed")[0]["ok"]
    assert all(
        r.label(FA, s[0]) == ("aa", k)
        for k, s in enumerate(r.ops("victim_landed")[0]["objects"][0]["slots"])
    )
    q = lending(
        step_ms=0.0
    )  # past the step's time after the first move: the next one waits for the next step
    for task in (1, 2, 3):
        q.move(task, [(f"k{task}", FA, 1, 2 * task)])
    q.tick()
    assert len(q.copier.submits) == 1 and q.copier.submits[0][0] == 2 and len(q.lender.moves) == 2


@pytest.mark.parametrize("whole", [False, True])
def test_a_move_larger_than_a_step_and_one_whose_deadline_passed_in_the_queue(whole):
    """A move larger than the step's budget: a page a step by default, alone in its step with whole_moves -- never
    starved by its size; one still queued past its deadline (timeout_s after it came) is answered unread, and one
    queued past half of it is still copied (the directory's deadline already covers the queue)."""
    r = lending(step_bytes=PAGE_BYTES[FA], whole_moves=whole)
    r.move(1, [("big", FA, 3, 0)])
    r.move(2, [("late", FA, 1, 40)], timeout_s=1.0)
    r.move(3, [("half", FA, 1, 50)], timeout_s=2.0)
    r.tick()
    assert r.copier.submits == ([(6, 3 * PAGE_BYTES[FA])] if whole else [(2, PAGE_BYTES[FA])])
    r.t += 1.1
    r.tick(4)
    (late,) = [f for f in r.ops("victim_landed") if f["task"] == 2]
    assert not late["ok"] and "deadline passed" in late["error"]
    assert (
        r.lender.stats()["victim_move_expired_dropped"] == 1
        and r.lender.stats().get("copy_failed", 0) == 0
    )
    big, half = ([f for f in r.ops("victim_landed") if f["task"] == t][0] for t in (1, 3))
    assert big["ok"] and len(big["objects"][0]["slots"]) == 3 and half["ok"]
    assert len(r.copier.submits) == (2 if whole else 4)  # (big's pages, then half's; late's never)


def test_a_move_begun_whose_deadline_passes_stops_and_gives_every_slot_back():
    """A move begun -- its slots HELD, some of its chunks copied -- whose deadline passes: no more of it is copied,
    and once its copies in flight ran its slots go back and it answers ok false; not a copy failure."""
    r = lending(step_bytes=2 * PAGE_BYTES[FA], latency=1)
    r.move(1, [("slow", FA, 10, 0)], timeout_s=3.0)
    r.tick(2)  # two chunks of 2 pages submitted
    assert len(r.copier.submits) == 2 and r.kvcm.state[FA].count("held") == 10
    r.t += 3.5
    r.tick(3)
    (out,) = r.ops("victim_landed")
    assert not out["ok"] and "deadline passed" in out["error"]
    assert len(r.copier.submits) == 2  # nothing more of it went after its deadline
    st = r.lender.stats()
    assert st["victim_move_expired_dropped"] == 1 and st.get("copy_failed", 0) == 0
    assert not r.lender.lent and not r.lender.held and not r.lender.active
    assert r.kvcm.state[FA].count("held") == 0 and r.kvcm.state[FA].count("queued") == 0


def test_the_offer_carries_the_ranks_step_time_and_its_step_budget():
    """The directory sets a move's deadline by the lender's pace: every offer says the p90 of the interval between
    ticks (none before 8 of them) and step_bytes."""
    r = lending(p99_min=1, offer_max_s=0.0)
    r.tick()
    first = r.ops("lend_offer")[-1]
    assert first["step_s"] is None and first["step_bytes"] == vl.DEFAULTS["step_bytes"]
    for k in range(20):
        r.t += 2.0 if k % 10 == 9 else 0.8  # every tenth step a long one
        r.tick()
    offer = r.ops("lend_offer")[-1]
    assert offer["step_s"] == pytest.approx(0.8)  # the p90 of 20 intervals, 2 of them 2 s
    r.t += 2.0
    r.tick()
    for _ in range(3):
        r.t += 2.0
        r.tick()
    assert r.ops("lend_offer")[-1]["step_s"] == pytest.approx(2.0)


def test_a_12500_page_move_takes_a_step_budget_at_a_time_and_lands_only_after_its_last_chunk():
    """One 6,242-page move planned whole took 71 ms on the executor thread. A move's pages go at most
    step_bytes a step (256 MiB: 256 one-MiB FA pages); its slots stay HELD -- not lent, invisible to every reader --
    until its last chunk's copies ran; then it lands whole, one unhold."""
    r = lending(slots={FA: 13000, WIN: 32}, latency=1)
    r.move(1, [("huge", FA, 12500, 0)])
    budget = vl.DEFAULTS["step_bytes"]
    for _ in range(200):
        r.tick()
        if r.ops("victim_landed"):
            break
        assert (
            r.kvcm.state[FA].count("queued") == 0 and not r.lender.lent
        )  # nothing lent before the last chunk
    (landed,) = r.ops("victim_landed")
    assert landed["ok"] and len(landed["objects"][0]["slots"]) == 12500
    assert all(nbytes <= budget for _c, nbytes in r.copier.submits)
    assert len(r.copier.submits) == -(-12500 * PAGE_BYTES[FA] // budget)  # 49 steps of copies
    assert sum(nbytes for _c, nbytes in r.copier.submits) == 12500 * PAGE_BYTES[FA]
    assert r.kvcm.calls.count("unhold") == 1 and r.kvcm.state[FA].count("queued") == 12500
    assert all(
        r.label(FA, s[0]) == ("huge", k) for k, s in enumerate(landed["objects"][0]["slots"])
    )


def test_a_chunk_that_fails_halfway_gives_every_slot_back_and_lands_nothing():
    r = lending(step_bytes=3 * PAGE_BYTES[FA])
    r.move(1, [("aa", FA, 10, 0)])
    r.tick(2)  # two chunks of 3 pages submitted
    assert len(r.copier.submits) == 2 and not r.ops("victim_landed")
    r.copier.fail = "boom"  # the third chunk's copies fail
    r.tick(4)
    (out,) = r.ops("victim_landed")
    assert not out["ok"] and "boom" in out["error"] and r.lender.stats()["copy_failed"] == 1
    assert len(r.copier.submits) == 3  # nothing more of it was copied after the failure
    assert not r.lender.lent and not r.lender.held and not r.lender.active
    assert (
        r.kvcm.state[FA].count("held") == 0 and r.kvcm.state[FA].count("queued") == 0
    )  # every slot given back


def test_the_lenders_queue_has_a_bound_the_oldest_beyond_it_answered_unread():
    r = lending(max_moves=2, max_inflight=1, latency=5)
    for task in range(1, 6):
        r.move(task, [(f"k{task}", FA, 1, 2 * task)])
    r.tick()
    refused = sorted(f["task"] for f in r.ops("victim_landed") if not f["ok"])
    assert refused == [1, 2, 3] and r.lender.stats()["refused_backlog"] == 3


def test_copies_that_failed_give_their_slots_back_and_answer_ok_false():
    r = lending()
    r.copier.fail = "an injected copy failure"
    r.move(1, [("aa", FA, 2, 0)])
    r.tick(2)
    (failed,) = r.ops("victim_landed")
    assert (
        not failed["ok"]
        and "copies failed" in failed["error"]
        and not r.kvcm.tags
        and not r.lender.held
    )


def test_a_failure_turns_lending_off_and_gives_every_slot_back():
    r = lending(latency=3)
    r.move(1, [("aa", FA, 2, 0)])
    r.tick(5)
    r.move(2, [("bb", FA, 2, 8)])
    r.tick()  # move 2 in flight: its slots HELD
    landed = [s[2] for f in r.ops("victim_landed") for o in f["objects"] for s in o["slots"]]
    assert len(landed) == 2 and len(r.lender.held) == 2
    r.kvcm.fail = RuntimeError("an injected manager failure")
    r.tick()
    assert r.lender.state == "off" and "injected manager failure" in r.lender.failed
    (lost,) = r.ops("victim_lost")
    assert sorted(lost["tags"]) == sorted(landed)
    assert (
        not r.kvcm.tags and not r.lender.lent and not r.lender.held
    )  # released after the lender's stream
    calls = len(r.kvcm.calls)
    r.tick(3)
    assert len(r.kvcm.calls) == calls and r.lender.stats()["turned_off"] == 1


def test_a_kv_pool_overlapping_device_memory_the_rank_lends_otherwise_lends_nothing():
    """The device arena and victim pages come from disjoint HBM: a published KV pool span that overlaps the
    rank's device arena (CtxPool.device_spans) turns lending off before lend_source."""
    r = Rig()
    r.lender.exclude = lambda: [(1, 1)]  # FakeSource's span is [1, 3)
    r.lender.start(r.manager)
    assert (
        r.lender.state == "off"
        and "overlaps device memory" in r.lender.failed
        and not r.ops("lend_source")
    )
    ok = Rig()
    ok.lender.exclude = lambda: [(3, 10)]  # beside it
    ok.lender.start(ok.manager)
    assert ok.lender.state == "lending" and ok.ops("lend_source")
    assert ok.lender.source["spans"] == [
        [1, 2, 0]
    ]  # what the device arena's start checks its arena against


def test_a_source_that_failed_lends_nothing():
    r = Rig()
    r.lender.source_factory = lambda m, **kw: FakeSource(m, error="registration failed", **kw)
    r.lender.start(r.manager)
    assert r.lender.state == "off" and not r.sent and "source failed" in r.lender.failed


def test_a_lender_never_started_with_its_pool_lends_nothing_and_registers_nothing_while_serving():
    r = Rig()
    r.tick(3)
    assert (
        r.lender.state == "off"
        and "not started" in r.lender.failed
        and not r.sent
        and r.lender._source is None
    )


def test_the_switch_and_the_step_bytes_come_from_the_environment(monkeypatch):
    monkeypatch.delenv(vl.VICTIM_ENV, raising=False)
    monkeypatch.delenv(vl.STEP_MIB_ENV, raising=False)
    assert not vl.enabled() and vl.options_from_env() == {}
    monkeypatch.setenv(vl.VICTIM_ENV, "1")
    monkeypatch.setenv(vl.STEP_MIB_ENV, "64")
    assert vl.enabled() and vl.options_from_env() == {"step_bytes": 64 << 20}
    with pytest.raises(ValueError):
        Rig(no_such_option=1)


def test_the_context_pool_ticks_its_lender_each_iteration_and_its_link_routes_the_lenders_messages():
    """CtxPool.note_iteration: the GPU pools' readout, then the lender's tick -- also when the readout fails;
    DirectoryLink.pushed hands victim_move / victim_free to the lender, anything else to the link as before."""
    import ctx_fakes

    w = ctx_fakes.World()
    try:
        from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc

        r = Rig()
        w.pool.lender = r.lender
        w.directory.on_victim = r.lender.pushed
        w.pool.register()
        kc.start_victim_lender(
            r.manager
        )  # what PyExecutor calls once the layout is registered, before serving
        assert r.lender.state == "lending" and r.ops("lend_source")
        w.pool.note_iteration(r.manager, 0, 3)
        assert r.ops("lend_offer") and w.pool.counts["kv_readout_errors"] == 0
        assert w.pool.stats()["victim_lender"]["state"] == "lending"
        pushed = w.directory.counts["pushed"]
        w.directory.pushed({"op": "victim_free", "tags": [5]})
        w.directory.pushed({"op": "hello", "exports": {}})
        assert list(r.lender.frees) == [[5]] and w.directory.counts["pushed"] == pushed + 2
        r.manager._get_storage_statistics = lambda level: (_ for _ in ()).throw(
            RuntimeError("a readout failure")
        )
        steps = r.lender.steps
        w.pool.note_iteration(r.manager, 0, 3)
        assert w.pool.counts["kv_readout_errors"] == 1 and r.lender.steps == steps + 1
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the randomized directory world with the real lender


class RealLender:
    """test_kv_pool_directory_victims.Lender's face over the real VictimLender on a FakeKVCM: the world's reads see
    its slots' labels and generation words; its checks of the directory (I27: asks within the offer the directory had
    when it planned them, plus what it gave back since; never past the cap) are the fake's."""

    def __init__(self, p, peer="lend0", fa=64, win=32, p99=0.0):
        self.p, self.peer = p, peer
        self.gpp = {FA: p.d.fa_grains, WIN: p.d.win_grains}
        self.page_bytes = {g: n * GRAIN_BYTES for g, n in self.gpp.items()}
        self.kvcm = FakeKVCM({FA: fa, WIN: win}, self.page_bytes)
        self.total = {FA: fa, WIN: win}
        self.p99 = {g: int(p99 * n) for g, n in self.total.items()}
        for g, n in self.p99.items():
            self.kvcm.allocate(g, n)  # the rank's own in-flight work
        self.manager = FakeManager(self.kvcm)
        self.host = {}
        self.copier = FakeCopier(self.host, self.kvcm.labels, latency=1)
        self.landed_rows = {}
        self.violations = []
        self.offered, self.asked, self.given_back, self.offer_at = {}, {}, {}, 0
        self.tag_of = {}  # (group, slot, generation at landing) -> the tag it was lent under
        self.seen = 0
        assert (
            p.ask(
                {
                    "op": "hello",
                    "peer": peer,
                    "role": "ctx",
                    "machine": "m0",
                    "numa": 0,
                    "fingerprint": FP,
                }
            )[0]["status"]
            == "ok"
        )
        self.lender = vl.VictimLender(
            send=self._send,
            rank=0,
            groups=(FA, WIN),
            grains_per_page=self.gpp,
            page_bytes=self.page_bytes,
            copier=self.copier,
            stream=7,
            host_spans=self._spans,
            slot_regions=self.kvcm.regions,
            source=lambda m, **kw: FakeSource(m, **kw),
            clock=lambda: p.t,
            log=lambda m: None,
            p99_min=1,
            offer_min_s=0.0,
        )
        self.lender.start(self.manager)
        self.tick()
        assert self.lender.state == "lending" and peer in p.d.victims.lenders

    def _spans(self, runs):
        return host_spans(runs)

    def _send(self, op, **fields):
        if op == "lend_offer":
            self.offered = {int(g): n for g, n in fields["pages"].items()}
            self.asked, self.given_back = {}, {}
        elif op == "victim_landed" and fields.get("ok"):
            for o in fields["objects"]:
                self.landed_rows[o["key"]] = [(s[0], s[1]) for s in o["slots"]]
                for slot, gen, tag in o["slots"]:
                    self.tag_of[(self.kvcm.tags[tag][0], slot, gen)] = tag
        self.p.send({"op": op, "peer": self.peer, **fields})
        if op == "lend_offer":
            self.offer_at = len(self.p.box)  # the directory plans against this offer from here on

    def tick(self):
        self.lender.tick(self.manager, 0)

    @property
    def gen(self):
        return {
            (g, i): int(self.kvcm.words[g][i]) for g in self.total for i in range(self.total[g])
        }

    @property
    def data(self):
        out = {}
        for g in self.total:
            for i in range(self.total[g]):
                label = self.kvcm.labels.get(self.kvcm.regions(g, i)[0][0])
                if label is not None and (
                    label[0] == "reused" or self.kvcm.state[g][i] in ("held", "queued")
                ):
                    out[(g, i)] = label
        return out

    @property
    def lent(self):
        return self.kvcm.lent()

    def lent_pages(self, group):
        return sum(1 for g, _ in self.kvcm.tags.values() if g == group)

    def offer(self, fa=None, win=None):
        self.lender._offer_at = float("-inf")  # an offer at its next tick, whatever moved
        self.tick()

    def serve(self, refuse=False):
        """Route every victim_move / victim_free sent to this lender to it, then its ticks until each move landed (or
        was refused) and the directory's answers to those were routed too."""
        self.kvcm.refuse = refuse
        try:
            for _ in range(20):
                box, start = self.p.box[self.seen :], self.seen
                self.seen = len(self.p.box)
                freeing = set()
                for i, (dest, m, _) in enumerate(box, start):
                    if dest != self.peer or m.get("op") not in ("victim_move", "victim_free"):
                        continue
                    if m["op"] == "victim_free":
                        for t in m["tags"]:
                            if t in self.kvcm.tags:
                                g = self.kvcm.tags[t][0]
                                self.given_back[g] = self.given_back.get(g, 0) + 1
                                freeing.add(t)
                    else:
                        self._check_move(m, i, freeing)
                        for o in m["objects"]:
                            g = int(o["group"])
                            for k, page in enumerate(
                                split_pages(o["runs"], int(o["pages"]), self.gpp[g])
                            ):
                                self.host[self._spans(page)[0][0]] = (o["key"], k)
                    self.lender.pushed(m)
                self.tick()
                self.tick()
                if (
                    not self.lender.moves
                    and not self.lender.pending
                    and self.seen == len(self.p.box)
                ):
                    break
        finally:
            self.kvcm.refuse = False

    def _check_move(self, m, index, freeing):
        want = {}
        for o in m["objects"]:
            want[int(o["group"])] = want.get(int(o["group"]), 0) + int(o["pages"])
        for g, n in want.items():
            if index >= self.offer_at:  # planned against the latest offer
                self.asked[g] = self.asked.get(g, 0) + n
                if self.asked[g] > self.offered.get(g, 0) + self.given_back.get(g, 0):
                    self.violations.append(
                        f"I27: asked {self.asked[g]} pages of group {g}, offered "
                        f"{self.offered.get(g, 0)} (+{self.given_back.get(g, 0)} given back)"
                    )
            lent = sum(1 for t, (gg, _) in self.kvcm.tags.items() if gg == g and t not in freeing)
            if lent + n > self.total[g] - self.p99[g]:
                self.violations.append(
                    f"I27: {lent} + {n} pages of group {g} lent, cap {self.total[g] - self.p99[g]}"
                )

    def reclaim(self, n, only=None):
        tags = self.kvcm.revoke(n, only)
        self.tick()  # its next iteration reports them lost
        return tags


@pytest.mark.parametrize("seed", range(8))
def test_the_randomized_victim_world_with_the_real_lender(seed):
    w = dv.World(seed, lender=RealLender).run()
    c = w.p.d.counts
    assert (
        c.get("victim_units_in") and c.get("victim_units_lost") and c.get("victim_read_blocks")
    ), dict(c)
    s = w.lend.lender.stats()
    assert (
        s["state"] == "lending" and s["landed"] and s["revoked"] and s["submissions"] <= s["moves"]
    ), s


@pytest.mark.parametrize("seed", range(8))
def test_the_randomized_victim_world_with_the_real_lender_and_loads_held_open(seed):
    """I55's world unablated with the real lender: drops under readers wait for the last unread."""
    w = dv.World(seed, lender=RealLender, hold=dv.HOLD).run()
    c = w.p.d.counts
    assert w.held_reads and c.get("victim_drop_deferred") and c.get("victim_units_lost"), (
        w.held_reads,
        dict(c),
    )


@pytest.mark.parametrize("inv", sorted(kv.INVARIANTS))
def test_the_randomized_victim_world_with_the_real_lender_fails_with_each_invariant_ablated(inv):
    caught = 0
    for seed in range(8):
        try:
            dv.World(seed, ablate=(inv,), lender=RealLender, **dv.WORLD.get(inv, {})).run()
        except AssertionError:
            caught += 1
    assert caught == 8, f"{inv} ablated was caught on {caught} of 8 seeds"
