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
"""KV round trip core-to-handle call sequences around a chain with SWA endpoint and draft-context windows (CPU fakes).

A context chain holds three kinds of pages per block: the full-attention (FA) page, and, for the blocks of
the prompt endpoint's windows, a sliding-window (SWA) page and a draft (drafter context) page. At the
hand-off the context side releases only FA pages; the generation side returns them at decode end and the
context side installs them as most-recently-used pages under the recorded keys, and moves the chain's
windowed pages to the most-recently-used end with them.

What this file tests is the real ``KvRoundTripCtxCore`` / ``KvRoundTripGenCore`` driving a chain-away handle: which
handle calls the cores make on each path (release, return, a request waiting for the return, cancel on either side, PP
lagged release and ``touch``), that no land happens on a cancel, the handle's final state, that the FA bytes a
land installs are the ones the loopback copy wrote for that ordinal, and that the cores propagate the handle's
results (``landed_blocks``, ``land_refreshed_window_pages``, ``touch_window_pages``) into their stats.

What it does not test is the window guarantee itself. The KV round trip core never touches window pages; that logic is
the C++ ``ChainAwayHandle`` (``cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/chainAway.cpp``).
``WindowKv`` / ``WindowHandle`` model it here (``away`` unlinks FA pages only, ``land`` installs FA pages from
the destination slots and refreshes the windowed pages, ``touch`` refreshes without landing), so the window
assertions below hold by the fake's construction: they check that the cores' call sequence keeps the model's
windows consistent, not that the product does. The product window guarantee is covered by
``test_kv_round_trip_windows_gpu.py`` (real ``KVCacheManager``) and by
``cpp/tests/unit_tests/batch_manager/kvCacheManagerV2ChainAwayTest.cpp``.
"""

import hashlib
import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only

CtxState = F.records.CtxState
GenState = F.records.GenState
Answer = F.records.Answer

TPB = 32
N_BLOCKS = 6
N_PROMPT = TPB * N_BLOCKS - 5  # partial last block
SWA_WINDOW = 64  # tokens: blocks 3..5 of the endpoint
DRAFT_WINDOW = 40  # tokens: blocks 4..5 of the endpoint
PAGE_BYTES = 16
BASE_PAGE = 100  # generation page of block 0 (the fakes' tables are arange + 100)

FA, SWA, DRAFT = "fa", "swa", "draft"
WINDOWED = (SWA, DRAFT)


def _payload(chain: str, stage: int, pool: str, ordinal: int) -> bytes:
    """The bytes a prefill writes into one page: a function of the chain, stage, pool and block only."""
    return hashlib.blake2b(
        f"{chain}/{stage}/{pool}/{ordinal}".encode(), digest_size=PAGE_BYTES
    ).digest()


@dataclass
class Page:
    pid: int
    pool: str
    key: Tuple[str, int]
    payload: bytes


@dataclass
class Chain:
    name: str
    n_blocks: int
    n_tokens: int


def window_blocks(n_tokens: int, window: int, tpb: int = TPB) -> List[int]:
    """Block ordinals that hold the rows ``[n_tokens - window, n_tokens)``."""
    first = max(0, n_tokens - window) // tpb
    return list(range(first, -(-n_tokens // tpb)))


class WindowKv(F.FakeKv):
    """``FakeKv`` with FA, SWA and draft pages per chain block, keyed by chain (one radix path per chain)."""

    def __init__(self, *, stage: int = 0, swa_window=SWA_WINDOW, draft_window=DRAFT_WINDOW, **kw):
        super().__init__(**kw)
        self.stage = stage
        # A pool without a window (``None``) holds no page on this stage (only the last PP stage holds the
        # draft layers).
        self.windows = {pool: w for pool, w in ((SWA, swa_window), (DRAFT, draft_window)) if w}
        self.chains: Dict[str, Chain] = {}
        self.pages: Dict[Tuple[str, str, int], Page] = {}
        self.lru: List[int] = []  # page ids, least recently used first
        self.released: List[
            Tuple[str, int]
        ] = []  # (pool, page id) of every page that left the tree
        self.slot_store: Dict[int, bytes] = {}  # destination slot -> bytes a copy wrote into it
        self.gen_copy: Dict[
            Tuple[str, int], bytes
        ] = {}  # (chain, ordinal) -> FA bytes on the generation side
        self._pid = 0

    # ---- chain construction (the prefill and its commit) ----
    def _new_page(self, chain: str, pool: str, o: int, pid: Optional[int] = None) -> Page:
        if pid is None:
            self._pid += 1
            pid = self._pid
        page = Page(pid, pool, (chain, o), _payload(chain, self.stage, pool, o))
        self.pages[(chain, pool, o)] = page
        self.lru.append(pid)
        return page

    def prefill(self, chain: str, n_tokens: int) -> Chain:
        """Commit ``chain``: every missing FA page, and the endpoint windows' pages a prefill keeps.

        A block that already holds a page keeps it (the existing committed page wins), as a recompute after a
        dropped return does.
        """
        n_blocks = -(-n_tokens // self.tokens_per_block)
        c = self.chains.setdefault(chain, Chain(chain, n_blocks, n_tokens))
        for o in range(n_blocks):
            if (chain, FA, o) not in self.pages:
                self._new_page(chain, FA, o)
        for pool, window in self.windows.items():
            for o in window_blocks(n_tokens, window, self.tokens_per_block):
                if (chain, pool, o) not in self.pages:
                    self._new_page(chain, pool, o)
        return c

    def plan(self, kv_cache, tag):
        h = WindowHandle(self, kv_cache.chain, kv_cache.n_blocks, tag, kept_below=self.kept_below)
        self.handles[tag] = h
        return h

    # ---- views ----
    def window_snapshot(
        self, chain: str
    ) -> Dict[Tuple[str, int], Tuple[int, Tuple[str, int], bytes]]:
        return {
            (pool, o): (p.pid, p.key, p.payload)
            for (c, pool, o), p in self.pages.items()
            if c == chain and pool in WINDOWED
        }

    def window_pids(self, chain: str) -> List[int]:
        """Window page ids in the order ``land`` refreshes them (block order, SWA before draft)."""
        out = []
        for o in range(self.chains[chain].n_blocks):
            for pool in WINDOWED:
                page = self.pages.get((chain, pool, o))
                if page is not None:
                    out.append(page.pid)
        return out

    def fa_present(self, chain: str) -> List[int]:
        return [o for o in range(self.chains[chain].n_blocks) if (chain, FA, o) in self.pages]

    def lookup(self, chain: str) -> int:
        """Reusable tokens of ``chain``.

        The longest block prefix whose FA pages are present and whose windows ending there hold every page.
        """
        c = self.chains[chain]
        tpb = self.tokens_per_block
        m = 0
        while m < c.n_blocks and (chain, FA, m) in self.pages:
            m += 1
        for e in range(m, 0, -1):
            end = c.n_tokens if e == c.n_blocks else e * tpb
            if all(
                (chain, pool, o) in self.pages
                for pool, window in self.windows.items()
                for o in window_blocks(end, window, tpb)
            ):
                return end
        return 0

    def lru_rank(self, pid: int) -> int:
        return self.lru.index(pid)

    def refresh(self, pid: int) -> None:
        """Move a page to the most-recently-used end."""
        self.lru.remove(pid)
        self.lru.append(pid)


class WindowHandle(F.FakeHandle):
    """``FakeHandle`` over a ``WindowKv`` chain, with the page effects of ``ChainAwayHandle``."""

    def __init__(self, kv: WindowKv, chain: str, n: int, tag: int, kept_below: int = 0):
        super().__init__(kv, n, tag, kept_below=kept_below)
        self.chain = chain

    def _windowed_refresh(self) -> int:
        moved = 0
        for pid in self.kv.window_pids(self.chain):
            self.kv.refresh(pid)
            moved += 1
        return moved

    def away(self, min_ordinal, end_ordinal, reserve, relax):
        res = super().away(min_ordinal, end_ordinal, reserve, relax)
        kv = self.kv
        for o in sorted(self.away_set):
            page = kv.pages.pop((self.chain, FA, o), None)
            # A block without its FA page is never releasable (``kept_missing_blocks``).
            assert page is not None, f"away of block {o} whose FA page is missing"
            kv.lru.remove(page.pid)
            kv.released.append((FA, page.pid))
        return res

    def land(self, dest, copy_stream, lbv, reserve):
        slot_of = dict(zip(dest.ordinals, dest.slots))
        before = set(self.away_set)
        res = super().land(dest, copy_stream, lbv, reserve)
        kv = self.kv
        landed = sorted(before - self.away_set)
        for o in landed:
            slot = slot_of[o]
            data = kv.slot_store.pop(slot, None)
            assert data is not None, f"block {o} landed from slot {slot} that no copy wrote"
            page = Page(slot, FA, (self.chain, o), bytes(data))
            kv.pages[(self.chain, FA, o)] = page
            kv.lru.append(page.pid)
        res["refreshed_pages"] = self._windowed_refresh() if landed else 0
        return res

    def touch(self, from_ordinal, end_ordinal):
        res = super().touch(from_ordinal, end_ordinal)
        if self.state == 4:
            return res
        kv = self.kv
        end = self.n if end_ordinal < 0 else min(end_ordinal, self.n)
        for o in range(max(from_ordinal, 0), end):
            page = kv.pages.get((self.chain, FA, o))
            if page is not None:
                kv.refresh(page.pid)
        res["refreshed_pages"] = self._windowed_refresh()
        return res


# ---------------------------------------------------------------------------------------------- harness


def _pair(monkeypatch, n_ctx=1, n_gen=1, pp=False, loopback_kwargs=None, kv_kwargs=None, **config):
    """``F.make_pair`` with a ``WindowKv`` per context stage.

    The loopback copy writes the generation side's FA bytes into the destination slots.
    """
    holder = {}

    def copy_fn(rid, ctx_rank, gen_rank, view, dest):
        kv = holder["p"].kv[ctx_rank]
        chain = holder["chain_of"][rid]
        for o, slot in zip(dest.ordinals, dest.slots):
            kv.slot_store[slot] = kv.gen_copy[(chain, int(o))]

    stage_of = iter(range(n_ctx))

    def window_kv(**kw):
        stage = next(stage_of)
        if pp and stage != n_ctx - 1:
            kw.setdefault("draft_window", None)  # the drafter's layers live on the last stage only
        return WindowKv(stage=stage, **kw)

    monkeypatch.setattr(F, "FakeKv", window_kv)
    lk = dict(loopback_kwargs or {})
    lk.setdefault("copy_fn", copy_fn)
    p = F.make_pair(
        n_ctx=n_ctx,
        n_gen=n_gen,
        pp=pp,
        loopback_kwargs=lk,
        kv_kwargs=kv_kwargs,
        config_kwargs=config,
    )
    holder["p"] = p
    holder["chain_of"] = {}
    p.chain_of = holder["chain_of"]
    return p


def _hand_off(p, rid, chain, n_tokens=N_PROMPT, verified=True, release=True):
    """Prefill, plan, send and release ``chain`` on every stage.

    After the send the generation side holds the FA bytes. Returns the generation caches and, per stage, the
    window snapshot.
    """
    n_blocks = -(-n_tokens // TPB)
    table = np.arange(n_blocks, dtype=np.int64) + BASE_PAGE
    p.chain_of[rid] = chain
    snaps = []
    for c, kv in zip(p.ctx, p.kv):
        kv.prefill(chain, n_tokens)
        for o in range(n_blocks):
            kv.gen_copy[(chain, o)] = kv.pages[(chain, FA, o)].payload
        snaps.append(kv.window_snapshot(chain))
        c.ctx_plan(
            rid,
            SimpleNamespace(n_blocks=n_blocks, closed=False, chain=chain),
            n_tokens,
            gen_instance="gen",
        )
        c.ctx_snapshot(rid, {g: F.gen_peer(g, table) for g in range(len(p.gen))})
    caches = []
    for g in p.gen:
        g.gen_track(rid, [F.ctx_peer(r) for r in range(len(p.ctx))], n_tokens, table)
        g.gen_mark_verified(rid, verified)
        caches.append(F.kv_cache(n_blocks))
    if release:
        for c in p.ctx:
            c.ctx_release(rid)
    return caches, snaps


def _lagged_round(p):
    if len(p.ctx) < 2:
        return
    leader = p.ctx[0]
    for f in p.ctx[1:]:
        leader.pp_accept_report(f.pp_rank, f.pp_report())
    decision = leader.pp_decision()
    for f in p.ctx[1:]:
        f.pp_apply(decision)


def _assert_windows_intact(kv: WindowKv, chain: str, snap) -> None:
    """The model's window pages of ``chain`` are the ones the prefill committed (same ids, keys and bytes).

    Holds by the fake's construction whatever the cores do; kept as a consistency check of the model.
    """
    assert kv.window_snapshot(chain) == snap


def _assert_full_hit(kv: WindowKv, chain: str, n_tokens=N_PROMPT) -> None:
    """Every FA page is back with the bytes the prefill wrote, under its own key, and the chain hits whole."""
    c = kv.chains[chain]
    for o in range(c.n_blocks):
        page = kv.pages[(chain, FA, o)]
        assert page.key == (chain, o)
        assert page.payload == _payload(chain, kv.stage, FA, o), o
    assert kv.lookup(chain) == n_tokens


def _assert_windows_most_recent(kv: WindowKv, chain: str) -> None:
    """The window pages sit at the most-recently-used end, after the landed FA pages, in land order."""
    pids = kv.window_pids(chain)
    assert kv.lru[-len(pids) :] == pids
    fa_ids = [kv.pages[(chain, FA, o)].pid for o in kv.fa_present(chain)]
    assert max(kv.lru_rank(i) for i in fa_ids) < min(kv.lru_rank(i) for i in pids)


def _neighbour(kv: WindowKv) -> List[int]:
    """Another chain committed before the hand-off: its pages are older than the round trip's."""
    kv.prefill("neighbour", 4 * TPB)
    return [p.pid for (c, _, _), p in kv.pages.items() if c == "neighbour"]


# ------------------------------------------------------------------------------------------------ tests


def test_window_blocks_and_lookup_model():
    """The fake's windows: SWA covers blocks 3..5, draft 4..5; a chain without them hits nothing."""
    assert window_blocks(N_PROMPT, SWA_WINDOW) == [3, 4, 5]
    assert window_blocks(N_PROMPT, DRAFT_WINDOW) == [4, 5]
    kv = WindowKv()
    kv.prefill("c", N_PROMPT)
    assert kv.lookup("c") == N_PROMPT
    del kv.pages[("c", DRAFT, 5)]
    assert kv.lookup("c") == 0  # the drafter's window at the endpoint is incomplete
    kv.prefill("c", N_PROMPT)
    del kv.pages[("c", SWA, 3)]
    assert kv.lookup("c") == 0


@pytest.mark.parametrize("shared_prefix", [0, 2])
def test_round_trip_keeps_the_windows_and_hits_the_whole_prefix(monkeypatch, shared_prefix):
    """Normal return; with ``shared_prefix`` blocks held by another chain, those keep their FA pages too."""
    p = _pair(monkeypatch)
    ctx, gen, kv = p.ctx[0], p.gen[0], p.kv[0]
    kv.kept_below = shared_prefix
    old = _neighbour(kv)
    (cache,), (snap,) = _hand_off(p, 7, "conv")
    rec = ctx.ledger.get(7)
    assert rec.state is CtxState.AWAY
    assert list(rec.away_ordinals) == list(range(shared_prefix, N_BLOCKS))
    # Away: only FA pages left; the windows are untouched and the chain does not hit.
    assert kv.fa_present("conv") == list(range(shared_prefix))
    assert len(kv.released) == N_BLOCKS - shared_prefix  # the core released only the unshared range
    _assert_windows_intact(kv, "conv", snap)
    assert kv.lookup("conv") == 0
    # The return.
    assert gen.gen_free(7, cache, "finished") is True
    p.lb.pump()
    ctx.ctx_step()
    assert ctx.ledger.get(7) is None and ctx.stats["returns_landed"] == 1
    assert ctx.stats["landed_blocks"] == N_BLOCKS - shared_prefix
    assert ctx.stats["land_refreshed_window_pages"] == len(snap)
    assert kv.handles[rec.tag].state == 2
    assert gen.gen_step() == [7] and cache.closed
    _assert_windows_intact(kv, "conv", snap)
    _assert_full_hit(kv, "conv")
    _assert_windows_most_recent(kv, "conv")
    # The neighbour's pages are older than every page of the returned chain: it is evicted first.
    assert max(kv.lru_rank(i) for i in old) < min(
        kv.lru_rank(kv.pages[("conv", FA, o)].pid) for o in range(shared_prefix, N_BLOCKS)
    )
    assert kv.slot_store == {}  # every written slot was landed


def test_repeated_round_trips_of_one_chain_keep_the_same_window_pages(monkeypatch):
    """The same conversation handed off and returned ten times: one set of window pages throughout."""
    p = _pair(monkeypatch)
    ctx, gen, kv = p.ctx[0], p.gen[0], p.kv[0]
    first = None
    for turn in range(10):
        rid = 100 + turn
        (cache,), (snap,) = _hand_off(p, rid, "conv")
        first = snap if first is None else first
        assert snap == first
        gen.gen_free(rid, cache, "finished")
        p.lb.pump()
        ctx.ctx_step()
        assert gen.gen_step() == [rid]
        _assert_windows_intact(kv, "conv", first)
        _assert_full_hit(kv, "conv")
        _assert_windows_most_recent(kv, "conv")
    assert ctx.stats["returns_landed"] == 10
    assert ctx.stats["land_refreshed_window_pages"] == 10 * len(first)
    assert len(kv.released) == 10 * N_BLOCKS
    assert kv.reserve.granted == 0


def _gen_abort(p):
    """GEN side: the return's deadline passes with the copy in flight; the GEN aborts it."""
    ctx, gen = p.ctx[0], p.gen[0]
    p.clock.t += p.cfg.gen_deadline_ms / 1e3 + 0.1
    assert gen.gen_step() == []
    assert gen.ledger.get(7).state is GenState.ABORT_SENT
    ctx.ctx_step()  # ABORT -> transport abort
    p.lb.finish_copies()
    for _ in range(3):
        p.lb.pump()
        ctx.ctx_step()
    return "dropped_aborted"


def _gen_drop(p):
    """GEN side: the request ends with a reason that returns nothing (a timeout): DROP, FENCED.

    Not a cancel during a return: no return starts.
    """
    return "gen_drop"


def _ctx_copy_failed(p):
    """CTX side: the return's copy fails (a copy error, not a cancel); the core drops the record at once."""
    return "dropped_copy_failed"


def _ctx_reset(p):
    """CTX side: the context core resets while the return's copy is in flight."""
    ctx = p.ctx[0]
    ctx.reset()
    p.lb.finish_copies()
    ctx.ctx_step()
    return None


# variant -> (loopback kwargs, GEN end reason, cancel step, record state right before the cancel step:
# RETURNING for the two genuine cancels during a return, None once the record is gone)
_CANCELS = {
    "gen_abort": (dict(defer_copies=True), "finished", _gen_abort, CtxState.RETURNING),
    "gen_drop": ({}, "timeout", _gen_drop, CtxState.AWAY),
    "ctx_copy_failed": (dict(fail_copy_every=1), "finished", _ctx_copy_failed, None),
    "ctx_reset": (dict(defer_copies=True), "finished", _ctx_reset, CtxState.RETURNING),
}


@pytest.mark.parametrize("variant", sorted(_CANCELS))
def test_cancel_during_return_lands_nothing_and_a_recomputed_chain_round_trips(
    monkeypatch, variant
):
    """A return cancelled on either side (or a GEN drop, or a failed copy) lands nothing.

    The core abandons the handle without a land or a touch (no page is refreshed, no stat is booked as
    landed), and after the next turn recomputes the chain a new hand-off of it returns normally.
    """
    loopback, reason, cancel, state_before = _CANCELS[variant]
    p = _pair(monkeypatch, loopback_kwargs=loopback)
    ctx, gen, kv = p.ctx[0], p.gen[0], p.kv[0]
    (cache,), (snap,) = _hand_off(p, 7, "conv")
    tag = ctx.ledger.get(7).tag
    lru_before = list(kv.lru)
    gen.gen_free(7, cache, reason)
    p.lb.pump()
    ctx.ctx_step()
    rec = ctx.ledger.get(7)
    assert (rec.state if rec is not None else None) is state_before, rec
    stat = cancel(p)
    for _ in range(3):
        p.lb.pump()
        ctx.ctx_step()
        gen.gen_step()
    assert ctx.ledger.get(7) is None
    if stat is not None:
        assert ctx.stats[stat] == 1
    assert ctx.stats["returns_dropped"] == 1 and ctx.stats["returns_landed"] == 0
    assert kv.handles[tag].state == 3  # abandoned
    assert cache.closed
    assert kv.fa_present("conv") == []
    _assert_windows_intact(kv, "conv", snap)
    assert kv.lru == lru_before  # nothing landed, so nothing was refreshed
    assert kv.lookup("conv") == 0
    assert kv.reserve.granted == 0
    # The next turn recomputes the chain and hands it off again; with a healthy transport its return lands.
    p.lb._fail_copy_every = 0
    p.lb._defer_copies = False
    (cache,), (snap2,) = _hand_off(p, 8, "conv")
    assert snap2 == snap
    rec = ctx.ledger.get(8)
    assert rec.state is CtxState.AWAY and list(rec.away_ordinals) == list(range(N_BLOCKS))
    gen.gen_free(8, cache, "finished")
    p.lb.pump()
    ctx.ctx_step()
    assert ctx.ledger.get(8) is None and ctx.stats["returns_landed"] == 1
    assert ctx.stats["landed_blocks"] == N_BLOCKS
    assert ctx.stats["land_refreshed_window_pages"] == len(snap)
    assert 8 in gen.gen_step()
    _assert_full_hit(kv, "conv")
    _assert_windows_most_recent(kv, "conv")


def _waiting_rig(monkeypatch, virtual_blocks, **pair_kw):
    """A handed-off chain and a waiting request whose match reaches ``virtual_blocks`` blocks of it.

    Returns the pair, the window snapshot, the generation cache, the record, the handle, the list each
    handle land result is appended to, the request and its probe.
    """
    p = _pair(monkeypatch, hold_iters=4, return_hold_gain_tokens=TPB, **pair_kw)
    ctx, kv = p.ctx[0], p.kv[0]
    (cache,), (snap,) = _hand_off(p, 7, "conv")
    rec = ctx.ledger.get(7)
    handle = kv.handles[rec.tag]
    lands = []
    land = handle.land

    def recording_land(*args):
        res = land(*args)
        lands.append(dict(res))
        return res

    handle.land = recording_land
    end = N_PROMPT if virtual_blocks == N_BLOCKS else virtual_blocks * TPB

    def probe(req):
        away = sorted(o for o in handle.away_set if o * TPB < end)
        real = away[0] * TPB if away else end
        return (real, end, away[0] if away else -1, rec.tag)

    req = SimpleNamespace(py_request_id=100)
    return p, snap, cache, rec, handle, lands, req, probe


def test_a_sibling_meeting_the_chain_while_its_owner_decodes_is_a_miss(monkeypatch):
    """A sibling sharing the first four blocks while the owner still decodes is a miss.

    Nothing can bring those blocks back before the owner's return, so the sibling is not held. The return
    then lands the whole chain and refreshes the (model's) window pages.
    """
    p, snap, cache, rec, handle, lands, req, probe = _waiting_rig(monkeypatch, 4)
    ctx, gen, kv = p.ctx[0], p.gen[0], p.kv[0]
    assert ctx.admission([req], probe) == set()
    assert ctx.stats["holds_return"] == 0 and ctx.stats["away_miss_tokens"] == 4 * TPB
    assert rec.state is CtxState.AWAY and not lands
    gen.gen_free(7, cache, "finished")
    p.lb.pump()
    ctx.ctx_step()
    assert ctx.ledger.get(7) is None and ctx.stats["returns_landed"] == 1
    assert len(lands) == 1 and lands[0]["landed"] == N_BLOCKS
    assert ctx.stats["land_refreshed_window_pages"] == lands[0]["refreshed_pages"] == len(snap)
    assert gen.gen_step() == [7] and cache.closed
    _assert_windows_intact(kv, "conv", snap)
    _assert_full_hit(kv, "conv")
    _assert_windows_most_recent(kv, "conv")
    assert kv.slot_store == {}


def test_a_sibling_meeting_the_chain_while_it_returns_waits_and_hits_what_landed(monkeypatch):
    """Once the return is under way, a sibling that gains enough waits for it.

    The gain is at least ``return_hold_gain_tokens``; after the land the sibling matches the landed blocks.
    """
    p, snap, cache, rec, handle, lands, req, probe = _waiting_rig(
        monkeypatch, 4, loopback_kwargs=dict(defer_copies=True)
    )
    ctx, gen, kv = p.ctx[0], p.gen[0], p.kv[0]
    gen.gen_free(7, cache, "finished")
    p.lb.pump()
    assert rec.state is CtxState.RETURNING
    assert ctx.admission([req], probe) == {100}
    assert ctx.stats["holds_return"] == 1 and ctx._holds[100].kind == "return"
    p.lb.finish_copies()
    p.lb.pump()
    ctx.ctx_step()
    assert ctx.ledger.get(7) is None and len(lands) == 1 and lands[0]["landed"] == N_BLOCKS
    # The hold ends with its record; the next pass admits the request with the whole range present.
    assert ctx.admission([req], probe) == set()
    assert ctx.admission([req], probe) == set()
    assert probe(req)[2] == -1 and ctx.stats["away_miss_tokens"] == 0
    assert gen.gen_step() == [7] and cache.closed
    _assert_windows_intact(kv, "conv", snap)
    _assert_full_hit(kv, "conv")


def test_a_sibling_missed_while_away_is_held_once_the_return_gets_under_way(monkeypatch):
    """A sibling probed while the owner decodes is a miss, and it is still waiting when the return starts.

    The return starts without a new release, so the away epoch stays the same. The miss's memo must not
    outlive the chain being away: the next pass probes the sibling again and holds it for the return.
    """
    p, snap, cache, rec, handle, lands, req, probe = _waiting_rig(
        monkeypatch, 4, loopback_kwargs=dict(defer_copies=True)
    )
    ctx, gen, kv = p.ctx[0], p.gen[0], p.kv[0]
    epoch = ctx.ledger.away_epoch
    assert ctx.admission([req], probe) == set()
    assert ctx.admission([req], probe) == set()
    assert ctx.stats["probes"] == 1 and ctx.stats["holds_return"] == 0
    gen.gen_free(7, cache, "finished")
    p.lb.pump()
    assert rec.state is CtxState.RETURNING and ctx.ledger.away_epoch == epoch
    assert ctx.admission([req], probe) == {100}
    assert ctx.stats["probes"] == 2 and ctx.stats["holds_return"] == 1
    p.lb.finish_copies()
    p.lb.pump()
    ctx.ctx_step()
    assert ctx.ledger.get(7) is None and len(lands) == 1 and lands[0]["landed"] == N_BLOCKS
    assert ctx.admission([req], probe) == set()
    assert probe(req)[2] == -1
    assert gen.gen_step() == [7] and cache.closed
    _assert_windows_intact(kv, "conv", snap)
    _assert_full_hit(kv, "conv")


def test_next_turn_waits_for_the_return_and_lands_the_whole_chain(monkeypatch):
    """The conversation's next turn reaches the whole away chain while the GEN decodes.

    It is held until the return lands the whole chain, and then hits whole with the returned FA bytes.
    """
    p, snap, cache, rec, handle, lands, req, probe = _waiting_rig(monkeypatch, N_BLOCKS)
    ctx, gen, kv = p.ctx[0], p.gen[0], p.kv[0]
    assert ctx.admission([req], probe) == {100}
    assert ctx.stats["holds_return"] == 1 and rec.state is CtxState.AWAY and not lands
    assert ctx.admission([req], probe) == {100}  # still held while the owner decodes
    gen.gen_free(7, cache, "finished")
    p.lb.pump()
    ctx.ctx_step()
    assert ctx.ledger.get(7) is None and ctx.stats["returns_landed"] == 1
    assert len(lands) == 1 and lands[0]["landed"] == N_BLOCKS and handle.state == 2
    assert ctx.admission([req], probe) == set()
    assert ctx.stats["holds_ended"] == 1 and ctx.stats["away_miss_tokens"] == 0
    assert gen.gen_step() == [7] and cache.closed
    _assert_windows_intact(kv, "conv", snap)
    _assert_full_hit(kv, "conv")
    _assert_windows_most_recent(kv, "conv")
    assert kv.slot_store == {} and kv.reserve.granted == 0


def test_pp4_round_trip_keeps_every_stage_window(monkeypatch):
    """PP4: every stage lands its own part through the lagged rounds; only the last stage holds draft pages.

    The land order across stages is not checked here.
    """
    p = _pair(monkeypatch, n_ctx=4, n_gen=4, pp=True)
    caches, snaps = _hand_off(p, 7, "conv")
    leader, followers = p.ctx[0], p.ctx[1:]
    _lagged_round(p)
    for c, kv, snap in zip(p.ctx, p.kv, snaps):
        assert c.ledger.get(7).state is CtxState.AWAY, c.pp_rank
        assert kv.fa_present("conv") == []
        _assert_windows_intact(kv, "conv", snap)
    for g, cache in zip(p.gen, caches):
        g.gen_free(7, cache, "finished")
    for _ in range(4):
        p.lb.pump()
        for c in p.ctx:
            c.ctx_step()
        _lagged_round(p)
    assert all(c.ledger.get(7) is None for c in p.ctx)
    assert leader.stats["returns_landed"] == 1
    assert all(f.stats["returns_landed"] == 1 for f in followers)
    for g in p.gen:
        g.gen_step()
    assert all(c.closed for c in caches)
    for c, kv, snap in zip(p.ctx, p.kv, snaps):
        _assert_windows_intact(kv, "conv", snap)
        _assert_full_hit(kv, "conv")
        _assert_windows_most_recent(kv, "conv")
        assert c.stats["land_refreshed_window_pages"] == len(snap)


def test_pp_follower_that_kept_its_copy_touches_its_windows_at_the_first_rank_land(monkeypatch):
    """PP2, READY before the follower's release: the follower touches the chain it kept.

    The follower keeps its copy (nothing away) and, with ``touch``, ages its FA and window pages from the
    first rank's land.
    """
    p = _pair(monkeypatch, n_ctx=2, n_gen=1, pp=True, keep_away_tail=("touch",))
    (cache,), snaps = _hand_off(p, 7, "conv")
    leader, follower = p.ctx
    fkv = p.kv[1]
    other = _neighbour(fkv)  # committed after the hand-off: younger than the chain until the touch
    p.gen[0].gen_free(7, cache, "finished")
    p.lb.pump()
    follower.ctx_step()
    leader.ctx_step()
    follower.pp_apply(leader.pp_decision())
    leader.pp_accept_report(1, follower.pp_report())
    leader.ctx_step()
    assert leader.ledger.get(7) is None and leader.stats["returns_landed"] == 1
    assert follower.stats["cancelled_ready_before_release"] == 1
    assert fkv.fa_present("conv") == list(range(N_BLOCKS))  # never away on this stage
    assert max(fkv.lru_rank(i) for i in fkv.window_pids("conv")) < min(
        fkv.lru_rank(i) for i in other
    )
    follower.pp_apply(leader.pp_decision())
    assert follower.stats["touch_applied"] == 1
    assert follower.stats["touch_window_pages"] == len(snaps[1])
    _assert_windows_intact(fkv, "conv", snaps[1])
    _assert_full_hit(fkv, "conv")
    _assert_windows_most_recent(fkv, "conv")
    assert min(fkv.lru_rank(i) for i in fkv.window_pids("conv")) > max(
        fkv.lru_rank(i) for i in other
    )
    for kv, snap in zip(p.kv, snaps):
        _assert_windows_intact(kv, "conv", snap)
        _assert_full_hit(kv, "conv")


def test_sibling_filled_block_return_lands_the_rest_and_keeps_the_windows(monkeypatch):
    """A sibling commit fills one away block; the return lands the others.

    The sibling's page wins its block; the windows are refreshed with the landed pages, never released.
    """
    p = _pair(monkeypatch)
    ctx, gen, kv = p.ctx[0], p.gen[0], p.kv[0]
    (cache,), (snap,) = _hand_off(p, 7, "conv")
    handle = kv.handles[ctx.ledger.get(7).tag]
    # The sibling's commit: block 2 gets a page again and is no longer marked.
    handle.away_set.discard(2)
    kv._new_page("conv", FA, 2)
    gen.gen_free(7, cache, "finished")
    p.lb.pump()
    ctx.ctx_step()
    assert ctx.ledger.get(7) is None
    assert ctx.stats["landed_blocks"] == N_BLOCKS - 1
    assert gen.gen_step() == [7]
    _assert_windows_intact(kv, "conv", snap)
    assert kv.fa_present("conv") == list(range(N_BLOCKS))
    assert kv.lookup("conv") == N_PROMPT
    _assert_windows_most_recent(kv, "conv")
