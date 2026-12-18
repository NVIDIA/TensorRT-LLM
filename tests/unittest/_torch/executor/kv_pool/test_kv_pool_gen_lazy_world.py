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
"""pull_lazy end to end on a generation machine (TRTLLM_KV_POOL_GEN_WRITEBACK=pull_lazy): the real GenPool, the real
Directory in pull_lazy (lazy_low 0: a rank is short only by what its admissions needed), the generation machine's
mover pulling the ranks' device pages through a FakeGenSource with the real Mover's checks, and a KV cache manager per
rank with a full-attention and a window pool group (GenWorld). A finished chain stays held as the one copy until an
admission is refused; then the rank's room report has the directory pull its oldest held chains whole, they land,
the rank releases them and the admission goes in -- it waited, never dropped. (Its need stays a while, halving
every 10 s: once the admission took the room, the rank is short again and its next oldest chains follow.)

- A busy rank whose window group binds (its full-attention group has plenty free) triggers the pulls through its
  window need; reporting the full-attention group only deadlocks, and the test sees it.
- Held pages go only once landed: releasing them at gen_end, or when the rank is short before the pull landed, frees
  pages the pool still needs (early frees, failed landings); not reporting the need never raises the watermark (the
  admission never goes in). Each ablation fails.
- A next turn reading a held chain (gen_reads) holds its read count: the chain's pull may land meanwhile, its pages
  stay until the read is done (I16)."""

__extra_import_path__ = ["."]

import pytest

xxhash = pytest.importorskip("xxhash")
from gen_fakes import GEN_MACHINE, GenWorld, chain_of, gs, kd  # noqa: E402

pytestmark = pytest.mark.cpu_only

if "pull_lazy" not in getattr(
    kd, "GEN_WRITEBACKS", ()
):  # the directory's side is on its own branch until merged
    pytest.skip("the directory has no pull_lazy write-back yet", allow_module_level=True)


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        kw.setdefault("lazy_low", 0.0)  # short only by what admissions needed: the need path alone
        w = GenWorld(writeback="pull_lazy", **kw)
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def held_chains(w, rids, blocks: int = 4, rank: int = 0, steps: int = 3):
    """Requests handed off, received and decoded a few steps, then ended (`take`): held, the one copy each."""
    reqs = [w.request(rid, blocks, rank=rank, max_new=8) for rid in rids]
    for req in reqs:
        w.receive(req, rank)
    w.step(steps)
    for req in reqs:
        assert not w.terminate(req, rank)
    w.step(2)
    return reqs


def admitted(w, rid: int, blocks: int, steps: int = 200, rank: int = 0):
    """The scheduler asks every step (GenWorld.admit: refused admissions report their need) until it goes in."""
    for i in range(steps):
        req = w.admit(rid, blocks, rank=rank, max_new=8)
        if req is not None:
            return req, i
        w.step()
    raise AssertionError(
        f"request {rid} was not admitted in {steps} steps (rooms {w.rooms(rank)[-2:]})"
    )


def pulled(w):
    return w.movers[GEN_MACHINE].pulls


def chains(w):
    """The requests whose chains were pulled, in the order of their first pull."""
    out = []
    for order in pulled(w):
        if int(order["rid"]) not in out:
            out.append(int(order["rid"]))
    return out


def landings(w):
    return [r for r in w.movers[GEN_MACHINE].results if r.get("pull")]


# ---------------------------------------------------------------------------------------------------------------
# the window group binds


def test_a_busy_rank_whose_window_group_binds_has_its_oldest_chains_pulled_with_plenty_of_free_fa(
    world,
):
    w = world(slots=64, win_slots=6, win_pages=2)
    held_chains(
        w, (1, 2, 3)
    )  # 3 x 2 window pages: the window group is full, 49 of 64 FA pages free
    w.step(int(1.2 / 0.05))
    assert not pulled(w)  # nobody needs the room: held, nothing pulled
    req, waited = admitted(w, 4, 4)
    assert waited > 0 and chains(w) == [
        1,
        2,
    ]  # the two oldest, whole: enough for the window group's high mark
    assert 3 in w.kvms[0].kv_cache_map  # the newest stays held
    w.step(int(2.0 / 0.05))
    rooms = w.rooms()
    assert all(
        r["free_pages"] >= r["need_pages"] for r in rooms
    )  # the full-attention group was never short
    assert any(r["win_free_pages"] < r["win_need_pages"] for r in rooms)  # the window group was
    assert w.d.counts.get("lazy_pull_binding_win", 0) >= 2 and not w.d.counts.get(
        "lazy_pull_binding_fa"
    )
    assert chains(w)[:2] == [
        1,
        2,
    ]  # oldest first (the newest follows once the admission took the room)
    assert landings(w) and all(r["ok"] and r["pull"] == "read" for r in landings(w))
    assert not w.kvms[0].early  # nothing was freed while the pool needed it
    counts = w.pool.counts
    assert counts["lazy_admission_held_steps"] >= waited and counts["room_short_window_only"] >= 1
    assert counts["lazy_admission_waits"] == 1


def test_reporting_the_full_attention_group_alone_deadlocks_the_window_bound_rank(
    world, monkeypatch
):
    """The ablation the protocol has the window rows against: a room without them never shows the shortness."""
    rows = gs.Room.rows

    def fa_only(self, now, stats, held):
        out = rows(self, now, stats, held)
        out["win"] = (0, 0, 0, 0)
        return out

    monkeypatch.setattr(gs.Room, "rows", fa_only)
    w = world(slots=64, win_slots=6, win_pages=2)
    held_chains(w, (1, 2, 3))
    with pytest.raises(AssertionError, match="was not admitted"):
        admitted(w, 4, 4, steps=150)
    assert not pulled(w)


# ---------------------------------------------------------------------------------------------------------------
# the full-attention group binds: held pages go only once landed


def fa_bound(world, **kw):
    w = world(slots=20, win_slots=64, win_pages=2, **kw)
    held_chains(w, (1, 2, 3))  # 15 of 20 FA pages held by finished chains
    return w


def test_a_rank_short_of_full_attention_pages_waits_for_its_oldest_chain_to_land_and_frees_nothing_early(
    world,
):
    w = fa_bound(world)
    req, waited = admitted(w, 4, 7)  # 8 pages wanted, 5 free
    assert waited > 0 and chains(w) == [1]  # one chain whole covers the need's high mark
    assert 1 not in w.kvms[0].kv_cache_map and {2, 3} <= set(w.kvms[0].kv_cache_map)
    w.step(int(2.0 / 0.05))
    assert w.d.counts.get("lazy_pull_binding_fa", 0) >= 1 and chains(w)[0] == 1
    assert all(r["ok"] for r in landings(w)) and not w.kvms[0].early
    assert (
        "landed_ok_blocks" not in w.pool.counts
    )  # (its own tasks: none in pull_lazy, every landing a pull's)


def release_at_gen_end(monkeypatch):
    end = gs.GenPool._send_end

    def ablated(self, st, now):
        end(self, st, now)
        with self._lock:
            if st.state == "held":
                st.blocks_state[:] = gs.DONE
                self._settle_locked(st)

    monkeypatch.setattr(gs.GenPool, "_send_end", ablated)


def release_when_short(monkeypatch):
    """A rank that frees its oldest held chain itself once it needs the room (an unmanaged keeper),
    before the directory's pull of it landed."""
    report = gs.GenPool.report_deficit

    def ablated(self, pool_group, pages, request=None, free=None):
        report(self, pool_group, pages, request, free=free)
        with self._lock:
            held = [st for st in self._held.values() if st.state == "held"]
            if held:
                st = min(held, key=lambda s: s.ended_at)
                st.blocks_state[:] = gs.DONE
                self._settle_locked(st)

    monkeypatch.setattr(gs.GenPool, "report_deficit", ablated)


def no_need(monkeypatch):
    monkeypatch.setattr(gs.Room, "need", lambda self, pool_group, pages, now: None)


@pytest.mark.parametrize("ablation", [release_at_gen_end, release_when_short, no_need])
def test_each_ablation_of_hold_until_landed_or_of_the_need_is_caught(world, monkeypatch, ablation):
    ablation(monkeypatch)
    w = fa_bound(world)
    try:
        admitted(w, 4, 7, steps=150)
    except AssertionError as exc:
        assert ablation is no_need and "was not admitted" in str(
            exc
        )  # the watermark never rose: never admitted
        assert not pulled(w)
        return
    assert ablation is not no_need
    bad = [r for r in landings(w) if not r["ok"]]
    assert w.kvms[0].early or bad, "pages freed before their pull landed went unnoticed"


# ---------------------------------------------------------------------------------------------------------------
# reads keep working


def test_a_next_turn_reading_a_held_chain_keeps_its_pages_until_the_read_is_done_even_once_pulled(
    world,
):
    w = world(slots=20, win_slots=64, win_pages=2)
    first = w.request(1, 4, max_new=8, session="s")
    w.receive(first)
    w.step(3)
    assert not w.terminate(first)
    held_chains(w, (2, 3))  # 15 of 20 FA pages held
    # the next turn of session s: its first 4 blocks are request 1's, held on rank 0 -- read from there
    n = 6
    lookup = w.ask({"op": "lookup", "rid": "11"}, chain_of("s", n))
    bind = w.ask(
        {
            "op": "bind",
            "rid": "11",
            "hit": int(lookup["ready"]),
            "win_pages": 1,
            "mode": "unique",
            "blocks": n,
            "max_new": 8,
        }
    )
    assert bind["status"] == "ok" and bind["gen_reads"], bind
    assert w.d.counts.get("lazy_read_blocks", 0) == 4
    req, _ = admitted(w, 4, 7)  # short: request 1, the oldest, is pulled and lands
    assert any(int(o["rid"]) == 1 for o in pulled(w)) and all(r["ok"] for r in landings(w))
    assert (
        1 in w.kvms[0].kv_cache_map and not w.kvms[0].early
    )  # landed, but the read still holds its pages
    w.router.post({"op": "load_done", "peer": "ctx0", "rid": "11", "grant": bind["grant"]})
    w.until(lambda: 1 not in w.kvms[0].kv_cache_map)  # the read is done: released
    assert not w.kvms[0].early
