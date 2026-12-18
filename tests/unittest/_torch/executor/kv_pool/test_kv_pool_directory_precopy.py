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
"""kv_pool/directory.py's write placement, selective exclusivity and adaptive pre-copy budget (a generation GPU's
only push is D2H into its own machine's arena; readers pull).

1. Writes stay on the writer's machine (I15): a generation rank's pre-copy lands in its machine's arena on the NUMA
   node of its GPU, a context rank's window and copy-mode writes on its own machine. No room there: whole leaf units
   with grains there go, oldest first; then the room valve; else `wait` -- never another machine.
2. Selective exclusivity: expected decode = max_new / tok_per_step x the instance step; private bytes = the resumed
   prefix's segments that would move plus the new blocks. At the bind, a chain whose private bytes x expected decode
   are under the threshold (of the most conservative generation instance) is predicted inclusive: the context rank
   writes its new blocks (fa_write), nothing moves, the generation rank owns nothing. A candidate is exclusive at the
   hand-off (its private segments move, the rank pre-copies the whole chain, past its decode's end if need be: no
   deadline) when the score still holds; else it is inclusive and its delta is the rank's, late (`sel_late_delta`).
   A hand-off without max_new is inclusive. The threshold rises (x1.5, at least theta_min) when
   what the ranks will copy exceeds 0.9 of the budget, and falls (/1.25, 0 under theta_min) below 0.8. The stats
   line shows each rank's backlog and its oldest segment not landed.
3. The adaptive budget: every plan answer carries the budget and the quiet schedule; from the ranks' step_windows the
   tax is the median over the last 10 windows of (active / quiet step medians over the ranks) - 1, from their pooled
   p99s the p99 tax the median over the ranks of (active / quiet p99) - 1; above 0.4 % or 1.5 % the budget is x0.85,
   with both under half of that x1.1, within [0.5, 8] GiB/s, each change a new quota epoch. Under the step model step
   = base x (1 + k x rate) the loop settles with the tax at most 0.4 %."""

__extra_import_path__ = ["."]

import random

import pytest
from directory_fakes import FP, Pool, chain, export, kd, kp

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
MIB, GIB = 1 << 20, 1 << 30


def add_m2(p: Pool, segments: int = 1, gps: int = 64, numas: int = 2, numa: int = 1) -> None:
    """A second generation machine m2 (`numas` NUMA nodes) with rank 2 of instance g on node `numa`."""
    p.ask(
        {
            "op": "hello",
            "peer": "mv:m2",
            "role": "mover",
            "machine": "m2",
            "fingerprint": FP,
            "export": export("m2", segments, gps, numas=numas),
        }
    )
    p.ask(
        {
            "op": "hello",
            "peer": "gen2",
            "role": "gen",
            "machine": "m2",
            "instance": "g",
            "rank": 2,
            "numa": numa,
            "fingerprint": FP,
        }
    )


def full_turn(p: Pool, rid: str, c: bytes, gen: int) -> None:
    p.prefill(rid, c, win_pages=1)
    p.handoff(rid, c, 0, gen=gen)
    p.land_all(rid, gen)
    p.gen_end(rid, gen)


# ---------------------------------------------------------------------------------------------------------------
# 1. writes stay on the writer's machine (I15)


@pytest.mark.parametrize("ablate", [(), ("I15",)])
def test_a_pre_copy_lands_on_its_ranks_machine_and_gpu_numa_node(ablate):
    p = Pool(ablate, segments=8)  # m0 and m1: 512 grains each
    add_m2(p)  # 64 grains on each of its two NUMA nodes, rank 2 on node 1
    seen = []
    for rid, gen, want in (("r1", 2, {("m2", 1)}), ("r2", 0, {("m1", 0)})):
        c = chain(rid, 8)
        p.prefill(rid, c)
        p.handoff(rid, c, 0, gen=gen)
        seen.append(({(t[4], t[5]) for t in p.plan(rid, gen)["tasks"]}, want))
    if ablate:  # global placement: the arena with the most free grains, wherever it is
        assert any(where != want for where, want in seen)
    else:
        assert all(where == want for where, want in seen)


@pytest.mark.parametrize("ablate", [(), ("I15",)])
def test_window_and_copy_mode_writes_land_on_the_context_ranks_machine(ablate):
    p = Pool(ablate)
    c = chain("w", 8)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 0, mode="copy")
    machines = {b["write"]["machine"]} | {x[4] for x in b["fa_write"]}
    assert len(b["fa_write"]) == 2 and (("m1" in machines) if ablate else machines == {"m0"})


def test_no_room_on_its_machine_evicts_the_oldest_unit_there_not_elsewhere():
    """m1 holds the ends of b and c, m2 the older end of a: d's pre-copy on m1 evicts b, never a."""
    p = Pool(segments=1, gps=40)
    add_m2(p, gps=40, numas=1, numa=0)
    full_turn(p, "ra", chain("a", 4), gen=2)
    for rid, name in (("rb", "b"), ("rc", "c")):
        p.t += 10
        full_turn(p, rid, chain(name, 8), gen=0)
    p.t += 10
    d = chain("d", 8)
    p.prefill("rd", d, win_pages=1)
    p.handoff("rd", d, 0)
    a = p.plan("rd")
    ev = [e for k, e in p.d.events if k == "evict"]
    assert a["status"] == "ok" and {t[4] for t in a["tasks"]} == {"m1"}
    assert [(e["key"], e["machine"]) for e in ev] == [(chain("b", 8)[7 * H :], "m1")]
    assert p.unit(chain("a", 4), 4) is not None and p.unit(chain("c", 8), 8) is not None


def test_nothing_evictable_on_its_machine_answers_wait_never_another_machine():
    """The ends on m1 are being read by requests that continue them: nothing there may go and nothing is landing (the
    room valve has nothing to give up) -- the plan waits while m0 has room for a segment."""
    p = Pool(segments=1, gps=32)  # m1: the ends of b and c fill it
    for rid, name in (("rb", "b"), ("rc", "c")):
        full_turn(p, rid, chain(name, 8), gen=0)
    for rid, name in (
        ("rb2", "b"),
        ("rc2", "c"),
    ):  # bound, loading: their reads and moves pin the ends
        p.lookup(rid, chain(name, 12, chain(name, 8)))
        p.bind(rid, 8, win_pages=0)
    e = chain("e", 8)
    p.prefill("re", e, win_pages=1)
    p.handoff("re", e, 0)
    a = p.plan("re")
    assert (a["status"], a["tasks"], a["quota_bytes"], a["quota_epoch"]) == ("wait", [], 0, 0)
    assert p.d.arenas[("m0", 0)].free >= 8 and not p.d.counts.get("void_room")
    assert p.d.counts["precopy_no_room"] == 1


# ---------------------------------------------------------------------------------------------------------------
# 2. selective exclusivity: predicted at the bind, decided at the hand-off


def continued(p: Pool, max_new=1000, before=None, **fields):
    """r1 lands the end at 8 ([0, 4) and [4, 8) are private to it); r2 continues it to 12, binds and hands off with
    `max_new` (`before()` runs just before that hand-off). Returns (r2's chain, its bind answer, the directory's
    counters just before the hand-off)."""
    c1 = chain("s", 8)
    p.prefill("r1", c1, max_new=1000)
    p.handoff("r1", c1, 0, max_new=1000)
    p.land_all("r1")
    p.gen_end("r1")
    c2 = chain("s", 12, c1)
    b = p.prefill("r2", c2, **({} if max_new is None else {"max_new": max_new}))
    if before is not None:
        before()
    counts = dict(p.d.counts)
    p.handoff("r2", c2, 8, max_new=max_new, **fields)
    return c2, b, counts


def grew(p: Pool, counts: dict) -> dict:
    return {k: v - counts.get(k, 0) for k, v in p.d.counts.items() if v != counts.get(k, 0)}


def selective(p: Pool, kind: str = "selective") -> dict:
    return [e for k, e in p.d.events if k == kind][-1]


def test_a_long_decode_with_room_is_exclusive():
    p = Pool()
    c2, b, counts = continued(
        p, max_new=1000
    )  # 1000 tokens x 50 ms = 50 s: 12 MiB drain at 2.5 GiB/s in 48.5 s
    assert [x[4] for x in b["reads"]] == [1, 1] and not b[
        "fa_write"
    ]  # an exclusive candidate: both would move
    assert p.seg(c2, 0).owner == p.seg(c2, 4).owner == "gen"
    e = selective(p)
    assert e["exclusive"] and e["reason"] == "exclusive" and e["expect_s"] == pytest.approx(50.0)
    assert (e["private"], e["delta"]) == (
        12 * MIB,
        4 * MIB,
    )  # the moving segments and the new blocks
    g = grew(p, counts)
    assert (g["sel_release_chains"], g["sel_release_bytes"], g["sel_release_byte_s"]) == (
        1,
        12 * MIB,
        int(12 * MIB * 50.0),
    )
    assert not p.d.counts.get("sel_inclusive_chains") and not p.d.counts.get(
        "sel_late_delta_chains"
    )
    planned = sorted(b for t in p.plan("r2")["tasks"] for b in range(t[2], t[2] + t[3]))
    assert planned == list(range(12))  # the moved blocks and the new ones
    assert p.d._state("g")["backlog"] == {0: 12}


def test_a_short_decode_is_exclusive_too_no_deadline():
    """The drain check is gone: a 30-token decode (1.5 s) of a 12 MiB chain is exclusive -- the rank pre-copies the
    whole chain at its quota, past the decode's end if need be, and what has not landed stays readable on it."""
    p = Pool()
    c2, b, counts = continued(p, max_new=30)
    assert p.seg(c2, 0).owner == p.seg(c2, 4).owner == "gen"
    e = selective(p)
    assert e["exclusive"] and e["reason"] == "exclusive" and "drains" not in e
    assert grew(p, counts)["sel_release_chains"] == 1 and not any(
        k.startswith("sel_short") for k in p.d.counts
    )
    assert sorted(b for t in p.plan("r2")["tasks"] for b in range(t[2], t[2] + t[3])) == list(
        range(12)
    )


def test_a_chain_under_the_threshold_at_the_bind_is_written_by_the_context_rank():
    """Predicted inclusive (private bytes x expected decode under the threshold): the bind answers fa_write for the
    new blocks on the context rank's machine and grants the resumed prefix as copies; at the hand-off the chain is
    inclusive and the generation rank owns nothing of it -- no plan, nothing to hold -- and the threshold's demand
    is 0."""
    p = Pool()
    p.d._state("g")["theta"] = 12 * MIB * 50.0 + 1  # just above r2's score (r1's is lower still)
    c2, b, counts = continued(p, max_new=1000)
    assert [x[4] for x in b["reads"]] == [0, 0] and [(x[2], x[3], x[4]) for x in b["fa_write"]] == [
        (8, 4, "m0")
    ]
    assert selective(p, "predict")["side"] == "inclusive" and selective(p)["reason"] == "predicted"
    a = p.plan("r2")
    assert (a["status"], a["tasks"], a["left"]) == ("ok", [], 0) and p.gen_end("r2")["hold"] == []
    assert all(p.seg(c2, b).owner == "host" for b in (0, 4, 8)) and p.unit(c2, 12).pending == 0
    assert p.d.counts["sel_predicted_inclusive_chains"] == 2  # r1 and r2
    assert p.d.counts["sel_predicted_inclusive_bytes"] == (8 + 12) * MIB
    assert not p.d.counts.get("sel_late_delta_chains") and not p.d.counts.get("sel_release_chains")
    assert [d for t, d in p.d._state("g")["demand"]] == [0, 0]
    p.tick(5.0)
    assert p.d._state("g")["theta"] == 0.0  # no demand: /1.25, under theta_min


def test_without_the_prediction_the_same_chain_is_a_late_delta():
    """The counter check: with every unique chain a candidate (the prediction removed), the chain of the test above
    is not written by the context rank; it fails the hand-off's checks and its delta becomes the generation rank's."""
    p = Pool()
    p.d._state("g")["theta"] = 12 * MIB * 50.0 + 1
    p.d._predict = lambda *args, **kw: "candidate"
    c2, b, counts = continued(p, max_new=1000)
    assert not b["fa_write"] and selective(p)["reason"] == "score"
    assert (
        grew(p, counts)["sel_late_delta_chains"] == 1
        and p.d.counts["sel_late_delta_bytes"] == 12 * MIB
    )
    assert [(t[2], t[3]) for t in p.plan("r2")["tasks"]] == [(8, 4)]


def test_the_most_conservative_generation_instance_decides_the_prediction():
    p = Pool()
    p.ask(
        {
            "op": "hello",
            "peer": "gen9",
            "role": "gen",
            "machine": "m1",
            "instance": "h",
            "rank": 0,
            "numa": 0,
            "fingerprint": FP,
        }
    )
    p.d._state("h")["theta"] = (
        1e30  # instance h would keep any chain inclusive; g (threshold 0) would not
    )
    c = chain("q", 8)
    b = p.prefill("r1", c, max_new=1000)
    e = selective(p, "predict")
    assert (e["side"], e["instance"]) == ("inclusive", "h") and len(b["fa_write"]) == 2


def test_a_hand_off_without_max_new_is_inclusive():
    """(A hand-off's `copy` flag is no more: copy mode is the bind's `mode`; inclusive chains come from the bind's
    prediction and the threshold.)"""
    p = Pool()
    c2, _, counts = continued(p, max_new=None)
    assert p.seg(c2, 0).owner == "host" and selective(p)["reason"] == "unscored"
    g = grew(p, counts)
    assert (
        g["sel_unscored_chains"] == 1
        and g["sel_inclusive_chains"] == 1
        and not g.get("sel_late_delta_chains")
    )
    assert [(t[2], t[3]) for t in p.plan("r2")["tasks"]] == [
        (8, 4)
    ]  # the delta is the generation rank's
    p.tick(5.0)
    assert p.d._state("g")["theta"] == 0.0  # little demand
    assert p.d.reqs["r2"].expected_end is None


def test_the_stats_line_shows_each_ranks_backlog_and_its_oldest_segment_not_landed():
    p = Pool()
    x, y = chain("x", 8), chain("y", 4)
    p.prefill("rx", x)
    p.handoff("rx", x, 0)  # rank 0 owns 8 blocks from t = 100
    p.t += 3.0
    p.prefill("ry", y)
    p.handoff("ry", y, 0, gen=1)  # rank 1: 4 blocks from t = 103
    p.t += 2.0
    g = p.d.precopy_stats()["g"]
    assert g["backlog_pages"] == {0: 8, 1: 4} and g["backlog_bytes"] == {0: 8 * MIB, 1: 4 * MIB}
    assert g["oldest_unlanded_s"] == {0: 5.0, 1: 2.0}
    p.land_all("rx")
    g = p.d.precopy_stats()["g"]
    assert g["backlog_bytes"] == {1: 4 * MIB} and g["oldest_unlanded_s"] == {1: 2.0}


def test_the_threshold_follows_the_demand():
    """1 MiB/s a rank, two ranks: 64 MiB of exclusive chains handed off in 30 s is 1.07 MiB/s a rank -- above 0.9 of
    the budget: x1.5 every 5 s (from theta_min); once those leave the 30 s window, /1.25 every 5 s, 0 under
    theta_min."""
    p = Pool(precopy_gibps=1 / 1024)
    for i in range(4):
        c = chain(f"n{i}", 16)
        p.prefill(f"n{i}", c, win_pages=1, max_new=1000)
        p.handoff(f"n{i}", c, 0, gen=i % 2, max_new=1000)
    assert p.d.counts["sel_release_chains"] == 4
    seen = []
    for _ in range(16):
        p.tick(5.0)
        seen.append(p.d._state("g")["theta"] / GIB)
    want = [1.0]
    for _ in range(5):
        want.append(want[-1] * 1.5)
    for _ in range(9):
        want.append(want[-1] / 1.25)
    want.append(0.0)
    assert seen == pytest.approx(want)
    assert (p.d.counts["theta_up"], p.d.counts["theta_down"]) == (6, 10)


# ---------------------------------------------------------------------------------------------------------------
# 3. the adaptive budget


def windows(first: int, n: int, active: float, quiet: float = 0.010):
    return [[w, active, 600, quiet, 40] for w in range(first, first + n)]


def handed(p: Pool, rid: str = "r1", gen: int = 0) -> None:
    c = chain(rid, 4)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)


def test_every_plan_answer_carries_the_budget_and_the_quiet_schedule():
    p = Pool(wall=lambda: 5000.0)
    handed(p)
    a = p.plan("r1")
    assert (
        a["quiet"] == [30.0, 2.0, 5000.0]
        and a["quota_bps"] == int(2.5 * GIB)
        and a["quota_epoch"] == 1
    )
    w, _ = p.ask({"op": "precopy_plan", "peer": "gen0", "rid": "nobody", "gen": ["g", 0, "x"]})
    assert w["status"] == "gone" and w["quiet"] == [30.0, 2.0, 5000.0]
    q = Pool(quiet_s=0.0)  # no quiet windows: no schedule
    handed(q)
    assert q.plan("r1")["quiet"] is None


@pytest.mark.parametrize(
    "active, n, factor",
    [(0.0101, 10, 0.85), (0.01003, 10, 1.0), (0.01001, 10, 1.1), (0.0101, 4, 1.0)],
)
def test_the_budget_steps_on_the_step_tax(active, n, factor):
    """Tax 1 % -> x0.85 (above 0.4 %), 0.3 % -> stays, 0.1 % -> x1.1 (under 0.2 %); four windows are not enough to
    judge. A change is a new quota epoch, its quota whole 4 MiB units of the new budget x the step."""
    p = Pool()
    handed(p)
    p.plan("r1", step_s=0.036, step_windows=windows(0, n, active))
    p.ask(
        {
            "op": "precopy_plan",
            "peer": "gen1",
            "rid": "nobody",
            "gen": ["g", 1, "x"],
            "step_windows": windows(0, n, active),
        }
    )  # rank 1's windows (a plan of nothing still carries them)
    p.t += 30.0
    p.plan("r1", step_s=0.036)
    p.tick(0.0)
    a = p.plan("r1", step_s=0.036)
    b = 2.5 * GIB * factor
    assert a["quota_bps"] == int(b) and a["quota_epoch"] == (1 if factor == 1.0 else 2)
    assert a["quota_bytes"] == int(b * 0.036 / (4 * MIB) + 1e-9) * 4 * MIB
    assert p.d._state("g")["tax"] == (None if n < 5 else pytest.approx(active / 0.010 - 1))


@pytest.mark.parametrize("p99, factor", [(0.03, 0.85), (0.01, 1.0), (0.005, 1.1), (None, 1.1)])
def test_the_p99_tax_holds_the_budget_back_too(p99, factor):
    """The median tax is 0.1 % (alone: x1.1). A pooled p99 tax of 3 % (the median over ranks of active / quiet
    p99 - 1) steps B down (above 1.5 %); 1 % keeps it (up only while both are under half their limits); 0.5 % or none
    lets it up."""
    p = Pool()
    handed(p)
    pooled = (
        None
        if p99 is None
        else {
            "active_p99_s": 0.013 * (1 + p99),
            "quiet_p99_s": 0.013,
            "active_n": 5600,
            "quiet_n": 400,
            "windows": 10,
        }
    )
    for rank, rid in ((0, "r1"), (1, "nobody")):
        p.ask(
            dict(
                {
                    "op": "precopy_plan",
                    "peer": f"gen{rank}",
                    "rid": rid,
                    "gen": ["g", rank, "x"],
                    "step_windows": windows(0, 10, 0.01001),
                },
                **({} if pooled is None else {"pooled": pooled}),
            )
        )
    p.t += 30.0
    p.tick(0.0)
    st = p.d._state("g")
    assert st["B"] == pytest.approx(2.5 * GIB * factor)
    assert st["tax_p99"] == (None if p99 is None else pytest.approx(p99))
    assert p.d.precopy_stats()["g"]["tax_p99"] == st["tax_p99"]


@pytest.mark.parametrize("mode", ["pull", "d2h"])
def test_a_fixed_p_stays_while_the_tax_loop_computes_its_taxes(mode):
    """pull_gibps_fixed (TRTLLM_KV_POOL_PULL_GIBPS_FIXED, here 4): in pull mode P starts and stays there -- a 1 %
    tax (x0.85 otherwise) is computed and shown and what the loop would have done counted, the hold budget is P x 2 s;
    d2h mode has no P: its B adapts as ever."""
    p = Pool(gen_writeback=mode, pull_gibps_fixed=4.0)
    handed(p)
    p.plan("r1", step_s=0.036, step_windows=windows(0, 10, 0.0101))
    p.ask(
        {
            "op": "precopy_plan",
            "peer": "gen1",
            "rid": "nobody",
            "gen": ["g", 1, "x"],
            "step_windows": windows(0, 10, 0.0101),
        }
    )
    p.t += 30.0
    p.tick(0.0)
    st, pre = p.d._state("g"), p.d.precopy_stats()["g"]
    assert st["tax"] == pytest.approx(0.01) and pre["tax"] == st["tax"]
    if mode == "pull":
        assert st["B"] == 4 * GIB and pre["budget_fixed"] and p.d.counts["budget_down_frozen"] == 1
        assert (
            not p.d.counts.get("budget_down")
            and p.d.stats()["hold"]["g/0"]["budget_bytes"] == 8 * GIB
        )
    else:
        assert st["B"] == pytest.approx(2.5 * GIB * 0.85) and not pre["budget_fixed"]
        assert not p.d.counts.get("budget_down_frozen")


def test_the_budget_stays_within_half_and_eight_gib_per_second():
    p = Pool()
    handed(p)
    w = 0
    for active, bound in ((0.0110, 0.5 * GIB), (0.0100, 8 * GIB)):
        for _ in range(40):
            p.plan("r1", step_windows=windows(w, 1, active))
            w += 1
            p.tick(30.0)
        assert p.d._state("g")["B"] == pytest.approx(bound)


@pytest.mark.parametrize("k", [0.004, 0.0005])
def test_the_adaptive_loop_settles_under_a_step_model(k):
    """Two ranks write at the budget they were answered; their active step is base x (1 + k x rate) with k per GiB/s
    (0.4 %: 1 % at the starting 2.5 GiB/s; 0.05 %: 0.125 %), their quiet step is base, each window's
    medians within +-0.02 %. Every 30 s each rank reports its last window with its plan. Within 40 minutes the budget
    settles -- unchanged over the last 20 -- with the tax at most 0.4 % (and at least 0.2 % unless at 8 GiB/s)."""
    rnd = random.Random(7)
    p = Pool()
    for r in (0, 1):
        handed(p, f"r{r}", r)
    rate = {r: p.plan(f"r{r}", r)["quota_bps"] for r in (0, 1)}
    base, history = 0.030, []
    for w in range(80):
        p.t += 30.0
        for r in (0, 1):
            active = base * (1 + k * rate[r] / GIB) * (1 + rnd.uniform(-2e-4, 2e-4))
            quiet = base * (1 + rnd.uniform(-2e-4, 2e-4))
            rate[r] = p.plan(f"r{r}", r, step_s=active, step_windows=[[w, active, 900, quiet, 60]])[
                "quota_bps"
            ]
        p.tick(0.0)
        history.append(p.d._state("g")["B"])
    final = history[-1]
    assert history[-20:] == [final] * 20 and final != 2.5 * GIB
    assert k * final / GIB <= kd.TAX_HIGH and (
        k * final / GIB >= kd.TAX_LOW or final == pytest.approx(8 * GIB)
    )
    assert p.d._state("g")["tax"] <= kd.TAX_HIGH
    assert p.d.counts["budget_down" if k * 2.5 > kd.TAX_HIGH else "budget_up"] >= 1


# ---------------------------------------------------------------------------------------------------------------
# the plan's due time, the stats line


def test_the_plan_is_due_at_the_expected_decode_end():
    p = Pool(plan_due_s=1.0)
    c = chain("d", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0, max_new=100)  # 100 tokens x 50 ms: the decode ends at t + 5 s
    p.t += 1.0
    a = p.plan("r1")
    assert a["due_s"] == 4.0 and a["tasks"]
    p.tick(4.9)  # 0.9 s past the expected end: inside plan_due_s
    assert not p.d.counts.get("failed_copy_timeout")
    p.tick(0.2)
    assert p.d.counts.get("failed_copy_timeout") == len(a["tasks"])


def test_the_stats_line_shows_each_instances_budget_threshold_and_backlog():
    p = Pool()
    c = chain("a", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    p.plan("r1", step_s=0.036)
    g = p.d.stats()["precopy"]["g"]
    assert g["budget_gibps"] == 2.5 and g["theta_gib_s"] == 0 and g["backlog_pages"] == {0: 8}
    assert (
        g["step_s"] == 0.036 and g["quota"] == [23 * 4 * MIB, 1] and g["quiet"][:2] == [30.0, 2.0]
    )
    assert '"budget_gibps":2.5' in p.d.stats_line()
