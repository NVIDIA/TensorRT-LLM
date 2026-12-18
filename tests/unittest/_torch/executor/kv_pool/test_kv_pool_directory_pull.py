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
"""kv_pool/directory.py's pull write-back (gen_writeback "pull"): the directory
plans pulls of gen-owned segments from their rank's HBM -- placement and the gen GPU's egress bucket in one place --
and a mover whose hello export said `writeback` executes them (here a fake one: the tests answer its `landed`).

- In pull mode a signed segment of a rank with a gen source is never the rank's to pre-copy while a mover pulls; once
  its gen_end named the pages (and its writer signed it), a `pull` order {task, rid, version, group, machine, land:
  true, pages (grain runs per block), source {instance, rank, generation, pages}, timeout_s} goes to the pulling
  mover of the machine with the most free grains (its own: I15), writer signatures as payload. timeout_s is less than
  the task's deadline.
- landed: read and ok -> the host owns the blocks, the rank releases them on task-0 rows (not its tasks) once no
  gen_reads hold them (I16), and a plan counts the blocks being pulled in `left` till then; read but not ok -> the
  source is void; refused / failed -> grains free at once, pulled again; unsafe or no answer -> grains quarantined to
  the mover (until its last word on the task, or its link), pulled again; after max_attempts the rank pre-copies it
  (in its next plan). At most pull_task_bytes a task (a longer segment is cut).
- Pulls yield to reads: a pull takes its bytes only while the gen GPU's bucket stays at least half full; at most
  pull_inflight_bytes per destination; round-robin over the gen ranks; a mover that leaves gives its pulls back.
- The budget loop sets the pull rate: at most P (the instance's budget, kept under the egress ceiling) per gen GPU,
  none in the instance's quiet part -- while reads go on there, counted (`gen_reads_in_quiet_bytes`).
- A chain's first pull reserves room for all of it (I31): its later pulls take their grains there, a failed one gives
  them back, a chain no arena takes whole waits whole (nothing of it lands), and a chain that went keeps nothing.
  Verified landings are counted per destination machine."""

__extra_import_path__ = ["."]

import time
from collections import deque

import pytest
from directory_fakes import FP, Pool, chain, export, kp, sig_of

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
MIB = 1 << 20
PAGE = 2 * kp.GRAIN_BYTES  # a FA page (block) here


def pool(**options) -> Pool:
    """Pull mode with m0's mover landing pulls; no quiet windows unless asked (the schedule runs on the wall clock)."""
    options.setdefault("quiet_s", 0.0)
    return Pool(gen_writeback="pull", pullers=("m0",), **options)


def handed(p: Pool, rid: str = "r1", n: int = 8, gen: int = 0) -> bytes:
    c = chain(rid, n)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)
    return c


def pulls(p: Pool, dest: str = "mv:m0"):
    return [(m, pl) for d, m, pl in p.box if d == dest and m["op"] == "pull"]


def landed(
    p: Pool, order: dict, how: str = "read", ok: bool = True, mismatch: int = 0, peer: str = "mv:m0"
):
    return p.send(
        {
            "op": "landed",
            "peer": peer,
            "task": order["task"],
            "rid": order["rid"],
            "version": order["version"],
            "group": order["group"],
            "pages": len(order["pages"]),
            "pull": how,
            "ok": ok and not mismatch,
            "mismatch": list(range(mismatch)),
            "mismatch_pages": mismatch,
            "bad": [],
            "bad_pages": 0,
            "nonfinite": 0,
            "regions": [["e4m3", 0]],
            "read_s": 0.01,
            "mover": "m0",
        }
    )


def test_a_pull_order_for_a_segment_readable_on_its_rank():
    p = pool()
    c = handed(p)
    plan = p.plan(
        "r1"
    )  # not the rank's to push, but the pool needs them from it: `left`, asked again after the end
    assert (
        plan["tasks"] == []
        and plan["left"] == 8
        and plan["status"] == "ok"
        and plan["wait_s"] >= p.d.plan_eta_s
    )
    assert pulls(p) == []  # its pages are not named yet
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    orders = pulls(p)
    assert [(m["rid"], m["machine"], m["land"], len(m["pages"])) for m, _ in orders] == [
        ("r1", "m0", True, 4)
    ] * 2
    m, payload = orders[0]
    assert m["source"] == {"instance": "g", "rank": 0, "generation": 3, "pages": [50, 51, 52, 53]}
    assert m["group"] == 1 and all(
        len(page) >= 1 and page[0][0] == 0 for page in m["pages"]
    )  # per-block runs
    assert kp.unpack_u64(payload) == [sig_of(c[i * H : (i + 1) * H]) for i in range(4)]
    assert 0 < m["timeout_s"] < p.d.plan_due_s and p.d.counts["pull_tasks"] == 2
    assert p.gen_end("r1")["hold"] == [[0, 4], [4, 4]]  # the rank keeps them while they are pulled


def test_a_pull_that_lands_makes_the_host_the_owner_and_lets_the_rank_release():
    p = pool()
    c = handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    for m, _ in pulls(p):
        landed(p, m)
    assert p.seg(c, 0).owner == p.seg(c, 4).owner == "host" and p.seg(c, 0).host.machine == "m0"
    rows = [r for d, m, _ in p.box if d == "gen0" and m["op"] == "landed" for r in m["tasks"]]
    assert sorted(rows) == [
        [0, 0, 4, False, False, "pull"],
        [0, 4, 4, False, False, "pull"],
    ]  # task-0 rows (not
    #                                                                       the rank's tasks), the cause: a pull landed
    assert p.d.counts["pull_landed"] == 2
    assert p.gen_end("r1")["hold"] == [] and p.unit(c, 8).pending == 0


@pytest.mark.parametrize("how", ["refused", "failed", "unsafe", "timeout"])
def test_a_pull_that_did_not_read_is_pulled_again(how):
    p = pool()
    c = handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    m, _ = pulls(p)[0]
    p.box.clear()
    if how == "timeout":
        p.tick(p.d.plan_due_s + 0.1)  # no answer: as unsafe
    else:
        landed(p, m, how=how, ok=False)
    held = len(p.d.quarantine.get("mv:m0", ()))  # (a timeout: both pulls; unsafe: the one answered)
    assert held == {"unsafe": 1, "timeout": 2}.get(how, 0)
    assert p.d.counts[f"pull_{how}"] == (2 if how == "timeout" else 1)
    assert p.seg(c, 0).owner == "gen" and p.d.orphan_bytes() == 0
    again = [x for x, _ in pulls(p) if x["source"]["pages"][0] == 50]
    assert (
        again and again[0]["task"] != m["task"]
    )  # pulled again (on the tick, or the answer, that freed it)
    if held:  # the mover's last word on it once its read really ended: failed, with an error
        p.send(
            {
                "op": "landed",
                "peer": "mv:m0",
                "task": m["task"],
                "rid": "r1",
                "version": m["version"],
                "group": m["group"],
                "pages": len(m["pages"]),
                "mover": "m0",
                "pull": "failed",
                "land": True,
                "ok": False,
                "error": "pull: the read answered unsafe has ended; nothing writes its grains now",
            }
        )
        assert len(p.d.quarantine.get("mv:m0", ())) == held - 1 and p.d.counts["stale_landed"] >= 1


def test_a_late_unsafe_answer_keeps_the_grains_quarantined_until_the_movers_last_word():
    """The request is lost while its pulls are out: their grains are quarantined to the mover. A late `unsafe` (its
    read may still write them) keeps them there; its last word (failed, read or refused) frees them."""
    p = pool()
    handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    (m, _), (m2, _) = pulls(p)
    p.lost("r1")
    assert len(p.d.quarantine["mv:m0"]) == 2
    landed(p, m, how="unsafe", ok=False)
    assert len(p.d.quarantine["mv:m0"]) == 2 and p.d.counts["stale_landed"] == 1
    landed(p, m, how="failed", ok=False)
    landed(p, m2, how="read")
    assert not p.d.quarantine.get("mv:m0") and p.d.orphan_bytes() == 0


def test_a_segment_signed_after_its_gen_end_is_pulled_then():
    """Unsigned, a pull could not be checked (the rank's own pre-copy would wait for the sig); its writer's sig after
    the gen_end makes it the movers' to pull, at the next tick."""
    p = pool()
    c = chain("r1", 8)
    p.lookup("r1", c)
    answer, _ = p.bind("r1", 0, 2)
    p.sign("r1", c, 0, 4)
    if answer.get("write"):
        p.win("r1", answer["write"])
    p.handoff("r1", c, 0)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    assert [m["source"]["pages"][0] for m, _ in pulls(p)] == [50] and p.seg(c, 4).owner == "gen"
    p.sign("r1", c, 4, 4)
    assert len(pulls(p)) == 1
    p.tick(0.0)
    assert [m["source"]["pages"][0] for m, _ in pulls(p)] == [50, 54]
    assert p.gen_end("r1")["hold"] == [[0, 4], [4, 4]]


def test_a_pull_read_but_not_matching_voids_the_source():
    p = pool()
    c = handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    m, _ = pulls(p)[0]
    landed(p, m, mismatch=1)
    assert p.d.counts["pull_bad"] == 1 and p.unit(c, 8) is None and p.seg(c, 0) is None
    assert p.d.counts["void_tail_pull_bad"] == 1 and p.d.orphan_bytes() == 0


def test_a_mismatching_pull_is_counted_by_cause_with_its_evidence_on_the_stats_line():
    """Why a pull's bytes were not their signatures, as the directory sees it at the answer -- its segment
    and the rank's copy it read unchanged since, nothing of it moved: "unexplained" (counted pull_bad_unexplained, its
    pages), the evidence kept on the stats line (pull_bad.recent: task, rid, the segment, the copy it read, the
    mover's shift)."""
    p = pool()
    handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    m, _ = pulls(p)[0]
    landed(p, m, mismatch=1)
    assert p.d.counts["pull_bad_unexplained"] == 1 and p.d.counts["pull_bad_unexplained_pages"] == 1
    bad = p.d.stats()["pull_bad"]
    assert bad["by_cause"] == {"unexplained": 1, "unexplained_pages": 1} and len(bad["recent"]) == 1
    r = bad["recent"][0]
    assert (r["cause"], r["rid"], r["task"], r["mismatch_pages"]) == (
        "unexplained",
        "r1",
        m["task"],
        1,
    )
    assert r["copy"]["gen"] == [m["source"]["instance"], m["source"]["rank"]]
    assert (
        r["copy"]["generation"] == 3
        and r["copy"]["live"]
        and r["seg"]["start"] == 0
        and r["moved"] is None
    )
    assert r["rank_moved"] is None


def test_a_mismatching_pull_after_a_move_off_its_source_rank_is_counted_after_move():
    """A segment moved off the rank the pull reads from within PULL_BAD_RECENT_S (here another segment's gen move,
    noted as `_gen_move` notes it): "after_move", the move's age and kind in the evidence."""
    p = pool()
    c = handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    m, _ = pulls(p)[0]
    other = (
        next(s for s in p.d.segs.values() if s.key != p.seg(c, 0).key)
        if len(p.d.segs) > 1
        else p.seg(c, 0)
    )
    p.d._note_moved(other, "gen_move", (m["source"]["instance"], m["source"]["rank"]))
    landed(p, m, mismatch=2)
    assert p.d.counts["pull_bad_after_move"] == 1 and p.d.counts["pull_bad_after_move_pages"] == 2
    r = p.d.stats()["pull_bad"]["recent"][-1]
    assert (
        r["cause"] == "after_move"
        and r["rank_moved"]["how"] == "gen_move"
        and r["rank_moved"]["ago_s"] >= 0
    )


def test_a_pull_that_fails_again_loses_its_chain_and_the_rank_never_writes_it():
    """Pulled again once: a second failure (max_attempts 2) loses the segment -- its end is void, the next turn
    recomputes it (pull_lost_after_retry) -- and the rank is told to let it go. No plan ever hands it a pre-copy."""
    p = pool(max_attempts=2)
    c = handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    for _ in range(2):
        m = [x for x, _ in pulls(p) if x["source"]["pages"][0] == 50][-1]
        landed(p, m, how="failed", ok=False)
    assert (
        p.d.counts["pull_lost_after_retry"] == 1 and p.d.counts["pull_lost_after_retry_blocks"] == 4
    )
    assert p.seg(c, 0) is None and p.unit(c, 8) is None
    rows = [r for d, x, _ in p.box if d == "gen0" and x["op"] == "landed" for r in x["tasks"]]
    assert [0, 0, 4, False, False, "lost"] in rows  # (given up: the rank releases those pages)
    assert p.plan("r1")["tasks"] == []


def test_a_pull_that_times_out_twice_is_lost_and_its_grains_come_back_with_the_late_answers():
    """No answer by its deadline: as unsafe -- its grains quarantined to the mover (its read may still write them), the
    segment pulled again once (a timeout is an attempt: max_attempts 2) -- a second timeout loses it
    (pull_lost_after_retry). The mover's late answers (the reads ended) give each pull's grains back: nothing stays
    quarantined, nothing is orphaned."""
    p = pool(max_attempts=2)
    c = handed(p, n=4)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 54))})
    orders = []
    for _ in range(2):
        m = [x for x, _ in pulls(p) if x["source"]["pages"][0] == 50][-1]
        assert m not in orders
        orders.append(m)
        p.tick(p.d.tasks[m["task"]].deadline - p.t + 0.01)  # (no answer by its deadline)
    assert p.d.counts["pull_timeout"] == 2 and p.d.counts["pull_lost_after_retry"] == 1
    assert p.seg(c, 0) is None and not [
        x for x, _ in pulls(p) if x["source"]["pages"][0] == 50 and x not in orders
    ]
    assert sum(len(v) for v in p.d.quarantine.values()) >= 2
    for m in orders:
        landed(p, m, how="failed", ok=False)  # (late: each read has ended)
    assert sum(len(v) for v in p.d.quarantine.values()) == 0 and p.d.orphan_bytes() == 0


@pytest.mark.parametrize("on_tick", [False, True])
def test_a_landing_burst_plans_pulls_once_a_tick_with_pull_plan_on_tick(on_tick):
    """A full pull plan from each landing (in one recorded run: 113,726 plans, 68 % of the landed handling). With
    pull_plan_on_tick (TRTLLM_KV_POOL_PULL_PLAN_ON_TICK=1, off by default) a burst of landings plans nothing; the
    next tick plans once for all of them, and the pulls go on (every chain lands)."""
    p = pool(pull_plan_on_tick=on_tick, segments=8)
    chains = [handed(p, rid=f"r{i}", n=4) for i in range(12)]
    for i in range(12):
        p.gen_end(f"r{i}", generation=3, pages={"1": list(range(8 * i, 8 * i + 4))})
    p.tick(0.1)
    done = set()
    for _ in range(40):
        orders = [m for m, _ in pulls(p) if m["task"] not in done and m["task"] in p.d.tasks]
        if not orders:
            break
        before = p.d.counts.get("pull_plans", 0)
        for m in orders:  # (the burst: every pull in flight lands before the next tick)
            landed(p, m)
            done.add(m["task"])
        burst = p.d.counts.get("pull_plans", 0) - before
        assert burst == (0 if on_tick else len(orders)), (burst, len(orders))
        before = p.d.counts.get("pull_plans", 0)
        p.tick(0.1)
        assert p.d.counts.get("pull_plans", 0) - before == 1  # (a tick plans once)
    assert all(p.seg(c, 0).owner == kp.HOST for c in chains)
    assert bool(p.d.counts.get("pull_plans_deferred")) == on_tick


def test_the_stats_line_says_when_a_destinations_in_flight_cap_held_pulls_back_and_each_ranks_pull_rate():
    """The readout's pull counters: pull_cap counts
    the planning passes that left a destination out at its in-flight cap (and its bytes in flight then), pull_by_gen
    each gen rank's pull bytes issued per second against its P, and the passes its pulls still waited -- cap-bound
    or demand-bound, from the readout. Each stats line an interval."""
    p = pool(pull_inflight_bytes=4 << 20, segments=8)  # (one 4-block task in flight a destination)
    for i in range(3):
        handed(p, rid=f"r{i}", n=4)
        p.gen_end(f"r{i}", generation=3, pages={"1": list(range(8 * i, 8 * i + 4))})
    st = p.d.stats()
    cap, gens = st["pull_cap"], st["pull_by_gen"]
    assert cap["m0"]["passes"] >= 1 and cap["m0"]["inflight_max"] == 4 << 20, cap
    assert (
        gens["g/0"]["passes"] >= 1 and gens["g/0"]["waiting"] >= 1 and gens["g/0"]["p_bps"] > 0
    ), gens
    p.d.stats_line()  # (an interval ends: the next starts from it)
    p.tick(1.0)
    st = p.d.stats()
    assert st["pull_by_gen"]["g/0"]["bps"] is not None


def test_pulls_yield_to_reads_and_stay_under_the_destinations_cap():
    """A 4 MiB pull is taken only while the bucket keeps at least half of its 12 MiB: two go, the third waits for the
    bucket; and at most 6 MiB in flight per destination: one more waits for that."""
    p = pool(gen_egress_bps=1e8, gen_egress_burst=float(12 * MIB), pull_inflight_bytes=8 * MIB)
    handed(p, n=16)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 66))})
    first = pulls(p)
    assert len(first) == 1 and p.d.egress.level("g/0") == 8 * MIB  # 8 - 4 < 6: the second waits
    p.t += (
        2 * MIB / 1e8
    )  # the bucket is back at 10 MiB: one more (6 MiB left), then the destination is full
    p.tick(0.0)
    assert len(pulls(p)) == 2
    p.t += 10.0
    p.tick(0.0)
    assert len(pulls(p)) == 2  # 8 MiB in flight at m0: the cap
    landed(p, first[0][0])
    assert len(pulls(p)) == 3 and p.d.egress.granted["g/0"] == 12 * MIB


def test_pulls_go_round_robin_over_the_gen_ranks():
    """8 MiB in flight at m0: rank 0's gen_end, first, fills it; as its pulls land, the next ones alternate."""
    p = pool(pull_inflight_bytes=8 * MIB)
    for rid, gen in (("ra", 0), ("rb", 1)):
        handed(p, rid, n=16, gen=gen)
        p.gen_end(rid, gen, generation=1, pages={"1": list(range(16))})
    first = pulls(p)
    assert [m["source"]["rank"] for m, _ in first] == [0, 0]
    for m, _ in first:
        landed(p, m)
    assert sorted(m["source"]["rank"] for m, _ in pulls(p)[2:]) == [0, 1]


def test_a_segment_longer_than_a_pull_task_is_cut():
    p = pool(pull_task_bytes=3 * PAGE)
    c = handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    for _ in range(4):  # (one task at a time through the budget's bucket of one task)
        p.tick(0.01)
    assert sorted(m["source"]["pages"] for m, _ in pulls(p)) == [
        [50, 51, 52],
        [53],
        [54, 55, 56],
        [57],
    ]
    assert p.seg(c, 3).start == 3 and p.d.counts["splits"] == 2


def test_a_plan_counts_what_is_pulled_until_it_landed():
    """A rank releases, at a plan with nothing left, every block no task of its covers: the blocks being pulled stay
    in `left` until they land."""
    p = pool()
    handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    first, second = pulls(p)
    assert p.plan("r1")["left"] == 8
    landed(p, first[0])
    assert p.plan("r1")["left"] == 4
    landed(p, second[0])
    plan = p.plan("r1")
    assert plan["left"] == 0 and plan["wait_s"] == p.d.plan_wait_s


def test_without_a_puller_the_chain_is_lost_and_in_d2h_mode_the_rank_pre_copies():
    """A mover whose export does not say `writeback` reads only into its pads: no pulls land in its grains. Pull mode
    with no such mover: nothing could write the chain back -- its rank never writes in pull mode --, so it is lost at
    its gen_end (no_puller); d2h mode: the rank pre-copies."""
    for opts in ({"gen_writeback": "pull"}, {"gen_writeback": "d2h", "pullers": ("m0",)}):
        p = Pool(**opts)
        c = handed(p)
        p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
        tasks = [(t[2], t[3]) for t in p.plan("r1")["tasks"]]
        if opts["gen_writeback"] == "pull":
            assert (
                tasks == []
                and p.seg(c, 0) is None
                and p.d.counts["pull_lost_no_puller_blocks"] == 8
            )
        else:
            assert pulls(p) == [] and tasks == [(0, 8)]
    with pytest.raises(ValueError, match="gen_writeback"):
        Pool(gen_writeback="push")


def test_a_pulling_mover_that_leaves_gives_its_pulls_back():
    p = pool()
    c = handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    assert len(pulls(p)) == 2
    p.d.peer_gone("mv:m0")
    assert p.d.counts["pull_mover_gone"] == 2 and p.seg(c, 0) is None and p.d.orphan_bytes() == 0
    assert (
        p.d.counts["pull_lost_no_puller_blocks"] == 8
    )  # no puller left, and the rank never writes: lost
    assert p.plan("r1")["tasks"] == []


def test_pulls_go_at_the_instance_budget_p():
    """P = 4 pages a second, a bucket of one 4-page task: the second pull waits a second for it."""
    p = pool(pull_task_bytes=4 * PAGE)
    handed(p)
    p.d._state("g")["B"] = 4.0 * PAGE
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    assert len(pulls(p)) == 1
    p.t += 0.5
    p.tick(0.0)
    assert len(pulls(p)) == 1
    p.t += 0.5
    p.tick(0.0)
    assert len(pulls(p)) == 2 and p.d.precopy_stats()["g"]["budget"] == "P"


def test_pulls_pause_in_the_quiet_part_and_reads_go_on():
    """The quiet part pauses the write-back only: no pull of the instance's GPUs is granted, a gen read is (counted:
    how much of the baseline reads are); after it the pulls go (gen moves off: the reader would take them along)."""
    p = pool(quiet_s=2.0, gen_move=False)
    p.d.wall = lambda: p.t
    p.d._state("g")["t0"] = p.t - 1.0  # 1 s into a 2 s quiet part
    c = handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    assert pulls(p) == [] and p.d.counts["pull_quiet_waits"] >= 1
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert b["gen_reads"] and p.d.counts["gen_reads_in_quiet_bytes"] == 8 * PAGE
    p.t += 1.5
    p.tick(0.0)
    assert len(pulls(p)) == 2


def test_in_pull_mode_the_budget_stays_under_the_egress_ceiling():
    p = pool(gen_egress_bps=float(4 << 30), budget_max_gibps=8.0)
    handed(p)
    st = p.d._state("g")
    st["B"] = float(4 << 30)
    st["windows"] = {w: {0: (0.010001, 0.010)} for w in range(10)}  # a 0.01 % tax: it would step up
    p.t += p.d.tax_every_s + 1
    p.tick(0.0)
    assert st["B"] == float(4 << 30) and p.d.precopy_stats()["g"]["ceiling_gbps"] == round(
        (4 << 30) / 1e9, 3
    )


def test_the_stats_line_shows_the_time_and_every_arenas_fill():
    p = pool()
    st = p.d.stats()
    assert abs(st["t"] - time.time()) < 60 and set(st["arenas"]) == {"m0/0", "m1/0"}
    assert st["arenas"]["m0/0"] == {
        "free": 128,
        "total": 128,
        "reserved": 0,
        "fill": 0.0,
        "inflow_Bps": 0,
        "inflow_bytes": 0,
        "evict_p10_s": None,
        "evict_p50_s": None,
        "evict_end_p10_s": None,
        "evict_end_p50_s": None,
        "largest_run": 64,
    }  # (its longest free extent: an extent of 64 grains)
    assert st["arena_largest_run"] == {"p50": 64, "p10": 64, "min": 64, "arenas": 2}
    assert (
        st["machines"]["m0"]
        == {
            "fill": 0.0,
            "inflow_bytes": 0,
            "pull_bytes": 0,
            "loopback_bytes": 0,
            "loopback_share": None,
        }
        and st["pull_loopback_share"] is None
    )
    handed(p)
    st = p.d.stats()
    assert (
        st["arenas"]["m0/0"]["free"] < 128
        and st["arenas"]["m0/0"]["inflow_bytes"] == 14 * kp.GRAIN_BYTES
    )
    assert st["machines"]["m0"]["fill"] == st["arenas"]["m0/0"]["fill"] > 0  # the window


def reserved(p: Pool) -> int:
    return p.d.stats()["pull_reserved_pages"]


def test_a_chains_first_pull_reserves_room_for_all_of_it():
    """One pull in flight a destination (4 MiB): the chain's second segment waits for it, but its room is the chain's
    since the first pull -- reserved, nobody else's --; it is pulled into it, and nothing stays reserved."""
    p = pool(pull_inflight_bytes=4 * MIB)
    handed(p)
    free = p.d.arenas[("m0", 0)].free
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    first = pulls(p)
    assert len(first) == 1 and reserved(p) == 4 and p.d.counts["pull_chains_reserved"] == 1
    assert (
        p.d.arenas[("m0", 0)].free == free - 16 and p.d.orphan_bytes() == 0
    )  # both segments' grains, taken
    landed(p, first[0][0])
    second = pulls(p)[1][0]
    assert reserved(p) == 0 and p.d.arenas[("m0", 0)].free == free - 16  # into the reserved grains
    landed(p, second)
    assert p.d.stats()["pull_landed_by"] == {"m0": {"tasks": 2, "bytes": 8 * PAGE}}


def test_a_failed_pull_gives_its_grains_back_to_its_chains_reservation():
    p = pool(pull_inflight_bytes=4 * MIB)
    handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    free = p.d.arenas[("m0", 0)].free
    m, _ = pulls(p)[0]
    p.box.clear()
    landed(p, m, how="failed", ok=False)
    ((second, _),) = pulls(
        p
    )  # the next in the queue, from the reservation; the failed one's grains back in it
    assert second["source"]["pages"] == [54, 55, 56, 57] and reserved(p) == 4
    assert p.d.arenas[("m0", 0)].free == free and p.d.orphan_bytes() == 0
    landed(p, second)
    ((again, _),) = [x for x in pulls(p) if x[0]["task"] != second["task"]]
    assert (
        again["source"]["pages"] == [50, 51, 52, 53] and reserved(p) == 0
    )  # pulled again into its own grains
    assert p.d.arenas[("m0", 0)].free == free


def test_a_chain_that_went_keeps_nothing_reserved():
    p = pool(pull_inflight_bytes=4 * MIB)
    handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    assert reserved(p) == 4
    p.lost("r1")
    p.tick(0.0)
    assert reserved(p) == 0 and p.d.orphan_bytes() == 0


@pytest.mark.parametrize("near", (False, True))
def test_with_pull_near_a_pull_lands_on_its_source_ranks_own_machine_first(near):
    """Both machines' movers pull; a first chain landed on m0. Off, the next one lands on m0 too, though m1 -- its
    source rank's own machine, NIC loopback -- has more free grains (a source machine only when no other can take
    it, I41). pull_near: on m1, its own machine (weight 4), counted per tier."""
    p = Pool(gen_writeback="pull", pullers=("m0", "m1"), quiet_s=0.0, pull_near=near)
    handed(p, "r0", n=16)
    p.gen_end("r0", generation=3, pages={"1": list(range(50, 66))})
    for peer in ("mv:m0", "mv:m1"):
        for m, _ in pulls(p, peer):
            landed(p, m, peer=peer)
    p.box.clear()
    handed(p, "r1")
    assert (
        near or p.d.arenas[("m1", 0)].free > p.d.arenas[("m0", 0)].free
    )  # (off: the first chain is m0's)
    p.gen_end("r1", generation=3, pages={"1": list(range(70, 78))})
    dest = {m["machine"] for m, _ in pulls(p, "mv:m0") + pulls(p, "mv:m1")}
    assert dest == ({"m1"} if near else {"m0"}), dest
    stats = p.d.stats()
    assert stats["pull_near"] == ({"own": 6, "domain": 0, "elsewhere": 0} if near else None), stats[
        "pull_near"
    ]
    assert stats["counts"].get("pull_on_source", 0) == (6 if near else 0)


def test_pull_near_weighs_the_source_ranks_nvlink_domain_over_elsewhere():
    """With the machines' domains known (their ranks' hello `fabric`): 4 its own machine, 2 one of its domain, 1 the
    rest; a machine of unknown domain is never near."""
    p = Pool(gen_writeback="pull", pullers=("m0",), quiet_s=0.0, pull_near=True)
    hello = {"op": "hello", "role": "ctx", "numa": 0, "fingerprint": FP}
    p.ask(dict(hello, peer="x0", machine="m0", fabric={"cluster": "aa", "clique": 1}))
    p.ask(dict(hello, peer="x1", machine="m1", fabric={"cluster": "aa", "clique": 1}))
    p.ask(dict(hello, peer="x2", machine="m2", fabric={"cluster": "aa", "clique": 2}))
    c = handed(p)
    s = p.seg(c, 0)
    assert p.d._pull_near(s) == {}  # no gen copy yet: no source rank, nothing is near
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    assert p.d._pull_near(s) == {"m0": 2.0, "m1": 4.0}  # (m2: another domain -- 1)


def test_a_cut_that_completes_a_segments_signatures_queues_its_pull():
    """r1's [4, 8) has only block 4's sig when its decode ends: not pullable, out of the pull queue. r2 shares
    [0, 5) and its hand-off cuts r1's row at 5: the head [4, 5) is whole now, though no sig of it will come -- the cut
    queues its pull (a pull_lazy world held a rank's pages for good: such a head was never pulled)."""
    p = Pool(gen_writeback="pull", pullers=("m0",), quiet_s=0.0)
    c1 = chain("a", 8)
    p.lookup("r1", c1)
    b, _ = p.bind("r1", 0)
    p.sign("r1", c1, 0, 5)  # blocks 5-7: later
    p.win("r1", b["write"])
    p.handoff("r1", c1, 0)
    p.gen_end("r1", 0, generation=1, pages={"1": list(range(8))})
    assert sorted(m["source"]["pages"][0] for m, _ in pulls(p)) == [0]
    c2 = chain("b", 8, c1[: 5 * kp.HASH_BYTES])
    p.prefill("r2", c2, hit=0)
    p.handoff("r2", c2, 0, gen=1)
    head = p.seg(c1, 4)
    assert head.n == 1 and head.full() and p.seg(c1, 5).n == 3
    p.tick(0.1)
    assert sorted(m["source"]["pages"][0] for m, _ in pulls(p)) == [0, 4]
    p.sign("r1", c1, 5, 3)
    p.tick(0.1)
    assert sorted(m["source"]["pages"][0] for m, _ in pulls(p)) == [0, 4, 5]


@pytest.mark.parametrize("mode", ["pull", "pull_lazy"])
@pytest.mark.parametrize(
    "cause", ["after_retry", "sig_timeout", "unreadable", "unheld", "no_puller"]
)
def test_in_pull_modes_no_rank_is_ever_planned_a_write(mode, cause):
    """Generation ranks never write in pull modes. Whatever no mover can pull is lost, counted
    by cause, and no plan ever hands its rank a pre-copy: a pull that failed again, a sig that never came, a rank
    without a gen source, a page its gen_end did not name, no puller left."""
    p = Pool(gen_writeback=mode, pullers=("m0",), quiet_s=0.0, max_attempts=2)
    if cause == "unreadable":  # (rank 0 says hello again, naming no gen source)
        p.ask(
            {
                "op": "hello",
                "peer": "gen0",
                "role": "gen",
                "machine": "m1",
                "instance": "g",
                "rank": 0,
                "numa": 0,
                "fingerprint": FP,
            }
        )
    c = chain("r1", 8)
    p.lookup("r1", c)
    b, _ = p.bind("r1", 0)
    p.sign("r1", c, 0, 4 if cause == "sig_timeout" else 8)
    p.win("r1", b["write"])
    p.handoff("r1", c, 0)
    pages = list(range(50, 58))
    if cause == "unheld":
        pages[5] = -1
    p.gen_end("r1", generation=3, pages={"1": pages})
    if mode == "pull_lazy":  # (short of room: its chain selected for its pulls)
        p.send(
            {
                "op": "room",
                "peer": "gen0",
                "total_pages": 100,
                "free_pages": 5,
                "need_pages": 0,
                "held_finished_pages": 8,
                "win_total_pages": 0,
                "win_free_pages": 0,
                "win_need_pages": 0,
                "win_held_finished_pages": 0,
                "held_finished": 1,
            }
        )
    plans = [p.plan("r1")]
    if cause == "after_retry":
        for _ in range(2):
            m = [x for x, _ in pulls(p) if x["source"]["pages"][0] == 50][-1]
            landed(p, m, how="failed", ok=False)
            plans.append(p.plan("r1"))
    elif cause == "sig_timeout":
        p.tick(p.d.sig_wait_s + 0.1)
    elif cause == "no_puller":
        p.d.peer_gone("mv:m0")
    plans.append(p.plan("r1"))
    assert all(not x["tasks"] for x in plans), plans
    lost = {
        "after_retry": "pull_lost_after_retry_blocks",
        "sig_timeout": "pull_lost_sig_timeout_blocks",
        "unreadable": "pull_lost_unreadable_blocks",
        "unheld": "pull_lost_unheld_blocks",
        "no_puller": "pull_lost_no_puller_blocks",
    }[cause]
    if mode == "pull_lazy" and cause == "sig_timeout":
        lost = "lazy_sig_timeout"  # (its held chains: `_lazy_check`)
    assert p.d.counts.get(lost), p.d.counts
    assert p.unit(c, 8) is None  # its end is void: the next turn recomputes what was lost


# ---------------------------------------------------------------------------------------------------------------
# a pull task of several segments, a verdict per part


@pytest.mark.parametrize("parts", [True, False])
def test_a_multi_part_pull_lands_each_part_on_its_own_verdict(parts):
    """pull_parts on and m0's mover saying pull_parts: r1's 3 segments go in one pull order, `parts` naming each
    ([first, count]), its pages, source pages and signatures back to back, its timeout grown by its bytes. The
    landed's verdict per part: the first and the last read and ok -> the host's; the middle one refused -> pulled
    again alone. A mover that does not say pull_parts gets a segment a task, as before."""
    p = pool(pull_parts=True)
    p.ask(
        {
            "op": "hello",
            "peer": "mv:m0",
            "role": "mover",
            "machine": "m0",
            "fingerprint": FP,
            "export": dict(export("m0", 2, 64), writeback=True, pull_parts=parts),
        }
    )
    c = handed(p, "r1", n=12)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 62))})
    orders = pulls(p)
    if not parts:
        assert len(orders) == 3 and not any("parts" in m for m, _ in orders)
        return
    ((m, payload),) = orders
    assert m["parts"] == [[0, 4], [4, 4], [8, 4]] and len(m["pages"]) == 12
    assert m["source"]["pages"] == list(range(50, 62)) and kp.unpack_u64(payload) == [
        sig_of(c[i * H : (i + 1) * H]) for i in range(12)
    ]
    assert m["timeout_s"] > p.d._pull_timeout_s() and p.d.counts["pull_parts_segments"] == 3
    p.box.clear()
    p.send(
        {
            "op": "landed",
            "peer": "mv:m0",
            "task": m["task"],
            "rid": "r1",
            "version": m["version"],
            "group": m["group"],
            "pages": 12,
            "pull": "refused",
            "ok": False,
            "mismatch": [],
            "mismatch_pages": 0,
            "bad": [],
            "bad_pages": 0,
            "nonfinite": 0,
            "regions": [["e4m3", 0]],
            "read_s": 0.01,
            "mover": "m0",
            "parts": [
                [0, 4, "read", True, 0],
                [4, 4, "refused", False, 0],
                [8, 4, "read", True, 0],
            ],
        }
    )
    assert (
        p.seg(c, 0).owner == "host" and p.seg(c, 4).owner == "gen" and p.seg(c, 8).owner == "host"
    )
    assert p.d.counts["pull_part_refused"] == 1 and p.d.counts["pull_landed"] == 1
    again = [x for x, _ in pulls(p)]
    assert [x["source"]["pages"] for x in again] == [[54, 55, 56, 57]] and p.d.orphan_bytes() == 0


@pytest.mark.parametrize("when", ["queued", "landed"])
def test_a_second_queue_entry_of_a_segment_never_pulls_it_twice(when):
    """A segment queued twice (a gen move's or load-is-move's stale entry on the old rank's queue and its new rank's):
    the entry that comes second is popped -- while the first pull is in flight (pull_dup_queued), or once it landed
    (pull_dup_landed) --, never a second pull order."""
    p = pool()
    c = handed(p)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    orders = pulls(p)
    assert len(orders) == 2
    if when == "landed":
        landed(p, orders[0][0])
        assert p.seg(c, 0).owner == "host"
    p.d._pull_queue.setdefault("g/0", deque()).append(p.seg(c, 0))  # (a stale second entry)
    p.tick(0.0)
    assert (
        len(pulls(p)) == 2
        and p.d.counts.get(f"pull_dup_{when}") == 1
        and p.d.counts.get(f"pull_dup_{when}_blocks") == 4
    )
    assert not p.d.counts.get("pull_dup_landed" if when == "queued" else "pull_dup_queued")
