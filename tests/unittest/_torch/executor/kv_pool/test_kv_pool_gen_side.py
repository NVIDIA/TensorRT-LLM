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
"""The generation side of the unified KV pool (kv_pool/gen_side.py) on CPU, against the real in-process Directory
and a mover that checks every landing with the real Mover over the arenas' bytes (gen_fakes.GenWorld):
- end to end: hand-off, the pre-copy plan when due, copy-engine D2H straight into the planned grains (this machine's
  own arena: no write crosses machines), `copied`, the mover's checks, `landed`, the pages freed; a refused landing
  retried on new grains while the pages are kept (I2); an exit that bypasses the hold caught by the audit; a task
  planned into another machine's arena refused;
- stream order, each wait with the ablation that must fail: `copied` only after the batch's copies ran, a page freed
  only after its landing;
- holds end only by `landed`: never on a timer; a row about an earlier plan's task (a stale version) changes nothing
  (I1);
- the per-step quota: the same on every rank of an instance whatever its load, holds or deficits (I9), and the
  executor's work per step bounded, counted by calls;
- the schedule: a long decode's pre-copy starts at its finish less its bytes over the quota less the lead, re-checked
  as the measured rate moves; a short decode starts at once;
- admission: a refused admission's deficit reorders the held tails (earliest landing first), drops none, changes no
  quota;
- the free-path audit, every exit: finished, cancelled, error (pre-copied through the hold), transfer timeout and
  not-received (`lost`, nothing copied), a free that bypasses the hold (caught, `lost`, counted; strict raises),
  dummies (never registered), speculative rollback (pages past the prompt's full blocks are never read), shutdown
  (what did not land is `lost`)."""

__extra_import_path__ = ["."]

from types import SimpleNamespace

import numpy as np
import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import FA, SEG, WIN  # noqa: E402
from gen_fakes import CTX_MACHINE, GEN_MACHINE, PAGE, STEP_S, GenWorld, gs, kp  # noqa: E402

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        w = GenWorld(**kw)
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def landed_all(w, rid):
    """Every block of `rid` is host-owned and its arena bytes are what the request's pages held at hand-off."""
    got = w.landed_bytes(rid)
    return sorted(got) == list(range(len(w.data[rid]))) and all(
        got[b] == d for b, d in enumerate(w.data[rid])
    )


# ---------------------------------------------------------------------------------------------------------------
# end to end


def test_end_to_end_hand_off_plan_copied_landed_release_with_a_retry_and_a_bypassing_exit(world):
    w = world(pages_per_step=4, lead_s=0.1)
    req = w.request(
        7, blocks=10, max_new=40
    )  # a 2 s decode: its pre-copy is due 1.6 s after the hand-off
    w.receive(req)
    w.movers[
        "m1"
    ].corrupt = 1  # the first check on this machine finds a page one bit off: refused, retried
    w.step(20)
    assert not w.clients[0].ops("precopy_plan")  # not due yet: no grain is reserved before it is
    w.until(lambda: landed_all(w, 7))
    plans = w.clients[0].ops("precopy_plan")
    assert plans and all(
        set(p) == {"rid", "gen", "pages", "step_s", "tok_per_step", "step_windows"} for p in plans
    )
    assert all(p["step_windows"] == [] for p in plans)  # no quiet schedule: no windows
    assert plans[0]["gen"] == ["g", 0, 7]
    machines = {
        t[4] for _, m in w.router.log if m.get("op") == "precopy_plan" for t in m.get("tasks", ())
    }
    assert machines == {GEN_MACHINE}  # this machine's own arena only
    assert w.pool.counts.get("landed_retry", 0) >= 1 and w.d.counts.get("refused_mismatch", 0) >= 1
    assert w.violations() == [] and w.kvms[0].early == []
    assert w.terminate(req) and w.kvms[0].freed  # everything landed: freed at its end, no hold
    w.pool.pump()  # the pool thread tells the directory
    assert w.clients[0].ops("gen_end")[-1] == {
        "rid": "7",
        "gen": ["g", 0, 7],
        "generation": 1,
        "pages": {},
    }
    assert w.pool.counts.get("held", 0) == 0 and "7" in w.d.tombs

    # A second request leaves through a path that bypasses the hold: the audit finds it, it reports `lost`.
    req2 = w.request(8, blocks=6, max_new=400)
    w.receive(req2)
    w.step(2)
    w.kvms[0].free(8)  # e.g. a direct free_resources
    w.step(int(gs.AUDIT_PERIOD_S / 0.05) + 1)
    assert w.pool.counts["freed_untaken"] == 1 and w.pool.counts["audit_violations"] == 1
    lost = w.clients[0].ops("lost")
    assert lost == [{"rid": "8", "why": "freed_untaken", "side": "gen", "drained": True}]
    assert "8" in w.d.tombs and not w.pool.take(
        req2, w.kvms[0]
    )  # its end later: as usual, nothing twice
    w.pool.pump()
    assert len(w.clients[0].ops("lost")) == 1


def test_the_gen_stats_line_counts_the_cumem_calls_made_since_the_pool_started_serving(world):
    """A generation rank maps its own machine's arena at its pool's start and nothing after: its stats line carries
    the process's cuMem calls since start_gen_pool took the counts (arena.cumem_calls)."""
    from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka

    w = world()
    assert w.pool.stats()["cumem_serving"] is None
    w.pool.cumem_at_start = ka.cumem_calls()
    ka.tally("import_handle")
    assert (
        w.pool.stats()["cumem_serving"]["import_handle"] == 1
        and w.pool.stats()["cumem_serving"]["map"] == 0
    )


def test_a_request_ending_before_its_copies_landed_is_held_until_landed_then_released(world):
    w = world(pages_per_step=2, lead_s=0.0)
    req = w.request(9, blocks=8, max_new=2)  # a short decode: due at once, 4 steps of copies
    w.receive(req)
    w.step(1)
    assert w.pool.counts["short"] == 1 and w.clients[0].ops("precopy_plan")
    assert not w.terminate(req)  # it ends now: held
    assert w.pool.holds_pages() and w.pool.counts["held"] == 1
    w.until(lambda: w.freed_rids)
    assert w.freed_rids == [9] and landed_all(w, 9) and w.kvms[0].early == []
    assert w.pool.counts["released"] == 1 and not w.pool.holds_pages()


# ---------------------------------------------------------------------------------------------------------------
# stream order: each wait, and its ablation that must fail


@pytest.mark.parametrize("guarded", [True, False])
def test_copied_goes_out_only_after_the_batch_s_copies_ran(world, guarded, monkeypatch):
    """The step's batch is queued on the stream; its copies run only when an event after them is waited for. `copied`
    from `then` reaches the mover after they ran; sent at the submit (the ablation) the mover reads the grains while
    the copies still have to write them -- the landing does not match the writer and is refused."""
    if not guarded:
        submit = gs.D2HPush._submit

        def eager(self, copier, plan, *, then):
            ticket = submit(self, copier, plan, then=lambda t: None)
            then(ticket)
            return ticket

        monkeypatch.setattr(gs.D2HPush, "_submit", eager)
    w = world(pages_per_step=4, lead_s=0.0)
    req = w.request(11, blocks=4, max_new=1)
    w.receive(req)
    w.step(3)
    first = w.movers["m0"].results[:1] + w.movers["m1"].results[:1]
    assert first
    if guarded:
        assert w.violations() == [] and all(r["ok"] for r in first) and landed_all(w, 11)
    else:
        reads = [v for v in w.violations() if v[0] == "cpu read"]
        assert (
            reads and not all(r["ok"] for r in first) and w.d.counts.get("refused_mismatch", 0) >= 1
        )


@pytest.mark.parametrize("guarded", [True, False])
def test_a_page_is_freed_only_after_its_landing(world, guarded, monkeypatch):
    """A request ends while its landing checks are still out (and the first one is refused). Held until `landed`,
    its pages are there for the retry; released once its copies ran (the ablation), they are freed while the
    directory still needs them, the next owner writes over them, and the retry copies the wrong bytes."""
    if not guarded:
        monkeypatch.setattr(gs.GenPool, "_releasable_locked", lambda self, st: st.inflight == 0)
    w = world(pages_per_step=8, lead_s=0.0)
    req = w.request(12, blocks=4, max_new=1)
    w.receive(req)
    w.movers["m0"].hold = w.movers["m1"].hold = True
    w.movers["m0"].corrupt = w.movers["m1"].corrupt = 1
    w.step(2)  # planned, copied; the checks wait
    assert w.pool.counts.get("copied_sent", 0) >= 1
    freed_now = w.terminate(req)
    for _ in range(40):
        for m in w.movers.values():
            m.hold = False
            m.release()
        w.step()
    if guarded:
        assert not freed_now and w.kvms[0].early == [] and landed_all(w, 12)
        assert w.pool.counts["landed_retry"] >= 1 and w.pool.counts["released"] == 1
    else:
        assert w.kvms[0].early and not landed_all(w, 12)


def test_a_task_left_unretired_when_its_request_goes_is_reported_drained(world):
    """A backstop (the integrated DEP16 world): the directory gave every block of a planned task up with tid-0 rows
    instead of the task's own -- those rows only mark the blocks done, the task is never retired. When the request
    goes (all its blocks done: freed at its end) its unretired tasks are reported drained, so their grains are not
    quarantined to this rank for good; nothing of them can still write."""
    w = world(pages_per_step=1, lead_s=0.0, task_pages=4)
    req = w.request(99, blocks=8, max_new=1)
    w.receive(req)
    w.pool.pump()  # planned and built: queued, nothing issued yet
    st = w.pool._reqs[99]
    tids = sorted(st.tasks)
    assert tids and all(t.state in ("planned", "queued") for t in st.tasks.values())
    w.pool.on_directory_message(
        {"op": "landed", "rid": "99", "tasks": [[0, 0, 8, False, False]]}
    )  # tid 0
    assert not st.pending() and all(t.state in ("planned", "queued") for t in st.tasks.values())
    assert w.terminate(req)  # every block done: freed at its end
    w.pool.pump()
    drained = [f for f in w.clients[0].ops("copied") if f.get("rid") == "99" and "drained" in f]
    assert drained == [{"rid": "99", "drained": tids}] and w.pool.counts[
        "drained_at_forget"
    ] == len(tids)
    assert not any(t.state in ("planned", "queued") for t in st.tasks.values())


def test_a_request_gone_after_its_hand_off_drains_every_task_once_its_copies_ran(world):
    """Something else kills the request after its hand-off (here its context rank's `lost`) while this rank has one
    task issued -- its copies queued, not run -- and one planned. The directory settles them by quarantining their
    grains to this rank and answers `gone`; `gone` never sends `lost`. Every task this rank had is owed one drain:
    exactly one drained report names both, and only once the issued copy ran."""
    w = world(pages_per_step=4, lead_s=0.0, task_pages=4)
    req = w.request(121, blocks=8, max_new=1)
    w.receive(req)
    w.pool.pump()  # planned: two tasks of 4 pages
    st = w.pool._reqs[121]
    tids = sorted(st.tasks)
    assert len(tids) == 2
    w.pool.release_ready()  # the step's batch: the first task's 4 pages
    w.pool.pump_copies(wait=False)  # issued, not run
    assert st.inflight == 1 and {t.state for t in st.tasks.values()} == {"issued", "queued"}
    w.router.post(
        {"op": "lost", "peer": "ctx0", "rid": "121", "why": "test", "side": "ctx", "drained": True}
    )
    assert not w.terminate(req)  # it ends: its gen_end hears gone
    w.pool.pump()

    def drained():
        return [f for f in w.clients[0].ops("copied") if f.get("rid") == "121" and "drained" in f]

    assert (
        w.pool.counts["gen_end_gone"] == 1 and drained() == []
    )  # a copy is still in flight: not yet
    w.pool.pump_copies(wait=True)  # the issued copy ran
    w.pool.pump()
    assert (
        drained() == [{"rid": "121", "drained": tids}] and w.pool.counts["drained_after_gone"] == 2
    )
    w.step(3)
    assert len(drained()) == 1 and w.freed_rids == [121] and w.violations() == []


# ---------------------------------------------------------------------------------------------------------------
# holds: only `landed` ends them


def test_a_hold_is_never_released_by_a_timer_only_by_landed(world):
    w = world(pages_per_step=8, lead_s=0.0, check_timeout_s=1e9, plan_due_s=1e9)
    req = w.request(13, blocks=4, max_new=1)
    w.receive(req)
    w.movers["m0"].hold = w.movers["m1"].hold = True
    w.step(2)
    assert not w.terminate(req) and w.pool.holds_pages()
    w.step(30, dt=5.0)  # 150 s: past the hold alarm
    assert (
        w.pool.counts["hold_alarms"] == 1 and not w.pool.holds_pages()
    )  # reported, no longer "coming back"
    assert w.pool.counts.get("released", 0) == 0 and w.kvms[0].freed == []
    for m in w.movers.values():
        m.hold = False
        m.release()
    assert w.step() == [
        13
    ]  # landed now (the checks ran at the release): freed at the next iteration
    assert w.kvms[0].early == [] and landed_all(w, 13)


def test_a_landed_row_about_an_earlier_plan_or_before_the_copies_changes_nothing(world):
    """I1 on this side: a row naming a task this rank does not have now (an earlier plan's, retired by a refusal: a
    stale version of those blocks' plan) and an ok row for a task whose copies have not all run are both ignored;
    only the current task's landing ends the hold."""
    w = world(pages_per_step=8, lead_s=0.0, task_pages=8)
    req = w.request(14, blocks=4, max_new=1)
    w.receive(req)
    for m in w.movers.values():
        m.corrupt = 1  # the first landing is refused: a second plan, a new task
    w.until(lambda: w.pool.counts.get("landed_retry"))
    for m in w.movers.values():
        m.corrupt, m.hold = 0, True  # the second task's check waits

    def planned():
        return [
            t[0]
            for _, m in w.router.log
            if m.get("op") == "precopy_plan"
            for t in m.get("tasks", ())
        ]

    w.until(lambda: len(planned()) == 2 and w.pool.counts.get("copied_sent", 0) == 2)
    old, new = planned()
    assert not w.terminate(req)
    w.pool.on_directory_message(
        {"op": "landed", "rid": "14", "tasks": [[old, 0, 4, True, False]]}
    )  # stale
    w.step(2)
    assert w.pool.counts["landed_stale"] == 1 and w.kvms[0].freed == [] and w.pool.holds_pages()
    st = w.pool._held[14]
    st.tasks[
        new
    ].state = "issued"  # as if its last copies were still queued: an ok row now is too early
    w.pool.on_directory_message({"op": "landed", "rid": "14", "tasks": [[new, 0, 4, True, False]]})
    assert w.pool.counts["landed_early"] == 1 and st.pending() == 4
    st.tasks[new].state = "copied"
    for m in w.movers.values():
        m.hold = False
        m.release()
    w.until(lambda: w.freed_rids)
    assert w.freed_rids == [14] and w.kvms[0].early == [] and landed_all(w, 14)


def test_an_unanswered_plan_is_asked_again_and_never_read_as_absent(world):
    w = world(pages_per_step=4, lead_s=0.0)
    req = w.request(15, blocks=4, max_new=1)
    w.clients[0].down = True  # the directory does not answer: "unknown"
    w.receive(req)
    w.step(4)
    assert w.pool.counts["plan_unknown"] >= 2
    assert not w.terminate(req)  # nothing known about its blocks: all of them are kept
    w.step(3)
    assert w.kvms[0].freed == [] and w.pool.holds_pages()
    w.clients[0].down = False
    w.until(lambda: w.freed_rids)
    assert w.freed_rids == [15] and w.kvms[0].early == [] and landed_all(w, 15)


def test_a_plan_that_leaves_pages_is_asked_again_once_its_copies_ran(world):
    """Arenas too small for the chain: the plan leaves pages (`left`); the next ask goes out only after every copy of
    the first plan ran. With no room left and nothing evictable the directory's valve gives the unit up: the pages
    come back through its `landed` rows (task 0), never through a timer, and none is freed while still needed."""
    w = world(pages_per_step=16, lead_s=0.0, segments=1, slots=128, task_pages=8)
    req = w.request(81, blocks=80, max_new=1)
    w.receive(req)
    w.step(1)
    answers = [m for d, m in w.router.log if d == "gen0" and m.get("op") == "precopy_plan"]
    assert answers[0]["status"] == "ok" and answers[0]["left"] > 0
    first = [t[0] for t in answers[0]["tasks"]]
    assert not w.terminate(req)
    w.until(lambda: w.freed_rids)
    calls = w.clients[0].calls
    second = [i for i, (op, _) in enumerate(calls) if op == "precopy_plan"][1]
    copied = {t for op, f in calls[:second] if op == "copied" for t in f.get("tasks", ())}
    assert copied >= set(
        first
    )  # the first plan's copies all ran (and were reported) before the next ask
    assert w.freed_rids == [81] and w.kvms[0].early == [] and w.pool.counts["given_up_blocks"] > 0


# ---------------------------------------------------------------------------------------------------------------
# the per-step quota (I9) and the executor's work per step


def test_the_per_step_quota_is_the_same_on_every_rank_whatever_its_load(world):
    w = world(ranks=16, pages_per_step=4, lead_s=0.0, segments=16)
    batches = {
        r: [] for r in range(16)
    }  # pages of each step's batch, as the data path is handed them
    for r, pool in enumerate(w.pools):

        def counting(pieces, r=r, submit=pool.path.submit):
            batches[r].append(sum(hi - lo for _, lo, hi in pieces))
            return submit(pieces)

        pool.path.submit = counting
    rid = 100
    for r in range(
        16
    ):  # different loads: 1-4 requests, 24-32 pages a rank, some ended (held tails)
        for k in range(1 + r % 4):
            rid += 1
            req = w.request(rid, blocks=24 // (1 + r % 4) + (r % 3), rank=r, max_new=1)
            w.receive(req, r)
            if r % 2 and k == 0:
                w.terminate(req, r)
    for step in range(6):
        for r in (3, 7, 11):
            w.pools[r].report_deficit(0, 50 + step)  # refused admissions on some ranks
        w.step()
    quotas = {p.step_pages_now for p in w.pools}
    assert quotas == {4}  # the directory's quota_bps over the nominal step, nothing per rank
    assert all(n <= 4 for b in batches.values() for n in b)
    for i in range(
        1, 5
    ):  # every rank had more queued than a step's quota: each step carried exactly the quota
        assert {b[i] for b in batches.values()} == {4}, {r: b[:6] for r, b in batches.items()}
    assert w.pools[3].counts["deficit_reports"] == 6


def test_the_executor_does_bounded_work_per_step_counted_by_calls(world, monkeypatch):
    """`release_ready` never talks to the directory, never touches a request one by one (outside the audit, once a
    second), and hands at most one batch of at most MAX_PIECES slices per step -- with 1 live request or 40."""
    inside = []
    calls = {"directory": 0, "per_request": 0}
    for name in ("finish_eta", "expected_decode_s"):
        real = getattr(gs.DecodeModel, name)
        monkeypatch.setattr(
            gs.DecodeModel,
            name,
            lambda self, req, real=real: (
                calls.__setitem__("per_request", calls["per_request"] + bool(inside)),
                real(self, req),
            )[1],
        )
    pending = gs._Req.pending
    monkeypatch.setattr(
        gs._Req,
        "pending",
        lambda self: (
            calls.__setitem__("per_request", calls["per_request"] + bool(inside)),
            pending(self),
        )[1],
    )
    per_step = {}
    for live in (1, 40):
        w = world(pages_per_step=4, lead_s=0.0, segments=16, slots=128)
        for c in w.clients:
            for name in ("request", "send"):
                real = getattr(c, name)
                setattr(
                    c,
                    name,
                    lambda *a, real=real, **k: (
                        calls.__setitem__("directory", calls["directory"] + bool(inside)),
                        real(*a, **k),
                    )[1],
                )
        for rid in range(1, live + 1):
            w.receive(w.request(rid, blocks=2, max_new=1000 if rid > 1 else 1))
        w.step(2)
        real_ready = w.pool.release_ready
        pieces = []

        def ready():
            inside.append(1)
            try:
                return real_ready()
            finally:
                inside.pop()
                pieces.append(w.pool.path.pending())

        w.pool.release_ready = ready
        w.pool._audit_at = w.t + 1e6  # measure the steps without the once-a-second audit
        calls.update(directory=0, per_request=0)
        submits = w.copiers[0].stats["submits"]
        w.step(10)
        per_step[live] = (dict(calls), w.copiers[0].stats["submits"] - submits)
        assert all(p is None or len(p) <= gs.MAX_PIECES for p in pieces)
    assert per_step[1][0] == per_step[40][0] == {"directory": 0, "per_request": 0}
    assert per_step[1][1] <= 10 and per_step[40][1] <= 10  # at most one batch a step


def test_the_measured_step_goes_with_every_plan_and_never_sizes_the_quota(world):
    """`step_s` (the nominal until a step was measured) and `tok_per_step` go with every `precopy_plan`; they time the
    schedule only. Without an epoch from the directory the step quota stays the fallback, whatever the steps."""
    w = world(pages_per_step=4, lead_s=0.0)
    w.receive(w.request(91, blocks=4, max_new=1))
    w.step(1, dt=STEP_S / 2)  # the first tick only starts the clock
    first = w.clients[0].ops("precopy_plan")[0]
    assert first["step_s"] == pytest.approx(STEP_S) and first["tok_per_step"] == pytest.approx(1.0)
    w.step(20, dt=STEP_S / 2)  # steps half as long as the nominal one
    w.receive(w.request(92, blocks=4, max_new=1))
    w.step(1, dt=STEP_S / 2)
    later = w.clients[0].ops("precopy_plan")[-1]
    assert later["rid"] == "92" and later["step_s"] == pytest.approx(STEP_S / 2)
    w.step(1, dt=STEP_S / 2)
    # the rank derives no quota of its own: it runs the directory's epoch, which the directory sized from the
    # shortest step the instance's ranks reported (protocol.FIELDS precopy_plan)
    units, epoch = w.d._quota["g"]
    assert (w.pool.quota_epoch, w.pool.step_pages_now) == (epoch, units) and epoch >= 1


def test_every_rank_takes_the_directory_s_step_quota_by_epoch_and_an_older_one_never_reverts_it(
    world,
):
    """I9 with the directory's epochs: 16 ranks whose steps measure 0-15 % apart report different `step_s`; the
    answers bring the instance's quota epochs out of order (each rank its own order). A rank applies the highest epoch
    it was answered, at its next tick and never within a step; an older or equal epoch answered later changes
    nothing; once every rank holds the same epoch, every rank's pages per step are the same."""
    ranks = 16
    w = world(
        ranks=ranks,
        pages_per_step=4,
        lead_s=0.0,
        segments=16,
        clock_scales=[1 + 0.01 * r for r in range(ranks)],
    )
    quota = {
        1: 2 * PAGE,
        2: 6 * PAGE,
        3: 3 * PAGE,
    }  # the directory's per-step bytes by epoch: up, then down
    orders = [[2, 1, 3, 2] if r % 2 else [1, 3, 2, 1] for r in range(ranks)]
    answered = {r: [] for r in range(ranks)}
    for r, client in enumerate(w.clients):

        def hook(op, answer, r=r, left=list(orders[r])):
            if op == "precopy_plan" and answer.get("status") == "ok" and left:
                epoch = left.pop(0)
                answered[r].append(epoch)
                answer = dict(answer, quota_epoch=epoch, quota_bytes=quota[epoch])
            return answer

        client.answer_hook = hook
    w.step(25)  # every rank has measured its steps
    rid = 300
    for _ in range(4):  # a round: one short request on every rank, one answer each
        before = {r: (p.quota_epoch, p.step_pages_now) for r, p in enumerate(w.pools)}
        for r in range(ranks):
            rid += 1
            w.receive(w.request(rid, blocks=2, rank=r, max_new=1), r)
            w.pools[r].pump()  # the answer is in: nothing changes within this step
            assert (w.pools[r].quota_epoch, w.pools[r].step_pages_now) == before[r]
        w.step(1)  # the next tick applies the highest epoch answered so far
        for r, pool in enumerate(w.pools):
            assert (
                pool.quota_epoch == max(answered[r])
                and pool.step_pages_now == quota[max(answered[r])] // PAGE
            )
    assert all(answered[r] == orders[r] for r in range(ranks))
    assert {p.quota_epoch for p in w.pools} == {3} and {p.step_pages_now for p in w.pools} == {3}
    assert all(
        p.counts["quota_stale_answers"] == 2 for p in w.pools[1::2]
    )  # 1 after 2, 2 after 3: no revert
    assert all(p.counts["quota_stale_answers"] == 2 for p in w.pools[0::2])  # 2 after 3, 1 after 3
    sent = {round(c.ops("precopy_plan")[-1]["step_s"], 6) for c in w.clients}
    assert len(sent) == ranks  # every rank reported its own step; the quota is the instance's


def test_a_task_planned_into_another_machine_s_arena_is_refused_and_its_blocks_asked_again(world):
    """No write crosses machines. A plan answer naming the context machine's arena is refused before
    anything is copied: counted, `copied` failed then drained for it (the directory quarantines its grains, then
    frees them), its blocks kept and asked again; the next plan (this machine's) lands and nothing is freed early."""
    w = world(pages_per_step=4, lead_s=0.0, task_pages=4)
    rewritten = []

    def hook(op, answer):
        if op == "precopy_plan" and answer.get("tasks") and not rewritten:
            rewritten.extend(t[0] for t in answer["tasks"][:1])
            answer = dict(
                answer,
                tasks=[
                    [*t[:4], CTX_MACHINE, *t[5:]] if t[0] in rewritten else t
                    for t in answer["tasks"]
                ],
            )
        return answer

    w.clients[0].answer_hook = hook
    req = w.request(96, blocks=8, max_new=1)
    w.receive(req)
    assert not w.terminate(req)
    w.until(lambda: w.freed_rids)
    assert w.freed_rids == [96] and landed_all(w, 96) and w.kvms[0].early == []
    assert w.pool.counts["remote_task_refused"] == 1 and w.violations() == []
    sent = [
        f
        for op, f in w.clients[0].calls
        if op == "copied" and rewritten[0] in (f.get("failed", []) + f.get("drained", []))
    ]
    assert sent == [{"rid": "96", "failed": rewritten}, {"rid": "96", "drained": rewritten}]
    assert not any(
        t == rewritten[0] for f in w.clients[0].ops("copied") for t in f.get("tasks", ())
    )
    ctx_arena = [
        w.m0.address(kp.Grains(CTX_MACHINE, 0, seg, 0, 1)) for seg in range(4)
    ]  # its 4 segments
    assert not any(
        a <= d < a + SEG for a in ctx_arena for st in w.streams for d, _, _, _ in st.issued
    )


def test_quiet_windows_stop_every_rank_s_copies_by_the_wall_clock_and_their_medians_go_with_the_plans(
    world,
):
    """The budget's baseline: an epoch's answer carries `quiet` [period_s, quiet_s, t0]; at
    every tick where (time.time() - t0) mod period_s < quiet_s the step quota is 0 on every rank at once -- by the wall
    clock, not the rank's own step clock (here 0-6 % apart) -- whatever is queued; the other steps carry the quota.
    Each step's time goes into the window of the tick that started it, split quiet / active; completed windows go
    with the next `precopy_plan` (`step_windows`), each once, with the medians of their steps."""
    ranks, period, quiet_s, t0 = (
        4,
        1.0,
        0.2,
        100.0,
    )  # 1 s windows from the world's start, the first 0.2 s quiet
    w = world(
        ranks=ranks,
        pages_per_step=2,
        lead_s=0.0,
        segments=24,
        slots=160,
        clock_scales=[1 + 0.02 * r for r in range(ranks)],
    )

    def is_quiet(t):
        return (t - t0) % period < quiet_s

    for client in w.clients:
        client.answer_hook = (
            lambda op, answer: dict(
                answer, quota_epoch=1, quota_bytes=2 * PAGE, quiet=[period, quiet_s, t0]
            )
            if op == "precopy_plan" and answer.get("status") == "ok"
            else answer
        )
    batches = {r: [] for r in range(ranks)}  # the wall time of each batch's tick
    for r, copier in enumerate(w.copiers):

        def counting(
            dsts, srcs, sizes, *, page_ends=None, source=None, then=None, r=r, submit=copier.submit
        ):
            batches[r].append(w.t)
            return submit(dsts, srcs, sizes, page_ends=page_ends, source=source, then=then)

        copier.submit = counting
    reqs = []
    for r in range(ranks):  # an ended request on every rank: copies queued for many steps
        reqs.append(w.request(600 + r, blocks=130, rank=r, max_new=1))
        w.receive(reqs[-1], r)
        assert not w.terminate(reqs[-1], r)
    ticks = []
    for _ in range(
        70
    ):  # 3.5 windows; a step after a quiet tick measures 40 ms, after an active one 50 ms
        w.step(1, dt=0.04 if ticks and is_quiet(ticks[-1]) else 0.05)
        ticks.append(w.t)
    applied = ticks[
        1:
    ]  # the first plans' answers came in during the first step: the schedule holds from the next
    quiet_ticks = [t for t in applied if is_quiet(t)]
    assert len(quiet_ticks) >= 12 and all(
        not any(abs(b - t) < 1e-9 for b in batches[r]) for r in range(ranks) for t in quiet_ticks
    )  # no rank copies when quiet
    for r in range(ranks):  # ... and every active step carries the quota while work is queued
        missing = [
            round(t, 3)
            for t in applied
            if not is_quiet(t) and not any(abs(b - t) < 1e-9 for b in batches[r])
        ]
        assert missing == [], (r, missing, w.pools[r].counts)
    assert all(p.counts["quiet_steps"] == len(quiet_ticks) for p in w.pools)
    for r in range(
        ranks
    ):  # a new request on every rank: its plan brings the windows completed since the last
        w.receive(w.request(700 + r, blocks=2, rank=r, max_new=1), r)
    w.step(1)
    for r, client in enumerate(w.clients):
        plans = client.ops("precopy_plan")
        rows = [row for p in plans for row in p["step_windows"]]
        assert [row[0] for row in rows] == [
            0,
            1,
            2,
        ]  # windows 0-2 complete (3 is running), each reported once
        scale = 1 + 0.02 * r
        for window, active_median, active_n, quiet_median, quiet_n in rows[1:]:
            assert quiet_n >= 4 and active_n >= 14
            assert quiet_median == pytest.approx(0.04 * scale) and active_median == pytest.approx(
                0.05 * scale
            )
        assert w.pools[r].counts["step_windows"] == 3
        # the pooled p99s go with each step_windows report (and only then), over every completed window's steps
        assert all(("pooled" in p) == bool(p["step_windows"]) for p in plans)
        pooled = [p["pooled"] for p in plans if p["step_windows"]][-1]
        assert pooled["windows"] == 3 and pooled["quiet_n"] == sum(row[4] for row in rows)
        assert pooled["active_n"] == sum(row[2] for row in rows)
        assert pooled["quiet_p99_s"] == pytest.approx(0.04 * scale) and pooled[
            "active_p99_s"
        ] == pytest.approx(0.05 * scale)
    pool = w.pools[
        0
    ]  # refused admissions on rank 0 while it still holds pages, from a quiet step on
    while not is_quiet(w.t):
        w.step(1, dt=0.05)
    assert pool.holds_pages()
    for _ in range(3):
        pool.report_deficit(0, 9)
        w.step(1, dt=0.05)
    w.step(1, dt=0.05)  # no refusal: the wait ends
    assert pool.counts["admission_waits"] == 1 and pool.counts["admission_waits_in_quiet"] == 1
    assert (
        pool.counts["admission_waits_in_quiet_steps"]
        == pool.counts["admission_held_quiet_steps"]
        >= 2
    )


# ---------------------------------------------------------------------------------------------------------------
# the schedule


def test_a_long_decode_starts_at_its_finish_less_bytes_over_quota_less_lead(world):
    w = world(pages_per_step=4, lead_s=1.0)
    req = w.request(
        16, blocks=8, max_new=200
    )  # 10 s of decode at 1 token / 50 ms step; 8 pages = 0.1 s of quota
    handed = w.t
    w.receive(req)
    checks = []
    while not w.clients[0].ops("precopy_plan"):
        checks.append(w.t)
        w.step()
    start = w.t - handed
    assert 10.0 - 0.1 - 1.0 - 2 * gs.RECHECK_S <= start <= 10.0 - 0.1 - 1.0 + 0.1
    assert len(w.pool.counts) and w.pool.counts.get("short", 0) == 0


def test_the_start_moves_earlier_when_the_measured_rate_does(world):
    w = world(pages_per_step=4, lead_s=1.0)
    req = w.request(17, blocks=8, max_new=200)
    handed = w.t
    w.receive(req)
    w.step(1)
    w.pool.model.tok_per_step = (
        2.0  # what finished requests showed (speculative decoding): half the steps
    )
    while not w.clients[0].ops("precopy_plan"):
        w.step()
    assert (
        w.t - handed <= 10.0 / 2 - 1.1 + 10.0 / 4
    )  # re-checked halfway: well before the 8.9 s first predicted


def test_a_request_ending_before_its_scheduled_check_asks_for_its_plan_in_one_chain(world):
    """A request has at most one plan ask due at a time, the earliest one asked for. A long decode's first check is
    due halfway to its pre-copy start; it ends long before that and stays held (its landings wait), and its end, the
    gen_end answer and that check each ask for its plan: one `precopy_plan` goes out and the other two are folded
    into it (counted), never a second chain of asks."""
    w = world(pages_per_step=4, lead_s=0.0)
    req = w.request(
        24, blocks=8, max_new=400
    )  # a 20 s decode: its first check ~10 s after the hand-off
    w.receive(req)
    w.step(2)
    assert not w.clients[0].ops("precopy_plan")
    w.movers[
        GEN_MACHINE
    ].hold = True  # its landings wait: it is still held when that check comes due
    assert not w.terminate(req)
    w.step(int(12.0 / STEP_S))
    assert len(w.clients[0].ops("precopy_plan")) == 1
    assert (
        w.pool.counts["plan_asks_folded"] == 2 and w.pool.counts["held"] == 1 and not w.freed_rids
    )
    w.movers[GEN_MACHINE].hold = False
    w.movers[GEN_MACHINE].release()
    w.until(lambda: w.freed_rids == [24])
    assert (
        landed_all(w, 24) and w.kvms[0].early == [] and len(w.clients[0].ops("precopy_plan")) == 1
    )


def test_while_its_plan_is_answered_wait_an_ended_request_asks_once_per_wait(world):
    """The same with its hand-off not at the directory yet: every ask is answered wait (as with no room), and the
    request's one chain asks once per wait (each step here), before and after its first check comes due -- its end,
    the gen_end answer and that check do not each keep a chain of asks going."""
    w = world(pages_per_step=4, lead_s=0.0)
    req = w.request(25, blocks=8, max_new=400, handoff=False)
    w.receive(req)
    w.step(2)
    assert not w.terminate(req)
    w.step(1)
    asked = len(w.clients[0].ops("precopy_plan"))
    steps = int(12.0 / STEP_S)  # past the first check
    w.step(steps)
    assert steps <= len(w.clients[0].ops("precopy_plan")) - asked <= steps + 1
    assert w.pool.counts["plan_wait"] >= steps and w.pool.counts["plan_asks_folded"] == 2
    w.handoff("25", 8, max_new=400)
    w.until(lambda: w.freed_rids == [25])
    assert landed_all(w, 25) and w.kvms[0].early == []


def plan_blocks(w, rid):
    """Every block the directory's plan answers gave this request's tasks, sorted."""
    return sorted(
        b
        for _, m in w.router.log
        if m.get("op") == "precopy_plan" and m.get("rid") == str(rid)
        for t in m.get("tasks", ())
        for b in range(t[2], t[2] + t[3])
    )


def test_a_short_decode_starts_at_once_and_the_directory_s_choice_says_what_is_copied(world):
    """A decode too short to pre-copy its chain within the quota starts its
    pre-copy at once (counted). What it copies is the directory's choice at the hand-off: inclusive (copy: true, the
    context side's valve) -- the host copies of what it resumed stay, only its new blocks are this rank's and nothing
    else is held; exclusive (a long decode, ended early here) -- all of them, the resumed ones moved."""
    w = world(pages_per_step=4, lead_s=0.0)
    first = w.request(18, blocks=8, max_new=1, session="s")
    w.receive(first)
    w.until(lambda: landed_all(w, 18))
    assert w.terminate(first)
    short = w.request(
        19, blocks=12, max_new=1, session="s", copy=True
    )  # resumes block 8, inclusive
    w.receive(short)
    w.step(1)
    assert w.pool.counts["short"] == 2 and plan_blocks(w, 19) == list(range(8, 12))
    w.until(lambda: not w.pool._reqs[19].pending())
    assert w.terminate(short)  # nothing else to hold
    w.pool.pump()
    long = w.request(20, blocks=16, max_new=400, session="s")  # a 20 s decode: exclusive
    w.receive(long)
    w.step(1)
    assert w.pool.counts["short"] == 2 and not w.terminate(
        long
    )  # it ends early: its whole chain is due now
    w.until(lambda: w.freed_rids[-1:] == [20])
    assert plan_blocks(w, 20) == list(range(16)) and landed_all(w, 20) and w.kvms[0].early == []


def test_an_inclusive_hand_off_leaves_this_rank_only_the_blocks_computed_for_this_turn(world):
    """Selective exclusivity's other case (`handoff.copy`, the context side's valve, makes a
    hand-off inclusive whatever the score; mode `copy` makes them all inclusive): the host copies of what the turn
    resumed stay, and this rank owns only the delta -- the blocks the context rank computed for this turn. Its plans
    name only those blocks; its copies read only their full-attention pages -- none of the resumed blocks, nothing of
    the window group (the new end's window snapshot is the context rank's write at bind, host-owned before the
    hand-off); its hold at the end covers only them; the resumed blocks keep their host grains throughout. The next
    turn's exclusive hand-off moves the whole chain: every block is this rank's to pre-copy."""
    w = world(pages_per_step=2, lead_s=0.0)
    first = w.request(41, blocks=8, max_new=1, session="t")
    w.receive(first)
    w.until(lambda: landed_all(w, 41))
    assert w.terminate(first)
    w.pool.pump()

    def host_runs(rid, lo, hi):
        c = w.chains[rid]
        return {
            s.start: s.host.wire()
            for s in w.d.segs.values()
            if s.owner == "host"
            and lo <= s.start < hi
            and s.key == c[s.start * kp.HASH_BYTES : (s.start + 1) * kp.HASH_BYTES]
        }

    before = host_runs(41, 0, 8)
    issued = len(w.streams[0].issued)
    req = w.request(
        42, blocks=12, max_new=400, session="t", copy=True
    )  # resumes block 8; a 20 s decode
    fa_slots = list(w.kvms[0].kv_cache_map[42].pages[FA])
    w.receive(req)
    w.step(2)
    assert not w.terminate(req)  # ends before its pre-copy came due: held
    w.pool.pump()
    hold = [
        m.get("hold")
        for d, m in w.router.log
        if d == "gen0" and m.get("op") == "gen_end" and m.get("rid") == "42"
    ]
    assert hold and hold[0] == [[8, 4]]  # only the delta is kept for the pool
    w.until(lambda: w.freed_rids[-1:] == [42])
    assert plan_blocks(w, 42) == list(range(8, 12))
    srcs = {src for _, src, _, _ in w.streams[0].issued[issued:]}
    delta = {a for b in range(8, 12) for a, _ in w.devices[0].regions(FA, fa_slots[b])}
    resumed = {a for b in range(8) for a, _ in w.devices[0].regions(FA, fa_slots[b])}
    window = {a for slot in range(w.devices[0].slots) for a, _ in w.devices[0].regions(WIN, slot)}
    assert srcs and srcs <= delta and not srcs & resumed and not srcs & window
    assert host_runs(42, 0, 8) == before and landed_all(w, 42) and w.kvms[0].early == []

    third = w.request(
        43, blocks=16, max_new=400, session="t"
    )  # exclusive: the host copies go, all of it is ours
    w.receive(third)
    w.step(1)
    assert not w.terminate(third)  # it ends early: its whole chain is due now
    w.until(lambda: w.freed_rids[-1:] == [43])
    assert plan_blocks(w, 43) == list(range(16)) and landed_all(w, 43) and w.kvms[0].early == []


# ---------------------------------------------------------------------------------------------------------------
# partial release while held (the KV cache's release_block_pages)


def test_a_held_request_releases_each_landed_range_and_keeps_only_its_tail_and_its_windows(world):
    """With release_block_pages on the KV cache: nothing is called while a request decodes, even when all of it
    landed meanwhile (it is then freed whole at its end); once a request is held after its decode, each landed range
    of its full-attention blocks is released at the next step -- one call per range, never a window group -- while the
    not-landed tail stays; the last range goes with the request's close, and nothing is called after it. Held pages
    fall as the ranges land; no page is released while the directory still needs it."""
    w = world(pages_per_step=4, lead_s=0.0, task_pages=4, partial_release=True)
    early = w.request(
        51, blocks=8, max_new=2
    )  # a short decode: all of it lands while it still decodes
    w.receive(early)
    cache = w.kvms[0].kv_cache_map[51]
    w.until(lambda: not w.pool._reqs[51].pending())
    assert cache.calls == [] and w.terminate(early) and cache.calls == [] and cache.closed

    req = w.request(52, blocks=12, max_new=1000)  # a long decode: nothing is copied before it ends
    w.receive(req)
    w.step(2)
    cache = w.kvms[0].kv_cache_map[52]
    assert cache.calls == [] and not w.terminate(req)  # held from here: 12 pages
    held = [w.pool._held_blocks]
    while w.freed_rids[-1:] != [52]:
        w.step()
        held.append(w.pool._held_blocks)
        assert len(held) < 40
    assert cache.calls == [
        (FA, 0, 4, 4),
        (FA, 4, 8, 4),
    ]  # the last range [8, 12) went with the close
    assert held[0] == 12 and 4 in held and held[-1] == 0 and held == sorted(held, reverse=True)
    assert cache.closed and w.kvms[0].early == [] and landed_all(w, 52)
    assert (
        w.pool.counts["partial_release_calls"] == 2 and w.pool.counts["partial_release_pages"] == 8
    )
    assert (
        w.pool.counts["partial_release_requests"] == 1
        and "landed_retry_partial" not in w.pool.counts
    )
    w.pool.on_directory_message(
        {"op": "landed", "rid": "52", "tasks": [[1, 0, 4, True, False]]}
    )  # after its close
    w.step(2)
    assert len(cache.calls) == 2  # nothing after the close (the fake cache raises on one)


def test_partial_release_waits_for_copies_in_flight_releases_what_is_not_this_rank_s_and_never_after_shutdown(
    world,
):
    """A held request whose pages a batch still reads waits a step; an inclusive hand-off's resumed blocks (never this
    rank's) go once its cache's last resize is past (RELEASE_AFTER_TICKS ticks after its end: the overlap executor
    resizes a request it just ended); after the pool's close nothing is released any more."""
    w = world(pages_per_step=4, lead_s=0.0, task_pages=4, partial_release=True)
    first = w.request(53, blocks=8, max_new=1, session="p")
    w.receive(first)
    w.until(lambda: landed_all(w, 53))
    assert w.terminate(first)
    w.pool.pump()
    turn = w.request(
        54, blocks=12, max_new=1000, session="p", copy=True
    )  # inclusive: [0, 8) stay on the host
    w.receive(turn)
    w.step(1)  # its plan names [8, 12) only: the rest is not this rank's
    cache = w.kvms[0].kv_cache_map[54]
    assert not w.terminate(turn)
    st = w.pool._held[54]
    st.inflight += 1  # as if a batch still read its pages
    for m in w.movers.values():
        m.hold = True  # (its own blocks [8, 12) do not land meanwhile)
    w.step(gs.RELEASE_AFTER_TICKS + 1)
    assert cache.calls == []  # waits
    st.inflight -= 1
    w.pool.release_ready()
    assert cache.calls[:1] == [(FA, 0, 8, 8)]  # the resumed blocks were never this rank's
    for m in w.movers.values():
        m.hold = False
        m.release()
    later = w.request(55, blocks=8, max_new=1000)
    w.receive(later)
    w.step(1)
    late_cache = w.kvms[0].kv_cache_map[55]
    assert not w.terminate(later)
    for m in w.movers.values():
        m.hold = True  # its landings come only after the shutdown
    w.step(2)
    w.pool.close()
    for m in w.movers.values():
        m.hold = False
        m.release()
    w.pool.release_ready()
    assert late_cache.calls == [] and w.kvms[0].early == []


# ---------------------------------------------------------------------------------------------------------------
# admission: the deficit reorders the held tails and drops none


@pytest.mark.parametrize("deficit", [False, True])
def test_a_refused_admission_copies_the_earliest_landing_tail_first_and_drops_none(world, deficit):
    w = world(pages_per_step=2, lead_s=0.0, task_pages=2)
    big = w.request(21, blocks=8, max_new=1000)  # long decodes: nothing pre-copied when they end
    small = w.request(22, blocks=2, max_new=1000)
    w.receive(big)
    w.receive(small)
    w.step(1)
    assert not w.clients[0].ops("precopy_plan")
    assert not w.terminate(big)  # ends first: 8 pages left
    w.step(1)
    assert not w.terminate(small)  # ends later: 2 pages left
    w.pool.pump()
    if deficit:
        w.pool.report_deficit(0, 40)
        w.pool.pump()
    w.until(lambda: len(w.freed_rids) == 2)
    assert w.freed_rids == ([22, 21] if deficit else [21, 22])
    assert w.kvms[0].early == [] and landed_all(w, 21) and landed_all(w, 22)
    assert w.pool.counts.get("given_up_blocks", 0) == 0 and not w.clients[0].ops("lost")
    assert w.pool.step_pages_now == 2


# ---------------------------------------------------------------------------------------------------------------
# reads from this rank's HBM, and no decode-end deadline


def test_the_first_gen_end_names_the_unit_s_generation_and_the_pages_it_still_holds(world):
    """A chain on this rank and not landed is readable where it is: the first gen_end (at take) carries the unit's
    generation and this rank's page of every prompt block it still holds (-1: landed already, not readable here); it
    is sent again until an answer heard it, never after. A request freed at its end names nothing readable."""
    w = world(pages_per_step=2, lead_s=0.0, task_pages=2)
    w.pool.readable = True  # as with a gen source whose registration the hello described
    done = w.request(70, blocks=4, max_new=2)  # lands during its decode: freed at its end
    w.receive(done)
    w.until(lambda: not w.pool._reqs[70].pending())
    assert w.terminate(done)
    w.pool.pump()
    first = [f for f in w.clients[0].ops("gen_end") if f["rid"] == "70"]
    assert first == [{"rid": "70", "gen": ["g", 0, 70], "generation": 1, "pages": {}}]
    req = w.request(71, blocks=6, max_new=1000)
    slots = list(w.kvms[0].kv_cache_map[71].pages[FA])
    w.receive(req)
    w.step(1)
    st = w.pool._reqs[71]
    st.blocks_state[:2] = gs.DONE  # as if its first two blocks had landed during the decode
    w.clients[0].down = True  # the first gen_end is not heard: asked again, with the names
    assert not w.terminate(req)
    w.pool.pump()
    w.clients[0].down = False
    w.step(1)
    named = [f for f in w.clients[0].ops("gen_end") if f["rid"] == "71"]
    want = {str(FA): [-1, -1] + slots[2:6]}
    assert len(named) >= 2 and all(f["generation"] == 2 and f["pages"] == want for f in named)
    w.pool._send_end(st, w.t)  # asked once more after it was heard: nothing named
    assert w.clients[0].ops("gen_end")[-1] == {"rid": "71", "gen": ["g", 0, 71]}
    assert w.pool.counts["gen_end_named_pages"] == 4 * len(named)
    w.pool.readable = False  # no gen source (or its pieces changed): nothing is named readable
    unread = w.request(72, blocks=4, max_new=1000)
    w.receive(unread)
    w.step(1)
    assert not w.terminate(unread)
    w.pool.pump()
    assert [f["pages"] for f in w.clients[0].ops("gen_end") if f["rid"] == "72"][0] == {}


def test_past_the_decode_end_the_pre_copy_keeps_the_strict_quota_ended_chains_first_then_by_due_time(
    world,
):
    """No decode-end deadline: ended (held) requests are copied first, oldest end first, then the live ones by when
    they are due -- every step at most the step quota (asserted in the pool too: quota_exceeded), no burst to catch
    up, nothing dropped; a refused admission while holding is counted and changes neither."""
    w = world(pages_per_step=2, lead_s=0.0, task_pages=2, segments=8, slots=96)
    steps = []
    submit = w.pool.path.submit

    def recording(pieces):
        steps.append((w.t, [(t.req.rid, hi - lo) for t, lo, hi in pieces]))
        return submit(pieces)

    w.pool.path.submit = recording
    late = w.request(81, blocks=6, max_new=60)  # live, due in 3 s
    soon = w.request(82, blocks=6, max_new=30)  # live, due in 1.5 s
    old = w.request(83, blocks=6, max_new=10000)
    new = w.request(84, blocks=6, max_new=10000)
    for req in (late, soon, old, new):
        w.receive(req)
    w.step(1)
    assert not w.terminate(old)  # ends first: its whole chain is due now, past any deadline
    w.step(1)
    assert not w.terminate(new)
    for _ in range(3):
        w.pool.report_deficit(0, 64)
        w.step()
    w.until(
        lambda: len(w.freed_rids) == 2
        and not w.pool._reqs[82].pending()
        and not w.pool._reqs[81].pending()
    )
    order = [rid for _, pieces in steps for rid, _ in pieces]
    firsts = {rid: order.index(rid) for rid in (81, 82, 83, 84)}
    assert (
        firsts[83] < firsts[84] < firsts[82] < firsts[81]
    )  # ended (oldest first), then live by due time
    assert all(sum(n for _, n in pieces) <= w.pool.step_pages_now for _, pieces in steps)
    assert (
        w.freed_rids == [83, 84]
        and landed_all(w, 83)
        and landed_all(w, 84)
        and w.kvms[0].early == []
    )
    assert "quota_exceeded" not in w.pool.counts and w.pool.counts["admission_held_steps"] == 3
    assert w.pool.counts.get("given_up_blocks", 0) == 0 and not w.clients[0].ops("lost")


class FakeNixl:
    """tensorrt_llm's transfer-agent binding as NixlGenSource calls it; records the UCX settings at the agent's
    creation and what was registered."""

    def __init__(self, fail_register: bool = False):
        import os

        outer = self
        self.env_at_create, self.registered, self.config = None, [], None
        keys = ("UCX_TLS", "UCX_IB_GID_INDEX", "UCX_NET_DEVICES")

        class Agent:
            def __init__(self, config):
                outer.env_at_create = {k: os.environ.get(k) for k in keys}
                outer.config = config

            def register_memory(self, descs):
                if fail_register:
                    raise RuntimeError("registration refused")
                outer.registered.append(descs)

            def get_local_agent_desc(self):
                return SimpleNamespace(serialize=lambda: b"\x01\xab")

        self.NixlTransferAgent = Agent
        self.BaseAgentConfig = lambda name, *a, **k: (name, a, k)
        self.MemoryDescs = lambda kind, spans: (kind, list(spans))
        self.MemoryType = SimpleNamespace(VRAM="vram")


def test_the_gen_source_s_progress_thread_is_a_switch(monkeypatch):
    """GEN_SOURCE_PROG_THREAD_ENV: unset or 1 -- the agent's progress thread on, as before; 0 -- off (the passive side
    of one-sided READs); anything else refused."""
    spans = [[1 << 30, 4096, 0]]
    for env, want in ((None, True), ("1", True), ("0", False)):
        if env is None:
            monkeypatch.delenv(gs.GEN_SOURCE_PROG_THREAD_ENV, raising=False)
        else:
            monkeypatch.setenv(gs.GEN_SOURCE_PROG_THREAD_ENV, env)
        nixl = FakeNixl()
        gs.NixlGenSource(
            name="g",
            rank=0,
            world=1,
            spans=spans,
            regions={},
            page_bytes=4096,
            binding=nixl,
            threads=False,
        )
        assert nixl.config[1][0] is want
    monkeypatch.setenv(gs.GEN_SOURCE_PROG_THREAD_ENV, "no")
    with pytest.raises(ValueError):
        gs.NixlGenSource(
            name="g",
            rank=0,
            world=1,
            spans=spans,
            regions={},
            page_bytes=4096,
            binding=FakeNixl(),
            threads=False,
        )


def test_the_nic_gen_source_registers_the_pool_with_its_own_agent_and_describes_it(monkeypatch):
    """The gen source of the NIC: an agent of this process's own, made with UCX rc on the VF rails for its creation
    only (the server's values come back, an unset one unset), the KV pool's spans registered as VRAM, and the
    hello's gen_source: the agent's description, the spans and the full-attention regions' span map. A failed
    registration leaves no source (nothing readable here, nothing else changes); copy mode makes none."""
    monkeypatch.setenv(
        "UCX_TLS", "cuda_ipc,cuda_copy,sm,self,tcp"
    )  # the server's (the cache transceiver's)
    monkeypatch.delenv("UCX_IB_GID_INDEX", raising=False)
    monkeypatch.delenv("UCX_NET_DEVICES", raising=False)
    manager = SimpleNamespace(
        impl=SimpleNamespace(
            pool_group_descs=[
                SimpleNamespace(
                    num_slots=10, pools=[SimpleNamespace(base_address=1 << 30, slot_bytes=4096)]
                ),
                SimpleNamespace(
                    num_slots=100,
                    pools=[
                        SimpleNamespace(base_address=2 << 30, slot_bytes=1 << 20),
                        SimpleNamespace(base_address=3 << 30, slot_bytes=1 << 20),
                    ],
                ),
            ]
        )
    )
    spans = gs.pool_spans(manager, 2)
    assert spans == [[1 << 30, 40960, 2], [2 << 30, 100 << 20, 2], [3 << 30, 100 << 20, 2]]
    nixl = FakeNixl()
    src = gs.NixlGenSource(
        name="kvpool-gen-g-0",
        rank=0,
        world=4,
        spans=spans,
        regions={1: [(2 << 30, 1 << 20, 4096)]},
        page_bytes=4096,
        binding=nixl,
        threads=False,
    )
    assert nixl.env_at_create == {
        "UCX_TLS": "rc,cuda_copy,self",
        "UCX_IB_GID_INDEX": "3",
        "UCX_NET_DEVICES": gs.VF_RAILS,
    }
    import os

    assert os.environ["UCX_TLS"] == "cuda_ipc,cuda_copy,sm,self,tcp"
    assert "UCX_IB_GID_INDEX" not in os.environ and "UCX_NET_DEVICES" not in os.environ
    assert nixl.registered == [("vram", [tuple(sp) for sp in spans])]
    d = src.describe(0)
    assert (
        d["kind"] == "nixl"
        and d["desc"] == "01ab"
        and d["spans"] == spans
        and d["page_bytes"] == 4096
    )
    assert d["regions"] == {"1": [[2 << 30, 1 << 20, 4096]]} and d["register_s"] >= 0
    import threading

    seen = []  # registered on a thread of its own, the engine's device made current there first
    threaded = gs.NixlGenSource(
        name="kvpool-gen-g-3",
        rank=3,
        world=4,
        spans=spans,
        regions={},
        page_bytes=4096,
        binding=FakeNixl(),
        on_thread=lambda: seen.append(threading.current_thread().name),
    )
    assert threaded.describe(10)["name"] == "kvpool-gen-g-3" and seen == ["kvpool-gen-g-3-register"]
    failing = gs.NixlGenSource(
        name="x",
        rank=0,
        world=4,
        spans=spans,
        regions={},
        page_bytes=4096,
        binding=FakeNixl(fail_register=True),
        threads=False,
    )
    assert failing.describe(0) is None and "registration refused" in failing.error
    unique, copy = SimpleNamespace(unique=True), SimpleNamespace(unique=False)

    def make(settings, **kw):
        return gs.make_gen_source(
            settings,
            manager,
            instance="g",
            rank=1,
            device=2,
            world=4,
            regions={},
            page_bytes=1,
            **kw,
        )

    made = make(unique, binding=FakeNixl())
    assert isinstance(made, gs.NixlGenSource) and made.name == "kvpool-gen-g-1"
    assert make(copy) is None  # this rank owns nothing in copy mode
    monkeypatch.setenv(gs.GEN_SOURCE_ENV, "none")
    assert make(unique) is None
    monkeypatch.setenv(gs.GEN_SOURCE_ENV, "fabric")
    with pytest.raises(ValueError, match="nixl or none"):
        make(unique)


def test_the_step_log_has_a_line_per_step_with_pre_copy_work_with_its_burst_its_rates_and_its_times(
    world, tmp_path
):
    """TRTLLM_KV_POOL_GEN_STEP_LOG's file: one line per step that handed pre-copy work -- the executor's iteration,
    bytes, slices, the largest slice, quiet, the D2H rate over the last 1 s and 10 s -- completed with that iteration's
    host step time (the executor has it one iteration later) and device step time (two later); none for a step
    without work; written in blocks."""
    w = world(pages_per_step=4, lead_s=0.0, task_pages=2)
    log = gs.StepLog(str(tmp_path / "steps.tsv"))
    w.pool.step_log = log
    ticks = {"n": 0}

    def step_times():  # as the executor reads them: host of iteration it - 1, device of it - 2
        ticks["n"] += 1
        it = 1000 + ticks["n"]
        return it, 10.0 * (it - 1), 20.0 * (it - 2)

    w.pool._step_times = step_times
    for rid in (51, 52):
        req = w.request(rid, blocks=6, max_new=1)
        w.receive(req)
        assert not w.terminate(req)
    w.until(lambda: len(w.freed_rids) == 2)
    w.step(3)  # steps without work: no lines
    log.close()
    rows = [line.split("\t") for line in (tmp_path / "steps.tsv").read_text().splitlines()]
    assert rows[0] == list(gs.StepLog.COLUMNS) and len(rows) - 1 == log.lines
    body = [dict(zip(rows[0], r)) for r in rows[1:]]
    assert sum(int(b["bytes"]) for b in body) == 12 * PAGE and all(
        int(b["bytes"]) <= 4 * PAGE for b in body
    )
    for b in body:
        it = int(b["iter"])
        assert (
            int(b["max_slice_bytes"]) <= int(b["bytes"])
            and int(b["slices"]) >= 1
            and b["quiet"] == "0"
        )
        assert float(b["host_ms"]) == pytest.approx(10.0 * it) and float(
            b["device_ms"]
        ) == pytest.approx(20.0 * it)
        assert int(b["d2h_1s_bps"]) >= int(b["bytes"]) and int(b["d2h_10s_bps"]) > 0
    iters = [int(b["iter"]) for b in body]
    assert iters == sorted(iters) and len(iters) == len(set(iters))
    assert w.pool.stats()["step_log"] == {"path": log.path, "lines": log.lines, "dropped": 0}


def test_the_driver_batch_copy_releases_the_gil_in_its_call():
    """~20k copies a step cost +1.0 % with the GIL released in the call, +21.5 % (p99 +70 %) held. The batch
    call comes from ctypes.CDLL, whose calls release it: a Python thread runs on while it does. Here the call is
    libc's nanosleep -- it reads the destinations array as its timespec (0 s, 200 ms) -- and a PyDLL function, which
    would hold the GIL, is refused."""
    import ctypes
    import threading
    import time

    def progress_during(call):
        n, stop = [0], threading.Event()

        def spin():
            while not stop.is_set():
                n[0] += 1

        t = threading.Thread(target=spin)
        t.start()
        time.sleep(0.02)
        before = n[0]
        call()
        after = n[0]
        stop.set()
        t.join()
        return after - before

    engine = gs.DriverBatchCopy(fn=ctypes.CDLL(None).nanosleep)
    released = progress_during(lambda: engine.copy([0, 200_000_000], [0, 0], [1, 1], 0))
    held = ctypes.PyDLL(None).nanosleep
    with pytest.raises(ValueError, match="GIL"):
        gs.DriverBatchCopy(fn=held)
    held.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    req = (ctypes.c_long * 2)(0, 200_000_000)
    blocked = progress_during(
        lambda: held(req, None)
    )  # the same sleep with the GIL held: the thread stops
    assert released > 10 * blocked, (
        released,
        blocked,
    )  # held: at most a switch interval of the 200 ms


def test_copies_follow_on_both_sides_merge_and_a_step_stays_within_the_copy_cap(world, monkeypatch):
    """Fewer driver copies: pieces of a page that follow each other on the device (same stride) and in the grain are
    one copy (the template), and so are the step's copies of consecutive pages whose bytes follow on both sides; a
    step never takes more pages than MAX_STEP_COPIES copies need -- the rest waits for the next step, counted
    (copies_capped) -- and every batch stays within it."""
    tpl = gs.CopyTemplate.of(
        [(1 << 30, 64 << 10, 16 << 10), ((1 << 30) + (16 << 10), 64 << 10, 48 << 10)]
    )
    assert tpl.copies_per_page == 1  # region 1 follows region 0 on the device for every slot
    apart = gs.CopyTemplate.of([(1 << 30, 16 << 10, 16 << 10), (2 << 30, 48 << 10, 48 << 10)])
    assert apart.copies_per_page == 2  # two pools: a copy each
    one = gs.CopyTemplate.of([(1 << 30, 64 << 10, 64 << 10)])
    d, src, z = one.plan(
        np.asarray([5, 6, 7, 9]),
        np.asarray([3 << 20, (3 << 20) + (64 << 10), (3 << 20) + (128 << 10), 9 << 20]),
    )
    md, ms, mz = gs.merge_copies(d, src, z)
    assert mz.tolist() == [192 << 10, 64 << 10] and md.tolist() == [
        3 << 20,
        9 << 20,
    ]  # slots 5-7 into 3 grains
    monkeypatch.setattr(gs, "MAX_STEP_COPIES", 8)  # 4 pages of this layout's 2 copies
    w = world(pages_per_step=8, lead_s=0.0, task_pages=4)
    sizes = []
    submit = w.copiers[0].submit

    def counting(dsts, srcs, sizes_, *, page_ends=None, source=None, then=None):
        sizes.append(len(sizes_))
        return submit(dsts, srcs, sizes_, page_ends=page_ends, source=source, then=then)

    w.copiers[0].submit = counting
    req = w.request(97, blocks=16, max_new=1)
    w.receive(req)
    assert not w.terminate(req)
    w.until(lambda: w.freed_rids == [97])
    assert sizes and max(sizes) <= 8 and w.pool.counts["copies_capped"] >= 3 and landed_all(w, 97)
    assert w.pool.stats()["copies"]["max"] <= 8 and w.kvms[0].early == []


def test_a_change_of_the_pool_s_pieces_after_the_nic_registration_makes_this_rank_s_pages_unreadable(
    world,
):
    """Rule a: a KV cache manager v2 pool's pieces are pinned for its life (only adjust(), with
    enable_kv_pool_rebalance, re-maps them, and then the source is refused). The audit compares the piece map with the
    registered one once a second: a change is loud (gen_source_remapped, a violation) and nothing is named readable
    from then on; a failed registration counts gen_source_failed and names nothing either."""
    spans = [[1 << 30, 4 << 20, 0]]
    now = {"spans": [list(sp) for sp in spans]}
    w = world(pages_per_step=4, lead_s=0.0)
    w.pool.source = SimpleNamespace(
        kind="nixl", spans=spans, register_s=0.5, error=None, close=lambda: None
    )
    w.pool.readable, w.pool._spans_now = True, lambda: now["spans"]
    w.step(int(gs.AUDIT_PERIOD_S / 0.05) + 1)
    assert w.pool.readable and "gen_source_remapped" not in w.pool.counts
    now["spans"] = [[1 << 30, 2 << 20, 0]]  # shrunk: pieces unmapped at its end
    w.step(int(gs.AUDIT_PERIOD_S / 0.05) + 1)
    assert not w.pool.readable and w.pool.counts["gen_source_remapped"] == 1
    assert (
        w.pool.counts["audit_violations"] == 1 and w.pool.stats()["gen_source"]["readable"] is False
    )
    req = w.request(98, blocks=4, max_new=1000)
    w.receive(req)
    w.step(1)
    assert not w.terminate(req)
    w.pool.pump()
    assert [f["pages"] for f in w.clients[0].ops("gen_end") if f["rid"] == "98"][0] == {}
    assert gs.gen_source_refusal(SimpleNamespace(enable_kv_pool_rebalance=True)) is not None
    assert gs.gen_source_refusal(SimpleNamespace(enable_kv_pool_rebalance=False)) is None
    failed = gs.GenPool(
        directory=w.pool.directory,
        layout=w.layout,
        fa_regions=[(a, n, n) for a, n in w.devices[0].regions(FA, 0)],
        machine="m1",
        gen=("g", 9),
        arenas=w.arenas,
        copier=w.copiers[0],
        tunables=w.tun,
        threads=False,
        source_error="the registration did not finish in 300 s",
    )
    assert not failed.readable and failed.counts["gen_source_failed"] == 1
    assert failed.stats()["gen_source"]["error"] == "the registration did not finish in 300 s"


def test_the_gen_hello_names_its_gpu_s_numa_node_as_a_context_rank_would():
    """The directory places a generation rank's pre-copies on its hello's NUMA node only (no numa: node 0, so every
    GPU of the machine would land there and two of four across the socket). The hello's numa is the context side's
    function (remote.slot_numa, one function for both): the node whose segments the GPU forwards (the mover's
    devices_by_numa), else slots spread evenly over the nodes; a context machine's rank areas first."""
    from gen_fakes import kr

    from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc

    def export(forwards):
        return {
            "kind": "cumem",
            "numa": {
                str(n): [{"seg": i, "forward": d} for i, d in enumerate(ds)]
                for n, ds in forwards.items()
            },
        }

    def hellos(exp):
        return [
            gs.gen_hello(
                instance="g", rank=r, fingerprint="fp", layout={}, export=exp, device=r, slots=4
            )["numa"]
            for r in range(4)
        ]

    assert hellos(export({0: [0, 1, 0, 1], 1: [2, 3, 2, 3]})) == [
        0,
        0,
        1,
        1,
    ]  # GB300: GPUs 0-1 on node 0
    assert hellos(export({0: [0], 1: [2]})) == [
        0,
        0,
        1,
        1,
    ]  # GPUs 1 and 3 forward nothing: the even rule
    assert hellos(export({0: [0, 2], 1: [1, 3]})) == [
        0,
        1,
        0,
        1,
    ]  # the mover's mapping, not the even rule
    assert hellos({"numa": {}}) == [0, 0, 0, 0]
    areas = dict(export({0: [0, 1], 1: [2, 3]}), rank_areas={"0": {"ring": [[1, 0, 0, 4]]}})
    assert kr.slot_numa(areas, 0, 4) == 1  # a context machine's rank areas name the node
    assert kc.slot_numa is kr.slot_numa  # one function for both sides
    h = gs.gen_hello(
        instance="g",
        rank=2,
        fingerprint="fp",
        layout={"tpb": 32},
        export=export({0: [0, 1], 1: [2, 3]}),
        device=2,
        slots=4,
    )
    assert h == {
        "instance": "g",
        "rank": 2,
        "numa": 1,
        "fingerprint": "fp",
        "layout": {"tpb": 32},
        "name": "gen:g:2",
    }


# ---------------------------------------------------------------------------------------------------------------
# what the gates read: the stats line


def test_the_stats_line_carries_what_the_gates_read(world):
    """The JSON stats line (cumulative): landed by the end (what had landed when each decode ended over that plus the
    end's hold list), held pages per mille of the pool per step, the share of the step quota handed over per step,
    refused-admission waits while pages were held (their steps), the quota and the last step windows."""
    import json

    w = world(pages_per_step=2, lead_s=0.0, task_pages=2, slots=100)
    landed_first = w.request(61, blocks=4, max_new=2)  # lands during its decode
    w.receive(landed_first)
    w.until(lambda: not w.pool._reqs[61].pending())
    assert w.terminate(landed_first)
    held = w.request(62, blocks=10, max_new=1000)  # nothing copied before it ends
    w.receive(held)
    w.step(1)
    assert not w.terminate(held)
    w.pool.pump()
    for _ in range(3):  # three refused admissions in a row while 62 holds its pages, then none
        w.pool.report_deficit(0, 7)
        w.step()
    w.until(lambda: w.freed_rids[-1:] == [62])
    st = w.pool.stats()
    json.dumps(st)  # one JSON line
    c = st["counts"]
    assert (c["end_landed_pages"], c["end_needed_pages"]) == (4, 14)  # 4 of 4, then 0 of 10
    assert st["pool_pages"] == 100 and st["held"]["now_pages"] == 0
    held_hist = dict(map(tuple, st["held"]["permille_hist"]))
    assert (
        held_hist.get(100, 0) >= 1 and held_hist.get(0, 0) >= 1
    )  # 10 of 100 pages held, then none
    use = dict(map(tuple, st["quota"]["use_pct_hist"]))
    assert (
        use.get(100, 0) >= 5 and use.get(0, 0) >= 1
    )  # full steps while work was queued, empty ones without
    assert st["admission_waits_steps_hist"] == [[3, 1]] and c["admission_waits"] == 1
    assert c["admission_held_steps"] == 3
    assert st["quota"]["pages"] == 2 and st["quota"]["quiet"] is None and st["path"] == "d2h"


# ---------------------------------------------------------------------------------------------------------------
# the free-path audit: every exit


@pytest.mark.parametrize("reason", ["finished", "cancelled", "error"])
def test_finished_cancelled_and_errored_requests_are_pre_copied_through_the_hold(world, reason):
    w = world(pages_per_step=4, lead_s=0.0)
    req = w.request(31, blocks=4, max_new=1)
    w.receive(req)
    if reason != "finished":
        req.py_kv_pool_free_reason = (
            reason  # what PyExecutor tags in _handle_canceled_requests / _handle_errors
        )
    assert not w.terminate(req)
    w.until(lambda: w.freed_rids)
    assert w.freed_rids == [31] and landed_all(w, 31) and w.kvms[0].early == []
    assert w.pool.audit_counts() == {"watching": 0, f"free_{reason}": 1}


@pytest.mark.parametrize("how", ["transfer_timeout", "not_received"])
def test_a_request_whose_kv_did_not_arrive_whole_is_not_pre_copied_and_reports_lost(world, how):
    w = world(pages_per_step=4, lead_s=0.0)
    req = w.request(32, blocks=4, max_new=1000)
    if how == "transfer_timeout":
        w.receive(req)
        req.py_kv_transfer_timed_out = True
    else:
        req.py_decoding_iter = 0  # its receive never completed: never registered
    assert w.terminate(req)  # freed at once
    w.step(2)
    assert w.clients[0].ops("lost") == [{"rid": "32", "why": how, "side": "gen", "drained": True}]
    assert not w.clients[0].ops("precopy_plan") and "32" in w.d.tombs
    assert w.pool.counts[f"free_{how}" if how == "transfer_timeout" else "free_not_received"] == 1


@pytest.mark.parametrize("strict", [False, True])
def test_a_free_that_bypasses_the_hold_is_caught_and_reports_lost(world, strict):
    """The spec's fault injection: the generation rank frees pages through an exit that bypasses the hold (scheduler
    preemption, a direct free_resources). The audit finds it within a second; strict mode raises."""
    w = world(pages_per_step=1, lead_s=0.0, strict=strict)
    req = w.request(33, blocks=8, max_new=1)
    w.receive(req)
    w.step(2)  # its pre-copy is under way
    w.kvms[0].free(33)  # the bypass
    if strict:
        with pytest.raises(AssertionError, match="without passing take"):
            w.step(int(gs.AUDIT_PERIOD_S / 0.05) + 1)
        return
    w.step(int(gs.AUDIT_PERIOD_S / 0.05) + 1)
    assert w.pool.counts["freed_untaken"] == 1 and w.pool.audit_counts()["watching"] == 0
    assert [x["why"] for x in w.clients[0].ops("lost")] == ["freed_untaken"]
    assert "33" in w.d.tombs and not w.pool.take(req, w.kvms[0])


@pytest.mark.parametrize(
    "flag",
    ["is_attention_dp_dummy", "is_cuda_graph_dummy", "is_dummy_request", "py_from_adp_pad_reserve"],
)
def test_padding_and_dummy_requests_are_never_registered(world, flag):
    w = world()
    req = w.request(34, blocks=4, prefill=False, handoff=False)
    setattr(req, flag, True)
    w.receive(req)
    assert not w.pool.take(req, w.kvms[0])
    w.step(2)
    assert (
        w.pool.audit_counts() == {"watching": 0, "free_dummy": 1}
        and w.pool.counts["received_dummy"] == 1
    )
    assert w.clients[0].calls == [
        ("hello", w.clients[0].calls[0][1])
    ]  # nothing went to the directory


def test_speculative_rollback_never_touches_what_is_pre_copied(world):
    """Only the prompt's full blocks are registered: generated tokens -- and the draft tokens a rollback rewinds -- live
    in the pages past them (the partial prompt block and decode pages), which no copy reads."""
    w = world(pages_per_step=8, lead_s=0.0)
    req = w.request(35, blocks=4, max_new=1, extra_tokens=3, extra_pages=2)
    w.receive(req)
    cache = w.kvms[0].kv_cache_map[35]
    for slot in cache.pages[FA][4:]:
        w.devices[0].write(
            FA, slot, b"\x99" * PAGE
        )  # decode and a rollback scribble past the full blocks
    w.until(lambda: landed_all(w, 35))
    reads = {s for st in w.streams for _, s, _, _ in st.issued}
    past = {a for slot in cache.pages[FA][4:] for a, _ in w.devices[0].regions(FA, slot)}
    assert not reads & past and w.pool.counts["pages_copied"] == 4


def test_shutdown_reports_what_did_not_land_as_lost(world):
    w = world(pages_per_step=1, lead_s=0.0)
    live = w.request(36, blocks=4, max_new=1000)
    held = w.request(37, blocks=6, max_new=1)
    w.receive(live)
    w.receive(held)
    w.step(1)
    assert not w.terminate(held)
    w.pool.close()
    assert w.pool.counts["closed_untaken"] == 1 and w.pool.counts["closed_held"] == 1
    assert sorted((x["rid"], x["why"], x["drained"]) for x in w.clients[0].ops("lost")) == [
        ("36", "shutdown", True),
        ("37", "shutdown", True),
    ]
    assert "36" in w.d.tombs and "37" in w.d.tombs
