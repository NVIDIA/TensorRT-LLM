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
"""Landed after the H2D (LANDED_AFTER_H2D_ENV, the coordinator's (c)) on CPU, against the real directory, mover and
stream-ordered copies (a copy runs only when an event after it is waited for):

- the load: the read-back queued right behind the H2D on the loader's stream before the host waits for either,
  `after_readback` told once it is queued (None when nothing reads the pages back, or the load failed first),
  `landed` once the H2D ran and before the read-back did; ok from there on. Off: as before.
- the verdict's guards, each with its ablation: what the request's passes publish waits for its verdict (and its
  in-pass landing) and is dropped on a bad one, also when the request is released or handed off meanwhile;
  load-is-move frees host copies only after it; a bad verdict reaches exactly one handler -- take_bad_verdicts, or
  the send gate holding the request, which restarts it instead of failing it; a page the read-back reads is
  rewritten only once it ran (the worker's wait on what after_readback recorded); a load that fails after its
  read-back was queued checks nothing."""

__extra_import_path__ = ["."]

import ctypes
from types import SimpleNamespace

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import FA, WIN, chain, page_data, request_transfers, snapshot_blocks  # noqa: E402
from ctx_fakes import World as _World  # noqa: E402
from dataplane_fakes import FakeClock, load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import LANDED_AFTER_H2D_ENV  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES  # noqa: E402


def tun(**kw):
    return kc.CtxTunables(
        **dict(dict(admit_wait_s=0.0, write_wait_s=0.01, check_region_bytes=8 * GRAIN_BYTES), **kw)
    )


def World(**kw):
    """ctx_fakes.World with two check slices: a load's FA and window pages each take one, so its read-back is
    queued whole without waiting for a slice (a slice comes back only with the mover's answer)."""
    return _World(**dict(dict(check_grains=16, tunables=tun()), **kw))


@pytest.fixture
def on(monkeypatch):
    """Worlds made with the switch on."""
    monkeypatch.setenv(LANDED_AFTER_H2D_ENV, "1")


class Hooks:
    """The worker's two callbacks, each call recorded with what of this load's copies the stream ran by then: (H2D
    ran, read-back ran) per copy. `after_readback` records an event (a stream mark) behind what is queued then, as the
    worker's page-reuse wait does; `on_landed(hooks)` plays what the executor does once the load landed."""

    def __init__(self, w, on_landed=None):
        self.w, self.on_landed = w, on_landed
        self.calls = []
        self.mark = None

    def start(self, placed):
        self.first = len(self.w.load_stream.issued)
        self.device = [(a, a + n) for g, _b, i in placed for a, n in self.w.device.regions(g, i)]

    def _on_device(self, address):
        return any(lo <= address < hi for lo, hi in self.device)

    def copies(self):
        issued = self.w.load_stream.issued[self.first :]
        return (
            tuple(c[3] for c in issued if self._on_device(c[0])),
            tuple(c[3] for c in issued if self._on_device(c[1])),
        )

    def after_readback(self, rid):
        self.mark = self.w.load_stream.record(None)
        self.calls.append(("after_readback", rid) + self.copies())

    def landed(self):
        self.calls.append(("landed",) + self.copies())
        if self.on_landed is not None:
            self.on_landed(self)

    def names(self):
        return [c[0] for c in self.calls]


def turn(w, rid, hashes, end, hooks, *, urid, slot_base=0, window=True, copier=None):
    """The next turn of a stored chain, loaded with the worker's callbacks: bind at end unit `end`, load FA [0, end)
    (and the window at `end`) into device pages slot_base + block. Returns (result, placed)."""
    w.pool.lookup_ahead(rid, urid, hashes, len(hashes) - 1)
    w.pump()
    w.pool.note_unit(rid, len(hashes), snapshot_blocks(len(hashes)), bind=False)
    win = snapshot_blocks(end)
    w.pool.bind(rid, 0, end, {WIN: win} if window else {}, snapshot=win)
    w.pump()
    placed = [(FA, b, slot_base + b) for b in range(end)] + (
        [(WIN, b, slot_base + b) for b in win] if window else []
    )
    hooks.start(placed)
    result = w.pool.load(
        rid,
        [(g, hashes[b], i) for g, b, i in placed],
        copier or w.load_copier,
        after_readback=hooks.after_readback,
        landed=hooks.landed,
    )
    return result, placed


def flip_bit(w, hashes, block, offset=100):
    arena, runs = w.host_page(hashes, block)
    address = arena.address(runs[0]) + offset
    ctypes.memmove(address, bytes([ctypes.string_at(address, 1)[0] ^ 0x01]), 1)


def save_pass(w, rid, hashes, blocks, seed, *, base=20, landing=None):
    """One pass's FA saves of `blocks` (device pages base + block); its copies run (complete_saves)."""
    for b in blocks:
        w.device.write(FA, base + b, page_data(FA, seed * 100 + b))
    w.pool.snapshot(
        [request_transfers(rid, [(hashes[b], FA, base + b) for b in blocks])],
        **({"landing": landing} if landing is not None else {}),
    )
    w.pool.complete_saves()


def signed_blocks(w):
    return sorted(
        header["meta"]["first"] + k
        for header, fields, payload in w.mover.ops("sig")
        if fields.get("ok")
        for k in range(len(header["pages"]))
    )


# ---------------------------------------------------------------------------------------------------------------
# the load


def test_off_the_load_is_as_before_and_after_readback_hears_none_once():
    w = World()
    try:
        assert not w.pool.landed_after_h2d and "landed_early" not in w.pool.counts
        assert (
            not set(kc.GUARD_COUNTERS) & set(w.pool.counts)
            and "readback_mismatch" not in w.pool.counts
        )
        hashes = chain(10, 1)
        w.store(hashes, 6)
        hooks = Hooks(w)
        result, _ = turn(w, 1, hashes, 6, hooks, urid=101)
        assert result.ok and w.pool.verdict(1).ok
        assert hooks.calls == [("after_readback", None) + hooks.copies()] and all(hooks.copies()[1])
        assert w.pool.take_good_verdicts() == [] and w.pool.take_bad_verdicts() == []
    finally:
        w.close()


def test_the_read_back_is_queued_behind_the_h2d_and_the_load_lands_before_it_runs(on):
    """after_readback hears the request once the read-back's copies are queued, none of the H2D run yet (the host
    waited for nothing); landed comes once every H2D copy ran and no read-back copy did; the verdict once the load
    returns, and the executor hears it once."""
    w = World()
    try:
        assert w.pool.landed_after_h2d
        hashes = chain(10, 2)
        data = w.store(hashes, 6)
        hooks = Hooks(
            w,
            on_landed=lambda h: h.calls.append(
                ("bytes", all(w.device.read(g, i) == data[(g, b)] for g, b, i in placed_now[0]))
            ),
        )
        placed_now = [[(FA, b, b) for b in range(6)] + [(WIN, b, b) for b in snapshot_blocks(6)]]
        result, placed = turn(w, 2, hashes, 6, hooks, urid=102)
        assert result.ok and result.readback_pages == len(placed)
        (op, rid, h2d, rb), (op2, h2d2, rb2), bytes_in = hooks.calls
        assert (op, rid, op2) == ("after_readback", 2, "landed") and h2d and rb
        assert not any(h2d) and not any(rb)  # queued, both: nothing waited for yet
        assert (
            all(h2d2) and not any(rb2) and bytes_in == ("bytes", True)
        )  # landed: the H2D ran, the read-back not
        assert (
            all(hooks.copies()[1]) and w.pool.verdict(2).ok and w.pool.counts["landed_early"] == 1
        )
        assert w.pool.take_good_verdicts() == [2] and w.pool.take_good_verdicts() == []
        assert w.pool.take_bad_verdicts() == []
    finally:
        w.close()


def test_a_load_nothing_is_read_back_of_tells_after_readback_none_and_still_lands(on):
    w = World(readback=0.0)
    try:
        hashes = chain(10, 3)
        w.store(hashes, 6)
        hooks = Hooks(w)
        result, _ = turn(w, 3, hashes, 6, hooks, urid=103)
        assert (
            result.ok
            and hooks.names() == ["after_readback", "landed"]
            and hooks.calls[0][1] is None
        )
        assert w.pool.verdict(3).reason == "not read back" and w.pool.take_good_verdicts() == [3]
    finally:
        w.close()


def test_a_read_back_larger_than_the_free_check_area_delays_the_landing_and_is_counted(on):
    """One check slice: the window pages' slice comes free only once the FA slice's copies ran and the mover answered
    -- the host waited for the H2D before after_readback (the load lands later than it could), counted
    landed_slice_waits; the load and its verdict are as ever."""
    w = _World(check_grains=8)
    try:
        hashes = chain(10, 17)
        w.store(hashes, 6)
        hooks = Hooks(w)
        result, _ = turn(w, 17, hashes, 6, hooks, urid=117)
        assert (
            result.ok and hooks.names() == ["after_readback", "landed"] and all(hooks.calls[0][2])
        )
        assert w.pool.counts["landed_slice_waits"] == 1 and w.pool.verdict(17).ok
    finally:
        w.close()


class FailFirstWait:
    """The load copier whose first wait raises once the stream ran to its ticket (a copy that failed there)."""

    def __init__(self, copier):
        self.copier, self.failed = copier, False

    def __getattr__(self, name):
        return getattr(self.copier, name)

    def wait(self, ticket):
        self.copier.wait(ticket)
        if not self.failed:
            self.failed = True
            raise RuntimeError("injected: a copy failed")


@pytest.mark.parametrize("ablate", [False, True], ids=["guarded", "ablated"])
def test_a_load_that_fails_after_its_read_back_was_queued_checks_nothing(on, monkeypatch, ablate):
    """The H2D fails once the read-back is queued behind it: no landed, ok False, after_readback heard the request
    once; the read-back's slices come back and nothing of it reaches the mover -- pages that never landed would
    read as bad and give up the sound host objects. Ablated (the read-back's copies posted as ever): it is checked."""
    w = World()
    try:
        if ablate:
            monkeypatch.setattr(
                kc.CtxPool,
                "_readback_ran",
                lambda self, rb, st, h, sg, r, b: self._post_readback(st, h, sg, r, b),
            )
        hashes = chain(10, 4)
        w.store(hashes, 6)
        checks = len(w.mover.ops("verified"))
        hooks = Hooks(w)
        result, _ = turn(w, 4, hashes, 6, hooks, urid=104, copier=FailFirstWait(w.load_copier))
        assert not result.ok and "injected" in result.reason and hooks.names() == ["after_readback"]
        assert hooks.calls[0][1] == 4 and w.pool.counts["readback_cancelled"] == 1
        if ablate:
            assert len(w.mover.ops("verified")) > checks
            return
        assert len(w.mover.ops("verified")) == checks and w.pool.check.in_use() == 0
        w.pump()
        assert w.unit(hashes, 6) is not None and not [
            f for f in w.sent("verified") if not f.get("ok", True)
        ]
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the verdict's guards


def bad_world(seed, **kw):
    """A stored chain whose host block 2 is corrupt, the mover answering when the test says so."""
    w = World(**kw)
    hashes = chain(10, seed)
    w.store(hashes, 6, seed=seed)
    flip_bit(w, hashes, 2)
    w.mover.holding = True
    return w, hashes


@pytest.mark.parametrize("ablate", [False, True], ids=["guarded", "ablated"])
def test_a_bad_read_back_after_landing_reaches_the_executor_once_and_its_objects_are_given_up(
    on, monkeypatch, ablate
):
    """The load landed (ok, the pass may compute) before its read-back was judged bad: take_bad_verdicts names it
    once, `lost` and a bad `verified` went (the grants' objects given up). Ablated (no final verdict hook): the
    executor never hears of it and the pass's work would stand."""
    if ablate:
        monkeypatch.setattr(kc.CtxPool, "_verdict_final_locked", lambda self, st: None)
    w, hashes = bad_world(5)
    try:
        hooks = Hooks(w)
        result, _ = turn(w, 5, hashes, 6, hooks, urid=105)
        assert (
            result.ok
            and hooks.names() == ["after_readback", "landed"]
            and w.pool.verdict(5) is None
        )
        assert w.pool.take_bad_verdicts() == []
        w.mover.run_held()
        assert not w.pool.verdict(5).ok
        if ablate:
            assert w.pool.take_bad_verdicts() == []
            return
        assert w.pool.take_bad_verdicts() == [5] and w.pool.take_bad_verdicts() == []
        assert w.pool.counts["bad_verdicts"] == 1 and w.pool.take_good_verdicts() == []
        assert w.pool.counts["readback_mismatch"] == 1 and not any(
            w.pool.counts[k] for k in kc.GUARD_COUNTERS
        )
        w.pump()
        assert [f["why"] for f in w.sent("lost")] == ["readback_mismatch"]
        assert [f["ok"] for f in w.sent("verified")] == [False] and w.unit(hashes, 6) is None
    finally:
        w.close()


def test_a_read_back_past_the_verify_timeout_is_a_bad_verdict_for_the_executor(on):
    clock = FakeClock()
    w = World(clock=clock, tunables=tun(verify_timeout_s=5.0))
    try:
        hashes = chain(10, 6)
        w.store(hashes, 6)
        w.mover.holding = True
        assert turn(w, 6, hashes, 6, Hooks(w), urid=106, window=False)[0].ok
        assert w.pool.take_bad_verdicts() == []
        clock.t += 6.0
        assert w.pool.take_bad_verdicts() == [6] and w.pool.counts["verify_timeouts"] == 1
        assert "verify_timeout" in w.pool.verdict(6).reason
    finally:
        w.close()


@pytest.mark.parametrize("ablate", [False, True], ids=["guarded", "ablated"])
def test_what_a_pass_publishes_before_the_verdict_is_held_and_goes_out_once_it_is_good(
    on, monkeypatch, ablate
):
    """Its verdict pending, the request's pass saves blocks 6-8: nothing of it is signed (the directory could not
    register them) until the verdict comes in good; then they are, once. Ablated (nothing held back): signed before
    the verdict."""
    if ablate:
        monkeypatch.setattr(kc.CtxPool, "_hold_back", lambda self, step: None)
    w = World()
    try:
        hashes = chain(12, 7)
        w.store(hashes, 6)
        w.mover.holding = True
        assert turn(w, 7, hashes, 6, Hooks(w), urid=107)[0].ok and w.pool.verdict(7) is None
        signs = w.pool.counts["sign_tasks"]
        save_pass(w, 7, hashes, range(6, 9), seed=7)
        if ablate:
            assert (
                w.pool.counts["sign_tasks"] > signs
                and w.pool.counts["guard_published_before_verdict"] == 1
            )
            return
        assert w.pool.counts["sign_tasks"] == signs and w.pool.counts["deferred_publications"] == 1
        w.mover.run_held()  # the verdict: good
        assert w.pool.verdict(7).ok and w.pool.counts["deferred_released"] == 1
        w.pool.complete_saves()
        assert w.pool.counts["sign_tasks"] == signs + 1 and set(range(6, 9)) <= set(
            signed_blocks(w)
        )
        w.pool.complete_saves()
        assert w.pool.counts["sign_tasks"] == signs + 1  # once
        assert w.pool.counts["guard_published_before_verdict"] == 0
    finally:
        w.close()


def test_what_a_pass_publishes_is_dropped_when_the_verdict_turns_bad(on):
    """The verdict turns bad after the pass: what it held back is dropped -- never signed, its ring range free again
    at once (its `lost` went with the verdict)."""
    w, hashes = bad_world(8)
    try:
        assert turn(w, 8, hashes, 6, Hooks(w), urid=108)[0].ok
        free = w.pool.ring.free_grains()
        save_pass(w, 8, hashes, range(6, 9), seed=8)
        signs = w.pool.counts["sign_tasks"]
        assert w.pool.ring.free_grains() < free
        w.mover.run_held()  # bad
        assert w.pool.counts["deferred_dropped"] == 1
        w.pool.complete_saves()
        assert w.pool.counts["sign_tasks"] == signs
        assert w.pool.ring.free_grains() == free and not set(range(6, 9)) & set(signed_blocks(w))
    finally:
        w.close()


@pytest.mark.parametrize("ablate", [False, True], ids=["guarded", "ablated"])
def test_a_block_signed_over_a_load_whose_verdict_turned_bad_is_counted_poisoned(
    on, monkeypatch, ablate
):
    """guard_poisoned_signs, the world's `poison` on the GPU path (a readout, hard 0 in a gated run): what a pass
    published while its load's verdict was pending, once that verdict turns bad -- 0 with the hold (nothing went
    out); ablated (nothing held back), the pass's sign task, counted at the bad verdict."""
    if ablate:
        monkeypatch.setattr(kc.CtxPool, "_hold_back", lambda self, step: None)
    w, hashes = bad_world(9)
    try:
        assert turn(w, 9, hashes, 6, Hooks(w), urid=109)[0].ok
        save_pass(w, 9, hashes, range(6, 9), seed=9)
        w.pool.complete_saves()
        assert w.pool.counts["guard_poisoned_signs"] == 0  # (pending: not yet known to be poisoned)
        w.mover.run_held()  # bad
        assert not w.pool.verdict(9).ok
        assert w.pool.counts["guard_published_before_verdict"] == int(ablate)
        assert w.pool.counts["guard_poisoned_signs"] == int(ablate)
    finally:
        w.close()


@pytest.mark.parametrize(
    "outcome,ablate",
    [(True, False), (False, False), (False, True)],
    ids=["landed", "failed", "failed_ablated"],
)
def test_an_in_pass_landing_s_saves_wait_for_its_outcome_too(on, monkeypatch, outcome, ablate):
    """The verdict is good already; the pass that computed over an in-pass load (`landing`) publishes only once that
    landed, and drops what it saved if the landing failed (no `lost` went: only this guard stops it). Ablated (the
    landing not looked at): published while the landing is pending, and after it failed."""
    if ablate:
        monkeypatch.setattr(
            kc.CtxPool,
            "_publish_state_locked",
            lambda self, st: (
                "drop"
                if st.lost_sent or (st.verdict is not None and not st.verdict.ok)
                else "hold"
                if st.bind_load and st.verdict is None
                else "post"
            ),
        )
    w = World()
    try:
        hashes = chain(12, 9)
        w.store(hashes, 6)
        assert turn(w, 9, hashes, 6, Hooks(w), urid=109)[0].ok and w.pool.verdict(9).ok
        state = [None]
        free = w.pool.ring.free_grains()
        signs = w.pool.counts["sign_tasks"]
        save_pass(w, 9, hashes, range(6, 9), seed=9, landing={9: lambda: state[0]})
        if ablate:
            assert w.pool.counts["sign_tasks"] == signs + 1
            return
        assert w.pool.counts["sign_tasks"] == signs and w.pool.counts["deferred_publications"] == 1
        w.pool.complete_saves()
        assert w.pool.counts["sign_tasks"] == signs  # still pending
        state[0] = outcome
        w.pool.complete_saves()
        if outcome:
            assert (
                w.pool.counts["sign_tasks"] == signs + 1 and w.pool.counts["deferred_released"] == 1
            )
        else:
            assert w.pool.counts["sign_tasks"] == signs and w.pool.counts["deferred_dropped"] == 1
            assert w.pool.ring.free_grains() == free
    finally:
        w.close()


@pytest.mark.parametrize("keep", [True, False], ids=["restart", "cancel"])
def test_a_request_released_with_held_publications_drops_them_and_a_late_verdict_publishes_nothing(
    on, keep
):
    w = World()
    try:
        hashes = chain(12, 10)
        w.store(hashes, 6)
        w.mover.holding = True
        assert turn(w, 10, hashes, 6, Hooks(w), urid=110)[0].ok
        free = w.pool.ring.free_grains()
        save_pass(w, 10, hashes, range(6, 9), seed=10)
        signs = w.pool.counts["sign_tasks"]
        w.pool.release(10, "restart" if keep else "cancelled", keep=keep)
        assert w.pool.counts["deferred_dropped"] == 1 and w.pool.ring.free_grains() == free
        w.mover.run_held()  # the old bind's verdict: for nobody now
        w.pool.complete_saves()
        assert w.pool.counts["sign_tasks"] == signs and not w.pool._parked
        assert w.pool.take_good_verdicts() == [] and w.pool.take_bad_verdicts() == []
    finally:
        w.close()


@pytest.mark.parametrize("landed", [True, None], ids=["landed", "pending"])
def test_a_hand_off_publishes_what_may_go_out_and_drops_the_rest(on, landed):
    """Handed off before the save completer looked again: a landing that came is published (signed after), one still
    pending is dropped -- nothing is left behind on a state that is gone."""
    w = World()
    try:
        hashes = chain(12, 11)
        w.store(hashes, 6)
        assert turn(w, 11, hashes, 6, Hooks(w), urid=111)[0].ok
        state = [None]
        free = w.pool.ring.free_grains()
        signs = w.pool.counts["sign_tasks"]
        save_pass(w, 11, hashes, range(6, 9), seed=11, landing={11: lambda: state[0]})
        state[0] = landed
        assert w.pool.handoff(11, [("g", 0, 111)])
        w.pool.complete_saves()
        if landed:
            assert (
                w.pool.counts["sign_tasks"] == signs + 1 and w.pool.counts["deferred_released"] == 1
            )
        else:
            assert w.pool.counts["sign_tasks"] == signs and w.pool.counts["deferred_dropped"] == 1
            assert w.pool.ring.free_grains() == free
        assert not w.pool._parked
    finally:
        w.close()


@pytest.mark.parametrize("ablate", [False, True], ids=["guarded", "ablated"])
def test_load_is_move_frees_host_copies_only_after_the_verdict(on, monkeypatch, ablate):
    """M4: the request's first pass ran over a landed load whose verdict is pending: no `moved` (its host copies
    stay) until the verdict comes in good. Ablated (`moved` whatever the verdict): guard 3's tripwire counts it."""
    if ablate:

        def moved_now(self, st):
            if st.move_blocks and not st.moved_sent and st.computed:
                st.moved_sent = True
                self._send_locked(st.rid, "moved", rid=st.drid, grants=list(st.grants))

        monkeypatch.setattr(kc.CtxPool, "_maybe_moved_locked", moved_now)
    w = World(load_is_move=True)
    try:
        hashes = chain(12, 12)
        w.store(hashes, 6)
        w.mover.holding = True
        assert turn(w, 12, hashes, 6, Hooks(w), urid=112)[0].ok
        save_pass(w, 12, hashes, range(6, 9), seed=12)
        w.pump()
        if ablate:
            assert w.sent("moved") and w.pool.counts["guard_moved_before_verdict"] == 1
            return
        assert not w.sent("moved") and w.pool._state(12).computed
        w.mover.run_held()
        w.pump()
        (moved,) = w.sent("moved")
        assert moved["rid"] == "112" and w.pool.counts["guard_moved_before_verdict"] == 0
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the send gate: a bad verdict restarts the request, one handler


class Requests:
    """Context-only requests as the coordinator's gate callbacks see them."""

    def __init__(self):
        self.failed, self.restarted = [], []

    def gate(self, pool, restart=True):
        def hold(req):
            state, req.state = req.state, "held"
            return state

        def unhold(req, state):
            req.state = state

        return kc.SendGate(
            lambda: pool,
            finished=lambda r: r.finished,
            hold=hold,
            unhold=unhold,
            fail=lambda r, why: self.failed.append((r.request_id, why)),
            restart=(lambda r, why: self.restarted.append((r.request_id, why)))
            if restart
            else None,
        )


@pytest.mark.parametrize("ablate", [False, True], ids=["guarded", "ablated"])
def test_the_gate_restarts_a_held_request_whose_verdict_turns_bad_and_the_executor_leaves_it_to_the_gate(
    on, monkeypatch, ablate
):
    """Held at the gate (its context computed), the verdict turns bad: take_bad_verdicts leaves it to the gate, the
    gate lets it out and restarts it -- never failed, never restarted twice. Ablated (take_bad_verdicts blind to the
    gates): the executor would restart it too."""
    if ablate:
        monkeypatch.setattr(kc, "held_rids", lambda: set())
    w, hashes = bad_world(13)
    try:
        assert turn(w, 13, hashes, 6, Hooks(w), urid=113)[0].ok
        reqs = Requests()
        gate = reqs.gate(w.pool)
        r = SimpleNamespace(request_id=13, state="done", finished=True)
        assert gate.admit([r]) == [] and gate.holding() == 1
        w.mover.run_held()  # bad
        taken = w.pool.take_bad_verdicts()
        assert gate.admit([]) == [] and gate.holding() == 0
        assert (
            [rid for rid, _ in reqs.restarted] == [13]
            and "mismatch" in reqs.restarted[0][1]
            and not reqs.failed
        )
        assert gate.counts["restarted"] == 1 and w.pool.counts["gate_bad_verdict_restarts"] == 1
        if ablate:
            assert taken == [13]
            return
        assert taken == [] and w.pool.take_bad_verdicts() == []
    finally:
        w.close()


def test_a_request_offered_with_a_bad_verdict_already_is_restarted_and_taken_off_the_executor_s_list(
    on,
):
    w, hashes = bad_world(14)
    try:
        assert turn(w, 14, hashes, 6, Hooks(w), urid=114)[0].ok
        w.mover.run_held()
        reqs = Requests()
        gate = reqs.gate(w.pool)
        r = SimpleNamespace(request_id=14, state="done", finished=True)
        assert (
            gate.admit([r]) == [] and gate.holding() == 0 and [x for x, _ in reqs.restarted] == [14]
        )
        assert w.pool.take_bad_verdicts() == []
    finally:
        w.close()


@pytest.mark.parametrize("switch", [True, False], ids=["no_restart", "off"])
def test_without_a_restart_or_without_the_switch_the_gate_fails_a_bad_verdict_as_before(
    monkeypatch, switch
):
    if switch:
        monkeypatch.setenv(LANDED_AFTER_H2D_ENV, "1")
    w, hashes = bad_world(15)
    try:
        assert turn(w, 15, hashes, 6, Hooks(w), urid=115)[0].ok
        reqs = Requests()
        gate = reqs.gate(w.pool, restart=not switch)
        r = SimpleNamespace(request_id=15, state="done", finished=True)
        assert gate.admit([r]) == []
        w.mover.run_held()
        assert gate.admit([]) == [] and [x for x, _ in reqs.failed] == [15] and not reqs.restarted
        assert r.state == "held" and gate.holding() == 1 and gate.counts.get("restarted", 0) == 0
        assert w.pool.take_bad_verdicts() == []  # the gate's (or, off, nobody's: the error path)
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the page-reuse guard


@pytest.mark.parametrize("ablate", [False, True], ids=["guarded", "ablated"])
def test_a_page_the_read_back_reads_is_rewritten_only_once_it_ran(on, ablate):
    """Right after the load landed the executor's pass slides the window: a loaded window page goes to a new block
    and is written. The worker waits for the event after_readback recorded first (its lazy wait): the read-back read
    the loaded bytes, the verdict is good. Ablated (no wait): the read-back reads the new owner's bytes -- a false
    bad verdict, the request recomputed for nothing and sound objects given up."""
    page = snapshot_blocks(6)[0]

    def slide(hooks):
        if not ablate:
            hooks.w.load_stream.wait(hooks.mark)
        hooks.w.device.write(WIN, page, page_data(WIN, 4242))

    w = World()
    try:
        hashes = chain(10, 16)
        w.store(hashes, 6)
        result, _ = turn(w, 16, hashes, 6, Hooks(w, on_landed=slide), urid=116)
        assert result.ok
        verdict = w.pool.verdict(16)
        if ablate:
            assert not verdict.ok and "mismatch" in verdict.reason
            return
        assert verdict.ok and w.pool.take_bad_verdicts() == []
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the guards' tripwires (stage 2b judges them 0)


@pytest.mark.parametrize("gated", [True, False], ids=["gated", "ungated"])
def test_a_hand_off_before_the_verdict_trips_guard_4(on, gated):
    """Through the send gate the hand-off waits for the verdict: 0. A hand-off sent around it while the read-back is
    unanswered is counted guard_handoff_before_verdict."""
    w = World()
    try:
        hashes = chain(10, 18)
        w.store(hashes, 6, seed=18)
        w.mover.holding = True
        assert turn(w, 18, hashes, 6, Hooks(w), urid=118)[0].ok and w.pool.verdict(18) is None
        if gated:
            w.mover.run_held()
            assert w.pool.verdict(18).ok
        assert w.pool.handoff(18, [("g", 0, 118)])
        assert w.pool.counts["guard_handoff_before_verdict"] == (0 if gated else 1)
    finally:
        w.close()


def test_the_executor_adds_its_guard_counters_and_nothing_else():
    w = World(tunables=tun())
    try:
        w.pool.note_executor("verdict_restarts")  # the switch off: inert
        assert "verdict_restarts" not in w.pool.counts
    finally:
        w.close()
    w = World(tunables=tun())
    try:
        w.pool.landed_after_h2d = True
        w.pool.counts.update({k: 0 for k in kc.GUARD_COUNTERS})
        w.pool.note_executor("verdict_restarts")
        w.pool.note_executor("page_read_joins", 3)
        assert (w.pool.counts["verdict_restarts"], w.pool.counts["page_read_joins"]) == (1, 3)
        with pytest.raises(KeyError):
            w.pool.note_executor("guard_handoff_before_verdict")  # ctx's own
    finally:
        w.close()
