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
"""py_executor's fit check with the dirty-byte budget (TRTLLM_KV_POOL_KEEP_BUDGET=1): a rank's
room for fit-aware late binding (TLLM_ADP_GEN_FIT_BIND, `_gen_fit_room`) counts the pages that come back there within
TRTLLM_KV_POOL_FIT_ETA_S -- held requests ready to close, pulls in flight the directory expects to land from now to
then (gen_side `fit_reclaim_pages`) --, never held pages whose pull has not gone, never a pull past its expected
landing; and TRTLLM_KV_POOL_GEN_FIT_NEED reports an unbound request's need in pull mode too.

The world (GenWorld: the real Directory, movers and the rank's pool; the rank's real gen-init gate over its free
pages): what the fit check counts past the gate's room -- what an admission may take beyond the real free pages --
stays within a bound however the pulls slip: P x horizon (the directory expects a rank's pulls one after the other at
P) plus one pull task, plus the pages already closing."""

__extra_import_path__ = ["."]

from types import SimpleNamespace

import pytest

pytest.importorskip("xxhash")
from gen_fakes import FA_PG, GEN_MACHINE, PAGE, SB, STEP_S, WIN_PG, GenWorld, gs  # noqa: E402

from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as sv2  # noqa: E402
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import gen_fit_room_of_gate  # noqa: E402

pytestmark = pytest.mark.cpu_only

TPB = 4  # the test layout's tokens per block
CAP = 8  # the gate's growth cap (tokens)
P_PAGES = (
    4  # the slipping world's P: 4 pages a second, a pull task (one segment, SB pages) a second
)


def gate_of(w):
    stats = w.kvms[0].stats()
    return sv2._GenInitHeadroom(
        {FA_PG: (stats[FA_PG][1], [None]), WIN_PG: (stats[WIN_PG][1], [TPB])}, TPB, CAP
    )


def room(w) -> int:
    py_executor = pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")
    ex = SimpleNamespace(
        _kv_pool_gen=w.pool,
        scheduler=SimpleNamespace(_gen_init_headroom=lambda active: gate_of(w)),
        kv_cache_manager=SimpleNamespace(_kv_alloc_extra_tokens=0),
        max_draft_len=0,
    )
    return py_executor.PyExecutor._gen_fit_room(ex, [])[0]


def held(w, rid: int, blocks: int):
    req = w.request(rid, blocks)
    w.receive(req)
    w.step()
    assert not w.terminate(req)
    return req


@pytest.mark.parametrize("budget", [False, True])
def test_the_fit_room_counts_the_pulls_due_within_the_horizon_and_none_overdue(monkeypatch, budget):
    """Its 8 pages held, their pulls in flight, expected within a step and not landed 1.2 s later (the mover holds
    them): overdue, they do not count -- the room is the gate's. A pull expected 0.5 s from now counts within the 1 s
    horizon, one 5 s from now only within a horizon of 10 s; without the budget nothing ever does."""
    monkeypatch.delenv(gs.FIT_ETA_S_ENV, raising=False)
    w = GenWorld(writeback="pull", slots=64, win_slots=256, win_pages=2, keep_budget=budget)
    try:
        w.movers[GEN_MACHINE].hold = True
        held(w, 1, 8)
        w.step(int(1.2 / STEP_S))
        assert gs.fit_eta_s() == 1.0  # (the default horizon)
        base = gen_fit_room_of_gate(gate_of(w), CAP)[0]
        assert room(w) == base
        now = w.pool._clock()
        w.pool._eta = [(8, now + 0.5)]  # (as a room's answer would say it)
        assert room(w) == base + (8 if budget else 0)
        w.pool._eta = [(8, now + 5.0)]
        assert room(w) == base
        monkeypatch.setenv(gs.FIT_ETA_S_ENV, "10")
        assert room(w) == base + (8 if budget else 0)
        w.pool._eta = [(8, now - 0.1)]
        assert room(w) == base
    finally:
        w.close()


def test_when_pulls_slip_or_fail_the_fit_room_stays_within_p_x_horizon_of_the_real_one(monkeypatch):
    """P fixed at 4 pages a second, the horizon 2 s, the mover holding every pull: three requests of 8 pages held,
    their 6 pull tasks of 4 pages going out a second apart. At every step what the fit check counts past the gate's
    room (`over`: what an admission may take past the real free pages) is at most P x 2 s + one task = 12 pages:
    - late: the pulls never land, each counts until its expected landing and not after -- once all are overdue the
      room is the gate's again, the pulls still in flight;
    - failed: the mover answers them failed, the directory pulls them again with new expected landings, and the
      bound holds as before;
    - landed: the pulls go through, the pages come back for real and nothing is counted past the gate."""
    monkeypatch.setenv(gs.FIT_ETA_S_ENV, "2")
    bound = 2 * P_PAGES + SB
    w = GenWorld(
        writeback="pull",
        slots=64,
        win_slots=256,
        win_pages=2,
        keep_budget=True,
        pull_gibps_fixed=P_PAGES * PAGE / (1 << 30),
    )
    try:
        mover = w.movers[GEN_MACHINE]
        mover.hold = True
        for rid in (1, 2, 3):
            held(w, rid, 8)
        seen = []

        def over() -> int:
            o = room(w) - gen_fit_room_of_gate(gate_of(w), CAP)[0]
            assert 0 <= o <= bound, (o, w.pool._eta, w.pool._clock())
            seen.append(o)
            return o

        for _ in range(
            int(3.0 / STEP_S)
        ):  # the pulls go out a second apart and are counted till they are due
            w.step()
            over()
        assert max(seen) > 0 and len(mover.held) >= 3
        for _ in range(
            int(8.0 / STEP_S)
        ):  # late: past every expected landing, still held by the mover
            w.step()
            over()
        assert mover.held and over() == 0
        for _ in range(
            3
        ):  # failed: answered failed, pulled again (new expected landings), failed again
            for task, _ in list(mover.held):
                w.router.post(
                    {
                        "op": "landed",
                        "peer": mover.peer,
                        "task": task["task"],
                        "rid": task["rid"],
                        "version": task["version"],
                        "group": task["group"],
                        "pages": len(task["pages"]),
                        "pull": "failed",
                        "ok": False,
                        "mismatch": [],
                        "mismatch_pages": 0,
                        "bad": [],
                        "bad_pages": 0,
                        "nonfinite": 0,
                    }
                )
            mover.held.clear()
            for _ in range(int(3.0 / STEP_S)):
                w.step()
                over()
        assert w.d.counts.get("pull_failed", 0) > 0
        mover.hold = False
        mover.release()
        for _ in range(int(10.0 / STEP_S)):  # landed: the pages come back for real
            w.step()
            over()
        assert over() == 0 and not w.pool._eta
    finally:
        w.close()


def test_the_horizon_is_seconds_at_least_0(monkeypatch):
    monkeypatch.setenv(gs.FIT_ETA_S_ENV, "2.5")
    assert gs.fit_eta_s() == 2.5
    monkeypatch.setenv(gs.FIT_ETA_S_ENV, "-1")
    with pytest.raises(ValueError):
        gs.fit_eta_s()
