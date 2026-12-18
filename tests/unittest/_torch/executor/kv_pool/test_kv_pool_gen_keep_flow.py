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
"""kv_pool/gen_side.py's part of the keep flow balance (KEEP_FLOW_ENV with KEEP_ENV in pull_lazy; the directory's
side is test_kv_pool_directory_keep_flow.py): every room report carries admit_bps -- D, the FA bytes this rank's own
admissions took a second, an EWMA of KEEP_FLOW_TAU_S_ENV -- and grow_bps (its live decodes' growth). Two ranks that
admit different bytes report different D's (never a share of the instance's). The directory's E and pause come back
on precopy_plan answers and show on the rank's stats lines. Off -- the switch 0, or without KEEP_ENV -- the reports
are as before."""

__extra_import_path__ = ["."]

import math

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import TPB  # noqa: E402
from gen_fakes import PAGE, STEP_S, GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only

TAU = 1.0  # D's time constant here (s)


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        kw.setdefault("directory_writeback", "d2h")  # (the pools' own part; the directory's: below)
        kw.setdefault("keep_on_gen", True)
        kw.setdefault("keep_flow", True)
        kw.setdefault("keep_flow_tau_s", TAU)
        w = GenWorld(writeback="pull_lazy", **kw)
        for mover in w.movers.values():
            mover.hold = True  # no landing: what ends stays held
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def test_each_rank_s_d_is_the_fa_bytes_its_own_admissions_took_a_second(world):
    """Rank 0 admits three requests of 8 blocks, rank 1 one of 2: one step later their first reports' D's are 24
    and 2 pages over that step, through the EWMA's weight -- 12 to 1, not an even share -- and each one's G is its
    live decodes x tokens a second x FA bytes a token."""
    w = world(ranks=2)
    for rid in (1, 2, 3):
        w.receive(w.request(rid, 8, rank=0), rank=0)
    w.receive(w.request(4, 2, rank=1), rank=1)
    w.step()
    r0, r1 = w.rooms(0)[0], w.rooms(1)[0]
    rate = (1 - math.exp(-STEP_S / TAU)) / STEP_S
    assert r0["admit_bps"] == pytest.approx(
        24 * PAGE * rate, rel=1e-6, abs=1
    )  # (sent as whole bytes/s)
    assert r1["admit_bps"] == pytest.approx(2 * PAGE * rate, rel=1e-6, abs=1)
    assert r0["admit_bps"] == pytest.approx(12 * r1["admit_bps"], rel=1e-4)
    for rank, live in ((0, 3), (1, 1)):
        model = w.pools[rank].model
        grow = live * model.tok_per_step / model.step_s * PAGE / TPB
        assert w.rooms(rank)[0]["grow_bps"] == pytest.approx(grow, rel=1e-6, abs=1)
    w.step(
        int(2.0 / STEP_S)
    )  # nothing more admitted: D decays (e^-1 a tau; sampled every 0.1 s, reported 1 s)
    assert (
        w.pools[0]._admit_bps < 0.2 * r0["admit_bps"]
        and w.rooms(0)[-1]["admit_bps"] < 0.5 * r0["admit_bps"]
    )
    lazy = w.pools[0].stats()["lazy"]
    assert (
        lazy["room"]["admit_bps"] == w.rooms(0)[-1]["admit_bps"] and lazy["keep_flow"]["live"] == 3
    )
    assert "keep flow: D " in w.pools[0].report_line() and "E unknown" in w.pools[0].report_line()


def test_the_directory_s_e_and_pause_come_back_on_plan_answers(world):
    """With the directory's keep_on (pull_lazy and keep_on_gen there too), a plan answer after the rank's first
    room says the rank's E and pause: its stats lines show them."""
    w = world(directory_writeback="pull_lazy")
    w.d.keep_on_gen = True  # (the directory's own switch; GenWorld's keep_on_gen is the pools')
    req = w.request(1, 8)
    w.receive(req)
    w.step()
    assert w.d._flow["g/0"]["D"] == w.rooms(0)[0]["admit_bps"]
    assert not w.terminate(req)  # (its end asks for a plan at once)
    w.until(lambda: w.pool._flow_dir is not None, steps=100)
    f = w.pool.stats()["lazy"]["keep_flow"]
    assert f["E_gibps"] == round(int(w.d._flow["g/0"]["E"]) / (1 << 30), 3)
    assert f["keep_paused"] is w.d._flow["g/0"]["paused"] is False
    assert (
        "keep on, paused 0 s in all (the directory's)" in w.pool.report_line()
        and f["keep_paused_s"] == 0.0
    )


@pytest.mark.parametrize("arm", ["flow_off", "keep_off"])
def test_without_the_switch_or_keep_on_gen_the_room_reports_are_as_before(world, arm):
    w = world(keep_flow=arm != "flow_off", keep_on_gen=arm != "keep_off")
    w.receive(w.request(1, 8))
    w.step()
    assert w.rooms() and not {"admit_bps", "grow_bps"} & set(w.rooms()[0])
    assert "keep_flow" not in w.pool.stats()["lazy"] and "keep flow" not in w.pool.report_line()


def test_the_switch_is_on_unless_0(monkeypatch):
    monkeypatch.delenv(gs.KEEP_FLOW_ENV, raising=False)
    assert gs.keep_flow_on()
    monkeypatch.setenv(gs.KEEP_FLOW_ENV, "0")
    assert not gs.keep_flow_on()
    monkeypatch.setenv(gs.KEEP_FLOW_ENV, "1")
    assert gs.keep_flow_on()
