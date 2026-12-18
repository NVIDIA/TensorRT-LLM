# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Owner boots on the TensorRT-LLM rank (adapters/trtllm/stores.py, service/ownerboots.py), with the CPU fakes of
test_trtllm_flow and the gen pool on (a ctx lands a prompt from a gen's HBM, over the NIC):

- off (the default), a rank does not declare owner_boot: its loads carry no boots and nothing is checked;
- on (TRTLLM_ATRIUM_OWNER_BOOT=1), every rank declares owner_boot; each handle of another process's memory is labelled with the boot its PEER_EXPORT
  or READY named, and every load names its owners' boots;
- a load whose owner the grant does not name, or names under another boot than its handle's, is refused before
  anything is posted (no byte moves): the request computes;
- a new process under a gen's name: a plan granted against it that reaches the ctx before its READY is refused (the
  ctx's handle maps the old process); the READY drops the old handles and the next plan lands through new ones;
- a FABRIC import of a replaced process is closed only once the landings and moves in flight at its READY ended."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rank import AtriumRank, RankConfig  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_kvcm import FakeBackend, FakeKvcm  # noqa: E402
from test_trtllm_flow import FA, REWIND, WIN, Deployment, _turn, toks  # noqa: E402


@pytest.fixture(autouse=True)
def _owner_boot_on(monkeypatch, request):
    if "off" not in request.node.name:
        monkeypatch.setenv("TRTLLM_ATRIUM_OWNER_BOOT", "1")


def _deployment():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True)
    return d, d.ctx(0), d.gen(0)


def test_off_a_rank_declares_nothing_and_checks_nothing():
    d, rc, g = _deployment()
    assert not rc.owner_boot and not d.svc.parts[rc.cfg.name].declares(P.CAP_OWNER_BOOT)
    a = toks(50, 41)
    _turn(d, d.ctx(1), g, a)
    plans = []
    on_plan = rc._on_plan
    rc._on_plan = lambda m: plans.append(m) or on_plan(m)
    assert _landed_from(d, rc, g, a + toks(51, 5)) > 0
    assert plans and all("boots" not in x for m in plans for x in m.get("loads", ()))
    assert all("boot" not in x for x in rc.locs.values()) and not rc._store_boot.get(("vram", g.loc))
    assert not rc.counters["read_refused_boot"]
    d.check()


def _new_process(d, old, hold=()):
    """A new process under ``old``'s name (empty GPU and arena, another boot) says hello; the READYs the service sends
    to the ranks in ``hold`` are taken out of their inboxes and returned (not delivered yet)."""
    name = old.cfg.name
    kv = FakeKvcm(d.world, name, {FA: old.be.k.num_slots[FA], WIN: old.be.k.num_slots[WIN]})
    be = FakeBackend(kv, REWIND, old.be.arena_slots, delay=1, nic=True)
    r = AtriumRank(be, d.hub.channel(name), RankConfig(old.role, name, old.cfg.host, old.cfg.device, checksum=1,
                                                         release_slice=3, log_s=1e9, free_report_s=1.0))
    r.snap_reserve_target = 2
    r.land_poll_s = 0.0
    r.chunk_tokens = old.chunk_tokens
    r.boot = old.boot + "-next"
    d.ranks[name] = r
    r.hello()
    held = {}
    for h in hold:
        held[h.cfg.name] = [m for m in h.ch.inbox if m.get("t") == P.READY]
        for m in held[h.cfg.name]:
            h.ch.inbox.remove(m)
    d.pump()
    assert r.ready
    return r, held


def _landed_from(d, rc, g, conv):
    """A request of ``conv`` on ``rc``: the blocks it landed (0: computed)."""
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    grid, gc = d.handoff(rc, c, g, ref, conv)
    d.ctx_free(rc, rid, c)
    d.gen_end(g, grid, gc)
    return m


def test_a_load_names_its_owners_boot_and_the_handle_carries_it():
    d, rc, g = _deployment()
    a = toks(1, 41)
    _turn(d, d.ctx(1), g, a)  # (at rest on g: the gen pool; rc's own tree does not have it)
    plans = []
    on_plan = rc._on_plan
    rc._on_plan = lambda m: plans.append(m) or on_plan(m)
    assert _landed_from(d, rc, g, a + toks(2, 9)) > 0
    gen_loads = [x for m in plans for x in m.get("loads", ()) if x["src"] == g.loc]
    assert gen_loads and all(x["boots"] == {g.cfg.name: g.boot} for x in gen_loads)
    assert rc._store_boot[("vram", g.loc)] == g.boot
    assert {x["name"]: x["boot"] for x in rc.locs.values()}[g.cfg.name] == g.boot
    assert not rc.counters["read_refused_boot"]
    d.check()


def test_a_grant_of_another_boot_or_without_the_owner_is_refused_before_any_read():
    d, rc, g = _deployment()
    svc = d.svc
    real = svc._read_boots
    for i, wrong in enumerate(({g.cfg.name: "another"}, {})):
        a = toks(30 + i, 41)
        _turn(d, d.ctx(1), g, a)  # (at rest on g; rc's own tree does not have it)
        svc._read_boots = lambda reader, loc, slots, wrong=wrong: {"boots": dict(wrong)}
        before = d.world.nic_bytes.get("gpu_read", 0)
        assert _landed_from(d, rc, g, a + toks(10 + i, 5)) == 0, "the request computes"
        assert rc.counters["read_refused_boot"] == i + 1
        assert d.world.nic_bytes.get("gpu_read", 0) == before, "nothing was read"
        svc._read_boots = real
    a = toks(40, 41)
    _turn(d, d.ctx(1), g, a)
    assert _landed_from(d, rc, g, a + toks(20, 5)) > 0 and rc.counters["read_refused_boot"] == 2
    d.check()


def test_a_plan_against_a_new_process_before_its_ready_is_refused_then_lands_after():
    d, rc, g = _deployment()
    a, b = toks(4, 41), toks(5, 41)
    _turn(d, d.ctx(1), g, a)
    assert _landed_from(d, rc, g, a + toks(6, 5)) > 0  # (rc holds a handle of g's first process)
    old_boot = g.boot
    g2, held = _new_process(d, g, hold=[rc])
    assert held[rc.cfg.name], "the new process's READY to rc is held back"
    _turn(d, d.ctx(1), g2, b)  # (b at rest on the new process)
    m = _landed_from(d, rc, g2, b + toks(7, 5))
    assert m == 0 and rc.counters["read_refused_boot"] == 1, "rc's handle maps the old process"
    assert rc._store_boot[("vram", g2.loc)] == old_boot
    old = rc._stores[("vram", g2.loc)]
    for msg in held[rc.cfg.name]:
        rc.ch.inbox.append(msg)
    d.pump()
    # the READY dropped the old handle; the NIC warm-up may already have made the new process's (it warms a replaced
    # process again, at a step the wall clock places on any pump)
    vram = ("vram", g2.loc)
    assert rc._stores.get(vram) is not old and rc._store_boot.get(vram) in (None, g2.boot), \
        "the READY dropped the old handle"
    assert _landed_from(d, rc, g2, b + toks(8, 5)) > 0
    assert rc._store_boot[("vram", g2.loc)] == g2.boot != old_boot and rc.counters["read_refused_boot"] == 1
    d.check()


def test_a_replaced_import_closes_once_the_landings_and_moves_of_its_ready_ended():
    d, rc, g = _deployment()
    rc.be.imports.add(("arena", 7))
    landing, move = object(), [99]
    rc._landing.append(landing)
    rc._moves.append(move)
    rc._retire(("arena", 7), 7)
    assert rc.be.closed_imports == [] and len(rc._retired) == 1 and rc.counters["imports_retired"] == 1
    rc._landing.remove(landing)
    rc._close_retired()
    assert rc.be.closed_imports == [], "a move of its time still runs"
    assert rc.counters["imports_retired_open"] == 1
    rc._moves.remove(move)
    rc._landing.append(object())  # (a landing started after the READY reads through new handles only)
    rc._close_retired()
    assert rc.be.closed_imports == [("arena", 7)] and not rc._retired and rc.counters["imports_closed"] == 1
    assert rc.counters["imports_retired_open"] == 0


def test_off_a_replaced_arena_import_is_closed_only_after_its_copies_too(monkeypatch):
    """The deferred close holds whatever the switch (a bug fix: the mapping was closed at once at the READY)."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import stores

    monkeypatch.setattr(stores, "_RETIRED_LONG", 3)
    d, rc, g = _deployment()
    assert not rc.owner_boot
    idx = next(i for i, a in rc.arenas.items() if a.get("owner") == g.cfg.name)
    rc.be.imports.add(("arena", idx))
    rc._stores[("arena", idx)] = "old mapping"
    landing = object()
    rc._landing.append(landing)
    arenas = {i: dict(a) for i, a in rc.arenas.items()}
    arenas[idx]["blob"] = b"another export"
    rc._retire_replaced({lc: dict(x) for lc, x in rc.locs.items()}, arenas)
    assert ("arena", idx) not in rc._stores and rc.be.closed_imports == [] and rc.counters["arena_replaced"] == 1
    for _ in range(3):
        rc._close_retired()
    assert rc.counters["imports_retired_open_long"] == 1, "a retired import left open is made visible"
    rc._landing.remove(landing)
    rc._close_retired()
    assert rc.be.closed_imports == [("arena", idx)]


def test_a_ready_that_names_another_process_retires_the_old_handles_only():
    d, rc, g = _deployment()
    rc._stores[("gpu", g.loc)] = "old pools"
    rc._store_boot[("gpu", g.loc)] = g.boot
    rc.be.imports.add(("gpu", g.cfg.name))
    locs = {lc: dict(x) for lc, x in rc.locs.items()}
    rc._retire_replaced(locs, {i: dict(a) for i, a in rc.arenas.items()})  # (the same processes: nothing goes)
    assert rc._stores[("gpu", g.loc)] == "old pools"
    locs[g.loc]["boot"] = "a new process"
    rc._retire_replaced(locs, {i: dict(a) for i, a in rc.arenas.items()})
    assert ("gpu", g.loc) not in rc._stores and ("gpu", g.loc) not in rc._store_boot
    assert rc.be.closed_imports == [("gpu", g.cfg.name)], "nothing in flight: closed at once"
    assert np.all([k[1] != g.loc for k in rc._stores])


def test_a_host_read_whose_grant_does_not_name_its_owner_is_given_up_unread():
    from test_trtllm_flow import _fill_gen_host, _host_world

    d = _host_world()
    d.svc._read_boots = lambda reader, loc, slots: {"boots": {}}  # (a grant that names nobody)
    _fill_gen_host(d)  # (the gen node's small host makes room by host reads into a ctx node's)
    sent = d.svc.counters["move_host_read_sent"]
    assert sent > 0 and d.svc.counters["move_demote_failed"] == sent
    assert sum(r.counters["read_refused_boot"] for r in d.ranks.values()) == sent
    assert not d.world.nic_bytes.get("read"), "no host read was posted"
    d.check()
