# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A TensorRT-LLM rank maps the arenas its node's host daemons lend (atrium/adapters/trtllm/hostdshared.py,
TRTLLM_ATRIUM_HOSTD_SHARED=1) and reads them over C2C.

- Two processes, nothing faked but CUDA: a daemon process lends a real memfd arena (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd.shared) on a real
  socket; this process maps it read-only (SCM_RIGHTS), registers it in pieces that no copy range crosses (CUDA's side
  faked behind the backend's ``shared_arena_io``), reads the daemon's bytes, and retires the mapping when the daemon
  exits.
- The flow (test_trtllm_flow.Deployment and the prefix-streaming fakes): generation ranks on node1, whose host daemons
  lend their arenas (a real memfd and socket each, the fake world's memory behind them): a generation rank's landing
  from its own node's daemon arena is a copy-engine copy, never a NIC read, while its spill into that arena stays a
  NIC write; the switch off, or a daemon that does not lend, reads over the NIC as before; a failure at any step
  leaves the arena to the NIC, counted with its reason; a daemon's restart maps its new memfd, and the old mapping is
  closed only once the landing that was in flight on it ended."""
import os
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("msgpack")
import fake_prefix_stream as fps  # noqa: E402
import test_trtllm_flow as flow  # noqa: E402
from fake_kvcm import FA, FakeHostdAgent, FakeHostdArena  # noqa: E402
from test_trtllm_flow import Deployment, toks  # noqa: E402
from test_trtllm_prefix_stream import ADDRS, CTX_CAPS, GEN_CAPS, first_turn, ps_k  # noqa: E402

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import hostdshared as H  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import transport as T  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import HostDaemon  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import sharedmem  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from vendored import LAUNCHER_PATH  # noqa: E402

S = fps.LandingState
SERVERS = []  # (the flow's daemons' sockets, closed after each test)


@pytest.fixture(autouse=True)
def _close_servers():
    yield
    while SERVERS:
        SERVERS.pop().close()


class FakeIO:
    """The CUDA side of a reader (no GPU): registrations recorded (``fail``: "register" refuses them), the store the
    fake world's memory of the daemon (the fake copy engines read it), cut every ``cut`` bytes."""

    def __init__(self, fail=None, cut=4096):
        self.fail, self.cut = fail, int(cut)
        self.registered, self.unregistered = {}, []

    def register(self, addr, n):
        if self.fail == "register":
            raise RuntimeError("cudaHostRegister: cudaErrorHostMemoryAlreadyRegistered")
        self.registered[addr] = n

    def unregister(self, addr):
        self.unregistered.append(addr)
        del self.registered[addr]

    def store(self, arena, base):
        n = int(arena["size"])
        return ("host", arena["owner"]), n, list(range(self.cut, n, self.cut))


def lending(header=None):
    """A host daemon class of the flow harness that lends its arena: a real sealed memfd of its fake arena's size on
    a real socket (what tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd --shared serves; the fake world's memory stays the bytes the fakes copy).
    ``header``: fields that override the header it sends (a daemon that lends another boot)."""

    class Lending(HostDaemon):
        def __init__(self, name, host, numa, arena, agents, channel, **kw):
            fd = sharedmem.sealed_memfd(name, arena.size)
            sharedmem.seal_size(fd)
            ro = sharedmem.readonly(fd)
            os.close(fd)
            srv = sharedmem.FdServer(f"@atrium-test-{name}-{os.getpid()}-{time.monotonic_ns()}", ro,
                                     {"size": arena.size, "name": name})
            SERVERS.append(srv)
            super().__init__(name, host, numa, arena, agents, channel, shared=srv, **kw)
            srv.header.update(header or {})

    return Lending


def world(monkeypatch, lend=True, maps=True, fail=None, cut=4096, header=None, owner_boot=False):
    """Context ranks on node0; generation ranks of server srv-a on node1 (ranks 0, 1, no host arena of their own) and
    node2 (ranks 2, 3); node1's host is two host daemons (NUMA 0 and 1) that lend their arenas where ``lend``. The
    generation ranks of node1 map them where ``maps`` (TRTLLM_ATRIUM_HOSTD_SHARED=1 on the rank; CUDA's side a FakeIO
    of ``fail`` and ``cut`` per rank). ``owner_boot``: every rank declares it (TRTLLM_ATRIUM_OWNER_BOOT=1). Returns
    (deployment, the ranks' prefix_stream modules, gen 0's FakeIO)."""
    ios = {}
    if lend:
        monkeypatch.setattr(flow, "HostDaemon", lending(header))
    mods, ranks = {}, []

    def setup(r):
        mods[r.cfg.name] = mod = fps.Module(prefill_end=True)
        place = None
        if r.role == "gen":
            place = ("srv-a", len(ranks))
            r.be.numa = len(ranks) % 2
            ranks.append(r)
        r.ps_attach(mod, env={"TRTLLM_ATRIUM_PREFIX_RELEASE": "prefill_end", "TRTLLM_ATRIUM_GEN_LANDING": "1"},
                    place=place, addrs=ADDRS.get(r.cfg.host, ()))
        r.hshared = H.SharedArenas(r, env={"TRTLLM_ATRIUM_HOSTD_SHARED": "1" if maps else "0"})
        r.owner_boot = owner_boot
        r.be.shared_arena_io = lambda name=r.cfg.name: ios.setdefault(name, FakeIO(fail, cut))

    d = Deployment(ctx_nodes=1, gen_nodes=2, per_node=2, caps={"ctx": CTX_CAPS, "gen": GEN_CAPS}, rank_setup=setup,
                   hostd_hosts=("node1",), hostd_bytes=16384)
    settle(d)
    return d, mods, ios.setdefault(d.gen(0).cfg.name, FakeIO(fail, cut))


def settle(d, rounds=50):
    """Pumps until no rank has a mapping under way (one step per pump: the real pool thread wakes itself for it)."""
    for _ in range(rounds):
        if not any(r.hshared.todo for r in d.ranks.values()):
            return
        d.pump(1)
    raise AssertionError("mappings still under way")


def lent(g):
    """The arenas of ``g``'s node that its node's daemons lend (READY ``shared``)."""
    return sorted(i for i, a in g.arenas.items() if a.get("shared"))


def daemon_arenas(g):
    return sorted(i for i, a in g.arenas.items() if a["owner"].startswith("hostd-") and int(a["node"]) == g.node)


def admit(d, mods, g, conv2, ref, k, **kw):
    """The second turn's admission on ``g`` (staged toward node2, rank 2: rung 2 for a node1 gen is the main copy in
    its own node's daemon arena): (rid, cache, request, state, k its receive leaves out)."""
    return fps.gen_admit(d, g, mods[g.cfg.name], ref, conv2, k=k, released=True, rank_hint=2, **kw)


def second_turn(d, mods, seed=21):
    """Turn 1 decodes on node1's gen 0 and spills its prompt into node1's daemon arenas; turn 2 prefills on ctx 0 and
    is staged toward node2. Returns (ctx rank, gen 0, rid, ref, cache, request, conversation, k)."""
    r0, g = d.ctx(0), d.gen(0)
    conv = toks(seed, 41)
    first_turn(d, conv)
    conv2 = conv + toks(seed + 100, 18)
    rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, server_id="srv-a", rank_hint=2)
    assert yes is True
    return r0, g, rid, ref, c, req, conv2, ps_k(req, m, conv2)


def finish(d, r0, g, rid, ref, c, conv2, kout, grid, gc):
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


# ------------------------------------------------------------------------------------------------------- the flow
def test_a_gen_lands_from_its_nodes_lent_arena_over_c2c_and_still_spills_into_it_over_the_nic(monkeypatch):
    """Without the mapping the landing below read k blocks over the NIC (test_trtllm_prefix_stream's test of a host
    daemon of the gen's own node): here it reads them by the copy engines from the mapping, and the turn's spill into
    the same arena is still a NIC write (the mapping is read-only)."""
    d, mods, io = world(monkeypatch)
    g, far = d.gen(0), d.gen(2)
    mine = daemon_arenas(g)
    assert len(mine) == 2 and lent(g) == mine and lent(far) == [] and lent(d.ctx(0)) == []
    for i in mine:
        sh = g.arenas[i]["shared"]
        owner = d.hostds[g.arenas[i]["owner"]]
        assert sh == {"socket": owner.shared.name, "boot": owner.boot} and owner.shared.served >= 1
        assert g._source(None, i) == (T.SHARED_ARENA, T.NODE_HOST) and not g._via_nic(i)
        assert g._source(None, i, write=True) == (T.HOSTD_ARENA, T.NODE_HOST) and g._via_nic(i, write=True)
    assert g.counters["hostd_shared_mapped"] == 2 and g.counters["hostd_shared_pinned_bytes"] == 2 * 16384
    assert sorted(io.registered.values()) == [16384] * 2  # (16 KiB each: one piece, PIECE bytes at most)
    svc = d.svc
    host1 = svc.host_locs[svc.parts[g.cfg.name].node]
    assert host1.shared and svc.parts[g.cfg.name].loc.maps_shared
    paths, ls = svc.core.cfg.paths, svc.core.ls
    assert svc.core._rate(ls[host1], ls[svc.parts[g.cfg.name].loc]) == paths.c2c_in  # (its node's GPU: C2C)
    assert svc.core._rate(ls[host1], ls[svc.parts[far.cfg.name].loc]) == paths.nic  # (another node's: the NIC)
    w0 = d.world.nic_bytes["write"]
    r0, g, rid, ref, c, req, conv2, k = second_turn(d, mods)
    assert g.counters["move_bytes_nic_host_node"] > 0 and g.counters["move_failed"] == 0  # (its spill: NIC writes)
    assert d.world.nic_bytes["write"] - w0 == g.counters["move_bytes_nic_host_node"]  # (none by its copy engines)
    nic0 = d.world.nic_bytes["read"]  # (data reads over the fake NIC; the ctx ranks' warm-ups apart)
    grid, gc, greq, state, kout = admit(d, mods, g, conv2, ref, k)
    assert state == S.DONE_REMOTE and kout == k and d.svc.counters["gen_plans_rungs_2"] == 1
    d.verify_cache(g.be.k, gc, conv2, k)
    assert g.counters["gen_land_bytes_ce"] == k * g.be.page_bytes(FA) and g.counters["gen_land_bytes_nic"] == 0
    assert d.world.nic_bytes["read"] == nic0 and g.counters["arena_map_failed"] == 0
    finish(d, r0, g, rid, ref, c, conv2, kout, grid, gc)


@pytest.mark.parametrize("lend,maps", [(True, False), (False, True)])
def test_without_both_sides_the_arena_is_read_over_the_nic_as_before(monkeypatch, lend, maps):
    """A rank without the switch declares nothing and gets no ``shared`` entry; a daemon that does not lend gets no
    mapping. Either way the landing reads over the NIC, the service prices the host as before, and nothing is
    mapped or registered."""
    d, mods, io = world(monkeypatch, lend=lend, maps=maps)
    g = d.gen(0)
    hello = g.hello  # (its hello's capabilities)
    sent = []
    g.ch.send, send = (lambda m: sent.append(m)), g.ch.send
    hello()
    g.ch.send = send
    assert (P.CAP_MAPS_HOSTD_SHARED in sent[0]["capabilities"]) == maps
    assert lent(g) == [] and g.counters["hostd_shared_mapped"] == 0 and not io.registered
    assert all(g._source(None, i)[0] == T.HOSTD_ARENA and g._via_nic(i) for i in daemon_arenas(g))
    svc = d.svc
    assert not svc.host_locs[svc.parts[g.cfg.name].node].shared or not svc.parts[g.cfg.name].loc.maps_shared
    host1 = svc.host_locs[svc.parts[g.cfg.name].node]
    assert svc.core._rate(svc.core.ls[host1], svc.core.ls[svc.parts[g.cfg.name].loc]) == svc.core.cfg.paths.nic
    r0, g, rid, ref, c, req, conv2, k = second_turn(d, mods)
    grid, gc, greq, state, kout = admit(d, mods, g, conv2, ref, k)
    assert state == S.DONE_REMOTE and g.counters["gen_land_bytes_nic"] == k * g.be.page_bytes(FA)
    assert g.counters["gen_land_bytes_ce"] == 0
    finish(d, r0, g, rid, ref, c, conv2, kout, grid, gc)


@pytest.mark.parametrize("why", ["register", "boot", "connect"])
def test_a_failed_step_leaves_the_arena_to_the_nic_counted_and_undone(monkeypatch, why):
    """CUDA refuses the registration, the daemon lends another boot than READY names, or the socket cannot be
    reached: nothing is mapped or registered (what a step did is undone), the reason is counted once per arena,
    the arena is not tried again under that boot, and the landing reads over the NIC."""
    if why == "connect":
        monkeypatch.setattr(sharedmem, "connect", lambda name, timeout_s=1.0: (_ for _ in ()).throw(
            ConnectionRefusedError(111, "Connection refused")))
    d, mods, io = world(monkeypatch, fail="register" if why == "register" else None,
                        header={"boot": "another"} if why == "boot" else None)
    g = d.gen(0)
    assert g.counters[f"hostd_shared_fallback_{why}"] == 2 and g.counters["hostd_shared_mapped"] == 0
    assert not io.registered and g.counters["hostd_shared_pinned_bytes"] == 0
    assert all(g._via_nic(i) for i in daemon_arenas(g)) and not g.hshared.todo and not g.hshared.maps
    d.hub.deliver([(g.cfg.name, d.svc._ready_msg(d.svc.parts[g.cfg.name]))])  # (another READY, the same boots)
    d.pump(1)
    assert not g.hshared.todo and g.counters[f"hostd_shared_fallback_{why}"] == 2  # (not tried again)
    r0, g, rid, ref, c, req, conv2, k = second_turn(d, mods)
    grid, gc, greq, state, kout = admit(d, mods, g, conv2, ref, k)
    assert state == S.DONE_REMOTE and g.counters["gen_land_bytes_nic"] == k * g.be.page_bytes(FA)
    finish(d, r0, g, rid, ref, c, conv2, kout, grid, gc)


def test_registration_goes_one_piece_per_pump_off_the_landings_way(monkeypatch):
    """Each pump registers one piece (the pool thread wakes itself for the next); until the last one the arena is
    read over the NIC, then over C2C; the registration time is reported."""
    monkeypatch.setattr(H, "PIECE", 4096)
    d, mods, io = world(monkeypatch, cut=1024)
    g = d.gen(0)
    assert sorted(io.registered.values()) == [4096] * 8 and g.lat["hostd_shared_register_ms"].summary()["n"] == 2
    # (again from a READY under new boots: watched step by step)
    i = daemon_arenas(g)[0]
    m = g.hshared.maps[i]
    g.hshared.retire(i, "test")
    entry = dict(g.arenas[i], shared=dict(g.arenas[i]["shared"], boot=m.boot))
    g.hshared.todo.append(H._Map(i, entry))
    steps = []
    while g.hshared.todo:
        g.hshared.pump(time.monotonic())
        steps.append(g._source(None, i)[0])
        for h in d.hostds.values():  # (the daemons' loops: they serve the descriptor)
            h.shared.pump()
    assert steps[-5:] == [T.HOSTD_ARENA] * 4 + [T.SHARED_ARENA]  # (4 pieces: the last one makes it C2C)
    assert set(steps[:-5]) == {T.HOSTD_ARENA} and len(steps) >= 6  # (the connect, the descriptor when sent)


def test_a_daemon_restart_maps_its_new_memfd_and_closes_the_old_mapping_once_its_landing_ended(monkeypatch):
    """A landing reads node1's daemon arena over C2C, its copies slow, when that daemon restarts (its process exits:
    its connection ends; a new process says hello with a new boot and a new memfd). The old mapping is retired at
    once (no new read goes through it) but closed (unregistered, unmapped) only after the landing in flight ended;
    the new boot's memfd is mapped. Without the retired-import rule's count of a generation rank's landings it was
    closed under the copies."""
    monkeypatch.setattr(H, "WATCH_S", 0.0)
    d, mods, io = world(monkeypatch)
    r0, g, rid, ref, c, req, conv2, k = second_turn(d, mods)
    old = {i: g.hshared.maps[i] for i in daemon_arenas(g)}
    npieces = sum(len(m.pieces) for m in old.values())
    g.be.delay = 1 << 40  # (its copies' events do not complete until the test lets them)
    rid2 = d.rid = d.rid + 1
    gc = g.be.k.new_cache(np.asarray(conv2, np.int64), None)
    g.be.k.grow(gc, -(-len(conv2) // 4), history=len(conv2))
    lander = mods[g.cfg.name].get_lander()
    greq = fps.Req(rid2, ref, len(conv2), k=k, hint=None, rank_hint=2)
    greq.py_disaggregated_params.prefix_stream_released = True
    lander.start(rid2, greq, k, {FA: [int(x) for x in gc.fa[:k]]}, None)
    for _ in range(5):
        d.pump(1)
    assert g._gl_live and g._gl_live[0].posted and g.counters["gen_land_bytes_ce"] == 0  # (in flight)
    g.be.delay = 1
    for name in sorted(n for n in d.hostds if n.startswith("hostd-node1")):  # (both of node1's daemons restart)
        h = d.hostds[name]
        h.shared.close()  # (its process exits: the connection ends)
        new = flow.HostDaemon(name, h.host, h.numa, FakeHostdArena(d.world, name, 16384),
                              [(2 * h.numa + j, FakeHostdAgent(name, 2 * h.numa + j)) for j in (0, 1)],
                              d.hub.channel(name), clock=d.hub.clock, health=h.health)
        d.hostds[name] = new
    g.pump(0)  # (the connections' end: retired, not closed, under the landing)
    assert g.counters["hostd_shared_retired_daemon_gone"] == 2 and not g.hshared.maps
    assert not io.unregistered and all(m.base for m in old.values()) and len(g._retired) == 2
    for h in d.hostds.values():
        if h.name.startswith("hostd-node1"):
            h.hello()
    d.pump()
    settle(d)
    assert {m.boot for m in g.hshared.maps.values()} == {d.hostds[g.arenas[i]["owner"]].boot for i in old}
    assert set(g.hshared.maps) == set(old) and not io.unregistered  # (the old mappings: the landing still runs)
    assert g._gl_live and len(g._retired) == 2
    for e in list(g.be.events):  # (the copies complete)
        g.be.events[e] = 0
    state = S.PENDING
    for _ in range(200):
        state = lander.poll(rid2)
        if state != S.PENDING:
            break
        d.pump(1)
    assert state in (S.DONE_REMOTE, S.FAILED)
    d.pump(2)
    assert len(io.unregistered) == npieces and not g._retired and all(not m.base for m in old.values())
    assert g.counters["imports_closed"] == 2


def test_with_owner_boots_a_slice_planned_on_a_retired_mapping_is_refused_not_read_from_the_new_process(monkeypatch):
    """TRTLLM_ATRIUM_OWNER_BOOT=1: a landing's slices over C2C are paced (one now, the rest later) when the daemons
    restart. The mapping its first slice used is retired; the next slice would go over the NIC to the new process,
    whose boot the grant does not name: it is refused (read_refused_boot), the rung fails, and nothing is read from
    the new process. (A slice planned over C2C was checked at the rung's start only: it was read from the new
    process.)"""
    monkeypatch.setattr(H, "WATCH_S", 0.0)
    d, mods, io = world(monkeypatch, owner_boot=True)
    r0, g, rid, ref, c, req, conv2, k = second_turn(d, mods)
    assert d.svc.parts[g.cfg.name].declares(P.CAP_OWNER_BOOT)
    g._gl_slice, g._gl_rate["ce"] = 1, 1e-3  # (one block per slice, the next one far later)
    rid2 = d.rid = d.rid + 1
    gc = g.be.k.new_cache(np.asarray(conv2, np.int64), None)
    g.be.k.grow(gc, -(-len(conv2) // 4), history=len(conv2))
    lander = mods[g.cfg.name].get_lander()
    greq = fps.Req(rid2, ref, len(conv2), k=k, hint=None, rank_hint=2)
    greq.py_disaggregated_params.prefix_stream_released = True
    lander.start(rid2, greq, k, {FA: [int(x) for x in gc.fa[:k]]}, None)
    for _ in range(5):
        d.pump(1)
    rec = g._gl_live[0]
    assert rec.next == 1 and len(rec.chunks) == k and rec.chunks[0][3] == "ce"
    nic0 = d.world.nic_bytes["read"]
    for name in sorted(n for n in d.hostds if n.startswith("hostd-node1")):
        h = d.hostds[name]
        h.shared.close()
        new = flow.HostDaemon(name, h.host, h.numa, FakeHostdArena(d.world, name, 16384),
                              [(2 * h.numa + j, FakeHostdAgent(name, 2 * h.numa + j)) for j in (0, 1)],
                              d.hub.channel(name), clock=d.hub.clock, health=h.health)
        d.hostds[name] = new
        new.hello()
    g._gl_free_at["ce"] = 0.0
    state = S.PENDING
    for _ in range(200):
        state = lander.poll(rid2)
        if state != S.PENDING:
            break
        d.pump(1)
    assert state == S.FAILED and g.counters["read_refused_boot"] >= 1 and g.counters["gen_land_rung2_failed"] == 1
    assert d.world.nic_bytes["read"] == nic0


def test_the_daemons_exit_retires_the_mapping_and_a_ready_without_it_too(monkeypatch):
    """The daemon's connection ends: the mapping is retired (daemon_gone) and, nothing in flight, closed at the next
    pass; the arena is read over the NIC until a READY lends it again. A READY that no longer lends an arena retires
    its mapping (replaced)."""
    monkeypatch.setattr(H, "WATCH_S", 0.0)
    d, mods, io = world(monkeypatch)
    g = d.gen(0)
    a, b = daemon_arenas(g)
    na = len(g.hshared.maps[a].pieces)
    d.hostds[g.arenas[a]["owner"]].shared.close()
    d.pump(2)
    assert g.counters["hostd_shared_retired_daemon_gone"] == 1 and g._source(None, a)[0] == T.HOSTD_ARENA
    assert len(io.unregistered) == na and g.counters["imports_closed"] == 1
    d.hub.deliver([(g.cfg.name, d.svc._ready_msg(d.svc.parts[g.cfg.name]))])  # (READY still lends it: that boot
    d.pump(2)  # exited, nothing is tried)
    assert not g.hshared.todo and g.counters["hostd_shared_fallback_connect"] == 0
    m = d.svc._ready_msg(d.svc.parts[g.cfg.name])
    for x in m["arenas"]:
        x.pop("shared", None)
    d.hub.deliver([(g.cfg.name, m)])
    d.pump(2)
    assert g.counters["hostd_shared_retired_replaced"] == 1 and not g.hshared.maps and g.counters["imports_closed"] == 2
    assert g.counters["hostd_shared_pinned_bytes"] == 0


# ------------------------------------------------------------------------------------------------------- two processes
DAEMON = textwrap.dedent("""
    import ctypes, select, sys, time
    sys.path.insert(0, sys.argv[1])
    from atrium.hostd.shared import SharedArena, serve
    a = SharedArena(int(sys.argv[2]), 0, chunk=1 << 20, free_fn=lambda n: 1 << 40, name="hostd-test-0")
    for i in range(0, a.size, 4096):
        ctypes.c_uint64.from_address(a.base + i).value = i * 7 + 1
    srv = serve(a, "hostd-test-0")
    srv.header["boot"] = "boot-1"
    print(srv.name, a.thp, flush=True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30:  # (its loop, until its stdin ends: the test lets it exit)
        srv.pump()
        if select.select([sys.stdin], [], [], 0.005)[0] and not sys.stdin.read(1):
            break
""")


class Layout:
    """A KV layout (SlotStore.host_like's ``layout``): layer group 1 with one pool of 2,048-byte slots, layer group 0
    with two pools of 1,024-byte slots."""

    groups = [NS(layer_group_id=1, pools=[NS(slot_bytes=2048)]),
              NS(layer_group_id=0, pools=[NS(slot_bytes=1024), NS(slot_bytes=1024)])]


class CutIO(H.CudaHostIO):
    """CudaHostIO's store and cuts on a fake layout; registration recorded (no CUDA)."""

    def __init__(self):
        self.be = NS(layout=Layout())
        self.registered = []

    def register(self, addr, n):
        self.registered.append((addr, n))

    def unregister(self, addr):
        self.registered = [x for x in self.registered if x[0] != addr]


def test_a_rank_maps_another_processs_lent_arena_read_only_and_lets_go_when_it_exits(monkeypatch):
    """A daemon process lends a 4 MiB memfd arena. This process maps it from READY's socket and boot, reads the
    daemon's bytes through the mapping, cannot map it writable, registers it in pieces of at most PIECE bytes that end
    at the carving's pool regions (a run of slots stays in its pool: no copy range crosses a piece's end; a region
    larger than PIECE is one piece), and retires the mapping when the daemon exits."""
    size = 4 << 20
    p = subprocess.Popen([sys.executable, "-c", DAEMON, LAUNCHER_PATH, str(size)], stdout=subprocess.PIPE,
                         stdin=subprocess.PIPE, text=True)
    try:
        name, thp = p.stdout.readline().split()
        monkeypatch.setattr(H, "PIECE", 1 << 20)
        io = CutIO()
        retired = []
        rank = NS(node=0, cfg=NS(caps=None), counters=__import__("collections").Counter(),
                  lat=__import__("collections").defaultdict(lambda: NS(add=lambda v: None)), ch=NS(wake=lambda: None),
                  be=NS(shared_arena_io=lambda: io), _log=lambda level, msg: None,
                  _retire_mapping=lambda key, store, label, close: retired.append((key, label, close)))
        hs = H.SharedArenas(rank, env={"TRTLLM_ATRIUM_HOSTD_SHARED": "1"})
        entry = {"idx": 3, "node": 0, "size": size, "owner": "hostd-test-0", "num_slots": {"1": 1000, "0": 600},
                 "shared": {"socket": name, "boot": "boot-1"}}
        hs.on_ready({3: entry})
        for _ in range(500):
            hs.pump(time.monotonic())
            if not hs.todo:
                break
            time.sleep(0.002)  # (the daemon process serves from its own loop)
        assert hs.mapped(3) and rank.counters["hostd_shared_maps_made"] == 1
        m = hs.maps[3]
        import ctypes

        assert [ctypes.c_uint64.from_address(m.base + i).value for i in (0, 4096, size - 4096)] == [
            1, 4096 * 7 + 1, (size - 4096) * 7 + 1]
        fd, header, conn = sharedmem.fetch(name)
        try:
            assert header == {"size": size, "name": "hostd-test-0", "boot": "boot-1"}
            with pytest.raises(PermissionError):
                import mmap

                mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
            conn.close()
        # the carving: group 1 [0, 2,048,000), group 0's pools [2,048,000, 2,662,400) and [2,662,400, 3,276,800)
        assert m.used == 3276800 and m.pieces == [(0, 2048000), (2048000, 614400), (2662400, 614400)]
        assert rank.counters["hostd_shared_pinned_bytes"] == m.used
        assert [(m.base + o, n) for o, n in m.pieces] == io.registered
        p.stdin.close()
        p.wait(10)
        for _ in range(20):
            hs.pump(time.monotonic() + 1)
            if retired:
                break
        assert retired and retired[0][0] == ("shared", 3) and retired[0][1] == ("hostd-test-0", "boot-1")
        assert not hs.mapped(3) and rank.counters["hostd_shared_retired_daemon_gone"] == 1
        assert ctypes.c_uint64.from_address(m.base + 4096).value == 4096 * 7 + 1  # (mapped until closed)
        retired[0][2]()  # (quiet: closed)
        assert not io.registered and not m.base and rank.counters["hostd_shared_pinned_bytes"] == 0
    finally:
        p.kill()
        p.wait()


def test_pieces_end_only_at_cuts_and_stay_under_the_piece_size_where_they_can():
    assert H.pieces([10, 20, 30], 40, piece=15) == [(0, 10), (10, 10), (20, 10), (30, 10)]
    assert H.pieces([10, 20, 30], 40, piece=25) == [(0, 20), (20, 20)]
    assert H.pieces([50], 60, piece=25) == [(0, 50), (50, 10)]  # (no earlier cut: a larger piece)
    assert H.pieces([], 60, piece=100) == [(0, 60)]
