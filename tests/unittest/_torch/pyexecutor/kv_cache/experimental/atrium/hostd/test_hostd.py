"""The host daemon's pieces (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd) and what the core and the service do for it, without NICs or GPUs:

- the core: units of a passive host never move to another passive host (nobody could move the bytes); a node with no
  GPU location takes its role from ``node_roles`` (its host is read over the NICs);
- the service: a host daemon's arena carved like the whole-head ranks' (split by their window share, or their unified
  chunks); a host -> host move into a passive host is written by each source arena's owner; a host daemon on a node
  with GPU workers' arenas is refused; a daemon that is silent is lost only past ``host_timeout_s``;
- the daemon: its hello, heartbeats, RESET and late WELCOME; its NIC agents without NIXL's progress thread, the arena
  registered in pieces of at most 2 GiB per rail; the arena itself (NUMA-bound anonymous memory, stopped at the
  floor); its size by a rank's rules; the rails next to its NUMA node."""

import collections
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from conftest import FakeClock, MiB, small_cfg  # noqa: E402
from fake_kvcm import FA, PAGE_BYTES, WIN, FakeHostdAgent, FakeHostdArena  # noqa: E402
from test_trtllm_flow import Deployment  # noqa: E402

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, Location  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import HostDaemon  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import arena as A  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402

GiB = 1 << 30


# ----------------------------------------------------------------------------------------------- core
def test_units_never_move_between_two_passive_hosts():
    ctx = Location(GPU, 0, 0, CTX, 100 * MiB)
    host0 = Location(HOST, 0, None, NONE, 100 * MiB)
    host1 = Location(HOST, 1, None, NONE, 100 * MiB, passive=True)
    host2 = Location(HOST, 2, None, NONE, 100 * MiB, passive=True)
    d = Directory(small_cfg(), [ctx, host0, host1, host2], node_roles={1: GEN, 2: GEN})
    ls = d.ls
    assert d._targets[ls[host1]] == [ls[host0]] and d._targets[ls[host2]] == [ls[host0]]
    assert set(d._targets[ls[host0]]) == {ls[host1], ls[host2]}  # (written into by the owner of the source)
    assert set(d._targets[ls[ctx]]) == {ls[host0], ls[host1], ls[host2]}
    assert d.node_role == {0: CTX, 1: GEN, 2: GEN}
    p = d.cfg.paths
    assert d._rate(ls[host1], ls[ctx]) == p.nic  # (a generation node's host: read over the NIC)
    plain = Directory(small_cfg(), [Location(GPU, 0, 0, CTX, 100 * MiB), Location(HOST, 1, None, NONE, 100 * MiB)])
    assert 1 not in plain.node_role and plain._rate(plain.states[1], plain.states[0]) == p.fabric_host_read


# ----------------------------------------------------------------------------------------------- service
def test_a_daemons_arena_is_carved_like_the_ranks():
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1, arena_slots={FA: 30, WIN: 10}, hostd_nodes=1,
                   hostd_bytes=10_000)
    svc = d.svc
    frac = 10 * PAGE_BYTES[WIN] / (30 * PAGE_BYTES[FA] + 10 * PAGE_BYTES[WIN])  # (the rank's window share: 1/2)
    for h in d.hostds.values():
        ar = next(a for a in svc.arenas if a.owner.name == h.name)
        n_win = int(10_000 * frac) // PAGE_BYTES[WIN]
        assert ar.num_slots == {WIN: n_win, FA: (10_000 - n_win * PAGE_BYTES[WIN]) // PAGE_BYTES[FA]}
        assert ar.chunks is None and h.ready["carve"]["bytes"] <= 10_000
        assert h.ready["carve"]["num_slots"] == {str(k): v for k, v in ar.num_slots.items()}
    u = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1, unified=True, hostd_nodes=1, hostd_bytes=10_000)
    for h in u.hostds.values():
        ar = next(a for a in u.svc.arenas if a.owner.name == h.name)
        chunk = h.ready["carve"]["unified"]["chunk"]
        assert ar.chunks is not None and chunk == u.ctx(0).be.arena_chunk
        assert ar.chunks.n_chunks == 10_000 // chunk and h.ready["carve"]["bytes"] == ar.chunks.n_chunks * chunk


def test_a_host_move_into_a_passive_host_is_written_by_each_source_arenas_owner():
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2, hostd_nodes=1, hostd_bytes=16384)
    svc = d.svc
    ctx_ar = [a for a in svc.arenas if a.owner.role == "ctx"]
    src = np.concatenate([P.global_slot(ctx_ar[0].idx, [3, 4]), P.global_slot(ctx_ar[1].idx, [7])])
    dst_loc = svc.host_locs[1]
    assert dst_loc.passive
    mv = types.SimpleNamespace(id=10**9, kind="fa", reason="demote", src=svc.host_locs[0], dst=dst_loc,
                               nbytes=3 * PAGE_BYTES[FA], done=False)
    svc._src_slots = lambda m: src
    per = {}
    svc._route_host_move(mv, per)
    writes = {name: m["moves"] for name, m in per.items()}
    assert set(writes) == {ctx_ar[0].owner.name, ctx_ar[1].owner.name}
    for a in ctx_ar:
        (o,) = writes[a.owner.name]
        assert o["op"] == "write" and set(P.split_global_slot(P.unpack(o["src_slots"]))[0]) == {a.idx}
        dst = P.unpack(o["dst_slots"])
        assert all(svc.arenas[int(x)].owner.role == P.HOSTD for x in P.split_global_slot(dst)[0])
    assert svc.counters["move_host_write_sent"] == 1 and svc.counters["move_host_split"] == 1


def test_a_daemon_on_a_node_with_gpu_workers_arenas_is_refused():
    from fake_kvcm import FakeBackend, FakeKvcm, World

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rank import AtriumRank, RankConfig
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.client import LoopbackHub
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService

    world = World()
    svc = AtriumService(2)
    hub = LoopbackHub(svc)
    be = FakeBackend(FakeKvcm(world, "ctx-node0-0", {FA: 40, WIN: 20}), 8, {FA: 8, WIN: 8})
    rank = AtriumRank(be, hub.channel("ctx-node0-0"), RankConfig("ctx", "ctx-node0-0", "node0", 0))
    rank.hello()
    h = HostDaemon("hostd-node0-0", "node0", 0, FakeHostdArena(world, "hostd-node0-0", 4096),
                   [(0, FakeHostdAgent("hostd-node0-0", 0))], hub.channel("hostd-node0-0"),
                   health=lambda: {"numa_free": 0, "rss": 0})
    with pytest.raises(ValueError, match="host daemons and GPU workers"):
        h.hello()


def test_a_silent_daemon_is_lost_only_past_its_timeout():
    clock = FakeClock()
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1, hostd_nodes=1, clock=clock)
    svc = d.svc
    name = next(iter(d.hostds))
    d.stalled.add(name)
    clock.advance(svc.host_timeout_s - 1)
    d.pump()
    d.hub.tick()
    assert not svc.parts[name].lost
    clock.advance(2)
    d.pump()
    d.hub.tick()
    assert svc.parts[name].lost and svc.counters["hostd_lost_silent"] == 1
    assert svc.stats()["hostd"][name]["lost"] is True
    # (0: never by silence)
    d2 = Deployment(ctx_nodes=1, gen_nodes=0, per_node=1, hostd_nodes=1, clock=clock)
    d2.svc.host_timeout_s = 0.0
    d2.stalled.update(d2.hostds)
    clock.advance(1000)
    d2.hub.tick()
    assert not any(d2.svc.parts[n].lost for n in d2.hostds)


# ----------------------------------------------------------------------------------------------- the daemon
class _Channel:
    def __init__(self):
        self.sent, self.inbox = [], collections.deque()

    def send(self, m):
        self.sent.append(m)

    def poll(self, timeout_s):
        out = list(self.inbox)
        self.inbox.clear()
        return out


def _daemon(clock, size=1 << 20):
    agents = [(2, FakeHostdAgent("h", 2)), (3, FakeHostdAgent("h", 3))]
    agents[0][1].dram_bounds = lambda: [0, 1 << 19, 1 << 20]
    arena = types.SimpleNamespace(base=0x1000, size=size, blob=None)
    ch = _Channel()
    h = HostDaemon("h", "node7", 1, arena, agents, ch, heartbeat_s=1.0, boot="b1", clock=clock,
                   health=lambda: {"numa_free": 5, "rss": 6}, late_retry_s=60.0)
    return h, ch


def test_the_daemons_hello_heartbeats_and_answers():
    clock = FakeClock()
    h, ch = _daemon(clock)
    h.hello()
    m = ch.sent[-1]
    assert m["t"] == P.HELLO and m["role"] == P.HOSTD and m["host"] == "node7" and m["numa"] == 1
    assert m["arena"]["size"] == 1 << 20 and m["arena"]["base"] == 0x1000 and m["arena"]["blob"] is None
    assert [x["rail"] for x in m["arena"]["nic"]] == [2, 3] and m["arena"]["nic"][1]["meta"] == b"h@rail3"
    assert m["arena"]["dram_bounds"] == [0, 1 << 19, 1 << 20]
    h.pump()
    assert ch.sent[-1] == {"t": P.FREE, "numa_free": 5, "rss": 6}
    n = len(ch.sent)
    h.pump()
    assert len(ch.sent) == n  # (the next heartbeat a second later)
    clock.advance(1.0)
    h.pump()
    assert ch.sent[-1]["t"] == P.FREE and h.counters["heartbeats"] == 2
    assert all(a.progressed == 3 for _, a in h.agents)
    ch.inbox.append({"t": P.READY, "node": 3, "host_loc": 9, "arena": 4,
                     "carve": {"num_slots": {"1": 8}, "page_bytes": {"1": 16}, "unified": None, "bytes": 128}})
    h.pump()
    assert h.ready["arena"] == 4 and not h.counters["carve_too_big"]
    ch.inbox.append({"t": P.READY, "carve": {"bytes": (1 << 20) + 1}})
    h.pump()
    assert h.counters["carve_too_big"] == 1
    ch.inbox.append({"t": P.RESET})
    h.pump()
    assert ch.sent[-1]["t"] == P.HELLO and h.counters["resets"] == 1 and h.ready is None
    ch.inbox.append({"t": P.CONFIG, "gen_host_path": "nic"})
    h.pump()
    assert not [k for k in h.counters if k.startswith("msg_unknown")]


def test_a_late_daemon_stops_its_heartbeats_and_says_hello_again_later():
    clock = FakeClock()
    h, ch = _daemon(clock)
    h.hello()
    ch.inbox.append({"t": P.WELCOME, "name": "h", "late": True})
    h.pump()
    n = len(ch.sent)
    clock.advance(59)
    h.pump()
    assert len(ch.sent) == n  # (no heartbeats: the service would answer each with a RESET)
    clock.advance(2)
    h.pump()
    assert ch.sent[-1]["t"] == P.HELLO and h.counters["hellos"] == 2


class _Nixl:
    configs = []

    class nixl_agent:
        def __init__(self, name, cfg):
            self.name, self.cfg, self.regs, self.notifs = name, cfg, [], 0

        def register_memory(self, rows, kind):
            self.regs.append((kind, rows))

        def get_agent_metadata(self):
            return self.name.encode()

        def get_new_notifs(self):
            self.notifs += 1
            return {}

    @classmethod
    def nixl_agent_config(cls, **kw):
        cls.configs.append(kw)
        return kw


def test_the_arena_is_registered_per_rail_without_a_progress_thread():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.nic import REG_MAX

    _Nixl.configs.clear()
    arena = types.SimpleNamespace(base=1 << 40, size=5 * GiB)
    agents = A.register(arena, [2, 3], "h", nixl=_Nixl, tls="rc,self")
    assert [r for r, _ in agents] == [2, 3]
    assert _Nixl.configs == [{"enable_prog_thread": False, "backends": ["UCX"]}] * 2
    for r, a in agents:
        assert a.env["UCX_TLS"] == "rc,self" and a.env["UCX_NET_DEVICES"] == f"rdma_vf_rail{r}:1"
        ((kind, rows),) = a.agent.regs
        assert kind == "DRAM" and all(n <= REG_MAX for _, n, _, _ in rows) and sum(n for _, n, _, _ in rows) == 5 * GiB
        assert a.dram_bounds()[0] == 1 << 40 and a.dram_bounds()[-1] == (1 << 40) + 5 * GiB
        a.progress()
        assert a.agent.notifs == 1
    # a rank's agent keeps NIXL's progress thread (the default config, as before)
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.nic import NicAgent

    _Nixl.configs.clear()
    NicAgent("r", "dev", nixl=_Nixl)
    assert _Nixl.configs == [{"backends": ["UCX"]}]


def test_a_nixl_that_wants_cuda_memory_support_beside_gpus_gets_cuda_copy_added_once():
    """Beside GPUs, some NIXL builds refuse the daemon's default transports (rc,self: no CUDA memory support); the
    agent is made once more with cuda_copy added and the daemon says so. Another failure, or a refusal of a list that
    has cuda_copy already, raises as before; a NIXL that accepts rc,self (TensorRT-LLM's) is never retried."""
    refusal = ("Invalid UCX_TLS=rc,self for NIXL UCX backend: NVIDIA GPU(s) are present, but this setting does not "
               "enable CUDA memory support. Add cuda_copy")

    class Picky(_Nixl):
        made, refuse_all = [], False

        class nixl_agent(_Nixl.nixl_agent):
            def __init__(self, name, cfg):
                super().__init__(name, cfg)
                self.tls = os.environ.get("UCX_TLS")
                Picky.made.append(self.tls)

            def register_memory(self, rows, kind):
                if Picky.refuse_all or "cuda_copy" not in self.tls.split(","):
                    raise RuntimeError(refusal)
                super().register_memory(rows, kind)

    arena, said = types.SimpleNamespace(base=1 << 40, size=1 * GiB), []
    agents = A.register(arena, [2], "h", nixl=Picky, tls="rc,self", log=said.append)
    assert Picky.made == ["rc,self", "rc,self,cuda_copy"] and agents[0][1].env["UCX_TLS"] == "rc,self,cuda_copy"
    assert len(said) == 1 and "registering again with rc,self,cuda_copy" in said[0]
    Picky.made.clear()
    Picky.refuse_all = True  # (a refusal of a list that has cuda_copy already: no retry)
    with pytest.raises(RuntimeError, match="CUDA memory support"):
        A.register(arena, [2], "h", nixl=Picky, tls="rc,cuda_copy", log=said.append)
    assert Picky.made == ["rc,cuda_copy"]
    A.register(arena, [2], "h", nixl=_Nixl, tls="rc,self", log=said.append)
    assert len(said) == 1  # (accepted at once: no retry, nothing said)


@pytest.mark.skipif(not os.path.exists("/sys/devices/system/node/node0"), reason="no NUMA node 0")
def test_the_arena_is_bound_populated_and_stops_at_the_floor():
    a = A.HostArena(8 << 20, 0, floor=0, chunk=2 << 20, free_fn=lambda n: 1 << 40)
    try:
        assert a.size == 8 << 20 and a.base % (4096) == 0 and not a.stopped
        import ctypes

        assert ctypes.c_uint8.from_address(a.base + (5 << 20)).value == 0  # (mapped, readable)
    finally:
        a.close()
    free = iter([100 << 20, 100 << 20, 10 << 20, 10 << 20])
    b = A.HostArena(8 << 20, 0, floor=50 << 20, chunk=2 << 20, free_fn=lambda n: next(free))
    try:
        assert b.size == 4 << 20 and "floor" in b.stopped
    finally:
        b.close()
    with pytest.raises(RuntimeError, match="nothing populated"):
        A.HostArena(8 << 20, 0, floor=1 << 50, chunk=2 << 20, free_fn=lambda n: 1 << 30)


@pytest.mark.parametrize("worker", [True, False])
def test_the_arena_is_sized_by_a_ranks_rules(monkeypatch, worker):
    import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform.hostmem as H

    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB", "80,88")
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER", "40,48")
    monkeypatch.delenv("TRTLLM_ATRIUM_HOST_GIB", raising=False)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_MAX_GIB", "1000")
    reclaimed = []
    monkeypatch.setattr(H, "reclaim_numa", lambda n, want: reclaimed.append((n, want)) or {"touched_gib": 1.0})
    monkeypatch.setattr(H, "reclaim_want", lambda n: 7 * GiB)
    monkeypatch.setattr(H, "wait_boost", lambda n: 0)
    monkeypatch.setattr(H, "numa_free_bytes", lambda n: 400 * GiB)
    monkeypatch.setattr(H, "numa_watermarks", lambda n: {"min": 6 * GiB, "low": 8 * GiB, "high": 12 * GiB, "boost": 0})
    nbytes, reserve, out = A.size_arena(1, worker)
    want = 48 if worker else 88  # (NUMA node 1's value of the list)
    assert reserve == want * GiB and nbytes == (400 - want) * GiB and reclaimed == [(1, 7 * GiB)]
    assert out["reserve_asked"].startswith("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB" + ("_WORKER=40,48" if worker
                                                                                   else "=80,88"))
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_GIB", "100")
    reclaimed.clear()
    nbytes, reserve, _ = A.size_arena(1, worker)
    assert nbytes == 100 * GiB and reserve == want * GiB and not reclaimed  # (explicit: no reclaim; the floor stays)


def test_the_daemon_drops_the_start_up_cache_first_only_when_asked(monkeypatch):
    """TRTLLM_ATRIUM_HOSTD_DROP_CACHE=1: the model's page cache is dropped before the reclaim and a reclaim stopped with
    no progress is retried harder, as a rank does; off (the default): the plain reclaim alone, as before."""
    import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform.hostmem as H

    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER", "40,48")
    monkeypatch.delenv("TRTLLM_ATRIUM_HOST_GIB", raising=False)
    monkeypatch.delenv("TRTLLM_ATRIUM_RECLAIM", raising=False)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_MAX_GIB", "1000")
    monkeypatch.setenv("TRTLLM_ATRIUM_RECLAIM_RETRY_GIB", "48")
    calls = []
    results = []
    monkeypatch.setattr(H, "cache_candidates", lambda: ["/model"])
    monkeypatch.setattr(H, "try_drop_caches", lambda: "off")
    monkeypatch.setattr(H, "reclaim_want", lambda n: 7 * GiB)
    monkeypatch.setattr(H, "drop_page_cache", lambda paths: calls.append(("drop", tuple(paths))) or 500 * GiB)
    monkeypatch.setattr(H, "reclaim_numa", lambda n, want: calls.append(("reclaim", n)) or results.pop(0))
    monkeypatch.setattr(H, "cached_bytes", lambda paths: {p: 377 * GiB for p in paths})
    monkeypatch.setattr(H, "numa_meminfo", lambda n: {"MemFree": 29 * GiB, "FilePages": 377 * GiB, "Dirty": 0})
    monkeypatch.setattr(H, "wait_boost", lambda n: 0)
    monkeypatch.setattr(H, "numa_free_bytes", lambda n: 400 * GiB)
    monkeypatch.setattr(H, "numa_watermarks", lambda n: {"min": 6 * GiB, "low": 8 * GiB, "high": 12 * GiB, "boost": 0})
    stuck = {"stopped": "no reclaim progress", "file_left_gib": 376.8}

    monkeypatch.delenv("TRTLLM_ATRIUM_HOSTD_DROP_CACHE", raising=False)
    results[:] = [dict(stuck)]
    _, _, out = A.size_arena(1, True)
    assert calls == [("reclaim", 1)] and "dropped_gib" not in out and "retry" not in out["reclaim"]

    monkeypatch.setenv("TRTLLM_ATRIUM_HOSTD_DROP_CACHE", "1")
    calls.clear()
    results[:] = [dict(stuck), {"file_left_gib": 12.0}]
    nbytes, reserve, out = A.size_arena(1, True)
    assert calls == [("drop", ("/model",)), ("reclaim", 1), ("drop", ("/model",)), ("reclaim", 1)]
    assert out["dropped_gib"] == 500.0 and out["reclaim"]["retry"]["again"]["file_left_gib"] == 12.0
    assert reserve == 48 * GiB and nbytes == (400 - 48) * GiB

    calls.clear()
    results[:] = [{"file_left_gib": 9.0}]  # (progress: no retry)
    _, _, out = A.size_arena(1, True)
    assert calls == [("drop", ("/model",)), ("reclaim", 1)] and "retry" not in out["reclaim"]


def test_rails_and_cpus_of_a_numa_node(tmp_path):
    assert A.parse_cpulist("0-3,8,10-11\n") == [0, 1, 2, 3, 8, 10, 11]
    for r, numa in ((0, 1), (1, 1), (2, 0), (3, 0)):
        p = tmp_path / "class" / "infiniband" / f"rdma_vf_rail{r}" / "device"
        p.mkdir(parents=True)
        (p / "numa_node").write_text(f"{numa}\n")
    assert A.numa_rails(1, sys_root=str(tmp_path)) == [0, 1] and A.numa_rails(0, sys_root=str(tmp_path)) == [2, 3]
    assert A.numa_rails(1, sys_root=str(tmp_path / "none")) == [2, 3]  # (no sysfs: the GB300 tray's layout)


# ----------------------------------------------------------------------------------------------- without memory
def test_an_arena_without_room_raises_arena_empty_as_before():
    with pytest.raises(A.ArenaEmpty, match="host arena of 1 bytes") as e:
        A.HostArena(1, 0, free_fn=lambda n: 1 << 40)
    assert isinstance(e.value, ValueError) and isinstance(e.value, RuntimeError)  # (what the two cases raised)


def test_allow_empty_turns_no_room_into_an_empty_arena():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd.daemon import _arena_or_empty

    def no_room():
        raise A.ArenaEmpty("host arena: nothing populated (floor)")

    ar = _arena_or_empty(no_room, 1, True, "h")
    assert isinstance(ar, A.EmptyArena) and ar.size == 0 and ar.base == 0 and ar.numa == 1 and "floor" in ar.stopped
    with pytest.raises(A.ArenaEmpty):
        _arena_or_empty(no_room, 1, False, "h")  # (off: the daemon exits, as before)
    sentinel = object()
    assert _arena_or_empty(lambda: sentinel, 1, True, "h") is sentinel


def test_an_empty_daemon_says_hello_with_no_memory_and_beats():
    clock = FakeClock()
    ch = _Channel()
    h = HostDaemon("h", "node7", 1, A.EmptyArena(1, "no room"), [], ch, heartbeat_s=1.0, boot="b1", clock=clock,
                   health=lambda: {"numa_free": 5, "rss": 6})
    h.hello()
    m = ch.sent[-1]
    assert m["t"] == P.HELLO and m["arena"]["size"] == 0 and m["arena"]["nic"] == [] and m["arena"]["dram_bounds"] == []
    h.pump()
    assert ch.sent[-1] == {"t": P.FREE, "numa_free": 5, "rss": 6}
    ch.inbox.append({"t": P.READY, "node": 3, "host_loc": None, "arena": None, "empty": True,
                     "carve": {"num_slots": {}, "page_bytes": {"1": 16}, "unified": None, "bytes": 0}})
    h.pump()
    assert h.ready["empty"] and not h.counters["carve_too_big"]
    clock.advance(1.0)
    h.pump()
    assert h.counters["heartbeats"] == 2


def test_an_arena_keeps_the_cgroup_margin_only_when_asked(monkeypatch):
    import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform.hostmem as H

    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER", "40,48")
    monkeypatch.delenv("TRTLLM_ATRIUM_HOST_GIB", raising=False)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_MAX_GIB", "1000")
    monkeypatch.setenv("TRTLLM_ATRIUM_RECLAIM", "0")
    monkeypatch.setattr(H, "wait_boost", lambda n: 0)
    monkeypatch.setattr(H, "numa_free_bytes", lambda n: 400 * GiB)
    monkeypatch.setattr(H, "numa_watermarks", lambda n: {"min": 6 * GiB, "low": 8 * GiB, "high": 12 * GiB, "boost": 0})
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import cgroup as G

    monkeypatch.setattr(G, "headroom", lambda: 200 * GiB)
    monkeypatch.delenv("TRTLLM_ATRIUM_CGROUP_MARGIN_GIB", raising=False)
    nbytes, _, out = A.size_arena(1, True)
    assert nbytes == (400 - 48) * GiB and "cgroup_cap_gib" not in out
    monkeypatch.setenv("TRTLLM_ATRIUM_CGROUP_MARGIN_GIB", "16")
    nbytes, reserve, out = A.size_arena(1, True)
    assert nbytes == (200 - 16) * GiB and out["cgroup_cap_gib"] == 184.0 and reserve == 48 * GiB
    monkeypatch.setattr(G, "headroom", lambda: 500 * GiB)  # (room enough: no cut)
    nbytes, _, out = A.size_arena(1, True)
    assert nbytes == (400 - 48) * GiB and "cgroup_cap_gib" not in out
    monkeypatch.setattr(G, "headroom", lambda: None)  # (no limit visible: no cut)
    assert A.size_arena(1, True)[0] == (400 - 48) * GiB
    monkeypatch.setattr(G, "headroom", lambda: 100 * GiB)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER", "40,48")
    monkeypatch.setattr(H, "numa_meminfo", lambda n: {"MemFree": 300 * GiB, "FilePages": 150 * GiB})
    assert H.reclaim_want(1) == (100 - 16) * GiB  # (the touch: at most the room less the margin)
    monkeypatch.delenv("TRTLLM_ATRIUM_CGROUP_MARGIN_GIB")
    assert H.reclaim_want(1) > (100 - 16) * GiB  # (off: the NUMA rule alone)
