"""Who the directory waits for, and members without memory (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.quorum, membership, records):

- an empty host daemon (``--allow-empty``, an arena of 0 bytes) is a member that came: the directory is built with
  it, it has no arena and adds no capacity, its READY says so; alone on its node, that node has no host location; a
  daemon that comes back empty leaves its old arena lost;
- ``--expect-timeout-s``: past it after the first hello the directory is built with who came, every one gets its
  READY, and the log names what is missing by role; unset, the directory waits; with only host daemons it waits for a
  GPU worker; a member after the build is late."""

import pytest

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rank import AtriumRank, RankConfig  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import HostDaemon  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd.arena import EmptyArena  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import quorum  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.client import LoopbackHub  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService  # noqa: E402
from conftest import FakeClock  # noqa: E402
from fake_kvcm import FA, WIN, FakeBackend, FakeHostdAgent, FakeHostdArena, FakeKvcm, World  # noqa: E402


class _Bed:
    """A ctx rank on node0 (GPU 0) and host daemons on later nodes over a loopback hub; ``empty``: the daemons that
    have no arena (no NIC agents either)."""

    def __init__(self, expect, daemons, empty=(), expect_timeout_s=None, ranks=(("node0", 0),)):
        self.clock = FakeClock()
        self.world = World()
        self.svc = AtriumService(expect, expect_timeout_s=expect_timeout_s)
        self.hub = LoopbackHub(self.svc, clock=self.clock)
        self.ranks = {}
        for host, dev in ranks:
            name = f"ctx-{host}-{dev}"
            be = FakeBackend(FakeKvcm(self.world, name, {FA: 40, WIN: 20}), 8, {FA: 8, WIN: 8})
            self.ranks[name] = AtriumRank(be, self.hub.channel(name), RankConfig("ctx", name, host, dev))
        self.hostds, self.started = {}, set()
        for host, numa in daemons:
            name = f"hostd-{host}-{numa}"
            if name in empty:
                arena, agents = EmptyArena(numa, "no room"), []
            else:
                arena = FakeHostdArena(self.world, name, 8192)
                agents = [(2 * numa + k, FakeHostdAgent(name, 2 * numa + k)) for k in (0, 1)]
            self.hostds[name] = HostDaemon(name, host, numa, arena, agents, self.hub.channel(name),
                                           clock=self.clock, health=lambda: {"numa_free": 1 << 40, "rss": 1 << 30})

    def hello(self, names=None):
        for name, w in list(self.ranks.items()) + list(self.hostds.items()):
            if names is None or name in names:
                self.started.add(name)
                w.hello()
        self.pump()

    def pump(self):
        """Only the processes that started (a daemon's heartbeat to a service that does not know it gets a RESET, and
        it says hello)."""
        for _ in range(50):
            for name, w in list(self.ranks.items()) + list(self.hostds.items()):
                if name in self.started:
                    w.pump(0)


def _cap_bytes(cap):
    return cap if isinstance(cap, int) else sum(cap.values())


def test_an_empty_daemon_is_a_member_without_capacity():
    b = _Bed(3, [("node1", 0), ("node1", 1)], empty={"hostd-node1-1"})
    b.hello()
    svc = b.svc
    assert svc.ready and all(r.ready for r in b.ranks.values()) and all(h.ready for h in b.hostds.values())
    full, empty = svc.parts["hostd-node1-0"], svc.parts["hostd-node1-1"]
    assert empty.arena is None and empty.nic is None and full.arena is not None
    assert [a.owner.name for a in svc.arenas if a.node == full.node] == ["hostd-node1-0"]  # (no arena of its own)
    ready = b.hostds["hostd-node1-1"].ready
    assert ready["empty"] is True and ready["arena"] is None and ready["carve"]["bytes"] == 0
    assert ready["host_loc"] == svc.host_locs[full.node].id and not b.hostds["hostd-node1-1"].counters["carve_too_big"]
    alone = _cap_bytes(svc._host_cap(full.node))
    assert alone == b.hostds["hostd-node1-0"].ready["carve"]["bytes"] > 0  # (the full daemon's arena only)
    assert svc.hostd_nodes == {full.node}
    st = svc.stats()["hostd"]
    assert st["hostd-node1-1"]["empty"] is True and st["hostd-node1-0"]["empty"] is False
    # every rank's READY lists the arenas: none of the empty daemon's
    assert all(a["owner"] != "hostd-node1-1" for a in svc._ready_msg(svc.parts["ctx-node0-0"])["arenas"])
    # the full daemon restarts without memory: its old arena stays lost, the node's capacity goes
    msg = b.hostds["hostd-node1-1"].hello_msg() | {"name": "hostd-node1-0", "numa": 0, "boot": "a new process"}
    svc.handle("hostd-node1-0", msg, b.clock())
    assert svc.counters["rehello"] == 1 and svc.parts["hostd-node1-0"].arena is None
    assert _cap_bytes(svc._host_cap(full.node)) == 0
    assert all(a.owner.lost for a in svc.arenas if a.node == full.node)


def test_a_node_with_only_an_empty_daemon_has_no_host_location():
    b = _Bed(2, [("node1", 1)], empty={"hostd-node1-1"})
    b.hello()
    svc = b.svc
    p = svc.parts["hostd-node1-1"]
    assert svc.ready and b.hostds["hostd-node1-1"].ready["host_loc"] is None
    assert p.node not in svc.host_locs and p.node not in svc.hostd_nodes and p.node not in svc.gen_nodes
    arena = b.hostds["hostd-node1-1"].hello_msg()["arena"]
    assert arena["size"] == 0 and arena["nic"] == [] and arena["dram_bounds"] == []


def test_the_directory_is_built_past_the_expect_timeout_with_who_came(capfd):
    daemons = [("node1", 0), ("node1", 1), ("node2", 0), ("node2", 1)]
    b = _Bed(6, daemons, expect_timeout_s=30.0, ranks=(("node0", 0),))
    b.hello([n for n in list(b.ranks) + list(b.hostds) if n != "hostd-node2-1"])  # (one daemon never comes)
    svc = b.svc
    assert not svc.ready
    b.clock.advance(29)
    b.pump()  # (the daemons' heartbeats)
    b.hub.tick()
    assert not svc.ready
    b.clock.advance(2)
    b.pump()
    b.hub.tick()
    b.pump()
    assert svc.ready and svc.counters["expect_timeout"] == 1 and svc.counters["expect_missing"] == 2
    came = [w for n, w in list(b.ranks.items()) + list(b.hostds.items()) if n != "hostd-node2-1"]
    assert all(w.ready for w in came) and not b.hostds["hostd-node2-1"].ready
    log = capfd.readouterr().out
    assert "4 of 6 members said hello (ctx 1, host 3): 2 missing" in log
    assert "missing on node2: host daemon of NUMA node 1, hostd-node2-1 (other hosts have one)" in log
    # a member after the build is late, as one past --expect always was
    b.hello(["hostd-node2-1"])
    assert svc.counters["late_hello"] == 1 and b.hostds["hostd-node2-1"].counters["late"] == 1


def test_without_an_expect_timeout_the_directory_waits():
    b = _Bed(3, [("node1", 0), ("node1", 1)])
    b.hello(["ctx-node0-0", "hostd-node1-0"])
    b.clock.advance(1e6)
    b.hub.tick()
    assert not b.svc.ready and not b.svc.counters["expect_timeout"]


def test_with_only_host_daemons_the_timeout_waits_for_a_gpu_worker(capfd):
    b = _Bed(3, [("node1", 0), ("node1", 1)], expect_timeout_s=1.0)
    b.hello(["hostd-node1-0", "hostd-node1-1"])
    b.clock.advance(5)
    b.hub.tick()
    b.hub.tick()
    assert not b.svc.ready and b.svc.counters["expect_timeout_no_gpu"] == 2
    assert capfd.readouterr().out.count("still waiting for a GPU worker") == 1
    b.hello(["ctx-node0-0"])  # (the third member: built by --expect as before)
    assert b.svc.ready and not b.svc.counters["expect_timeout"]


def test_missing_names_the_gpus_and_numa_nodes_other_hosts_of_the_role_have():
    class _P:
        def __init__(self, role, host, device=-1, numa=None):
            self.role, self.host, self.device, self.numa = role, host, device, numa

    parts = ([_P("ctx", "a", d) for d in range(4)] + [_P("ctx", "b", d) for d in (0, 1, 3)]
             + [_P(P.HOSTD, "c", numa=0), _P(P.HOSTD, "c", numa=1), _P(P.HOSTD, "d", numa=0)])
    lines = quorum.missing(parts, 12)
    assert lines[0] == "10 of 12 members said hello (ctx 7, host 3): 2 missing"
    assert "missing on b: ctx rank of GPU 2 (other hosts have one)" in lines
    assert "missing on d: host daemon of NUMA node 1, hostd-d-1 (other hosts have one)" in lines
    assert len(lines) == 3
