"""The host daemon on a memory node (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd ``--no-gpus``) for an engine that addresses host arenas by KV buffer:

- its hello declares no_gpus and its node's own fabric domain (``node:<host>``); without the flag it declares nothing
  and its fabric is its node's NVLink domain, as before;
- it reads the regions of an arena carved by KV buffer in its READY and counts any that lies outside its arena;
- end to end with the service: the daemon's own hello joins a pool whose ranks declare arena_regions, its node has no
  role, and the carve it is sent lies inside its arena."""
import collections
import types

import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import HostDaemon  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd.daemon import node_facts  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import BUFS, PB, World, hello  # noqa: E402

BASE = 1 << 40


class _Channel:
    def __init__(self):
        self.sent, self.inbox = [], collections.deque()

    def send(self, m):
        self.sent.append(m)

    def poll(self, timeout_s):
        out = list(self.inbox)
        self.inbox.clear()
        return out


class _Agent:
    env = {"UCX_NET_DEVICES": "mlx5_0:1"}

    def metadata(self):
        return b"nic-mem0"

    def dram_bounds(self):
        return [BASE, BASE + 1000 * PB]

    def progress(self):
        pass


def _daemon(no_gpus=True, size=1000 * PB):
    caps, platform = node_facts("mem0", no_gpus, lambda gpu, host: {"fabric": "nvl:0"})
    arena = types.SimpleNamespace(base=BASE, size=size, blob=None)
    ch = _Channel()
    return HostDaemon("hostd-mem0-0", "mem0", 0, arena, [(0, _Agent())], ch, boot="b1", platform=platform,
                      capabilities=caps, health=lambda: {"numa_free": 1, "rss": 1}), ch


def test_a_memory_node_declares_no_gpus_and_its_own_fabric():
    assert node_facts("mem0", True, lambda gpu, host: {"fabric": "x"}) == ({P.CAP_NO_GPUS: True},
                                                                          {"fabric": "node:mem0"})
    assert node_facts("gen3", False, lambda gpu, host: {"fabric": f"nvl@{host}:{gpu}"}) == (None, {"fabric": "nvl@gen3:0"})
    d, ch = _daemon()
    d.hello()
    m = ch.sent[-1]
    assert m["capabilities"] == {P.CAP_NO_GPUS: True} and m["platform"] == {"fabric": "node:mem0"}
    d, ch = _daemon(no_gpus=False)
    d.hello()
    assert "capabilities" not in ch.sent[-1] and ch.sent[-1]["platform"] == {"fabric": "nvl:0"}


def test_it_reads_the_regions_of_its_carve_and_counts_one_outside_its_arena():
    d, ch = _daemon()
    inside = {k: [BASE + i * 1000 * b, b, 1000] for i, (k, b) in enumerate(BUFS.items())}
    ch.inbox.append({"t": P.READY, "node": 2, "host_loc": 5, "arena": 0,
                     "carve": {"num_slots": {"0": 1000}, "page_bytes": {"0": PB}, "unified": None,
                               "bytes": 1000 * PB, "regions": inside}})
    d.pump()
    assert d.ready["carve"]["regions"] == inside and not d.counters["carve_regions_outside"]
    past = dict(inside, **{"kv.3": [BASE + 3 * 1000 * 16 + 16, 16, 1000]})
    ch.inbox.append({"t": P.READY, "carve": {"bytes": 1000 * PB, "regions": past}})
    d.pump()
    assert d.counters["carve_regions_outside"] == 1 and not d.counters["carve_too_big"]


def test_its_hello_joins_a_pool_of_ranks_that_address_arenas_by_kv_buffer():
    d, ch = _daemon()
    d.hello()
    gen = {P.CAP_ARENA_REGIONS: True, P.CAP_OWN_ARENA: True}
    w = World([hello("ctx0", "ctx", "a", 0, kv_bufs=BUFS, caps={P.CAP_PRIVATE_COPIES: True, P.CAP_ARENA_REGIONS: True}),
               hello("gen0", "gen", "b", 0, arena_slots=4, kv_bufs=BUFS, caps=gen, regions=True, base=1 << 30),
               ch.sent[-1]], sets={"gen_demote_targets": "host_same_node,host_nogpu"})
    h = w.svc.parts["hostd-mem0-0"]
    assert h.declares(P.CAP_NO_GPUS) and h.node not in w.core.node_role
    ch.inbox.extend(w.to("hostd-mem0-0", P.READY))
    d.pump()
    carve = d.ready["carve"]
    assert carve["regions"] and carve["bytes"] <= 1000 * PB and not d.counters["carve_regions_outside"]
    g0 = w.svc.parts["gen0"]
    assert [t.loc for t in w.core._targets[w.core.ls[g0.loc]]] == [w.svc.host_locs[g0.node], w.svc.host_locs[h.node]]
