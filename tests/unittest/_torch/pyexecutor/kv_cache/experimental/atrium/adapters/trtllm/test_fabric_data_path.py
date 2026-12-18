"""A rank's data path across NVLink fabric domains (fake engine and fabric): a fabric handle imports only inside its
domain, so a peer GPU's pools and a host arena of another domain are read and written over the NIC. Without declared
domains the READY carries no domain and every path is as before."""
import pytest

pytest.importorskip("msgpack")
import test_trtllm_flow as flow  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import rank as R  # noqa: E402
from fake_kvcm import TPB  # noqa: E402


def deployment(monkeypatch, dom, **kw):
    """A deployment whose ranks declare their node's NVLink fabric domain (``dom``: host -> domain; None: they do not
    say), with the fabric's boundary on the fake: a handle of another domain does not import."""
    if dom is not None:
        real = R.RankConfig

        def cfg(*a, **k):
            return real(*a, platform={"fabric": dom[a[2]]}, **k)

        monkeypatch.setattr(flow, "RankConfig", cfg)
    d = flow.Deployment(**kw)
    for r in d.ranks.values():
        mine = (dom or {}).get(r.cfg.host)
        be = r.be

        def fenced(f, owner_of, be=be, mine=mine):
            def call(x, *a, **k):
                theirs = (dom or {}).get(owner_of(x))
                if theirs != mine:
                    raise RuntimeError("a fabric handle does not import across NVLink fabric domains")
                return f(x, *a, **k)
            return call

        be.peer_store = fenced(be.peer_store, lambda export: export["gpu"].split("-")[1])
        be.arena_store = fenced(be.arena_store, lambda arena: str(arena["owner"]).split("-")[1])
    return d


def test_the_ready_carries_domains_only_when_every_hello_declared_one(monkeypatch):
    d = deployment(monkeypatch, {"node0": "A:1", "node1": "B:1"}, ctx_nodes=2, gen_nodes=0, per_node=1)
    r0, r1 = d.ctx(0), d.ctx(1)
    assert {x["fabric"] for x in r0.locs.values()} == {"A:1", "B:1"}
    assert {a["fabric"] for a in r0.arenas.values()} == {"A:1", "B:1"}
    other = next(i for i, a in r0.arenas.items() if a["fabric"] == "B:1")
    own = next(i for i, a in r0.arenas.items() if a["fabric"] == "A:1")
    assert r0._via_nic(other) and not r0._via_nic(own)  # (moves into the other domain's host: NIC writes)
    assert r0._path(r1.loc) == "nic_gpu_remote" and r0._gpu_via_nic(r1.loc) and not r0._gpu_via_nic(r0.loc)
    monkeypatch.undo()
    plain = flow.Deployment(ctx_nodes=2, gen_nodes=0, per_node=1)
    p0 = plain.ctx(0)
    assert all("fabric" not in x for x in p0.locs.values()) and all("fabric" not in a for a in p0.arenas.values())
    assert not any(p0._via_nic(i) for i in p0.arenas) and p0._path(plain.ctx(1).loc) == "gpu_ctx_remote"


def test_a_host_other_nodes_cannot_map_is_reached_over_the_nic(monkeypatch):
    """One NVLink domain; node1's EGM is off (its hello says host_fabric False). node0 reaches node1's host arena over
    the NIC, node1 its own arena over C2C, and every GPU's pools stay on the fabric."""
    real = R.RankConfig

    def cfg(*a, **k):
        return real(*a, platform={"fabric": "A:1", **({"host_fabric": False} if a[2] == "node1" else {})}, **k)

    monkeypatch.setattr(flow, "RankConfig", cfg)
    d = flow.Deployment(ctx_nodes=2, gen_nodes=0, per_node=1)
    r0, r1 = d.ctx(0), d.ctx(1)
    closed = next(i for i, a in r0.arenas.items() if a["node"] == r1.node)
    own = next(i for i, a in r0.arenas.items() if a["node"] == r0.node)
    assert r0.arenas[closed]["fabric"].startswith("host:") and r0.arenas[own]["fabric"] == "A:1"
    assert r0._via_nic(closed) and not r0._via_nic(own)
    assert not r1._via_nic(closed)  # (its own node: C2C)
    assert not r0._gpu_via_nic(r1.loc) and r0._path(r1.loc) == "gpu_ctx_remote"


@pytest.mark.parametrize("split", [False, True])
def test_a_peer_of_another_domain_is_read_over_the_nic(monkeypatch, split):
    """Two context nodes: a request on the second resumes the first's prompt from the first's GPU (its FA and its
    window snapshot). One domain: the copy engines; two domains: GPUDirect RDMA over the NIC, the same bytes."""
    dom = {"node0": "A:1", "node1": "B:1" if split else "A:1"}
    d = deployment(monkeypatch, dom, ctx_nodes=2, gen_nodes=0, per_node=1)
    r0, r1 = d.ctx(0), d.ctx(1)
    base = flow.toks(1, 61)
    rid, _, c, m = d.ctx_request(r0, base)
    d.ctx_free(r0, rid, c)
    d.check()
    rid2, _, c2, m2 = d.ctx_request(r1, base + flow.toks(2, 23))
    assert m2 == (len(base) - 1) // TPB, "the second request resumes at the first one's end"
    assert r1.counters["checksum_fa_blocks"] > 0 and r1.counters["checksum_snap_blocks"] > 0
    assert r1.counters["arena_map_failed"] == 0
    d.ctx_free(r1, rid2, c2)
    d.check()
    assert (d.world.nic_bytes["gpu_read"] > 0) == split
    assert d.verified_pages > 0


def test_a_generation_host_of_another_domain_is_read_over_the_nic_whatever_the_path_says(monkeypatch):
    """gen_host_path="fabric" reads a generation node's host with the copy engines inside one domain; across two, the
    NIC (the fabric could not reach it)."""
    d = deployment(monkeypatch, {"node0": "A:1", "node1": "B:1"}, ctx_nodes=1, gen_nodes=1, per_node=1,
                   gen_host_path="fabric")
    conv = flow.toks(77, 30)
    for turn in range(2):
        rid, ref, c, m = d.ctx_request(d.ctx(0), conv, expect_gen=True)
        grid, gc = d.handoff(d.ctx(0), c, d.gen(0), ref, conv)
        d.ctx_free(d.ctx(0), rid, c)
        d.gen_end(d.gen(0), grid, gc)
        d.check()
        assert m == (0 if turn == 0 else 7)
        conv = conv + flow.toks(78, 4)
    assert d.world.fabric_gen_host == 0 and d.world.nic_bytes["read"] > 0
    assert d.ctx(0).counters["arena_map_failed"] == 0
