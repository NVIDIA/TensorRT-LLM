# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The service's side of host daemon arenas lent to their node's GPU ranks (protocol CAP_HOSTD_SHARED,
CAP_MAPS_HOSTD_SHARED): the core prices a passive host as C2C for a GPU of its node that maps its arenas, and only for
reads (core/paths.py); the service sets those location facts at the build from the hellos, gives a reader the socket
and boot of each lent arena of its node only, and refuses a malformed declaration. Nobody declaring changes nothing."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "adapters", "trtllm"))

pytest.importorskip("msgpack")
from fake_kvcm import FakeHostdArena, World  # noqa: E402

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core import paths  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import GEN, GPU, HOST, NONE, Location, PathConfig  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import HostDaemon  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402


def locs(shared=True, maps=True):
    """A passive host on node 1 (``shared``: its arenas lent), a gen GPU of node 1 (``maps``: it maps them) and one
    of node 2 that maps them too."""
    h = Location(HOST, 1, None, NONE, 1, passive=True, shared=shared)
    return h, Location(GPU, 1, 0, GEN, 1, maps_shared=maps), Location(GPU, 2, 0, GEN, 1, maps_shared=True)


@pytest.mark.parametrize("shared,maps", [(True, True), (True, False), (False, True), (False, False)])
def test_a_lent_passive_host_is_read_over_c2c_by_a_gpu_of_its_node_that_maps_it_and_only_read(shared, maps):
    p, roles = PathConfig(), {1: GEN, 2: GEN}
    h, g, far = locs(shared, maps)
    both = shared and maps
    assert paths.rate(p, roles, h, g) == (p.c2c_in if both else p.nic)
    assert paths.cost(p, roles, h, g) == (p.w_ctx_c2c if both else p.w_nic)
    # (writes stay NIC writes; another node's GPU reads it over the NIC whatever it maps)
    assert paths.cost(p, roles, g, h) == p.w_nic + p.w_gen_hbm and paths.rate(p, roles, g, h) == p.nic
    assert paths.rate(p, roles, h, far) == p.nic and paths.cost(p, roles, h, far) == p.w_nic


def test_nobody_declaring_prices_and_says_as_before():
    """The defaults: no location is shared or maps, and the paths are the passive host's of before."""
    h, g, _ = locs(False, False)
    assert not Location(HOST, 1).shared and not Location(GPU, 1).maps_shared
    p = PathConfig()
    assert paths._c2c_read(h, g) is False and paths.rate(p, {1: GEN}, h, g) == p.nic


def daemon(name, caps=None, shared=None):
    from fake_kvcm import FakeHostdAgent

    return HostDaemon(name, "n7", 0, FakeHostdArena(World(), name, 4096), [(0, FakeHostdAgent(name, 0))], None, boot="b",
                      capabilities=caps, shared=shared)


def test_a_malformed_lend_declaration_is_refused_at_its_hello():
    """hostd_shared names a socket and only a host daemon declares it."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.records import Participant
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService

    svc = AtriumService(1)
    for caps in ({P.CAP_HOSTD_SHARED: 5}, {P.CAP_HOSTD_SHARED: ""}):
        why = svc._refuse_facts(Participant(daemon("h", caps).hello_msg()))
        assert why and P.CAP_HOSTD_SHARED in why
    ok = Participant(daemon("h", {P.CAP_HOSTD_SHARED: "@atrium-h-1"}).hello_msg())
    assert svc._refuse_facts(ok) is None and svc._hs_socket(ok) == "@atrium-h-1"
    rank = {"name": "g", "role": "gen", "host": "n7", "device": 0, "groups": [], "pool_capacity": {},
            "fingerprint": "f", "capabilities": {P.CAP_HOSTD_SHARED: "@x"}}
    assert P.CAP_HOSTD_SHARED in svc._refuse_facts(Participant(rank))
    reader = Participant(dict(rank, capabilities={P.CAP_MAPS_HOSTD_SHARED: True}))
    assert svc._refuse_facts(reader) is None and svc._hs_reader(reader) and not svc._hs_reader(ok)


def test_ready_gives_the_socket_and_boot_to_readers_of_the_daemons_node_only(monkeypatch):
    """The flow harness with lending daemons on node1: a reader of node1 gets "shared" {socket, boot} on each of its
    node's daemon arenas; a reader of another node, and a rank that does not map, get none; a lost daemon's arena is
    given to nobody. The host location of node1 is shared; a node without lending daemons is not."""
    import test_trtllm_hostd_shared as T

    d, mods, io = T.world(monkeypatch)
    svc = d.svc
    g, far, ctx = d.gen(0), d.gen(2), d.ctx(0)
    msg = svc._ready_msg(svc.parts[g.cfg.name])
    lent = {a["idx"]: a["shared"] for a in msg["arenas"] if "shared" in a}
    assert sorted(lent) == T.daemon_arenas(g)
    for idx, sh in lent.items():
        owner = svc.arenas[idx].owner
        assert sh == {"socket": owner.declares(P.CAP_HOSTD_SHARED), "boot": owner.boot}
    for r in (far, ctx):
        assert not any("shared" in a for a in svc._ready_msg(svc.parts[r.cfg.name])["arenas"])
    assert svc.host_locs[svc.parts[g.cfg.name].node].shared
    assert not any(loc.shared for node, loc in svc.host_locs.items() if node != svc.parts[g.cfg.name].node)
    lost = svc.arenas[sorted(lent)[0]].owner
    lost.lost = True
    assert sorted(a["idx"] for a in svc._ready_msg(svc.parts[g.cfg.name])["arenas"] if "shared" in a) == \
        sorted(lent)[1:]
    lost.lost = False
    d2, _, _ = T.world(monkeypatch, maps=False)
    s2 = d2.svc
    g2 = s2.parts[d2.gen(0).cfg.name]
    assert not g2.loc.maps_shared and not any("shared" in a for a in s2._ready_msg(g2)["arenas"])
