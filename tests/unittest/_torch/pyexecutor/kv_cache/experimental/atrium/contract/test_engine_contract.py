"""The engine-adapter contract: what every (adapter, topology) pair must satisfy, whatever the engine or the
parallelism. Each topology runs the same multi-turn conversations (ctx lookup and landing, prefill, hand-off, decode,
end, the next turn) and must keep, after every step:
- the directory's view equal to the engine's (every page the pool holds is a copy the directory knows, every copy's
  bytes are its blocks'), and the core's own invariants;
- with a TP gen instance, the lockstep invariant (tests/tp_harness.py: the members' free counts, operation logs and
  slot tables agree; nothing changed a member's pages outside a lockstep point);
- every later turn resuming at the end of the previous one, from wherever its blocks are by then (with a TP gen
  instance: its host domain holds head slices, which the whole-head ctx ranks stage and gather).
Topologies: "dep" (ctx and gen with attention DP, the gen in the pool), "gen-none" (the gen outside the pool),
"single-gpu" (as "dep", but every process sees only its own GPU, as CUDA device 0: a DWDP context node),
"tep2" / "tep4" (a TP gen instance of 2 / 4 members in the pool, instance_main "ctx": the main copy stays on the ctx
side, the members' arenas are gen-node host arenas), "tep4-gather" (instance_main "gen": the instance claims and
spills its head slices to its host domain, ctx ranks gather them), "tep4-genpool" (the same with --gen-pool: its HBM
is not readable, so its finished prompts spill to its host domain all the same)."""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from fake_kvcm import TPB  # noqa: E402
from test_trtllm_flow import Deployment, toks  # noqa: E402
from tp_harness import TepDeployment  # noqa: E402


class Topology:
    def __init__(self, name, build):
        self.name, self.build = name, build

    def turn(self, d, rc, conv, t):
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        if isinstance(d, TepDeployment):
            grid, _ = d.handoff(rc, c, None, ref, conv)
            d.ctx_free(rc, rid, c)
            d.gen_end(grid)
        elif any(r.role == "gen" for r in d.ranks.values()):
            gens = [r for r in d.ranks.values() if r.role == "gen"]
            g = gens[t % len(gens)]
            grid, gc = d.handoff(rc, c, g, ref, conv)
            d.ctx_free(rc, rid, c)
            d.gen_end(g, grid, gc)
        else:
            d.ctx_free(rc, rid, c)
        d.hub.tick()
        d.pump()
        d.check()
        d.svc.core.check()
        return m


TOPOLOGIES = {
    "dep": Topology("dep", lambda: Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)),
    "gen-none": Topology("gen-none", lambda: Deployment(ctx_nodes=1, gen_nodes=0, per_node=2, gen="none")),
    # one single-GPU server per GPU (a DWDP context node): every process sees its GPU as CUDA device 0
    "single-gpu": Topology("single-gpu", lambda: Deployment(ctx_nodes=1, gen_nodes=1, per_node=4,
                                                          one_gpu_processes=True)),
    # instance_main "ctx", the default: the main copy stays on the ctx side; the members' arenas are gen-node host
    # arenas
    "tep2": Topology("tep2", lambda: TepDeployment(members=2)),
    "tep4": Topology("tep4", lambda: TepDeployment(members=4)),
    # instance_main "gen": the instance claims, spills to its host domain as head slices, ctx ranks gather them
    "tep4-gather": Topology("tep4-gather", lambda: TepDeployment(members=4, instance_main="gen")),
    # the negative case of capability negotiation: the gen pool asked for (finished prompts stay in gen HBM), but an
    # instance's HBM is not readable: its prompts must spill to its host domain anyway, or no later turn could resume
    "tep4-genpool": Topology("tep4-genpool", lambda: TepDeployment(members=4, gen_pool=True, instance_main="gen")),
}


def conversation(topo, d, rank_of_turn, n_turns=3, seed=0):
    conv = toks(100 + seed, 37)
    for t in range(n_turns):
        m = topo.turn(d, d.ctx(rank_of_turn(t)), conv, t)
        prev = conv
        conv = conv + toks(200 + 10 * seed + t, 19)
        yield t, m, (len(prev) - 1) // TPB


@pytest.mark.parametrize("name", sorted(TOPOLOGIES))
def test_every_turn_resumes_at_the_previous_turns_end(name):
    topo = TOPOLOGIES[name]
    d = topo.build()
    expected = None
    for t, m, k_prev in conversation(topo, d, lambda t: t % 2):
        if t == 0:
            assert m == 0
        else:
            assert m == expected, f"turn {t} resumed at {m}, expected {expected}"
        expected = k_prev
    assert d.verified_pages > 0
    if isinstance(d, TepDeployment) and d.instance_main == "gen":
        assert d.world.gathers > 0  # (the later turns read the instance's head slices)
    elif isinstance(d, TepDeployment):
        assert d.world.gathers == 0 and d.svc.counters["claims"] == 0  # (instance-main ctx: nothing on the instance)


@pytest.mark.parametrize("name", sorted(TOPOLOGIES))
def test_parallel_conversations_keep_the_views_equal(name):
    topo = TOPOLOGIES[name]
    d = topo.build()
    convs = [conversation(topo, d, lambda t, s=s: (t + s) % 2, n_turns=3, seed=s) for s in range(3)]
    for _ in range(3):
        for g in convs:
            next(g)
    assert d.svc.stats()["reqs_open"] == 0


def test_the_gen_pool_cannot_leave_prompts_where_nobody_reads_them():
    d = TOPOLOGIES["tep4-genpool"].build()
    svc = d.svc
    assert ("gen_pool_stay@tep0", "off") in [(f, st) for f, st, _ in svc.features]
    assert svc.counters["gen_pool_stay_forced_off"] == 1
    for t, m, k_prev in conversation(TOPOLOGIES["tep4-genpool"], d, lambda t: t % 2):
        pass
    assert svc.core.counters["finish_spill_unreadable"] == 3 and svc.counters["move_spill_done"] == 3
