"""An engine's passive host arena can share a physical host with its private context GPUs."""
from fake_participants import BUFS, PB, World, hello, hostd_hello, keys_of
from test_ctx_groups import stage

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core import paths
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN as GEN_ROLE, GPU, HOST, NONE, Location, PathConfig
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P

GEN = {P.CAP_OWN_ARENA: True, P.CAP_ARENA_REGIONS: True}


def test_a_passive_arena_on_a_context_host_remains_a_generation_demotion_target():
    """Private context stages and a passive host daemon share one host; a generation rank declares its own
    arena and the host_ctx targets (the host memory of nodes whose role is ctx). The daemon's arena must remain
    reachable as passive overflow without fabricating a different physical host name."""
    w = World([stage(0), stage(1),
               hello('gen0', 'gen', 'b', 0, arena_slots=4, kv_bufs=BUFS, regions=True, caps=GEN),
               hostd_hello('host-memory', 'a')],
              gen_pool=True, sets={'gen_demote_targets': 'host_same_node,host_ctx', 'evict_global': True})
    host, gen = w.svc.parts['host-memory'], w.loc('gen0')
    assert host.host == 'a' and w.core.node_role[host.node] == 'ctx'
    assert w.svc.host_locs[host.node] in [t.loc for t in w.core._targets[w.core.ls[gen]]]


def test_two_daemons_of_a_context_host_are_two_host_locations_for_single_arena_writers():
    """One daemon per NUMA node of a context host, 6 slots each; a generation rank that writes one arena per move.
    Each daemon's arena is a host location of its own, so the room the directory sees is what one move can take: a
    prompt of 5 blocks lands in one arena; one of 8 (the two together had room for it) is planned into none."""
    w = World([stage(0), stage(1),
               hello('gen0', 'gen', 'b', 0, arena_slots=2, kv_bufs=BUFS, regions=True, caps=GEN),
               hostd_hello('h0', 'a', numa=0, size=6 * PB), hostd_hello('h1', 'a', numa=1, size=6 * PB, base=1 << 41)],
              sets={'gen_demote_targets': 'host_same_node,host_ctx', 'evict_global': True})
    svc = w.svc
    h0, h1 = svc.parts['h0'], svc.parts['h1']
    assert h0.node != h1.node and {w.core.ls[svc.host_locs[h.node]].cap['lg0'] for h in (h0, h1)} == {6 * PB}
    arena = {next(a.idx for a in svc.arenas if a.owner is h) for h in (h0, h1)}
    for req, seed, n in (('r5', 1, 5), ('r8', 2, 8)):
        w.turn('s0', 'gen0', req, keys_of(seed, n), first=100 * seed)
    moves = [mv for m in w.to('gen0', P.ORDERS) for mv in m.get('moves', ())]
    dst = [set(P.split_global_slot(P.unpack(mv['dst_slots']))[0].tolist()) for mv in moves]
    assert dst and all(len(d) == 1 and d <= arena for d in dst)
    assert not svc.counters['move_no_host_slots']
    w.core.check()


def test_a_passive_host_is_priced_as_a_nic_path_from_the_gpus_of_its_own_node():
    """A passive host (a host daemon's arena) has no fabric export: the GPUs of its own node write and read it over
    the NICs, as the ranks do (adapters/trtllm/transport.py), so the core prices those paths as NIC paths. A process's
    host on the same node stays C2C, and a passive host of another node is priced as before."""
    p = PathConfig()
    ctx, gen = Location(GPU, 0, 0, CTX, 1), Location(GPU, 0, 1, GEN_ROLE, 1)
    host, passive = Location(HOST, 0, None, NONE, 1), Location(HOST, 0, None, NONE, 1, passive=True)
    assert paths.cost(p, {}, ctx, host) == p.w_ctx_c2c and paths.cost(p, {}, gen, host) == p.w_gen_c2c
    assert paths.cost(p, {}, host, ctx) == p.w_ctx_c2c
    assert paths.rate(p, {}, host, ctx) == p.c2c_in and paths.rate(p, {}, ctx, host) == p.c2c_out
    assert paths.cost(p, {}, ctx, passive) == p.w_nic and paths.cost(p, {}, gen, passive) == p.w_nic + p.w_gen_hbm
    assert paths.cost(p, {}, passive, ctx) == p.w_nic
    assert paths.rate(p, {}, passive, ctx) == p.nic and paths.rate(p, {}, ctx, passive) == p.nic
    other = Location(HOST, 1, None, NONE, 1, passive=True)
    assert paths.cost(p, {}, ctx, other) == p.w_ctx_nvl_out + p.w_fabric_host
    assert paths.cost(p, {1: GEN_ROLE}, other, ctx) == p.w_nic and paths.rate(p, {1: GEN_ROLE}, other, ctx) == p.nic
