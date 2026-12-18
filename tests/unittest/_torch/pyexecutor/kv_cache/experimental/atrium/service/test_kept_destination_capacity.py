"""Slots protected for a lost writer remain unavailable to the placement planner."""
from fake_participants import BUFS, PB, World, hello, hostd_hello, keys_of

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P


def test_a_kept_destination_is_not_advertised_as_free_room():
    """A writer dies with eight slots reserved in a twelve-slot daemon. The allocator keeps them but the core
    currently advertises all twelve as free; only the four unreserved slots can be offered to another move."""
    caps = {P.CAP_OWN_ARENA: True, P.CAP_ARENA_REGIONS: True, P.CAP_MOVES_SURVIVE: True}
    w = World([hello("ctx", "ctx", "a", 0, kv_bufs=BUFS,
                     caps={P.CAP_PRIVATE_COPIES: True, P.CAP_ARENA_REGIONS: True}),
               hello("g0", "gen", "b", 0, arena_slots=4, kv_bufs=BUFS, caps=caps, regions=True),
               hello("g1", "gen", "c", 0, arena_slots=4, kv_bufs=BUFS, caps=caps, regions=True),
               hostd_hello("host", "a", size=12 * PB)], gen_pool=True, policy="lru",
              sets={"gen_finish": "spill", "gen_demote_targets": "host_ctx", "evict_global": True,
                    "move_stale_s": 5.0})
    w.turn("ctx", "g0", "first", keys_of(1, 8))
    arena = next(a for a in w.svc.arenas if a.owner.name == "host")
    assert arena.alloc[0].free == 4
    w.send("g0", {"t": P.BYE})
    assert w.svc.hung_moves and arena.alloc[0].free == 4
    host = w.svc.host_locs[arena.node]
    assert w.core.ls[host].free()[0] <= arena.alloc[0].free * PB
