"""Grouped context servers and single-arena generation writers share passive host overflow."""
import collections

from fake_participants import BUFS, PB, World, hello, hostd_hello, keys_of

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P


SETS = {
    "handoff_main": "gen", "copies": True, "copies_at": "host", "flip_at_finish": True, "flip_anywhere": True,
    "lost_main_handover": True, "load_moving_source": True, "move_leased": True,
    "evict_hint": "15,100", "max_idle_s": 150, "idle_margin_s": 15, "cap_seen_frac": 0.5,
    "gen_watermarks": "0.10,0.15", "c2c_out": 2.1e11, "c2c_in": 2.3e11, "nic": 9.7e10,
    "nic_gpu_read": 9.7e10, "gen_demote_targets": "host_same_node,host_ctx", "evict_global": True,
}


def _world():
    hellos = []
    ctx = {P.CAP_PRIVATE_COPIES: True, P.CAP_SLICES: P.SLICES_LAYERS, P.CAP_ARENA_REGIONS: True,
           P.CAP_LONG_QUEUES: 3600.0, P.CAP_PLAN_VOID: True, P.CAP_PLAN_REPLACE: True, P.CAP_READY_BOOT: True}
    gen = {P.CAP_OWN_ARENA: True, P.CAP_ARENA_REGIONS: True, P.CAP_READY_BOOT: True, P.CAP_RETRACTS: True}
    for node in range(5):
        for member, (key, size) in enumerate(BUFS.items()):
            hellos.append(hello(f"p{node}.{member}", "ctx", f"p{node}", member, pb=size, slots=1000,
                                kv_bufs={key: size}, caps=ctx,
                                instance={"name": f"p{node}", "member": member, "members": 4}))
        for numa in range(2):
            slots = (12 if numa == 0 else 20) if node == 0 else 16
            hellos.append(hostd_hello(f"h{node}.{numa}", f"p{node}", numa, size=slots * PB,
                                     base=(1 << 40) + ((2 * node + numa) << 20)))
    for rank in range(16):
        hellos.append(hello(f"g{rank}", "gen", f"d{rank // 4}", rank % 4, slots=1000, arena_slots=16,
                            kv_bufs=BUFS, caps=gen, regions=True, base=(1 << 48) + (rank << 20)))
    return World(hellos, policy="lru", gen_pool=True, rewind_tokens=0, lease_timeout_s=7200,
                 rank_timeout_s=120, host_timeout_s=120, sets=SETS)


def test_grouped_context_servers_use_every_single_arena_overflow_and_read_it_back():
    """Five four-member context groups each have two daemons; four generation machines have four writers each.
    Unequal daemon sizes must not be combined to plan a move no individual arena can hold. Filling local arenas
    must reach every overflow arena, and every surviving host copy must remain usable by a later admission."""
    w = _world()
    svc = w.svc
    used, first, requests = collections.Counter(), {}, []
    for wave in range(8):
        for rank in range(16):
            req, name = f"r{wave}-{rank}", f"g{rank}"
            keys = keys_of(wave * 16 + rank + 1, 6)
            w.turn(f"p{(wave + rank) % 5}.0", name, req, keys, first=wave * 6)
            w.free(name, 0.0)
            for _ in range(50):
                if not svc.moves:
                    break
                for mid, (_, dst, executor) in list(svc.moves.items()):
                    assert dst is not None
                    indices, _ = P.split_global_slot(dst)
                    assert len(set(indices.tolist())) == 1
                    arena = svc.arenas[int(indices[0])]
                    used[arena.owner.name] += 1
                    first.setdefault(executor.name, arena.owner.name)
                    if arena.owner.role == P.HOSTD:
                        own = next(a for a in svc.arenas if a.owner is executor)
                        assert own.alloc[0].free < len(dst)
                    w.send(executor.name, {"t": P.DONE, "id": mid, "ok": True})
            assert not svc.moves
            requests.append((req, keys))
        if len(used) == len(svc.arenas):
            break
    assert len(svc.parts) == 46 and len(svc.arenas) == len(used) == 26
    assert all(first[f"g{rank}"] == f"g{rank}" for rank in range(16))
    assert not svc.counters["move_no_host_slots"] and not svc.slot_waits
    read = set()
    for req, keys in requests:
        run = w.core.index.get(P.key_list(keys)[0])
        if run is None:
            continue
        for copy in run.ext:
            if not copy.main or copy.loc.loc.kind != "host":
                continue
            idx = int(P.split_global_slot(copy.slots)[0][0])
            owner = svc.arenas[idx].owner.name
            ctx = f"p{owner[1]}.0" if owner.startswith("h") else "p0.0"
            plan = w.admit(ctx, "read-" + req, keys)
            assert plan["q"] and plan["loads"]
            for load in plan["loads"]:
                source = next(loc for loc in svc.host_locs.values() if loc.id == load["src"])
                assert source.node != w.loc(ctx).node
                rate = w.core._rate(w.core.ls[source], w.core.ls[w.loc(ctx)])
                assert rate == (svc.cfg.paths.fabric_host_read if owner.startswith("h") else svc.cfg.paths.nic)
            read.add(owner)
            w.landed(ctx, "read-" + req)
    assert read == {a.owner.name for a in svc.arenas}
    w.core.check()
