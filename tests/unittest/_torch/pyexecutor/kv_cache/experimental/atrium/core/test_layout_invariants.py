"""The layout rules in Directory.check(): what a sealed, exclusive, passive or unreadable location guarantees.

- A sealed location's units go only to a location exclusive to it (its targets, and every move out of it).
- An exclusive location takes only its owner's units.
- Nothing moves between two passive hosts.
- An unreadable location is never read (no lease reads it).
- No main copy rests where nobody can read it: on an unreadable location a main copy is pinned by a request or is the
  source of a move out.
Each rule has a scenario that breaks it here, so check() is seen to catch it; the rest of the suite (the scenarios of
test_sealed_locations, the attention-TP service and contract tests, the host-daemon tests) runs check() on states the
directory reaches by itself, and they must all pass."""
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, Location
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.types import Lease, Move
from conftest import MiB, small_cfg


def world(readable=True):
    cfg = small_cfg()
    ctx = Location(GPU, 0, 0, CTX, 40 * MiB)
    host0 = Location(HOST, 0, None, NONE, 400 * MiB)
    inst = Location(GPU, 1, None, GEN, 200 * MiB, name="tep0", sealed=True, readable=readable)
    domain = Location(HOST, 1, None, NONE, 60 * MiB, name="host1", sealed=True, exclusive=inst)
    d = Directory(cfg, [ctx, host0, inst, domain])
    return d, ctx, host0, inst, domain


def passive_world():
    cfg = small_cfg()
    ctx = Location(GPU, 0, 0, CTX, 40 * MiB)
    h2 = Location(HOST, 2, None, NONE, 100 * MiB, passive=True)
    h3 = Location(HOST, 3, None, NONE, 100 * MiB, passive=True)
    return Directory(cfg, [ctx, h2, h3]), ctx, h2, h3


def publish(d, loc, keys, ref="r", t=0.0, finish=True):
    p = d.lookup(keys, t)
    lease = d.acquire(p, loc, ref, t)
    d.release(lease)
    d.publish_fa(keys, 0, len(keys), loc, req=ref, now=t)
    if finish:
        d.finish(ref, t)


def broken(d, what):
    with pytest.raises(AssertionError) as e:
        d.check()
    assert what in str(e.value), e.value


def test_the_states_the_directory_reaches_keep_the_rules():
    d, ctx, host0, inst, domain = world()
    publish(d, ctx, list(range(10)))
    d.check()
    d, ctx, h2, h3 = passive_world()
    publish(d, ctx, list(range(10)))
    d.check()


def test_a_sealed_locations_target_must_be_exclusive_to_it():
    d, ctx, host0, inst, domain = world()
    d._targets[d.ls[inst]].append(d.ls[host0])
    broken(d, "a sealed location's target is not exclusive to it")


def test_an_exclusive_location_is_nobody_elses_target():
    d, ctx, host0, inst, domain = world()
    d._targets[d.ls[ctx]].append(d.ls[domain])
    broken(d, "another location's exclusive location as a target")


def test_no_target_and_no_move_between_two_passive_hosts():
    d, ctx, h2, h3 = passive_world()
    d._targets[d.ls[h2]].append(d.ls[h3])
    broken(d, "a target between two passive hosts")
    d, ctx, h2, h3 = passive_world()
    d.moves[999] = Move(h2, h3, "snap", 0, "demote", id=999)
    broken(d, "a move between two passive hosts")


def test_a_move_out_of_a_sealed_location_goes_to_its_own_domain_only():
    d, ctx, host0, inst, domain = world()
    d.moves[999] = Move(inst, host0, "snap", 0, "demote", id=999)
    broken(d, "a sealed location's unit moves out of its domain")
    d, ctx, host0, inst, domain = world()
    d.moves[999] = Move(ctx, domain, "snap", 0, "demote", id=999)
    broken(d, "a move into another location's exclusive location")


def test_an_unreadable_location_is_never_read():
    d, ctx, host0, inst, domain = world(readable=False)
    keys = list(range(10))
    publish(d, ctx, keys, finish=False)
    r = d.index[keys[0]]
    d.leases[999] = Lease(999, None, [(r, 0, 5, d.ls[inst])], None, [], 0.0)
    broken(d, "a read of an unreadable location")


def test_a_main_copy_does_not_rest_where_nobody_can_read_it():
    d, ctx, host0, inst, domain = world(readable=False)
    keys = list(range(10))
    publish(d, inst, keys, ref="a", finish=False)
    d.check()  # (pinned by its request: in use, not at rest)
    d, ctx, host0, inst, domain = world(readable=False)
    d.publish_fa(keys, 0, len(keys), inst, now=0.0)  # resident there, and no request holds it
    broken(d, "a main copy at rest where nobody can read it")
