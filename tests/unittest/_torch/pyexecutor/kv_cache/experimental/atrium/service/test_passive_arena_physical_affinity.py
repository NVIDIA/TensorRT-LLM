"""Separating passive arenas must preserve their physical machine's placement facts."""
from fake_participants import BUFS, World, hello, hostd_hello

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P


def test_host_ctx_excludes_a_machine_with_a_generation_gpu():
    """A machine has both context and generation GPUs, with the context GPU first. Its daemon currently becomes
    host_ctx by device order; a target reserved for machines whose GPUs are all context must exclude it."""
    w = World([hello("ctx", "ctx", "mixed", 0, kv_bufs=BUFS),
               hello("gen", "gen", "mixed", 1, kv_bufs=BUFS),
               hello("writer", "gen", "other", 0, arena_slots=20, kv_bufs=BUFS,
                     caps={P.CAP_OWN_ARENA: True}), hostd_hello("daemon", "mixed")],
              sets={"gen_demote_targets": "host_ctx"})
    host = w.svc.host_locs[w.svc.parts["daemon"].node]
    assert host not in [target.loc for target in w.core._targets[w.core.ls[w.loc("writer")]]]


def test_an_unrelated_single_arena_writer_preserves_a_generations_local_daemon_target():
    """A generation GPU can demote to its physical machine's daemon. An unrelated single-arena writer currently
    separates that daemon's logical node and removes this target; local daemon placement must remain available."""
    w = World([hello("ctx", "ctx", "p", 0), hello("gen", "gen", "d", 0),
               hostd_hello("daemon", "d"), hello("writer", "gen", "other", 0, arena_slots=20,
                                                        caps={P.CAP_OWN_ARENA: True})])
    host = w.svc.host_locs[w.svc.parts["daemon"].node]
    assert host in [target.loc for target in w.core._targets[w.core.ls[w.loc("gen")]]]
