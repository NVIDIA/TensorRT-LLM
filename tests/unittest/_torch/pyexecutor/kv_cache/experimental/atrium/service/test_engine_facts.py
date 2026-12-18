"""Engine facts a participant declares in its hello (protocol CAP_*, "kv_bufs"), and the protocol around them:

- a KV layout that does not fit the deployment's is refused (REFUSED, why): a fingerprint that differs from a
  whole-head worker's (an attention-TP member and a host daemon are not compared at hello), a KV buffer with other
  bytes per page than the same key elsewhere, a buffer of a ctx that a gen does not have;
- READY names the process it answers ("boot") only for a participant that declares CAP_READY_BOOT;
- a CLOCK ping with "joined" from a process the directory does not know is answered RESET;
- a participant that declares nothing is served as before (no "boot", no RESET to a plain ping)."""
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import BUFS, World, hello, hostd_hello  # noqa: E402


def test_a_fingerprint_that_differs_is_refused_not_raised():
    w = World([hello("ctx0", "ctx", "a", 0), hello("gen0", "gen", "b", 0)])
    out = w.send("gen1", hello("gen1", "gen", "b", 1, fp="fp-other"))
    assert [m["t"] for _, m in out] == [P.REFUSED]
    assert "fp-other" in out[0][1]["why"] and "fp-model" in out[0][1]["why"]
    assert "gen1" not in w.svc.parts and w.svc.counters["hello_refused_layout"] == 1


def test_instance_members_and_host_daemons_are_not_compared_at_hello():
    members = [hello(f"g{m}", "gen", "b", m, fp="fp-slice", instance={"name": "i0", "member": m, "members": 2})
               for m in range(2)]
    w = World([hello("ctx0", "ctx", "a", 0, arena_slots=10), *members, hostd_hello("h0", "c")], gen="none")
    assert w.core is not None and not w.svc.counters["hello_refused_layout"]


def test_kv_buffers_are_compared_by_key():
    gen_bufs = dict(BUFS, **{"draft.kv.9": 8})
    w = World([hello("gen0", "gen", "b", 0, kv_bufs=gen_bufs), hello("gen1", "gen", "b", 1, kv_bufs=gen_bufs),
               hello("ctx0", "ctx", "a", 0, kv_bufs=BUFS)])
    assert w.core is not None
    # the same key with other bytes per page
    out = w.send("ctx1", hello("ctx1", "ctx", "a", 1, kv_bufs=dict(BUFS, **{"kv.0": 32})))
    assert out[0][1]["t"] == P.REFUSED and "kv.0" in out[0][1]["why"]
    # a buffer of a ctx that the gens do not have: the ctx could not read it
    out = w.send("ctx2", hello("ctx2", "ctx", "a", 2, kv_bufs=dict(BUFS, **{"kv.7": 16})))
    assert out[0][1]["t"] == P.REFUSED and "kv.7" in out[0][1]["why"] and "gen" in out[0][1]["why"]
    assert w.svc.counters["hello_refused_layout"] == 2


def test_ready_names_its_process_only_for_a_rank_that_declares_it():
    w = World([hello("ctx0", "ctx", "a", 0, caps={P.CAP_READY_BOOT: True}), hello("gen0", "gen", "b", 0)])
    assert w.to("ctx0", P.READY)[-1]["boot"] == "ctx0-1"
    assert "boot" not in w.to("gen0", P.READY)[-1]
    # a new process under the name: everyone is told again; the declaring rank's READY names the new process
    w.send("ctx0", hello("ctx0", "ctx", "a", 0, caps={P.CAP_READY_BOOT: True}, boot="ctx0-2"))
    assert w.to("ctx0", P.READY)[-1]["boot"] == "ctx0-2" and "boot" not in w.to("gen0", P.READY)[-1]


def test_a_joined_ping_from_a_process_the_directory_does_not_know_is_reset():
    w = World([hello("ctx0", "ctx", "a", 0), hello("gen0", "gen", "b", 0)])
    assert [m["t"] for _, m in w.send("ctx0", {"t": P.CLOCK, "c0": 1.0, "joined": True})] == [P.CLOCK]
    assert [m["t"] for _, m in w.send("ctx9", {"t": P.CLOCK, "c0": 1.0, "joined": True})] == [P.RESET]
    w.send("gen0", {"t": P.BYE})
    assert [m["t"] for _, m in w.send("gen0", {"t": P.CLOCK, "c0": 1.0, "joined": True})] == [P.RESET]
    # a ping without it is answered as before, whoever sends it
    assert [m["t"] for _, m in w.send("ctx9", {"t": P.CLOCK, "c0": 1.0})] == [P.CLOCK]


@pytest.mark.parametrize("private,heads", [(False, False), (True, False), (False, True), (True, True)])
def test_only_private_head_members_enable_context_export_policy(private, heads):
    if heads:
        messages = [hello(f"c{rank}", "ctx", "a", rank, caps={P.CAP_PRIVATE_COPIES: private,
                           P.CAP_SLICES: P.SLICES_HEADS},
                           instance={"name": "context", "member": rank, "members": 2}, pb=32,
                           arena_slots=20) for rank in range(2)]
    else:
        messages = [hello("c0", "ctx", "a", 0, caps={P.CAP_PRIVATE_COPIES: private})]
    world = World(messages, gen="none")
    assert world.core is not None
    policy = world.core.pc
    for field in ("ctx_private_host", "ctx_finish_spill", "ctx_spill_retry"):
        assert getattr(policy, field) is (private and heads)
    if private and heads:
        src = world.svc.parts["c0"].loc
        assert src.uncounted and world.core._targets[world.core.ls[src]]


@pytest.mark.parametrize("name", ["ctx_private_host", "ctx_finish_spill", "ctx_spill_retry"])
def test_service_context_export_switches_are_derived_from_hello_facts(name):
    with pytest.raises(ValueError, match="set by private_copies with slices=heads"):
        World([], sets={name: True})


def test_export_fact_summary_preserves_the_base_row_and_requires_all_private_heads(capfd):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.records import Participant

    w = World([], gen="none")
    for slices in ((P.SLICES_LAYERS,), (P.SLICES_HEADS,), (P.SLICES_HEADS, P.SLICES_LAYERS)):
        parts = [Participant(hello(f"c{i}", "ctx", "a", i, caps={P.CAP_PRIVATE_COPIES: True, P.CAP_SLICES: sl},
                                   instance={"name": "context", "member": i, "members": len(slices)}))
                 for i, sl in enumerate(slices)]
        w.svc._facts_table(parts)
        output = capfd.readouterr().out
        assert "on; the ctx GPUs have no demotion targets (nothing moves out of them)" in output
        assert ("private_copies with slices=heads |" in output) is all(sl == P.SLICES_HEADS for sl in slices)
