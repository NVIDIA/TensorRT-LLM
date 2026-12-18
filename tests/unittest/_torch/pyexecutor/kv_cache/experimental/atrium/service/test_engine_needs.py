"""The core switches made for another engine (core/config.py ENGINE_SWITCHES) against what the deployment declares
(service/facts.py ENGINE_NEEDS), with fake participants: a switch on whose needs hold stays on; one whose needs do not
hold stays idle (turned off when the directory is built) and the build says why; no switch on, no line."""
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import World, hello  # noqa: E402


def build(sets, ctx_caps=None, gen_caps=None, **svc):
    return World([hello("ctx0", "ctx", "a", 0, caps=ctx_caps), hello("gen0", "gen", "b", 0, caps=gen_caps,
                                                                      arena_slots=50)], sets=dict(sets), **svc)


def rows(w):
    return {f.split("@", 1)[1]: (state, why) for f, state, why in w.svc.features if f.startswith("engine_switch@")}


@pytest.mark.parametrize("name,ctx_caps,gen_caps,svc,need", [
    ("move_leased", {P.CAP_PLAN_REPLACE: True}, None, {}, "a ctx that declares plan_replace"),
    ("gen_reads_rest_only", None, {P.CAP_RETRACTS: True}, {}, "a gen that declares retracts"),
    ("lost_main_handover", None, {P.CAP_RETRACTS: True}, {}, "a gen that declares retracts"),
    ("load_moving_source", None, None, {"gen_pool": True}, "gen_read_via_nic = True"),
    ("flip_anywhere", None, None, {"copies": True}, "copies = True"),
])
def test_a_switch_engages_only_where_its_needs_hold(name, ctx_caps, gen_caps, svc, need):
    sets = {name: True, **{k: v for k, v in svc.items() if k != "gen_pool"}}
    on = build(sets, ctx_caps, gen_caps, gen_pool=svc.get("gen_pool", False))
    assert getattr(on.svc.cfg.policy, name) and rows(on)[name] == ("on", "its needs hold")
    off = build({name: True})
    assert not getattr(off.svc.cfg.policy, name)
    assert rows(off)[name] == ("idle", f"needs {need}")


def test_resident_sessions_stay_idle_without_private_copies():
    """ctx_resident on a deployment whose ctx ranks keep no private copies: idle (before, no ctx GPU ever made room)."""
    w = build({"ctx_resident": True}, ctx_resident_tokens=1e6, ctx_resident_gap_s=30.0, ctx_resident_idle_s=300.0)
    assert not w.svc.cfg.policy.ctx_resident and rows(w)["ctx_resident"][0] == "idle"
    w = build({"ctx_resident": True}, {P.CAP_PRIVATE_COPIES: True}, ctx_resident_tokens=1e6,
              ctx_resident_gap_s=30.0, ctx_resident_idle_s=300.0)
    assert w.svc.cfg.policy.ctx_resident and rows(w)["ctx_resident"][0] == "on"


def test_no_switch_on_no_line():
    w = build({})
    assert rows(w) == {} and w.svc.features == []
