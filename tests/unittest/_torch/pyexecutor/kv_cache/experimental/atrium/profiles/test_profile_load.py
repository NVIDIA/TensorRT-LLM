"""The profile loader (atrium/profiles/load.py) and its caller, the service's --profile (atrium/service/settings.py).
A profile's values apply first; an explicit --set, flag or key wins; each value keeps the file:line it came from."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(HERE))

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles import load  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import settings  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.main import parser  # noqa: E402

REF = "trtllm/muse-spark-nvfp4/gb300-nvl72/dep4/dep16/test"
WORKLOAD_FACET = "deployments/facets/workload/test.toml"


def test_a_key_and_one_facet():
    k = load.load(REF)
    assert k.spec == REF and k.other > 0, "a key's rank variables are not the service's"
    assert all(n.split(".")[0] in load.SPACES for n in k.values)
    assert k.values["path.nic"].value == 55e9 and k.values["service.gen_pool"].value is True
    w = load.facet("workload", "test")
    assert w == load.load("workload=test") and w.other == 0
    assert w.space("policy")["ladder"] is True and w.space("service")["policy"] == "value"
    assert all(v.source.startswith(WORKLOAD_FACET + ":") and v.via == "facet workload" for v in w.values.values())
    assert {n: v.value for n, v in w.values.items()}.items() <= {n: v.value for n, v in k.values.items()}.items()
    assert any(line.startswith("policy.ladder") and WORKLOAD_FACET in line for line in w.lines())


def test_a_role_facet_takes_its_layout_family_first():
    v = load.facet("ctx", "dwdp16", spaces=None).values
    assert v["policy.ctx_pool"].value is True and v["policy.ctx_pool"].via == "facet ctx dwdp*"
    assert all(n.split(".")[0] in ("policy", "path", "service", "ctx") for n in v)


def test_bad_specs():
    for spec, why in (("nope=x", "not a dimension"), ("workload=nosuch", "no facet"), ("a/b", "parts"),
                      ("workload=Test", "want a key")):
        with pytest.raises(ValueError, match=why):
            load.load(spec)


def resolve(argv):
    ap = parser()
    a = ap.parse_args(argv)
    sets, lines = settings.resolve(ap, a, argv)
    return a, sets, lines


def test_the_services_profile_applies_first_and_the_command_line_wins():
    a, sets, lines = resolve(["--expect", "1", "--profile", "workload=test", "--set", "reclaim_order=value",
                              "--policy", "value"])
    assert sets["ladder"] is True and sets["victim_sample"] == 128 and sets["reclaim_order"] == "value"
    assert a.policy == "value"
    text = "\n".join(lines)
    assert f"policy.ladder = True <- {WORKLOAD_FACET}:" in text
    assert "policy.reclaim_order = 'value' <- --set (profile: 'd3' <- " in text
    assert "service.policy = 'value' <- the command line (profile: 'value' <- " in text, "given: it wins, even equal"
    a, sets, lines = resolve(["--expect", "1", "--profile", REF, "--rewind-tokens", "512"])
    assert a.gen_pool is True and a.rewind_tokens == 512 and sets["nic"] == 55e9 and sets["ctx_pool"] is True
    assert any("not applied here" in line for line in lines)


def test_without_a_profile_nothing_changes():
    a, sets, lines = resolve(["--expect", "1", "--set", "ladder=1", "--set", "handoff_home=ctx"])
    assert sets == {"ladder": 1, "handoff_main": "ctx"} and lines == [] and a.gen_pool is False


def test_a_profiles_switches_reach_the_directory():
    pytest.importorskip("msgpack")
    from test_trtllm_flow import Deployment

    _, sets, _ = resolve(["--expect", "1", "--profile", "workload=test", "--set", "dedupe=0"])
    pol = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, sets=sets).svc.cfg.policy
    assert pol.ladder and pol.fork_snapshots and pol.victim_sample == 128 and pol.reclaim_order == "d3"
    assert not pol.dedupe


def test_the_simulators_profile_keys():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.sim.run import make_cfg, profile_keys

    kv, lines = profile_keys({"workload": "test", "reclaim_order": "value"})
    assert kv["ladder"] == "1" and kv["victim_sample"] == "128" and kv["policy"] == "value"
    assert "reclaim_order" not in kv
    assert any("reclaim_order" in line and "the command line" in line for line in lines)
    cfg = make_cfg(dict(kv, reclaim_order="value"))
    assert cfg.policy.ladder and cfg.policy.victim_sample == 128 and cfg.policy.reclaim_order == "value"
    full, lines = profile_keys({"profile": REF})
    assert full["gen_finish"] == "stay" and full["gen_read_via_nic"] == "1" and full["rewind"] == "1024"
    assert float(full["nic"]) == 55e9 and full["ctx_pool"] == "1"
    assert profile_keys({"seed": "1"}) == ({}, [])
