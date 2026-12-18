"""A workload's priors are not code defaults (core/config.py PRIORS, the service's DEDUPE): unset in code, they come
from the workload's profile (deployments/facets/workload/test.toml for the tests). A feature turned on without them --
the age ladder, fork snapshots, in-flight dedupe -- refuses to run, in the core, the service and the simulator, and
names what is missing and where it comes from; with the profile it runs as before."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import priors  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import PRIORS, PolicyConfig, require_priors, unset_priors  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory  # noqa: E402
from conftest import small_cfg, small_locs  # noqa: E402


def test_the_priors_are_unset_in_code_and_set_by_the_workload():
    pc = PolicyConfig()
    for feature, names in PRIORS.items():
        assert not getattr(pc, feature), f"{feature} is off by default"
        for n in names:
            assert getattr(pc, n) in (None, ()), f"{n} has a code default"
            assert priors.POLICY[n] not in (None, ()), f"the test workload profile sets {n}"
    assert unset_priors(pc) == {} and require_priors(pc) is pc, "off: nothing needed"


#: a feature's on value where True is none, and the policy it needs
ON = {"evict_hint": ((30.0, 200.0), "lru")}


@pytest.mark.parametrize("feature", sorted(PRIORS))
def test_the_core_refuses_a_feature_without_its_priors(feature):
    on, kind = ON.get(feature, (True, "value"))
    cfg = small_cfg(policy=kind)
    setattr(cfg.policy, feature, on)
    with pytest.raises(ValueError) as e:
        Directory(cfg, small_locs())
    msg = str(e.value)
    assert f"{feature} is on" in msg and all(n in msg for n in PRIORS[feature]) and "workload=NAME" in msg
    for k, v in priors.of(feature).items():
        setattr(cfg.policy, k, v)
    Directory(cfg, small_locs())


def test_the_service_refuses_at_start():
    pytest.importorskip("msgpack")
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService

    with pytest.raises(ValueError, match=r"ladder is on, but hot_window_s, idle_margin_s, .* are unset") as e:
        AtriumService(1, sets={"ladder": True, "max_idle_s": 150})
    assert "max_idle_s" not in str(e.value), "a prior given by name is not missing"
    with pytest.raises(ValueError, match="dedupe is on, but dedupe_wait_s, dedupe_min_tokens, dedupe_max_per_rank"):
        AtriumService(1, sets={"dedupe": 1})
    with pytest.raises(ValueError, match="dedupe is on, but dedupe_max_per_rank is unset"):
        AtriumService(1, sets={"dedupe": True}, dedupe_wait_s=6.0, dedupe_min_tokens=2048)
    AtriumService(1, sets=priors.sets(ladder=True, fork_snapshots=True, dedupe=True), **priors.service())
    AtriumService(1, sets={"ladder": False, "dedupe": 0, "fork_snapshots": False})


def test_the_services_profile_supplies_them():
    pytest.importorskip("msgpack")
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import settings
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.main import parser
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService

    argv = ["--expect", "1", "--profile", "workload=test"]
    ap = parser()
    a = ap.parse_args(argv)
    sets, _ = settings.resolve(ap, a, argv)
    svc = AtriumService(1, sets=sets, dedupe_wait_s=a.dedupe_wait_s, dedupe_min_tokens=a.dedupe_min_tokens,
                        dedupe_max_per_rank=a.dedupe_max_per_rank)
    assert (svc.dedupe_wait_s, svc.dedupe_min_tokens, svc.dedupe_max_per_rank) == (6.0, 2048, 2)
    assert sets["max_idle_s"] == 100.0 and sets["fork_prior"] == [0.5, 0.5, 0.5, 0.5]


def test_the_cli_exits_with_the_reason(capfd, monkeypatch):
    pytest.importorskip("zmq")
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.main import main

    monkeypatch.setattr(sys, "stdout", sys.stdout)  # (main wraps the console streams: put them back after)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    with pytest.raises(SystemExit) as e:
        main(["--expect", "1", "--set", "fork_snapshots=1"])
    assert e.value.code == 2 and "fork_prior, fork_prior_weight" in capfd.readouterr().err


def test_the_simulator_refuses_without_them_and_takes_them_from_the_profile():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.sim.run import make_cfg, profile_keys

    with pytest.raises(ValueError, match="fork_snapshots is on, but fork_prior"):
        make_cfg({"fork_snapshots": "1"})
    kv, _ = profile_keys({"workload": "test"})
    pc = make_cfg(kv).policy
    assert pc.fork_prior == (0.5, 0.5, 0.5, 0.5) and pc.max_idle_s == 100.0 and kv["dedupe_min_tok"] == "2048"
    assert make_cfg(dict(kv, max_idle_s="600")).policy.max_idle_s == 600.0, "an explicit key wins"
