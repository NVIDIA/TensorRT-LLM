"""A tuple field set by name (the service's --set, the simulator's key=value) takes the type of its default's
elements: fork_prior=0.3,0.5,0.6,0.7 gives floats (it gave strings, and the fork statistics raised a TypeError at
their first use), copies_at=gen,host strings; a field whose default is empty keeps what it is given, unless it declares
its elements' type. A field that is unset (None) takes the type it declares."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import PathConfig, PolicyConfig, declared, field_value, set_fields, tuple_value  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.reusestats import ForkStats  # noqa: E402
import priors  # noqa: E402  (tests/priors.py)


def test_tuple_value_takes_the_defaults_element_type():
    assert tuple_value((0.5, 0.5), "0.3, 0.6") == (0.3, 0.6)
    assert tuple_value((1, 2), "3,4.0") == (3, 4)
    assert tuple_value(("ctx", "gen"), "gen,host") == ("gen", "host")
    assert tuple_value((), "0.15,0.20") == ("0.15", "0.20"), "an empty default: as given (its readers convert)"
    assert tuple_value((0.25,), 0.4) == (0.4,) and tuple_value((0.25,), [1, 2]) == (1.0, 2.0)


def test_the_simulators_key_gives_numbers_the_fork_statistics_use():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.sim.run import make_cfg

    cfg = make_cfg(dict([a.split("=", 1) for a in priors.keys("fork_snapshots")], fork_prior="0.3,0.5,0.6,0.7"))
    assert cfg.policy.fork_prior == (0.3, 0.5, 0.6, 0.7)
    assert ForkStats(cfg.policy).p_next(1) == pytest.approx(0.3)


def test_the_services_set_gives_numbers_the_fork_statistics_use():
    pytest.importorskip("msgpack")
    from test_trtllm_flow import Deployment

    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, sets=dict(priors.of("fork_snapshots"),
                                                                    fork_prior="0.3,0.5,0.6,0.7", copies_at="gen,host"))
    pol = d.svc.cfg.policy
    assert pol.fork_prior == (0.3, 0.5, 0.6, 0.7) and pol.copies_at == ("gen", "host")
    assert ForkStats(pol).p_next(2) == pytest.approx(0.5)
    assert PolicyConfig().fork_prior != pol.fork_prior


def test_an_unset_field_takes_its_declared_type():
    assert declared(PolicyConfig, "floor") == (float, None) and declared(PolicyConfig, "ladder") == (bool, None)
    assert declared(PolicyConfig, "copies_at") == (tuple, None) and declared(PathConfig, "graces_per_node")[0] is int
    assert declared(PolicyConfig, "fork_prior") == (tuple, float) and PolicyConfig().fork_prior == ()
    assert field_value(PolicyConfig(), "fork_prior", "0.3,1") == (0.3, 1.0), "an empty default: the declared type"
    pc = PolicyConfig()
    assert pc.floor is None and field_value(pc, "floor", 1) == 1.0 and isinstance(field_value(pc, "floor", 1), float)
    assert tuple_value((), "1,2", float) == (1.0, 2.0) and tuple_value((3,), "1,2", float) == (1, 2)
    set_fields({"floor": 0.25, "victim_sample": "16", "nic": 1}, pc, PathConfig())
    assert pc.floor == 0.25 and pc.victim_sample == 16
    with pytest.raises(ValueError, match="unknown core switch 'no_such_field'"):
        set_fields({"no_such_field": 1}, pc)
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.sim.run import make_cfg

    assert make_cfg({"floor": "0.5"}).policy.floor == 0.5, "the simulator's key gave the text"
